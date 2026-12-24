import torch

from lnq_trainer_server.head import Head, HeadConfig, uncertainty


def _problem(seed=0, n=400, c=8):
    g = torch.Generator().manual_seed(seed)
    f = torch.randn(n, c, generator=g)
    y = (f[:, 0] + 0.5 * f[:, 1] > 0).float()
    return f, y


def _head(cfg, c=8):
    return Head(torch.zeros(c), 0.0, torch.zeros(c), torch.ones(c), cfg)


def test_fit_learns_the_answers_and_is_deterministic():
    f, y = _problem()
    w, group = torch.ones(len(y)), torch.arange(len(y)) // 20
    a, b = _head(HeadConfig()), _head(HeadConfig())
    a.fit(f, y, w / len(y), group)
    b.fit(f, y, w / len(y), group)
    assert torch.equal(a.W, b.W)
    acc = ((a.logits(f)[0] > 0).float() == y).float().mean()
    assert acc > 0.95


def test_no_answers_is_a_no_op():
    h = _head(HeadConfig())
    before = h.W.clone()
    h.fit(torch.zeros(0, 8), torch.zeros(0), torch.zeros(0), torch.zeros(0))
    assert torch.equal(h.W, before) and h.fits == 0


def test_anchor_holds_unlabelled_voxels_to_the_backbone_output():
    f, y = _problem()
    w, group = torch.ones(len(y)) / len(y), torch.arange(len(y)) // 20
    held, _ = _problem(seed=1)
    moved = {}
    for anchor in (0.0, 10.0):
        h = _head(HeadConfig(anchor=anchor))
        prior = h.logits(held)[0]
        for _ in range(4):                      # refit repeatedly: the hold must not leak
            h.fit(f, y, w, group, anchor_feats=held)
        moved[anchor] = float((h.logits(held)[0] - prior).abs().mean())
    assert moved[10.0] < 0.5 * moved[0.0]
    once = _head(HeadConfig(anchor=10.0))
    once.fit(f, y, w, group, anchor_feats=held)
    assert abs(float((once.logits(held)[0] - prior).abs().mean()) - moved[10.0]) < 1e-3


def test_committee_disagrees_only_where_answers_are_thin():
    f, y = _problem(n=40)
    h = _head(HeadConfig(committee=5))
    h.fit(f, y, torch.ones(len(y)) / len(y), torch.arange(len(y)))   # one voxel per answer
    assert not torch.equal(h.W[0], h.W[1])
    far = torch.tensor([[6.0, 3.0] + [0.0] * 6])      # deep inside the positive side
    edge = torch.tensor([[0.0, 0.0] + [0.0] * 6])     # on the boundary
    _, ent_far, _ = uncertainty(h.logits(far))
    _, ent_edge, _ = uncertainty(h.logits(edge))
    assert ent_edge > ent_far
    p, ent, dis = uncertainty(torch.zeros(5, 3))
    assert torch.allclose(ent, torch.ones(3)) and torch.allclose(dis, torch.zeros(3))


def test_raw_weights_reproduce_standardised_logits():
    mu, sigma = torch.randn(8), torch.rand(8) + 0.5
    w0, b0 = torch.randn(8), 0.3
    h = Head(w0, b0, mu, sigma, HeadConfig())
    f = torch.randn(10, 8)
    w, b = h.raw(0)
    assert torch.allclose(f @ w + b, h.logits(f)[0], atol=1e-5)
    assert torch.allclose(f @ w0 + b0, h.logits(f)[0], atol=1e-5)   # starts as the backbone


def test_projection_is_exact_for_half_precision_multi_scale_features():
    from lnq_trainer_server.backbone import Embedding

    g = torch.Generator().manual_seed(0)
    fine = torch.randn(4, 20, 12, 12, generator=g) * 300        # large activations
    coarse = torch.randn(6, 10, 6, 6, generator=g) * 300
    w = torch.randn(10, generator=g)
    exact = Embedding([fine, coarse], (20, 12, 12)).project(w, 0.5)
    half = Embedding([fine.half(), coarse.half()], (20, 12, 12)).project(w, 0.5)
    assert torch.isfinite(half).all()
    assert (half - exact).abs().max() < 0.01 * exact.abs().max()
    idx = [0, 7, 143, 2879]
    sampled = Embedding([fine, coarse], (20, 12, 12)).sample(idx) @ w + 0.5
    assert torch.allclose(sampled, exact.reshape(-1)[idx], atol=1e-2, rtol=1e-4)


def test_rare_nodes_are_not_over_called():
    """Nodes are about one voxel in a thousand. Balancing the classes makes a head that can
    only roughly tell them apart call hundreds of times too much; weighting each sample by
    the voxels it stands for shows only what it is sure of."""
    g = torch.Generator().manual_seed(0)
    f = torch.randn(4000, 8, generator=g)
    y = (f[:, 0] > 1.2).float()
    f[:, 0] += 0.3 * torch.randn(4000, generator=g)
    rep = torch.where(y > 0, torch.tensor(1.0), torch.tensor(200.0))
    w, group = torch.ones(4000) / 4000, torch.arange(4000) // 50
    true = float((rep * y).sum())

    def shown(cfg):
        h = _head(cfg)
        h.fit(f, y, w, group, rep=rep)
        p = torch.sigmoid(h.logits(f)[0])
        hard = p > 0.5
        return (float((rep * hard).sum()), float((rep * y * hard).sum()),
                float((rep * p).sum()))

    called, hit, _ = shown(HeadConfig(objective="balanced"))
    assert called > 50 * true and hit > 0.9 * true          # finds them, in a flood
    called, hit, soft = shown(HeadConfig())
    assert hit > 0.1 * true and hit >= 0.9 * called         # fewer, and nearly all real
    assert 0.8 * true < soft < 1.25 * true                  # probabilities add up to the truth
