import numpy as np
import torch

from lnq_trainer_server import labels as L
from lnq_trainer_server.backbone import masked_bce

SHAPE, SPACING = (12, 16, 16), (1.0, 1.0, 1.0)


def _blob(z, y, x, r=1):
    box = np.zeros(SHAPE, dtype=bool)
    box[z - r:z + r + 1, y - r:y + r + 1, x - r:x + r + 1] = True
    return np.flatnonzero(box)


def _ev(seq, verb, **kw):
    return dict(id=f"e{seq:05d}", seq=seq, verb=verb, **kw)


def test_confirm_writes_node_and_shell():
    s = L.LabelState(SHAPE, SPACING, L.Rules(shell_mm=2.0))
    node = _blob(6, 8, 8)
    wrote = s.apply(_ev(0, "confirm"), node)
    assert (s.label.reshape(-1)[node] == 1).all()
    assert len(wrote["neg"]) > 0 and (s.label.reshape(-1)[wrote["neg"]] == 0).all()
    assert s.label[6, 8, 11] == 0           # node ends at x=9, so this is 2 mm out
    assert s.label[6, 8, 12] == -1          # 3 mm out: beyond the shell
    assert not s.implicit.any()


def test_shell_never_overwrites_an_answer():
    s = L.LabelState(SHAPE, SPACING, L.Rules(shell_mm=2.0))
    a, b = _blob(6, 8, 5), _blob(6, 8, 8)   # touching neighbours
    s.apply(_ev(0, "confirm"), a)
    s.apply(_ev(1, "confirm"), b)
    assert (s.label.reshape(-1)[a] == 1).all() and (s.label.reshape(-1)[b] == 1).all()


def test_later_answers_override_and_unsure_clears():
    s = L.LabelState(SHAPE, SPACING)
    node = _blob(6, 8, 8)
    s.apply(_ev(0, "confirm"), node)
    s.apply(_ev(1, "remove"), node)
    assert (s.label.reshape(-1)[node] == 0).all()
    assert (s.owner.reshape(-1)[node] == 1).all()
    s.apply(_ev(2, "unsure"), node)
    assert (s.label.reshape(-1)[node] == -1).all()


def test_complete_marks_silence_as_implicit_negative():
    s = L.LabelState(SHAPE, SPACING)
    node = _blob(6, 8, 8)
    s.apply(_ev(0, "paint", value=1), node)
    s.apply(_ev(1, "complete"))
    assert s.complete and (s.label != -1).all()
    assert s.implicit.sum() == s.label.size - len(node)
    c = s.counts()
    assert c["positive"] == len(node) and c["negative"] == 0 and c["implicit"] > 0


def test_undo_is_resolved_by_derive():
    node = _blob(6, 8, 8)
    events = [_ev(0, "confirm"), _ev(1, "remove"), _ev(2, "undo", target="e00001")]
    s = L.derive(SHAPE, SPACING, events, lambda eid: node)
    assert (s.label.reshape(-1)[node] == 1).all()


def test_masked_loss_ignores_unlabelled_voxels():
    logits = torch.randn(1, 4, 4, 4, requires_grad=True)
    label = torch.full((1, 4, 4, 4), -1, dtype=torch.int64)
    label[0, 0, 0, 0], label[0, 1, 1, 1] = 1, 0
    masked_bce(logits, label).backward()
    grad = logits.grad != 0
    assert grad[0, 0, 0, 0] and grad[0, 1, 1, 1] and grad.sum() == 2


def test_masked_loss_balances_classes():
    logits = torch.zeros(1, 4, 4, 4, requires_grad=True)
    label = torch.zeros((1, 4, 4, 4), dtype=torch.int64)
    label[0, 0, 0, 0] = 1                   # one positive against 63 negatives
    masked_bce(logits, label).backward()
    g = logits.grad
    assert torch.isclose(g[label == 1].abs().sum(), g[label == 0].abs().sum())
    assert float(masked_bce(logits, torch.full_like(label, -1))) == 0.0


def test_training_loss_uses_overlap_on_certified_patches():
    from lnq_trainer_server.backbone import training_loss

    label = torch.zeros((1, 6, 6, 6), dtype=torch.int64)
    label[0, 2:4, 2:4, 2:4] = 1                               # 8 node voxels in 216
    right = torch.where(label > 0, 8.0, -8.0)
    overcall = torch.full((1, 6, 6, 6), 8.0)                  # calls everything a node
    assert float(training_loss(right, label)) < 0.01
    assert float(training_loss(overcall, label)) > 5.0        # punished on a certified patch
    sparse = label.clone()
    sparse[0, 0] = -1                                         # some voxels unanswered
    assert float(training_loss(overcall, sparse)) == float(masked_bce(overcall, sparse))
    assert float(training_loss(overcall, sparse)) < float(training_loss(overcall, label))
