"""The blob finder: round soft tissue in fat lights up; a vessel and bone do not."""
import numpy as np

from lnq_trainer_server import codec, finder, sources


def _scene():
    ct = np.full((48, 64, 64), -100.0, dtype=np.float32)            # fat
    z, y, x = np.mgrid[:48, :64, :64]
    ball = (z - 24) ** 2 + (y - 20) ** 2 + (x - 20) ** 2 <= 5 ** 2  # a 10 mm node
    tube = (y - 44) ** 2 + (x - 44) ** 2 <= 4 ** 2                  # a vessel along z
    ct[ball] = 50.0
    ct[tube] = 60.0
    ct[:, :6, :] = 900.0                                            # bone
    return ct, ball, tube


def test_a_ball_scores_far_above_a_tube():
    ct, ball, tube = _scene()
    b = finder.blobness(ct, (1.0, 1.0, 1.0))
    assert b.shape == ct.shape and b.dtype == np.float32
    assert b[24, 20, 20] > 4 * b[24, 44, 44]
    assert b[:, :6, :].max() == 0.0                                  # not soft tissue
    assert b[5, 60, 5] < 0.1 * b[24, 20, 20]                         # plain fat


def test_its_picture_is_judged_like_the_model_s():
    ct, ball, tube = _scene()
    codes = finder.codes(ct, (1.0, 1.0, 1.0))
    assert codes.dtype == np.uint16 and codes[24, 20, 20] >= codec.code(0.3)
    gt = ball.astype(np.int32)
    rows, counts = sources.score_picture(codes, gt, np.array([0.0, 10.0]), (1.0, 1.0, 1.0))
    assert len(rows) == 1 and rows[0]["dice"] > 0.6 and rows[0]["level"] is not None
    assert counts["on_a_node"] == 1 and counts["candidates"] <= 3
    summary = sources.summarise([{"sources": {"finder": {"nodes": rows, "browse": counts}}}])
    assert summary["finder"]["by_size"][-1]["nodes"] == 1


def test_closed_form_eigenvalues_match_the_solver():
    import torch

    g = torch.Generator().manual_seed(0)
    m = torch.randn(500, 3, 3, generator=g, dtype=torch.float64)
    m = m + m.transpose(1, 2)
    m[:5] = torch.diag(torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64))      # degenerate
    e = finder._eigenvalues(m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], m[:, 0, 1], m[:, 0, 2], m[:, 1, 2])
    want = torch.linalg.eigvalsh(m).flip(1)                                     # descending
    assert torch.allclose(torch.stack(e, dim=1), want, atol=1e-6)
