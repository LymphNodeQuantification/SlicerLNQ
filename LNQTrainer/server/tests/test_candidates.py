import numpy as np

from lnq_trainer_server import candidates as C
from lnq_trainer_server import labels as L


def test_grow_has_no_box_or_voxel_cap():
    codes = np.zeros((20, 120, 120), dtype=np.uint16)
    codes[10, 5:115, 60] = 100                  # a long thin structure, far past the first crop
    codes[10, 60, 5:115] = 100
    got = C.grow(codes, (10, 60, 60), 50)
    assert got.size == int((codes >= 50).sum())
    assert C.grow(codes, (10, 60, 60), 200).size == 0
    assert C.grow(codes, (10, 60, 60), 50, limit=30) is None      # "is it small?" may stop early
    assert C.grow(codes, (10, 60, 60), 50, limit=10 ** 6).size == got.size
    assert C.grow(codes, (0, 0, 0), 50).size == 0


def test_grow_is_26_connected():
    codes = np.zeros((5, 5, 5), dtype=np.uint16)
    codes[1, 1, 1] = codes[2, 2, 2] = 9         # touch only at a corner
    assert C.grow(codes, (1, 1, 1), 5).size == 2


def test_peak_near_respects_the_radius():
    codes = np.zeros((9, 9, 9), dtype=np.uint16)
    codes[4, 4, 6] = 50                          # 2 mm from the click
    codes[4, 4, 8] = 500                         # 4 mm: outside 3 mm
    assert C.peak_near(codes, (4, 4, 4), (1.0, 1.0, 1.0)) == (4, 4, 6)


def test_questions_split_into_contours_and_whispers_and_skip_answered():
    codes = np.zeros((16, 32, 32), dtype=np.uint16)
    codes[6:9, 6:9, 6:9] = 900                   # a contour
    codes[6:9, 20:24, 20:24] = 300               # a whisper, away from the contour
    state = L.LabelState(codes.shape, (1.0, 1.0, 1.0))
    qs = C.find_questions(codes, state, (1.0, 1.0, 1.0), 800, 200, min_ml=0.0)
    assert all(codes.reshape(-1)[q["_sample"]].min() >= q["level"] for q in qs)
    x, y, z = qs[0]["seed"]
    assert codes[z, y, x] == qs[0]["peak_code"]          # seeds are in whole-volume voxels
    kinds = sorted(q["kind"] for q in qs)
    assert kinds == ["contour", "whisper"]
    contour = next(q for q in qs if q["kind"] == "contour")
    assert contour["voxels"] == 27 and contour["peak_code"] == 900
    assert all(codes.reshape(-1)[contour["_sample"]] == 900)
    x, y, z = contour["seed"]
    vox = C.grow(codes, (z, y, x), contour["level"])
    state.apply({"verb": "confirm", "seq": 0}, vox)
    qs = C.find_questions(codes, state, (1.0, 1.0, 1.0), 800, 200, min_ml=0.0)
    assert [q["kind"] for q in qs] == ["whisper"]
