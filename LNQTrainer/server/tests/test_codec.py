import importlib.util
import os

import numpy as np
import torch

from lnq_trainer_server import codec


def test_known_codes():
    assert codec.code(0) == 0
    assert codec.code(5e-9) == 0
    assert codec.code(1e-8) == 1
    assert codec.code(1.0) == 65535
    assert codec.p_lo(0) == 0.0
    for p in (1e-6, 1e-3, 0.2, 0.5, 0.97):
        k = codec.code(p)
        assert codec.p_lo(k) <= p < codec.p_lo(k + 1)


def test_matches_the_web_quantizer():
    """The server must quantize exactly as LNQ Annotate does."""
    here = os.path.dirname(os.path.abspath(__file__))
    ref = os.path.join(here, "..", "..", "..", "web", "worker", "lnqweb_quant.py")
    spec = importlib.util.spec_from_file_location("lnqweb_quant", ref)
    web = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(web)
    assert web.QUANT_ID == codec.QUANT_ID
    p = 10 ** np.random.default_rng(0).uniform(-9, 0, size=20000)
    assert np.array_equal(web.code_array(p), codec.code_array(p))


def test_codes_from_logits_agree_with_reference():
    z = torch.linspace(-25, 12, 5001)
    got = codec.codes_from_logits(z).astype(np.int64)
    want = codec.code_array(torch.sigmoid(z.double()).numpy()).astype(np.int64)
    want[want < codec.FLOOR_CODE] = 0
    # float32 log-space vs float64 reference: at most one code apart, and never at the floor
    assert np.abs(got - want)[(got > 0) & (want > 0)].max() <= 1
    assert got[z.numpy() < -16].max() == 0


def test_pack_full_and_delta_round_trip():
    rng = np.random.default_rng(1)
    a = np.zeros((6, 7, 8), dtype=np.uint16)
    a.reshape(-1)[rng.choice(a.size, 40, replace=False)] = rng.integers(1, 65535, 40)
    assert np.array_equal(codec.unpack_codes(codec.pack_codes(a)), a)
    b = a.copy()
    b.reshape(-1)[rng.choice(a.size, 15, replace=False)] = rng.integers(0, 65535, 15)
    delta = codec.pack_codes(b, prev=a)
    assert np.array_equal(codec.unpack_codes(delta, prev=a), b)
    unchanged = np.load(__import__('io').BytesIO(codec.pack_codes(a, prev=a)))
    assert unchanged['idx'].size == 0 and not bool(unchanged['full'])


def test_voxel_sets_round_trip():
    idx = np.array([5, 9, 10, 4000, 123456789], dtype=np.int64)
    assert np.array_equal(codec.unpack_voxels(codec.pack_voxels(idx[::-1])), idx)
    assert codec.unpack_voxels(codec.pack_voxels([])).size == 0
