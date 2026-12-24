"""Probability transport: the LNQ uint16 log code, and compact full / delta packing.

The quantizer is the one defined in SlicerLNQ/web/worker/lnqweb_quant.py (QUANT_ID below) and
must stay identical to it, so a threshold chosen in any client selects the same voxels here.

    code(p) = 0                                         if p < 1e-8 (or not finite)
            = min(65535, 1 + floor((log10 p + 8) * S))  otherwise,  S = 65534 / 8
"""
from __future__ import annotations

import io

import numpy as np

QUANT_ID = "log10-u16-v1"
P_MIN = 1e-8
DECADES = 8
SCALE = 65534.0 / DECADES
# Codes for p below this are sent as 0, which keeps volumes sparse (see annotate_payloads.py).
STORAGE_FLOOR = 1e-6


def code_array(p):
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros(p.shape, dtype=np.uint16)
    ok = np.isfinite(p) & (p >= P_MIN)
    k = 1.0 + np.floor((np.log10(p[ok]) + DECADES) * SCALE)
    out[ok] = np.clip(k, 1, 65535).astype(np.uint16)
    return out


def code(p):
    return int(code_array(np.array([p]))[0])


def p_lo(k):
    """Smallest probability whose code is k (k >= 1). p_lo(0) is 0."""
    if k <= 0:
        return 0.0
    return 10.0 ** ((k - 1) / SCALE - DECADES)


def decode_array(codes):
    """Codes back to probabilities (the lower edge of each code's bin), float32."""
    codes = np.asarray(codes)
    p = np.power(10.0, (codes.astype(np.float64) - 1.0) / SCALE - DECADES)
    return np.where(codes > 0, p, 0.0).astype(np.float32)


FLOOR_CODE = code(STORAGE_FLOOR)


def codes_from_logits(logits):
    """Torch logits (any device) -> uint16 codes as numpy, floored at STORAGE_FLOOR.

    Works in log space so tiny probabilities keep their precision:
    log10 p = -softplus(-z) / ln 10.
    """
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        log10p = -F.softplus(-logits.float()) / 2.302585092994046
        k = 1.0 + torch.floor((log10p + DECADES) * SCALE)
        k = torch.clamp(k, 0, 65535)
        k = torch.where(k >= FLOOR_CODE, k, torch.zeros_like(k))
        # uint16 is not a torch dtype everywhere; go through int32.
        return k.to(torch.int32).cpu().numpy().astype(np.uint16)


def pack_codes(codes, prev=None):
    """Serialise a code volume. With `prev`, only voxels that changed are sent.

    Returns bytes (an .npz): shape, full flag, idx (flat indices, int64) and val (uint16).
    A full volume is sent as its non-zero voxels, which is what makes it small.
    """
    codes = np.asarray(codes, dtype=np.uint16)
    flat = codes.reshape(-1)
    if prev is None:
        idx = np.flatnonzero(flat)
        full = True
    else:
        idx = np.flatnonzero(flat != np.asarray(prev, dtype=np.uint16).reshape(-1))
        full = False
    buf = io.BytesIO()
    np.savez_compressed(buf, shape=np.asarray(codes.shape, dtype=np.int64),
                        full=np.asarray(full), idx=_delta(idx), val=flat[idx],
                        quant=np.asarray(QUANT_ID))
    return buf.getvalue()


def unpack_codes(blob, prev=None):
    """Inverse of pack_codes. A delta needs the volume it was computed against."""
    z = np.load(io.BytesIO(blob))
    shape = tuple(int(s) for s in z["shape"])
    idx = np.cumsum(z["idx"].astype(np.int64))
    if bool(z["full"]):
        out = np.zeros(int(np.prod(shape)), dtype=np.uint16)
    else:
        if prev is None:
            raise ValueError("delta without the previous volume")
        out = np.array(prev, dtype=np.uint16).reshape(-1)
    out[idx] = z["val"]
    return out.reshape(shape)


def pack_voxels(idx):
    """A voxel set (sorted flat indices) as bytes."""
    buf = io.BytesIO()
    np.savez_compressed(buf, idx=_delta(np.sort(np.asarray(idx, dtype=np.int64))))
    return buf.getvalue()


def unpack_voxels(blob):
    return np.cumsum(np.load(io.BytesIO(blob))["idx"].astype(np.int64))


def _delta(sorted_idx):
    """Sorted indices as first differences; small numbers compress far better."""
    sorted_idx = np.asarray(sorted_idx, dtype=np.int64)
    if sorted_idx.size == 0:
        return sorted_idx
    return np.diff(sorted_idx, prepend=0)
