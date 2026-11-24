"""The one LNQ residual quantizer: float probability -> uint16 log code, and back.

Python is the only place probabilities are quantized. The browser receives integer codes and only
ever compares integers, so a threshold chosen in the browser selects exactly the voxels the
Python reference (grow_ref.py, export checks) selects.

    code(p) = 0                                         if p < P_MIN (or not finite)
            = min(65535, 1 + floor((log10 p + 8) * S))  otherwise,  S = 65534 / 8

That is 8191.75 codes per decade over [1e-8, 1], so each step is a 0.028 % change in p. Steve
asked for dynamic range to be preserved: some nodes only appear at small probabilities, which is
why thresholds are log-scaled. This keeps 4-5x finer relative steps than fp16 at every p, and
does not lose precision below fp16's 6e-5 subnormal boundary. p_lo(k) is the smallest p that maps
to code k; every logged threshold carries both k and p_lo(k).
"""
import math

import numpy as np

QUANT_ID = "log10-u16-v1"
P_MIN = 1e-8
DECADES = 8
SCALE = 65534.0 / DECADES      # codes per decade


def code_array(p):
    """Vectorised code(p) for a float array. Returns uint16 with the same shape."""
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros(p.shape, dtype=np.uint16)
    ok = np.isfinite(p) & (p >= P_MIN)
    k = 1.0 + np.floor((np.log10(p[ok]) + DECADES) * SCALE)
    out[ok] = np.clip(k, 1, 65535).astype(np.uint16)
    return out


def code(p):
    return int(code_array(np.array([p]))[0])


def p_lo(k):
    """Smallest probability whose code is k (k >= 1). p_lo(0) is defined as 0."""
    if k <= 0:
        return 0.0
    return 10.0 ** ((k - 1) / SCALE - DECADES)


def spec():
    return {"id": QUANT_ID, "p_min": P_MIN, "decades": DECADES, "scale": SCALE,
            "formula": "k = 0 if p < 1e-8 else min(65535, 1 + floor((log10 p + 8) * 65534/8))",
            "p_lo": "10 ** ((k - 1) / (65534/8) - 8)"}


if __name__ == "__main__":
    # Fixture for the TS side (web/test/annotate/quant.test.ts): bin edges and presets.
    import json
    probes = [0, 5e-9, 1e-8, 1.0000001e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.3, 0.486,
              0.5, 0.9, 0.999, 1.0]
    print(json.dumps({"spec": spec(),
                      "probes": [{"p": p, "code": code(p), "p_lo": p_lo(code(p))} for p in probes]},
                     indent=1))
