#!/usr/bin/env python3
"""Python reference for LNQ Annotate's region growing (web/annotate/case-state.ts grow()).

Given a payload case, a model, a seed (i,j,k), a code threshold c and the ROI half-width in mm:
the 26-connected component of {q_model >= c} containing the seed, restricted to voxels with no
anatomy bit set in seg0 and to the ROI box. Same integer codes as the browser, so the voxel sets
must match exactly (web/test/grow-parity.ts drives both). Uses scipy-free numpy + SimpleITK.

    python3 -I web/worker/grow_ref.py cases.json > python-results.json
"""
import json, math, os, sys

import numpy as np
import SimpleITK as sitk

PAYLOADS = os.path.expanduser("~/lnq-data/web-payloads/ct_lymph_nodes/v1")


def grow(q, seg, spacing, seed, c, roi_mm=30.0):
    """roi_mm=None: limited only by the edge of the scan (the browser's growUnbounded)."""
    dz, dy, dx = q.shape
    if roi_mm is None:
        lo, hi = [0, 0, 0], [dx - 1, dy - 1, dz - 1]
    else:
        half = [max(1, math.ceil(roi_mm / s)) for s in spacing]            # x, y, z
        lo = [max(0, seed[a] - half[a]) for a in range(3)]
        hi = [min((dx, dy, dz)[a] - 1, seed[a] + half[a]) for a in range(3)]
    sub = (slice(lo[2], hi[2] + 1), slice(lo[1], hi[1] + 1), slice(lo[0], hi[0] + 1))
    mask = (q[sub] >= c) & ((seg[sub] & 0x0F) == 0)
    s = (seed[2] - lo[2], seed[1] - lo[1], seed[0] - lo[0])
    if not mask[s]:
        return []
    img = sitk.GetImageFromArray(mask.astype(np.uint8))
    cc = sitk.GetArrayFromImage(sitk.ConnectedComponent(img, True))
    lab = cc[s]
    zz, yy, xx = np.nonzero(cc == lab)
    idx = ((zz + lo[2]) * dy + (yy + lo[1])) * dx + (xx + lo[0])
    return sorted(int(i) for i in idx)


def main():
    probes = json.load(open(sys.argv[1]))
    out, cache = [], {}
    for p in probes:
        case, model = p["case"], p["model"]
        if case not in cache:
            seg = sitk.GetArrayFromImage(sitk.ReadImage(f"{PAYLOADS}/{case}/seg0.nrrd"))
            meta = json.load(open(f"{PAYLOADS}/{case}/meta.json"))
            cache = {case: {"seg": seg, "meta": meta, "q": {}}}
        ent = cache[case]
        if model not in ent["q"]:
            ent["q"][model] = sitk.GetArrayFromImage(sitk.ReadImage(f"{PAYLOADS}/{case}/q-{model}.nrrd"))
        vox = grow(ent["q"][model], ent["seg"], ent["meta"]["grid"]["spacing"], p["seed"], p["code"], p.get("roi_mm"))
        out.append({**p, "count": len(vox), "sum": sum(vox) % 1000000007, "first": vox[:3], "last": vox[-3:]})
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
