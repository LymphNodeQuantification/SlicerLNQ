#!/usr/bin/env python3
"""Build LNQ Annotate payloads: per-model residual codes, the starting segmentation, and meta.

For each case this reads the four LNQ models' outputs (predictions/<model>/<case>.nrrd and
<case>-prob.nrrd) and writes, under <out>/<case>/:

    q-<model>.nrrd   uint16 log-quantized probability (lnqweb_quant), unmasked, gzip, CT grid
    seg0.nrrd        uint8 bitmask, one bit per anatomy, from each model's p>=0.5 prediction;
                     voxels claimed by two models go to the one with the higher code (argmax p)
    meta.json        geometry, quant spec, file shas, per-model stats, auto points (one per
                     seg0 component: peak seed, mL, bbox, axes), contested points, FP flags.
                     Written LAST, so its presence marks the payload complete (resumable runs).

The NIH masks that ship with the collection (nrrd/<case>.nrrd) are deliberately never read:
they are not trusted as ground truth for this project.

Bits (also the order the browser uses):
    bit0 axillary   bit1 mediastinal   bit2 abdominopelvic   bit3 inguinal

Usage:
    python3 -I web/worker/annotate_payloads.py --cases MED_LYMPH_001 MED_LYMPH_087
    python3 -I web/worker/annotate_payloads.py --all
"""
import argparse, datetime, glob, hashlib, json, os, sys, time

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lnqweb_quant as quant                       # noqa: E402
from lnq_publish import ijk_to_ras, same_grid      # noqa: E402

WORKER_VERSION = "annotate-payloads-1"

# Registry values (lnq-segmenter/src/lnq_segmenter/_registry.json), in bit order.
MODELS = [
    {"bit": 0, "model": "axillary-v1", "anatomy": "axillary",
     "snomed": "68171009", "term": "Axillary lymph node group", "color": [255, 150, 100]},
    {"bit": 1, "model": "mediastinal-v1", "anatomy": "mediastinal",
     "snomed": "91186003", "term": "Mediastinal lymph node", "color": [200, 100, 230]},
    {"bit": 2, "model": "abdominopelvic-v1", "anatomy": "abdominopelvic",
     "snomed": "65150001", "term": "Intra-abdominal lymph node", "color": [120, 220, 120]},
    {"bit": 3, "model": "inguinal-v1", "anatomy": "inguinal",
     "snomed": "39937001", "term": "Inguinal lymph node", "color": [240, 220, 60]},
]
FP_FLAG_ML = 50.0
# Storage floor: codes for p below this are written as 0. The quantization itself is unchanged
# (same codes above the floor). Measured on MED_LYMPH_001: mediastinal-v1 is >= 1e-8 in 90 % of
# voxels and >= 1e-7 in 21 % (model background), but >= 1e-6 in only 0.03 %. A 1e-6 floor keeps
# every decade with signal (missed nodes sit at 1e-4..1e-2) and makes the payload sparse.
STORAGE_FLOOR = 1e-6
MAX_POINTS_PER_ANATOMY = 3000
FLOORS = {"1e-8": 1e-8, "1e-7": 1e-7, "1e-6": 1e-6, "1e-5": 1e-5, "1e-3": 1e-3, "0.5": 0.5}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def nrrd_header_lines(path):
    """The CT's own NRRD header lines. The browser's .seg.nrrd writer copies the geometry lines
    verbatim, so the saved labels are on exactly the CT's grid (no float re-formatting drift)."""
    import gzip  # noqa: F401  (header is plain text even when the body is gzip)
    with open(path, "rb") as f:
        raw = f.read(1 << 16)
    end = raw.find(b"\n\n")
    lines = raw[:end].decode("latin-1").splitlines()
    keep = ("space:", "space directions:", "space origin:", "sizes:", "kinds:")
    return {l.split(":", 1)[0]: l for l in lines if l.startswith(keep)}


def bbox_zyx(mask):
    """Inclusive (x,y,z) index bounds of a boolean (z,y,x) array, or None."""
    if not mask.any():
        return None
    zs = np.flatnonzero(mask.any(axis=(1, 2)))
    ys = np.flatnonzero(mask.any(axis=(0, 2)))
    xs = np.flatnonzero(mask.any(axis=(0, 1)))
    return {"lo": [int(xs[0]), int(ys[0]), int(zs[0])], "hi": [int(xs[-1]), int(ys[-1]), int(zs[-1])]}


def write_like(arr, ref, path):
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(ref)
    w = sitk.ImageFileWriter()
    w.SetFileName(path)
    w.UseCompressionOn()
    w.Execute(img)
    return os.path.getsize(path)


def components(mask, ref, q, voxel_ml, bit, max_points):
    """26-connected components of `mask` with stats and a peak seed (max code of the model)."""
    img = sitk.GetImageFromArray(mask.astype(np.uint8))
    img.CopyInformation(ref)
    cc = sitk.ConnectedComponent(img, True)                     # fullyConnected = 26-neighbour
    lab = sitk.GetArrayViewFromImage(cc)
    st = sitk.LabelShapeStatisticsImageFilter()
    st.Execute(cc)
    out = []
    labels = sorted(st.GetLabels(), key=lambda l: -st.GetNumberOfPixels(l))
    for l in labels[:max_points]:
        x0, y0, z0, sx, sy, sz = st.GetBoundingBox(l)
        sub = (slice(z0, z0 + sz), slice(y0, y0 + sy), slice(x0, x0 + sx))
        inside = lab[sub] == l
        qq = np.where(inside, q[sub], 0)
        flat = int(np.argmax(qq))
        dz, dy, dx = np.unravel_index(flat, qq.shape)
        seed = [int(x0 + dx), int(y0 + dy), int(z0 + dz)]
        n = int(st.GetNumberOfPixels(l))
        try:
            diam = sorted(st.GetEquivalentEllipsoidDiameter(l))
        except Exception:
            diam = [0.0, 0.0, 0.0]
        out.append({
            "bit": bit, "seed_ijk": seed, "peak_code": int(q[seed[2], seed[1], seed[0]]),
            "voxels": n, "ml": round(n * voxel_ml, 4),
            "bbox": {"lo": [x0, y0, z0], "hi": [x0 + sx - 1, y0 + sy - 1, z0 + sz - 1]},
            "short_mm": round(float(diam[0]), 2), "long_mm": round(float(diam[-1]), 2),
        })
    return out, len(labels)


def build_case(data_root, out_root, case_id, force=False, storage_floor=STORAGE_FLOOR):
    dest = os.path.join(out_root, case_id)
    if os.path.exists(os.path.join(dest, "meta.json")) and not force:
        return "done"
    ct_p = f"{data_root}/nrrd/{case_id}_0000.nrrd"
    if not os.path.exists(ct_p):
        return "missing ct"
    os.makedirs(dest, exist_ok=True)
    t0 = time.time()

    rd = sitk.ImageFileReader()
    rd.SetFileName(ct_p)
    rd.ReadImageInformation()
    ct_info = sitk.Image(1, 1, 1, sitk.sitkUInt8)   # geometry holder
    ct_size = rd.GetSize()
    spacing = rd.GetSpacing()
    voxel_ml = float(np.prod(spacing)) / 1000.0

    seg0 = None
    best = None
    contested = None
    qs = {}
    model_meta = []
    ref = None
    for m in MODELS:
        pred_p = f"{data_root}/predictions/{m['model']}/{case_id}.nrrd"
        prob_p = f"{data_root}/predictions/{m['model']}/{case_id}-prob.nrrd"
        if not (os.path.exists(pred_p) and os.path.exists(prob_p)):
            return f"missing {m['model']}"
        prob = sitk.ReadImage(prob_p)
        if prob.GetSize() != ct_size or not np.allclose(prob.GetSpacing(), spacing, atol=1e-4):
            return f"{m['model']} prob grid != CT grid"
        pred = sitk.ReadImage(pred_p)
        if not same_grid(prob, pred):
            return f"{m['model']} pred grid != prob grid"
        if ref is None:
            ref = prob
            seg0 = np.zeros(sitk.GetArrayViewFromImage(prob).shape, np.uint8)
            best = np.zeros(seg0.shape, np.uint16)
            contested = np.zeros(seg0.shape, bool)
        elif not same_grid(ref, prob):
            return f"{m['model']} grid differs from other models"

        p = sitk.GetArrayViewFromImage(prob)
        q = quant.code_array(p)
        q[q < quant.code(storage_floor)] = 0
        del prob, p
        qs[m["model"]] = q
        qpath = os.path.join(dest, f"q-{m['model']}.nrrd")
        qsize = write_like(q, ref, qpath)

        pm = sitk.GetArrayViewFromImage(pred) > 0
        claimed = seg0 != 0
        contested |= pm & claimed
        take = pm & (~claimed | (q > best))
        seg0[take & claimed] = 0                    # argmax reassigns contested voxels
        seg0[take] |= np.uint8(1 << m["bit"])
        best[take] = q[take]

        counts = {k: int(np.count_nonzero(q >= quant.code(v))) for k, v in FLOORS.items()}
        model_meta.append({
            **m, "file": f"q-{m['model']}.nrrd", "size": qsize, "sha256": sha256(qpath),
            "source_prob_sha256": None,   # 263 MB each; hashed lazily below if --hash-sources
            "peak_code": int(q.max()), "counts": counts,
            "bbox_1e-6": bbox_zyx(q >= quant.code(1e-6)),
            "bbox_1e-5": bbox_zyx(q >= quant.code(1e-5)),
            "pred_voxels": int(pm.sum()),
        })

    seg0_path = os.path.join(dest, "seg0.nrrd")
    write_like(seg0, ref, seg0_path)

    points, anat_ml = [], {}
    for m in MODELS:
        mask = (seg0 & (1 << m["bit"])) > 0
        anat_ml[m["anatomy"]] = round(float(mask.sum()) * voxel_ml, 3)
        comps, ncomp = components(mask, ref, qs[m["model"]], voxel_ml, m["bit"], MAX_POINTS_PER_ANATOMY)
        for c in comps:
            c["anatomy"] = m["anatomy"]
            c["model"] = m["model"]
        points.extend(comps)
        m_meta = next(mm for mm in model_meta if mm["model"] == m["model"])
        m_meta["seg0_components"] = ncomp

    cont_pts = []
    if contested.any():
        # A contested voxel's peak is reported with every model's code there.
        cps, _ = components(contested, ref, best, voxel_ml, -1, 200)
        for c in cps:
            x, y, z = c["seed_ijk"]
            c["codes"] = {m["model"]: int(qs[m["model"]][z, y, x]) for m in MODELS}
            c["assigned"] = next((mm["anatomy"] for mm in MODELS if seg0[z, y, x] & (1 << mm["bit"])), None)
            cont_pts.append(c)

    union6 = None
    for mm in model_meta:
        b = mm["bbox_1e-6"]
        if b:
            union6 = b if union6 is None else {"lo": [min(a, c) for a, c in zip(union6["lo"], b["lo"])],
                                               "hi": [max(a, c) for a, c in zip(union6["hi"], b["hi"])]}

    meta = {
        "case_id": case_id, "worker_version": WORKER_VERSION,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "quant": {**quant.spec(), "storage_floor": storage_floor,
                  "storage_floor_code": quant.code(storage_floor)},
        "grid": {"dims": list(ct_size), "spacing": list(spacing), "ijkToRAS": ijk_to_ras(ref),
                 "origin_lps": list(ref.GetOrigin()), "direction_lps": list(ref.GetDirection())},
        "ct": {"url": f"/data/ct_lymph_nodes/nrrd/{case_id}_0000.nrrd", "size": os.path.getsize(ct_p),
               "header": nrrd_header_lines(ct_p)},
        "models": model_meta,
        "seg0": {"file": "seg0.nrrd", "sha256": sha256(seg0_path), "bits": {m["anatomy"]: m["bit"] for m in MODELS}},
        "anatomy_ml": anat_ml,
        "fp_flags": [a for a, v in anat_ml.items() if v > FP_FLAG_ML],
        "residual_bbox_1e-6": union6,
        "auto_points": points,
        "contested": cont_pts,
        "elapsed_s": round(time.time() - t0, 1),
    }
    tmp = os.path.join(dest, "meta.json.part")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, os.path.join(dest, "meta.json"))
    return f"ok {meta['elapsed_s']} s, {len(points)} auto points, flags={meta['fp_flags']}"


def write_index(out_root):
    cases = []
    for mp in sorted(glob.glob(os.path.join(out_root, "*", "meta.json"))):
        with open(mp) as f:
            m = json.load(f)
        cases.append({"case_id": m["case_id"], "anatomy_ml": m["anatomy_ml"], "fp_flags": m["fp_flags"],
                      "auto_points": len(m["auto_points"]), "contested": len(m["contested"])})
    with open(os.path.join(out_root, "index.json"), "w") as f:
        json.dump({"cohort": "ct_lymph_nodes", "payload_version": "v1", "cases": cases}, f, indent=1)
    return len(cases)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.path.expanduser("~/lnq-data/idc/ct_lymph_nodes"))
    ap.add_argument("--out", default=os.path.expanduser("~/lnq-data/web-payloads/ct_lymph_nodes/v1"))
    ap.add_argument("--cases", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--floor", type=float, default=STORAGE_FLOOR, help="storage floor (default 1e-6)")
    a = ap.parse_args()
    cases = a.cases
    if a.all:
        cases = sorted(os.path.basename(p)[:-len("_0000.nrrd")]
                       for p in glob.glob(f"{a.data_root}/nrrd/*_0000.nrrd"))
    os.makedirs(a.out, exist_ok=True)
    for c in cases:
        print(c, build_case(a.data_root, a.out, c, a.force, a.floor), flush=True)
    print("index:", write_index(a.out), "cases")


if __name__ == "__main__":
    main()
