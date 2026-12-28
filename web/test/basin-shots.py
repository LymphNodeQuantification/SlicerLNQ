"""Draw the components that the basins split (web/test/basin-eval.ts --dump): for each one, the axial
and coronal slice through its busiest seam, CT with every finding outlined in its own colour, and
the model's probability (log10-odds) beside it. Local only: writes PNGs to --out.

    qc-venv/bin/python -I web/test/basin-shots.py --dump splits.json --out DIR [--max 8]
"""
import argparse, json, os
import numpy as np, SimpleITK as sitk
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--dump", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max", type=int, default=8)
ap.add_argument("--data", default=os.path.expanduser("~/lnq-data/idc/ct_lymph_nodes"))
ap.add_argument("--payloads", default=os.path.expanduser("~/lnq-data/web-payloads/ct_lymph_nodes/v1"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
COLORS = [(255, 80, 80), (80, 200, 255), (255, 220, 60), (120, 255, 120), (255, 120, 255), (255, 160, 60),
          (160, 160, 255), (60, 255, 220), (255, 255, 255), (200, 120, 60)]
items = json.load(open(a.dump))
items.sort(key=lambda d: -d["ml"])
cache = {}


def load(case, model):
    if case not in cache:
        ct = sitk.ReadImage(f"{a.data}/nrrd/{case}_0000.nrrd")
        cache.clear()
        cache[case] = {"ct": sitk.GetArrayFromImage(ct).astype(np.float32), "sp": ct.GetSpacing()}
    c = cache[case]
    if model not in c:
        meta = json.load(open(f"{a.payloads}/{case}/meta.json"))
        f = [m["file"] for m in meta["models"] if m["anatomy"] == model][0]
        q = sitk.GetArrayFromImage(sitk.ReadImage(f"{a.payloads}/{case}/{f}")).astype(np.float64)
        p = np.where(q > 0, 10 ** ((q - 1) / (65534 / 8) - 8), 1e-9)
        p = np.minimum(p, 1 - 1e-7)
        c[model] = np.log10(p / (1 - p))
    return c


def panel(img2d, lab2d, groups, scale, aspect, prob=False):
    if prob:
        v = np.clip((img2d + 6) / 9, 0, 1)          # log10-odds -6 .. 3
        rgb = np.stack([v * 255, (v ** 2) * 200, (1 - v) * 120], -1)
    else:
        v = np.clip((img2d - (40 - 200)) / 400, 0, 1) * 255
        rgb = np.stack([v, v, v], -1)
    h, w = img2d.shape
    big = Image.fromarray(rgb.astype(np.uint8)).resize((int(w * scale), int(h * scale * aspect)), Image.NEAREST)
    d = ImageDraw.Draw(big)
    sx, sy = scale, scale * aspect
    for gi in range(len(groups)):
        m = lab2d == gi + 1
        col = COLORS[gi % len(COLORS)]
        # boundary edges between a voxel of this group and a voxel not in it
        ys, xs = np.nonzero(m)
        for y, x in zip(ys, xs):
            if x == 0 or not m[y, x - 1]: d.line([(x * sx, y * sy), (x * sx, (y + 1) * sy)], col, 2)
            if x == w - 1 or not m[y, x + 1]: d.line([((x + 1) * sx, y * sy), ((x + 1) * sx, (y + 1) * sy)], col, 2)
            if y == 0 or not m[y - 1, x]: d.line([(x * sx, y * sy), ((x + 1) * sx, y * sy)], col, 2)
            if y == h - 1 or not m[y + 1, x]: d.line([(x * sx, (y + 1) * sy), ((x + 1) * sx, (y + 1) * sy)], col, 2)
    return big


for n, it in enumerate(items[: a.max]):
    c = load(it["case"], it["model"])
    ct, sp, lo = c["ct"], c["sp"], c[it["model"]]
    dz, dy, dx = ct.shape
    allv = np.concatenate([np.array(g["voxels"], np.int64) for g in it["groups"]])
    z, r = np.divmod(allv, dx * dy); y, x = np.divmod(r, dx)
    seams = np.concatenate([np.array(g["seam"], np.int64) for g in it["groups"]] + [np.zeros(0, np.int64)])
    if seams.size:
        sz, sr = np.divmod(seams, dx * dy); sy_, sx_ = np.divmod(sr, dx)
        cz = int(np.bincount(sz).argmax()); cy = int(np.median(sy_[sz == cz])); cxx = int(np.median(sx_[sz == cz]))
    else:
        cz, cy, cxx = int(np.median(z)), int(np.median(y)), int(np.median(x))
    pad = 12
    x0, x1 = max(0, x.min() - pad), min(dx, x.max() + pad + 1)
    y0, y1 = max(0, y.min() - pad), min(dy, y.max() + pad + 1)
    z0, z1 = max(0, z.min() - pad // 2), min(dz, z.max() + pad // 2 + 1)
    lab = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.int16)
    for gi, g in enumerate(it["groups"]):
        v = np.array(g["voxels"], np.int64)
        gz, gr = np.divmod(v, dx * dy); gy, gx = np.divmod(gr, dx)
        lab[gz - z0, gy - y0, gx - x0] = gi + 1
    scale = max(2.0, min(6.0, 360 / max(x1 - x0, y1 - y0)))
    ax = [panel(ct[cz, y0:y1, x0:x1], lab[cz - z0], it["groups"], scale, sp[1] / sp[0]),
          panel(lo[cz, y0:y1, x0:x1], lab[cz - z0], it["groups"], scale, sp[1] / sp[0], True)]
    co = [panel(ct[z0:z1, cy, x0:x1], lab[:, cy - y0, :], it["groups"], scale, sp[2] / sp[0]),
          panel(lo[z0:z1, cy, x0:x1], lab[:, cy - y0, :], it["groups"], scale, sp[2] / sp[0], True)]
    tiles = ax + co
    W = sum(t.width for t in tiles) + 10 * 3
    H = max(t.height for t in tiles) + 26
    sheet = Image.new("RGB", (W, H), (20, 20, 20))
    xo = 0
    for t in tiles:
        sheet.paste(t, (xo, 26)); xo += t.width + 10
    ImageDraw.Draw(sheet).text((4, 6), f"{it['case']} {it['model']} component {it['ml']} mL -> " +
        ", ".join(f"{g['ml']}" for g in it["groups"]) + f" mL   axial z={cz} | coronal y={cy}   (CT, log-odds)", (230, 230, 230))
    p = os.path.join(a.out, f"split-{n:02d}-{it['case']}-{it['model']}.png")
    sheet.save(p)
    print(p)
