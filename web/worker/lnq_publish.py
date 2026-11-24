#!/usr/bin/env python3
"""Publish LNQ review payloads for the browser: per-anatomy, native-resolution crops.

Why crops and not a global resample
-----------------------------------
A whole IDC ct_lymph_nodes CT is 512x512x~660 int16 -- 168 MB gzipped on disk, and
SlicerLive's NRRD reader inflates everything to Float32, so a single case would cost
~700 MB in the tab before the probability map (another ~276 MB on disk). Not viable.

The spine example (SlicerLive examples/spine/worker/zarr_worker.py) solves its version of
this by resampling the whole volume to 1.5 mm and 4 mm grids. That is wrong for LNQ:
lymph-node short-axis measurement is the actual clinical readout and nodes are routinely
sub-centimetre, so throwing away in-plane resolution throws away the measurement.

Instead: one payload per (case, anatomy), cropped to that anatomy's labels plus a margin,
at native resolution. Measured on MED_LYMPH_{001,002,010} this is 7-17 MB per payload --
about 1% of the full volume -- with no resolution loss at all.

A crop alone turned out not to be enough: a reviewer needs the whole scan to orient before
judging a node, so each payload also carries `ct_full.nrrd` -- the ENTIRE CT, downsampled to
a coarse isotropic grid. That is cheap (a few MB) because context does not need resolution,
while the measurement does. The viewer shows the full CT as the slice background and the
native-resolution labels on top; SliceRenderer's label layer carries its own ijk->RAS, so the
two grids coexist without resampling either one.

Layout written
--------------
    <out>/<case_id>/<anatomy>/ct_full.nrrd  whole CT, coarse    (int16, gzip)
                              ct.nrrd     cropped CT            (int16, gzip)
                              gt.nrrd     ground-truth label    (uint8, gzip; if present)
                              pred.nrrd   model label           (uint8, gzip)
                              prob.nrrd   model probability     (float32, gzip; if present)
                              meta.json   geometry + provenance

`meta.json` is written last and its presence marks the payload complete, so a run is
resumable by re-running -- the same convention zarr_worker.py uses.
"""
import argparse, glob, hashlib, json, os, sys, time

import SimpleITK as sitk
import numpy as np

# Slice-view CT preset LNQReview defaults to (LNQReview.py CT-Abdomen).
DEFAULT_WINDOW, DEFAULT_LEVEL = 350.0, 40.0


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ijk_to_ras(img):
    """Row-major 4x4 ijk->RAS for a SimpleITK image.

    SimpleITK reports LPS (it follows the DICOM/ITK convention); RAS negates x and y.
    This mirrors render/nrrd.ts, which derives the same matrix from the NRRD header --
    the numbers are cross-checked against it in web/test/.
    """
    d = np.array(img.GetDirection()).reshape(3, 3)   # columns = i,j,k axes in LPS mm
    sp = np.array(img.GetSpacing())
    org = np.array(img.GetOrigin())
    flip = np.array([-1.0, -1.0, 1.0])               # LPS -> RAS
    m = np.eye(4)
    m[:3, :3] = (d * sp) * flip[:, None]
    m[:3, 3] = org * flip
    return [float(v) for v in m.flatten()]


def crop(img, lo, hi):
    """Crop by inclusive bounds given in (x,y,z) index order.

    SimpleITK images are indexed [x, y, z] -- the reverse of the numpy array you get from
    GetArrayFromImage, which is (z, y, x). Getting this backwards silently transposes the
    volume and, because x and z here are both plausible sizes, produces a crop that looks
    superficially fine. Slicing updates the origin, so the cropped image keeps valid
    physical geometry.
    """
    return img[int(lo[0]):int(hi[0]) + 1, int(lo[1]):int(hi[1]) + 1, int(lo[2]):int(hi[2]) + 1]


def resample_iso(img, mm, interp=sitk.sitkLinear, pixel_type=sitk.sitkInt16):
    """Resample a whole volume onto an isotropic `mm` grid, preserving physical extent.

    Only for the context view. The measurement path never goes through here -- lymph-node
    short-axis is the clinical readout and nodes are routinely sub-centimetre, so the
    cropped volumes stay at native resolution.
    """
    sp = img.GetSpacing()
    sz = img.GetSize()
    new_sz = [max(1, int(round(sz[i] * sp[i] / mm))) for i in range(3)]
    r = sitk.ResampleImageFilter()
    r.SetOutputSpacing([mm] * 3)
    r.SetSize(new_sz)
    r.SetOutputOrigin(img.GetOrigin())
    r.SetOutputDirection(img.GetDirection())
    r.SetInterpolator(interp)
    r.SetDefaultPixelValue(-1024)          # air, so padding reads as background not tissue
    return sitk.Cast(r.Execute(img), pixel_type)


def same_grid(a, b, tol=1e-4):
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=tol)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=tol)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=tol))


def write(img, path, pixel_type=None):
    if pixel_type is not None:
        img = sitk.Cast(img, pixel_type)
    w = sitk.ImageFileWriter()
    w.SetFileName(path)
    w.UseCompressionOn()          # NRRD 'encoding: gzip' -- what render/nrrd.ts accepts
    w.Execute(img)
    return os.path.getsize(path)


def publish_case_anatomy(data_root, out_root, case_id, anatomy, pad, force=False, full_mm=3.0):
    pred_p = f"{data_root}/predictions/{anatomy}/{case_id}.nrrd"
    prob_p = f"{data_root}/predictions/{anatomy}/{case_id}-prob.nrrd"
    ct_p = f"{data_root}/nrrd/{case_id}_0000.nrrd"
    gt_p = f"{data_root}/nrrd/{case_id}.nrrd"

    if not os.path.exists(pred_p) or not os.path.exists(ct_p):
        return None, "missing ct or prediction"

    dest = f"{out_root}/{case_id}/{anatomy}"
    if os.path.exists(f"{dest}/meta.json") and not force:
        return None, "done"

    ct = sitk.ReadImage(ct_p)
    pred = sitk.ReadImage(pred_p)
    if not same_grid(ct, pred):
        # Never silently resample: a geometry mismatch here would mean the overlay is a
        # lie, and that is exactly the failure this pipeline exists to avoid.
        return None, (f"grid mismatch ct{ct.GetSize()}{tuple(round(s,4) for s in ct.GetSpacing())}"
                      f" vs pred{pred.GetSize()}{tuple(round(s,4) for s in pred.GetSpacing())}")

    pred_a = sitk.GetArrayFromImage(pred)            # (z,y,x)
    nz = np.argwhere(pred_a > 0)

    gt = None
    if os.path.exists(gt_p):
        g = sitk.ReadImage(gt_p)
        if same_grid(ct, g):
            gt = g
            gt_nz = np.argwhere(sitk.GetArrayFromImage(g) > 0)
            if gt_nz.size:
                # Crop to the union so a missed node (GT present, prediction absent) is
                # still visible -- the false negatives are the point of review.
                nz = np.vstack([nz, gt_nz]) if nz.size else gt_nz

    if nz.size == 0:
        return None, "empty (no prediction and no ground truth)"

    shape = np.array(pred_a.shape)                    # (z,y,x)
    lo_zyx = np.maximum(nz.min(0) - pad, 0)
    hi_zyx = np.minimum(nz.max(0) + pad, shape - 1)
    lo = lo_zyx[::-1]                                 # -> (x,y,z) for sitk indexing
    hi = hi_zyx[::-1]

    os.makedirs(dest, exist_ok=True)
    ct_c = crop(ct, lo, hi)
    ct_full = resample_iso(ct, full_mm)
    files = {"ct_full": write(ct_full, f"{dest}/ct_full.nrrd", sitk.sitkInt16),
             "ct": write(ct_c, f"{dest}/ct.nrrd", sitk.sitkInt16),
             "pred": write(crop(pred, lo, hi), f"{dest}/pred.nrrd", sitk.sitkUInt8)}
    if gt is not None:
        files["gt"] = write(crop(gt, lo, hi), f"{dest}/gt.nrrd", sitk.sitkUInt8)
    if os.path.exists(prob_p):
        prob = sitk.ReadImage(prob_p)
        if same_grid(ct, prob):
            files["prob"] = write(crop(prob, lo, hi), f"{dest}/prob.nrrd", sitk.sitkFloat32)

    meta = {
        "case_id": case_id,
        "anatomy": anatomy,
        "dims": list(ct_c.GetSize()),                       # nx, ny, nz
        "spacing": [float(s) for s in ct_c.GetSpacing()],
        "ijkToRAS": ijk_to_ras(ct_c),                       # of the CROP, not the original
        "cropOriginIJK": [int(v) for v in lo],              # offset into the source volume
        "sourceDims": list(ct.GetSize()),
        # The context volume: whole scan, coarse grid, its own geometry.
        "full": {
            "dims": list(ct_full.GetSize()),
            "spacing": [float(v) for v in ct_full.GetSpacing()],
            "ijkToRAS": ijk_to_ras(ct_full),
            "mm": full_mm,
        },
        "window": DEFAULT_WINDOW,
        "level": DEFAULT_LEVEL,
        "files": {k: {"name": f"{k}.nrrd", "bytes": v} for k, v in files.items()},
        "source": {
            "ct": {"path": ct_p, "sha256": sha256(ct_p)},
            "pred": {"path": pred_p, "sha256": sha256(pred_p)},
        },
        "generator": "SlicerLNQ/web/worker/lnq_publish.py",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if gt is not None:
        meta["source"]["gt"] = {"path": gt_p, "sha256": sha256(gt_p)}
    with open(f"{dest}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return meta, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", default=os.path.expanduser("~/lnq-data/idc/ct_lymph_nodes"))
    ap.add_argument("--out", default=os.path.expanduser("~/lnq-data/web-payloads"))
    ap.add_argument("--case", action="append", help="case id; repeatable. default: all")
    ap.add_argument("--anatomy", action="append", help="model dir; repeatable. default: all")
    ap.add_argument("--pad", type=int, default=20, help="margin in voxels (default 20)")
    ap.add_argument("--full-mm", type=float, default=3.0, dest="full_mm",
                    help="isotropic mm for the whole-CT context volume (default 3.0)")
    ap.add_argument("--force", action="store_true", help="republish even if meta.json exists")
    a = ap.parse_args()

    cases = a.case or sorted(
        os.path.basename(p)[:-len("_0000.nrrd")]
        for p in glob.glob(f"{a.data_root}/nrrd/*_0000.nrrd"))
    anatomies = a.anatomy or sorted(
        os.path.basename(d) for d in glob.glob(f"{a.data_root}/predictions/*") if os.path.isdir(d))

    print(f"{len(cases)} case(s) x {len(anatomies)} anatomy(ies) -> {a.out}")
    total = 0
    for cid in cases:
        for an in anatomies:
            t0 = time.time()
            meta, status = publish_case_anatomy(a.data_root, a.out, cid, an, a.pad, a.force, a.full_mm)
            if meta:
                mb = sum(f["bytes"] for f in meta["files"].values()) / 1e6
                total += mb
                print(f"  {cid:16} {an:20} {status:6} "
                      f"{tuple(meta['dims'])} {mb:6.1f} MB  {time.time()-t0:4.1f}s")
            elif status not in ("done",):
                print(f"  {cid:16} {an:20} skip   {status}")
    print(f"published {total:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
