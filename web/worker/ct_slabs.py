#!/usr/bin/env python3
"""Encode each payload case's CT as LNQ CT slabs (codec lnq-ctslab-1), for LNQ Annotate to
download fast and show progressively (Steve, 2026-12-26).

The CT (gzip NRRD, int16) is cut into slabs of 16 axial slices. Each slab is its own gzip
member, so the browser can fetch any slab with an HTTP range request and decode it alone, and
show its slices while the rest arrive. Inside a slab, losslessly:

    D[z]  = v[z] - v[z-1]                 the difference from the slice below (D[0] = v[0]),
                                          int16 arithmetic (wrapping), so any values round-trip
    p     = MED(left, up, up-left) of D   the JPEG-LS predictor, within the slice:
                                          first row: left (0 at x = 0); first column: up
    r     = D - p  (int16, wrapping)
    u     = zigzag(r) = (r << 1) ^ (r >> 15) as uint16
    bytes = the low bytes of every u in the slab, then the high bytes; gzip level 6

On MED_LYMPH_001 that is 111 MB against 187 MB for the gzip NRRD (row differences alone: 131).
The file is the members back to back (it starts like a gzip file, so no server compresses it
again); the index lives in the case's meta.json:

    "ct": { ..., "slabs": { "file": "ct-slabs.bin", "codec": "lnq-ctslab-1", "slab": 16,
            "dims": [nx, ny, nz], "offsets": [0, ..., size], "size": ..., "sha256": ...,
            "range": [min HU, max HU], "source_size": <the NRRD's size> } }

Slab k holds slices [16k, min(16k + 16, nz)) and bytes [offsets[k], offsets[k+1]). The decoder
is web/annotate/ctslab.ts (parity: web/test/ctslab-parity.ts).

    PythonSlicer web/worker/ct_slabs.py --data ~/lnq-data/idc/ct_lymph_nodes \\
        --out ~/lnq-data/web-payloads/ct_lymph_nodes/v1 [--case MED_LYMPH_001 ...] [--force] [--jobs 4]

Re-run it after annotate_payloads.py rewrites a meta.json (that drops ct.slabs). Needs numpy.
"""
import argparse, glob, gzip, hashlib, json, os, sys, time, zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

CODEC = "lnq-ctslab-1"
SLAB = 16
FILE = "ct-slabs.bin"


def read_nrrd_int16(path):
    data = open(path, "rb").read()
    i = data.find(b"\n\n")
    head = data[:i].decode("latin-1").splitlines()
    f = {k.strip(): v.strip() for k, _, v in (l.partition(":") for l in head[1:] if ":" in l and not l.startswith("#"))}
    if f.get("type") not in ("short", "int16", "signed short", "int16_t", "short int", "signed short int"):
        raise ValueError(f"{path}: type {f.get('type')}, expected int16")
    if f.get("dimension") != "3":
        raise ValueError(f"{path}: dimension {f.get('dimension')}")
    nx, ny, nz = (int(x) for x in f["sizes"].split())
    body = data[i + 2:]
    enc = f.get("encoding", "raw")
    if enc in ("gzip", "gz"):
        body = gzip.decompress(body)
    elif enc != "raw":
        raise ValueError(f"{path}: encoding {enc}")
    dt = "<i2" if f.get("endian", "little") == "little" else ">i2"
    return np.frombuffer(body, dt).astype(np.int16).reshape(nz, ny, nx), (nx, ny, nz)


def wrap16(a):
    """int32 -> the same value modulo 2^16, as int32 in [-32768, 32767]."""
    return ((a + 32768) & 0xFFFF) - 32768


def encode_slab(v):
    """v: int16 [nz, ny, nx] -> the slab's gzip member (bytes)."""
    s = v.astype(np.int32)
    d = s.copy()
    d[1:] = wrap16(s[1:] - s[:-1])
    a = np.zeros_like(d); b = np.zeros_like(d); c = np.zeros_like(d)
    a[:, :, 1:] = d[:, :, :-1]
    b[:, 1:, :] = d[:, :-1, :]
    c[:, 1:, 1:] = d[:, :-1, :-1]
    mx, mn = np.maximum(a, b), np.minimum(a, b)
    p = np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))
    p[:, 0, :] = a[:, 0, :]
    p[:, 1:, 0] = b[:, 1:, 0]
    r = wrap16(d - p)
    u = (((r << 1) ^ (r >> 15)) & 0xFFFF).astype(np.uint16).ravel()
    planes = np.concatenate([(u & 0xFF).astype(np.uint8), (u >> 8).astype(np.uint8)])
    return gzip.compress(planes.tobytes(), compresslevel=6, mtime=0)


def build(data_root, out_root, case_id, force=False):
    dest = os.path.join(out_root, case_id)
    meta_p = os.path.join(dest, "meta.json")
    if not os.path.exists(meta_p):
        return case_id, "no meta.json"
    meta = json.load(open(meta_p))
    ct_p = f"{data_root}/nrrd/{case_id}_0000.nrrd"
    src_size = os.path.getsize(ct_p)
    old = meta.get("ct", {}).get("slabs")
    if old and not force and old.get("source_size") == src_size and os.path.exists(os.path.join(dest, old["file"])) \
            and os.path.getsize(os.path.join(dest, old["file"])) == old["size"]:
        return case_id, "done"
    t0 = time.time()
    v, dims = read_nrrd_int16(ct_p)
    if list(dims) != list(meta["grid"]["dims"]):
        return case_id, f"CT dims {dims} != payload grid {meta['grid']['dims']}"
    nz = dims[2]
    with ThreadPoolExecutor(4) as ex:                      # zlib releases the GIL
        members = list(ex.map(lambda z: encode_slab(v[z:z + SLAB]), range(0, nz, SLAB)))
    offsets = [0]
    for m in members:
        offsets.append(offsets[-1] + len(m))
    tmp = os.path.join(dest, FILE + ".part")
    h = hashlib.sha256()
    with open(tmp, "wb") as f:
        for m in members:
            f.write(m); h.update(m)
    os.replace(tmp, os.path.join(dest, FILE))
    meta["ct"]["slabs"] = {"file": FILE, "codec": CODEC, "slab": SLAB, "dims": list(dims), "offsets": offsets,
                           "size": offsets[-1], "sha256": h.hexdigest(), "range": [int(v.min()), int(v.max())],
                           "source_size": src_size}
    tmp = meta_p + ".part"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, meta_p)
    return case_id, f"{src_size / 1e6:.1f} -> {offsets[-1] / 1e6:.1f} MB ({len(members)} slabs, {time.time() - t0:.0f} s)"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="the cohort's data root (with nrrd/<case>_0000.nrrd)")
    ap.add_argument("--out", required=True, help="the payload root (with <case>/meta.json)")
    ap.add_argument("--case", nargs="*", help="only these cases (default: every case with a meta.json)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    data, out = os.path.expanduser(a.data), os.path.expanduser(a.out)
    cases = a.case or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(out, "*", "meta.json")))
    bad = 0
    with ProcessPoolExecutor(a.jobs) as ex:
        for case_id, msg in ex.map(build, [data] * len(cases), [out] * len(cases), cases, [a.force] * len(cases)):
            print(f"{case_id}: {msg}", flush=True)
            bad += not (msg == "done" or "->" in msg)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
