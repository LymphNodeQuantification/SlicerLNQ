"""A session's action log as a folder a browser can play back.

The log (oplog.py) already holds every action and what was on the screen after it. What a
viewer still needs is the CT of each case, and the folder has to stand by itself so it can be
copied to another machine or served as plain files. So this writes

    session.json     the log's own meta, plus "logs" (the files to read, in order) and
                     "cases": {id: {"ct": "ct/<id>.nrrd", "shape", "spacing", "truth"?}}
    log/*.ops.jsonl  the entries, unchanged, for the chosen cases and for the session
    blobs/           only the blobs those entries refer to
    ct/<id>.nrrd     int16, gzip, the CT's own grid

`truth` adds the ground-truth nodes of each case (a voxel-set blob), where the session has
them. That is the robot's answer key, shown as its own layer: a person's session has none.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from .oplog import OpLog, PER_FILE


def _refs(obj, out):
    if isinstance(obj, dict):
        if isinstance(obj.get("hash"), str):
            out.add(obj["hash"])
        for v in obj.values():
            _refs(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _refs(v, out)
    return out


def write_ct(src, dst):
    if src.endswith(".npz"):
        # the phantom: no file SimpleITK reads, so write one from the array
        from . import volio

        arr, spacing = volio.read_volume(src)
        volio.write_volume(dst, np.asarray(arr).astype(np.int16), spacing)
        return
    import SimpleITK as sitk

    img = sitk.ReadImage(src)
    if img.GetPixelID() != sitk.sitkInt16:
        img = sitk.Cast(sitk.Clamp(img, img.GetPixelID(), -32768, 32767), sitk.sitkInt16)
    sitk.WriteImage(img, dst, useCompression=True)


def export(session, out, cases=None, max_cases=None, truth=False, log=print):
    src = OpLog(os.path.join(session.root, "oplog"))
    entries = src.entries()
    visited = []
    for e in entries:
        if e["op"]["cmd"] == "open" and e["op"]["id"] not in visited:
            visited.append(e["op"]["id"])
    chosen = [c for c in (cases or visited) if c in visited]
    if max_cases:
        chosen = chosen[:int(max_cases)]
    keep = [e for e in entries if e["op"]["id"] in chosen or e["op"]["id"] == "session"
            or e["op"]["cmd"] in ("metric", "model")]
    os.makedirs(os.path.join(out, "ct"), exist_ok=True)
    dst = OpLog(out, name=src.meta.get("name", ""))
    for name in os.listdir(os.path.join(out, "log")):
        os.remove(os.path.join(out, "log", name))
    logs = []
    for i in range(0, len(keep), PER_FILE):
        name = f"log/{i // PER_FILE:04d}.ops.jsonl"
        with open(os.path.join(out, name), "w") as f:
            for e in keep[i:i + PER_FILE]:
                f.write(json.dumps(e, separators=(",", ":")) + "\n")
        logs.append(name)
    for h in sorted(_refs(keep, set())):
        if not os.path.exists(os.path.join(out, "blobs", h)):
            shutil.copyfile(os.path.join(src.root, "blobs", h), os.path.join(out, "blobs", h))
    info = {}
    shapes = {e["op"]["id"]: e["data"] for e in keep if e["op"]["cmd"] == "open"}
    for i, case_id in enumerate(chosen):
        c = session.cases[case_id]
        path = os.path.join(out, "ct", f"{case_id}.nrrd")
        if not os.path.exists(path):
            write_ct(c["ct"], path)
        info[case_id] = {"ct": f"ct/{case_id}.nrrd", "shape": shapes[case_id]["shape"],
                         "spacing": shapes[case_id]["spacing"], "patient": c.get("patient")}
        if truth and c.get("gt"):
            from . import volio

            gt, _ = volio.read_volume(c["gt"])
            info[case_id]["truth"] = dst.voxels(np.flatnonzero(np.asarray(gt).reshape(-1) > 0))
        log(f"  {i + 1}/{len(chosen)} {case_id}")
    meta = dict(src.meta, logs=logs, cases=info, order=chosen, entries=len(keep),
                source=session.root)
    with open(os.path.join(out, "session.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta
