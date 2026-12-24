"""Start-up cases: full segmentations made with any tool, recorded as a reader's answers.

A model that has never seen the target shows nothing worth a yes or a no, so the first few
cases have to be segmented completely. This turns such a segmentation into the same events the
Slicer module writes when she paints every node and ticks Complete: one "paint" per connected
node, then "complete". From there the case is like any other: its labels are derived from the
log, it can be reopened and corrected, and every answer names who gave it.
"""
from __future__ import annotations

import os

import numpy as np

from . import candidates as C
from . import volio

EXTENSIONS = (".nrrd", ".nii.gz", ".nii", ".npz")


def import_case(session, case_id, label_path, user, complete=True):
    """Record one segmentation. Returns the number of nodes. The case must have no answers yet
    and the segmentation must be on the CT's own voxel grid."""
    if case_id not in session.cases:
        raise KeyError(f"{case_id} is not a case of this session")
    if session.events(case_id):
        raise ValueError(f"{case_id} already has answers; it was not changed")
    seg, _ = volio.read_volume(label_path)
    ct, _ = volio.read_volume(session.cases[case_id]["ct"])
    if seg.shape != ct.shape:
        raise ValueError(f"{case_id}: segmentation is {seg.shape}, the CT is {ct.shape}")
    lab, n = C.label_components(seg > 0)
    flat = lab.reshape(-1)
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(1, n + 2))
    source = os.path.basename(label_path)
    for k in range(n):
        voxels = np.sort(order[bounds[k]:bounds[k + 1]]).astype(np.int64)
        session.append_event(case_id, {"verb": "paint", "value": 1, "user": user,
                                       "question": None, "source": source}, voxels=voxels)
    if complete:
        session.append_event(case_id, {"verb": "complete", "user": user, "source": source})
    return n


def import_folder(session, folder, user, complete=True, log=print):
    """Import every file in `folder` named after a case of the session. Returns
    {case_id: nodes}; cases that already have answers are reported and left alone."""
    done = {}
    for name in sorted(os.listdir(folder)):
        ext = next((e for e in EXTENSIONS if name.endswith(e)), None)
        case_id = name[:-len(ext)] if ext else None
        if case_id not in session.cases:
            continue
        try:
            done[case_id] = import_case(session, case_id, os.path.join(folder, name), user,
                                        complete=complete)
            log(f"{case_id}: {done[case_id]} nodes")
        except ValueError as e:
            log(f"skipped: {e}")
    return done
