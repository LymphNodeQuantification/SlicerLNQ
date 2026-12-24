"""Scoring a probability picture against a set of node labels.

The robot and the benchmark score against full ground truth. The engine uses the same measures
for the "first look": what the model showed on a case before she touched it, against what she
then certified. That needs no ground truth and no held-out cases, and it is the learning curve
a real reader gets."""
from __future__ import annotations

import numpy as np

from . import candidates as C
from . import codec
from . import volio


def voxel_dice(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    denom = pred.sum() + gt.sum()
    return 1.0 if denom == 0 else float(2.0 * (pred & gt).sum() / denom)


def node_counts(pred, gt):
    """Node-level hits: a true node is found if any predicted voxel touches it; a predicted
    component with no true voxel is a false positive. Returns (tp, fp, fn)."""
    gt_lab, n_gt = C.label_components(gt.astype(bool))
    pr_lab, n_pr = C.label_components(pred.astype(bool))
    found = np.unique(gt_lab[pred.astype(bool)])
    tp = int((found > 0).sum())
    hit = np.unique(pr_lab[gt.astype(bool)])
    fp = n_pr - int((hit > 0).sum())
    return tp, fp, n_gt - tp


def score_case(codes, gt, level, spacing):
    pred = codes >= level
    tp, fp, fn = node_counts(pred, gt)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    return {"dice": voxel_dice(pred, gt), "tp": tp, "fp": fp, "fn": fn,
            "pred_ml": float(pred.sum()) * voxel_ml, "gt_ml": float(gt.sum()) * voxel_ml}


_NODES = {}


def nodes(mask, spacing):
    """(label volume, short-axis mm per label) of a node mask. Short axis is the smallest
    equivalent-ellipsoid diameter, as in the LNQ Annotate payloads."""
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(np.asarray(mask > 0, dtype=np.uint8))
    img.SetSpacing((float(spacing[2]), float(spacing[1]), float(spacing[0])))
    cc = sitk.ConnectedComponent(img, True)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)
    short = np.zeros(max(stats.GetLabels(), default=0) + 1, dtype=np.float32)
    for label in stats.GetLabels():
        short[label] = min(stats.GetEquivalentEllipsoidDiameter(label))
    return sitk.GetArrayFromImage(cc), short


def true_nodes(path):
    """(label volume, short-axis mm per node, spacing) for a ground-truth file, computed once."""
    if path not in _NODES:
        gt, spacing = volio.read_volume(path)
        _NODES[path] = nodes(gt, spacing) + (spacing,)
    return _NODES[path]


def compare(codes, mask, level, spacing):
    """Score one picture against one node mask: Dice, node hits and misses, volumes, and how
    many of the nodes that count under response criteria were found."""
    lab, short = nodes(mask, spacing)
    row = score_case(codes, lab > 0, level, spacing)
    found = np.zeros(len(short), dtype=bool)
    found[np.unique(lab[codes >= level])] = True
    found[0] = False
    for s in SIZES_MM:
        big = short >= s
        row[f"n_{int(s)}mm"] = int(big.sum())
        row[f"hit_{int(s)}mm"] = int((big & found).sum())
    return row


SIZES_MM = (10.0, 15.0)     # short axis: pathological by size, and RECIST 1.1 target lesion


def evaluate(engine, case_ids, p=0.5, raw=False):
    """Mean voxel Dice, pooled node-level F1 and relative volume error over cases, plus
    sensitivity for the nodes that count under response criteria (short axis >= 10 and 15 mm).
    raw=True scores the backbone's own output instead of the live head's."""
    level = codec.code(p)
    rows = []
    hit = {s: 0 for s in SIZES_MM}
    total = {s: 0 for s in SIZES_MM}
    for case_id in case_ids:
        lab, short, spacing = true_nodes(engine.session.cases[case_id]["gt"])
        codes = engine.predict(case_id, raw=raw)
        rows.append(score_case(codes, lab > 0, level, spacing))
        found = np.zeros(len(short), dtype=bool)
        found[np.unique(lab[codes >= level])] = True
        for s in SIZES_MM:
            big = short >= s
            total[s] += int(big.sum())
            hit[s] += int((big & found).sum())
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    vol_err = float(np.mean([abs(r["pred_ml"] - r["gt_ml"]) / max(r["gt_ml"], 1e-6)
                             for r in rows])) if rows else 0.0
    out = {"dice": float(np.mean([r["dice"] for r in rows])) if rows else 0.0,
           "node_f1": float(f1), "tp": tp, "fp": fp, "fn": fn, "volume_error": vol_err,
           "cases": len(rows)}
    for s in SIZES_MM:
        out[f"sens_{int(s)}mm"] = hit[s] / total[s] if total[s] else None
        out[f"n_{int(s)}mm"] = total[s]
    return out
