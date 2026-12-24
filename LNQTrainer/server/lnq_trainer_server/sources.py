"""Where could a reader's first candidates come from? Measured against the truth.

Before the model has learned anything, something else has to put outlines on the screen for
her to judge. This scores the options on cases with full ground truth, node by node:

    model       the starting network's own faint output (what "review" mode judges today)
    finder      the blob finder (finder.py): no training, no weights
    click       nnInteractive from one click in the node, then from one and two corrections
    box         nnInteractive from a box around the node on one slice, then two corrections

For a picture (model, finder) the question per true node is: is there a threshold at which
the component around the node's strongest voxel matches it? That is what the extent slider
can reach. Also counted: how many candidates she would have to look through at a level that
reaches most nodes, since every one that is not a node costs her a look.

For nnInteractive the question is the overlap after each click. The clicks are the standard
simulated ones: first the node's centre, then the centre of the largest error (inside the
node if missed, outside if spilled).

Results are per node, with its short axis, so they can be read by size.
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import candidates as C
from . import codec
from . import evaluate
from . import prompt
from . import volio

LEVELS = [codec.code(p) for p in (1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.35, 0.5,
                                  0.65, 0.8, 0.9, 0.97)]


def best_extent(codes, node, levels=LEVELS):
    """(dice, level) of the threshold whose component around the node's strongest voxel
    overlaps the node best. (0, None) where the picture is silent."""
    flat = codes.reshape(-1)
    peak = node[int(np.argmax(flat[node]))]
    peak_code = int(flat[peak])
    if peak_code == 0:
        return 0.0, None
    seed = np.unravel_index(int(peak), codes.shape)
    best = (0.0, None)
    too_big = node.size * 20 + 1
    for level in sorted(levels, reverse=True):
        if level > peak_code:
            continue
        comp = C.grow(codes, seed, level, limit=too_big)
        if comp is None:
            break
        dice = 2.0 * np.intersect1d(comp, node, assume_unique=True).size / (comp.size + node.size)
        if dice > best[0]:
            best = (float(dice), int(level))
    return best


def count_candidates(codes, gt_lab, level, voxel_ml, min_ml=0.02, max_ml=50.0):
    """(candidates, of which touch a true node) at one threshold, node-sized ones only."""
    lab, n = C.label_components(codes >= level)
    if n == 0:
        return 0, 0
    size = np.bincount(lab.reshape(-1), minlength=n + 1) * voxel_ml
    ok = (size >= min_ml) & (size <= max_ml)
    ok[0] = False
    hit = np.zeros(n + 1, dtype=bool)
    hit[np.unique(lab[gt_lab > 0])] = True
    return int(ok.sum()), int((ok & hit).sum())


def score_picture(codes, gt_lab, short, spacing):
    voxel_ml = float(np.prod(spacing)) / 1000.0
    flat_gt = gt_lab.reshape(-1)
    rows = []
    for g in range(1, int(gt_lab.max()) + 1):
        node = np.flatnonzero(flat_gt == g)
        if node.size == 0:
            continue
        dice, level = best_extent(codes, node)
        rows.append({"node": g, "short_mm": float(short[g]), "ml": node.size * voxel_ml,
                     "dice": dice, "level": level})
    # the lowest threshold that half of the reachable nodes needed: what she would browse at
    used = sorted(r["level"] for r in rows if r["level"] is not None and r["dice"] >= 0.3)
    browse = used[len(used) // 2] if used else None
    counts = {}
    if browse is not None:
        n, hit = count_candidates(codes, gt_lab, browse, voxel_ml)
        counts = {"level": browse, "p": codec.p_lo(browse), "candidates": n, "on_a_node": hit}
    return rows, counts


def score_clicks(clicker, ct, gt_lab, short, spacing, clicks=3, max_nodes=None, first="click",
                 set_image=True):
    """first="click": a click in the node's centre. first="box": a box around it on one axial
    slice. Either way the later interactions are corrective clicks. Overlap and seconds after
    each of `clicks` interactions (a node that needs no more keeps its last overlap)."""
    voxel_ml = float(np.prod(spacing)) / 1000.0
    if set_image:
        clicker.set_image(ct)
    rows = []
    labels = [g for g in range(1, int(gt_lab.max()) + 1) if (gt_lab == g).any()]
    for g in labels[:max_nodes]:
        truth = gt_lab == g
        dices, seconds = [], []
        t0 = time.perf_counter()
        for _, mask in prompt.simulate(clicker, truth, first=first, corrections=clicks - 1,
                                       good=2.0):
            seconds.append(time.perf_counter() - t0)
            dices.append(float(evaluate.voxel_dice(mask, truth)))
            t0 = time.perf_counter()
        while len(dices) < clicks:
            dices.append(dices[-1])
            seconds.append(0.0)
        rows.append({"node": g, "short_mm": float(short[g]), "ml": int(truth.sum()) * voxel_ml,
                     "dice": dices, "seconds": seconds})
    return rows


def run(session, case_ids, backbone=None, device="cpu", use_finder=True, clicker=None,
        max_nodes=None, log=print):
    """Score every source on the given cases. Returns {"cases": [...], "summary": {...}}."""
    from . import finder

    out = []
    for i, case_id in enumerate(case_ids):
        c = session.cases[case_id]
        ct, spacing = volio.read_volume(c["ct"])
        gt_lab, short, _ = evaluate.true_nodes(c["gt"])
        row = {"case": case_id, "nodes": int(gt_lab.max()), "sources": {}}
        if backbone is not None:
            t0 = time.perf_counter()
            w, b = backbone.head_init()
            codes = codec.codes_from_logits(backbone.embed(ct, spacing).project(w, b))
            nodes, counts = score_picture(codes, gt_lab, short, spacing)
            row["sources"]["model"] = {"nodes": nodes, "browse": counts,
                                       "seconds": time.perf_counter() - t0}
        if use_finder:
            t0 = time.perf_counter()
            codes = finder.codes(ct, spacing, device)
            took = time.perf_counter() - t0
            nodes, counts = score_picture(codes, gt_lab, short, spacing)
            row["sources"]["finder"] = {"nodes": nodes, "browse": counts, "seconds": took}
        if clicker is not None:
            row["sources"]["click"] = {"nodes": score_clicks(clicker, ct, gt_lab, short, spacing,
                                                             max_nodes=max_nodes)}
            row["sources"]["box"] = {"nodes": score_clicks(clicker, ct, gt_lab, short, spacing,
                                                           max_nodes=max_nodes, first="box",
                                                           set_image=False)}
        out.append(row)
        log(f"  {i + 1}/{len(case_ids)} {case_id}: {row['nodes']} nodes  " + "  ".join(
            f"{k} {_reach(v['nodes']):.0%}" for k, v in row["sources"].items()))
    return {"cases": out, "summary": summarise(out)}


def _reach(nodes, at=0.5):
    """Share of nodes outlined at least this well (for clicks: after the last click)."""
    if not nodes:
        return 0.0
    d = [n["dice"][-1] if isinstance(n["dice"], list) else n["dice"] for n in nodes]
    return float(np.mean([x >= at for x in d]))


def summarise(cases):
    """By source and node size: how many nodes, median overlap, share reached at 0.5 and 0.7."""
    bands = (("under 10 mm", 0, 10), ("10 to 15 mm", 10, 15), ("15 mm and over", 15, 1e9),
             ("all", 0, 1e9))
    summary = {}
    for source in sorted({s for c in cases for s in c["sources"]}):
        nodes = [n for c in cases for n in c["sources"].get(source, {}).get("nodes", [])]
        steps = 1 if not nodes or not isinstance(nodes[0]["dice"], list) else len(nodes[0]["dice"])
        rows = []
        for name, lo, hi in bands:
            part = [n for n in nodes if lo <= n["short_mm"] < hi]
            for k in range(steps):
                d = [n["dice"][k] if steps > 1 else n["dice"] for n in part]
                rows.append({"size": name, "clicks": k + 1 if steps > 1 else None,
                             "nodes": len(part),
                             "median_dice": float(np.median(d)) if d else None,
                             "reach_0.5": float(np.mean([x >= 0.5 for x in d])) if d else None,
                             "reach_0.7": float(np.mean([x >= 0.7 for x in d])) if d else None})
        entry = {"by_size": rows}
        browse = [c["sources"][source].get("browse") for c in cases if source in c["sources"]]
        browse = [b for b in browse if b]
        if browse:
            entry["candidates_per_case"] = float(np.mean([b["candidates"] for b in browse]))
            entry["of_which_on_a_node"] = float(np.mean([b["on_a_node"] for b in browse]))
        secs = [s for c in cases for n in c["sources"].get(source, {}).get("nodes", [])
                if isinstance(n.get("seconds"), list) for s in n["seconds"] if s > 0]
        if secs:
            entry["seconds_per_click"] = float(np.median(secs))
        summary[source] = entry
    return summary


def write(result, path):
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
