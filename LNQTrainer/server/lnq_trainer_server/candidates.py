"""Node candidates from a probability code volume: the things she is asked about.

Two kinds of question:
    contour   a component of the field at the display level (p >= 0.5): "is this a node?"
    whisper   a component at a much lower level, away from every contour: "did we miss one?"

Components are 26-connected, as in the LNQ Annotate payloads. Growth from a seed has no box and
no voxel cap; it stops only at the level set or the edge of the scan.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import labels as L

_FULL = np.ones((3, 3, 3), dtype=bool)

try:                                    # much faster on full-size CTs
    import cc3d
except ImportError:                     # pragma: no cover
    cc3d = None


def label_components(mask):
    """26-connected labelling of a boolean array -> (labels int32, count)."""
    if cc3d is not None:
        lab = cc3d.connected_components(mask.astype(np.uint8), connectivity=26)
        return lab.astype(np.int32, copy=False), int(lab.max())
    lab, n = ndimage.label(mask, structure=_FULL)
    return lab.astype(np.int32, copy=False), int(n)


def grow(codes, seed_zyx, level, limit=None):
    """Flat indices of the component of {codes >= level} containing the seed (empty if the
    seed itself is below the level).

    What the reader sees and answers is never capped. `limit` is for callers that only want
    to know whether the component is small: growth stops and None is returned once it is
    known to exceed that many voxels."""
    seed = np.asarray(seed_zyx, dtype=np.int64)
    shape = np.asarray(codes.shape)
    if codes[tuple(seed)] < level:
        return np.empty(0, dtype=np.int64)
    half = np.array([8, 16, 16])
    while True:
        lo = np.maximum(seed - half, 0)
        hi = np.minimum(seed + half + 1, shape)
        sub = codes[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] >= level
        lab, _ = ndimage.label(sub, structure=_FULL)
        comp = lab == lab[tuple(seed - lo)]
        if limit is not None and int(comp.sum()) > limit:
            return None
        # Grow the crop while the component reaches a face that is not the scan's own edge.
        clipped = False
        for ax in range(3):
            if lo[ax] > 0 and comp.take(0, axis=ax).any():
                clipped = True
            if hi[ax] < shape[ax] and comp.take(-1, axis=ax).any():
                clipped = True
        if not clipped:
            break
        half = half * 2
    z, y, x = np.nonzero(comp)
    return np.ravel_multi_index((z + lo[0], y + lo[1], x + lo[2]), codes.shape)


def peak_near(codes, seed_zyx, spacing, radius_mm=3.0):
    """The strongest voxel within radius_mm of a click, as (z, y, x)."""
    seed = np.asarray(seed_zyx, dtype=np.int64)
    r = np.maximum(np.ceil(radius_mm / np.asarray(spacing)).astype(np.int64), 1)
    lo = np.maximum(seed - r, 0)
    hi = np.minimum(seed + r + 1, codes.shape)
    sub = codes[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    zz, yy, xx = np.meshgrid(*[np.arange(lo[a], hi[a]) for a in range(3)], indexing="ij")
    d2 = sum(((g - seed[a]) * spacing[a]) ** 2 for a, g in enumerate((zz, yy, xx)))
    masked = np.where(d2 <= radius_mm ** 2, sub, 0)
    flat = int(np.argmax(masked))
    dz, dy, dx = np.unravel_index(flat, sub.shape)
    return (int(lo[0] + dz), int(lo[1] + dy), int(lo[2] + dx))


def find_questions(codes, state, spacing, level_display, level_whisper, min_ml=0.02,
                   max_questions=200, sample_n=128, passed=()):
    """Unanswered candidates in a case, largest first within each kind.

    passed: flat indices of seeds she looked at and left; a candidate holding one is not
    asked again.

    codes: uint16 volume. state: labels.LabelState. Returns a list of dicts with
    id, kind, level, seed [x, y, z], voxels, ml, bbox, peak_code, and `_sample`: up to
    sample_n flat voxel indices inside the candidate (for scoring; not sent to clients).
    """
    voxel_ml = float(np.prod(spacing)) / 1000.0
    min_voxels = max(1, int(np.ceil(min_ml / voxel_ml)))
    # Everything of interest is at or above the whisper level: work inside its bounding box.
    signal = codes >= min(level_display, level_whisper)
    box = _bbox(signal, pad=3)
    if box is None:
        return []
    lo = np.array([b.start for b in box])
    sub = codes[box]
    label = state.label[box]
    explicit = (label != L.UNLABELLED) & ~state.implicit[box]
    left = None
    if len(passed):
        zyx = np.stack(np.unravel_index(np.asarray(passed, dtype=np.int64), codes.shape), 1) - lo
        zyx = zyx[((zyx >= 0) & (zyx < np.array(sub.shape))).all(1)]
        if len(zyx):
            left = np.zeros(sub.shape, dtype=bool)
            left[tuple(zyx.T)] = True
    display = sub >= level_display
    out = _questions(display, sub, explicit, "contour", level_display, voxel_ml, min_voxels,
                     max_questions, sample_n, lo, codes.shape, left)
    # Whispers: lower-level signal that is not just the skirt of a contour or of an answer.
    # Specks below min_ml are still drawn, but never worth a question: they go away as the
    # head learns, or become background when the case is certified complete.
    near = ndimage.maximum_filter((display | (label == L.POSITIVE)).view(np.uint8), size=5)
    whisper = (sub >= level_whisper) & (near == 0) & ~explicit
    out += _questions(whisper, sub, explicit, "whisper", level_whisper, voxel_ml, min_voxels,
                      max_questions, sample_n, lo, codes.shape, left)
    return out


def _bbox(mask, pad=0):
    """Slices bounding the True voxels of a 3D mask (None if empty)."""
    out = []
    for ax, other in enumerate(((1, 2), (0, 2), (0, 1))):
        hit = np.flatnonzero(mask.any(axis=other))
        if hit.size == 0:
            return None
        out.append(slice(max(int(hit[0]) - pad, 0), min(int(hit[-1]) + 1 + pad, mask.shape[ax])))
    return tuple(out)


def _questions(mask, codes, explicit, kind, level, voxel_ml, min_voxels, max_questions,
               sample_n, offset, full_shape, left=None):
    """Components of `mask` (a crop at `offset` of a volume of `full_shape`) as questions."""
    box = _bbox(mask)
    if box is None:
        return []
    lo = np.array([b.start for b in box])
    lab, n = label_components(mask[box])
    if n == 0:
        return []
    sizes = np.bincount(lab.reshape(-1), minlength=n + 1)[1:]
    answered = np.bincount(lab.reshape(-1), weights=explicit[box].reshape(-1),
                           minlength=n + 1)[1:]
    passed = np.zeros(n, dtype=bool)
    if left is not None:
        hit = np.unique(lab[left[box]])
        passed[hit[hit > 0] - 1] = True
    keep = [i for i in np.argsort(-sizes)
            if sizes[i] >= min_voxels and answered[i] < 0.5 * sizes[i]
            and not passed[i]][:max_questions]
    if not keep:
        return []
    objects = ndimage.find_objects(lab)
    sub_codes = codes[box]
    shift = lo + offset
    out = []
    for i in keep:
        sl = objects[i]
        inside = lab[sl] == i + 1
        q = np.where(inside, sub_codes[sl], 0)
        dz, dy, dx = np.unravel_index(int(np.argmax(q)), q.shape)
        seed = (int(sl[0].start + dz + shift[0]), int(sl[1].start + dy + shift[1]),
                int(sl[2].start + dx + shift[2]))
        cz, cy, cx = np.nonzero(inside)
        if len(cz) > sample_n:               # deterministic thinning
            pick = np.linspace(0, len(cz) - 1, sample_n).astype(np.int64)
            cz, cy, cx = cz[pick], cy[pick], cx[pick]
        sample = np.ravel_multi_index((cz + sl[0].start + shift[0], cy + sl[1].start + shift[1],
                                       cx + sl[2].start + shift[2]), full_shape)
        out.append({
            "id": f"{kind[0]}{seed[0]}_{seed[1]}_{seed[2]}", "kind": kind, "level": int(level),
            "seed": [seed[2], seed[1], seed[0]],
            "voxels": int(sizes[i]), "ml": round(float(sizes[i]) * voxel_ml, 4),
            "bbox": {"lo": [int(sl[2].start + shift[2]), int(sl[1].start + shift[1]),
                            int(sl[0].start + shift[0])],
                     "hi": [int(sl[2].stop + shift[2]) - 1, int(sl[1].stop + shift[1]) - 1,
                            int(sl[0].stop + shift[0]) - 1]},
            "peak_code": int(q.max()), "_sample": sample,
        })
    return out
