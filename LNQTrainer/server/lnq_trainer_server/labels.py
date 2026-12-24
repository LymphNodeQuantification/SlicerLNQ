"""Answers -> the 3-state label volume. The rules are versioned so labels can be re-derived.

    -1  unlabelled: contributes nothing to any loss
     0  not a node
     1  node

Alongside the label, `implicit` marks zeros that come from "case complete" (her silence, not an
explicit answer) and `owner` records which event last wrote each voxel, so training samples can
be grouped by the answer that produced them.

Verbs:
    confirm, add   voxel set is a node; a thin shell around it is not
    remove         voxel set is not a node
    paint          voxel set takes `value` (1 or 0)
    unsure         voxel set goes back to unlabelled
    complete       everything still unlabelled becomes an implicit 0
    pass           she looked at the candidate under `seed` and left it as it is: no label, but
                   she is not asked about it again while the same backbone draws it
    undo           voids the event named by `target`
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

UNLABELLED, NEGATIVE, POSITIVE = -1, 0, 1
VOXEL_VERBS = ("confirm", "add", "remove", "paint", "unsure")


@dataclass
class Rules:
    version: str = "rules-1"
    shell_mm: float = 2.0     # negatives written just outside a confirmed node

    def to_dict(self):
        return asdict(self)


class LabelState:
    """The label volume for one case, updated answer by answer."""

    def __init__(self, shape, spacing, rules=None):
        self.shape = tuple(int(s) for s in shape)
        self.spacing = tuple(float(s) for s in spacing)
        self.rules = rules or Rules()
        self.label = np.full(self.shape, UNLABELLED, dtype=np.int8)
        self.implicit = np.zeros(self.shape, dtype=bool)
        self.owner = np.full(self.shape, -1, dtype=np.int32)
        self.complete = False
        self.passed = []          # (flat index of the seed, backbone version) per pass

    def apply(self, event, voxels=None):
        """Apply one event in place. `voxels` are flat indices for the voxel verbs.

        Returns what was written, as flat indices: {"pos": ..., "neg": ..., "implicit": ...}.
        """
        verb = event["verb"]
        seq = int(event["seq"])
        lab, imp, own = self.label.reshape(-1), self.implicit.reshape(-1), self.owner.reshape(-1)
        none = np.empty(0, dtype=np.int64)
        wrote = {"pos": none, "neg": none, "implicit": none}
        if verb in ("confirm", "add"):
            shell = self._shell(voxels)
            # The shell never overwrites an explicit answer, only silence.
            shell = shell[(lab[shell] == UNLABELLED) | imp[shell]]
            lab[shell], imp[shell], own[shell] = NEGATIVE, False, seq
            lab[voxels], imp[voxels], own[voxels] = POSITIVE, False, seq
            wrote["pos"], wrote["neg"] = voxels, shell
        elif verb == "remove":
            lab[voxels], imp[voxels], own[voxels] = NEGATIVE, False, seq
            wrote["neg"] = voxels
        elif verb == "paint":
            value = int(event["value"])
            lab[voxels], imp[voxels], own[voxels] = value, False, seq
            wrote["pos" if value == POSITIVE else "neg"] = voxels
        elif verb == "unsure":
            lab[voxels], imp[voxels], own[voxels] = UNLABELLED, False, seq
        elif verb == "complete":
            rest = np.flatnonzero(lab == UNLABELLED)
            lab[rest], imp[rest], own[rest] = NEGATIVE, True, seq
            self.complete = True
            wrote["implicit"] = rest
        elif verb == "pass":
            x, y, z = (int(v) for v in event["seed"])
            self.passed.append((int(np.ravel_multi_index((z, y, x), self.shape)),
                                int((event.get("versions") or {}).get("backbone", 0))))
        elif verb == "undo":
            raise ValueError("undo is resolved by derive(), not applied")
        else:
            raise ValueError(f"unknown verb {verb!r}")
        return wrote

    def _shell(self, voxels):
        """Flat indices within shell_mm outside the voxel set."""
        if self.rules.shell_mm <= 0 or len(voxels) == 0:
            return np.empty(0, dtype=np.int64)
        zyx = np.stack(np.unravel_index(voxels, self.shape), axis=1)
        pad = [int(np.ceil(self.rules.shell_mm / s)) + 1 for s in self.spacing]
        lo = np.maximum(zyx.min(0) - pad, 0)
        hi = np.minimum(zyx.max(0) + pad + 1, self.shape)
        box = np.zeros(tuple(hi - lo), dtype=bool)
        box[tuple((zyx - lo).T)] = True
        dist = ndimage.distance_transform_edt(~box, sampling=self.spacing)
        sz, sy, sx = np.nonzero((dist > 0) & (dist <= self.rules.shell_mm))
        return np.ravel_multi_index((sz + lo[0], sy + lo[1], sx + lo[2]), self.shape)

    def counts(self):
        lab = self.label
        return {"positive": int((lab == POSITIVE).sum()),
                "negative": int(((lab == NEGATIVE) & ~self.implicit).sum()),
                "implicit": int(self.implicit.sum())}


def live_events(events):
    """Drop undone events (and the undo events themselves), keeping order."""
    undone = {e["target"] for e in events if e["verb"] == "undo"}
    return [e for e in events if e["verb"] != "undo" and e["id"] not in undone]


def derive(shape, spacing, events, load_voxels, rules=None):
    """Rebuild a LabelState from the full event list. `load_voxels(event_id)` -> indices."""
    state = LabelState(shape, spacing, rules)
    for e in live_events(events):
        state.apply(e, load_voxels(e["id"]) if e["verb"] in VOXEL_VERBS else None)
    return state
