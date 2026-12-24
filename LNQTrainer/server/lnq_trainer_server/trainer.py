"""Background backbone training: the slow half of the loop.

A student copy of the backbone is fine-tuned on every answer so far, with unlabelled voxels
ignored and a consistency term that keeps it near the published backbone where nothing has
been said. It is published to the engine only when it agrees with the explicit answers at
least as well as the backbone it would replace.

Time is granted, not taken: advance(seconds) runs the number of steps the trainer would get in
that much of the reader's time. A live server calls it from its idle loop; the benchmark calls
it with simulated seconds, which makes runs reproducible and faster than real time.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import torch

from . import labels as L
from . import volio


@dataclass
class TrainerConfig:
    steps_per_second: float = 2.0   # optimiser steps per second of reader time
    publish_every_s: float = 300.0
    patch: tuple = None             # None: the backbone's own patch size
    batch: int = 2
    flip_axes: tuple = (0, 1, 2)
    lr: float = 1e-3
    consistency: float = 0.1
    implicit_weight: float = 0.3
    gate: bool = True
    gate_slack: float = 0.0         # publish if agreement >= current - slack
    gate_samples: int = 20000
    gate_cases: int = 8             # answered cases checked by the gate
    keep: int = 2                   # published weights kept on disk for restart (0: none)
    seed: int = 0


def _indices(mask):
    """Flat indices of a mask, in 4 bytes each where the volume allows it."""
    idx = np.flatnonzero(mask)
    return idx.astype(np.uint32) if mask.size < 2**32 else idx


class Trainer:
    def __init__(self, engine, cfg=None):
        self.engine = engine
        self.cfg = cfg or TrainerConfig()
        self.student = engine.backbone.clone()
        self.rng = np.random.default_rng(self.cfg.seed)
        self._carry = 0.0
        self._since_publish = 0.0
        self._data = {}             # case_id -> working-grid input, labels and indices
        self.steps = 0
        self._published_at = 0
        self.published = 0
        self.rejected = 0
        self.last_loss = None

    # ----- data -----

    def _refresh_data(self):
        """Keep, for every answered case, the network input and labels on the working grid."""
        session = self.engine.session
        for case_id in session.cases:
            events = session.events(case_id)
            if not events:
                continue
            have = self._data.get(case_id)
            if have is not None and have["n"] == len(events):
                continue
            ct, spacing = volio.read_volume(session.cases[case_id]["ct"])
            state = L.derive(ct.shape, spacing, events,
                             lambda eid, c=case_id: session.load_voxels(c, eid),
                             self.engine.cfg.rules)
            explicit = ~state.implicit
            label = self.student.to_working(state.label, spacing)
            implicit = self.student.to_working(state.implicit.astype(np.uint8), spacing) > 0
            labelled = (label != L.UNLABELLED).reshape(-1)
            # Kept small on purpose: one entry per answered case stays in memory for the whole
            # session. Half-precision input, a one-byte implicit mask in place of a float
            # weight volume, and no index list for a certified case (every voxel is labelled
            # there) come to 4 bytes a voxel. It was 17, and 40 cases ran a 125 GB host out
            # of memory.
            x = have["x"] if have is not None else \
                self.student.prepare(ct, spacing).astype(np.float16)
            self._data[case_id] = {
                "n": len(events),
                "x": x,
                "label": label,
                "implicit": implicit,
                "pos": _indices((label == L.POSITIVE).reshape(-1)),
                "neg": _indices(((label == L.NEGATIVE) & ~implicit).reshape(-1)),
                "any": None if labelled.all() else _indices(labelled),
                "labelled": int(labelled.sum()),
                # explicit answers on the CT's own grid, for the publishing gate
                "native_pos": _indices((state.label == L.POSITIVE).reshape(-1)),
                "native_neg": _indices(((state.label == L.NEGATIVE) & explicit).reshape(-1)),
            }
        return [c for c, d in self._data.items() if d["labelled"]]

    def _patch(self, case_id):
        d = self._data[case_id]
        shape = np.asarray(d["label"].shape)
        size = np.minimum(np.asarray(self.cfg.patch or self.student.patch), shape)
        # Centres: a node, something she said is not a node, or anywhere labelled (which in a
        # certified case is anywhere at all, so the background is seen too).
        pick = self.rng.random()
        pool = d["pos"] if (pick < 0.4 and len(d["pos"])) else (
            d["neg"] if (pick < 0.7 and len(d["neg"])) else d["any"])
        flat = int(self.rng.integers(d["label"].size) if pool is None else self.rng.choice(pool))
        centre = np.asarray(np.unravel_index(flat, d["label"].shape))
        jitter = self.rng.integers(-(size // 4), size // 4 + 1)
        lo = np.clip(centre + jitter - size // 2, 0, shape - size)
        sl = tuple(slice(int(a), int(a + s)) for a, s in zip(lo, size))
        x, label = d["x"][sl].astype(np.float32), d["label"][sl]
        weight = np.where(d["implicit"][sl], self.cfg.implicit_weight, 1.0).astype(np.float32)
        for ax in self.cfg.flip_axes:
            if self.rng.random() < 0.5:
                x, label, weight = (np.flip(a, axis=ax) for a in (x, label, weight))
        return x.copy(), label.copy(), weight.copy()

    def _batch(self, cases):
        device = self.student.device
        xs, labels, weights = [], [], []
        for _ in range(self.cfg.batch):
            x, label, weight = self._patch(cases[int(self.rng.integers(len(cases)))])
            xs.append(torch.as_tensor(x, device=device)[None])
            labels.append(torch.as_tensor(label.astype(np.int64), device=device))
            weights.append(torch.as_tensor(weight, device=device))
        return torch.stack(xs), torch.stack(labels), torch.stack(weights)

    # ----- time -----

    def advance(self, seconds):
        """Train for `seconds` of reader time. Returns True if a backbone was published."""
        cases = self._refresh_data()
        if not cases:
            return False
        self._carry += seconds * self.cfg.steps_per_second
        steps = int(self._carry)
        self._carry -= steps
        if steps > 0:
            self.last_loss = self.student.train_steps(
                lambda: self._batch(cases), steps, lr=self.cfg.lr,
                teacher=self.engine.newest_backbone(),
                consistency=self.cfg.consistency)
            self.steps += steps
        self._since_publish += seconds
        if self._since_publish >= self.cfg.publish_every_s:
            self._since_publish = 0.0
            if self.steps > self._published_at:      # nothing new to offer otherwise
                return self.try_publish()
        return False

    def overnight(self, steps, chunk=250):
        """Train with nobody waiting (between sessions), then offer the result. This is where
        most learning happens when the starting model knows nothing about the target."""
        done = 0
        while done < steps:
            n = min(chunk, steps - done)
            if self.run_steps(n) is None:
                return False
            done += n
        return self.try_publish()

    def run_steps(self, steps):
        """Train a fixed number of steps now (the live server's idle loop). Returns the loss,
        or None when there is nothing to train on yet."""
        cases = self._refresh_data()
        if not cases:
            return None
        self.last_loss = self.student.train_steps(
            lambda: self._batch(cases), steps, lr=self.cfg.lr,
            teacher=self.engine.newest_backbone(), consistency=self.cfg.consistency)
        self.steps += steps
        return self.last_loss

    def stats(self):
        return {"steps": self.steps, "published": self.published, "rejected": self.rejected,
                "loss": self.last_loss}

    # ----- publishing -----

    def agreement(self, backbone):
        """Balanced accuracy of a backbone's own output against the explicit answers."""
        accs = []
        cases = sorted(c for c, d in self._data.items()
                       if len(d["native_pos"]) or len(d["native_neg"]))
        if len(cases) > self.cfg.gate_cases:
            # the same subset for both backbones being compared
            pick = np.random.default_rng(self.steps).choice(len(cases), self.cfg.gate_cases,
                                                            replace=False)
            cases = [cases[i] for i in sorted(pick)]
        for case_id in cases:
            d = self._data[case_id]
            ct, spacing = volio.read_volume(self.engine.session.cases[case_id]["ct"])
            emb = None                      # release the previous case before the next
            emb = backbone.embed(ct, spacing)
            w, b = backbone.head_init()
            rng = np.random.default_rng(zlib.crc32(case_id.encode()))
            for idx, positive in ((d["native_pos"], True), (d["native_neg"], False)):
                if not len(idx):
                    continue
                if len(idx) > self.cfg.gate_samples:
                    idx = rng.choice(idx, size=self.cfg.gate_samples, replace=False)
                z = emb.sample(idx) @ w.to(emb.device) + b
                accs.append(float(((z > 0) == positive).float().mean()))
        return float(np.mean(accs)) if accs else 0.0

    def try_publish(self, publish=None):
        """Check the student against the gate and hand it to the engine if it passes.
        `publish` lets a threaded server take its lock around the hand-over."""
        # Compare with the newest published weights, even if they are not swapped in yet.
        current = self.engine.newest_backbone()
        self._published_at = self.steps
        new_score = self.agreement(self.student)
        old_score = self.agreement(current)
        ok = (not self.cfg.gate) or new_score >= old_score - self.cfg.gate_slack
        self.engine.session.log_metric(kind="gate", steps=self.steps, student=new_score,
                                       current=old_score, published=bool(ok),
                                       version=int(current.version))
        if not ok:
            self.rejected += 1
            return False
        new = self.student.clone()
        new.version = current.version + 1
        if self.cfg.keep > 0:
            self.engine.session.save_backbone(new.version, new.state(), keep=self.cfg.keep)
        self.engine.warm(new)                # the slow part, done before the hand-over
        (publish or self.engine.publish)(new)
        self.published += 1
        return True
