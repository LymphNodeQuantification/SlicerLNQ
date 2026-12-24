"""The engine: answers in, probabilities and the next question out.

One Engine owns a session, a backbone and the live head. Its public methods are the API; the
HTTP layer and the in-process robot both call exactly these.

    open_case      embed a case, return its probability codes and questions
    answer         record an answer, refit the head, return what changed
    undo           void an answer
    close_case     leave a case, optionally certifying it complete
    rank           every pool case by expected gain per minute
    next_case      the case to work on next
    publish        hand over newly trained backbone weights; they take effect between cases

A client holds a copy of an open case's probability codes and receives deltas. Each reply
carries `rev`, the revision of that copy; a client sends back the revision it has, and gets a
full volume instead of a delta whenever the two differ (for instance after a backbone swap).
"""
from __future__ import annotations

import os
import time
import zlib
from dataclasses import dataclass, field

import numpy as np
import torch

from . import candidates as C
from . import codec
from . import evaluate
from . import labels as L
from . import volio
from .backbone import EmbedCache
from .head import Head, HeadConfig, uncertainty
from .oplog import OpLog


@dataclass
class EngineConfig:
    p_display: float = 0.5          # contour level she starts from
    p_whisper: float = 1e-3         # level that defines "did we miss one?" candidates
    min_ml: float = 0.02            # smallest whisper worth asking about
    max_questions: int = 200
    samples_per_answer: int = 500   # per class, per answer, into the label bank
    implicit_samples: int = 20000   # from "case complete"
    anchor_samples: int = 20000
    weighting: str = "answer"       # "answer": every answer counts equally; or "voxel"
    shell_weight: float = 0.5       # the ring of "not node" around a confirmed node
    implicit_mass: float = 1.0      # a certified case's background, relative to its nodes
    truthful_answers: bool = True   # weigh answers in unfinished cases by their voxels too
    question_score: str = "entropy+disagreement"   # or "entropy", "disagreement"
    uncertain_bits: float = 0.3     # a question above this counts as "uncertain"
    # case ranking
    order: str = "uncertainty"      # uncertainty | random | diversity
    rank_top: int = 8               # questions per case that the ranking looks at
    t_answer: float = 4.0           # seconds, expected, per answer
    t_switch: float = 20.0          # seconds to get oriented in a new case
    switch_margin: float = 1.5      # a challenger must be this much better per minute
    switch_streak: int = 3          # ...for this many answers in a row
    patient_tau: float = 0.0        # >0: discount patients that already have many answers
    shortlist: int = 24             # unvisited cases ranked under each new backbone (0: all)
    max_open: int = 2               # current case plus the pre-loaded one
    record: bool = True             # keep the action log (oplog/): every action and its data
    # The picture is logged at these probability levels (heat steps up to the contour), or
    # as exact codes when empty. Exact costs megabytes per answer on a real CT.
    record_levels: tuple = (1e-2, 0.1, 0.3, 0.5, 0.8)
    record_questions: int = 60      # questions kept per logged action (the count is exact)
    quiet_cases: int = 5            # the model's candidates start hidden until she has worked
                                    # on this many cases; she can always switch them on
    seed: int = 0
    head: HeadConfig = field(default_factory=HeadConfig)
    rules: L.Rules = field(default_factory=L.Rules)


class OpenCase:
    def __init__(self, case_id, shape, spacing, embedding, state):
        self.case_id = case_id
        self.shape, self.spacing = shape, spacing
        self.embedding = embedding
        self.state = state
        self.codes = None
        self.rev = 0             # revision of `codes`; bumps on every change
        self.questions = []
        self.samples = {}        # seq -> {"idx", "implicit", "feats"}
        self.wrote = {}          # seq -> (verb, positive voxels, negative voxels)
        self.logged = None       # the picture last written to the action log
        self.anchor_idx = None
        self.anchor_feats = None
        self.used = time.monotonic()


class Engine:
    def __init__(self, session, backbone, cfg=None, cache=None):
        self.session = session
        self.backbone = backbone
        self.cfg = cfg or EngineConfig()
        self.cache = cache or EmbedCache(0)
        self.head = None
        self.open = {}           # case_id -> OpenCase
        self.bank = {}           # case_id -> {"y", "group", "kind", "feats"}
        self.anchors = {}        # case_id -> features of unlabelled voxels, to hold still
        self.summaries = {}      # case_id -> {"feats", "voxels", "version"}
        self.case_vectors = {}   # case_id -> mean feature vector, for diversity ordering
        self.complete = set()
        self.answers = {}        # case_id -> number of live answers
        # One row per certified case, in order: how good her first look at it was.
        self.first_looks = [m for m in session.metrics() if m.get("kind") == "firstlook"]
        self._streak = (None, 0)
        self._pending = None     # a published backbone waiting for a gap between cases
        self._current = None     # the case being answered
        self._case_index = {c: i for i, c in enumerate(sorted(session.cases))}
        self.level_display = codec.code(self.cfg.p_display)
        self.level_whisper = codec.code(self.cfg.p_whisper)
        self._rng = np.random.default_rng(self.cfg.seed)
        self._random_order = list(self._rng.permutation(sorted(session.case_ids("pool"))))
        self.oplog = OpLog(os.path.join(session.root, "oplog"),
                           name=os.path.basename(session.root)) if self.cfg.record else None
        if self.oplog is not None:
            # Measurements (held-out accuracy, first looks, the publishing gate) go in the
            # same record, so a replay can show the model's progress beside her actions.
            session.on_metric = lambda fields: self._log("metric", None,
                                                         {"kind": fields.get("kind")}, fields)

    def _picture(self, oc):
        """What her screen shows of oc.codes, for the record: everything on a first call for
        this stay in the case, afterwards only what changed since the last call."""
        levels = sorted(codec.code(p) for p in self.cfg.record_levels)
        if levels:
            lut = np.searchsorted(np.asarray(levels), np.arange(65536), side="right")
            cur = lut.astype(np.uint8)[oc.codes]
        else:
            cur = oc.codes.copy()
        prev, oc.logged = oc.logged, cur
        return self.oplog.picture(cur, prev, levels or None)

    def _log(self, cmd, case_id=None, args=None, data=None, t=None, user="server"):
        if self.oplog is not None:
            if data and "questions" in data:
                data = dict(data, questions_total=len(data["questions"]),
                            questions=data["questions"][:self.cfg.record_questions])
            self.oplog.write(cmd, case_id, args, data, t=t, origin=user or "server")

    def note(self, case_id, kind, t=None, user="", **fields):
        """Something the reader did that changes nothing here but belongs in the record: a
        candidate looked at and passed over, a view change, a slider she let go of."""
        self._log("note", case_id, dict(fields, kind=kind), t=t, user=user)
        return {"ok": True}

    # ------------------------------------------------------------------ cases

    def _load(self, case_id):
        """Embed a case and rebuild its labels and samples from the event log."""
        emb, (shape, spacing) = self._embed(case_id)
        oc = OpenCase(case_id, shape, spacing, emb, None)
        total = int(np.prod(oc.shape))
        rng = np.random.default_rng(zlib.crc32(case_id.encode()))
        # Voxels to hold near the backbone's own output while she has said nothing about
        # them: half drawn from anywhere, half from what the backbone itself shows as node.
        # Without the second half the sample is nearly all background, and a single "no"
        # could pull every displayed node down with it.
        n = min(self.cfg.anchor_samples, total)
        w0, b0 = self.backbone.head_init()
        shown = torch.nonzero(emb.project(w0.to(emb.device), b0).reshape(-1) > 0)[:, 0]
        shown = shown.cpu().numpy()
        if len(shown) > n // 2:
            shown = rng.choice(shown, size=n // 2, replace=False)
        anywhere = rng.choice(total, size=n - len(shown), replace=False)
        oc.anchor_idx = np.unique(np.concatenate([shown, anywhere]))
        oc.anchor_feats = emb.sample(oc.anchor_idx)
        # What kind of scan this is, for telling cases apart. Kept from the first backbone
        # that saw the case: vectors from different weights cannot be compared.
        self.case_vectors.setdefault(case_id, oc.anchor_feats.mean(0).cpu())
        self._replay(oc)
        return oc

    def _embed(self, case_id):
        """(embedding, (shape, spacing)) for a case under the current backbone."""
        def make():
            ct, spacing = volio.read_volume(self.session.cases[case_id]["ct"])
            return self.backbone.embed(ct, spacing), (tuple(ct.shape), tuple(spacing))

        emb, extra = self.cache.get((self.backbone.uid, case_id), make, self.backbone.device)
        if self.head is None:
            self.head = Head.from_backbone(self.backbone, emb, self.cfg.head,
                                           seed=self.cfg.seed)
        return emb, extra

    def adopt(self, other):
        """Take over another engine's pool summaries (same backbone, no answers yet), so a
        benchmark variant does not repeat the pool preparation."""
        if other.backbone.uid != self.backbone.uid:
            raise ValueError("summaries belong to a different backbone")
        self.summaries = dict(other.summaries)
        self.case_vectors = dict(other.case_vectors)

    def _replay(self, oc):
        """Labels and bank samples for a case, from its events."""
        events = self.session.events(oc.case_id)
        oc.state = L.LabelState(oc.shape, oc.spacing, self.cfg.rules)
        oc.samples, oc.wrote = {}, {}
        live = L.live_events(events)
        for e in live:
            vox = (self.session.load_voxels(oc.case_id, e["id"])
                   if e["verb"] in L.VOXEL_VERBS else None)
            self._take_samples(oc, e, oc.state.apply(e, vox))
        self.answers[oc.case_id] = sum(1 for e in live if e["verb"] != "complete")
        if oc.state.complete:
            self.complete.add(oc.case_id)
        else:
            self.complete.discard(oc.case_id)
        self._bank_refresh(oc)

    def _get(self, case_id):
        oc = self.open.get(case_id)
        if oc is None:
            oc = self._load(case_id)
            self.open[case_id] = oc
            self._refresh(oc)
            while len(self.open) > self.cfg.max_open:
                oldest = min((o for o in self.open.values() if o.case_id != case_id),
                             key=lambda o: o.used)
                self._summarise(oldest)
                del self.open[oldest.case_id]
        oc.used = time.monotonic()
        return oc

    def open_case(self, case_id, activate=True, t=None, user=""):
        """Return a case's codes and questions. With activate=False the case is only prepared
        (the pre-load of a suggested case): the current case stays current."""
        if activate:
            if self._pending is not None and case_id != self._current:
                self.set_backbone(self._pending)
            self._current = case_id
        oc = self._get(case_id)
        packed = codec.pack_codes(oc.codes)
        if activate and not self.answers.get(case_id) and not oc.state.complete:
            # Her first look at this case: kept, to be judged by what she then certifies.
            self.session.save_firstlook(case_id, packed, {
                "versions": self.versions(), "complete_before": len(self.complete),
                "answers_before": int(sum(self.answers.values()))})
        reply = {"case_id": case_id, "shape": list(oc.shape), "spacing": list(oc.spacing),
                 "codes": packed, "rev": oc.rev,
                 "questions": _public(oc.questions), "labels": oc.state.counts(),
                 "positive": self._pinned(oc)[0], "removed": self._pinned(oc)[1],
                 "complete": oc.state.complete,
                 "levels": {"display": self.level_display, "whisper": self.level_whisper},
                 "show_candidates": self._worked_on(case_id) >= self.cfg.quiet_cases,
                 "versions": self.versions()}
        if self.oplog is not None:
            if activate:
                data = {k: reply[k] for k in ("shape", "spacing", "rev", "questions", "labels",
                                              "complete", "levels", "show_candidates",
                                              "versions")}
                oc.logged = None
                data.update(picture=self._picture(oc),
                            positive=self.oplog.voxels(reply["positive"]),
                            removed=self.oplog.voxels(reply["removed"]))
                self._log("open", case_id, {}, data, t=t, user=user)
            else:
                self._log("preload", case_id, {}, {"versions": reply["versions"]}, t=t,
                          user=user)
        return reply

    def _worked_on(self, but=None):
        """How many cases she has answered anything on, not counting `but`."""
        return sum(1 for c, a in self.answers.items() if a > 0 and c != but)

    def _pinned(self, oc):
        """What she has said, for drawing over the model's picture: voxels she confirmed as
        node, and voxels of candidates she removed. Later answers override earlier ones."""
        lab, own = oc.state.label.reshape(-1), oc.state.owner.reshape(-1)
        positive, removed = [], []
        for seq, (verb, pos, neg) in oc.wrote.items():
            if len(pos):
                positive.append(pos[(own[pos] == seq) & (lab[pos] == L.POSITIVE)])
            if verb == "remove" or (verb == "paint" and len(neg)):
                removed.append(neg[(own[neg] == seq) & (lab[neg] == L.NEGATIVE)])
        none = np.empty(0, dtype=np.int64)
        return (np.sort(np.concatenate(positive)) if positive else none,
                np.sort(np.concatenate(removed)) if removed else none)

    def preview(self, case_id, seed, level=None, snap=False):
        """The voxels an answer at this seed and level would be about, without answering:
        what the extent slider shows while she drags it. seed is [x, y, z]."""
        oc = self._get(case_id)
        zyx = (int(seed[2]), int(seed[1]), int(seed[0]))
        if snap:
            zyx = C.peak_near(oc.codes, zyx, oc.spacing)
        peak = int(oc.codes[zyx])
        if level is None:
            level = self.level_display if peak >= self.level_display \
                else max(1, codec.code(codec.p_lo(peak) / 2))
        level = min(int(level), peak) if peak > 0 else int(level)
        voxels = C.grow(oc.codes, zyx, level) if peak > 0 else np.empty(0, dtype=np.int64)
        ml = float(len(voxels)) * float(np.prod(oc.spacing)) / 1000.0
        return {"seed": [zyx[2], zyx[1], zyx[0]], "level": level, "peak_code": peak,
                "voxels": voxels, "ml": ml, "rev": oc.rev}

    def labels(self, case_id):
        """Her answers on a case as voxel sets (flat indices), for drawing them pinned."""
        oc = self._get(case_id)
        lab, imp = oc.state.label.reshape(-1), oc.state.implicit.reshape(-1)
        return {"positive": np.flatnonzero(lab == L.POSITIVE),
                "negative": np.flatnonzero((lab == L.NEGATIVE) & ~imp),
                "complete": oc.state.complete, "counts": oc.state.counts()}

    def close_case(self, case_id, complete=False, t=None, user=""):
        oc = self._get(case_id)
        first = None
        if complete and not oc.state.complete:
            e = self.session.append_event(case_id, {"verb": "complete", "user": user}, t=t)
            self._take_samples(oc, e, oc.state.apply(e))
            self.complete.add(case_id)
            first = self._first_look(oc, e)
            self._bank_refresh(oc)
            self._fit(oc)
            self._refresh(oc)
        self._summarise(oc)
        self._streak = (None, 0)
        if self._current == case_id:
            self._current = None
        reply = {"case_id": case_id, "complete": oc.state.complete,
                 "labels": oc.state.counts(), "first_look": first}
        self._log("close", case_id, {"complete": bool(complete)},
                  {k: reply[k] for k in ("complete", "labels", "first_look")}, t=t, user=user)
        return reply

    def _first_look(self, oc, event):
        """How good was the picture she was first shown on this case, judged by what she has
        now certified? Logged once per case; in order, these are the learning curve."""
        saved = self.session.load_firstlook(oc.case_id)
        if saved is None:
            return None
        packed, meta = saved
        row = evaluate.compare(codec.unpack_codes(packed).reshape(oc.shape),
                               oc.state.label == L.POSITIVE, self.level_display, oc.spacing)
        row.update(case=oc.case_id, order=len(self.first_looks) + 1, t=event["t"],
                   answers=self.answers.get(oc.case_id, 0), **meta)
        self.session.log_metric(kind="firstlook", **row)
        self.first_looks.append(row)
        return row

    # ---------------------------------------------------------------- answers

    def answer(self, case_id, verb, seed=None, level=None, voxels=None, value=None,
               question=None, t=None, user="", have=None, note=None):
        """Record one answer and return the updated picture.

        seed is [x, y, z]. For confirm / remove, the voxel set is the component of the current
        field at `level` containing the seed, unless `voxels` (flat indices) is given. For add,
        the seed is a click and growth starts from the strongest voxel within 3 mm.
        `have` is the revision of the codes the client is looking at.
        """
        tm = {}
        t0 = time.perf_counter()
        oc = self._get(case_id)
        event = {"verb": verb, "user": user, "question": question,
                 "versions": self.versions()}
        if note:
            event["note"] = note        # free-form, from the client; never interpreted here
        if verb == "pass":
            return self._pass(oc, event, seed, level, t)
        if verb not in L.VOXEL_VERBS and verb != "complete":
            raise ValueError(f"unknown verb {verb!r}")
        if verb in L.VOXEL_VERBS:
            if voxels is None:
                if have is not None and have != oc.rev:
                    # A seed and level only mean something on the picture she was looking
                    # at. This server has moved on, so send the new picture and do not guess.
                    self._log("answer", case_id, {"verb": verb, "seed": seed, "level": level,
                                                  "question": question},
                              {"error": "stale", "rev": oc.rev,
                               "picture": self._picture(oc) if self.oplog else None},
                              t=t, user=user)
                    return {"event": None, "error": "stale", "rev": oc.rev,
                            "codes": codec.pack_codes(oc.codes),
                            "questions": _public(oc.questions), "suggestion": None}
                zyx = (int(seed[2]), int(seed[1]), int(seed[0]))
                if verb == "add":
                    zyx = C.peak_near(oc.codes, zyx, oc.spacing)
                peak = int(oc.codes[zyx])
                if level is None:
                    level = (self.level_display if verb != "add"
                             else max(1, codec.code(codec.p_lo(peak) / 2)))
                voxels = C.grow(oc.codes, zyx, int(level))
                event.update(seed=[zyx[2], zyx[1], zyx[0]], level=int(level), peak_code=peak)
            voxels = np.asarray(voxels, dtype=np.int64)
            if voxels.size == 0:
                self._log("answer", case_id, {"verb": verb, "seed": seed, "level": level,
                                              "question": question},
                          {"error": "nothing at that level under the seed"}, t=t, user=user)
                return {"event": None, "error": "nothing at that level under the seed",
                        "questions": _public(oc.questions), "suggestion": None, "rev": oc.rev}
            if verb == "paint":
                event["value"] = int(value)
        event = self.session.append_event(case_id, event, voxels=voxels, t=t)
        wrote = oc.state.apply(event, voxels)
        self._take_samples(oc, event, wrote)
        if verb == "complete":
            if case_id not in self.complete:
                self.complete.add(case_id)
                self._first_look(oc, event)
        else:
            self.answers[case_id] = self.answers.get(case_id, 0) + 1
        self._bank_refresh(oc)
        tm["label_ms"] = _ms(t0)
        return self._after_change(oc, event, tm, have, t=t, voxels=voxels)

    def _pass(self, oc, event, seed, level, t):
        """She looked at a candidate and left it: no label, nothing to learn from, so no
        refit and no new picture. It is recorded so that she is not asked again, and in the
        log as the "skip" note it has always been."""
        event.update(seed=[int(v) for v in seed], level=None if level is None else int(level))
        event = self.session.append_event(oc.case_id, event, t=t)
        oc.state.apply(event)
        self.answers[oc.case_id] = self.answers.get(oc.case_id, 0) + 1
        self._ask(oc)
        suggestion = self._suggest(oc)
        self._log("note", oc.case_id,
                  dict(event.get("note") or {}, kind="skip", question=event.get("question"),
                       seed=event["seed"], level=event["level"]),
                  {"event": event["id"], "rev": oc.rev, "questions": _public(oc.questions),
                   "suggestion": suggestion}, t=t, user=event.get("user", ""))
        return {"event": event, "rev": oc.rev, "questions": _public(oc.questions),
                "suggestion": suggestion, "labels": oc.state.counts(),
                "versions": self.versions(), "timing": {}}

    def undo(self, case_id, event_id, t=None, user="", have=None):
        tm = {}
        t0 = time.perf_counter()
        oc = self._get(case_id)
        event = self.session.append_event(case_id, {"verb": "undo", "target": event_id,
                                                    "user": user}, t=t)
        self._replay(oc)
        tm["label_ms"] = _ms(t0)
        return self._after_change(oc, event, tm, have, t=t)

    def _after_change(self, oc, event, tm, have=None, t=None, voxels=None):
        prev, prev_rev = oc.codes, oc.rev
        t0 = time.perf_counter()
        tm["fit"] = self._fit(oc)
        tm["fit_ms"] = _ms(t0)
        self._refresh(oc, tm)
        t0 = time.perf_counter()
        suggestion = self._suggest(oc)
        tm["rank_ms"] = _ms(t0)
        positive, removed = self._pinned(oc)
        reply = {"event": event, "rev": oc.rev, "questions": _public(oc.questions),
                 "suggestion": suggestion, "labels": oc.state.counts(),
                 "positive": positive, "removed": removed,
                 "versions": self.versions(), "timing": tm}
        if have is None or have == prev_rev:
            reply["delta"] = codec.pack_codes(oc.codes, prev)
        else:
            reply["codes"] = codec.pack_codes(oc.codes)
        if self.oplog is not None:
            log = self.oplog
            undo = event["verb"] == "undo"
            args = {k: event.get(k) for k in ("verb", "seed", "level", "question", "value",
                                              "note", "target", "peak_code")}
            data = {"event": event["id"], "rev": oc.rev, "questions": reply["questions"],
                    "suggestion": suggestion, "labels": reply["labels"],
                    "versions": reply["versions"], "timing": tm,
                    "picture": self._picture(oc),
                    "positive": log.voxels(positive), "removed": log.voxels(removed)}
            if voxels is not None:
                data["voxels"] = log.voxels(voxels)      # the set her answer was about
            self._log("undo" if undo else "answer", oc.case_id, args, data, t=t,
                      user=event.get("user", ""))
        return reply

    # -------------------------------------------------------------- label bank

    def _take_samples(self, oc, event, wrote):
        """Keep a bounded, reproducible sample of the voxels an answer wrote."""
        cfg = self.cfg
        seq = int(event["seq"])
        if len(wrote["pos"]) or len(wrote["neg"]):
            oc.wrote[seq] = (event["verb"], wrote["pos"], wrote["neg"])
        rng = np.random.default_rng(zlib.crc32(f"{oc.case_id}:{seq}".encode()))
        parts, implicit = [], False
        for key in ("pos", "neg"):
            idx = wrote[key]
            if len(idx) > cfg.samples_per_answer:
                idx = rng.choice(idx, size=cfg.samples_per_answer, replace=False)
            parts.append(np.asarray(idx, dtype=np.int64))
        if len(wrote["implicit"]):
            implicit = True
            rest = wrote["implicit"]
            n = min(cfg.implicit_samples, len(rest))
            # Half where the model shows any signal (the informative negatives), half anywhere.
            if oc.codes is not None:
                visible = rest[oc.codes.reshape(-1)[rest] > 0]
            else:
                visible = rest[:0]
            a = rng.choice(visible, size=min(n // 2, len(visible)), replace=False)
            b = rng.choice(rest, size=n - len(a), replace=False)
            parts = [np.unique(np.concatenate([a, b]))]
            # How many voxels each sample stands for. The two strata are sampled at very
            # different rates, so each is counted against its own size.
            seen = np.isin(parts[0], visible)
            share = np.zeros(len(parts[0]), dtype=np.float32)
            if seen.any():
                share[seen] = len(visible) / int(seen.sum())
            if (~seen).any():
                share[~seen] = (len(rest) - len(visible)) / int((~seen).sum())
        idx = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        if len(idx):
            oc.samples[seq] = {"idx": idx, "implicit": implicit, "verb": event["verb"],
                               "feats": oc.embedding.sample(idx),
                               "share": share if implicit else None}

    def _bank_refresh(self, oc):
        """This case's entry in the label bank: samples still owned by the answer that wrote
        them (later answers override earlier ones). Each sample has a kind:
        positive, shell (the ring around a confirmed node), negative (she said no), or
        implicit (background of a certified case)."""
        lab, own = oc.state.label.reshape(-1), oc.state.owner.reshape(-1)
        base = self._case_index[oc.case_id] * 1_000_000
        ys, gs, kinds, fs, reps = [], [], [], [], []
        for seq, s in oc.samples.items():
            keep = (own[s["idx"]] == seq) & (lab[s["idx"]] != L.UNLABELLED)
            if not keep.any():
                continue
            y = (lab[s["idx"]][keep] == L.POSITIVE).astype(np.float32)
            # How many voxels each sample stands for.
            rep = np.zeros(len(y), dtype=np.float32)
            if s["implicit"]:
                rep[:] = s["share"][keep]
            elif oc.state.complete or self.cfg.truthful_answers:
                _, pos, neg = oc.wrote[seq]
                for value, vox in ((1.0, pos), (0.0, neg)):
                    true = int(((own[vox] == seq) & (lab[vox] != L.UNLABELLED)).sum())
                    mine = y == value
                    if mine.any():
                        rep[mine] = true / int(mine.sum())
            reps.append(rep)
            neg_kind = IMPLICIT if s["implicit"] else (
                SHELL if s["verb"] in ("confirm", "add") else NEGATIVE)
            ys.append(y)
            gs.append(np.full(len(y), base + seq, dtype=np.int64))
            kinds.append(np.where(y > 0, POSITIVE, neg_kind).astype(np.int8))
            fs.append(s["feats"][torch.as_tensor(keep, device=s["feats"].device)])
        # Unlabelled voxels of this case, to be held near the backbone's own output.
        unl = lab[oc.anchor_idx] == L.UNLABELLED
        if unl.any() and oc.samples:
            self.anchors[oc.case_id] = oc.anchor_feats[
                torch.as_tensor(unl, device=oc.anchor_feats.device)]
        else:
            self.anchors.pop(oc.case_id, None)
        if not ys:
            self.bank.pop(oc.case_id, None)
            return
        self.bank[oc.case_id] = {"y": np.concatenate(ys), "group": np.concatenate(gs),
                                 "kind": np.concatenate(kinds), "feats": torch.cat(fs),
                                 "rep": np.concatenate(reps)}

    def _bank_arrays(self):
        if not self.bank:
            return None
        cfg = self.cfg
        ys, groups, ws, feats = [], [], [], []
        for e in self.bank.values():
            y, group, kind = e["y"], e["group"], e["kind"]
            if cfg.weighting == "answer":
                # Every answer carries the same total weight, so a 30-voxel node counts as
                # much as a 3000-voxel one. A certified case's background carries as much as
                # all of that case's nodes together: "nothing else here is a node" is the
                # strongest thing she can say, and the head must hear it.
                nodes = max(1, len(np.unique(group[kind == POSITIVE])))
                per_answer = np.array([1.0, cfg.shell_weight, 1.0, cfg.implicit_mass * nodes],
                                      dtype=np.float32)[kind]
                key = group * 4 + kind
                _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
                w = per_answer / counts[inverse]
            else:
                w = np.where(kind == IMPLICIT, cfg.head.implicit_weight, 1.0).astype(np.float32)
            ys.append(y), groups.append(group), ws.append(w), feats.append(e["feats"])
        rep = np.concatenate([e["rep"] for e in self.bank.values()])
        kind = np.concatenate([e["kind"] for e in self.bank.values()])
        return {"feats": torch.cat(feats), "y": torch.from_numpy(np.concatenate(ys)),
                "weight": torch.from_numpy(np.concatenate(ws)),
                "group": np.concatenate(groups), "rep": torch.from_numpy(rep),
                # the voxels she marked herself: everything but certified background
                "scale": float(rep[kind != IMPLICIT].sum())}

    def _fit(self, oc):
        arrays = self._bank_arrays()
        if arrays is None:
            # No answers left (everything undone): back to the backbone's own output.
            self.head = Head.from_backbone(self.backbone, oc.embedding, self.cfg.head,
                                           seed=self.cfg.seed)
            return {"n": 0, "iters": 0}
        return self._fit_bank(arrays)

    def _fit_bank(self, arrays):
        anchor = torch.cat(list(self.anchors.values())) if self.anchors else None
        return self.head.fit(anchor_feats=anchor, **arrays)

    # ------------------------------------------------------- picture and questions

    def _refresh(self, oc, tm=None):
        """Recompute the code volume and the scored question list for an open case."""
        t0 = time.perf_counter()
        w, b = self.head.raw(0)
        oc.codes = codec.codes_from_logits(oc.embedding.project(w, b))
        oc.rev += 1
        if tm is not None:
            tm["project_ms"] = _ms(t0)
        t0 = time.perf_counter()
        self._ask(oc)
        if tm is not None:
            tm["questions_ms"] = _ms(t0)

    def _find(self, oc):
        """The case's open candidates. One she passed over stays out of the list while the
        backbone that drew it is in use; new weights draw a new picture, and she is asked
        again."""
        version = int(self.backbone.version)
        passed = [flat for flat, v in oc.state.passed if v == version]
        return C.find_questions(oc.codes, oc.state, oc.spacing, self.level_display,
                                self.level_whisper, self.cfg.min_ml, self.cfg.max_questions,
                                passed=passed)

    def _ask(self, oc):
        """Score the open candidates and order them, most informative first."""
        qs = self._find(oc)
        mean = self._score(oc.embedding, qs)
        oc.questions = sorted(qs, key=lambda q: -q["score"])
        return qs, mean

    def _score(self, embedding, questions):
        """Attach p, entropy, disagreement and score to each question; return their mean
        feature vectors [Q, C]."""
        if not questions:
            return torch.zeros((0, embedding.dim), device=embedding.device)
        sizes = [len(q["_sample"]) for q in questions]
        feats = embedding.sample(np.concatenate([q["_sample"] for q in questions]))
        which = torch.as_tensor(np.repeat(np.arange(len(questions)), sizes),
                                device=feats.device)
        mean = torch.zeros((len(questions), feats.shape[1]), device=feats.device)
        mean.index_add_(0, which, feats)
        mean = mean / torch.as_tensor(sizes, device=feats.device, dtype=mean.dtype)[:, None]
        self._score_from_feats(mean, questions)
        return mean

    def _score_from_feats(self, mean_feats, items):
        p, ent, dis = uncertainty(self.head.logits(mean_feats))
        how = self.cfg.question_score
        score = {"entropy": ent, "disagreement": dis}.get(how, ent + dis)
        for i, q in enumerate(items):
            q["p"] = round(float(p[i]), 5)
            q["entropy"] = round(float(ent[i]), 4)
            q["disagreement"] = round(float(dis[i]), 4)
            q["score"] = float(score[i])
        return score

    # ---------------------------------------------------------------- ranking

    def _summarise(self, oc):
        """Remember a case's open questions compactly, so it can be re-scored for ranking
        without its feature maps."""
        qs = self._find(oc)
        mean = self._score(oc.embedding, qs)
        self.summaries[oc.case_id] = {"feats": mean.cpu(), "n": len(qs),
                                      "version": self.backbone.version}

    def summarise(self, case_id):
        """Build the ranking summary for a case that is not open (one backbone pass)."""
        if case_id in self.open:
            self._summarise(self.open[case_id])
            return
        oc = self._load(case_id)
        self._refresh(oc)
        self._summarise(oc)

    def _value(self, scores, switching):
        """Expected information per minute from a case's best few questions."""
        cfg = self.cfg
        if len(scores) == 0:
            return 0.0, 0
        top = np.sort(np.asarray(scores, dtype=np.float64))[::-1][:cfg.rank_top]
        seconds = len(top) * cfg.t_answer + (cfg.t_switch if switching else 0.0)
        uncertain = int((np.asarray(scores) > cfg.uncertain_bits).sum())
        return 60.0 * float(top.sum()) / seconds, uncertain

    def _patient_discount(self, case_id):
        if self.cfg.patient_tau <= 0:
            return 1.0
        patient = self.session.cases[case_id]["patient"]
        n = sum(a for c, a in self.answers.items()
                if self.session.cases[c]["patient"] == patient)
        return 1.0 / (1.0 + n / self.cfg.patient_tau)

    def rank(self, current=None):
        """Pool cases, best first. Cases without a summary yet are not listed."""
        rows = []
        for case_id in self.session.case_ids("pool"):
            if case_id in self.complete:
                continue
            if case_id == current and case_id in self.open:
                scores = [q["score"] for q in self.open[case_id].questions]
                vpm, uncertain = self._value(scores, switching=False)
            elif case_id in self.summaries and self.summaries[case_id]["n"] > 0:
                s = self.summaries[case_id]
                items = [{} for _ in range(s["n"])]
                scores = self._score_from_feats(s["feats"].to(self.head.device), items)
                vpm, uncertain = self._value(scores.cpu().numpy(), switching=True)
            elif case_id in self.summaries:
                vpm, uncertain = 0.0, 0
            else:
                continue
            rows.append({"case_id": case_id, "per_minute": vpm * self._patient_discount(case_id),
                         "uncertain": uncertain, "answers": self.answers.get(case_id, 0),
                         "current": case_id == current})
        return sorted(rows, key=lambda r: -r["per_minute"])

    def prepare_pool(self, case_ids=None, progress=None):
        """Build ranking summaries for pool cases that lack one (one backbone pass each)."""
        todo = [c for c in (case_ids or self.session.case_ids("pool"))
                if c not in self.summaries]
        for i, case_id in enumerate(todo):
            self.summarise(case_id)
            if progress is not None:
                progress(i + 1, len(todo), case_id)

    def next_case(self, current=None, exclude=()):
        """The case to work on next, by the configured ordering. None when nothing is left."""
        case_id = self._next_case(current, exclude)
        self._log("next", case_id, {"current": current, "order": self.cfg.order},
                  {"case_id": case_id})
        return case_id

    def _next_case(self, current=None, exclude=()):
        todo = [c for c in self.session.case_ids("pool")
                if c not in self.complete and c != current and c not in exclude]
        if not todo:
            return None
        if self.cfg.order == "random":
            fresh = [c for c in self._random_order if c in todo
                     and self.answers.get(c, 0) == 0]
            return fresh[0] if fresh else None
        novel = [c for c in self.shortlist() if c in todo]
        if self.cfg.order == "diversity":
            return novel[0] if novel else None
        ranked = [r for r in self.rank(current) if r["case_id"] in todo]
        if ranked and ranked[0]["per_minute"] > 0:
            return ranked[0]["case_id"]
        # Nothing to rank by: a model that shows nothing yet, or new weights whose pool
        # summaries are still being rebuilt. Then the case least like those already done.
        return novel[0] if novel else (ranked[0]["case_id"] if ranked else todo[0])

    def shortlist(self, limit=None):
        """Unvisited pool cases, least like anything already answered first (greedy k-centre
        on the case vectors; with nothing answered yet it starts from the most typical case).
        Ranking a case costs a backbone pass, so only this many are ranked under each new
        backbone, and choosing them this way keeps the choice spread over the kinds of scan
        in the pool instead of circling one kind."""
        limit = self.cfg.shortlist if limit is None else limit
        fresh = [c for c in self.session.case_ids("pool")
                 if c not in self.complete and self.answers.get(c, 0) == 0
                 and c in self.case_vectors]
        if len(fresh) < 2:
            return fresh
        V = torch.stack([self.case_vectors[c] for c in fresh]).float()
        V = (V - V.mean(0)) / V.std(0).clamp(min=1e-6)
        seen = [self.case_vectors[c] for c, a in self.answers.items()
                if a > 0 and c in self.case_vectors]
        if seen:
            S = torch.stack(seen).float()
            raw = torch.stack([self.case_vectors[c] for c in fresh]).float()
            S = (S - raw.mean(0)) / raw.std(0).clamp(min=1e-6)
            dist = torch.cdist(V, S).min(1).values
        else:
            dist = -V.norm(dim=1)               # most typical first
        picked = []
        for _ in range(min(limit or len(fresh), len(fresh))):
            i = int(torch.argmax(dist))
            picked.append(fresh[i])
            near = torch.cdist(V, V[i:i + 1])[:, 0]
            dist = near if not seen and len(picked) == 1 else torch.minimum(dist, near)
            dist[[fresh.index(c) for c in picked]] = -float("inf")
        return picked

    def refresh_pool(self, progress=None):
        """Rebuild the ranking summaries the current backbone lacks: the shortlist, and any
        case she has started and left. Call when nobody is waiting (after new weights)."""
        started = [c for c in self.session.case_ids("pool")
                   if c not in self.complete and self.answers.get(c, 0) > 0]
        todo = [c for c in started + self.shortlist() if c not in self.summaries]
        for i, case_id in enumerate(todo):
            self.summarise(case_id)
            if progress is not None:
                progress(i + 1, len(todo), case_id)
        return len(todo)

    def adopt_pending(self):
        """Swap in published weights now. Only for a gap in which nobody is looking at a
        case (between sessions); during a session the swap waits for the next case."""
        if self._pending is None:
            return False
        self.set_backbone(self._pending)
        return True

    def _suggest(self, oc):
        """Is another case now a better use of her time? Never switches by itself."""
        if self.cfg.order != "uncertainty":
            return None
        rows = self.rank(current=oc.case_id)
        here = next((r for r in rows if r["current"]), None)
        there = next((r for r in rows if not r["current"]), None)
        if there is None:
            self._streak = (None, 0)
            return None
        here_pm = here["per_minute"] if here else 0.0
        if there["per_minute"] <= self.cfg.switch_margin * here_pm or there["per_minute"] <= 0:
            self._streak = (None, 0)
            return None
        last, n = self._streak
        n = n + 1 if last == there["case_id"] else 1
        self._streak = (there["case_id"], n)
        return {"case_id": there["case_id"],
                "ratio": round(there["per_minute"] / max(here_pm, 1e-9), 2),
                "streak": n, "stable": n >= self.cfg.switch_streak,
                "there_uncertain": there["uncertain"],
                "here_uncertain": here["uncertain"] if here else 0}

    # --------------------------------------------------------------- backbone

    def publish(self, backbone):
        """Offer new backbone weights. They are swapped in at the next gap between cases, so
        the picture never changes under the reader except in answer to her own input."""
        self._pending = backbone
        if self._current is None:
            self.set_backbone(backbone)

    def set_backbone(self, backbone):
        """Swap in new backbone weights now. Features change, so every stored feature vector
        is recomputed and the head restarts from the new backbone's own output layer."""
        self._pending = None
        revs = {c: oc.rev for c, oc in self.open.items()}
        self.backbone = backbone
        annotated = [c for c in self.session.cases if self.session.events(c)]
        was_open = list(self.open)
        self.open, self.bank, self.anchors, self.summaries, self.head = {}, {}, {}, {}, None
        for case_id in annotated:
            if case_id not in was_open:
                self._load(case_id)            # rebuilds this case's bank entry
        last = None
        for case_id in was_open:
            last = self.open[case_id] = self._load(case_id)
        if last is not None:
            self._fit(last)
        elif self.bank:
            self._fit_bank(self._bank_arrays())
        for oc in self.open.values():
            oc.rev = revs.get(oc.case_id, 0)       # revisions only ever go up
            self._refresh(oc)
        self._log("model", None, {}, {"versions": self.versions(),
                                      "annotated": len(annotated),
                                      "complete": len(self.complete)})

    def resume(self):
        """After a restart, or after answers were imported: rebuild the labels and the label
        bank of every answered case from the log and refit the head. Returns how many cases
        have answers."""
        annotated = [c for c in self.session.cases if self.session.events(c)]
        if annotated:
            self.set_backbone(self.backbone)
        return len(annotated)

    def warm(self, backbone, case_ids=None):
        """Compute and cache a backbone's embeddings for the answered cases, so that swapping
        it in later does not make her wait. Safe to call from the trainer thread."""
        if self.cache.max_bytes <= 0:
            return 0
        done = 0
        for case_id in (case_ids or [c for c, n in list(self.answers.items()) if n > 0]):
            def make(case_id=case_id):
                ct, spacing = volio.read_volume(self.session.cases[case_id]["ct"])
                return backbone.embed(ct, spacing), (tuple(ct.shape), tuple(spacing))
            self.cache.get((backbone.uid, case_id), make, "cpu")
            done += 1
        return done

    def newest_backbone(self):
        """The most recently published weights, whether or not they are swapped in yet."""
        return self._pending if self._pending is not None else self.backbone

    def versions(self):
        return {"backbone": int(self.backbone.version),
                "head": int(self.head.fits) if self.head is not None else 0}

    def status(self):
        return {"versions": self.versions(), "open": list(self.open),
                "annotated": sorted(c for c, a in self.answers.items() if a > 0),
                "complete": sorted(self.complete),
                "answers": int(sum(self.answers.values())),
                "pool": len(self.session.case_ids("pool")),
                "first_looks": [{k: r[k] for k in ("case", "order", "dice", "tp", "fp", "fn",
                                                   "pred_ml", "gt_ml", "answers")}
                                for r in self.first_looks]}

    # ------------------------------------------------------------- prediction

    def predict(self, case_id, raw=False):
        """Probability codes for any case under the current model (used for evaluation).
        raw=True gives the backbone's own output, without the live head."""
        if case_id in self.open and not raw:
            return self.open[case_id].codes
        emb, _ = self._embed(case_id)
        w, b = self.backbone.head_init() if raw else self.head.raw(0)
        return codec.codes_from_logits(emb.project(w, b))


POSITIVE, SHELL, NEGATIVE, IMPLICIT = 0, 1, 2, 3      # kinds of label-bank sample


def _public(questions):
    return [{k: v for k, v in q.items() if not k.startswith("_")} for q in questions]


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000.0, 1)
