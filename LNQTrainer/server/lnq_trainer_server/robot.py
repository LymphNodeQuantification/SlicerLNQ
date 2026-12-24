"""A simulated radiologist: answers the engine's questions from full ground truth.

The robot is a client like any other. It keeps its own copy of the probability codes, sees
only what a person would see, and uses the same verbs. What makes it a robot is that it looks
up the truth instead of reading the CT, and that it charges simulated seconds for each action,
so every result is expressed per minute of expert time.

For a question it does what the cheat sheet describes:
    nothing true under the candidate            -> remove
    a true node, and some iso-level fits it     -> confirm at that level (the extent slider)
    a true node, but no level fits              -> paint the node
To certify a case complete it also clicks every node the model missed.

mode "review" is the reader the web tool is built for. She only judges the candidates she is
shown: a false positive is removed, a true node is kept at the extent that fits it best, and
a candidate no extent fits is passed over. She never paints and never adds a node the model
did not offer, so everything the model learns from her comes from its own candidates.

She judges a thing once. A node she has kept is not kept again when another candidate turns
up on it: she tightens that candidate until it is clearly more of the node (kept) or clearly
not node (removed), and otherwise passes. A pass is told to the engine, which then stops
asking; a visit that changed no label means the case has nothing for her for now.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from . import candidates as C
from . import codec
from . import volio


@dataclass
class RobotConfig:
    mode: str = "quick"             # quick | complete | mixed | review
    questions_per_case: int = 8     # quick pass length
    review_questions: int = 40      # review: candidates looked at per case, at most
    accept_dice: float = 0.3        # review: the best extent is kept if it overlaps this well
    more_precision: float = 0.8     # review: more of a kept node is kept if this much is node
    certify_clean: bool = False     # review: tick "complete" when no true node is left out
    startup_cases: int = 0          # review: her first cases are painted in full and certified
                                    # (the model shows nothing to judge yet); judging starts after
    startup_tool: str = "paint"     # paint | prompt: outline start-up nodes with nnInteractive
    prompt_first: str = "box"       # her first prompt on a node: box (on one slice) | click
    prompt_corrections: int = 2     # corrective clicks at most
    prompt_accept: float = 0.5      # an outline overlapping the node less than this is no use:
                                    # she paints the node instead
    complete_every: int = 4         # mixed: every Nth case is certified complete
    min_score: float = 0.05         # quick pass stops when questions are this certain
    follow_suggestions: bool = True
    good_dice: float = 0.7          # an iso-level is acceptable at or above this overlap
    # seconds charged
    t_confirm: float = 3.0
    t_remove: float = 2.0
    t_extent: float = 3.0
    t_add: float = 6.0
    t_paint: float = 10.0
    t_paint_per_ml: float = 10.0
    t_skip: float = 2.0             # looking at a candidate and passing over it
    t_box: float = 5.0              # finding a node and dragging a box round it
    t_click: float = 3.0            # one corrective click, including judging the result
    t_switch: float = 20.0
    t_certify: float = 30.0
    # an imperfect reader
    miss_small: float = 0.0         # chance of overlooking a missed node under small_ml
    small_ml: float = 0.1
    large_ml: float = 50.0          # larger candidates are "large outputs", not questions
    seed: int = 0


_LEVELS = [codec.code(p) for p in (1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.35, 0.5,
                                   0.65, 0.8, 0.9, 0.97)]


class Robot:
    def __init__(self, engine, cfg=None, on_time=None, session=None, prompter=None):
        """engine: an Engine, or a client with the same methods. on_time(seconds) is called
        after each action, e.g. to let the trainer run. session: where the ground truth is,
        if the engine is remote. prompter: a prompt.Clicker, for startup_tool="prompt"."""
        self.engine = engine
        self.session = session or engine.session
        self.cfg = cfg or RobotConfig()
        self.on_time = on_time
        self.prompter = prompter
        self.prompted = {"kept": 0, "painted_instead": 0, "prompts": 0}
        self.t = 0.0
        self.answers = 0
        self.skipped = 0
        self.kept = {}               # case -> the true nodes she has already kept there
        self.changed = 0             # answers in this visit that wrote a label
        self._startup = False
        self.cases_seen = 0
        self.rng = np.random.default_rng(self.cfg.seed)
        self.log = []

    # ----- one case -----

    def _open(self, case_id):
        self._startup = self.cfg.mode == "review" and self.cases_seen < self.cfg.startup_cases
        reply = self.engine.open_case(case_id, t=self.t, user="robot")
        gt, _ = volio.read_volume(self.session.cases[case_id]["gt"])
        self.case_id = case_id
        self.level_display = reply["levels"]["display"]
        self.codes = codec.unpack_codes(reply["codes"])
        self.rev = reply["rev"]
        self.spacing = reply["spacing"]
        self.gt_lab, self.n_gt = C.label_components(gt > 0)
        self.voxel_ml = float(np.prod(self.spacing)) / 1000.0
        self.questions = reply["questions"]
        self.suggestion = None
        self.asked = set()
        self.changed = 0
        if self.prompter is not None:
            if self._startup and self.cfg.startup_tool == "prompt":
                self.prompter.set_image(volio.read_volume(self.session.cases[case_id]["ct"])[0])
            elif not self._startup:
                self.prompter.close()           # the start-up is over: free the GPU memory
                self.prompter = None
        if reply.get("show_candidates") is False and self.cfg.mode != "complete" \
                and not self._startup:
            # In her first cases the candidates start hidden. A reader who judges candidates
            # has to switch them on, and the record says that she did.
            note = getattr(self.engine, "note", None)
            if note is not None:
                note(case_id, "display", t=self.t, user="robot", candidates=True)
        self._spend(self.cfg.t_switch)
        self.cases_seen += 1

    def _spend(self, seconds):
        self.t += seconds
        if self.on_time is not None:
            self.on_time(seconds)

    def _send(self, verb, seconds, fit=None, **kw):
        if fit is not None:
            kw["note"] = {"fit": fit}       # how well the chosen extent matched the truth
        if kw.get("note") is None:
            kw.pop("note", None)
        reply = self.engine.answer(self.case_id, verb, t=self.t, user="robot",
                                   have=self.rev, **kw)
        if "codes" in reply:                    # the server sent a whole new picture
            self.codes = codec.unpack_codes(reply["codes"])
        elif "delta" in reply:
            self.codes = codec.unpack_codes(reply["delta"], self.codes)
        self.rev = reply["rev"]
        self.questions = reply["questions"]
        if reply.get("event") is None:
            return reply
        self.suggestion = reply["suggestion"]
        if verb == "pass":
            self.skipped += 1
        else:
            self.answers += 1
            self.changed += 1
        self.log.append({"t": self.t, "case": self.case_id,
                         "verb": "skip" if verb == "pass" else verb})
        self._spend(seconds)
        return reply

    def _pass(self, q, why, fit=None):
        """Look at a candidate and leave it as it is. The engine is told, so it is not put
        in front of her again while the same model draws it."""
        note = {"why": why}
        if fit is not None:
            note["fit"] = round(float(fit), 3)
        if q is None:
            return None
        return self._send("pass", self.cfg.t_skip, seed=q["seed"], level=q["level"],
                          question=q["id"], note=note)

    def _node_voxels(self, g):
        return np.flatnonzero(self.gt_lab.reshape(-1) == g)

    def _best_level(self, node, default_level):
        """The iso-level whose component around the node's peak best matches the node."""
        codes_flat = self.codes.reshape(-1)
        peak = node[int(np.argmax(codes_flat[node]))]
        seed = np.unravel_index(int(peak), self.codes.shape)
        peak_code = int(codes_flat[peak])
        best = (0.0, None)
        # From the tightest level down. A component more than `too_big` times the node cannot
        # reach an acceptable overlap, and lower levels only grow it, so stop there.
        too_big = int(node.size * (2.0 / self.cfg.good_dice - 1.0)) + 1
        for level in sorted(set(_LEVELS + [int(default_level)]), reverse=True):
            if level > peak_code:
                continue
            comp = C.grow(self.codes, seed, level, limit=too_big)
            if comp is None:
                break
            dice = 2.0 * np.intersect1d(comp, node, assume_unique=True).size \
                / (comp.size + node.size)
            if dice > best[0]:
                best = (dice, level)
        return seed, best

    def _mark_node(self, g, default_level, q=None):
        """Label true node g: by iso-level if one fits, else by painting it. q is the
        question that led to it, if any."""
        question = None if q is None else q["id"]
        cfg = self.cfg
        node = self._node_voxels(g)
        seed, (dice, level) = self._best_level(node, default_level)
        review = cfg.mode == "review" and not self._startup
        if self._startup:
            level = None                    # candidates are hidden: she outlines the node
            if self.prompter is not None and cfg.startup_tool == "prompt":
                reply = self._prompt_node(g, node)
                if reply is not None:
                    return reply
        if level is not None and dice >= (cfg.accept_dice if review else cfg.good_dice):
            seconds = cfg.t_confirm + (cfg.t_extent if level != default_level else 0.0)
            self.kept.setdefault(self.case_id, set()).add(g)
            return self._send("confirm", seconds, seed=[int(seed[2]), int(seed[1]), int(seed[0])],
                              level=int(level), question=question, fit=round(float(dice), 3))
        if review:
            # No extent fits (the candidate runs into its surroundings at every level) and
            # she does not paint: she moves on, and the log says she looked.
            return self._pass(q, "no extent fits", dice)
        seconds = cfg.t_paint + cfg.t_paint_per_ml * node.size * self.voxel_ml
        return self._send("paint", seconds, voxels=node, value=1, question=question)

    def _prompt_node(self, g, node):
        """Outline true node g with the prompt tool: a box (or click), then corrections while
        it is off. The outline is kept as it comes out, imperfect or not, which is what she
        would do; only one that misses the node is thrown away (and the node painted)."""
        from . import prompt

        cfg = self.cfg
        truth = self.gt_lab == g
        seconds, n, mask = 0.0, 0, None
        for kind, mask in prompt.simulate(self.prompter, truth, first=cfg.prompt_first,
                                          corrections=cfg.prompt_corrections):
            seconds += cfg.t_box if kind == "box" else cfg.t_click
            n += 1
        self.prompted["prompts"] += n
        got = np.flatnonzero(mask.reshape(-1))
        dice = 2.0 * np.intersect1d(got, node, assume_unique=True).size / max(1, got.size + node.size)
        if dice < cfg.prompt_accept:
            self.prompted["painted_instead"] += 1
            self._spend(seconds)                # the attempt cost her time all the same
            return None
        self.prompted["kept"] += 1
        return self._send("paint", seconds + cfg.t_confirm, voxels=got, value=1,
                          note=dict(prompt.TOOL, model=self.prompter.model, prompts=n,
                                    first=cfg.prompt_first, fit=round(float(dice), 3)))

    def _answer_question(self, q):
        self.asked.add(q["id"])
        if q["ml"] > self.cfg.large_ml:
            # A blob far larger than a node (the model lighting up a whole region). As in LNQ
            # Annotate, a large output is not answered as one thing; she marks the true nodes
            # in it instead, which certifying a case does.
            return None
        seed = (q["seed"][2], q["seed"][1], q["seed"][0])
        comp = C.grow(self.codes, seed, q["level"])
        hits = self.gt_lab.reshape(-1)[comp]
        hits = hits[hits > 0]
        if hits.size == 0:
            return self._send("remove", self.cfg.t_remove, seed=q["seed"], level=q["level"],
                              question=q["id"])
        if self.cfg.mode == "review" and not self._startup:
            done = self._labelled_nodes() | self.kept.get(self.case_id, set())
            fresh = hits[~np.isin(hits, list(done))]
            if fresh.size == 0:
                return self._leftover(q, seed)
            hits = fresh
        g = int(np.bincount(hits).argmax())
        return self._mark_node(g, q["level"], q)

    def _leftover(self, q, seed):
        """A candidate that touches only nodes she has already kept. She tightens it (the
        extent slider) until it is clearly one thing: not node at all, and she removes it; or
        node tissue her kept outline left out, and she keeps that too. Otherwise she passes."""
        cfg = self.cfg
        truth = self.gt_lab.reshape(-1) > 0
        positive = self.engine.labels(self.case_id)["positive"]
        peak = int(self.codes[seed])
        for level in sorted(v for v in set(_LEVELS + [int(q["level"])])
                            if q["level"] <= v <= peak):
            comp = C.grow(self.codes, seed, level)
            inside = int(truth[comp].sum())
            seconds = cfg.t_extent if level != q["level"] else 0.0
            if inside == 0:
                return self._send("remove", cfg.t_remove + seconds, seed=q["seed"],
                                  level=int(level), question=q["id"])
            new = int((~np.isin(comp, positive)).sum())
            if inside >= cfg.more_precision * comp.size and new >= max(5, 0.2 * comp.size):
                return self._send("confirm", cfg.t_confirm + seconds, seed=q["seed"],
                                  level=int(level), question=q["id"],
                                  note={"more": True, "fit": round(inside / comp.size, 3)})
        return self._pass(q, "already kept")

    def _next_question(self, kinds=("contour", "whisper"), min_score=0.0):
        for q in self.questions:
            if q["id"] not in self.asked and q["kind"] in kinds and q["score"] >= min_score:
                return q
        return None

    def _labelled_nodes(self):
        """True nodes that already carry a positive answer on most of their voxels."""
        positive = self.engine.labels(self.case_id)["positive"]
        pos = np.bincount(self.gt_lab.reshape(-1)[positive], minlength=self.n_gt + 1)
        size = np.bincount(self.gt_lab.reshape(-1), minlength=self.n_gt + 1)
        return {g for g in range(1, self.n_gt + 1) if pos[g] >= 0.5 * size[g]}

    def _certify(self):
        """Answer the top questions, mark every true node, then certify the case complete.

        She does not remove every false positive first: certifying declares everything left
        unmarked to be background, and that is the cheaper way to say it."""
        cfg = self.cfg
        self._spend(cfg.t_certify)
        for _ in range(0 if self._startup else cfg.questions_per_case):
            q = self._next_question(min_score=cfg.min_score)
            if q is None:
                break
            self._answer_question(q)
        done = self._labelled_nodes()
        for g in range(1, self.n_gt + 1):
            if g in done:
                continue
            node = self._node_voxels(g)
            if node.size * self.voxel_ml < cfg.small_ml and self.rng.random() < cfg.miss_small:
                continue
            self._spend(cfg.t_add - cfg.t_confirm)      # finding it costs more than confirming
            self._mark_node(g, self.level_display)
        self.engine.close_case(self.case_id, complete=True, t=self.t, user="robot")

    def _quick_pass(self):
        cfg = self.cfg
        asked = 0
        review = cfg.mode == "review"
        limit = cfg.review_questions if review else cfg.questions_per_case
        while asked < limit:
            if review:
                # Every blob on the screen is hers to judge, however sure the model is of
                # it; the fainter "did we miss one?" candidates only while they are in doubt.
                q = self._next_question(kinds=("contour",)) or \
                    self._next_question(kinds=("whisper",), min_score=cfg.min_score)
            else:
                q = self._next_question(min_score=cfg.min_score)
            if q is None:
                break
            self._answer_question(q)
            asked += 1
            if (cfg.follow_suggestions and self.suggestion is not None
                    and self.suggestion["stable"]):
                switch_to = self.suggestion["case_id"]
                self.engine.close_case(self.case_id, t=self.t, user="robot")
                return asked, switch_to
        clean = False
        if review and cfg.certify_clean and asked:
            # The "complete" tick of the web tool: every node in the scan is right. Only she
            # can say so, and only when nothing she can see is missing.
            clean = len(self._labelled_nodes()) == self.n_gt
            if clean:
                self._spend(cfg.t_certify)
        self.engine.close_case(self.case_id, complete=clean, t=self.t, user="robot")
        return asked, None

    # ----- a session -----

    def run(self, minutes, evaluate=None, eval_every=10.0, max_cases=None):
        """Work for `minutes` of simulated time. `evaluate()` -> dict is called at t=0 and
        every eval_every minutes; returns the list of those measurements."""
        cfg = self.cfg
        curve, next_eval = [], 0.0
        exhausted = set()

        def measure():
            nonlocal next_eval
            if evaluate is not None and self.t / 60.0 >= next_eval:
                row = dict(evaluate(), minutes=round(self.t / 60.0, 2), answers=self.answers,
                           cases=self.cases_seen, versions=self.engine.versions())
                curve.append(row)
                self.session.log_metric(kind="eval", **row)
                next_eval = self.t / 60.0 + eval_every

        note = getattr(self.engine, "note", None)
        if note is not None:
            # First line of this sitting in the record; it also puts the record on her clock.
            note(None, "session", t=self.t, user="robot", minutes=minutes,
                 robot=dataclasses.asdict(cfg))
        measure()
        case_id = self.engine.next_case()
        while case_id is not None and self.t < minutes * 60.0:
            if max_cases is not None and self.cases_seen >= max_cases:
                break
            self._open(case_id)
            certify = cfg.mode == "complete" or self._startup or (
                cfg.mode == "mixed" and self.cases_seen % cfg.complete_every == 0)
            switch_to = None
            if certify:
                self._certify()
            else:
                asked, switch_to = self._quick_pass()
                if asked == 0 or (cfg.mode == "review" and self.changed == 0):
                    exhausted.add(case_id)      # nothing there for her until the model moves
            measure()
            case_id = switch_to or self.engine.next_case(current=case_id, exclude=exhausted)
        if evaluate is not None:
            next_eval = 0.0
            measure()
        return curve
