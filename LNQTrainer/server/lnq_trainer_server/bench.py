"""Benchmark: run the robot under named variants and compare accuracy per expert minute.

A benchmark file is JSON:

    {
      "minutes": 60, "eval_every": 5, "test_cases": 20,
      "base":     {"engine": {...}, "head": {...}, "rules": {...}, "robot": {...},
                   "trainer": {...} or null},
      "variants": {"baseline": {}, "no-anchor": {"head": {"anchor": 0.0}}, ...}
    }

A variant may add "schedule": {"session_minutes": 60, "overnight_steps": 5000}: the reader
works in sessions, and between sessions the backbone trains with nobody waiting. Reader time
does not advance overnight; each measurement records how many nights came before it.

Every variant starts from the same backbone and the same cases, with an empty answer log, and
reports test-set Dice, node-level F1 and volume error against simulated minutes. Results are
written as one JSON per variant plus summary.json, so a run can be resumed and charted.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import time

from . import evaluate
from .engine import Engine, EngineConfig
from .head import HeadConfig
from .labels import Rules
from .robot import Robot, RobotConfig
from .session import Session
from .trainer import Trainer, TrainerConfig


def _merge(base, over):
    out = copy.deepcopy(base or {})
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def variant_session(template, root):
    """A fresh session over the same cases: same registry, empty answer log."""
    session = Session(root, create=True, config=dict(template.config, parent=template.root))
    for case_id, c in template.cases.items():
        session.add_case(case_id, c["ct"], patient=c["patient"], role=c["role"], gt=c["gt"])
    return session


def area_under(curve, key, minutes):
    """Mean of `key` over the session (trapezoid over simulated time, clipped at minutes)."""
    pts = sorted((min(r["minutes"], minutes), r[key]) for r in curve)
    if len(pts) < 2 or pts[-1][0] <= pts[0][0]:
        return pts[-1][1] if pts else 0.0
    area = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(pts, pts[1:]))
    return area / (pts[-1][0] - pts[0][0])


def run_variant(name, spec, template, backbone, out_dir, cache=None, prepared=None,
                minutes=60.0, eval_every=5.0, test_cases=None, log=print):
    path = os.path.join(out_dir, f"{name}.json")
    if os.path.exists(path):
        log(f"[{name}] already done")
        with open(path) as f:
            return json.load(f)
    t0 = time.time()
    root = os.path.join(out_dir, "sessions", name)
    # No result means the variant never finished. Its answers must not carry into this run:
    # a variant that resumed on a half-filled log started from the original backbone with 30
    # cases already answered, and its curve meant nothing.
    shutil.rmtree(root, ignore_errors=True)
    session = variant_session(template, root)
    cfg = EngineConfig(**spec.get("engine", {}))
    cfg.head = HeadConfig(**spec.get("head", {}))
    cfg.rules = Rules(**spec.get("rules", {}))
    engine = Engine(session, backbone, cfg, cache=cache)
    if prepared is not None and cfg.p_whisper == prepared.cfg.p_whisper \
            and cfg.p_display == prepared.cfg.p_display:
        engine.adopt(prepared)
    else:
        engine.prepare_pool()
    trainer = None
    if spec.get("trainer") is not None:
        trainer = Trainer(engine, TrainerConfig(**spec["trainer"]))
    rcfg = RobotConfig(**spec.get("robot", {}))
    prompter = None
    if rcfg.startup_tool == "prompt" and rcfg.startup_cases > 0:
        from .prompt import Clicker

        prompter = Clicker(str(backbone.device))
    robot = Robot(engine, rcfg, on_time=trainer.advance if trainer else None,
                  prompter=prompter)
    test = session.case_ids("test")[:test_cases]
    nights = [0]

    def measure():
        """The live head's picture, and separately what the backbone alone has learned."""
        row = evaluate.evaluate(engine, test)
        row["nights"] = nights[0]
        row["complete"] = len(engine.complete)      # cases she has certified so far
        raw = evaluate.evaluate(engine, test, raw=True)
        row.update(raw_dice=raw["dice"], raw_f1=raw["node_f1"], raw_tp=raw["tp"],
                   raw_fp=raw["fp"], raw_fn=raw["fn"], raw_volume_error=raw["volume_error"],
                   raw_sens_10mm=raw["sens_10mm"], raw_sens_15mm=raw["sens_15mm"])
        return row

    schedule = spec.get("schedule")
    if schedule and trainer is not None:
        curve, until = [], 0.0
        while until < minutes:
            until = min(until + schedule["session_minutes"], minutes)
            curve += robot.run(until, evaluate=measure, eval_every=eval_every)
            trainer.overnight(int(schedule["overnight_steps"]))
            # Morning: the new weights are in, and the cases worth choosing from are ranked
            # again under them.
            engine.adopt_pending()
            engine.refresh_pool()
            nights[0] += 1
            log(f"[{name}] night {nights[0]}: {trainer.stats()}")
        row = dict(measure(), minutes=round(robot.t / 60.0, 2), answers=robot.answers,
                   cases=robot.cases_seen, versions=engine.versions())
        curve.append(row)
        session.log_metric(kind="eval", **row)
    else:
        curve = robot.run(minutes, evaluate=measure, eval_every=eval_every)
    verbs = {}
    for row in robot.log:
        verbs[row["verb"]] = verbs.get(row["verb"], 0) + 1
    result = {
        "name": name, "spec": spec, "curve": curve, "verbs": verbs,
        "answers": robot.answers, "cases_seen": robot.cases_seen,
        "complete": len(engine.complete),
        "first_looks": engine.first_looks,
        "prompted": robot.prompted,
        "trainer": trainer.stats() if trainer else None,
        "final": {k: curve[-1][k] for k in ("dice", "node_f1", "volume_error", "fp", "fn")},
        "start": {k: curve[0][k] for k in ("dice", "node_f1", "volume_error", "fp", "fn")},
        "mean_dice": area_under(curve, "dice", minutes),
        "mean_f1": area_under(curve, "node_f1", minutes),
        "wall_s": round(time.time() - t0, 1),
    }
    with open(path + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(path + ".tmp", path)
    log(f"[{name}] dice {result['start']['dice']:.3f} -> {result['final']['dice']:.3f} "
        f"(mean {result['mean_dice']:.3f})  f1 {result['start']['node_f1']:.3f} -> "
        f"{result['final']['node_f1']:.3f}  answers {robot.answers}  "
        f"cases {robot.cases_seen}  wall {result['wall_s']} s")
    return result


def run(bench, template, backbone, out_dir, cache=None, only=None, log=print):
    os.makedirs(out_dir, exist_ok=True)
    base = bench.get("base", {})
    prepared = Engine(variant_session(template, os.path.join(out_dir, "sessions", "_prepared")),
                      backbone, EngineConfig(**base.get("engine", {})), cache=cache)
    t0 = time.time()
    prepared.prepare_pool(progress=lambda i, n, c: log(f"  pool {i}/{n} {c}")
                          if i % 10 == 0 or i == n else None)
    log(f"pool prepared in {time.time() - t0:.0f} s")
    results = []
    for name, over in bench["variants"].items():
        if only and name not in only:
            continue
        results.append(run_variant(
            name, _merge(base, over), template, backbone, out_dir, cache=cache,
            prepared=prepared, minutes=bench.get("minutes", 60.0),
            eval_every=bench.get("eval_every", 5.0), test_cases=bench.get("test_cases"),
            log=log))
    summary = [{"name": r["name"], "mean_dice": r["mean_dice"], "mean_f1": r["mean_f1"],
                "final": r["final"], "start": r["start"], "answers": r["answers"],
                "cases_seen": r["cases_seen"], "wall_s": r["wall_s"]} for r in results]
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return results
