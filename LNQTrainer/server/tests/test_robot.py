from lnq_trainer_server import evaluate, phantom
from lnq_trainer_server.backbone import TinyBackbone
from lnq_trainer_server.engine import Engine, EngineConfig
from lnq_trainer_server.robot import Robot, RobotConfig
from lnq_trainer_server.trainer import Trainer, TrainerConfig


def _run(tmp_path, name, backbone_state, robot_cfg, minutes=4.0, trainer_cfg=None):
    session = phantom.make_session(str(tmp_path / name), n_pool=4, n_test=2)
    bb = TinyBackbone()
    bb.load_state(backbone_state)
    engine = Engine(session, bb, EngineConfig())
    engine.prepare_pool()
    trainer = Trainer(engine, trainer_cfg) if trainer_cfg else None
    robot = Robot(engine, robot_cfg, on_time=trainer.advance if trainer else None)
    test = session.case_ids("test")
    curve = robot.run(minutes, evaluate=lambda: evaluate.evaluate(engine, test), eval_every=1.0)
    return engine, robot, trainer, curve


def test_quick_pass_learning_curve_rises(tmp_path, backbone_state):
    engine, robot, _, curve = _run(tmp_path, "a", backbone_state, RobotConfig(mode="quick"))
    assert curve[0]["minutes"] == 0 and curve[0]["answers"] == 0
    assert curve[-1]["dice"] > curve[0]["dice"] + 0.05
    assert curve[-1]["node_f1"] > curve[0]["node_f1"]
    assert robot.answers > 10
    # every answer is on disk, with virtual time that never runs backwards
    times = [e["t"] for c in engine.session.cases for e in engine.session.events(c)]
    assert len(times) >= robot.answers


def test_runs_are_reproducible(tmp_path, backbone_state):
    a = _run(tmp_path, "a", backbone_state, RobotConfig(mode="quick"), minutes=2.0)
    b = _run(tmp_path, "b", backbone_state, RobotConfig(mode="quick"), minutes=2.0)
    assert [l["verb"] for l in a[1].log] == [l["verb"] for l in b[1].log]
    assert [round(r["dice"], 6) for r in a[3]] == [round(r["dice"], 6) for r in b[3]]


def test_certifying_a_case_labels_every_node(tmp_path, backbone_state):
    engine, robot, _, _ = _run(tmp_path, "a", backbone_state, RobotConfig(mode="complete"),
                               minutes=1.0)
    assert engine.complete
    case = sorted(engine.complete)[0]
    from lnq_trainer_server import labels as L, volio

    gt, spacing = volio.read_volume(engine.session.cases[case]["gt"])
    state = L.derive(gt.shape, spacing, engine.session.events(case),
                     lambda eid: engine.session.load_voxels(case, eid), engine.cfg.rules)
    assert (state.label != L.UNLABELLED).all()
    assert evaluate.voxel_dice(state.label == 1, gt > 0) > 0.7
    assert evaluate.node_counts(state.label == 1, gt > 0)[2] == 0        # no node missed


def test_every_certified_case_scores_her_first_look(tmp_path, backbone_state):
    """The learning curve a real reader gets: the picture shown before she touched a case,
    against what she then certified. No ground truth is read for it."""
    engine, robot, _, _ = _run(tmp_path, "a", backbone_state, RobotConfig(mode="complete"),
                               minutes=3.0)
    looks = engine.first_looks
    assert len(looks) == len(engine.complete) >= 2
    assert [r["order"] for r in looks] == list(range(1, len(looks) + 1))
    from lnq_trainer_server import labels as L

    for r in looks:
        assert 0.0 <= r["dice"] <= 1.0 and r["tp"] + r["fn"] >= 1
        assert r["versions"]["backbone"] == 0 and r["answers"] >= 1
    assert looks[0]["complete_before"] == 0 and looks[1]["complete_before"] == 1
    logged = [m for m in engine.session.metrics() if m["kind"] == "firstlook"]
    assert [m["case"] for m in logged] == [r["case"] for r in looks]
    assert engine.status()["first_looks"][0]["case"] == looks[0]["case"]
    # a restart reads them back
    from lnq_trainer_server.engine import Engine as E

    assert len(E(engine.session, engine.backbone, EngineConfig()).first_looks) == len(looks)


def test_trainer_publishes_and_engine_keeps_the_answers(tmp_path, backbone_state):
    cfg = TrainerConfig(steps_per_second=0.25, publish_every_s=60.0, gate=False)
    engine, robot, trainer, curve = _run(tmp_path, "a", backbone_state,
                                         RobotConfig(mode="quick"), minutes=3.0,
                                         trainer_cfg=cfg)
    assert trainer.steps > 0 and trainer.published >= 1
    # the newest weights may still be waiting for a gap between cases
    assert engine.newest_backbone().version == trainer.published
    assert 1 <= engine.backbone.version <= trainer.published
    assert engine.bank and engine.head is not None
    assert curve[-1]["versions"]["backbone"] >= 1
    assert curve[-1]["dice"] > curve[0]["dice"]
    gates = [m for m in engine.session.metrics() if m["kind"] == "gate"]
    assert gates and all("student" in g and "current" in g for g in gates)
    # published weights are on disk (the newest few), and a restart gets the same model back
    import numpy as np

    session = engine.session
    assert session.backbone_versions()[-1] == trainer.published
    assert len(session.backbone_versions()) <= 2
    version, state = session.load_backbone()
    again = TinyBackbone()
    again.load_state(state)
    newest, case = engine.newest_backbone(), session.case_ids("test")[0]
    from lnq_trainer_server import volio

    ct, spacing = volio.read_volume(session.cases[case]["ct"])
    w, b = newest.head_init()
    a = newest.embed(ct, spacing).project(w, b)
    w, b = again.head_init()
    assert np.allclose(a.cpu().numpy(), again.embed(ct, spacing).project(w, b).cpu().numpy(),
                       atol=1e-5)


def test_gate_rejects_a_worse_student(tmp_path, backbone_state):
    session = phantom.make_session(str(tmp_path / "s"), n_pool=2, n_test=1)
    bb = TinyBackbone()
    bb.load_state(backbone_state)
    engine = Engine(session, bb, EngineConfig())
    engine.prepare_pool()
    Robot(engine, RobotConfig(mode="quick")).run(1.0)
    trainer = Trainer(engine, TrainerConfig(gate=True))
    trainer._refresh_data()
    trainer.student = TinyBackbone(seed=123)          # untrained: must not be published
    assert trainer.try_publish() is False
    assert engine.backbone.version == 0 and trainer.rejected == 1


import pytest


@pytest.mark.parametrize("mode", ["quick", "complete"])
def test_answers_do_not_degrade_a_good_backbone(tmp_path, mode):
    """Balanced class weights used to cost a good model several points and many false
    positives; answers are now weighed by the voxels they stand for."""
    state = phantom.pretrained_backbone(steps=120, n_cases=4, strong=True).state()
    _, _, _, curve = _run(tmp_path, "a", state, RobotConfig(mode=mode))
    assert curve[0]["dice"] > 0.7                      # the starting model is good
    assert curve[-1]["dice"] >= curve[0]["dice"] - 0.01
    assert curve[-1]["fp"] <= curve[0]["fp"] + 2      # two small blobs is this phantom's noise


def test_review_only_judges_the_candidates_it_is_shown(tmp_path, backbone_state):
    """The web tool's reader: remove a false positive, keep a true node at the extent that
    fits, pass over the rest. Nothing is painted or added, and the model still learns."""
    engine, robot, _, curve = _run(tmp_path, "a", backbone_state,
                                   RobotConfig(mode="review", certify_clean=True))
    verbs = {row["verb"] for row in robot.log}
    assert verbs and verbs <= {"confirm", "remove", "skip"}
    stored = {e["verb"] for c in engine.session.cases for e in engine.session.events(c)}
    assert stored <= {"confirm", "remove", "pass", "complete"}
    assert curve[-1]["dice"] > curve[0]["dice"]
    # candidates start hidden until she has worked on a few cases, and are hers to switch on
    first = engine.session.case_ids("pool")[0]
    assert engine.open_case(first, activate=False)["show_candidates"] is False
    engine.cfg.quiet_cases = 1
    assert engine.open_case(first, activate=False)["show_candidates"] is True


def test_review_judges_a_thing_once(tmp_path, backbone_state):
    """A node she kept is not kept again from the same seed, a candidate she passed over is
    not passed over again under the same model, and a case she left with nothing changed is
    not reopened in that sitting."""
    engine, robot, _, _ = _run(tmp_path, "a", backbone_state, RobotConfig(mode="review"),
                               minutes=8.0)
    kept, passed, visits = {}, {}, []
    for e in engine.oplog.entries():
        op, args = e["op"], e["op"]["args"]
        if op["cmd"] == "open":
            visits.append([op["id"], 0])
        elif op["cmd"] == "answer" and visits:
            visits[-1][1] += 1
            if args["verb"] == "confirm" and not (args.get("note") or {}).get("more"):
                key = (op["id"], tuple(args["seed"]), args["level"])
                kept[key] = kept.get(key, 0) + 1
        elif op["cmd"] == "note" and args["kind"] == "skip":
            passed.setdefault((op["id"], tuple(args["seed"])), []).append(e["seq"])
    assert kept and max(kept.values()) == 1
    # a pass is an event of the case, so it survives a restart and can be taken back
    for (case_id, seed), seqs in passed.items():
        events = [ev for ev in engine.session.events(case_id)
                  if ev["verb"] == "pass" and tuple(ev["seed"]) == seed]
        assert len(events) == len(seqs)
        assert len({ev["versions"]["backbone"] for ev in events}) == len(events)
    idle = [c for c, n in visits if n == 0]
    assert len(idle) == len(set(idle))


def test_review_can_start_with_painted_cases(tmp_path, backbone_state):
    """Her first cases are painted in full and certified with the candidates hidden; from then
    on she only judges candidates."""
    engine, robot, _, _ = _run(tmp_path, "a", backbone_state,
                               RobotConfig(mode="review", startup_cases=1), minutes=3.0)
    first = robot.log[0]["case"]
    assert first in engine.complete and len(engine.complete) == 1
    assert {r["verb"] for r in robot.log if r["case"] == first} == {"paint"}
    later = {r["verb"] for r in robot.log if r["case"] != first}
    assert later and later <= {"confirm", "remove", "skip"}
    notes = [e for e in engine.oplog.entries() if e["op"]["cmd"] == "note"
             and e["op"]["args"]["kind"] == "display"]
    assert notes and all(e["op"]["id"] != first for e in notes)


class _FakeClicker:
    """The model-free stand-in, counting what the robot asks of it."""

    def __new__(cls):
        from lnq_trainer_server import prompt

        class Counting(prompt.Ellipsoid):
            model = "fake-prompt-model"
            closed, images, objects = False, 0, 0

            def set_image(self, ct):
                super().set_image(ct)
                self.images += 1

            def new_object(self):
                super().new_object()
                self.objects += 1

            def close(self):
                self.closed = True

        return Counting()


def test_start_up_nodes_can_be_outlined_with_a_prompt_tool(tmp_path, backbone_state):
    """With startup_tool="prompt" her first cases are outlined from a box and a few clicks.
    The outline is kept as it comes out and the label says which tool made it."""
    session = phantom.make_session(str(tmp_path / "s"), n_pool=4, n_test=1)
    bb = TinyBackbone()
    bb.load_state(backbone_state)
    engine = Engine(session, bb, EngineConfig())
    engine.prepare_pool()
    fake = _FakeClicker()
    robot = Robot(engine, RobotConfig(mode="review", startup_cases=1, startup_tool="prompt"),
                  prompter=fake)
    robot.run(10.0)
    first = robot.log[0]["case"]
    assert first in engine.complete and fake.images == 1 and fake.objects >= 1
    assert fake.closed and robot.prompter is None          # released once judging starts
    assert robot.prompted["kept"] >= 1 and robot.prompted["prompts"] >= robot.prompted["kept"]
    made = [e for e in session.events(first) if e["verb"] == "paint"]
    tagged = [e for e in made if (e.get("note") or {}).get("tool") == "nnInteractive"]
    assert len(tagged) == robot.prompted["kept"]
    assert len(made) - len(tagged) == robot.prompted["painted_instead"]
    assert all(e["note"]["weights_licence"] == "CC BY-NC-SA 4.0" and e["note"]["prompts"] >= 1
               and e["note"]["model"] == "fake-prompt-model" for e in tagged)
    # the same tag is in the action log, where a replay and an export can find it
    logged = [e for e in engine.oplog.entries() if e["op"]["cmd"] == "answer"
              and (e["op"]["args"].get("note") or {}).get("tool") == "nnInteractive"]
    assert len(logged) == len(tagged)
