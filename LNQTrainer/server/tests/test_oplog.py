"""The action log: what she did and what she was shown, replayable without a model."""
import json
import os

import numpy as np

from lnq_trainer_server import codec, phantom
from lnq_trainer_server.backbone import TinyBackbone
from lnq_trainer_server.engine import Engine, EngineConfig
from lnq_trainer_server.oplog import OpLog
from lnq_trainer_server.robot import Robot, RobotConfig


def test_blobs_round_trip_and_are_content_addressed(tmp_path):
    log = OpLog(str(tmp_path / "oplog"), name="t")
    idx = np.array([3, 4, 5, 900, 70000], dtype=np.int64)
    ref = log.voxels(idx)
    assert ref["hash"].startswith("sha256-") and ref["delta"] and ref["dtype"] == "<u4"
    assert np.array_equal(log.read_blob(ref), idx)
    assert log.voxels(idx)["hash"] == ref["hash"]
    assert len(os.listdir(tmp_path / "oplog" / "blobs")) == 1
    codes = np.zeros((4, 5, 6), dtype=np.uint16)
    codes[1, 2, 3] = 40000
    full = log.picture(codes)
    assert full["full"] and "levels" not in full
    assert np.array_equal(log.read_picture(full, codes.shape), codes)
    after = codes.copy()
    after[0, 0, 1], after[1, 2, 3] = 7, 0
    delta = log.picture(after, codes)
    assert not delta["full"] and delta["voxels"] == 2
    assert np.array_equal(log.read_picture(delta, codes.shape, codes), after)
    bands = np.searchsorted([10, 30000], codes, side="right").astype(np.uint8)
    banded = log.picture(bands, None, levels=[10, 30000])
    assert banded["levels"] == [10, 30000] and banded["val"]["dtype"] == "<u1"
    assert log.read_picture(banded, codes.shape)[1, 2, 3] == 2


def test_a_session_replays_from_its_log_alone(tmp_path, backbone_state):
    session = phantom.make_session(str(tmp_path / "s"), n_pool=3, n_test=1)
    bb = TinyBackbone()
    bb.load_state(backbone_state)
    engine = Engine(session, bb, EngineConfig())
    engine.prepare_pool()
    robot = Robot(engine, RobotConfig(mode="review"))
    robot.run(2.0)
    log = OpLog(os.path.join(session.root, "oplog"))
    assert log.meta["kind"] == "lnq-trainer" and log.meta["clock"] == "virtual"
    assert log.meta["quant"] == codec.QUANT_ID
    entries = log.entries()
    assert [e["seq"] for e in entries] == list(range(1, len(entries) + 1))
    assert all(a["t"] <= b["t"] for a, b in zip(entries, entries[1:]))
    cmds = [e["op"]["cmd"] for e in entries]
    assert {"next", "open", "answer", "close"} <= set(cmds)
    assert sum(c == "answer" for c in cmds) == robot.answers
    for e in entries:
        assert e["kind"] == "cmd" and e["op"]["op"] == "cmd" and e["op"]["id"]
        json.dumps(e)                               # nothing in a line but plain JSON
    answers = [e for e in entries if e["op"]["cmd"] == "answer"]
    assert all(e["origin"] == "robot" and e["role"] == "agent" for e in answers)
    assert {e["op"]["args"]["verb"] for e in answers} <= {"confirm", "remove"}
    assert all("voxels" in e["data"] and "questions" in e["data"] for e in answers)
    # Replaying the pictures from the log gives, for every case, the picture the engine
    # holds, at the logged levels.
    pictures, shapes, levels = {}, {}, None
    for e in entries:
        case, cmd, data = e["op"]["id"], e["op"]["cmd"], e["data"]
        if cmd == "open":
            shapes[case] = tuple(data["shape"])
            pictures[case] = log.read_picture(data["picture"], shapes[case])
            levels = data["picture"]["levels"]
            assert data["show_candidates"] is False     # nobody has done five cases yet
        elif cmd in ("answer", "undo") and "picture" in data:
            assert not data["picture"]["full"]
            pictures[case] = log.read_picture(data["picture"], shapes[case], pictures[case])
    assert pictures and levels == sorted(codec.code(p) for p in engine.cfg.record_levels)
    checked = 0
    for case, bands in pictures.items():
        oc = engine.open.get(case)
        if oc is not None and oc.logged is not None:
            assert np.array_equal(bands, np.searchsorted(levels, oc.codes, side="right"))
            assert bands.max() <= len(levels)
            checked += 1
    assert checked
    # her last answer on a case: the pinned voxels in the log are the ones the engine reports
    last = answers[-1]
    pos = log.read_blob(last["data"]["positive"])
    assert np.array_equal(pos, engine._pinned(engine._get(last["op"]["id"]))[0])
