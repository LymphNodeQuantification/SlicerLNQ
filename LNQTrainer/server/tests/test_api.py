import numpy as np
import pytest
from fastapi.testclient import TestClient

from lnq_trainer_server import codec, evaluate
from lnq_trainer_server.api import create_app
from lnq_trainer_server.client import Client
from lnq_trainer_server.robot import Robot, RobotConfig


class _InProcess(Client):
    """The real Client, with its HTTP session replaced by FastAPI's test client."""

    def __init__(self, app, token):
        self.url, self.timeout = "", 60.0
        self.http = TestClient(app)
        self.http.headers["Authorization"] = f"Bearer {token}"


@pytest.fixture
def client(engine):
    engine.prepare_pool()
    return _InProcess(create_app(engine, "secret"), "secret")


def test_token_is_required(engine):
    http = TestClient(create_app(engine, "secret"))
    assert http.get("/status").status_code == 401
    assert http.get("/status", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert http.get("/status", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_open_answer_undo_over_http(client, engine, session):
    case = client.next_case()
    opened = client.open_case(case)
    codes = codec.unpack_codes(opened["codes"])
    assert np.array_equal(codes, engine.open[case].codes)
    q = opened["questions"][0]
    reply = client.answer(case, "remove", seed=q["seed"], level=q["level"], have=opened["rev"],
                          user="tester")
    codes = codec.unpack_codes(reply["delta"], codes)
    assert np.array_equal(codes, engine.open[case].codes)
    assert reply["event"]["user"] == "tester"
    labels = client.labels(case)
    assert labels["negative"].size == reply["labels"]["negative"] > 0
    assert [e["verb"] for e in client.events(case)] == ["remove"]
    undone = client.undo(case, reply["event"]["id"], have=reply["rev"])
    assert undone["labels"]["negative"] == 0
    assert client.status()["answers"] == 0
    rows = client.cases()
    assert {r["case_id"] for r in rows} == set(session.cases)
    http = client.http
    assert http.post("/cases/nope/open", json={}).status_code == 404
    assert http.post(f"/cases/{case}/answer", json={"verb": "dance"}).status_code == 400


def test_painted_voxels_travel_as_a_voxel_set(client, engine):
    case = client.next_case()
    opened = client.open_case(case)
    voxels = np.array([10, 11, 12, 500, 501], dtype=np.int64)
    reply = client.answer(case, "paint", voxels=voxels, value=1, have=opened["rev"])
    assert reply["labels"]["positive"] == 5
    assert np.array_equal(client.labels(case)["positive"], voxels)


def test_ct_endpoint_serves_the_file(client, session, tmp_path):
    # (Client.download_ct streams with requests; the test transport has no streaming.)
    case = session.case_ids("pool")[0]
    r = client.http.get(f"/cases/{case}/ct")
    assert r.status_code == 200
    path = tmp_path / "ct.npz"
    path.write_bytes(r.content)
    assert np.array_equal(np.load(path)["array"], np.load(session.cases[case]["ct"])["array"])


def test_the_robot_runs_unchanged_over_http(client, engine, session):
    test = session.case_ids("test")
    robot = Robot(client, RobotConfig(mode="mixed", complete_every=2), session=session)
    curve = robot.run(2.0, evaluate=lambda: evaluate.evaluate(engine, test), eval_every=1.0)
    assert robot.answers > 5 and curve[-1]["dice"] > curve[0]["dice"]
    assert client.status()["complete"]                     # the mixed policy certified a case


def test_a_browser_follows_the_action_log(client, engine, session):
    """The web reader posts actions with reply="log" and reads everything else (the picture,
    the questions, the voxel sets) from the log's entries and blobs."""
    import gzip

    http = client.http
    case = client.next_case()
    head = http.post(f"/cases/{case}/open", json={"reply": "log", "user": "tagwa"}).json()
    assert set(head) <= {"head", "rev", "complete", "case_id"} and head["head"] >= 1
    meta = http.get("/oplog/session.json").json()
    assert meta["kind"] == "lnq-trainer" and meta["live"] and meta["head"] == head["head"]
    entries = http.get("/oplog/entries", params={"after": 0}).json()
    opened = [e for e in entries if e["op"]["cmd"] == "open"][-1]
    assert opened["origin"] == "tagwa" and opened["role"] == "human"
    assert opened["data"]["show_candidates"] is False
    ref = opened["data"]["picture"]["idx"]
    raw = gzip.decompress(http.get(f"/oplog/blobs/{ref['hash']}").content)
    assert len(raw) == ref["size"]
    assert http.get("/oplog/blobs/session.json").status_code == 404      # only blob names
    assert http.get("/oplog/blobs/sha256-" + "0" * 64).status_code == 404
    # the extent slider: what would this candidate be at another level?
    q = opened["data"]["questions"][0]
    shown = http.post(f"/cases/{case}/preview", json={"seed": q["seed"], "level": q["level"]}).json()
    assert shown["voxels"]["count"] == q["voxels"] and shown["level"] == q["level"]
    wider = http.post(f"/cases/{case}/preview",
                      json={"seed": q["seed"], "level": max(1, q["level"] - 4000)}).json()
    assert wider["voxels"]["count"] >= shown["voxels"]["count"]
    # an answer: the reply only says where the log now ends
    r = http.post(f"/cases/{case}/answer", json={
        "verb": "remove", "seed": q["seed"], "level": q["level"], "question": q["id"],
        "have": opened["data"]["rev"], "user": "tagwa", "reply": "log"}).json()
    assert r["event"] == "e00000" and "delta_b64" not in r and r["head"] > head["head"]
    new = http.get("/oplog/entries", params={"after": head["head"]}).json()
    assert [e["op"]["cmd"] for e in new][-1] == "answer" and new[-1]["seq"] == r["head"]
    assert new[-1]["data"]["voxels"]["count"] == q["voxels"]
    assert http.post(f"/cases/{case}/note", json={"kind": "view", "user": "tagwa",
                                                  "slice": 12}).json() == {"ok": True}
    # the CT, as the NRRD the viewer reads
    nrrd = http.get(f"/cases/{case}/ct.nrrd")
    assert nrrd.status_code == 200 and nrrd.content.startswith(b"NRRD")
    assert b"type: short" in nrrd.content[:400]


def test_outlining_a_node_from_a_prompt(engine, session):
    """A box, a corrective click, and keeping the outline: the label carries the tool's name."""
    from lnq_trainer_server import prompt

    engine.prepare_pool()
    http = TestClient(create_app(engine, "secret", prompter=lambda: prompt.make("ellipsoid")))
    http.headers["Authorization"] = "Bearer secret"
    assert http.get("/prompt").json() == {"available": True}
    case = http.get("/next").json()["case_id"]
    http.post(f"/cases/{case}/open", json={"reply": "log", "user": "tagwa"})
    box = http.post(f"/cases/{case}/prompt", json={"kind": "box", "new": True,
                                                   "lo": [20, 20, 15], "hi": [28, 28, 15]}).json()
    assert box["count"] > 100 and box["prompts"] == 1 and box["tool"]["tool"] == "ellipsoid"
    more = http.post(f"/cases/{case}/prompt", json={"kind": "click", "at": [31, 24, 15]}).json()
    assert more["count"] > box["count"] and more["prompts"] == 2
    less = http.post(f"/cases/{case}/prompt", json={"kind": "click", "at": [31, 24, 15],
                                                    "positive": False}).json()
    assert less["count"] < more["count"]
    assert http.post(f"/cases/{case}/prompt", json={"kind": "box", "lo": [1, 1, 1],
                                                    "hi": [5, 5, 5]}).status_code == 400
    r = http.post(f"/cases/{case}/answer", json={
        "verb": "paint", "value": 1, "voxels_ref": less["voxels"], "user": "tagwa",
        "reply": "log", "note": dict(less["tool"], prompts=less["prompts"])}).json()
    assert r["event"] == "e00000"
    event = session.events(case)[-1]
    assert event["verb"] == "paint" and event["voxels"] == less["count"]
    assert event["note"]["tool"] == "ellipsoid" and event["note"]["prompts"] == 3
    assert len(engine.labels(case)["positive"]) == less["count"]
    assert http.post(f"/cases/{case}/answer", json={"verb": "paint", "value": 1,
                     "voxels_ref": {"hash": "nope"}}).status_code == 400
    # a server without a tool says so
    plain = TestClient(create_app(engine, "secret"))
    plain.headers["Authorization"] = "Bearer secret"
    assert plain.get("/prompt").json() == {"available": False}
