import numpy as np

from lnq_trainer_server import candidates as C
from lnq_trainer_server import codec, volio
from lnq_trainer_server.engine import Engine, EngineConfig


def _truth(session, case_id):
    gt, _ = volio.read_volume(session.cases[case_id]["gt"])
    return C.label_components(gt > 0)[0]


def _false_positive(session, case_id, codes, questions):
    """A contour question with no true node under it."""
    gt = _truth(session, case_id).reshape(-1)
    for q in questions:
        if q["kind"] != "contour":
            continue
        x, y, z = q["seed"]
        if not gt[C.grow(codes, (z, y, x), q["level"])].any():
            return q
    raise AssertionError("phantom has no false positive to remove")


def test_open_returns_the_backbone_prediction_and_questions(engine, session):
    case = session.case_ids("pool")[0]
    reply = engine.open_case(case)
    codes = codec.unpack_codes(reply["codes"])
    assert codes.shape == tuple(reply["shape"])
    assert reply["versions"] == {"backbone": 0, "head": 0}
    assert reply["questions"] and all("_sample" not in q for q in reply["questions"])
    scores = [q["score"] for q in reply["questions"]]
    assert scores == sorted(scores, reverse=True)


def test_answer_updates_the_whole_case_and_delta_matches(engine, session):
    case = session.case_ids("pool")[0]
    codes = codec.unpack_codes(engine.open_case(case)["codes"])
    q = _false_positive(session, case, codes, engine.open[case].questions)
    reply = engine.answer(case, "remove", seed=q["seed"], level=q["level"], question=q["id"])
    new = codec.unpack_codes(reply["delta"], codes)
    assert np.array_equal(new, engine.open[case].codes)
    x, y, z = q["seed"]
    removed = C.grow(codes, (z, y, x), q["level"])
    level = engine.level_display
    # the answered blob drops out of the contour...
    assert (new.reshape(-1)[removed] >= level).mean() < 0.5
    # ...and the answer reaches voxels she never touched
    elsewhere = np.setdiff1d(np.flatnonzero(new != codes), removed)
    assert elsewhere.size > 0
    assert reply["event"]["id"] == "e00000" and reply["labels"]["negative"] == removed.size
    assert set(reply["timing"]) >= {"fit_ms", "project_ms", "questions_ms", "rank_ms"}
    assert reply["versions"]["head"] == 1


def test_undo_restores_the_picture(engine, session):
    case = session.case_ids("pool")[0]
    codes = codec.unpack_codes(engine.open_case(case)["codes"])
    q = _false_positive(session, case, codes, engine.open[case].questions)
    reply = engine.answer(case, "remove", seed=q["seed"], level=q["level"])
    after = engine.undo(case, reply["event"]["id"])
    assert np.array_equal(engine.open[case].codes, codes)
    assert after["labels"] == {"positive": 0, "negative": 0, "implicit": 0}
    assert [e["verb"] for e in session.events(case)] == ["remove", "undo"]


def test_a_restarted_engine_replays_to_the_same_state(engine, session, backbone):
    case = session.case_ids("pool")[0]
    codes = codec.unpack_codes(engine.open_case(case)["codes"])
    q = _false_positive(session, case, codes, engine.open[case].questions)
    engine.answer(case, "remove", seed=q["seed"], level=q["level"])
    again = Engine(session, backbone, EngineConfig())
    again.open_case(case)
    again._fit(again.open[case])
    again._refresh(again.open[case])
    assert again.open[case].state.counts() == engine.open[case].state.counts()
    assert np.array_equal(again.open[case].codes, engine.open[case].codes)


def test_add_grows_from_the_strongest_voxel_near_the_click(engine, session):
    case = session.case_ids("pool")[0]
    codes = codec.unpack_codes(engine.open_case(case)["codes"])
    gt = _truth(session, case)
    node = np.flatnonzero(gt.reshape(-1) == 1)
    z, y, x = np.unravel_index(int(node[len(node) // 2]), gt.shape)
    reply = engine.answer(case, "add", seed=[int(x), int(y), int(z)])
    assert reply["event"]["verb"] == "add" and reply["labels"]["positive"] > 0
    # a click where the model shows nothing has nothing to grow: the client must paint
    engine.open[case].codes[0:9, 0:9, 0:9] = 0
    before = len(session.events(case))
    miss = engine.answer(case, "add", seed=[4, 4, 4])
    assert miss["event"] is None and "error" in miss
    assert len(session.events(case)) == before


def test_complete_turns_silence_into_implicit_negatives(engine, session):
    case = session.case_ids("pool")[0]
    engine.open_case(case)
    out = engine.close_case(case, complete=True)
    assert out["complete"] and out["labels"]["implicit"] > 0
    assert case in engine.complete
    assert all(r["case_id"] != case for r in engine.rank())


def test_ranking_follows_the_answers_and_suggests_with_hysteresis(session, backbone):
    cfg = EngineConfig(switch_streak=2, switch_margin=1.2, t_switch=0.0)
    engine = Engine(session, backbone, cfg)
    engine.prepare_pool()
    first = engine.next_case()
    assert first == engine.rank()[0]["case_id"]
    codes = codec.unpack_codes(engine.open_case(first)["codes"])
    gt = _truth(session, first).reshape(-1)
    start = next(r for r in engine.rank(current=first) if r["current"])["per_minute"]
    seen, stable_at = [], None
    for i in range(60):
        qs = engine.open[first].questions
        if not qs:
            break
        q = qs[0]
        x, y, z = q["seed"]
        comp = C.grow(codes, (z, y, x), q["level"])
        verb = "confirm" if gt[comp].any() else "remove"
        reply = engine.answer(first, verb, seed=q["seed"], level=q["level"])
        codes = codec.unpack_codes(reply["delta"], codes)
        s = reply["suggestion"]
        seen.append(None if s is None else (s["case_id"], s["streak"], s["stable"]))
        if s is not None and s["stable"] and stable_at is None:
            stable_at = i
    here = next(r for r in engine.rank(current=first) if r["current"])["per_minute"]
    assert here < start                      # answering uses up the case's value
    assert stable_at is not None             # eventually another case is worth more
    case_id, streak, stable = seen[stable_at]
    assert case_id != first and streak >= 2
    # never "stable" on the first sighting of a challenger
    assert all(not (s and s[1] == 1 and s[2]) for s in seen)


def test_orderings(session, backbone):
    for order in ("random", "diversity"):
        engine = Engine(session, backbone, EngineConfig(order=order))
        engine.prepare_pool()
        first = engine.next_case()
        assert first in session.case_ids("pool")
        codes = codec.unpack_codes(engine.open_case(first)["codes"])
        q = engine.open[first].questions[0]
        reply = engine.answer(first, "remove", seed=q["seed"], level=q["level"])
        assert reply["suggestion"] is None           # only the uncertainty order suggests
        nxt = engine.next_case(current=first)
        assert nxt is not None and nxt != first


def test_backbone_swaps_only_between_cases_and_stale_clients_get_a_full_picture(engine, session):
    a, b = session.case_ids("pool")[:2]
    opened = engine.open_case(a)
    codes, rev = codec.unpack_codes(opened["codes"]), opened["rev"]
    new = engine.backbone.clone()
    new.version = 1
    with __import__("torch").no_grad():
        new.net.seg.bias += 2.0                  # visibly different weights
    engine.publish(new)
    assert engine.backbone.version == 0           # she is mid-case: nothing changes yet
    q = engine.open[a].questions[0]
    reply = engine.answer(a, "remove", seed=q["seed"], level=q["level"], have=rev)
    assert "delta" in reply and reply["versions"]["backbone"] == 0
    codes, rev = codec.unpack_codes(reply["delta"], codes), reply["rev"]
    assert np.array_equal(codes, engine.open[a].codes)
    engine.close_case(a)
    engine.open_case(b)                           # the gap between cases
    assert engine.backbone.version == 1
    # the first client still holds the old picture of case a
    q = engine.open[a].questions[0]
    stale = engine.answer(a, "remove", seed=q["seed"], level=q["level"], have=rev)
    assert stale["event"] is None and stale["error"] == "stale"
    assert np.array_equal(codec.unpack_codes(stale["codes"]), engine.open[a].codes)
    assert stale["rev"] > rev
    # answers given before the swap are still in force
    assert engine.open[a].state.counts()["negative"] > 0 and a in engine.bank


def test_publish_with_no_case_open_applies_at_once(engine):
    new = engine.backbone.clone()
    new.version = 1
    engine.publish(new)
    assert engine.backbone.version == 1 and engine.newest_backbone() is new


def test_preload_does_not_take_over_the_current_case(engine, session):
    a, b = session.case_ids("pool")[:2]
    engine.open_case(a)
    new = engine.backbone.clone()
    new.version = 1
    engine.publish(new)
    engine.open_case(b, activate=False)           # background pre-load of a suggestion
    assert engine.backbone.version == 0 and engine._current == a


def test_replies_carry_her_pinned_answers(engine, session):
    case = session.case_ids("pool")[0]
    opened = engine.open_case(case)
    assert opened["positive"].size == 0 and opened["removed"].size == 0
    codes = codec.unpack_codes(opened["codes"])
    q = _false_positive(session, case, codes, engine.open[case].questions)
    x, y, z = q["seed"]
    blob = C.grow(codes, (z, y, x), q["level"])
    reply = engine.answer(case, "remove", seed=q["seed"], level=q["level"])
    assert np.array_equal(reply["removed"], np.sort(blob)) and reply["positive"].size == 0
    # confirming the same voxels overrides the removal
    reply = engine.answer(case, "paint", voxels=blob, value=1)
    assert reply["removed"].size == 0 and np.array_equal(reply["positive"], np.sort(blob))
    # the shell around a confirmed node is a negative, but it is not a "removed candidate"
    assert engine.labels(case)["negative"].size == 0


def test_ranking_survives_new_weights(session, backbone):
    """New backbone weights wipe the pool's ranking summaries. Until they are rebuilt the
    next case is the one least like those already done, and rebuilding ranks the shortlist."""
    engine = Engine(session, backbone, EngineConfig(shortlist=2))
    engine.prepare_pool()
    pool = session.case_ids("pool")
    assert sorted(engine.shortlist(limit=0)) == sorted(pool)       # all, each once
    first = engine.next_case()
    engine.open_case(first)
    q = engine.open[first].questions[0]
    engine.answer(first, "remove", seed=q["seed"], level=q["level"])
    engine.close_case(first)
    short = engine.shortlist()
    assert len(short) == 2 and first not in short

    new = backbone.clone()
    new.version = 1
    engine.publish(new)           # nobody is on a case, so the swap happens at once
    engine.adopt_pending()
    assert engine.backbone is new
    assert not any(c in engine.summaries for c in short)            # wiped by the swap
    assert engine.next_case() in short                              # still a sensible choice
    assert engine.refresh_pool() >= 2
    ranked = [r["case_id"] for r in engine.rank()]
    assert set(short) <= set(ranked) and first in ranked
    assert engine.refresh_pool() == 0                               # nothing left to rebuild


def test_a_pass_is_remembered_until_the_model_changes(engine, session, backbone):
    """A candidate she looked at and left is not asked again, writes no label, survives a
    restart and an undo, and comes back when new weights draw a new picture."""
    case_id = session.case_ids("pool")[0]
    opened = engine.open_case(case_id)
    q = opened["questions"][0]
    before = engine.labels(case_id)["counts"]
    reply = engine.answer(case_id, "pass", seed=q["seed"], level=q["level"], question=q["id"],
                          note={"why": "no extent fits"})
    assert reply["rev"] == opened["rev"] and "delta" not in reply and "codes" not in reply
    assert q["id"] not in {x["id"] for x in reply["questions"]}
    assert len(reply["questions"]) == len(opened["questions"]) - 1
    assert engine.labels(case_id)["counts"] == before
    note = [e for e in engine.oplog.entries() if e["op"]["cmd"] == "note"][-1]
    assert note["op"]["args"]["kind"] == "skip" and note["op"]["args"]["seed"] == q["seed"]
    assert note["op"]["args"]["why"] == "no extent fits"

    engine.close_case(case_id)
    again = type(engine)(session, backbone, engine.cfg)
    assert q["id"] not in {x["id"] for x in again.open_case(case_id)["questions"]}

    undone = engine.undo(case_id, reply["event"]["id"])
    assert q["id"] in {x["id"] for x in undone["questions"]}

    engine.answer(case_id, "pass", seed=q["seed"], level=q["level"], question=q["id"])
    engine.close_case(case_id)
    backbone.version += 1
    engine.set_backbone(backbone)
    assert q["id"] in {x["id"] for x in engine.open_case(case_id)["questions"]}
