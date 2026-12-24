import json

import torch

from lnq_trainer_server import bench, phantom
from lnq_trainer_server.backbone import EmbedCache, TinyBackbone


def test_variants_share_a_backbone_and_are_resumable(tmp_path, backbone_state):
    template = phantom.make_session(str(tmp_path / "template"), n_pool=4, n_test=2)
    bb = TinyBackbone()
    bb.load_state(backbone_state)
    spec = {"minutes": 1.5, "eval_every": 0.5,
            "base": {"robot": {"mode": "quick", "questions_per_case": 6}},
            "variants": {"baseline": {}, "no-anchor": {"head": {"anchor": 0.0}},
                         "random-order": {"engine": {"order": "random"}}}}
    cache = EmbedCache(2 ** 30)
    lines = []
    results = bench.run(spec, template, bb, str(tmp_path / "out"), cache=cache, log=lines.append)
    assert [r["name"] for r in results] == ["baseline", "no-anchor", "random-order"]
    assert cache.hits > 0                                   # variants reused embeddings
    assert not template.events(template.case_ids("pool")[0])   # the template stays untouched
    for r in results:
        assert r["curve"][0]["minutes"] == 0 and r["answers"] > 0
        assert 0.0 <= r["mean_dice"] <= 1.0
    assert results[0]["spec"]["robot"]["questions_per_case"] == 6
    assert results[1]["spec"]["head"]["anchor"] == 0.0
    summary = json.load(open(tmp_path / "out" / "summary.json"))
    assert len(summary) == 3
    # a second call finds the results on disk and does not rerun them
    lines.clear()
    again = bench.run(spec, template, bb, str(tmp_path / "out"), cache=cache, log=lines.append)
    assert sum("already done" in line for line in lines) == 3
    assert again[0]["mean_dice"] == results[0]["mean_dice"]
    # A variant that was interrupted left answers but no result. It starts again from an
    # empty answer log: resuming on the old one gave a curve that began with cases answered.
    (tmp_path / "out" / "baseline.json").unlink()
    redo = bench.run(spec, template, bb, str(tmp_path / "out"), cache=cache, log=lines.append)
    assert redo[0]["curve"][0]["answers"] == 0 and redo[0]["answers"] == results[0]["answers"]
    assert [round(r["dice"], 6) for r in redo[0]["curve"]] == \
        [round(r["dice"], 6) for r in results[0]["curve"]]


def test_embed_cache_evicts_least_recently_used():
    from lnq_trainer_server.backbone import Embedding

    def make(n):
        return lambda: (Embedding([torch.zeros(1, n, 10, 10)], (n, 10, 10)), n)

    cache = EmbedCache(max_bytes=4 * 100 * 25)             # room for 25 slices of float32
    cache.get("a", make(10), "cpu")
    cache.get("b", make(10), "cpu")
    cache.get("a", make(10), "cpu")                        # touch a
    cache.get("c", make(10), "cpu")                        # evicts b
    assert cache.hits == 1 and cache.misses == 3
    cache.get("a", make(10), "cpu")
    cache.get("b", make(10), "cpu")
    assert cache.hits == 2 and cache.misses == 4


def test_sessions_with_overnight_training(tmp_path, backbone_state):
    template = phantom.make_session(str(tmp_path / "template"), n_pool=4, n_test=2)
    bb = TinyBackbone()
    bb.load_state(backbone_state)
    spec = {"minutes": 2.0, "eval_every": 1.0,
            "base": {"robot": {"mode": "complete"}},
            "variants": {"nights": {
                "schedule": {"session_minutes": 1.0, "overnight_steps": 12},
                "trainer": {"steps_per_second": 0.0, "gate": False}}}}
    lines = []
    r = bench.run(spec, template, bb, str(tmp_path / "out"), cache=EmbedCache(2 ** 30),
                  log=lines.append)[0]
    assert r["trainer"]["steps"] == 24 and r["trainer"]["published"] == 2   # only overnight
    assert [row["nights"] for row in r["curve"]][-1] == 2
    assert r["curve"][-1]["versions"]["backbone"] == 2
    assert all("raw_dice" in row for row in r["curve"])
    assert sum("] night " in line for line in lines) == 2


def test_sensitivity_by_node_size(tmp_path, backbone_state):
    import numpy as np

    from lnq_trainer_server import evaluate, volio
    from lnq_trainer_server.engine import Engine, EngineConfig

    session = phantom.make_session(str(tmp_path / "s"), n_pool=1, n_test=1)
    bb = TinyBackbone()
    bb.load_state(backbone_state)
    engine = Engine(session, bb, EngineConfig())
    case = session.case_ids("test")[0]
    lab, short, spacing = evaluate.true_nodes(session.cases[case]["gt"])
    gt, _ = volio.read_volume(session.cases[case]["gt"])
    assert np.array_equal(lab > 0, gt > 0) and (short[1:] > 0).all()
    # an ellipsoid's short axis is about twice its smallest radius (phantom radii 1.8-4.2 mm)
    assert 2.5 < short[1:].min() and short[1:].max() < 16
    row = evaluate.evaluate(engine, [case])
    assert row["n_10mm"] == int((short >= 10).sum()) and row["n_15mm"] <= row["n_10mm"]
    assert row["sens_10mm"] is None or 0.0 <= row["sens_10mm"] <= 1.0
