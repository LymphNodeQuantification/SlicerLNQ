import numpy as np
import pytest

from lnq_trainer_server import bootstrap, labels as L, volio
from lnq_trainer_server.engine import Engine, EngineConfig


def test_a_full_segmentation_becomes_a_certified_case(session, backbone, tmp_path):
    case = session.case_ids("pool")[0]
    gt_path = session.cases[case]["gt"]
    gt, spacing = volio.read_volume(gt_path)
    nodes = bootstrap.import_case(session, case, gt_path, user="reader-a")
    events = session.events(case)
    assert nodes >= 1
    assert [e["verb"] for e in events] == ["paint"] * nodes + ["complete"]
    assert all(e["user"] == "reader-a" for e in events)
    state = L.derive(gt.shape, spacing, events, lambda eid: session.load_voxels(case, eid))
    assert state.complete and (state.label != L.UNLABELLED).all()
    assert np.array_equal(state.label == L.POSITIVE, gt > 0)
    # answers are never overwritten by an import
    with pytest.raises(ValueError):
        bootstrap.import_case(session, case, gt_path, user="reader-a")
    assert len(session.events(case)) == nodes + 1


def test_a_restarted_engine_picks_up_imported_cases(session, backbone, tmp_path):
    folder = tmp_path / "segs"
    folder.mkdir()
    cases = session.case_ids("pool")[:2]
    for c in cases:
        gt, spacing = volio.read_volume(session.cases[c]["gt"])
        volio.write_volume(str(folder / f"{c}.npz"), gt, spacing)
    volio.write_volume(str(folder / "not_a_case.npz"), gt, spacing)
    done = bootstrap.import_folder(session, str(folder), user="reader-a", log=lambda m: None)
    assert sorted(done) == sorted(cases)
    engine = Engine(session, backbone, EngineConfig())
    assert engine.resume() == 2
    assert engine.complete == set(cases)
    assert set(engine.bank) == set(cases) and engine.head.fits >= 1
    # nothing was annotated in the others, and a fresh session resumes to nothing
    assert engine.answers == {c: done[c] for c in cases}
