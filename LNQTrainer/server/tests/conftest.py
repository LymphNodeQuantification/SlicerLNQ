import pytest
import torch

from lnq_trainer_server import phantom
from lnq_trainer_server.engine import Engine, EngineConfig

torch.set_num_threads(4)


@pytest.fixture(scope="session")
def backbone_state():
    """A warm-start backbone, trained once per test run."""
    return phantom.pretrained_backbone(steps=120, n_cases=4).state()


@pytest.fixture
def backbone(backbone_state):
    from lnq_trainer_server.backbone import TinyBackbone

    bb = TinyBackbone()
    bb.load_state(backbone_state)
    return bb


@pytest.fixture
def session(tmp_path):
    return phantom.make_session(str(tmp_path / "session"), n_pool=4, n_test=2)


@pytest.fixture
def engine(session, backbone):
    return Engine(session, backbone, EngineConfig())
