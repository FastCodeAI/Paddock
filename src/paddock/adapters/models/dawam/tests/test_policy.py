"""DA-WAM adapter tests. They run in paddock's own environment: no GPU, no
navsim, no weights. The model itself is checked by `paddock verify --model dawam`
on a machine that has them."""

from __future__ import annotations

import sys
import types

import pytest

from paddock.adapters.models.dawam.policy import EVAL_CONFIG, POLICY
from paddock.adapters.models.drivejepa.policy import DriveJepaPolicy


def test_it_is_drivejepa_with_another_load() -> None:
    assert issubclass(POLICY, DriveJepaPolicy)
    assert POLICY.load is not DriveJepaPolicy.load


def test_checkpoint_and_weights_come_from_model_yaml(monkeypatch) -> None:
    monkeypatch.setenv("DAWAM_CHECKPOINT", "ck.ckpt")
    monkeypatch.setenv("DAWAM_PRETRAIN", "vjepa.pt")
    monkeypatch.delenv("DRIVEJEPA_MOMENTUM", raising=False)
    policy = POLICY()
    assert (policy.checkpoint, policy.pretrain) == ("ck.ckpt", "vjepa.pt")


def test_load_without_a_checkpoint_says_so(monkeypatch) -> None:
    monkeypatch.delenv("DAWAM_CHECKPOINT", raising=False)
    monkeypatch.delenv("DRIVEJEPA_CHECKPOINT", raising=False)
    with pytest.raises(RuntimeError, match="DAWAM_CHECKPOINT"):
        POLICY().load()


def test_momentum_on_is_refused(monkeypatch) -> None:
    # DA-WAM's model never reads the momentum feature; "on" would be a false label.
    monkeypatch.setenv("DRIVEJEPA_MOMENTUM", "on")
    with pytest.raises(ValueError, match="no momentum stage"):
        POLICY()


def test_the_config_is_the_released_eval_config(monkeypatch) -> None:
    class DriveJEPAConfig:
        def __init__(self) -> None:
            for key in EVAL_CONFIG:
                setattr(self, key, None)
            self.pretrain_pt_path = "an upstream machine path"

    module = types.ModuleType("navsim.agents.drive_jepa_perception_based.drive_jepa_config")
    module.DriveJEPAConfig = DriveJEPAConfig
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delenv("DRIVEJEPA_MOMENTUM", raising=False)
    config = POLICY(checkpoint="ck", pretrain="vjepa.pt").build_config()
    assert config.pretrain_pt_path == "vjepa.pt"
    assert config.posttraj_future_enabled is True and config.use_lora is True and config.lora_rank == 32
    assert config.vjepa_version == "2.1"


def test_a_config_missing_a_field_is_refused(monkeypatch) -> None:
    class DriveJEPAConfig:  # an older release, without the future predictor
        pass

    module = types.ModuleType("navsim.agents.drive_jepa_perception_based.drive_jepa_config")
    module.DriveJEPAConfig = DriveJEPAConfig
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delenv("DRIVEJEPA_MOMENTUM", raising=False)
    with pytest.raises(RuntimeError, match="pinned sha"):
        POLICY(checkpoint="ck", pretrain="p").build_config()
