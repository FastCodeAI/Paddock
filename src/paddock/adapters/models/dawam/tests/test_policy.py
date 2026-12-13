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


def test_lateral_velocity_and_acceleration_reach_the_model(monkeypatch) -> None:
    # Drive-JEPA's adapter zeroes them; DA-WAM's picks changed in turns without them.
    import numpy as np

    from paddock.adapters.models.drivejepa.policy import DriveJepaPolicy
    from paddock.policy.protocol import CANBUS_ACCEL, CANBUS_VELOCITY

    class Status:
        def __init__(self) -> None:
            self.ego_velocity = np.array([5.0, 0.0], dtype=np.float32)
            self.ego_acceleration = np.array([0.5, 0.0], dtype=np.float32)

    class Input:
        ego_statuses = [Status()]

    monkeypatch.delenv("DRIVEJEPA_MOMENTUM", raising=False)
    monkeypatch.setattr(DriveJepaPolicy, "_record", lambda self, obs: self.history.append({"timestamp": 0}))
    monkeypatch.setattr(DriveJepaPolicy, "_agent_input", lambda self: Input())
    policy = POLICY(checkpoint="ck", pretrain="p")
    canbus = np.zeros(18)
    canbus[CANBUS_VELOCITY + 1], canbus[CANBUS_ACCEL + 1] = 0.3, 2.5
    policy._record(types.SimpleNamespace(canbus=canbus))
    status = policy._agent_input().ego_statuses[0]
    assert status.ego_velocity.tolist() == pytest.approx([5.0, 0.3])
    assert status.ego_acceleration.tolist() == pytest.approx([0.5, 2.5])


def test_the_encoder_is_the_released_one_unless_named(monkeypatch) -> None:
    monkeypatch.delenv("DRIVEJEPA_MOMENTUM", raising=False)
    monkeypatch.delenv("DAWAM_ENCODER", raising=False)
    assert POLICY().encoder == "2.1-lora"
    monkeypatch.setenv("DAWAM_ENCODER", "2.0")  # a checkpoint trained on released Drive-JEPA's encoder
    assert POLICY().encoder == "2.0"
    monkeypatch.setenv("DAWAM_ENCODER", "2.1")
    with pytest.raises(ValueError, match="DAWAM_ENCODER"):
        POLICY()
