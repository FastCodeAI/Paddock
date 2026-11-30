"""Contract tests for the ActWorld-JEPA adapter. No navsim, no torch, no GPU.

What a reviewer can run on the PR: the switches refuse what they do not know,
loading names the setting it is missing, the pick record says what was driven,
and model.yaml carries upstream's released deployment values one for one.
Whether the model is wired to upstream's code correctly is measured, not tested
here: `ACTWORLD_RERANK=off` against drivejepa on the same samples
(docs/models/actworld.md, *Parity*).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from paddock.adapters.models.actworld.policy import (
    CHECKPOINT_ENV,
    CRITIC_VARIANT_ENV,
    POLICY,
    RELEASE_METADATA,
    RELEASED_CONFIG,
    RERANK_ENV,
    SELECTOR_ENV,
    displacement,
    pick_record,
    supply_release_metadata,
)
from paddock.adapters.models.drivejepa.policy import DriveJepaPolicy
from paddock.policy.protocol import Policy, validate_extras

MODEL_YAML = Path(__file__).resolve().parents[1] / "model.yaml"
DRIVEJEPA_YAML = Path(__file__).resolve().parents[2] / "drivejepa" / "model.yaml"

#: navsim_v2/scripts/release_environment.sh at the pinned sha, copied by hand:
#: the selectors refuse to load when these differ from the values they were
#: fitted at, so a drift here would stop the node rather than move a number,
#: but the run's recorded env would then not be the release's.
RELEASE_ENVIRONMENT = {
    "ACTWORLD_EC_SELECTION_WEIGHT": "2",
    "ACTWORLD_BASE_EC_SELECTION_WEIGHT": "2",
    "ACTWORLD_PROGRESS_SELECTION_WEIGHT": "0",
    "ACTWORLD_F2_RESIDUAL_SCALE": "0.05",
    "ACTWORLD_F2_DELTA_MODE": "absolute",
    "ACTWORLD_F2_UTILITY_MODE": "aggregate",
    "ACTWORLD_BASE_FACTORIZED_BLEND": "0.05",
    "ACTWORLD_ACTOR_RESIDUAL_SCALE": "0.05",
    "ACTWORLD_FINAL_REFINEMENT_BLEND": "1.0",
}


def _env(path: Path) -> dict[str, str]:
    return yaml.safe_load(path.read_text())["runtime"]["env"]


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (RERANK_ENV, CRITIC_VARIANT_ENV, CHECKPOINT_ENV, "DRIVEJEPA_MOMENTUM", *SELECTOR_ENV):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_policy_imports_without_navsim_and_is_drivejepas(clean_env: pytest.MonkeyPatch) -> None:
    """The input path is drivejepa's code, not a copy, so parity can only fail in the pick."""
    policy = POLICY(checkpoint="/nonexistent.ckpt", actworld_checkpoint="/nonexistent.ckpt")
    assert isinstance(policy, Policy) and isinstance(policy, DriveJepaPolicy)
    assert policy.cameras == DriveJepaPolicy.cameras
    assert policy.rerank is True, "the reranker is on unless switched off"


@pytest.mark.parametrize("value", ["of", "0", "true", ""])
def test_a_misspelt_rerank_switch_is_refused(clean_env: pytest.MonkeyPatch, value: str) -> None:
    clean_env.setenv(RERANK_ENV, value)
    with pytest.raises(ValueError, match=RERANK_ENV):
        POLICY(checkpoint="/x.ckpt", actworld_checkpoint="/y.ckpt")


def test_load_names_a_missing_base_checkpoint(clean_env: pytest.MonkeyPatch) -> None:
    policy = POLICY(checkpoint=None, actworld_checkpoint="/y.ckpt")
    policy.checkpoint = None
    with pytest.raises(RuntimeError, match="DRIVEJEPA_CHECKPOINT"):
        policy.load()


def test_load_names_a_missing_actworld_checkpoint(clean_env: pytest.MonkeyPatch) -> None:
    policy = POLICY(checkpoint="/x.ckpt")
    with pytest.raises(RuntimeError, match=CHECKPOINT_ENV):
        policy.load()


def test_the_reranked_pick_refuses_to_start_without_every_selector(clean_env: pytest.MonkeyPatch) -> None:
    """Upstream silently skips a selector whose path is unset: that would be another method."""
    clean_env.setenv(SELECTOR_ENV[0], "/a.pkl")
    policy = POLICY(checkpoint="/x.ckpt", actworld_checkpoint="/y.ckpt")
    with pytest.raises(RuntimeError, match="every selector"):
        policy.load()


def test_infer_without_load_is_a_clear_error(clean_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="load"):
        POLICY(checkpoint="/x.ckpt", actworld_checkpoint="/y.ckpt").infer(object())  # type: ignore[arg-type]


def test_reranker_off_drives_the_base_pick() -> None:
    base = np.array([0.1, 0.9, 0.3])
    reranked = np.array([0.8, 0.2, 0.1])
    record = pick_record(base, reranked, rerank=False, momentum_fed=False, final_pick=0, final_score=reranked)
    assert record["base_pick"] == record["final_pick"] == 1
    assert record["reranked_pick"] == 0, "the reranker's choice is reported even when it is not driven"
    assert record["final_score"] == pytest.approx(0.9)
    assert record["gain_accepted"] is None and record["variant"] is None


def test_reranker_on_reports_what_the_selectors_left() -> None:
    base = np.array([0.1, 0.9, 0.3])
    reranked = np.array([0.8, 0.2, 0.1])
    after = np.array([0.8, 0.95, 0.1])  # the gain selector rejected: the base pick lifted to the top
    record = pick_record(
        base,
        reranked,
        rerank=True,
        momentum_fed=True,
        final_pick=1,
        final_score=after,
        gain_accepted=False,
        variant=2,
    )
    assert (record["base_pick"], record["reranked_pick"], record["final_pick"]) == (1, 0, 1)
    assert record["gain_accepted"] is False and record["variant"] == 2 and record["momentum_fed"] is True
    validate_extras({"actworld_pick": record})


def test_reranker_on_without_the_selectors_pick_is_an_error() -> None:
    with pytest.raises(ValueError, match="selectors"):
        pick_record(np.zeros(3), np.zeros(3), rerank=True, momentum_fed=False)


def test_model_yaml_carries_the_released_deployment_values() -> None:
    env = _env(MODEL_YAML)
    assert {k: env[k] for k in RELEASE_ENVIRONMENT} == RELEASE_ENVIRONMENT
    assert set(SELECTOR_ENV) <= set(env) and CHECKPOINT_ENV in env
    assert env[RERANK_ENV] == "on"
    assert env[CRITIC_VARIANT_ENV] == "f2_base_residual"


def test_the_released_command_is_the_one_loaded() -> None:
    """navsim_v2/run_navtest.sh's agent overrides."""
    assert RELEASED_CONFIG == {
        "latent": False,
        "actworld_future_latent_grounding": False,
        "actworld_training_stage": "actor",
        "actworld_critic_variant": "f2_base_residual",
    }


@pytest.mark.parametrize(
    "key",
    [
        "DRIVEJEPA_CHECKPOINT",
        "DRIVEJEPA_MOMENTUM",
        "DRIVEJEPA_IMAGE_GEOMETRY",
        "DRIVE_JEPA_MSDA",
        "NAVSIM_EXP_ROOT",
    ],
)
def test_the_base_runs_as_drivejepa_runs(key: str) -> None:
    """Same base file, momentum default, camera crop and kernel as the drivejepa adapter."""
    assert _env(MODEL_YAML)[key] == _env(DRIVEJEPA_YAML)[key]


def test_the_missing_release_fields_are_supplied_and_nothing_else() -> None:
    """The published checkpoint is a bare state dict; upstream's check needs these two fields."""
    weights = object()
    checkpoint = {"state_dict": weights}
    assert supply_release_metadata(checkpoint) == sorted(RELEASE_METADATA)
    assert checkpoint == {"state_dict": weights, **RELEASE_METADATA}
    assert checkpoint["state_dict"] is weights, "no tensor is touched"
    assert RELEASE_METADATA == {
        "actworld_critic_variant": "f2_base_residual",
        "actworld_training_stage": "actor",
    }


def test_a_recorded_variant_is_never_overwritten() -> None:
    """A checkpoint that says what it is keeps it, so upstream's own check still judges it."""
    checkpoint = {"state_dict": {}, "actworld_critic_variant": "legacy"}
    assert supply_release_metadata(checkpoint) == ["actworld_training_stage"]
    assert checkpoint["actworld_critic_variant"] == "legacy"


def test_displacement_is_xy_only_and_per_waypoint() -> None:
    original = np.zeros((8, 3))
    driven = original.copy()
    driven[3, :2] = [0.3, 0.4]  # 0.5 m at one waypoint
    driven[:, 2] = 1.0  # heading is not a distance
    assert displacement(driven, original) == pytest.approx((0.5, 0.5 / 8))
    assert displacement(original, original) == (0.0, 0.0)


def test_the_pick_log_is_a_tuning_key() -> None:
    """It changes no plan, so setting it keeps a run ranked."""
    doc = yaml.safe_load(MODEL_YAML.read_text())
    assert doc["runtime"]["env"]["ACTWORLD_PICK_LOG"] == ""
    assert doc["runtime"]["tuning_env"] == ["ACTWORLD_PICK_LOG"]


def test_a_misspelt_critic_variant_is_refused(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv(CRITIC_VARIANT_ENV, "f2")
    with pytest.raises(ValueError, match=CRITIC_VARIANT_ENV):
        POLICY()


def test_the_legacy_critic_supplies_its_own_variant(clean_env: pytest.MonkeyPatch) -> None:
    """With the legacy critic the supplied fields say legacy, so upstream's check judges that."""
    clean_env.setenv(CRITIC_VARIANT_ENV, "legacy")
    policy = POLICY()
    assert policy.config == {**RELEASED_CONFIG, "actworld_critic_variant": "legacy"}
    checkpoint: dict = {"state_dict": {}}
    supply_release_metadata(checkpoint, policy.metadata)
    assert checkpoint["actworld_critic_variant"] == "legacy"
    assert checkpoint["actworld_training_stage"] == "actor"
