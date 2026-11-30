"""ActWorld-JEPA (NAVSIM v2) on released Drive-JEPA, as a paddock Policy.

ActWorld-JEPA (arXiv 2611.16579; adept-thu/ActWorld-JEPA, Apache-2.0) keeps
released Drive-JEPA whole -- encoder, 32 proposals, scorer -- and adds a small
world model under ``_actworld_planner`` that predicts each proposal's future,
corrects the base's score by a bounded amount and refines the proposals, then
three frozen selectors decide what is driven. Upstream's order, kept here by
calling upstream's own code (``ActWorldJEPAModel.forward`` and
``ActWorldJEPAAgent.forward``, navsim_v2/ at the sha repos.yaml pins):

    base score  sigmoid of the scorer's last logit          actworld_model.py:334
    reranked    the world model's score, blended 5 % with   :336-368
                its own nine-factor score
    momentum    calibrate_score on both, when a previous    :386-404
                plan is fed (see drivejepa/momentum.py)
    argmax      of the reranked score                       :418
    selectors   gain, candidate, variant (and two optional  actworld_agent.py:142-149
                post-stages the release leaves unset)

**Everything else is the drivejepa adapter.** This class subclasses
`DriveJepaPolicy`: the cameras, the OpenScene crop (`DRIVEJEPA_IMAGE_GEOMETRY`),
the four frames of history at 0.5 s, the acceleration channel, the camera frame
and the momentum bookkeeping are the same code, not a copy. Only `load` and
`forward` differ, and `forward` only around the model call. A difference
between this model and drivejepa is therefore the reranker and selectors, which
is the claim the parity check (`ACTWORLD_RERANK=off`) tests.

**The base is paddock's released Drive-JEPA.** Upstream loads the base from
``actworld_navsim_v2.ckpt``, whose 495 base tensors are bit-identical to the
released checkpoint (sha256 ``740335c8...``, ActWorld's own
``F2_BASELINE_SHA256``). `load` then copies the base from
``DRIVEJEPA_CHECKPOINT`` over it, so the base is always the file the drivejepa
adapter and the gate's baselines load, and it counts the tensors that were not
already equal (`diagnostics()["base_tensors_replaced"]`, 0 on the released
pair). Only ``_actworld_planner`` comes from ``ACTWORLD_CHECKPOINT``.

**Two switches,** both in model.yaml and so recorded in each run's config:

* ``ACTWORLD_RERANK`` -- ``on`` (default) drives upstream's full pick; ``off``
  drives the base proposal with the highest base score (momentum-recalibrated
  when momentum is fed), bypassing the reranker's score, its refinement and
  every selector. The off pick is drivejepa's pick by construction, which is
  what makes it a wiring check.
* ``DRIVEJEPA_MOMENTUM`` -- the drivejepa adapter's switch, read by the base
  class, ``on`` by default as there.

And one diagnostic switch, ``ACTWORLD_CRITIC_VARIANT``: the release's
``f2_base_residual`` (default), or upstream's ``legacy`` critic, which the
paper's tables also report. The same checkpoint, the same stage (actor); the
supplied fields follow the configured variant.

**The pick, reported** in ``extras["actworld_pick"]`` on every answer:
``base_pick`` (argmax of the base score, after momentum), ``reranked_pick``
(argmax of the reranked score, before the selectors), ``final_pick`` (the
proposal whose -- possibly refined, possibly blended -- trajectory is driven),
``gain_accepted`` (whether the gain selector accepted a rerank that changed the
pick; None with the reranker off), ``variant`` (the variant selector's choice),
and ``momentum_fed`` as drivejepa reports it.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np

from paddock.adapters.models.drivejepa.policy import HISTORY_DT, DriveJepaPolicy
from paddock.policy.protocol import Trajectory

RERANK_ENV = "ACTWORLD_RERANK"
RERANK_SWITCHES = ("off", "on")
CRITIC_VARIANT_ENV = "ACTWORLD_CRITIC_VARIANT"
CRITIC_VARIANTS = ("f2_base_residual", "legacy")
CHECKPOINT_ENV = "ACTWORLD_CHECKPOINT"
#: Upstream's name for the world model's parameters, under the agent's model.
PLANNER_PREFIX = "_pad_model._actworld_planner."
#: navsim_v2/run_navtest.sh: the released NAVSIM v2 command's agent overrides.
RELEASED_CONFIG = {
    "latent": False,
    "actworld_future_latent_grounding": False,
    "actworld_training_stage": "actor",
    "actworld_critic_variant": "f2_base_residual",
}
#: The two fields training writes beside the state dict and upstream's restore
#: checks against the configuration (actworld_agent.py:1317-1327, 1380-1400).
#: The published actworld_navsim_v2.ckpt holds only its state dict, so under the
#: released command upstream reads it as "legacy" and refuses it; these are the
#: released command's own values (RELEASED_CONFIG), supplied in memory.
RELEASE_METADATA = {
    "actworld_critic_variant": RELEASED_CONFIG["actworld_critic_variant"],
    "actworld_training_stage": RELEASED_CONFIG["actworld_training_stage"],
}
#: Optional: a file to append one JSON line per plan to (the pick record plus
#: the returned trajectory). A diagnostic, read by nothing in the plan.
PICK_LOG_ENV = "ACTWORLD_PICK_LOG"
#: The selectors' artifact paths, all three required by the release.
SELECTOR_ENV = (
    "ACTWORLD_F2_GAIN_SELECTOR_PATH",
    "ACTWORLD_STRICT_VARIANT_SELECTOR_PATH",
    "ACTWORLD_CANDIDATE_SELECTOR_PATH",
)


def _first(tensor: Any) -> np.ndarray:
    """The batch's only row, as numpy (one sample per call, as drivejepa's node)."""
    return np.asarray(tensor[0].float().cpu().numpy()) if hasattr(tensor, "cpu") else np.asarray(tensor[0])


def supply_release_metadata(checkpoint: dict[str, Any], fields: dict[str, str] | None = None) -> list[str]:
    """Add the *fields* (default `RELEASE_METADATA`) *checkpoint* lacks; return their names.

    Only absent fields are added. A checkpoint that records another variant or
    stage keeps it, and upstream's own check then refuses it, as it should. No
    tensor is touched.
    """
    fields = RELEASE_METADATA if fields is None else fields
    supplied = sorted(key for key in fields if key not in checkpoint)
    for key in supplied:
        checkpoint[key] = fields[key]
    return supplied


def displacement(driven: np.ndarray, original: np.ndarray) -> tuple[float, float]:
    """Max and mean xy distance, metres, between two plans waypoint by waypoint."""
    gaps = np.linalg.norm(np.asarray(driven, dtype=np.float64)[:, :2] - np.asarray(original)[:, :2], axis=1)
    return float(gaps.max()), float(gaps.mean())


def pick_record(
    base_score: np.ndarray,
    reranked_score: np.ndarray,
    rerank: bool,
    momentum_fed: bool,
    final_pick: int | None = None,
    final_score: np.ndarray | None = None,
    gain_accepted: bool | None = None,
    variant: int | None = None,
) -> dict[str, Any]:
    """`extras["actworld_pick"]` for one plan (module docstring).

    *base_score* and *reranked_score* are the model's two scores over the 32
    proposals before any selector, momentum already applied when it was fed;
    *final_pick*, *final_score*, *gain_accepted* and *variant* are what the
    selectors left, and are ignored with the reranker off, where the base
    pick is driven.
    """
    base_pick = int(np.argmax(base_score))
    record: dict[str, Any] = {
        "rerank": "on" if rerank else "off",
        "base_pick": base_pick,
        "reranked_pick": int(np.argmax(reranked_score)),
        "momentum_fed": bool(momentum_fed),
    }
    if not rerank:
        record.update(
            final_pick=base_pick, final_score=float(base_score[base_pick]), gain_accepted=None, variant=None
        )
        return record
    if final_pick is None or final_score is None:
        raise ValueError("with the reranker on, the selectors' pick and score are required")
    record.update(
        final_pick=int(final_pick),
        final_score=float(final_score[int(final_pick)]),
        gain_accepted=None if gain_accepted is None else bool(gain_accepted),
        variant=None if variant is None else int(variant),
    )
    return record


class ActWorldPolicy(DriveJepaPolicy):
    def __init__(
        self, checkpoint: str | None = None, actworld_checkpoint: str | None = None, device: str = "cuda"
    ) -> None:
        super().__init__(checkpoint=checkpoint, device=device)
        self.actworld_checkpoint = actworld_checkpoint or os.environ.get(CHECKPOINT_ENV)
        # Refused if misspelt rather than read as on or off: it decides which
        # plan is driven.
        switch = os.environ.get(RERANK_ENV, "on")
        if switch not in RERANK_SWITCHES:
            raise ValueError(f"{RERANK_ENV}={switch!r}; expected one of {RERANK_SWITCHES}")
        self.rerank = switch == "on"
        variant = os.environ.get(CRITIC_VARIANT_ENV, RELEASED_CONFIG["actworld_critic_variant"])
        if variant not in CRITIC_VARIANTS:
            raise ValueError(f"{CRITIC_VARIANT_ENV}={variant!r}; expected one of {CRITIC_VARIANTS}")
        self.config = {**RELEASED_CONFIG, "actworld_critic_variant": variant}
        self.metadata = {key: self.config[key] for key in RELEASE_METADATA}
        self.base_tensors_replaced: int | None = None
        #: The RELEASE_METADATA fields supplied to ACTWORLD_CHECKPOINT at load.
        self.metadata_supplied: list[str] | None = None
        self.pick_log = os.environ.get(PICK_LOG_ENV) or None
        self.last_pick: dict[str, Any] = {}

    def load(self) -> None:
        if not self.checkpoint:
            raise RuntimeError(
                "no base checkpoint: set DRIVEJEPA_CHECKPOINT (model.yaml supplies the released one)"
            )
        if not self.actworld_checkpoint:
            raise RuntimeError(f"no ActWorld checkpoint: set {CHECKPOINT_ENV} (model.yaml supplies it)")
        missing = [name for name in SELECTOR_ENV if not os.environ.get(name)]
        if self.rerank and missing:
            # Upstream skips a selector whose path is unset; the released pick
            # needs all three, so a node without one would drive another method.
            raise RuntimeError(f"the released pick needs every selector; unset: {missing}")

        import torch
        from navsim.agents.actworld_jepa.actworld_agent import ActWorldJEPAAgent
        from navsim.agents.actworld_jepa.actworld_config import ActWorldJEPAConfig

        from paddock.adapters.models.drivejepa import momentum

        config = ActWorldJEPAConfig(**self.config)
        self.agent = ActWorldJEPAAgent(config=config, lr=1e-4, checkpoint_path=self.actworld_checkpoint)
        # Upstream's own restore, with its checkpoint-contract checks, reading
        # the checkpoint with the two fields the published file lacks supplied
        # in memory (the configured variant and stage). The file on disk is not changed.
        self.agent._checkpoint_payload = self._payload_with_metadata(self.agent._checkpoint_payload)
        self.agent.initialize()
        if self.metadata_supplied:
            print(
                f"actworld: supplied {self.metadata_supplied} = "
                f"{[self.metadata[k] for k in self.metadata_supplied]} to {self.actworld_checkpoint}",
                file=sys.stderr,
                flush=True,
            )
        self.base_tensors_replaced = self._load_released_base(torch)
        self.agent.eval().to(self.device)
        # ActWorld's builder: drivejepa's, plus a third front frame only its
        # training loss reads (actworld_features.py:36-50).
        self.feature_builder = self.agent.get_feature_builders()[0]
        # Captures the model's output before the selectors, for `reranked_pick`.
        self._raw: dict[str, Any] = {}
        self.agent._pad_model.register_forward_hook(lambda _m, _i, out: self._raw.update(out=out))
        if self.momentum is not None:
            self.momentum.upstream = momentum.Upstream(self.agent._trajectory_sampling)
        self.reset()

    def _payload_with_metadata(self, original: Any) -> Any:
        """Wrap upstream's checkpoint reader so ACTWORLD_CHECKPOINT gets the configured fields."""

        def payload(path: str, *, f2_baseline: bool = False) -> dict[str, Any]:
            checkpoint = original(path, f2_baseline=f2_baseline)
            if str(path) == str(self.actworld_checkpoint) and not f2_baseline:
                self.metadata_supplied = supply_release_metadata(checkpoint, self.metadata)
            return checkpoint

        return payload

    def _load_released_base(self, torch: Any) -> int:
        """Copy every base tensor from DRIVEJEPA_CHECKPOINT; return how many differed."""
        payload = torch.load(self.checkpoint, map_location="cpu", mmap=True, weights_only=True)
        # Upstream's own key mapping (agent._pad_model -> _pad_model), so the
        # names are read exactly as its restore reads ACTWORLD_CHECKPOINT's.
        released = self.agent._state_from_checkpoint(payload, self.checkpoint)
        state = self.agent.state_dict()
        base = [key for key in state if not key.startswith(PLANNER_PREFIX)]
        absent = sorted(set(base) - set(released))
        extra = sorted(key for key in released if key not in state)
        if absent or extra:
            raise RuntimeError(
                f"DRIVEJEPA_CHECKPOINT does not fit the base: missing {absent[:5]}, unexpected {extra[:5]}"
            )
        replaced = 0
        with torch.no_grad():
            for key in base:
                if not torch.equal(state[key], released[key]):
                    replaced += 1
                    state[key].copy_(released[key])
        return replaced

    def forward(self, obs: Any) -> dict[str, Any]:
        """drivejepa's `forward`, with ActWorld's model and the pick recorded."""
        if self.agent is None:
            raise RuntimeError("load() must be called before infer()")

        import torch

        self._record(obs)
        features = self.feature_builder.compute_features(self._agent_input())
        features = {
            k: (v.unsqueeze(0).to(self.device) if torch.is_tensor(v) else v) for k, v in features.items()
        }

        self.momentum_fed = False
        ego_state = time_us = None
        if self.momentum is not None:
            extra, ego_state, time_us = self._momentum_features(obs)
            features.update(extra)

        self._raw.clear()
        with torch.no_grad():
            output = self.agent.forward(features) if self.rerank else self.agent._pad_model(features)
        raw = self._raw["out"]
        base_score = _first(raw["base_pdm_score"])
        if self.rerank:
            accepted = output.get("actworld_gain_selector_accepted")
            variant = output.get("actworld_strict_variant")
            pick = pick_record(
                base_score,
                _first(raw["pdm_score"]),
                rerank=True,
                momentum_fed=self.momentum_fed,
                final_pick=int(output["selected_proposal"][0]),
                final_score=_first(output["pdm_score"]),
                gain_accepted=None if accepted is None else bool(accepted[0]),
                variant=None if variant is None else int(variant[0]),
            )
            chosen = output["trajectory"]
        else:
            pick = pick_record(
                base_score, _first(raw["pdm_score"]), rerank=False, momentum_fed=self.momentum_fed
            )
            # The base proposal under the base score: drivejepa's pick
            # (drive_jepa_model.py:85-92), read from the same tensors.
            chosen = raw["proposals"][:, pick["base_pick"]]
        # How far the driven plan is from the base proposal it was picked as:
        # nonzero only when the reranker's refinement moved it (actor stage).
        pick["refinement_max_m"], pick["refinement_mean_m"] = displacement(
            _first(chosen), _first(raw["proposals"][:, pick["final_pick"]])
        )
        output = {**output, "trajectory": chosen}
        self.last_pick = pick
        if self.pick_log:
            line = {
                **pick,
                "trajectory": np.round(_first(chosen), 4).tolist(),
                "timestamp_us": obs.timestamp_us,
            }
            with open(self.pick_log, "a") as handle:
                handle.write(json.dumps(line) + "\n")

        if self.momentum is not None:
            # Momentum changed the pick if the base's argmax moved under it:
            # the plain base score is the scorer's last logit, as drivejepa reads it.
            plain = int(np.argmax(_first(torch.sigmoid(raw["pred_logit"])[:, :, -1])))
            changed = plain != pick["base_pick"]
            self._momentum_remember(chosen[0].float().cpu().numpy(), ego_state, time_us, changed)
        return output

    def infer(self, obs: Any) -> Trajectory:
        output = self.forward(obs)
        trajectory = output["trajectory"][0].float().cpu().numpy()
        return Trajectory(trajectory, dt=HISTORY_DT, extras={"actworld_pick": dict(self.last_pick)})

    def diagnostics(self) -> dict[str, Any]:
        """drivejepa's diagnostics, plus the switch and the base check."""
        return {
            **super().diagnostics(),
            "rerank": "on" if self.rerank else "off",
            "critic_variant": self.config["actworld_critic_variant"],
            "base_tensors_replaced": self.base_tensors_replaced,
            "checkpoint_fields_supplied": self.metadata_supplied,
        }


POLICY = ActWorldPolicy
