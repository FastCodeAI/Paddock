"""DA-WAM (arXiv 2608.19085, LeapWM/da-wam @ 2a97caf) as a paddock model.

DA-WAM is Drive-JEPA's perception-based agent with one change that matters
here: before scoring, it predicts a short future latent for each of the 32
proposals and scores each proposal on its own future. Everything paddock talks
to -- the feature builder, the four cameras, the ego history, the
``trajectory`` and ``pdm_score`` outputs -- is Drive-JEPA's, so this policy is
`DriveJepaPolicy` with a different `load()`: DA-WAM's config, built the way its
own evaluation builds it (scripts/eval_navsim_v1.sh at the pinned sha).

Momentum is refused: DA-WAM's model has no ``calibrate_score`` stage, so the
feature it would be fed is never read, and a run labelled "on" would be off.
"""

from __future__ import annotations

import os

import numpy as np

from paddock.adapters.models.drivejepa import momentum
from paddock.adapters.models.drivejepa.policy import DriveJepaPolicy
from paddock.policy.protocol import CANBUS_ACCEL, CANBUS_VELOCITY

#: scripts/eval_navsim_v1.sh's agent.config overrides, in its order. Each one is
#: a setting the released checkpoint was trained with; a different value builds
#: a different network, and `load_state_dict(strict=True)` would refuse it or,
#: for the switches, silently score another way.
EVAL_CONFIG = {
    "vjepa_version": "2.1",
    "image_architecture": "vjepa2_1_vit_large_384",
    "freeze_encoder": True,
    "use_lora": True,
    "lora_rank": 32,
    "proposal_num": 32,
    "posttraj_future_enabled": True,
    "posttraj_future_loss_weight": 0.1,
    "posttraj_future_ema_decay": 0.99925,
    "posttraj_future_frame_offsets": (1,),
    "posttraj_future_candidate_layers": 2,
    "posttraj_future_full_decoder_layers": 2,
    "posttraj_scorer_temporal_layers": 1,
    "posttraj_future_layernorm_target": True,
    "posttraj_detach_trajectory_inputs": True,
    "posttraj_stage2_enabled": False,
    "posttraj_joint_enabled": False,
    "anchor_trajectory_path": "./data/8192.npy",  # model.yaml's cwd is navsim_v1
    "sub_score_weight": 0,
    "final_score_weight": 1,
}


#: The encoder the checkpoint was trained on, by DAWAM_ENCODER. "2.1-lora" is the released
#: DA-WAM; "2.0" is released Drive-JEPA's, for DA-WAM's parts trained on a frozen Drive-JEPA.
ENCODERS = {
    "2.1-lora": {"vjepa_version": "2.1", "image_architecture": "vjepa2_1_vit_large_384", "use_lora": True},
    "2.0": {"vjepa_version": "2.0", "image_architecture": "vit_large", "use_lora": False},
}


class DawamPolicy(DriveJepaPolicy):
    def __init__(
        self, checkpoint: str | None = None, device: str = "cuda", pretrain: str | None = None
    ) -> None:
        super().__init__(checkpoint=checkpoint or os.environ.get("DAWAM_CHECKPOINT"), device=device)
        if self.momentum is not None:
            raise ValueError(
                f"{momentum.SWITCH_ENV}=on: DA-WAM has no momentum stage, so the run would be "
                "recorded as momentum on while selecting on the plain score"
            )
        self.pretrain = pretrain or os.environ.get("DAWAM_PRETRAIN")
        self.encoder = os.environ.get("DAWAM_ENCODER", "2.1-lora")
        if self.encoder not in ENCODERS:
            raise ValueError(f"DAWAM_ENCODER={self.encoder!r}: one of {sorted(ENCODERS)}")

    def build_config(self):  # noqa: ANN201 - navsim's type exists only in the model env
        from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig

        config = DriveJEPAConfig()
        for key, value in {**EVAL_CONFIG, **ENCODERS[self.encoder]}.items():
            if not hasattr(config, key):
                # The eval script adds these with hydra's "+", but a config that
                # lacks one is a different release than the one pinned.
                raise RuntimeError(f"DriveJEPAConfig has no {key!r}: not da-wam @ the pinned sha?")
            setattr(config, key, value)
        config.pretrain_pt_path = self.pretrain
        return config

    def load(self) -> None:
        if not self.checkpoint:
            raise RuntimeError("no checkpoint: set DAWAM_CHECKPOINT (model.yaml supplies it from {weights})")
        if not self.pretrain:
            raise RuntimeError("no V-JEPA weights: set DAWAM_PRETRAIN (model.yaml supplies it)")
        from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent

        self.agent = DriveJEPAAgent(config=self.build_config(), lr=1e-4, checkpoint_path=self.checkpoint)
        self.agent.initialize()
        self.agent.eval().to(self.device)
        self.feature_builder = self.agent.get_feature_builders()[0]
        self.reset()

    def _record(self, obs) -> None:
        # Kept here: `_decode` drops each frame's Observation once its images are read.
        super()._record(obs)
        canbus = np.asarray(obs.canbus, dtype=np.float64)
        self.history[-1]["lateral"] = (canbus[CANBUS_VELOCITY + 1], canbus[CANBUS_ACCEL + 1])

    def _agent_input(self):
        """Drive-JEPA's AgentInput, with the sideways velocity and acceleration kept.

        `DriveJepaPolicy._agent_input` sets both to zero. Fed that way on 40 navtest
        scenes, DA-WAM picked a different proposal than with NAVSIM's own AgentInput
        on 9 (gaps up to 3 m, all in turns, where lateral acceleration reaches
        2-3 m/s^2); images and everything else matched. NAVSIM's proxy does send
        both (`navsim/convert.canbus`), so they are read back from the CAN bus here.
        The forward terms stay Drive-JEPA's (`_accel` handles a source with no
        acceleration channel); a source that leaves the lateral slots at zero
        gets zero, as before.
        """
        agent_input = super()._agent_input()
        frames = self._select_history()  # the frames super() built the statuses from, in order
        for i, status in enumerate(agent_input.ego_statuses):  # python 3.9 env: no zip(strict=)
            status.ego_velocity[1], status.ego_acceleration[1] = frames[i]["lateral"]
        return agent_input


#: Paddock looks for this name when loading an adapter.
POLICY = DawamPolicy
