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

from paddock.adapters.models.drivejepa import momentum
from paddock.adapters.models.drivejepa.policy import DriveJepaPolicy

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

    def build_config(self):  # noqa: ANN201 - navsim's type exists only in the model env
        from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig

        config = DriveJEPAConfig()
        for key, value in EVAL_CONFIG.items():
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
            raise RuntimeError("no V-JEPA 2.1 weights: set DAWAM_PRETRAIN (model.yaml supplies it)")
        from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent

        self.agent = DriveJEPAAgent(config=self.build_config(), lr=1e-4, checkpoint_path=self.checkpoint)
        self.agent.initialize()
        self.agent.eval().to(self.device)
        self.feature_builder = self.agent.get_feature_builders()[0]
        self.reset()


#: Paddock looks for this name when loading an adapter.
POLICY = DawamPolicy
