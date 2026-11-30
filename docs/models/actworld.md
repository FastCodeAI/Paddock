# ActWorld-JEPA

<!-- summary: written by `python -m tools.doc_summaries` from model.yaml, benchmark.yaml and repos.yaml -->

| | |
|---|---|
| Upstream | [adept-thu/ActWorld-JEPA](https://github.com/adept-thu/ActWorld-JEPA) at `1961630` |
| Adapter | [`adapters/models/actworld/`](../../src/paddock/adapters/models/actworld/) |
| Environment | conda, Python 3.9 |
| Cameras | `CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK` |
| Plan | waypoints, 0.5 s apart, 4 s ahead |
| Paddock can run it on | [navsim](../benchmarks/navsim.md), [navsim_v1](../benchmarks/navsim_v1.md), [navhard](../benchmarks/navhard.md), [kitscenes](../benchmarks/kitscenes.md), [neuroncap](../benchmarks/neuroncap.md), [bench2drive](../benchmarks/bench2drive.md), [nuscenes](../benchmarks/nuscenes.md), [alpasim](../benchmarks/alpasim.md) |
| Size, licence, training data | [comparison.md](comparison.md) |

<!-- /summary -->

> Paths in this guide are written as placeholders: `<repos>` is
> `[roots.repos]` from your `paddock.toml`, `<weights>` is `[roots.weights]`.

## What it is

[ActWorld-JEPA](https://github.com/adept-thu/ActWorld-JEPA) (arXiv 2611.16579,
Apache-2.0) is built on released Drive-JEPA and keeps all of it frozen: the
V-JEPA encoder, the 32 proposals and the scorer. It adds a small world model,
`_actworld_planner` (92 tensors, 3,045,656 parameters), that predicts how each
proposal's future unfolds, corrects the base's score by a bounded amount
(a residual of scale 0.05) and refines each proposal slightly. Three frozen
selectors, scikit-learn models fitted by the authors, then decide what is
driven:

- the **gain selector** accepts the reranked pick only when its predicted gain
  over the base pick is high enough, and otherwise keeps the base pick;
- the **candidate selector** may move the pick to another candidate;
- the **variant selector** chooses between the refined and the original
  trajectory of the chosen proposal.

Upstream reports NAVSIM v2 navtest EPDMS 0.916. The selectors were fitted on
`navtrain`, but the deployment values were chosen against navtest, so on NAVSIM
this model is **adapted** (the A mark).

Pinned in `repos.yaml` at `1961630`, with one patch,
`patches/ActWorld-JEPA/0001-msda-compat-for-newer-gpus.patch`, the same change as
Drive-JEPA's 0001: the pure-PyTorch deformable attention on cards newer than
sm_86. Only the `navsim_v2/` tree is used.

## The base is paddock's released Drive-JEPA

Upstream loads the whole model from `actworld_navsim_v2.ckpt`. Its 495 tensors
outside `_actworld_planner` are bit-identical to the released Drive-JEPA
checkpoint paddock's drivejepa adapter loads (sha256 `740335c8…`, maximum
absolute difference 0.0 over all 495; gallops H21, check 1), and that sha256 is
the `F2_BASELINE_SHA256` ActWorld's own agent requires of its base.

The adapter still loads the base from `DRIVEJEPA_CHECKPOINT`, the same key and
file as drivejepa: after upstream's own restore it copies every base tensor from
that file over the model, and reports how many were not already equal
(`diagnostics()["base_tensors_replaced"]`, 0 with the released pair). So the
base is always the file the gate's Drive-JEPA baselines run, and a run that
swaps `DRIVEJEPA_CHECKPOINT` swaps the base under the same world model.

## The published checkpoint lacks two fields; the adapter supplies them

Training writes two fields beside the state dict, `actworld_critic_variant` and
`actworld_training_stage`, and upstream's restore (`ActWorldJEPAAgent.initialize`,
which its own `run_pdm_score.py` calls) checks them against the configuration
(`actworld_agent.py:1317-1327`, `1380-1400`). The published
`actworld_navsim_v2.ckpt` holds only its state dict, so under the released
command (`f2_base_residual`, `actor`; `run_navtest.sh`) upstream reads it as
`legacy` and refuses it: as published, the authors' own command does not load
the authors' own checkpoint.

The tensors are not the problem: the state dict loads exactly under either
variant (0 missing, 0 unexpected). The variants compute different scores from
it — `f2_base_residual` is the base logit plus `0.05·tanh(residual)`, which the
selectors and the deployment values are built for; `legacy` is a gated fusion
— so `legacy` would be a different method.

So the adapter wraps upstream's checkpoint reader and, for `ACTWORLD_CHECKPOINT`
only, adds the two fields with the released command's values
(`policy.RELEASE_METADATA`) before upstream's check runs. Only absent fields are
added (a checkpoint that records another variant keeps it, and upstream's check
still judges it); no tensor is touched; the file on disk keeps its sha256. The
node logs the supply to stderr, and `diagnostics()["checkpoint_fields_supplied"]`
records it in each run.

## How a plan is picked

In upstream's order, by upstream's code (`ActWorldJEPAModel.forward`, then
`ActWorldJEPAAgent.forward`):

1. the **base score**: the sigmoid of the scorer's last logit, as Drive-JEPA;
2. the **reranked score**: the world model's score, blended 5 % with its own
   nine-factor score (`ACTWORLD_BASE_FACTORIZED_BLEND`);
3. **momentum** (`calibrate_score`) on both, when a previous plan is fed, with
   the extended-comfort weight 2 on both — Drive-JEPA's own weight (upstream
   Drive-JEPA hard-codes `(14·s + 2·c) / 16`; ActWorld reads the 2 from
   `ACTWORLD_EC_SELECTION_WEIGHT` and `ACTWORLD_BASE_EC_SELECTION_WEIGHT`);
4. the **argmax** of the reranked score, over the **refined** proposals — in the
   released (actor) stage the world model nudges every one of the 32 proposals,
   so the plan driven is not one of Drive-JEPA's own trajectories;
5. the **gain, candidate and variant selectors**.

The released deployment values (`navsim_v2/scripts/release_environment.sh`) are
in `model.yaml` one for one; the selectors refuse to load if the residual scale,
the comfort weights or the blend differ from the values they were fitted at.

**So the A arms differ from Drive-JEPA by reranking and refinement.** On 50
navtest scenes with momentum off (gallops H21, check 4), the final pick was a
different proposal from Drive-JEPA's on 6, and the refinement moved the driven
plan on all 50: by at most 3.8 mm at the median scene, 6.9 cm on average, and
up to 1.09 m.

## Switches

All three are in `model.yaml`, so each run records them and the run id moves
with them.

| Key | Default | Meaning |
|---|---|---|
| `ACTWORLD_RERANK` | `on` | `on`: upstream's full pick, above. `off`: the base proposal with the highest base score (momentum-recalibrated when momentum is fed) — released Drive-JEPA's pick — bypassing the reranked score, the refinement and every selector. |
| `DRIVEJEPA_MOMENTUM` | `on` | drivejepa's switch and bookkeeping (`drivejepa/momentum.py`), unchanged. |
| `ACTWORLD_CRITIC_VARIANT` | `f2_base_residual` | The critic upstream builds: the release's `f2_base_residual`, or `legacy` (a gated fusion). The same checkpoint and stage (`actor`) either way, and the checkpoint fields supplied at load follow it. A diagnostic only: **`legacy` crashes with the released selectors.** The checkpoint loads, but the gain selector reads the F2 critic's residual logits, and upstream's forward fails on the first sample with `KeyError: "gain selector missing predictions: ['actworld_residual_logits']"`. Anything else is refused at start. |

## What paddock changes, and why

The policy subclasses drivejepa's (`actworld/policy.py`): the cameras, the
OpenScene crop, the four frames of history at 0.5 s, the acceleration channel,
the camera frame and the momentum bookkeeping are drivejepa's code. Only the
model call differs.

- **The base is loaded from `DRIVEJEPA_CHECKPOINT`** (above), not from
  ActWorld's file. No number changes: the tensors are equal.
- **Momentum.** Upstream's NAVSIM v2 release command, `run_navtest.sh`, scores
  through `run_pdm_score.py`, which never feeds a previous plan, so its
  published 0.916 is a momentum-off number. Paddock's standard navtest run is
  the same: each sample resets the node. Momentum acts in closed loop and in the
  streamed open-loop modes, as for drivejepa.
- **The two checkpoint fields** the published file lacks are supplied in
  memory (above). No number changes that the release could have produced: the
  release cannot run without them.
- **The feature builder** is ActWorld's: drivejepa's, plus a third front frame
  that only ActWorld's training loss reads.

## The pick, reported

Every answer carries `extras["actworld_pick"]`:

| Field | Meaning |
|---|---|
| `base_pick` | argmax of the base score (after momentum, when fed) |
| `reranked_pick` | argmax of the reranked score, before the selectors |
| `final_pick` | the proposal whose trajectory is driven |
| `final_score` | its score after the selectors |
| `gain_accepted` | whether the gain selector accepted a rerank that changed the pick; `null` with the reranker off |
| `variant` | the variant selector's choice; `null` with the reranker off |
| `refinement_max_m`, `refinement_mean_m` | max and mean waypoint xy distance between the plan driven and the original proposal `final_pick` names; 0 with the reranker off |
| `momentum_fed` | whether a previous plan was fed, as drivejepa reports it |
| `rerank` | the switch |

Open-loop benchmarks that keep extras (KITScenes, nuScenes) and the closed-loop
records carry it per sample. NAVSIM's plan dump keeps only the trajectory, so a
navtest run does not carry it; see [Limits](#limits). For any benchmark,
`ACTWORLD_PICK_LOG` (a tuning key: it changes no plan, so a run that sets it
stays ranked) makes the node append each pick record and the trajectory it
returned to a file, one JSON line per plan.

## Weights and environment

Drive-JEPA's environment (torch, mmcv, nuPlan), unchanged: the selectors are
joblib files of scikit-learn 1.2.2 models (random forests, a PCA, a scaler), and
that environment pins scikit-learn 1.2.2. Point `[models.actworld] venv` at it.

`setup.sh` downloads the authors' files to `<weights>/actworld/` and checks
each one's sha256. Loading a selector unpickles it, which runs code from the
release; the digests are of the files that were read before first use.

| File | Bytes | sha256 |
|---|---:|---|
| `actworld_navsim_v2.ckpt` | 1,257,389,971 | `10f8652dde2e7b1d8b3899a63d7a4dfb0d96c5dc5afa9cd2a5face3dc065d319` |
| `factor005.pkl` (gain selector) | 880,210 | `c7fc59cce723c466258786b37cef24f9690c6f0d65062dc2b6938d87dbfc55bd` |
| `strict_variant_selector.pkl` | 51,157,412 | `57952fda90142b2ac037318ead0bd0c6a32a2d388ddebdb33e8deae53fa82526` |
| `multicomponent_gate_selector.pkl` (candidate selector) | 47,544,942 | `4fdb2757bde6b29eb3a893168c4c0d7f14834709d6759ab407332aaf9484fc55` |

## Upstream's copy of Drive-JEPA

ActWorld vendors Drive-JEPA's NAVSIM v2 agent. Against the Drive-JEPA sha paddock
pins (`e21f474`), the differences in `navsim/agents/drive_jepa_perception_based/`
are:

| File | Change | Effect on a plan |
|---|---|---|
| `drive_jepa_model.py` | `calibrate_score` takes its comfort weight from `ACTWORLD_EC_SELECTION_WEIGHT`, default 2.0, or an argument | none at 2, Drive-JEPA's hard-coded weight; same arithmetic |
| `score_module/scorer.py` | `ACTWORLD_INFERENCE_AUX_HEADS=1` runs the auxiliary heads at inference | none: unset, off |
| `bevformer/multi_scale_deformable_attn_function.py` | the compiled kernel's chunk is the largest divisor of the batch | none: chunking only; paddock's cards use the PyTorch path |
| `drive_jepa_agent.py` | a `model_class` seam; training-only scorer-pool and label changes | none at inference |
| `score_module/compute_navsim_score.py` | skips a training-only file when testing | none at inference |

Outside the agent, ActWorld's devkit changes how navtest is **scored**:
`navsim/evaluate/pdm_score.py` recomputes the aggregate columns after NAVSIM's
human filter (the upstream NAVSIM fix for its issue #151). Paddock scores
NAVSIM with Drive-JEPA's devkit, so the same plans can score differently there
than under ActWorld's own `run_navtest.sh`.

## Reference numbers

Full navtest (12,146 scenes), the released settings (reranker on, momentum off), 26 Nov 2026,
gallops H21.r1. EPDMS with NAVSIM's human filter, recombined from each CSV's sub-scores:

| Plans | Scored by | EPDMS | CSV `score` mean |
|---|---|---:|---:|
| paddock (`actworld`) | paddock's NAVSIM (Drive-JEPA's devkit) | 87.92 | 84.57 |
| the authors' `run_navtest.sh` | ActWorld's devkit | 88.05 | 88.05 |
| the authors' plans | paddock's NAVSIM | 88.05 | 84.74 |
| released Drive-JEPA through paddock (gallops H18's record) | paddock's NAVSIM | 87.78 | 84.49 |

The authors publish 91.6; their own command on this machine gives 88.05. The two devkits give the same
sub-scores for the same plans; ActWorld's reports the human-filtered aggregate in its `score` column
(the #151 fix) and Drive-JEPA's does not, which is the whole of the 3.3-point gap between those columns.
Paddock's plans are not the authors' plans (per-scene maximum gap 0.43 m on average): the proxy's inputs
are not upstream's dataloader's, as for every model paddock scores on NAVSIM.

## Limits

- **NAVSIM's per-sample records do not carry the pick.** The navtest proxy
  writes the trajectory alone to its plan dump; adding the extras is a change to
  `adapters/benchmarks/navsim/agent.py`, outside this adapter, and is left
  for now; `ACTWORLD_PICK_LOG` is the way to see the picks on navtest.
