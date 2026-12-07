# DA-WAM

<!-- summary: written by `python -m tools.doc_summaries` from model.yaml, benchmark.yaml and repos.yaml -->

| | |
|---|---|
| Upstream | [LeapWM/da-wam](https://github.com/LeapWM/da-wam) at `2a97caf` |
| Adapter | [`adapters/models/dawam/`](../../src/paddock/adapters/models/dawam/) |
| Environment | conda, Python 3.9 |
| Cameras | `CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK` |
| Plan | waypoints, 0.5 s apart, 4 s ahead |
| Paddock can run it on | [navsim_v1](../benchmarks/navsim_v1.md), [navsim](../benchmarks/navsim.md), [navhard](../benchmarks/navhard.md), [kitscenes](../benchmarks/kitscenes.md), [nuscenes](../benchmarks/nuscenes.md), [neuroncap](../benchmarks/neuroncap.md), [bench2drive](../benchmarks/bench2drive.md), [alpasim](../benchmarks/alpasim.md) |
| Size, licence, training data | [comparison.md](comparison.md) |

<!-- /summary -->

> Paths in this guide are written as placeholders: `<repos>` is
> `[roots.repos]` from your `paddock.toml`, `<weights>` is `[roots.weights]`.

[DA-WAM](https://github.com/LeapWM/da-wam) ([arXiv 2608.19085](https://arxiv.org/abs/2608.19085))
is Drive-JEPA's perception-based planner with one addition: before scoring its 32
proposals, it predicts a short future latent for each one and scores each proposal
on its own predicted future. The encoder is V-JEPA 2.1 ViT-L, frozen, with LoRA
rank 32 on Q and V.

## How the adapter works

Everything paddock talks to is Drive-JEPA's: the feature builder, the four
cameras, the ego history, and the `trajectory` and `pdm_score` outputs. So
`DawamPolicy` is `DriveJepaPolicy` with another `load()`, which builds DA-WAM's
config the way its own evaluation does (`scripts/eval_navsim_v1.sh` at the
pinned sha). Image handling (`DRIVEJEPA_IMAGE_GEOMETRY=openscene`) is the same
as [Drive-JEPA](drivejepa.md).

**Momentum is off, and "on" is refused.** DA-WAM's model has no
`calibrate_score` stage, so the momentum feature would never be read; the paper
selects on the plain score.

## Setup

`setup.sh` builds nothing. DA-WAM needs Python 3.9 with torch, mmcv-full 1.7.2
and the nuPlan devkit, all built for the site's GPU. Point paddock at the env it
was trained with:

```toml
[models.dawam]
venv = "/path/to/the/dawam/env"
```

Weights, under `<weights>/DA-WAM/`:

| File | What |
|---|---|
| `navsim_final.ckpt` | the released SafetyFinal checkpoint (shared by NAVSIM v1 and v2) |
| `vjepa2_1_vitl.pt` | V-JEPA 2.1 ViT-L, which the encoder is built from before the checkpoint loads |

V-JEPA 2.1's model code (`app/vjepa_2_1`) is not vendored by DA-WAM; it comes
from the `vjepa2` repo (`repos.yaml`) through `PYTHONPATH`, after DA-WAM's
vendored `src/`.

## Checked

- `paddock verify --model dawam`: 9 ok, 0 failures, with the released weights.
- `paddock run --model dawam --bench navsim_v1 --limit 5`: ran, PDMS 0.768 on 5
  scenes. A pipeline check only (`valid: false`), not a result.
