<h1 align="center">
  <img src="docs/assets/paddock.svg" height="44" alt=""> Paddock
</h1>

<p align="center"><strong>Put any end-to-end driving model through open-loop and closed-loop benchmarks, with one interface and one results format.</strong></p>

<p align="center">
  <a href="https://github.com/FastCodeAI/Paddock/actions/workflows/check.yml"><img src="https://github.com/FastCodeAI/Paddock/actions/workflows/check.yml/badge.svg" alt="make check"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
</p>

A driving model usually comes with its own scripts for one benchmark, so scores from
different papers rarely describe the same test. Paddock gives each model one small
adapter. That adapter then runs on recorded data and inside closed-loop simulators,
and every score it produces traces back to a run you can inspect.

## Support matrix

<p align="center">
  <img src="docs/assets/support-matrix.svg" width="100%" alt="Support matrix heatmap: each model's headline score on each benchmark, shaded by rank within the benchmark. Each number comes from the run named in docs/support-matrix.toml.">
</p>

**A** adapted to the benchmark · **P** a pipeline around the model is graded ·
**S** stale · **V** stored `valid: false`, so not ranked.

Each number is read from the run [docs/support-matrix.toml](docs/support-matrix.toml)
names for it. The matrix holds released checkpoints only.
Per-benchmark tables and notes: [nuScenes](docs/benchmarks/nuscenes.md#support-matrix-results) ·
[KITScenes](docs/benchmarks/kitscenes.md#support-matrix-results) ·
[comma2k19](docs/benchmarks/comma2k19.md#support-matrix-results) ·
[NAVSIM v2](docs/benchmarks/navsim.md#support-matrix-results) ·
[NAVSIM v2 hard](docs/benchmarks/navhard.md#results) ·
[NAVSIM v1](docs/benchmarks/navsim_v1.md#support-matrix-results) ·
[Bench2Drive](docs/benchmarks/bench2drive.md#support-matrix-results) ·
[neuroNCAP](docs/benchmarks/neuroncap.md#support-matrix-results) ·
[AlpaSim](docs/benchmarks/alpasim.md#support-matrix-results) ·
[HUGSIM](docs/benchmarks/hugsim.md#support-matrix-results).
[nuPlan](docs/benchmarks/nuplan.md) has no column yet: all eleven models are ranked on its 351 anchors, and the column waits on a check of whether Qwen-Drive was trained on those logs.

<details>
<summary>Why each cell is marked, and what to check before comparing</summary>

A mark on a model's name applies to every cell in its row. A cell without a mark
was measured the same way as the rest of its column, unless a note below says how
it differs.

- **A — adapted, not zero-shot.** The model was trained on data from this
  benchmark, or its settings were chosen on it. Drive-JEPA and Qwen-Drive on
  NAVSIM (both trained on `navtrain`), Qwen-Drive on nuScenes and neuroNCAP
  (its VLM trained on nuScenes train, and on driving-VQA sets whose training
  splits hold nuScenes val scenes), Alpamayo on NAVSIM, nuScenes and
  neuroNCAP (its model card lists two NAVSIM-built and five nuScenes-built public
  training sets), AutoE2E on nuScenes and neuroNCAP (its frozen camera encoder was
  trained on nuScenes train), on NAVSIM (trained on nuPlan's train logs, the
  source of NAVSIM's scenes) and on KITScenes (fine-tuned on its train split). UniAD and VAD on
  nuScenes and neuroNCAP (both trained on nuScenes train; neuroNCAP's scenes are
  nuScenes val scenes).
  OpenPilot's KITScenes cell is a configured run, and its
  configuration was chosen by inspecting one scene of the scored split; the stock
  run scores 1.599.
- **P — grades a pipeline built around the model.** VisionPilot has no
  trajectory output, so paddock builds one from its lane and speed outputs.
  METEOR, UniAD and VAD plan 3 s and NAVSIM scores 4 s, so the last second is
  extrapolated. SimLingo plans 2.5 s, so on every benchmark its plan is padded
  with its last position to the 3 s or 4 s scored.
  OpenPilot on Bench2Drive drives through openpilot's own longitudinal planner
  and its driver-resume nudge, which stands in for a driver pressing resume
  once the car has stood 3 s with no lead.
- **S — stale; a re-run will change it.** A VisionPilot figure marked S
  predates the `CURV_SCALE` fix; the others were re-run since, and AlpaSim's
  driver never had the bug. VAD's row was run again on 20–23 Nov 2026 with
  the image normalisation its released weights were trained with; the earlier
  runs, made with the config's, are superseded
  ([vad.md](docs/models/vad.md#the-normalisation-and-every-vad-result-before-20-nov-2026)).
- **V — stored `valid: false`, so not ranked.** No cell carries it now. UniAD's and VAD's
  NAVSIM cells hold their 3 s plan to NAVSIM's 4 s by a site setting (`UNIAD_HORIZON_S`,
  `VAD_HORIZON_S`), which their `model.yaml` lists as ranked with a note, as METEOR's is.
  Their records were written again from the stored chunks (`paddock run ... --resume`,
  nothing scored again), so they rank with that note.
- **Drive-JEPA's open-loop and neuroNCAP cells are its momentum-aware model.**
  Its selection stage hands each plan the node's own plan from 0.5 s earlier, which
  open loop never does on its own, because every sample resets the node. So these
  cells are streamed runs: NAVSIM per log, nuScenes per scene, and KITScenes and
  comma2k19 after a 0.5 s warm-up plan that is discarded, a Paddock choice rather
  than upstream protocol ([Drive-JEPA](docs/models/drivejepa.md)). The runs they
  replace, in which momentum never acted, are retired. Its Bench2Drive and AlpaSim
  cells are earlier runs, made before momentum-aware selection was on.
- **What never leaves a cell unranked.** How many cameras a model is given,
  whether it drives through paddock's bridge or its own simulator driver, and
  whether its Bench2Drive routes end early as failed drives are never reasons to
  leave a cell unranked.
- **Ranked, though some Bench2Drive routes end early.** In the Bench2Drive column,
  Alpamayo 1.5's, Alpamayo 2 Edge's, AutoE2E's, METEOR's and OpenPilot's runs end a route after 30 s
  without progress or at 4x the expert's time, and score it as it stood, as a failed
  drive; the rest of that column drove every route to Bench2Drive's own end. That can move a score
  either way: a car that would have crept on, or finished just after the cut,
  scores what it had, and one left to drive on could have collected more
  penalties ([Ending routes early](docs/benchmarks/bench2drive.md#ending-routes-early)).
- **Ranked, though fed what the model is built for.** Bench2Drive cells marked
  2 Hz, 5 Hz or 10 Hz are driven at the model's native inference rate, where the
  rest of that column is asked every 20 Hz tick. On the 50 routes, Drive-JEPA,
  Alpamayo and Qwen-Drive scored higher at their own rate than at 20 Hz; those gains
  are partly more exposure. Qwen-Drive's 220-route run hands it a frame every 0.1 s
  between its 2 Hz plans, so the 16 ego positions it reads are real. NAVSIM cells marked 10 Hz
  get nuPlan's 10 Hz frames, where 2 Hz models such as Drive-JEPA get OpenScene's
  2 Hz. AutoE2E on KITScenes is given the scene's map and a route matched to the
  logged drive, upstream's validation protocol (without the route it scores
  0.837); on nuScenes it is fed the 6.5 s of past keyframes it declares, where the
  others get 2 s. Drive-JEPA on comma2k19 gets the one camera there is; its other
  three views are black, and the model reads only its front camera. METEOR there
  sees that one camera in two of its eight slots, the other six left black as its
  training drops a camera.
- **Ranked, though fed less than the model is built for.** Alpamayo 2 Edge's NAVSIM
  cells, marked 2 Hz, are a model built for 0.1 s frames run on OpenScene's 2 Hz; it
  has not been run on nuPlan's 10 Hz frames. Compare them with Alpamayo 1.5's 2 Hz run
  (0.676 PDMS, 0.608 EPDMS), not with the 10 Hz cells above them
  ([navsim.md](docs/benchmarks/navsim.md#notes-on-the-matrix-cells)).

Before comparing numbers:

- **Two columns use part of a benchmark, so don't compare them with published
  scores.** AlpaSim is 30 of the 913 scenes in `public_2601`. NAVSIM v2 is
  `navtest`, stage one only; its public leaderboard uses `navhard`, two stages,
  which is the "NAVSIM v2 hard" column ([its page](docs/benchmarks/navhard.md)).
  navhard is served at 2 Hz for every model, so OpenPilot, which wants 10 Hz
  (`min_input_hz`), is scored at 2 Hz there with each frame held (see its page).
- **Bench2Drive is all 220 routes,** every route scored, each model at its own
  rate and up to three tries per route (SimLingo's and HiP-AD's counts of tries were not kept). Two ways of ending a route are in it:
  OpenPilot, Alpamayo 1.5, Alpamayo 2 Edge, AutoE2E and METEOR ran under the protocol that ends a
  route 30 s after the car last made progress or at 4x the expert's time
  ([The 220-route protocol](docs/benchmarks/bench2drive.md#the-220-route-protocol)),
  and the others ran to Bench2Drive's own end of each route. Patch 0003 makes the
  routes CARLA used to crash on run
  ([Bench2Drive — 220 routes](docs/benchmarks/bench2drive.md#bench2drive--220-routes)).
- **Both NAVSIM columns are open loop.** The plan is simulated for 4 s to score it,
  but the model never sees what happened, so errors do not compound.
- **Open-loop L2 rewards a straight line.** On nuScenes, constant velocity
  (0.641) beats every learned model except Qwen-Drive (0.450, adapted) and
  Alpamayo 2 Edge (0.630).
- **Close closed-loop scores are often ties.** On neuroNCAP (20 scenario pairs,
  10 runs each) the top three are statistically indistinguishable. On AlpaSim
  (30 scenes, one rollout each) a difference under about 0.16 is within two
  standard errors.
- **Constant velocity is a floor, defined per benchmark, and ranked like a model.**
  It holds the speed it has, straight ahead, on every benchmark but Bench2Drive, whose routes
  start at rest, so there it holds a fixed 3 m/s target. On neuroNCAP every scenario is staged
  so that holding speed collides: 194 of its 200 runs do, and it scores 0.60.
- **The AlpaSim rows come from AlpaSim's native drivers**, not paddock's bridge,
  and were imported into `results/`; Alpamayo's, AutoE2E's, Qwen-Drive's, UniAD's,
  VAD's and HiP-AD's are the exceptions, run through paddock's bridge (UniAD's, VAD's
  and HiP-AD's six cameras re-rendered as nuScenes' rig). The 30-scene rows are ranked
  together; models are given different numbers of cameras (OpenPilot, VisionPilot,
  Drive-JEPA and the floor 1, Qwen-Drive 3, Alpamayo 4, METEOR, AutoE2E, UniAD, VAD
  and HiP-AD 6).

</details>

## Why Paddock

- **One model, both kinds of test.** The same `Policy` object answers open-loop
  scoring and closed-loop simulation, so an ADE and a closed-loop score describe the
  same system, fed the same way.
- **Each model keeps its own environment.** Paddock never imports a model. It starts
  each one in its own interpreter and talks to it over localhost HTTP, so Python 3.9
  with mmcv and Python 3.12 with tinygrad run in the same sweep.
- **Your data stays where it is.** Tracked files say what a dataset is, and one
  gitignored file, `paddock.toml`, says where it lives on your machine. Nothing is
  copied or converted.
- **Every number can be checked.** Upstream repos are pinned to a commit, and each
  run records its settings next to its scores. A partial run or a changed setting is
  kept, but it is not ranked. The one exception is a setting a model lists as safe to
  rank, which keeps its rank and shows a note beside the score.

## How it works

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryTextColor": "#1f2328", "lineColor": "#6e7781",
  "edgeLabelBackground": "#ffffff", "clusterBkg": "#ffffff", "clusterBorder": "#d0d7de"}}}%%
flowchart LR
    subgraph models ["Models, one environment each"]
        direction TB
        op["OpenPilot<br/>uv · py3.12 · tinygrad"]
        al["Alpamayo 1.5<br/>uv · py3.12 · torch"]
        dj["Drive-JEPA<br/>conda · py3.9 · mmcv"]
        vp["VisionPilot<br/>conda · py3.10 · onnxruntime"]
        me["METEOR<br/>uv · py3.11 · onnxruntime"]
        ae["AutoE2E<br/>uv · py3.12 · torch"]
        qd["Qwen-Drive 1.0<br/>uv · py3.12 · torch"]
        uv["UniAD · VAD (+ Bench2Drive)<br/>conda · py3.9 · mmcv"]
        wj["WA-JEPA<br/>uv · py3.10 · torch"]
        cv["Constant velocity<br/>uv · py3.11 · numpy"]
    end

    pol["model node · HTTP server<br/>Policy: load() · reset()<br/>infer(obs) → trajectory"]

    subgraph open ["open-loop"]
        direction TB
        ns["nuScenes<br/>val · 5,119 anchors"]
        ks["KITScenes<br/>ADE / FDE"]
        c2k["comma2k19<br/>20 Hz highway · 10,165 samples"]
        npl["nuPlan<br/>v1.1 · 10 Hz · ADE / FDE"]
    end
    subgraph simscored ["open-loop, plan simulated for scoring"]
        nv["NAVSIM<br/>v1 PDMS · v2 EPDMS"]
    end
    subgraph closed ["closed-loop"]
        direction TB
        b2d["Bench2Drive<br/>CARLA · ability score"]
        nc["neuroNCAP<br/>NeuRAD · NCAP score"]
        alp["AlpaSim<br/>nuRec · scene score"]
        hug["HUGSIM<br/>3D Gaussian splatting · HD-Score"]
    end

    res[("results/<br/>one schema, with provenance")]

    op & al & dj & vp & me & ae & qd & uv & wj & cv --> pol
    pol -- "harness posts a recording<br/>/infer_sequence" --> open
    pol -- "scorer posts a recording,<br/>then simulates the plan" --> simscored
    pol -- "simulator posts /infer<br/>every tick, the plan<br/>moves the car<br/>(AlpaSim: via a gRPC bridge)" --> closed
    open & simscored & closed --> res

    style models fill:#fff8f1,stroke:#c2410c,stroke-width:1.5px,color:#9a3412
    style open   fill:#f2fbf4,stroke:#15803d,stroke-width:1.5px,color:#166534
    style simscored fill:#fffbeb,stroke:#b45309,stroke-width:1.5px,color:#92400e
    style closed fill:#fff5f5,stroke:#b91c1c,stroke-width:1.5px,color:#991b1b

    classDef model   fill:#ffedd5,stroke:#ea580c,stroke-width:1.5px,color:#1f2328
    classDef waist   fill:#1f2937,stroke:#111827,stroke-width:2px,color:#ffffff
    classDef ol      fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#1f2328
    classDef pcl     fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#1f2328
    classDef cl      fill:#fee2e2,stroke:#dc2626,stroke-width:1.5px,color:#1f2328
    classDef store   fill:#f6f8fa,stroke:#57606a,stroke-width:1.5px,color:#1f2328
    class op,al,dj,vp,me,ae,qd,uv,wj,cv model
    class pol waist
    class ns,ks,c2k,npl ol
    class nv pcl
    class b2d,nc,alp,hug cl
    class res store
```

Each model runs as an HTTP server behind one `Policy`: `load()`, `reset()`,
`infer(observation) -> trajectory`. Benchmarks are its clients. A new model or
benchmark is one new directory under `adapters/`. What crosses the wire:
[docs/architecture.md](docs/architecture.md#on-the-wire).

## Models and benchmarks

| Model | What it is | Code | Paper |
|---|---|---|---|
| [Alpamayo 1.5](docs/models/alpamayo15.md) | NVIDIA's 10B vision-language model with a diffusion trajectory decoder | [NVlabs/alpamayo1.5](https://github.com/NVlabs/alpamayo1.5) · Apache-2.0 | [Alpamayo-R1](https://arxiv.org/abs/2511.00088) |
| [Alpamayo 2 Edge](docs/models/alpamayo2edge.md) | NVIDIA's 2.65B vision-language model that reasons only when it needs to, with a flow-matching trajectory expert | [NVlabs/alpamayo2-edge](https://github.com/NVlabs/alpamayo2-edge) · Apache-2.0 | |
| [AutoE2E](docs/models/autoe2e.md) | The Autoware Foundation's end-to-end model | [autowarefoundation/auto_e2e](https://github.com/autowarefoundation/auto_e2e) · Apache-2.0 | |
| [Drive-JEPA](docs/models/drivejepa.md) | Video JEPA encoder with a proposal-based planner | [linhanwang/Drive-JEPA](https://github.com/linhanwang/Drive-JEPA) · Apache-2.0 | [Drive-JEPA](https://arxiv.org/abs/2601.22032) |
| [METEOR](docs/models/meteor.md) | TIER IV's 8-camera multi-task network | [tier4/METEOR](https://github.com/tier4/METEOR) · Apache-2.0 | |
| [OpenPilot](docs/models/openpilot.md) | comma.ai's driving model, a single 30M-parameter network | [commaai/openpilot](https://github.com/commaai/openpilot) · MIT | [Learning to Drive from a World Model](https://arxiv.org/abs/2504.19077) |
| [Qwen-Drive 1.0](docs/models/qwendrive.md) | 4B vision-language model with a flow-matching planner | [QwenLM/Qwen-Drive-1.0](https://github.com/QwenLM/Qwen-Drive-1.0) · Apache-2.0 | [Qwen-Drive-1.0](https://arxiv.org/abs/2609.00111) |
| [SimLingo](docs/models/simlingo.md) | University of Tuebingen's InternVL2-1B vision-language-action model, trained in CARLA on one wide front camera | [RenzKa/simlingo](https://github.com/RenzKa/simlingo) · Apache-2.0 | [SimLingo](https://arxiv.org/abs/2503.09594) |
| [UniAD](docs/models/uniad.md) | OpenDriveLab's planning-oriented stack: tracking, mapping, motion, occupancy and planning on one BEV grid (nuScenes checkpoint) | [OpenDriveLab/UniAD](https://github.com/OpenDriveLab/UniAD) · Apache-2.0 | [UniAD](https://arxiv.org/abs/2212.10156) |
| [VAD](docs/models/vad.md) | HUST's vectorised planner: agent and map queries on one BEV grid (nuScenes checkpoint) | [hustvl/VAD](https://github.com/hustvl/VAD) · Apache-2.0 | [VAD](https://arxiv.org/abs/2303.12077) |
| [HiP-AD](docs/models/hipad.md) | Nullmax's Sparse4D-style planner: one decoder, planning deformable attention (Bench2Drive checkpoint) | [nullmax-vision/HiP-AD](https://github.com/nullmax-vision/HiP-AD) · Apache-2.0 | [HiP-AD](https://arxiv.org/abs/2503.08612) |
| [VisionPilot](docs/models/visionpilot.md) | Autoware's lane and speed networks; Paddock builds the trajectory around them | [autowarefoundation/vision_pilot](https://github.com/autowarefoundation/vision_pilot) · Apache-2.0 | |
| [WA-JEPA](docs/models/wajepa.md) | AFARI Research's V-JEPA world-action model | [AFARI-Research/WA-JEPA](https://github.com/AFARI-Research/WA-JEPA) · Apache-2.0 | [WA-JEPA](https://arxiv.org/abs/2608.20974) |
| [Constant velocity](docs/models/constant_velocity.md) | A floor, not a model: it holds its speed in a straight line | in this repo | |

The licences above are for the code, as GitHub reports them. Model weights have their
own terms, and some are non-commercial: read
[Availability](docs/models/comparison.md#availability) before you build on one.
Paddock ships no weights and no datasets.

<p align="center">
  <img src="docs/assets/models.svg" width="100%" alt="What each model is: parameters, cameras, frames of history, plan length and training data, drawn from each model.yaml.">
</p>

| Benchmark | Test | Headline score | Upstream | Paper |
|---|---|---|---|---|
| [nuScenes](docs/benchmarks/nuscenes.md) | open loop | L2 error | [nuScenes](https://www.nuscenes.org/nuscenes) | [nuScenes](https://arxiv.org/abs/1903.11027) |
| [KITScenes](docs/benchmarks/kitscenes.md) | open loop | ADE | [KIT-MRT/kitscenes](https://github.com/KIT-MRT/kitscenes) | [KITScenes](https://arxiv.org/abs/2606.02956) |
| [comma2k19](docs/benchmarks/comma2k19.md) | open loop | ADE | [commaai/comma2k19](https://github.com/commaai/comma2k19) | [A Commute in Data](https://arxiv.org/abs/1812.05752) |
| [nuPlan](docs/benchmarks/nuplan.md) | open loop | ADE | [nuPlan](https://www.nuscenes.org/nuplan) | [nuPlan](https://arxiv.org/abs/2106.11810) |
| [WOD-E2E](docs/benchmarks/wod_e2e.md) | open loop, long tail; 477 rated val frames | Rater Feedback Score | [waymo-research/waymo-open-dataset](https://github.com/waymo-research/waymo-open-dataset) | [WOD-E2E](https://arxiv.org/abs/2510.26125) |
| [NAVSIM v2](docs/benchmarks/navsim.md) | open loop, plan simulated for scoring; `navtest`, stage one | EPDMS | [autonomousvision/navsim](https://github.com/autonomousvision/navsim) | [Pseudo-Simulation](https://arxiv.org/abs/2506.04218) |
| [NAVSIM v2 hard](docs/benchmarks/navhard.md) | open loop, plan simulated for scoring; `navhard_two_stage`, stage one and synthetic stage two | EPDMS | [autonomousvision/navsim](https://github.com/autonomousvision/navsim) | [Pseudo-Simulation](https://arxiv.org/abs/2506.04218) |
| [NAVSIM v1](docs/benchmarks/navsim_v1.md) | open loop, plan simulated for scoring | PDMS | [autonomousvision/navsim](https://github.com/autonomousvision/navsim) | [NAVSIM](https://arxiv.org/abs/2406.15349) |
| [Bench2Drive](docs/benchmarks/bench2drive.md) | closed loop, CARLA; all 220 routes | driving score | [Thinklab-SJTU/Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) | [Bench2Drive](https://arxiv.org/abs/2406.03877) |
| [neuroNCAP](docs/benchmarks/neuroncap.md) | closed loop, NeuRAD | NCAP score | [atonderski/neuro-ncap](https://github.com/atonderski/neuro-ncap) | [NeuroNCAP](https://arxiv.org/abs/2404.07762) |
| [AlpaSim](docs/benchmarks/alpasim.md) | closed loop, NuRec; 30 of 913 scenes | scene score | [NVlabs/alpasim](https://github.com/NVlabs/alpasim) | |
| [HUGSIM](docs/benchmarks/hugsim.md) | closed loop, Gaussian splatting | HD-Score | [hyzhou404/HUGSIM](https://github.com/hyzhou404/HUGSIM) | [HUGSIM](https://arxiv.org/abs/2412.01718) |

## Quickstart

You need git, make, [uv](https://docs.astral.sh/uv/getting-started/installation/) and
curl.

```bash
git clone <this repo> paddock && cd paddock
make setup && source .venv/bin/activate     # .venv + editable install
cp paddock.toml.example paddock.toml        # then set the three [roots] paths to folders on your machine
paddock doctor                              # what this machine can run, and how to fix the rest
```

Then get a first score, with no GPU and no model weights: the constant-velocity floor
on one 8.7 GB chunk of comma2k19.

```bash
paddock data fetch comma2k19 --dest ~/data/comma2k19 --match Chunk_1.zip   # also adds its path to paddock.toml
paddock setup --repo comma2k19              # comma's toolkit, at its pinned commit
paddock setup --model constant_velocity     # this model's own environment
paddock run --model constant_velocity --bench comma2k19 --limit 5
paddock report
```

The run takes under a minute and ends with `n=5  ade mean=0.899672`. Five samples of one
chunk is a smoke test, so Paddock keeps the record but does not rank it:
`paddock report` lists it under "Excluded runs".

For a real model, `paddock setup --model <name>` builds its environment, and
[its page](docs/models/) says what else it needs.

## Add your model

```bash
paddock new model mymodel       # creates src/paddock/adapters/models/mymodel/ from the template
```

Then fill it in:

1. `repos.yaml`: add your upstream repo, pinned to a commit.
2. `model.yaml`: its interpreter, cameras, VRAM and benchmarks. `setup.sh`: how to build
   its environment.
3. `policy.py`: `load()`, `reset()` and `infer()`.
4. `docs/models/mymodel.md`: a page for it, and a row in the table above that links to it.

```bash
paddock setup --model mymodel                              # clones your repo, builds the environment
paddock verify --model mymodel                             # checks the adapter against the contract
paddock run --model mymodel --bench comma2k19 --limit 5
```

The template's policy already drives at constant velocity, so you can get the whole
pipeline working first and swap in your model after. Nothing in Paddock's core changes,
and `make check` tells you if the page or the row is missing. The full guide is
[docs/adding-a-model.md](docs/adding-a-model.md), and a benchmark works the same way:
[docs/adding-a-benchmark.md](docs/adding-a-benchmark.md).

<details>
<summary>Layout</summary>

```
paddock.toml.example     copy to paddock.toml — the only file you edit
repos.yaml               vendor manifest: upstream URL + pinned sha + patches
datasets.yaml            what each dataset is (no paths)
patches/                 extracted edits to third-party source
results/                 TRACKED metrics + provenance (kilobytes)
src/paddock/
  config.py              paddock.toml + template expansion
  policy/                the Policy protocol and its HTTP server wrapper
  runtime/               per-model env construction, process supervision, GPU gating
  metrics/               trajectory (ADE/FDE), pose transforms
  adapters/models/       one directory per model  (_template to copy)
  adapters/benchmarks/   one directory per benchmark (_template to copy)
  results/               canonical store, ingest of legacy formats, reporting
docs/                    see below
  docs/benchmarks/       how a benchmark is run and scored — paddock's protocol
  docs/datasets/         what the data is — true of the dataset on any machine
```

Predictions, frames and videos go to `roots.runs`, outside the repo; only the
kilobyte-sized `results/` metrics are tracked.

</details>

## Documentation

| Doc | Read it when |
|---|---|
| [docs/site-setup.md](docs/site-setup.md) | setting up a new machine |
| [docs/data-setup.md](docs/data-setup.md) | pointing Paddock at datasets, or fetching them |
| [docs/adding-a-model.md](docs/adding-a-model.md) | **adding a model** |
| [docs/adding-a-benchmark.md](docs/adding-a-benchmark.md) | **adding a benchmark** |
| [docs/models/](docs/models/) | one page per model |
| [docs/models/comparison.md](docs/models/comparison.md) | what each model is, and what it was trained on |
| [docs/benchmarks/](docs/benchmarks/) | how each benchmark is scored, every figure with its run id |
| [docs/datasets/](docs/datasets/) | what each dataset holds, and what it cannot answer |
| [docs/architecture.md](docs/architecture.md) | how open and closed loop work |
| [docs/leaderboard.md](docs/leaderboard.md) | every run, as `paddock report` prints it |
| [docs/results-schema.md](docs/results-schema.md) | reading or ingesting results |
| [docs/troubleshooting.md](docs/troubleshooting.md) | something fails in a way that makes no sense |
| [docs/ROADMAP.md](docs/ROADMAP.md) | what has been checked, and what is known to be wrong |
| [CONTRIBUTING.md](CONTRIBUTING.md) | before opening a PR |

## Citation

If you use Paddock in your work, please cite it. GitHub's "Cite this repository" button
reads [CITATION.cff](CITATION.cff), or use:

```bibtex
@software{paddock2026,
  title   = {Paddock: an evaluation framework for end-to-end driving models},
  author  = {{Renesas Electronics Corporation}},
  year    = {2026},
  version = {0.1.0}
}
```

Please also cite the models and benchmarks you run. Their papers are in the tables above.

## Acknowledgements

Paddock only works because other teams released their models, simulators and datasets.
Thanks to the authors of every project linked above. Their work keeps its own licence,
and being listed here does not mean they endorse Paddock.

## License

Apache License 2.0 ([LICENSE](LICENSE)). Copyright 2026 Renesas Electronics Corporation.

A few files hold material from other projects under their own licences.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists them, with the licences of the
datasets behind the results.
