# SimLingo

<!-- summary: written by `python -m tools.doc_summaries` from model.yaml, benchmark.yaml and repos.yaml -->

| | |
|---|---|
| Upstream | [RenzKa/simlingo](https://github.com/RenzKa/simlingo) at `743b243` |
| Adapter | [`adapters/models/simlingo/`](../../src/paddock/adapters/models/simlingo/) |
| Environment | uv, Python 3.10 |
| Cameras | `CAM_SIMLINGO`, `CAM_FRONT` |
| Plan | waypoints, 0.25 s apart, 2.5 s ahead |
| Paddock can run it on | [bench2drive](../benchmarks/bench2drive.md), [kitscenes](../benchmarks/kitscenes.md), [nuscenes](../benchmarks/nuscenes.md), [comma2k19](../benchmarks/comma2k19.md), [navsim](../benchmarks/navsim.md), [navsim_v1](../benchmarks/navsim_v1.md), [navhard](../benchmarks/navhard.md), [hugsim](../benchmarks/hugsim.md), [neuroncap](../benchmarks/neuroncap.md), [alpasim](../benchmarks/alpasim.md), [nuplan](../benchmarks/nuplan.md) |

<!-- /summary -->

## What it is

SimLingo (Renz et al., CVPR 2025, University of Tuebingen with Wayve;
[paper](https://arxiv.org/abs/2503.09594)) is a vision-language-action model for driving:
InternVL2-1B (InternViT-300M and Qwen2-0.5B, fine-tuned with LoRA) reads one wide front camera,
the car's speed and the route, writes a short commentary on what to do, and then decodes ten
positions 0.25 s apart (2.5 s) and a twenty-point path. It is trained only in CARLA, on its own
dataset driven by the PDM-Lite expert in every town, Bench2Drive's included. On the Bench2Drive
leaderboard its authors' repository keeps (version 0.0.4) it scores 86.55, the highest
camera-only result there.

Code: `simlingo` in `repos.yaml` (RenzKa/simlingo at `743b243`). Weights:
`RenzKa/simlingo` at `26c7c89` (the epoch-13 checkpoint and its training config) and the base
model `OpenGVLab/InternVL2-1B` at `0d75ccd`, linked as `{weights}/SimLingo` and
`{weights}/InternVL2-1B`. Adapter: `src/paddock/adapters/models/simlingo/`.

```bash
paddock setup --model simlingo
paddock verify --model simlingo
paddock run --model simlingo --bench kitscenes --limit 5
```

## How paddock drives it

The adapter follows SimLingo's own CARLA agent (`team_code/agent_simlingo.py`) step for step and
imports its code rather than copying it: the model is built from the checkpoint's training config
in bfloat16; every frame goes through the agent's JPEG round trip, its bonnet cut (the bottom
4.8/16 of the image) and InternVL2's two 448-pixel tiles; the prompt is the agent's
chain-of-thought one, ending "What should the ego do next?". What paddock does differently, and why:

- **Camera.** SimLingo's one camera is 1024x512 at 110 deg, 1.5 m behind the vehicle origin and
  2.0 m up. Paddock's Bench2Drive rig renders it as `CAM_SIMLINGO`, as it renders openpilot's
  two cameras, because paddock's 70 deg `CAM_FRONT` would show it a narrower, magnified view.
  A recorded dataset has no such camera: its `CAM_FRONT` is placed at its true angular scale in
  the middle of a black 1024x512, 110 deg frame (`inputs.to_canvas`), so objects keep the size
  and bearing SimLingo learned and what the camera did not see stays black. The mount is not
  changed.
- **Route.** Where the source sends a route (`route_xy`, closed loop), it is given as the agent's
  two target points, tracked as the agent's RoutePlanner tracks them (`inputs.RouteTracker`).
  Where it does not (recorded datasets), the command is given as the agent's sentence,
  "Command: go left at the next intersection." or "Command: follow the road.", the other route
  form SimLingo was trained on.
- **Plan length.** SimLingo plans 2.5 s. Closed-loop clients need 3 s, so the plan is padded
  with its last position to `SIMLINGO_HORIZON_S` (3.0 s); NAVSIM and navhard score 4 s and set
  4.0. A padded point is a position the model did not predict, held still.
- **Control.** The agent's own steering and speed controllers do not run, nor its stuck detector,
  which pushes the car forward after it has stood still for a while: paddock's client follows the
  plan, as for every model.
- **History.** SimLingo plans from the current frame alone, so frames before the scored one cost
  no forward pass (`observe`).

## Environment and weights

`setup.sh` builds a uv environment from the versions SimLingo's `environment.yaml` pins, with
three changes: torch 2.7.1 with CUDA 12.8 instead of 2.2.0 (2.2.0 has no kernels for Blackwell
GPUs), Python 3.10 instead of 3.8, and opencv-python-headless 4.8 instead of opencv-python 4.2,
which has no build for Python 3.10. It fetches both weight sets into the Hugging Face cache at
`HF_HOME`, checks every file's sha256 and links them into `{weights}`.

## Cost

Measured on an RTX PRO 6000 shared with other jobs: 2.04 GiB of GPU memory at most, 42 s to load,
and 1.3 to 2.3 s per plan, most of it the commentary SimLingo writes before it plans. In CARLA it
is asked on every 20 Hz tick, so Bench2Drive runs at about 0.02x real time.

## Results

### KITScenes

All 223 keyframes (`kitscenes/simlingo/20261118T192528-539c66`), `valid: true`: **ADE 4.233 m**,
FDE at 3 s 7.254 m; 3.712 m of error along the path and 1.290 m across it. Last of the twelve
models, behind the constant-velocity floor (1.381). The camera is CAM_FRONT placed in SimLingo's
110 deg frame; the route is the default `command_source = "straight"`, so every keyframe is told
"Command: follow the road.". Most of the error is speed: SimLingo has only seen CARLA, and its
2.5 s plan is padded to the 3 s scored.

### nuScenes

All 5,119 val keyframes (`nuscenes/simlingo/20261119T044710-ba2294`), `valid: true`: **cumulative L2
2.659 m** (the matrix's column), point L2 1.828 / 4.958 / 6.627 m at 1 / 2 / 3 s, point collision
rate 4.62 %. Last of the twelve models, behind the constant-velocity floor (0.641). The camera is
CAM_FRONT placed in SimLingo's 110 deg frame; each keyframe's command (left, right or straight)
reaches it as its command sentence. The error grows with the horizon, so it is mostly speed:
SimLingo has only seen CARLA, and its 2.5 s plan is padded to the 3 s scored.

### comma2k19

All 10,165 keyframes (`comma2k19/simlingo/20261119T140738-46b00e`), `valid: true`: **ADE@3s 19.320 m**
(median 21.478), eleventh of twelve, ahead of METEOR only. Its plans are far too short for highway
speed: 29.2 m on average against 65.9 m driven, so nearly all the error is along the path
(across it, 1.310 m). The road camera is placed in SimLingo's 110 deg frame; its 2.5 s plan is
padded to the 3 s scored.

### navhard

All 450 stage-one frames (`navhard/simlingo/20261118T193738-0d9b9a`), `valid: true`, the same frames as the
other eleven rows: **EPDMS 0.128** (stage one 0.406, stage two 0.300), seventh of twelve, above the
constant-velocity floor (0.115). Its plan is padded from 2.5 s to the 4 s scored
(`SIMLINGO_HORIZON_S = 4.0`); collisions and traffic lights are good (no at-fault collision 0.929
in stage one, traffic lights 0.998), comfort is not (two-frame extended comfort 0.027, the lowest of the
twelve, and history comfort 0.249), which is what a plan that stops at 2.5 s scores as.

### NAVSIM v1

All 12,146 navtest scenes (`navsim_v1/simlingo/20261119T164227-0ba221`), `valid: true`: **PDMS 0.558**,
sixth of twelve, well above the constant-velocity floor (0.207). Its own run, not a replay of NAVSIM
v2 plans as other rows are: it has no NAVSIM v2 run. Its plan is padded from 2.5 s to the 4 s scored
(`SIMLINGO_HORIZON_S = 4.0`). Collisions and drivable area hold up (0.899, 0.833); comfort (0.439)
and ego progress (0.507) are its weakest terms, as a plan that stops at 2.5 s scores.

### HUGSIM

All 420 scenarios (`hugsim/simlingo/20261124T041719-645041`), `valid: true`: **HD-Score 0.120**
(PDMS 0.209, route completion 36.1%), ninth of twelve, ahead of VAD, openpilot and AutoE2E. It
drives further than METEOR or VisionPilot but hits a vehicle in 59.8% of episodes, the most of any
model, and its comfort (0.127) is second lowest. Asked every 4 Hz step; its 2.5 s plan is padded to
the 3 s sent. One scenario needed a simulator fix (`patches/HUGSIM/0004`); see
[hugsim.md](../benchmarks/hugsim.md).

### NAVSIM v2

All 12,146 navtest scenarios (`navsim/simlingo/20261127T151159-59cab1`), `valid: true`: **EPDMS 0.471**, between
UniAD (0.478) and VAD (0.428). Its 2.5 s plan is padded with its last position to the 4 s scored
(`SIMLINGO_HORIZON_S = 4.0`, ranked with a note). Comfort is its weakest term (history comfort 0.346, extended
comfort 0.041), then ego progress (0.504).

### neuroNCAP

The full official set, 20 scenario-scene pairs x 10 seeded runs (`neuroncap/simlingo/20261127T150658-2d979d`),
`valid: true`: **NCAP score 1.91** of 5, collisions in 68% of runs; between UniAD (2.21) and VisionPilot
(1.49). Stationary 2.72, frontal 1.18, side 1.00. CAM_FRONT is placed in SimLingo's 110 deg frame; its 2.5 s
plan is padded to the 3 s sent, on every 0.1 s step.

### AlpaSim

The 30 scenes every ranked row uses (`alpasim/simlingo/20261125T092602-ca014b`), `valid: true`:
**`scene_score` 0.597**, +0.109 against the constant-velocity floor (0.488); between VisionPilot
(0.629) and Qwen-Drive (0.535). 0.800 on the first ten scenes, 0.495 on the twenty extra. 14 of 30
scenes score 1.0; 9 go off-road and 2 end in an at-fault collision, each scored 0. Its camera is
re-rendered as its CARLA agent's 110 deg pinhole, it is asked every 0.1 s with AlpaSim's route as
its two target points, and its 2.5 s plan is padded to the 3 s the bridge drives.

### Bench2Drive

All 220 routes (`bench2drive/simlingo/pooled220-86aa45e768a29a64-cfd28f`), `valid: true`: **driving score 81.35**,
route completion 96.72%, infraction penalty 0.842, second of the thirteen rows, behind HiP-AD's 83.91
(VisionPilot, third, 46.10). Asked on every 20 Hz tick on its own camera, its 2.5 s plan
padded to the 3 s the controller reads. 205 routes are completed and 125 of them with no infraction but
minimum speed (counted from each route's `results.json`, not by Bench2Drive's own scripts). Most of what it
loses, 13.2 of its 18.6 points, is completed routes with a collision (64 routes, 49 of them with a
vehicle); 7 routes end blocked, 7 at the 4000-tick cap and 1 off route. Its authors' leaderboard has it
at 86.55; paddock's client follows its timed plan with Bench2Drive's controller, not the agent's own
steering, speed control and stuck detector (*How paddock drives it*), and how much of the 5.2 points
that accounts for was not measured. The pool of one `paddock run` (`20261121T161119-f93063`), resumed until every route scored; see
[bench2drive.md](../benchmarks/bench2drive.md#bench2drive--220-routes).
