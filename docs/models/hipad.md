# HiP-AD

<!-- summary: written by `python -m tools.doc_summaries` from model.yaml, benchmark.yaml and repos.yaml -->

| | |
|---|---|
| Upstream | [nullmax-vision/HiP-AD](https://github.com/nullmax-vision/HiP-AD) at `9610ed8` |
| Adapter | [`adapters/models/hipad/`](../../src/paddock/adapters/models/hipad/) |
| Environment | conda, Python 3.9 |
| Cameras | `CAM_HIPAD_FRONT`, `CAM_HIPAD_FRONT_LEFT`, `CAM_HIPAD_FRONT_RIGHT`, `CAM_HIPAD_BACK`, `CAM_HIPAD_BACK_LEFT`, `CAM_HIPAD_BACK_RIGHT`, `CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK`, `CAM_BACK_LEFT`, `CAM_BACK_RIGHT` |
| Plan | waypoints, 0.5 s apart, 3 s ahead |
| Paddock can run it on | [bench2drive](../benchmarks/bench2drive.md), [hugsim](../benchmarks/hugsim.md), [neuroncap](../benchmarks/neuroncap.md), [alpasim](../benchmarks/alpasim.md), [nuscenes](../benchmarks/nuscenes.md), [kitscenes](../benchmarks/kitscenes.md), [comma2k19](../benchmarks/comma2k19.md), [navsim](../benchmarks/navsim.md), [navsim_v1](../benchmarks/navsim_v1.md), [navhard](../benchmarks/navhard.md), [nuplan](../benchmarks/nuplan.md) |

<!-- /summary -->

## What it is

HiP-AD ("Hierarchical and Multi-Granularity Planning with Deformable Attention for Autonomous Driving in
a Single Decoder", Tang et al., Nullmax, ICCV 2025; [arXiv 2503.08612](https://arxiv.org/abs/2503.08612))
is an end-to-end planner in the Sparse4D family. Six cameras (ResNet-50 and an FPN, at 640x352) feed one
decoder that updates agent, map and planning queries together, and the planning queries read image
features around their own waypoints (planning deformable attention) instead of attending over every
view. It plans several kinds of trajectory at once, six points each: by time at 5 Hz and at 2 Hz, by
distance every 2 m and every 5 m, and by time again with the mode matched to the car's speed.

The one released checkpoint is trained on Bench2Drive's Base set, in CARLA. Every other benchmark here is
real camera footage it has never seen.

## Code and weights

- **Code:** [nullmax-vision/HiP-AD](https://github.com/nullmax-vision/HiP-AD) (Apache-2.0), pinned in
  `repos.yaml`, unpatched.
- **Weights:** `hipad_stage2.pth` from the repo's GitHub release `weighs` (the README's Bench2Drive table,
  config `hipad_b2d_stage2.py`), into `{weights}/HiP-AD/`:

  ```bash
  curl -L -o hipad_stage2.pth \
    https://github.com/nullmax-vision/HiP-AD/releases/download/weighs/hipad_stage2.pth
  # sha256 7711b693293533463732d8a3efa8d5148d203344aad727a4661cb84263613956 (1,173,535,966 bytes)
  ```

- **Environment:** UniAD and VAD's (torch 2.7.1+cu128, mmcv-full 1.7.2, mmdet 2.28.2, built for the GPU;
  `uniad/setup.sh`), plus two things of HiP-AD's own, which `setup.sh` adds:
  - `flash-attn` 2.8.3, the prebuilt wheel for torch 2.7 / CUDA 12 / Python 3.9. The config's
    attention layers are `MultiheadFlashAttention`, so it is not optional. It runs on Blackwell (sm_120).
  - HiP-AD's deformable aggregation op (`projects/mmdet3d_plugin/ops`), compiled in place for the GPU
    (`TORCH_CUDA_ARCH_LIST`; 12.0 here). About a minute.

  The README's own pins (torch 1.13 + CUDA 11.7, mmcv-full 1.7.1) have no kernels for recent GPUs.
  `setup.sh` has not run end to end: the env the checks below ran in was a copy of an existing UniAD/VAD
  env, with the script's own steps run by hand in its order.

## How paddock drives it

HiP-AD's own CARLA agent (`bench2drive/leaderboard/team_code/hipad_b2d_agent.py`) is the reference for
every input. `policy.py` builds the model as it does (the config's `inference_only_pipeline` without its
file loader, fp16, the plugin imported from `plugin_dir`) and feeds it what it feeds:

- **Cameras:** the six in the agent's order, each JPEG-encoded at quality 20 and decoded again (as the
  agent does, to match the compressed training frames), BGR, at 1600x900. A source at another size is
  resized to it first, intrinsics with it.
- **The lidar frame:** Bench2Drive's LIDAR_TOP (x right, y forward; 0.39 m behind the ego origin, 1.84 m
  up), whatever lidar a source sends: the model trained in that mount only. The plan comes back in it and
  is moved to the ego origin (`bev_planners.lidar_plan_to_ego`).
- **The command:** one of Bench2Drive's six road options. Paddock's Bench2Drive client sends a lane change
  as STRAIGHT; a lane change within 4 m along the route (`nav_lane_change`) is read as the change.
- **The target point:** the next point of the route, chosen as the agent's route planner chooses it
  (`RoutePlanner(4.0, 50.0)`, replayed by `inputs.RouteTracker` on the route paddock sends each tick).
- **Time and pose:** seconds from the episode's start and the lidar's pose, for the temporal memory.

### What is paddock's, not HiP-AD's

- **On Bench2Drive, nothing: it drives as its own agent.** Where its own six cameras arrive (paddock's
  Bench2Drive alone renders them), the node runs the agent's way: the model every CARLA tick (20 Hz,
  `bench2drive.yaml`), with ten temporal memories each stepped every 0.5 s (`with_close_loop`), and the
  agent's own PID controller (`team_code/pid_controller.py`, loaded from the checkout, with the agent's
  gains) on the agent's own two plans: speed from `plan_speed_5hz`, steering from `plan_spat_2m`, points
  every 2 m along the road. The node sends that control and paddock's client applies it as it is. Driven
  instead through paddock's controller on the 2 Hz plan, HiP-AD scored 62.8 on 20 random routes where its
  own agent, run unchanged, scored 81.9 (5 Dec 2026): paddock's controller steers from the plan by time,
  whose points bunch up in front of a slow car.
- **The rate elsewhere.** On every other closed-loop benchmark, paddock runs HiP-AD's open-loop mode, one
  memory stepped every 0.5 s (`planning_hz: 2`, the plan held between steps), as for UniAD and VAD. Each
  memory sees the same 0.5 s steps either way; the plan is replaced every 0.5 s instead of every 0.05 s.
- **The plan elsewhere.** `plan_speed_2hz`, six points 0.5 s apart (3 s), the 2 Hz twin of the
  `plan_speed_5hz` (1.2 s) that the agent's PID controller follows. Each closed-loop benchmark but
  Bench2Drive drives it with its own controller, not the agent's.
- **The target point without a route.** Only Bench2Drive and AlpaSim send a route. Everywhere else the
  target point comes from the command: 20 m ahead, turned 45 degrees towards a LEFT or RIGHT, or 3.5 m to
  the side for a lane change (`inputs.command_target_point`). HiP-AD never trained with such a point.
- **The cameras on Bench2Drive are HiP-AD's own, not paddock's six.** Paddock's six cameras follow
  nuScenes' rig, which UniAD and VAD trained on. HiP-AD trained on Bench2Drive's data, recorded through
  Bench2Drive's own rig: the same six views, at 1600x900, 1.6 m up and mounted elsewhere. So paddock's
  Bench2Drive renders HiP-AD that rig, as `CAM_HIPAD_FRONT` and the other five (`bench2drive/rig.py`), the
  way it renders SimLingo its own camera and openpilot its own pair; no other model sees them, and a run
  with them ranks. `inputs.own_rig` puts them in HiP-AD's six slots. Every other source has only
  paddock's six names, which HiP-AD also declares, and drives through those as before. Bench2Drive draws
  only its own six: it allows at most 8 cameras per agent, so the client leaves out paddock's six where
  HiP-AD's own six are declared (`agent._own_first`).

## Benchmarks

`model.yaml` lists every benchmark that sends the six surround cameras, as for VAD. NAVSIM v1 and v2 and
navhard score 4 s, so they need the plan continued past its 3 s (`HIPAD_HORIZON_S = "4.0"` in a
`[models.hipad.benchmarks.<bench>.env]` pairing); its score note goes in with the first NAVSIM results.
comma2k19 sends one camera; the other five are black. AlpaSim re-renders its cameras as nuScenes' rig
(`alpasim.yaml`, VAD's profile) and sends its route.

## Results

### Bench2Drive

All 220 routes (`bench2drive/hipad/pooled220-86aa45e768a29a64-cd79d0`), `valid: true`: **driving score 83.91**,
route completion 95.09%, infraction penalty 0.880, first in the column (VisionPilot, next on main, 46.10).
Driven as its own agent drives it (*What is paddock's, not HiP-AD's*): every 20 Hz tick, its own six cameras,
its closed-loop memory and its own PID controller. 195 routes are completed and 141 of them with no
infraction but minimum speed (counted from each route's `results.json`, not by Bench2Drive's own scripts);
13 end at the 4000-tick cap, 10 blocked and 2 off route. Of the 16.1 points it loses, 6.8 are completed
routes with a collision (33 routes, 23 of them with a vehicle). Its paper has it at 86.77. Before this
change, through paddock's controller on the 2 Hz plan in open-loop mode, two full runs scored 64.58 (paddock's
six cameras) and 60.81 (its own six); neither was kept. The pool of one `paddock run`
(`20261205T034303-e7ef06`), resumed until every route scored; see
[bench2drive.md](../benchmarks/bench2drive.md#bench2drive--220-routes).

### HUGSIM

All 420 scenarios (`hugsim/hipad/20261126T184259-a386b3`), `valid: true`: **HD-Score 0.145** (PDMS 0.220, route
completion 34.0%), tenth of twelve, ahead of openpilot and AutoE2E. It hits a vehicle in 56.4% of scenarios
and completes 13.6%. Asked every other 4 Hz step (its 2 Hz), it sends its 3 s plan as 6 waypoints. Driven with
HUGSIM patch 0004 (#238); six scenarios that ran out of GPU memory on the first pass were driven again with
`--resume`. The target point comes from the command.

### neuroNCAP

The full official set, 20 scenario-scene pairs x 10 seeded runs (`neuroncap/hipad/20261128T150508-58b370`),
`valid: true`: **NCAP score 1.18** of 5, collisions in 91% of runs; between VisionPilot (1.49) and VAD (0.82).
Stationary 1.19, frontal 0.76, side 1.59. Six surround cameras; stepped every 0.5 s, with the 0.1 s calls in
between answered from the held plan. The target point comes from the command.

### AlpaSim

All 30 scenes (`alpasim/hipad/20261129T112414-6dce72`), `valid: true`: **`scene_score` 0.328** (progress 0.477),
0.159 below the constant-velocity floor (0.488) and between VAD (0.346) and UniAD (0.284). It has an at-fault
collision in 9 of 30 scenes and leaves the road in 6. It is driven by VAD's AlpaSim profile flag for flag: six
cameras re-rendered as nuScenes' rig, asked every 0.5 s (its 2 Hz). Unlike UniAD and VAD, it takes its target
point from the route AlpaSim sends, not a command derived from it.

### nuScenes

All 5,119 keyframes (`nuscenes/hipad/20261125T174612-255a76`), `valid: true`: **cumulative L2 3.108 m**,
L2 2.219 / 5.426 / 8.484 m at 1 / 2 / 3 s, collisions 5.46%. Last of the eleven models. Mostly speed: at 3 s, on the
keyframes where the car moved over 1 m, 7.22 m of error along the path and 1.34 m across it, and it plans 14.0 m in 3 s where the car moved under 5 m
(correlation 0.50 with the distance driven). Two keyframes failed once and were scored on `--resume`. The
target point comes from each keyframe's command, nuScenes sending no route.

### KITScenes

All 223 keyframes (`kitscenes/hipad/20261125T174440-e12ba8`), `valid: true`: **ADE 5.345 m**, FDE at 3 s
10.314 m; 5.20 m of error along the path and 0.66 m across it. Last of the eleven models, far behind the
constant-velocity floor (1.381). It steers well and misjudges speed: it plans about 16-20 m in 3 s whatever
the car is doing (correlation 0.18 with the distance driven). It reads no speed, and judges it from cameras
and its memory of earlier frames, trained in CARLA. That memory is fed as HiP-AD's own agent feeds it (see
*Verification*), and the command's stand-in target point does not set the speed: 10 m, 20 m or 40 m ahead,
the planned 3 s distance moved by under 1 m on 20 keyframes.

### comma2k19

All 10,165 keyframes (`comma2k19/hipad/20261125T174735-904013`), `valid: true`: **ADE@3s 26.725 m**, FDE@3s
47.939 m. Tenth of eleven, ahead of METEOR only. A reach failure: its plans cover 20.9 m on average where the
car drove 65.9 m on the highway, so 26.58 m of the error is along the path and 0.68 m across it; at matched
arc length its lateral error is 0.185 m. The road camera is CAM_FRONT and its five other slots are black; the
target point comes from the command. Four keyframes failed once and were scored on `--resume`.

### NAVSIM v1

All 12,146 navtest scenarios (`navsim_v1/hipad/20261126T140948-20ddbe`), `valid: true`: **PDMS 0.415**.
Ahead of METEOR (0.366) and the constant-velocity floor (0.207) only. Comfort (0.690) and ego progress
(0.437) are its weakest terms. Its plan is continued from 3 s to the 4 s scored (`HIPAD_HORIZON_S = 4.0`,
ranked with a note), and its target point comes from the command.

### NAVSIM v2

All 12,146 navtest scenarios (`navsim/hipad/20261127T154553-b8768d`), `valid: true`: **EPDMS 0.359**.
Between VAD (0.452) and METEOR (0.303). Comfort (extended 0.107, history 0.560) and ego progress (0.425)
are its weakest terms. Its plan is continued from 3 s to the 4 s scored (`HIPAD_HORIZON_S = 4.0`, ranked
with a note), and its target point comes from the command.

### navhard

All 450 stage-one frames (`navhard/hipad/20261125T184400-1fa7d2`), `valid: true`: **EPDMS 0.078**, stage one
0.318, stage two 0.215. Last of the twelve models. Its plan is continued from 3 s to the 4 s scored
(`HIPAD_HORIZON_S = 4.0`, ranked with a note). Its weakest terms are drivable-area compliance (0.593 and
0.566 by stage) and two-frame extended comfort (0.058 and 0.040). The target point comes from the command.

### nuPlan

Not in this pull request.

## Verification

- **Against HiP-AD's own agent** (`tests/agent_reference.py`, `make check-hipad`): the agent's code at the
  pinned sha, with CARLA stubbed and switched to one temporal memory (HiP-AD's open-loop mode, which the
  adapter runs), and the adapter, fed the same six frames, 0.5 s apart, of six real 1600x900 cameras on
  Bench2Drive's rig, the adapter through the calibration paddock's Bench2Drive client computes. On every
  frame, every input equal: the camera projections, the image tensor, the command and the timestamp
  exactly, the target point and the pose to 1e-14. On every frame the plan equal to within 2.5 mm, so the
  temporal memory is fed what HiP-AD's own code feeds it. Plans are not bit-equal: fp16 and flash-attention
  are not bit-reproducible, and the memory carries the rounding on (one run differed by up to 4 cm; two
  runs of one model on one KITScenes set by up to 0.17 m). Run 26 Nov 2026. **verified**
  Run again 3 Dec 2026 with the adapter fed the cameras paddock's Bench2Drive now sends it: its own six
  (`CAM_HIPAD_*`, at Bench2Drive's mounts) beside paddock's six at paddock's mounts, on six frames of
  nuScenes' `samples/`. Every input equal again, the projections exactly, so the adapter drove through its
  own six; every plan within 1.4e-3 m. **verified**
  Run again 5 Dec 2026 as paddock's Bench2Drive now drives it: twelve frames one CARLA tick (0.05 s)
  apart, the agent unchanged (ten memories) and the adapter in its agent mode (ten memories, a step every
  tick, the agent's PID). On every frame every input equal as before; all three plans (`plan_speed_2hz`,
  `plan_speed_5hz`, `plan_spat_2m`) within 1.1e-3 m; steer within 1e-5, throttle within 7e-4, brake
  exactly. **verified**
- **Paddock's own env** (`tests/test_policy.py`, in `make check`): the command and lane-change mapping,
  the route planner's choice of target point, the stand-in target points, the axes, the image pipeline's
  numbers, and the policy contract on a stub model.
- **Each benchmark:** `paddock run --dry-run` (the pre-run checks) passes for every benchmark in
  `model.yaml` except NAVSIM v2, whose metric cache this site's account could not read at the time (read
  access came later, and the full NAVSIM v2 run above was made), and nuPlan, whose `mini` split is not on
  this site. nuScenes and KITScenes were driven end to end on 5 samples each.
