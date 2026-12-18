# WOD-E2E (Waymo long tail)

<!-- summary: written by `python -m tools.doc_summaries` from model.yaml, benchmark.yaml and repos.yaml -->

| | |
|---|---|
| Loop | open loop |
| Dataset | `wod_e2e` |
| Primary metric | `ade` |
| Adapter | [`adapters/benchmarks/wod_e2e/`](../../src/paddock/adapters/benchmarks/wod_e2e/) |
| Models paddock can run on it | [drivejepa](../models/drivejepa.md) |

<!-- /summary -->

The Waymo Open Dataset for End-to-End Driving
([WOD-E2E, arXiv 2510.26125](https://arxiv.org/abs/2510.26125)) is 4,021
driving segments chosen because they are rare and hard: construction zones,
debris on the road, cut-ins, cyclists, pedestrians, special vehicles. Each
segment has eight cameras at 10 Hz.

It is scored open loop. Human raters drew up to three paths the car could take
from one frame of each segment, and gave each a score from 0 to 10. A model's
plan is scored by the **Rater Feedback Score (RFS)**: roughly, the score of the
rater path it matches, with a penalty when it strays outside a "trust region"
around that path at 3 s and 5 s. Leaving every trust region still scores at
least 4. This is the number WOD-E2E ranks models by; higher is better.

Only the validation split's labels are public, so that is what Paddock scores:
**477 frames**, one per segment (`sample_list.csv`).

## What a run reports

| Metric | What it is |
|---|---|
| `rfs` | The Rater Feedback Score, 0 to 10, higher is better. Waymo's own code. |
| `rfs_in_trust_region` | 1 if the plan stayed inside a rater path's trust region at 3 s and at 5 s. |
| `ade`, `fde@1s..3s` | Distance from the path the car actually drove, metres, every 0.5 s to 3 s. |
| `longitudinal_mae`, `lateral_mae` | `ade` split into along the path and across it. |
| `extrapolated_seconds` | How much of the 5 s the RFS needs lies past the end of the plan (see below). |

`ade` is the primary metric only because Paddock's conformance check needs one
where the recorded future scores ~0 against itself. Read `rfs` first.

`by_group` splits every metric by Waymo's scenario type
(`val_sequence_name_to_scenario_cluster.json`): Intersections 116, Foreign
Object Debris 78, Cyclist 71, Pedestrian 52, Multi-Lane Maneuvers 42,
Single-Lane Maneuvers 38, Special Vehicles 25, Others 22, Cut-ins 20,
Construction 15. The labels are Waymo's, spelling included.

## The score

`rater_feedback.py` is Waymo's
`src/waymo_open_dataset/metrics/python/rater_feedback_utils.py` at
waymo-open-dataset `99a4cb3`, copied because importing it pulls in TensorFlow.
Only formatting and type-hint spelling changed. `tests/test_rater_feedback.py` runs Waymo's own test
cases against the copy. It is called exactly as Waymo's tutorial calls it: one
plan, probability 1, the frame's rater paths and scores, and the speed at the
scored frame.

### Plans shorter than 5 s

The RFS needs 20 points, one every 0.25 s, out to 5 s. A model's plan is put on
that grid by `plan_on_rfs_grid`: straight lines between the plan's own points
(starting from the car at t = 0), and **past the plan's last point, the last
step's velocity held constant**. Drive-JEPA plans 4 s, so its last second is
filled this way, and every sample records `extrapolated_seconds = 1.0`.

This is a Paddock choice, not Waymo's protocol, which expects a 5 s plan. How
much it can move the score was checked with no model at all, on the 477
frames, by scoring the path the car actually drove:

| Plan | RFS |
|---|---|
| The driven path, 5 s at 4 Hz | 8.18 |
| The driven path, cut to Drive-JEPA's 8 points (4 s, 0.5 s apart), then extended | 8.28 |
| Constant speed, straight ahead | 7.05 |
| Standing still | 5.39 |

Cutting the driven path to 4 s and extending it does not lower its score, so
the extension does not penalise a 4 s planner.

## What the model is given

Each sample is four frames, oldest first: the rated frame and the frames 0.5,
1.0 and 1.5 s before it.

- **Cameras.** Six of the eight, under Paddock's camera names: FRONT, FRONT_LEFT,
  FRONT_RIGHT, REAR (as `CAM_BACK`), REAR_LEFT and REAR_RIGHT. The two side
  cameras have no Paddock name. A model gets the ones it declares; Drive-JEPA
  takes four. The cameras are 972 pixels wide and about 47 degrees across,
  narrower than most here; the front five are 1079 tall, the rear three about 570.
- **Calibration.** The pinhole part of Waymo's calibration. Its lens distortion
  (k1 about -0.07) is not removed, as on every other open-loop benchmark here.
  Waymo's camera axes (x forward, y left, z up) are converted to the OpenCV axes
  every adapter expects; the conformance check confirms each camera faces where
  its name says (front-left +45 degrees, rear 180).
- **Pose, speed, acceleration.** WOD-E2E frames have no world pose and no time
  stamp. The rated frame instead carries the car's last 4 s (`past_states`, 4 Hz,
  in the rated frame's own axes), and every earlier frame's position is read from
  it. The heading is the direction of the recorded velocity; below 0.5 m/s it
  takes the next later heading. Speed and acceleration are the recorded ones.
- **Route command.** Waymo gives the rated frame an intent: go straight, left or
  right. It is part of the challenge's input, not taken from the future being
  scored. The rated frame carries it; the history frames carry "straight", as on
  KITScenes.

### Drive-JEPA's view of a Waymo camera

Drive-JEPA crops and rescales every camera onto the 64-degree camera it was
trained on (`DRIVEJEPA_IMAGE_GEOMETRY = openscene`). A Waymo camera is narrower,
so after this the picture sits in the middle of the frame with black bands on
either side, at the right scale. That is the model's own setting on every
benchmark; it is a difference between this data and its training data, not an
error in the input.

## Setup

1. Accept the Waymo Open Dataset licence (non-commercial) at
   [waymo.com/open](https://waymo.com/open) with a Google account, then
   `gcloud auth login` with that account. Paddock reads the bucket with that
   login (`gcloud auth print-access-token`, or `GOOGLE_OAUTH_ACCESS_TOKEN`).
2. Set `[datasets.wod_e2e] path` in `paddock.toml` (step 5) and download the 93
   validation files and the scenario-type file (226 GB) into its `records/`:

   ```bash
   paddock data fetch wod_e2e --dry-run          # checks all 94 files' sizes and md5s, downloads nothing
   paddock data fetch wod_e2e --accept-terms
   ```

   Each file is pinned in `datasets.yaml` by its size and its Cloud Storage
   ETag, which is its md5, and checked after download.

3. Compile the protos, in any environment with `protobuf` and `grpcio-tools`
   (TensorFlow is not needed):

   ```bash
   git clone https://github.com/waymo-research/waymo-open-dataset <wod> && git -C <wod> checkout 99a4cb3
   cd <wod>/src && python -m grpc_tools.protoc -I. --python_out=<pb> \
       $(find waymo_open_dataset -name "*.proto" | grep -v test)
   cd <paddock>/tools/benchmarks/wod_e2e && python -m grpc_tools.protoc -I. --python_out=<pb> wod_slim.proto
   ```

4. Index the files, then extract the 477 rated frames (about 4 GB):

   ```bash
   python tools/benchmarks/wod_e2e/prepare.py index   --pb <pb> --records <root>/records --index <index>
   python tools/benchmarks/wod_e2e/prepare.py extract --pb <pb> --records <root>/records --index <index> \
       --clusters <root>/records/val_sequence_name_to_scenario_cluster.json --out <root>
   ```

   The index step is needed because one segment's frames are spread over all 93
   files. It reads every byte, so it is bound by the disk (about 35 s a file).

5. In `paddock.toml`:

   ```toml
   [datasets.wod_e2e]
   path = "<root>"
   ```

`paddock run --bench wod_e2e --dry-run` should then report 477 samples available.

## Results

Drive-JEPA, all 477 frames, run `20261218T142539-480e3e` (valid), against two
plans that need no model: straight ahead at the current speed, and the path the
car actually drove. RFS is 0 to 10, higher is better; ADE is metres to 3 s.

| Plan | RFS | In trust region | ADE | Along path | Across path |
|---|---|---|---|---|---|
| The driven path (5 s) | 8.18 | | 0 | | |
| Straight ahead at current speed | 7.05 | | 1.83 | | |
| **Drive-JEPA** | **6.57** | 43% | 2.99 | 2.93 | 0.27 |
| Standing still | 5.39 | | | | |

Drive-JEPA scores below the constant-speed plan: it is better on 158 frames,
worse on 209, the same on 110. Nearly all of its error is along the path (2.93 m
of the 2.99 m ADE), so it holds the lane and gets the speed wrong. It is trained
only on NAVSIM, so this is a model seeing new data, not a tuned result.

By scenario type:

| Type | Frames | Drive-JEPA RFS | Constant speed RFS |
|---|---|---|---|
| Intersections | 116 | 6.54 | 7.12 |
| Foreign Object Debris | 78 | 6.64 | 6.96 |
| Cyclist | 71 | 6.49 | 6.77 |
| Pedestrian | 51 | 6.97 | 7.28 |
| Multi-Lane Maneuvers | 42 | 6.40 | 6.85 |
| Single-Lane Maneuvers | 38 | 6.43 | 7.08 |
| Special Vehicles | 25 | 5.52 | 6.66 |
| Others | 21 | 5.93 | 6.93 |
| Cut-ins | 20 | 7.54 | 8.46 |
| Construction | 15 | 7.65 | 7.01 |

Two of the 479 segments are not scored, so a type here can count one fewer than
in Waymo's scenario file (Pedestrian 51 of 52, Others 21 of 22).
