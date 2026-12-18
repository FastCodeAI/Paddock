"""WOD-E2E long-tail open-loop benchmark: Waymo's Rater Feedback Score, plus ADE/FDE.

The Waymo Open Dataset for End-to-End Driving (arXiv 2510.26125) is 4,021
long-tail segments -- construction, debris, cut-ins, cyclists and the like --
with eight cameras at 10 Hz. Its validation split is the only one whose labels
are public: 479 segments, of which 478 have one frame scored by human raters.
Each scored frame carries three rater paths, 5 s at 4 Hz, each with a score
from 0 to 10. A plan is scored against them with the official Rater Feedback
Score (`rater_feedback.py`, vendored from Waymo): the best-matching rater path's
score, decayed outside a speed-scaled trust region at 3 s and 5 s, floored at 4.

**The samples** are the 477 scored frames listed in `sample_list.csv` -- the one
segment left out has no frame 1.5 s before its scored one. The list is the
benchmark: a run over another set is not comparable.

**Data on disk.** The release is 93 tfrecords of protos that pack every frame
of a segment across all 93 files, with the JPEGs inside. Paddock sends image
paths, never pixels, so `tools/benchmarks/wod_e2e/` extracts what the samples
need into the dataset root once (about 4 GB from 226 GB):

    <root>/<segment>/meta.json                  calibration, past, future, rater paths
    <root>/<segment>/<frame>/<CAMERA>.jpg       the scored frame and 0.5, 1.0, 1.5 s before

**History.** Each sample is those four frames, oldest first. WOD-E2E frames
carry no world pose and no timestamp, so each frame's pose is read from the
scored frame's `past_states` (4 Hz, in the scored frame's ego frame): position
directly, heading from the velocity's direction (`_headings`). Speed and
acceleration are the recorded ones, projected on that heading.

**Cameras.** Six of the eight go out under the protocol's names (`CAMERAS`); the
two side cameras have no protocol slot. Intrinsics are the pinhole part of
Waymo's calibration; its lens distortion (k1 about -0.07) is not applied, as no
other open-loop benchmark here undistorts. Waymo's camera frame is x forward,
y left, z up; `camera2ego` is converted to the OpenCV optical frame every
adapter here expects.

**Route command.** WOD-E2E gives every frame an intent (go straight / left /
right), part of the challenge's own input, not drawn from the scored future.
The scored frame carries it; history frames carry STRAIGHT, as on KITScenes.

**Scoring.** The Rater Feedback Score wants 20 points, 0.25 s apart, to 5 s.
A plan on another grid is put on it by `plan_on_rfs_grid`: linear between the
plan's own points (and the ego at t = 0), and **past the plan's last point by
constant velocity** -- Drive-JEPA plans 4 s, so its last second is extended.
That is a Paddock choice, recorded per sample as `extrapolated_seconds` and in
`run_config()`. ADE/FDE are on the plan's own points every 0.5 s to 3 s, against
the logged future, as on KITScenes and nuScenes, and ADE is the primary metric
because conformance requires the logged future scored against itself to give
~0, which a rater score does not. `rfs` is the number WOD-E2E ranks by.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Container, Iterator
from pathlib import Path

import numpy as np

from paddock.adapters.benchmarks.wod_e2e import rater_feedback
from paddock.benchmark import OpenLoopBenchmark, Sample
from paddock.metrics import pdm
from paddock.metrics import trajectory as M
from paddock.policy.protocol import (
    CANBUS_ACCEL,
    CANBUS_VELOCITY,
    Command,
    Observation,
    Trajectory,
    grid_stride,
)

SRC_HZ = 10.0
#: Frames before the scored one that each sample carries, at SRC_HZ: 1.5, 1.0, 0.5 s.
HISTORY_OFFSETS = (15, 10, 5, 0)
#: `past_states` / `future_states` / rater paths are 4 Hz.
STATE_DT = 0.25
INTERVAL_S = 0.5
EVAL_HORIZON_S = 3.0
RFS_HORIZON_S = 5.0
RFS_HZ = 4

#: Waymo camera -> protocol camera. SIDE_LEFT / SIDE_RIGHT have no protocol slot.
CAMERAS = {
    "FRONT": "CAM_FRONT",
    "FRONT_LEFT": "CAM_FRONT_LEFT",
    "FRONT_RIGHT": "CAM_FRONT_RIGHT",
    "REAR": "CAM_BACK",
    "REAR_LEFT": "CAM_BACK_LEFT",
    "REAR_RIGHT": "CAM_BACK_RIGHT",
}

#: Waymo's EgoIntent enum (end_to_end_driving_data.proto) -> the protocol's command.
INTENTS = {0: Command.STRAIGHT, 1: Command.STRAIGHT, 2: Command.LEFT, 3: Command.RIGHT}

#: OpenCV optical axes (x right, y down, z forward) in Waymo's camera frame
#: (x forward, y left, z up): column i is optical axis i.
OPTICAL_TO_WAYMO_CAMERA = np.array(
    [[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
)

#: Below this speed a velocity's direction is noise; the heading is taken from
#: the next later state that has one.
HEADING_MIN_SPEED = 0.5

SAMPLE_LIST = Path(__file__).with_name("sample_list.csv")


def read_sample_list(path: Path = SAMPLE_LIST) -> list[dict]:
    with path.open(newline="") as fh:
        return [
            {
                "segment": row["segment"],
                "scored_frame": int(row["scored_frame"]),
                "scenario_cluster": row["scenario_cluster"],
            }
            for row in csv.DictReader(fh)
        ]


def plan_on_grid(prediction: Trajectory) -> np.ndarray:
    """The plan's own points at 0.5, 1.0, ... s, (N, 2). Nothing is interpolated."""
    stride = grid_stride(prediction.dt, INTERVAL_S)
    if stride is None:
        raise ValueError(f"a plan {prediction.dt:g} s apart has no points on the {INTERVAL_S:g} s grid")
    return prediction.xy[stride - 1 :: stride]


def plan_on_rfs_grid(xy: np.ndarray, dt: float) -> tuple[np.ndarray, float]:
    """The plan at 0.25, 0.5, ... 5.0 s, and how many of those seconds lie past its end.

    Linear between the plan's points, with the ego (0, 0) at t = 0; past the
    last point, constant velocity from the last step. See the module docstring.
    """
    xy = np.asarray(xy, dtype=np.float64)[:, :2]
    t = np.concatenate([[0.0], dt * np.arange(1, len(xy) + 1)])
    pts = np.vstack([np.zeros(2), xy])
    target = STATE_DT * np.arange(1, RFS_HZ * int(RFS_HORIZON_S) + 1)
    out = np.column_stack([np.interp(target, t, pts[:, k]) for k in range(2)])
    beyond = target > t[-1] + 1e-9
    if beyond.any():
        velocity = (pts[-1] - pts[-2]) / (t[-1] - t[-2])
        out[beyond] = pts[-1] + (target[beyond] - t[-1])[:, None] * velocity
    return out, float(max(0.0, RFS_HORIZON_S - t[-1]))


def _headings(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Heading of every past state, from its velocity's direction.

    The last state is the scored frame, heading 0 by definition of its ego
    frame. A state slower than HEADING_MIN_SPEED takes the heading of the next
    later state, so a car waiting at a light keeps the heading it will drive off on.
    """
    yaw = np.zeros(len(vx))
    for j in range(len(vx) - 2, -1, -1):
        if np.hypot(vx[j], vy[j]) >= HEADING_MIN_SPEED:
            yaw[j] = np.arctan2(vy[j], vx[j])
        else:
            yaw[j] = yaw[j + 1]
    return yaw


def _calibration(meta: dict) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    camera2image, camera2ego = {}, {}
    for waymo, camera in CAMERAS.items():
        entry = meta["calibration"][waymo]
        fu, fv, cu, cv = entry["intrinsic"][:4]
        camera2image[camera] = np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]])
        extrinsic = np.asarray(entry["extrinsic"], dtype=np.float64).reshape(4, 4)
        camera2ego[camera] = extrinsic @ OPTICAL_TO_WAYMO_CAMERA
    return camera2image, camera2ego


class WodE2EBenchmark(OpenLoopBenchmark):
    ground_truth_dt = STATE_DT

    # ---- readiness ------------------------------------------------------

    def model_problems(self, model, limit: int | None = None) -> list[str]:
        if grid_stride(model.waypoint_dt, INTERVAL_S) is None:
            return [
                f"{model.name} plans {model.waypoint_dt:g} s apart; WOD-E2E's ADE scores its own points "
                f"every {INTERVAL_S:g} s, so the spacing must divide {INTERVAL_S:g} s"
            ]
        return []

    def preflight(self) -> list[str]:
        dataset = self.dataset
        if dataset is None:
            return [
                "dataset 'wod_e2e' is not configured; add [datasets.wod_e2e] to paddock.toml, "
                "then extract the frames (docs/benchmarks/wod_e2e.md)"
            ]
        root = dataset.resolve()
        if not root.exists():
            return [f"wod_e2e root does not exist: {root}"]
        found, missing = self.coverage()
        if missing:
            return [
                f"{len(missing)} of {len(found) + len(missing)} listed segments are not fully extracted "
                f"under {root}; first few: {', '.join(missing[:5])}. "
                "Run tools/benchmarks/wod_e2e/prepare.py (docs/benchmarks/wod_e2e.md)."
            ]
        return []

    def coverage(self) -> tuple[list[dict], list[str]]:
        """(listed rows this site can serve, segments it cannot): every frame and camera present."""
        root = self.dataset.resolve()
        found, missing = [], []
        for row in read_sample_list():
            scene = root / row["segment"]
            frames = [scene / str(row["scored_frame"] - k) for k in HISTORY_OFFSETS]
            complete = (scene / "meta.json").is_file() and all(
                (f / f"{c}.jpg").is_file() for f in frames for c in CAMERAS
            )
            (found.append(row) if complete else missing.append(row["segment"]))
        return found, missing

    def run_config(self) -> dict:
        return {"rfs_plan_grid": "linear to the plan's end, constant velocity to 5 s"}

    def model_run_config(self, model) -> dict:
        return {"cameras_supplied": [c for c in CAMERAS.values() if c in model.cameras]}

    # ---- samples --------------------------------------------------------

    @staticmethod
    def _sample_id(row: dict) -> str:
        return f"wod_e2e/val/{row['segment']}/{row['scored_frame']}"

    def samples(
        self,
        limit: int | None = None,
        split: str | None = None,
        skip: Container[str] = (),
    ) -> Iterator[Sample]:
        if split and split != "val":
            return
        rows = sorted(read_sample_list(), key=lambda r: r["segment"])
        rows = [r for r in rows if self._sample_id(r) not in skip]
        for row in rows[:limit] if limit else rows:
            yield self._sample(row)

    def _meta(self, segment: str) -> dict:
        return json.loads((self.dataset.resolve() / segment / "meta.json").read_text())

    def _sample(self, row: dict) -> Sample:
        root = self.dataset.resolve()
        meta = self._meta(row["segment"])
        scored = row["scored_frame"]
        if meta["scored_idx"] != scored:
            raise ValueError(
                f"{row['segment']}: meta.json scores frame {meta['scored_idx']}, the sample list {scored}"
            )
        camera2image, camera2ego = _calibration(meta)
        past = {k: np.asarray(v, dtype=np.float64) for k, v in meta["past"].items()}
        yaw = _headings(past["vel_x"], past["vel_y"])
        last = len(past["pos_x"]) - 1
        intent = INTENTS.get(meta["intent"], Command.STRAIGHT)
        observations = []
        for offset in HISTORY_OFFSETS:
            j = last - int(round(offset / SRC_HZ / STATE_DT))
            c, s = np.cos(yaw[j]), np.sin(yaw[j])
            ego2world = np.eye(4)
            ego2world[:2, :2] = [[c, -s], [s, c]]
            ego2world[:2, 3] = past["pos_x"][j], past["pos_y"][j]
            canbus = np.zeros(18)
            canbus[CANBUS_VELOCITY] = past["vel_x"][j] * c + past["vel_y"][j] * s
            canbus[CANBUS_ACCEL] = past["accel_x"][j] * c + past["accel_y"][j] * s
            frame = scored - offset
            observations.append(
                Observation(
                    images={},
                    image_paths={
                        camera: str(root / row["segment"] / str(frame) / f"{waymo}.jpg")
                        for waymo, camera in CAMERAS.items()
                    },
                    ego2world=ego2world,
                    canbus=canbus,
                    timestamp_us=int(round(frame / SRC_HZ * 1e6)),
                    command=intent if offset == 0 else Command.STRAIGHT,
                    camera2image=dict(camera2image),
                    camera2ego=dict(camera2ego),
                    # Waymo's vehicle frame is the ego frame here, as KITScenes' rig frame is there.
                    lidar2ego=np.eye(4),
                )
            )
        future = np.column_stack([meta["future"]["pos_x"], meta["future"]["pos_y"]])
        return Sample(
            sample_id=self._sample_id(row),
            observations=observations,
            ground_truth=future,
            split="val",
            group=row["scenario_cluster"],
            native_id={"segment": row["segment"], "scored_frame": scored},
        )

    # ---- scoring --------------------------------------------------------

    def score(self, sample: Sample, prediction: Trajectory) -> dict[str, float]:
        ground_truth = np.asarray(sample.ground_truth, dtype=np.float64)[:, :2]
        stride = int(round(INTERVAL_S / STATE_DT))
        logged = ground_truth[stride - 1 :: stride]  # the logged future at 0.5, 1.0, ... s
        grid = plan_on_grid(prediction)
        metrics = M.displacement_errors(grid, logged, INTERVAL_S, EVAL_HORIZON_S)
        horizon = int(round(EVAL_HORIZON_S / INTERVAL_S))
        longitudinal, lateral = M.longitudinal_lateral(grid[:horizon], logged[:horizon])
        metrics["longitudinal_mae"] = longitudinal
        metrics["lateral_mae"] = lateral
        metrics.update(pdm.plan_terms(grid[:horizon], logged[:horizon], prediction.xy, prediction.dt))

        # Read here rather than carried on the Sample, so score() stays a function
        # of its arguments and the files it names.
        meta = self._meta(sample.native_id["segment"])
        plan, extrapolated = plan_on_rfs_grid(prediction.xy, prediction.dt)
        raters = [np.column_stack([r["pos_x"], r["pos_y"]]) for r in meta["raters"]]
        labels = np.array([r["score"] for r in meta["raters"]], dtype=np.float64)
        init_speed = np.hypot(meta["past"]["vel_x"][-1], meta["past"]["vel_y"][-1])
        out = rater_feedback.get_rater_feedback_score(
            plan[None, None],
            np.ones((1, 1)),
            [raters],
            [labels],
            np.array([init_speed]),
            frequency=RFS_HZ,
            length_seconds=int(RFS_HORIZON_S),
        )
        metrics["rfs"] = float(out["rater_feedback_score"][0])
        metrics["rfs_in_trust_region"] = float(out["is_fully_within_trust_region"][0, 0])
        metrics["extrapolated_seconds"] = extrapolated
        return metrics


BENCHMARK = WodE2EBenchmark
