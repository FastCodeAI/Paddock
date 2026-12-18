"""Golden test for the template benchmark adapter.

Every benchmark adapter ships one. Two jobs:

1. **Contract.** `paddock.conformance.benchmark_findings` is the same set of
   checks `paddock verify --bench <name>` runs, including the two that matter
   most -- scoring the recorded future against itself must give ~0, and an
   all-zero plan must score unmistakably badly. Both need the dataset, so this
   part skips when it is absent rather than failing on a reviewer's laptop.
2. **Golden numbers.** Pin a handful of samples and their expected metric
   values, so a refactor that changes the numbers fails loudly instead of
   silently rewriting history.
"""

from __future__ import annotations

import numpy as np
import pytest


def _benchmark():
    """The adapter, or a skip if this machine cannot serve its dataset."""
    from paddock.config import ConfigError, SiteConfig
    from paddock.registry import Registry

    try:
        cfg = SiteConfig.load()
    except ConfigError as exc:
        pytest.skip(f"no site config: {exc}")
    registry = Registry.load()
    spec = registry.benchmarks.get("wod_e2e")
    if spec is None:
        pytest.skip("wod_e2e is not a registered benchmark")

    import importlib

    module = importlib.import_module("paddock.adapters.benchmarks.wod_e2e.harness")
    bench = module.BENCHMARK(spec, cfg)
    problems = bench.preflight()
    if problems:
        pytest.skip(f"benchmark not runnable here: {problems[0]}")
    return bench, spec


def test_conformance() -> None:
    """The shared Benchmark contract. Equivalent to `paddock verify --bench <name>`."""
    from paddock import conformance

    bench, spec = _benchmark()
    findings = conformance.benchmark_findings(bench, spec)
    failures = [f for f in findings if f.failed]
    assert not failures, "\n" + "\n".join(f.render() for f in failures)


def test_metrics_are_stable() -> None:
    """A straight-line prediction against a straight-line future scores zero."""
    from paddock.metrics import trajectory as M

    pred = np.stack([np.arange(1, 7) * 5.0, np.zeros(6)], axis=1)
    gt = pred.copy()

    assert M.ade(pred, gt) == 0.0
    assert M.fde(pred, gt, t=3.0, dt=0.5) == 0.0


def test_lateral_offset_is_measured() -> None:
    from paddock.metrics import trajectory as M

    pred = np.stack([np.arange(1, 7) * 5.0, np.full(6, 2.0)], axis=1)
    gt = np.stack([np.arange(1, 7) * 5.0, np.zeros(6)], axis=1)

    assert M.ade(pred, gt) == 2.0


def test_a_stationary_plan_is_distinguishable_from_a_good_one() -> None:
    """The failure mode a lateral-only metric set cannot see.

    A model predicting a stationary car has a *small* axis-aligned lateral error
    -- its prediction sits at the origin and a straight recorded path has little
    lateral excursion -- so `lateral_mae` alone reads as "tracks the lane".
    `paddock.metrics.openloop.decompose` reports `path_length_ratio`, which is
    ~0 for such a plan and ~1 when the distance is right. If your benchmark
    defines its own metrics, keep something with this property.
    """
    from paddock.metrics import openloop

    gt = np.stack([np.arange(1, 11) * 10.0, np.linspace(0, 1.0, 10)], axis=1)
    stationary = openloop.decompose(np.zeros((10, 2)), gt, eval_horizon_s=5.0)

    assert stationary["lateral_mae"] < 1.0  # looks fine, and is not
    assert stationary["along_track_mae"] > 25.0  # the honest signal
    assert stationary["path_length_ratio"] < 0.01  # unmistakable


# ---- WOD-E2E specifics, no dataset needed ----------------------------------

from paddock.adapters.benchmarks.wod_e2e import harness as H  # noqa: E402


def test_rfs_grid_keeps_a_4hz_5s_plan_exactly() -> None:
    xy = np.column_stack([np.arange(1, 21) * 2.0, np.arange(1, 21) * 0.1])
    out, extrapolated = H.plan_on_rfs_grid(xy, 0.25)
    np.testing.assert_allclose(out, xy)
    assert extrapolated == 0.0


def test_rfs_grid_interpolates_and_extends_a_4s_half_second_plan() -> None:
    """Drive-JEPA's shape: 8 points 0.5 s apart. Linear between, constant velocity past 4 s."""
    xy = np.column_stack([np.arange(1, 9) * 5.0, np.zeros(8)])  # 10 m/s straight
    out, extrapolated = H.plan_on_rfs_grid(xy, 0.5)
    assert out.shape == (20, 2)
    np.testing.assert_allclose(out[:, 0], np.arange(1, 21) * 2.5)
    assert extrapolated == 1.0


def test_rfs_grid_from_a_single_point_extends_from_the_ego() -> None:
    out, extrapolated = H.plan_on_rfs_grid(np.array([[1.0, 0.0]]), 0.5)
    np.testing.assert_allclose(out[-1], [10.0, 0.0])
    assert extrapolated == 4.5


def test_headings_follow_velocity_and_hold_through_a_stop() -> None:
    vx = np.array([0.0, 5.0, 0.1, 0.0])
    vy = np.array([0.0, 5.0, 0.0, 0.0])
    yaw = H._headings(vx, vy)
    assert yaw[-1] == 0.0  # the scored frame defines the ego frame
    assert yaw[2] == 0.0  # too slow: takes the later state's heading
    assert np.isclose(yaw[1], np.pi / 4)
    assert np.isclose(yaw[0], np.pi / 4)  # stopped before driving off: holds it


def test_camera_frame_becomes_opencv_optical() -> None:
    """Waymo's camera axes are x fwd, y left, z up; the optical z must point where the camera looks."""
    left = np.eye(4)
    left[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # facing +90 deg
    meta = {
        "calibration": {
            name: {"intrinsic": [1000.0, 1000.0, 480.0, 540.0], "extrinsic": list(left.ravel())}
            for name in H.CAMERAS
        }
    }
    k, camera2ego = H._calibration(meta)
    r = camera2ego["CAM_FRONT"][:3, :3]
    np.testing.assert_allclose(r[:, 2], [0.0, 1.0, 0.0], atol=1e-12)  # looks left
    np.testing.assert_allclose(r[:, 1], [0.0, 0.0, -1.0], atol=1e-12)  # image down is world down
    np.testing.assert_allclose(k["CAM_FRONT"], [[1000.0, 0, 480.0], [0, 1000.0, 540.0], [0, 0, 1]])


def test_sample_list_is_the_477_rated_segments() -> None:
    rows = H.read_sample_list()
    assert len(rows) == 477
    assert len({r["segment"] for r in rows}) == 477
