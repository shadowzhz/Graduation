"""Parity tests between the Rust C-ABI library and Python fallbacks."""

from unittest.mock import patch

import cv2
import numpy as np

from air_hockey import _core_rs, core_config as core
from air_hockey.estimation import kalman_filter as kf_mod
from air_hockey.estimation.kalman_filter import KalmanFilter
from air_hockey.game_state import CurlingState
from air_hockey.prediction import predictor as pred_mod
from air_hockey.prediction.predictor import TrajectoryPredictor
from air_hockey.vision import preprocess as prep_mod
from air_hockey.vision.preprocess import threshold, threshold_hsv_strided


def test_core_rs_extension_loaded():
    assert _core_rs is not None
    assert _core_rs.AVAILABLE is True
    assert hasattr(_core_rs, "predict_trajectory")
    assert hasattr(_core_rs, "kalman_advance_inplace")
    assert hasattr(_core_rs, "kalman_update_inplace")
    assert hasattr(_core_rs, "fused_hsv_threshold")


def test_trajectory_predictor_rust_matches_python_fallback():
    cases = [
        # (stone, obstacles, kwargs)
        (CurlingState(x=300.0, y=800.0, vx=420.0, vy=-950.0, timestamp=0.0), (), {}),
        (CurlingState(x=core.RINK_LEFT + core.STONE_RADIUS + 2.0, y=500.0, vx=-500.0, vy=300.0), (), {}),
        (CurlingState(x=core.GOAL_LEFT - 1.0, y=core.RINK_TOP + core.STONE_RADIUS + 5.0, vx=10.0, vy=-400.0), (), {}),
        (CurlingState(x=300.0, y=core.RINK_TOP + core.STONE_RADIUS + 5.0, vx=0.0, vy=-400.0), (), {}),
        (CurlingState(x=300.0, y=700.0, vx=50.0, vy=-600.0), ((310.0, 400.0),), {"obstacle_radius": 31.0}),
        (CurlingState(x=300.0, y=500.0, vx=0.0, vy=0.0), (), {}),
    ]
    predictor = TrajectoryPredictor()
    for stone, obstacles, kwargs in cases:
        rs_res = predictor.predict(stone, obstacles=obstacles, **kwargs)
        with patch.object(pred_mod, "_core_rs", None):
            py_res = predictor.predict(stone, obstacles=obstacles, **kwargs)
        assert rs_res.trajectory == py_res.trajectory
        assert rs_res.endpoint == py_res.endpoint
        assert abs(rs_res.duration - py_res.duration) < 1e-12

    limited = TrajectoryPredictor(max_simulation_steps=5)
    fast = CurlingState(x=300.0, y=800.0, vx=420.0, vy=-950.0)
    for mod_override in (_core_rs, None):
        with patch.object(pred_mod, "_core_rs", mod_override):
            try:
                limited.predict(fast)
            except RuntimeError as exc:
                assert "max_simulation_steps=5" in str(exc)
            else:
                raise AssertionError("Expected RuntimeError on step budget exhaustion")


def test_kalman_filter_rust_matches_python_fallback():
    observations = [
        (300.0, 800.0, 0.00),
        (308.0, 780.0, 0.02),
        (315.5, 761.0, 0.04),
        (45.0, 620.0, 0.06),   # triggers maneuver_gate
        (60.0, 595.0, 0.08),
        (75.0, 570.0, 0.10),
    ]
    for model in ("constant_velocity", "friction", "collision_aware"):
        for gate in (None, 20.0):
            kf_rs = KalmanFilter(motion_model=model, maneuver_gate=gate)
            kf_py = KalmanFilter(motion_model=model, maneuver_gate=gate)
            for idx, (x, y, ts) in enumerate(observations):
                s_rs = kf_rs.update(x, y, ts, confidence=0.9, radius=30.0)
                with patch.object(kf_mod, "_core_rs", None):
                    s_py = kf_py.update(x, y, ts, confidence=0.9, radius=30.0)
                np.testing.assert_allclose(kf_rs._x, kf_py._x, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(kf_rs._P, kf_py._P, rtol=1e-11, atol=1e-11)
                assert abs(s_rs.vx - s_py.vx) < 1e-11
                assert abs(s_rs.vy - s_py.vy) < 1e-11
                if idx == 2:
                    p_rs = kf_rs.predict(ts + 0.01)
                    with patch.object(kf_mod, "_core_rs", None):
                        p_py = kf_py.predict(ts + 0.01)
                    assert abs(p_rs.x - p_py.x) < 1e-12
                    assert abs(p_rs.y - p_py.y) < 1e-12


def test_fused_hsv_threshold_matches_opencv_for_bgr_and_bgrx():
    rng = np.random.default_rng(12345)
    bgr = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    # Include red puck & non-wrap-around region
    cv2.circle(bgr, (80, 60), 25, (20, 20, 220), -1)
    bgrx = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgrx[:, :, 3] = 177

    # Test strided ROI slice (non-contiguous!)
    roi_bgr = bgr[10:110, 15:145]
    roi_bgrx = bgrx[10:110, 15:145]

    for lower, upper in (((170, 100, 80), (10, 255, 255)), ((35, 50, 50), (85, 255, 255))):
        rs_mask = threshold(roi_bgr, lower, upper, "hsv")
        rs_mask_bgrx = threshold(roi_bgrx, lower, upper, "hsv")
        with patch.object(prep_mod, "_core_rs", None):
            cv_mask = threshold(roi_bgr, lower, upper, "hsv")
        np.testing.assert_array_equal(rs_mask_bgrx, rs_mask)
        # Allow at most tiny rounding boundary differences (<< 0.1% of pixels) on random noise
        diff_ratio = np.mean(rs_mask != cv_mask)
        assert diff_ratio < 0.002, f"HSV mask mismatch ratio {diff_ratio:.5f} for {lower}..{upper}"

        # step=2 downscale check
        rs_half = threshold_hsv_strided(roi_bgr, lower, upper, step=2)
        rs_half_bgrx = threshold_hsv_strided(roi_bgrx, lower, upper, step=2)
        assert rs_half.shape == (50, 65)
        np.testing.assert_array_equal(rs_half_bgrx, rs_half)
        np.testing.assert_array_equal(rs_half, rs_mask[::2, ::2])
