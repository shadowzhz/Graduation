"""实时补偿、预测复用、相机通知和离线拦截实验。"""

import math
import threading
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np

from air_hockey import core_config as core
from air_hockey.ai import AirHockeyAI
from air_hockey.app.vision_runtime import VisionRuntime
from air_hockey.camera.buffer import FrameBuffer
from air_hockey.camera.types import Frame
from air_hockey.control.latency import LatencyProbe
from air_hockey.evaluation.interception import trial
from air_hockey.game_state import GameState, StoneState
from air_hockey.prediction import TrajectoryPredictor


def test_camera_wait_latest_timeout_and_notification():
    buffer = FrameBuffer()
    first = buffer.put(Frame(None))
    second = buffer.put(Frame(None))
    assert buffer.wait_next(first.sequence, 0) is second
    assert buffer.wait_next(second.sequence, 0.001) is None
    received = []
    worker = threading.Thread(target=lambda: received.append(buffer.wait_next(second.sequence, 1)))
    worker.start()
    newest = buffer.put(Frame(None))
    worker.join(2)
    assert not worker.is_alive() and received == [newest]


def test_delivery_median_survives_report_and_expires():
    probe = LatencyProbe(0.010)
    with patch("time.perf_counter", return_value=10.0):
        assert probe.delivery_seconds() == 0.005
        for delay in (0.004, 0.2, 0.003):
            probe.on_send(10, 2, delay, 0, 0)
        probe.report()
        assert math.isclose(probe.delivery_seconds(), 0.006)
    with patch("time.perf_counter", return_value=14.0):
        assert probe.delivery_seconds() == 0.005


def test_delay_counts_age_once_and_preserves_frame_time():
    runtime = VisionRuntime(table_calibration_file=None, disable_undistort=True, mallet_speed=1000)
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.circle(image, (450, 300), 29, (0, 0, 255), -1)
    runtime.delivery_seconds = lambda: 0.008
    runtime.extra_delay = 0.02
    for stamp, age, expected in [(10, 0.012, 0.04), (10.01, 0.09, 0.1), (10.02, 0.3, 0)]:
        with patch("time.perf_counter", return_value=stamp + age):
            result = runtime.process_frame(Frame(image, timestamp=stamp))
        assert math.isclose(runtime.last_control_delay, expected)
        assert result.frame.timestamp == result.curling_state.timestamp == stamp


def test_cached_lead_matches_physics_without_second_simulation():
    predictor = TrajectoryPredictor(lead_horizon=AirHockeyAI.MAX_LEAD_TIME)
    for x, vx in [(330, 250), (530, 400), (350, 30)]:
        stone = StoneState(x, 280, vx, 0)
        state = GameState(300, 180, 180, 300, 180, stone, False, "player", "idle", "idle",
                          0, replace(core.DIFFICULTIES["普通"], aim_error=0))
        prediction = predictor.predict(stone)
        assert prediction.trajectory == TrajectoryPredictor().predict(stone).trajectory
        targets = []
        for delay in (0, 0.05):
            current = replace(state, control_delay=delay)
            reference = AirHockeyAI(mallet_speed=700).choose_target(current)
            with patch("air_hockey.physics.StoneMotion.step", side_effect=AssertionError("重复预测")):
                actual = AirHockeyAI(mallet_speed=700).choose_target(current, prediction=prediction)
            assert math.isclose(actual.target_x, reference.target_x, abs_tol=0.2)
            targets.append(actual.target_x)
        if x == 330:
            assert targets[1] > targets[0] + 5


def test_interception_coverage_repeatability_and_zero_delay():
    for name, event in (("straight", "goal"), ("bank_left", "wall_bounce"),
                        ("post", "goal_post_bounce"), ("occluded", "goal")):
        baseline = trial(name, 0, False)
        assert event in baseline["events"] and baseline["hit"]
        assert trial(name, 0, True) == dict(baseline, compensated=True)
    assert trial("fast_cross", 60, True) == trial("fast_cross", 60, True)
    miss = trial("short_window", 100, True, speed=10)
    assert not miss["hit"] and miss["miss_mm"] > 0


def test_lateral_delay_does_not_miss_first_pass():
    # 长延迟下若横向瞄得过远，球槌会等到球弹墙返回才接触。
    result = trial("lateral", 60, True, seed=42)
    assert result["hit"] and result["contact_ms"] < 400


def test_strike_window_includes_delay():
    ai = AirHockeyAI(mallet_speed=1000)
    home = core.AI_HOME_Y
    distance = core.MALLET_RADIUS + core.STONE_RADIUS + 0.23 * 500
    state = GameState(300, home, home, 300, home, StoneState(300, home + distance, 0, -500),
                      False, "player", "idle", "idle", 0, core.DIFFICULTIES["普通"])
    assert ai._strike_through(state, 300, home) == (300, home)
    assert ai._strike_through(replace(state, control_delay=0.04), 300, home)[1] > home
