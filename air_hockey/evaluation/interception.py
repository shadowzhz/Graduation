"""确定性拦截评估。用同一段带噪观测对比延迟补偿开关，球槌首次接触即结束。"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import deque
from dataclasses import replace
from pathlib import Path

from .. import core_config as core
from ..ai import AirHockeyAI
from ..app.rally import READY_POSITION, RallyController
from ..app.vision_runtime import REALTIME_MANEUVER_GATE, VisionResult
from ..camera.types import Frame
from ..control import PLCLink
from ..estimation import KalmanFilter
from ..game_state import GameState, TrackingState
from ..physics import clamp
from ..prediction import TrajectoryPredictor
from ..simulation.motion_simulator import MotionSimulator, SimulationConfig

DT = 0.01
# 每行是起始球心和速度。门柱、弹墙场景按无球槌时的完整轨迹分类。
SHOTS = {
    "straight": (300, 800, 0, -950),
    "diagonal": (120, 800, 240, -900),
    "bank_left": (400, 800, -550, -800),
    "bank_right": (200, 800, 550, -800),
    "post": (235, 800, 0, -850),
    "close": (435, 365, -300, -850),
    "fast_cross": (100, 410, 780, -300),
    "short_window": (440, 250, -420, -900),
    "lateral": (130, 340, 520, -180),
    "occluded": (185, 460, 280, -820),
}


def trial(name, delay_ms, compensate, seed=42, noise=1.0, speed=1000.0):
    """100 Hz 双单轴限速模型。延迟以 10 ms 为单位，遮挡时仅外推。"""
    if not isinstance(delay_ms, int) or delay_ms not in range(0, 101, 10) or not math.isfinite(speed) or speed <= 0:
        raise ValueError("delay_ms must be 0..100 in steps of 10 and speed must be positive")
    sim = MotionSimulator(SimulationConfig(*SHOTS[name], dt=DT, steps=240, position_noise=noise))
    truth, velocities, _, events = sim.true_motion_trace()
    observed = sim.observe(truth, random.Random(seed))
    bounds = PLCLink("offline").reachable_bounds
    ai = AirHockeyAI(mallet_speed=speed, recovery_bounds=bounds)
    predictor = TrajectoryPredictor(lead_horizon=ai.MAX_LEAD_TIME)
    kalman = KalmanFilter(motion_model="collision_aware", maneuver_gate=REALTIME_MANEUVER_GATE)
    rally = RallyController(bounds)
    difficulty = replace(core.DIFFICULTIES["普通"], aim_error=0, reaction_delay=0,
                         prediction=1, attack_line=core.RINK_CENTER_Y)
    position = target = READY_POSITION
    pending = deque([position] * (delay_ms // 10))
    phase = "idle"
    minimum = math.inf
    hit = False
    for i, (point, measurement) in enumerate(zip(truth, observed)):
        now = i * DT
        distance = math.dist(position, point)
        minimum = min(minimum, distance)
        hit = distance <= core.MALLET_RADIUS + core.STONE_RADIUS
        if hit or velocities[i] == (0.0, 0.0):
            break
        if name == "occluded" and 12 <= i < 18:
            stone = kalman.predict(now).to_stone_state(TrackingState.LOST)
        else:
            stone = kalman.update(*measurement, now).to_stone_state(TrackingState.ACTIVE)
        state = GameState(*position, core.AI_HOME_Y, *target, stone, False, "player",
                          "idle", phase, 0.0, difficulty, delay_ms / 1000 if compensate else 0.0)
        decision = ai.choose_target(state, prediction=predictor.predict(stone))
        phase = decision.stalled_stone_phase
        result = VisionResult(Frame(None, timestamp=now), track_confirmed=True,
                              curling_state=stone, ai_decision=decision)
        command = rally.update(result, now=now, mallet_position=position).target
        pending.append(command)
        target = pending.popleft() or target
        step = speed * DT
        position = tuple(x + clamp(dest - x, -step, step) for x, dest in zip(position, target))
    return dict(scenario=name, delay_ms=delay_ms, compensated=compensate, seed=seed,
                events=events, hit=hit, contact_ms=i * 10 if hit else None,
                miss_mm=max(0, minimum - core.MALLET_RADIUS - core.STONE_RADIUS) / core.UNITS_PER_MM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1, help="每个场景重复次数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument("--speed", type=float, default=1000.0)
    parser.add_argument("--delays", nargs="+", type=int, choices=range(0, 101, 10), default=[0, 30, 60])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or not 0 <= args.noise < math.inf or not 0 < args.speed < math.inf:
        parser.error("次数、速度须为正数，噪声须为非负有限数")
    rows = []
    for delay in args.delays:
        for enabled in (False, True):
            group = [trial(name, delay, enabled, args.seed + i, args.noise, args.speed)
                     for name in SHOTS for i in range(args.runs)]
            rows.extend(group)
            hits = sum(r["hit"] for r in group)
            mean = sum(r["contact_ms"] or 0 for r in group) / hits if hits else None
            timing = f"{mean:.1f} ms" if mean is not None else "无"
            print(f"{delay:3} ms  补偿{'开' if enabled else '关'}  接触 {hits}/{len(group)}"
                  f" ({hits / len(group):.1%})  命中平均用时 {timing}  最大漏接距离 {max(r['miss_mm'] for r in group):.1f} mm")
    if args.json:
        args.json.write_text(json.dumps(dict(speed=args.speed, noise=args.noise, trials=rows),
                                        indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
