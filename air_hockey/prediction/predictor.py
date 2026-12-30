"""统一轨迹预测物理核心。

视觉与仿真共用此预测核心，遵循同一套物理规则（摩擦阻尼、四周边界反弹、球门开口穿透、球门柱碰撞与停止速度）。
物理常量统一在运行时从 core_config 获取，无任何硬编码 fallback。

状态统一使用 CurlingState 描述，状态转换集中在 CurlingState.from_any，预测器本身不再重复解析坐标。
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Sequence

from .. import core_config as core
from ..physics import StoneMotion, goal_scorer
from ..game_state import CurlingState
from .state import PredictionState


def default_max_simulation_steps(substep: float) -> int:
    """按物理参数推算步数预算：最高速在摩擦下减到停止所需时长再留 25% 余量，且不少于
    PREDICTION_MAX_SIMULATION_STEPS。预算随摩擦参数放宽，摩擦辨识得更小时也不会耗尽、让实时线程抛错。
    """
    if core.STONE_FRICTION_DECELERATION <= 0.0:
        return core.PREDICTION_MAX_SIMULATION_STEPS
    stop_time = core.MAX_STONE_SPEED / core.STONE_FRICTION_DECELERATION
    return max(core.PREDICTION_MAX_SIMULATION_STEPS, math.ceil(1.25 * stop_time / substep))


class TrajectoryPredictor:
    """基于物理微步模拟的冰壶轨迹预测器。"""

    def __init__(
        self,
        substep: float | None = None,
        point_interval: float | None = None,
        max_simulation_steps: int | None = None,
        stop_speed: float | None = None,
        lead_horizon: float = 0.0,
    ):
        for name, value in (("substep", substep), ("point_interval", point_interval)):
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if stop_speed is not None and (not math.isfinite(stop_speed) or stop_speed < 0.0):
            raise ValueError("stop_speed must be finite and non-negative")
        if max_simulation_steps is not None and (
            isinstance(max_simulation_steps, bool)
            or not isinstance(max_simulation_steps, int)
            or max_simulation_steps <= 0
        ):
            raise ValueError("max_simulation_steps must be a positive integer")
        if not math.isfinite(lead_horizon) or lead_horizon < 0:
            raise ValueError("lead_horizon must be finite and non-negative")
        self.lead_horizon = lead_horizon
        self._substep = substep
        self._point_interval = point_interval
        self._max_simulation_steps = max_simulation_steps
        self._stop_speed = stop_speed

    def predict(
        self,
        stone_or_x: Any,
        y: float | None = None,
        vx: float | None = None,
        vy: float | None = None,
        *,
        obstacles: Sequence[tuple[float, float]] = (),
        obstacle_radius: float | None = None,
    ) -> PredictionState:
        """预测到停止、进球或障碍接触，返回轨迹、准确终点、完整时长和初始状态。

        stone_or_x 可以是 CurlingState（视觉/控制侧）、StoneMotion（仿真侧）或裸坐标。
        超过计算步数预算时抛出 RuntimeError，不返回非终态的伪终点。
        """
        substep = self._substep if self._substep is not None else core.PREDICTION_SUBSTEP
        point_interval = self._point_interval if self._point_interval is not None else core.PREDICTION_POINT_INTERVAL
        max_simulation_steps = (self._max_simulation_steps if self._max_simulation_steps is not None
                                else default_max_simulation_steps(substep))
        stop_speed = self._stop_speed if self._stop_speed is not None else core.STONE_STOP_SPEED
        actual_obstacle_radius = obstacle_radius if obstacle_radius is not None else core.MALLET_RADIUS
        if not math.isfinite(actual_obstacle_radius) or actual_obstacle_radius < 0.0:
            raise ValueError("obstacle_radius must be finite and non-negative")
        if any(not math.isfinite(value) for obstacle in obstacles for value in obstacle):
            raise ValueError("obstacle positions must be finite")

        motion = self._normalize_stone(stone_or_x, y, vx, vy)
        source_state = stone_or_x if isinstance(stone_or_x, CurlingState) else CurlingState(x=motion.x, y=motion.y, vx=motion.vx, vy=motion.vy)
        origin = (motion.x, motion.y)
        collision_distance_sq = (core.STONE_RADIUS + actual_obstacle_radius) ** 2

        current_speed = math.hypot(motion.vx, motion.vy)
        target_speed = math.hypot(motion.target_vx, motion.target_vy)
        if (
            goal_scorer(motion)
            or any((motion.x - ox) ** 2 + (motion.y - oy) ** 2 <= collision_distance_sq for ox, oy in obstacles)
            or (current_speed <= stop_speed and (not motion.response_active or target_speed <= stop_speed))
        ):
            return PredictionState([origin], origin, 0.0, source_state)

        trajectory: list[tuple[float, float]] = [origin]
        lead_samples = []
        sample_elapsed = 0.0
        duration = 0.0

        eps = core.COLLISION_EPSILON
        left_safe = core.RINK_LEFT + core.STONE_RADIUS + eps
        right_safe = core.RINK_RIGHT - core.STONE_RADIUS - eps
        top_safe = core.RINK_TOP + core.STONE_RADIUS + eps
        bot_safe = core.RINK_BOTTOM - core.STONE_RADIUS - eps
        post_min_dist = core.STONE_RADIUS + core.GOAL_POST_RADIUS
        y_safe_top = max(top_safe, core.RINK_TOP + post_min_dist)
        y_safe_bot = min(bot_safe, core.RINK_BOTTOM - post_min_dist)

        friction_step = core.STONE_FRICTION_DECELERATION * substep
        max_stone_speed = core.MAX_STONE_SPEED
        lead_horizon_limit = self.lead_horizon + 1e-9
        hypot = math.hypot
        has_obstacles = bool(obstacles)

        x = motion.x
        y = motion.y
        vx = motion.vx
        vy = motion.vy
        speed = current_speed
        response_active = motion.response_active

        for _ in range(max_simulation_steps):
            duration += substep
            x += vx * substep
            y += vy * substep

            if left_safe < x < right_safe and y_safe_top < y < y_safe_bot:
                if response_active:
                    motion.x = x
                    motion.y = y
                    motion.vx = vx
                    motion.vy = vy
                    motion.advance_velocity(substep)
                    vx = motion.vx
                    vy = motion.vy
                    response_active = motion.response_active
                    speed = 0.0 if (vx == 0.0 and vy == 0.0) else hypot(vx, vy)
                else:
                    new_speed = speed - friction_step
                    if speed <= 1e-9 or new_speed <= 1e-9:
                        vx = 0.0
                        vy = 0.0
                        speed = 0.0
                    else:
                        scale = new_speed / speed
                        vx *= scale
                        vy *= scale
                        if new_speed > max_stone_speed:
                            max_scale = max_stone_speed / new_speed
                            vx *= max_scale
                            vy *= max_scale
                        speed = 0.0 if (vx == 0.0 and vy == 0.0) else hypot(vx, vy)

                if duration <= lead_horizon_limit:
                    lead_samples.append((duration, x, y))
            else:
                motion.x = x
                motion.y = y
                motion.vx = vx
                motion.vy = vy
                # Keep both calls unconditional: short-circuiting with `or` would skip goal posts on wall bounces.
                bounced_this_step = motion.resolve_walls()
                bounced_this_step = motion.resolve_goal_posts() or bounced_this_step
                motion.advance_velocity(substep)
                x = motion.x
                y = motion.y
                vx = motion.vx
                vy = motion.vy
                response_active = motion.response_active
                speed = 0.0 if (vx == 0.0 and vy == 0.0) else hypot(vx, vy)

                if duration <= lead_horizon_limit:
                    lead_samples.append((duration, x, y))

                if goal_scorer(motion):
                    trajectory.append((x, y))
                    break

                if bounced_this_step:
                    if (x, y) != trajectory[-1]:
                        trajectory.append((x, y))
                    sample_elapsed = 0.0

            if has_obstacles:
                if any((x - ox) ** 2 + (y - oy) ** 2 <= collision_distance_sq for ox, oy in obstacles):
                    trajectory.append((x, y))
                    break

            if speed <= stop_speed and not response_active:
                if (x, y) != trajectory[-1]:
                    trajectory.append((x, y))
                break

            sample_elapsed += substep
            if sample_elapsed + 1e-9 >= point_interval:
                sample_elapsed -= point_interval
                if (x, y) != trajectory[-1]:
                    trajectory.append((x, y))
        else:
            raise RuntimeError(f"prediction exceeded max_simulation_steps={max_simulation_steps} before reaching a terminal state")

        return PredictionState(trajectory, (x, y), duration, source_state, lead_samples)

    @staticmethod
    def _normalize_stone(stone_or_x: Any, y: float | None = None, vx: float | None = None, vy: float | None = None) -> StoneMotion:
        # 仿真侧的 StoneMotion 自带目标速度/响应状态，直接复制保留。
        if isinstance(stone_or_x, StoneMotion):
            motion = replace(stone_or_x)
        else:
            # 其余输入复用 CurlingState 归一化。
            state = CurlingState.from_any(stone_or_x, y, vx, vy)
            motion = StoneMotion(
                x=state.x,
                y=state.y,
                vx=state.vx,
                vy=state.vy,
                target_vx=float(getattr(stone_or_x, "target_vx", state.vx)),
                target_vy=float(getattr(stone_or_x, "target_vy", state.vy)),
                response_active=bool(getattr(stone_or_x, "response_active", False)),
            )
        if not all(math.isfinite(value) for value in (motion.x, motion.y, motion.vx, motion.vy, motion.target_vx, motion.target_vy)):
            raise ValueError("stone position and velocities must be finite")
        motion.vx, motion.vy = motion._limited_velocity(motion.vx, motion.vy)
        motion.target_vx, motion.target_vy = motion._limited_velocity(motion.target_vx, motion.target_vy)
        return motion
