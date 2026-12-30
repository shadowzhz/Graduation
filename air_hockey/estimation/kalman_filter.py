"""卡尔曼滤波状态估计层。

用常量速度（CV）模型平滑 Detector/Tracker 给出的位置观测，估计更稳定的位置与速度，
默认模型输出统一的 CurlingState，降低视觉抖动；friction 用于自由滑动 EKF，collision_aware 增加已知球台坐标下的墙法向反弹。三种模型都不处理门柱碰撞，实时运行用 collision_aware。

状态向量 x = [px, py, vx, vy]^T，观测 z = [px, py]^T。
"""

from __future__ import annotations

import math

import numpy as np

from .. import core_config as core
from ..physics import apply_friction_velocity, resolve_wall_axis, stone_inside_goal_mouth
from ..game_state import CurlingState

_STATE_DIM = 4
_MEASUREMENT_DIM = 2
# 单步时间上限，避免长时间丢帧后一次性推进过大
_MAX_DT = 0.5


class KalmanFilter:
    """默认常速度 Kalman；可选 friction / collision_aware EKF。"""

    def __init__(
        self,
        measurement_noise: float = 4.0,
        acceleration_noise: float = 200.0,
        initial_velocity_variance: float = 1_000_000.0,
        motion_model: str = "constant_velocity",
        maneuver_gate: float | None = None,
    ) -> None:
        if measurement_noise <= 0.0:
            raise ValueError("measurement_noise must be positive")
        if acceleration_noise < 0.0:
            raise ValueError("acceleration_noise must be non-negative")
        if initial_velocity_variance <= 0.0:
            raise ValueError("initial_velocity_variance must be positive")
        if motion_model not in ("constant_velocity", "friction", "collision_aware"):
            raise ValueError("motion_model must be 'constant_velocity', 'friction' or 'collision_aware'")
        if maneuver_gate is not None and (not math.isfinite(maneuver_gate) or maneuver_gate <= 0.0):
            raise ValueError("maneuver_gate must be finite and positive")
        self.measurement_noise = float(measurement_noise)
        self.acceleration_noise = float(acceleration_noise)
        self.initial_velocity_variance = float(initial_velocity_variance)
        self.motion_model = motion_model
        # 机动检测：击球/弹墙是速度突变，小 Q 的常速模型要几百毫秒才跟上。
        # 归一化新息平方 NIS 超过门限时认为发生机动：以本次观测重新初始化位置，
        # 速度方差恢复为初始值，相当于从突变后重新做最小二乘拟合，旧速度不再拖累估计。
        # 平稳滑行时仍用小 Q 抑制抖动。None = 关闭（离线评估默认）。
        self.maneuver_gate = None if maneuver_gate is None else float(maneuver_gate)
        self.reset()

    def reset(self) -> None:
        """清空滤波器，等待下一次观测重新初始化。"""
        self._x = np.zeros(_STATE_DIM)
        self._P = np.eye(_STATE_DIM)
        self._last_timestamp = None
        self._last_measurement = None
        self._last_measurement_timestamp = None
        self._initialized = False
        self._friction_started = False
        self._confidence = 0.0
        self._radius = 0.0

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def state_vector(self) -> np.ndarray:
        """当前状态估计 [px, py, vx, vy] 的副本。"""
        return self._x.copy()

    def predict(self, timestamp: float, *, confidence: float | None = None, radius: float | None = None) -> CurlingState:
        """没有新观测时按模型外推到 timestamp，返回平滑后的 CurlingState。"""
        timestamp = float(timestamp)
        if not self._initialized:
            return CurlingState(x=0.0, y=0.0, timestamp=timestamp)
        self._advance(self._elapsed(timestamp))
        self._last_timestamp = timestamp
        self._remember(confidence, radius)
        return self._to_curling_state()

    def update(
        self,
        x: float,
        y: float,
        timestamp: float,
        *,
        confidence: float | None = None,
        radius: float | None = None,
    ) -> CurlingState:
        """用新的位置观测 (x, y, timestamp) 校正状态，返回平滑后的 CurlingState。"""
        measurement = np.array([float(x), float(y)])
        timestamp = float(timestamp)

        if not self._initialized:
            self._initialize(measurement, timestamp)
            self._last_measurement = measurement
            self._last_measurement_timestamp = timestamp
            self._remember(confidence, radius)
            return self._to_curling_state()

        dt = self._elapsed(timestamp)
        previous_measurement = self._last_measurement
        previous_measurement_timestamp = self._last_measurement_timestamp
        self._advance(dt)

        mx, my = float(x), float(y)
        r = self.measurement_noise * self.measurement_noise
        X = self._x
        P = self._P
        x0, x1, x2, x3 = float(X[0]), float(X[1]), float(X[2]), float(X[3])
        p00, p01, p02, p03 = float(P[0, 0]), float(P[0, 1]), float(P[0, 2]), float(P[0, 3])
        p10, p11, p12, p13 = float(P[1, 0]), float(P[1, 1]), float(P[1, 2]), float(P[1, 3])
        p20, p21, p22, p23 = float(P[2, 0]), float(P[2, 1]), float(P[2, 2]), float(P[2, 3])
        p30, p31, p32, p33 = float(P[3, 0]), float(P[3, 1]), float(P[3, 2]), float(P[3, 3])

        y0 = mx - x0
        y1 = my - x1
        s00 = p00 + r
        s01 = p01
        s10 = p10
        s11 = p11 + r
        det = s00 * s11 - s01 * s10
        is00 = s11 / det
        is01 = -s01 / det
        is10 = -s10 / det
        is11 = s00 / det

        if self.maneuver_gate is not None and dt > 0.0 and previous_measurement is not None:
            nis = y0 * (is00 * y0 + is01 * y1) + y1 * (is10 * y0 + is11 * y1)
            if nis > self.maneuver_gate:
                # 从上一次原始观测重新起步（速度未知），本次观测照常更新：
                # 等价于从最近两次观测重新开始最小二乘拟合，触发这一帧就有新速度。
                # 不用滤波后的位置 —— 它在机动后已滞后几帧，两点差分会严重高估速度。
                # 时间必须用两次真实观测的间隔：_last_timestamp 可能已被 predict 推进，
                # 用它会把位移除以最后一个预测帧到现在的短间隔，速度被放大数倍。
                measurement_dt = min(max(timestamp - previous_measurement_timestamp, 0.0), _MAX_DT)
                self._initialize(previous_measurement, previous_measurement_timestamp)
                self._friction_started = False
                self._advance(measurement_dt)
                X = self._x
                P = self._P
                x0, x1, x2, x3 = float(X[0]), float(X[1]), float(X[2]), float(X[3])
                p00, p01, p02, p03 = float(P[0, 0]), float(P[0, 1]), float(P[0, 2]), float(P[0, 3])
                p10, p11, p12, p13 = float(P[1, 0]), float(P[1, 1]), float(P[1, 2]), float(P[1, 3])
                p20, p21, p22, p23 = float(P[2, 0]), float(P[2, 1]), float(P[2, 2]), float(P[2, 3])
                p30, p31, p32, p33 = float(P[3, 0]), float(P[3, 1]), float(P[3, 2]), float(P[3, 3])
                y0 = mx - x0
                y1 = my - x1
                s00 = p00 + r
                s01 = p01
                s10 = p10
                s11 = p11 + r
                det = s00 * s11 - s01 * s10
                is00 = s11 / det
                is01 = -s01 / det
                is10 = -s10 / det
                is11 = s00 / det

        k00 = p00 * is00 + p01 * is10
        k01 = p00 * is01 + p01 * is11
        k10 = p10 * is00 + p11 * is10
        k11 = p10 * is01 + p11 * is11
        k20 = p20 * is00 + p21 * is10
        k21 = p20 * is01 + p21 * is11
        k30 = p30 * is00 + p31 * is10
        k31 = p30 * is01 + p31 * is11

        self._x = np.array([
            x0 + k00 * y0 + k01 * y1,
            x1 + k10 * y0 + k11 * y1,
            x2 + k20 * y0 + k21 * y1,
            x3 + k30 * y0 + k31 * y1,
        ])
        # Always bind a fresh matrix instead of writing in-place, in case callers alias _P across filters.
        self._P = np.array([
            [
                p00 - (k00 * p00 + k01 * p10),
                p01 - (k00 * p01 + k01 * p11),
                p02 - (k00 * p02 + k01 * p12),
                p03 - (k00 * p03 + k01 * p13),
            ],
            [
                p10 - (k10 * p00 + k11 * p10),
                p11 - (k10 * p01 + k11 * p11),
                p12 - (k10 * p02 + k11 * p12),
                p13 - (k10 * p03 + k11 * p13),
            ],
            [
                p20 - (k20 * p00 + k21 * p10),
                p21 - (k20 * p01 + k21 * p11),
                p22 - (k20 * p02 + k21 * p12),
                p23 - (k20 * p03 + k21 * p13),
            ],
            [
                p30 - (k30 * p00 + k31 * p10),
                p31 - (k30 * p01 + k31 * p11),
                p32 - (k30 * p02 + k31 * p12),
                p33 - (k30 * p03 + k31 * p13),
            ],
        ])

        self._last_timestamp = timestamp
        self._last_measurement = measurement
        self._last_measurement_timestamp = timestamp
        self._remember(confidence, radius)
        return self._to_curling_state()

    # --- 内部实现 ---

    def _initialize(self, measurement: np.ndarray, timestamp: float) -> None:
        self._x = np.array([measurement[0], measurement[1], 0.0, 0.0])
        self._P = np.diag(
            [
                self.measurement_noise**2,
                self.measurement_noise**2,
                self.initial_velocity_variance,
                self.initial_velocity_variance,
            ]
        )
        self._last_timestamp = timestamp
        self._initialized = True

    def _elapsed(self, timestamp: float) -> float:
        if self._last_timestamp is None:
            return 0.0
        return min(max(timestamp - self._last_timestamp, 0.0), _MAX_DT)

    def _advance(self, dt: float) -> None:
        if self.motion_model == "collision_aware" and self._friction_started and dt > 0.0:
            self._advance_walls(dt)
            return
        variance = self.acceleration_noise * self.acceleration_noise
        if self.motion_model in ("friction", "collision_aware") and self._friction_started:
            vx, vy = float(self._x[2]), float(self._x[3])
            j00, j01, j10, j11 = self._friction_velocity_jacobian_scalars(vx, vy, dt)
            next_vx, next_vy = apply_friction_velocity(vx, vy, dt)
            self._x[0] += vx * dt
            self._x[1] += vy * dt
            self._x[2] = next_vx
            self._x[3] = next_vy
            self._P = self._propagate_friction_covariance(self._P, dt, j00, j01, j10, j11, variance)
            return

        x0, x1, x2, x3 = float(self._x[0]), float(self._x[1]), float(self._x[2]), float(self._x[3])
        self._x = np.array([x0 + dt * x2, x1 + dt * x3, x2, x3])
        self._P = self._propagate_cv_covariance(self._P, dt, variance)
        if self.motion_model in ("friction", "collision_aware") and dt > 0.0:
            # 首个位置差用来估算未知初速度，再启用摩擦模型。
            self._friction_started = True

    def _advance_walls(self, dt: float) -> None:
        """Position, wall-normal reflection, friction; never use measurement/truth collision flags."""
        # Only normal wall contacts are modeled, not corner-ejection impulses or goal posts.
        vx, vy = float(self._x[2]), float(self._x[3])
        x, y = self._x[0] + vx * dt, self._x[1] + vy * dt
        next_x, vx, hit_x = resolve_wall_axis(
            x, vx, core.RINK_LEFT + core.STONE_RADIUS, core.RINK_RIGHT - core.STONE_RADIUS
        )
        if hit_x:
            vy *= core.WALL_TANGENT_RETENTION
        next_y, hit_y = y, False
        if not stone_inside_goal_mouth(next_x):
            next_y, vy, hit_y = resolve_wall_axis(
                y, vy, core.RINK_TOP + core.STONE_RADIUS, core.RINK_BOTTOM - core.STONE_RADIUS
            )
            if hit_y:
                vx *= core.WALL_TANGENT_RETENTION
        next_vx, next_vy = apply_friction_velocity(vx, vy, dt)
        if not hit_x and not hit_y and next_x == x and next_y == y:
            # Use the exact same propagation path as friction mode for bit-equal _P without wall contact.
            j00, j01, j10, j11 = self._friction_velocity_jacobian_scalars(vx, vy, dt)
            self._x[:] = next_x, next_y, next_vx, next_vy
            self._P = self._propagate_friction_covariance(
                self._P, dt, j00, j01, j10, j11, self.acceleration_noise * self.acceleration_noise
            )
            return
        transition = np.array(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt],
             [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        )
        if hit_x or next_x != x:
            transition[0, :] = 0.0
        if hit_y or next_y != y:
            transition[1, :] = 0.0
        # 与 physics.resolve_walls 同一规则：法向 ×(-恢复系数)，沿墙 ×保留系数
        if hit_x:
            transition[2, 2] = -core.WALL_RESTITUTION
            transition[3, 3] *= core.WALL_TANGENT_RETENTION
        if hit_y:
            transition[3, 3] *= -core.WALL_RESTITUTION
            transition[2, 2] *= core.WALL_TANGENT_RETENTION
        transition[2:, :] = self._friction_velocity_jacobian(vx, vy, dt) @ transition[2:, :]
        self._x[:] = next_x, next_y, next_vx, next_vy
        self._P = transition @ self._P @ transition.T + self._process_noise(dt)

    @staticmethod
    def _propagate_cv_covariance(P: np.ndarray, dt: float, variance: float) -> np.ndarray:
        p00, p01, p02, p03 = float(P[0, 0]), float(P[0, 1]), float(P[0, 2]), float(P[0, 3])
        p10, p11, p12, p13 = float(P[1, 0]), float(P[1, 1]), float(P[1, 2]), float(P[1, 3])
        p20, p21, p22, p23 = float(P[2, 0]), float(P[2, 1]), float(P[2, 2]), float(P[2, 3])
        p30, p31, p32, p33 = float(P[3, 0]), float(P[3, 1]), float(P[3, 2]), float(P[3, 3])

        a00 = p00 + dt * p20
        a01 = p01 + dt * p21
        a02 = p02 + dt * p22
        a03 = p03 + dt * p23
        a10 = p10 + dt * p30
        a11 = p11 + dt * p31
        a12 = p12 + dt * p32
        a13 = p13 + dt * p33

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q_pp = variance * (dt4 / 4.0)
        q_pv = variance * (dt3 / 2.0)
        q_vv = variance * dt2

        return np.array([
            [a00 + dt * a02 + q_pp, a01 + dt * a03,        a02 + q_pv,  a03],
            [a10 + dt * a12,        a11 + dt * a13 + q_pp, a12,         a13 + q_pv],
            [p20 + dt * p22 + q_pv, p21 + dt * p23,        p22 + q_vv,  p23],
            [p30 + dt * p32,        p31 + dt * p33 + q_pv, p32,         p33 + q_vv],
        ])

    @staticmethod
    def _propagate_friction_covariance(
        P: np.ndarray, dt: float, j00: float, j01: float, j10: float, j11: float, variance: float
    ) -> np.ndarray:
        p00, p01, p02, p03 = float(P[0, 0]), float(P[0, 1]), float(P[0, 2]), float(P[0, 3])
        p10, p11, p12, p13 = float(P[1, 0]), float(P[1, 1]), float(P[1, 2]), float(P[1, 3])
        p20, p21, p22, p23 = float(P[2, 0]), float(P[2, 1]), float(P[2, 2]), float(P[2, 3])
        p30, p31, p32, p33 = float(P[3, 0]), float(P[3, 1]), float(P[3, 2]), float(P[3, 3])

        a00 = p00 + dt * p20
        a01 = p01 + dt * p21
        a02 = p02 + dt * p22
        a03 = p03 + dt * p23
        a10 = p10 + dt * p30
        a11 = p11 + dt * p31
        a12 = p12 + dt * p32
        a13 = p13 + dt * p33
        a20 = j00 * p20 + j01 * p30
        a21 = j00 * p21 + j01 * p31
        a22 = j00 * p22 + j01 * p32
        a23 = j00 * p23 + j01 * p33
        a30 = j10 * p20 + j11 * p30
        a31 = j10 * p21 + j11 * p31
        a32 = j10 * p22 + j11 * p32
        a33 = j10 * p23 + j11 * p33

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q_pp = variance * (dt4 / 4.0)
        q_pv = variance * (dt3 / 2.0)
        q_vv = variance * dt2

        return np.array([
            [a00 + dt * a02 + q_pp, a01 + dt * a03,        j00 * a02 + j01 * a03 + q_pv, j10 * a02 + j11 * a03],
            [a10 + dt * a12,        a11 + dt * a13 + q_pp, j00 * a12 + j01 * a13,        j10 * a12 + j11 * a13 + q_pv],
            [a20 + dt * a22 + q_pv, a21 + dt * a23,        j00 * a22 + j01 * a23 + q_vv, j10 * a22 + j11 * a23],
            [a30 + dt * a32,        a31 + dt * a33 + q_pv, j00 * a32 + j01 * a33,        j10 * a32 + j11 * a33 + q_vv],
        ])

    @staticmethod
    def _friction_velocity_jacobian_scalars(vx: float, vy: float, dt: float) -> tuple[float, float, float, float]:
        speed = math.hypot(vx, vy)
        deceleration = core.STONE_FRICTION_DECELERATION * dt
        if speed <= 1e-9 or speed - deceleration <= 1e-9:
            return 0.0, 0.0, 0.0, 0.0
        scale = 1.0 - deceleration / speed
        radial = deceleration / (speed * speed * speed)
        j01 = radial * vx * vy
        return scale + radial * vx * vx, j01, j01, scale + radial * vy * vy

    @staticmethod
    def _friction_velocity_jacobian(vx: float, vy: float, dt: float) -> np.ndarray:
        j00, j01, j10, j11 = KalmanFilter._friction_velocity_jacobian_scalars(vx, vy, dt)
        return np.array([[j00, j01], [j10, j11]])

    def _process_noise(self, dt: float) -> np.ndarray:
        variance = self.acceleration_noise**2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        return variance * np.array(
            [
                [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
                [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
                [dt3 / 2.0, 0.0, dt2, 0.0],
                [0.0, dt3 / 2.0, 0.0, dt2],
            ]
        )

    @staticmethod
    def _measurement_matrix() -> np.ndarray:
        return np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )

    def _remember(self, confidence: float | None, radius: float | None) -> None:
        if confidence is not None:
            self._confidence = float(confidence)
        if radius is not None:
            self._radius = float(radius)

    def _to_curling_state(self) -> CurlingState:
        return CurlingState(
            x=float(self._x[0]),
            y=float(self._x[1]),
            vx=float(self._x[2]),
            vy=float(self._x[3]),
            timestamp=float(self._last_timestamp),
            confidence=self._confidence,
            radius=self._radius,
        )
