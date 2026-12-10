"""实时回合控制：把 AI 目标转成下发目标，处理放手、遮挡保持和回收不了的死球。

目标坐标直接取 AI 的连续决策，不按状态改写；RallyState（WAITING / DEFENDING /
ATTACKING / RECOVERING）主要用于显示与诊断。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from .. import core_config as core
from ..control.link import TARGET_MAX_AGE

if TYPE_CHECKING:
    from .vision_runtime import VisionResult

READY_POSITION = (core.RINK_CENTER_X, core.AI_HOME_Y)
ARRIVAL_TOLERANCE = core.STONE_RADIUS


class RallyState(Enum):
    WAITING = "WAITING"
    DEFENDING = "DEFENDING"
    ATTACKING = "ATTACKING"
    RECOVERING = "RECOVERING"


@dataclass(frozen=True)
class RallyDecision:
    state: RallyState
    target: tuple[float, float] | None
    reason: str
    direction: str
    mallet_position: tuple[float, float]
    mallet_source: str
    transitions: tuple[str, ...] = ()
    held_target: bool = False


# 遮挡保持：球槌压到球上时球被挡住，检测消失、轨道在宽限期后被丢弃；这时若回 READY，
# 球槌一退开球又出现，就会"逼近 → 遮挡 → 回位"循环。所以刚追过、且球槌还在最后目标附近时，
# 保持原目标让它把这一下做完。判据故意放宽（收紧时实测只保持一帧就放弃），超时一定回 READY。
OCCLUSION_HOLD_SECONDS = 1.0       # 刚丢多久之内算"可能只是被挡"
OCCLUSION_KEEP_RADIUS = 150.0      # 球槌离最后目标多近算"就是它挡的"（球台单位，约 136mm）

# 迟滞与防抖参数：消除状态机在分界线和速度零点附近的高频横跳
# （2026-10-29 场地 Y 方向改为各向同性单位，下面纯 Y 的量按 ×1.449 换算，毫米含义不变。）
MIDLINE_HYSTERESIS = 17.0          # 中线迟滞带（球台单位，约 16mm），进攻态需退至中线 +17 才解除
OUTGOING_ENTER_VY = 45.0           # 进入放手回位的速度门槛（高于 28~30 慢球抖动带，低于 60+ 真实击出球）
OUTGOING_EXIT_VY = 15.0            # 退出放手回位的速度门槛（高于静止阈值 8.0，覆盖 ±15 卡尔曼速度噪声）
STATE_DWELL_SECONDS = 0.03         # 最小状态驻留时间（30ms），防止单帧图像噪点引起状态来回抽搐
UNREACHABLE_RECOVER_DEBOUNCE_SECONDS = 0.10  # 离开不可达死角后的静止去抖（100ms），避免人手拨球瞬间触发大跨度回收再急反转


class RallyController:
    def __init__(self, reachable_bounds: tuple | None = None):
        """reachable_bounds: (left, right, top, bottom) —— 球槌**真能到**的范围（游戏坐标），
        来自 `plc.reachable_bounds`。用来判断"这颗停住的球还回不回收得动"。
        """
        self.state = RallyState.WAITING
        self.reachable_bounds = reachable_bounds
        # 遮挡保持与回位迟滞
        self._track_id = None
        self._last_target = None
        self._last_seen_at = 0.0
        self._last_active_state = RallyState.WAITING
        self._state_changed_at = 0.0
        self._letting_go = False
        self._unreachable_active = False
        self._unreachable_clear_since = None

    def reset(self) -> None:
        """清掉跨球记忆：换轨迹、无效状态、撤权/回零/重连后不能复活旧目标。"""
        self.state = RallyState.WAITING
        self._track_id = None
        self._last_target = None
        self._last_seen_at = 0.0
        self._last_active_state = RallyState.WAITING
        self._state_changed_at = 0.0
        self._letting_go = False
        self._unreachable_active = False
        self._unreachable_clear_since = None

    def _forget_puck(self) -> None:
        """目标被判无效时清掉遮挡保持与回位迟滞，避免下一帧恢复旧目标。"""
        self._last_target = None
        self._last_seen_at = 0.0
        self._letting_go = False

    def can_retrieve(self, stone) -> bool:
        """命令范围内是否存在朝真人方向安全接触的位置；排除后场侧边死角。"""
        if self.reachable_bounds is None:
            return True
        left, right, top, bottom = self.reachable_bounds
        contact = core.STONE_RADIUS + core.MALLET_RADIUS
        closest_x = min(max(stone.x, left), right)
        closest_y = min(stone.y, bottom)
        if stone.y <= top or math.hypot(stone.x - closest_x, stone.y - closest_y) >= contact:
            return False
        # 后场侧墙死角：球槌在 Y 上退不到球后方（stone.y < top + contact），
        # 且在 X 上也绕不到球外侧（贴近左右命令边界），此时从内侧靠近只会把球横向顶死在边墙/导轨上。
        in_rear_side_corner = (
            (stone.x < left + core.STONE_RADIUS or stone.x > right - core.STONE_RADIUS)
            and stone.y < top + contact
        )
        return not in_rear_side_corner
    def update(self, result: VisionResult, *, now: float, feedback=None,
               mallet_position=READY_POSITION) -> RallyDecision:
        track = result.track
        if track is not None and track.track_id != self._track_id:
            # 轨迹代号变了就是另一颗球：清掉旧球的回位迟滞和遮挡保持。
            # AI 已在换身份时 reset，这里必须同步，否则新球会继承旧球的 READY/追击状态。
            self.reset()
            self._track_id = track.track_id
        actual = (feedback is not None and feedback.valid
                  and 0 <= now - feedback.stamp <= TARGET_MAX_AGE
                  and all(math.isfinite(v) for v in (feedback.x, feedback.y)))
        position = (feedback.x, feedback.y) if actual else tuple(mallet_position)
        source = "PLC" if actual else "software"
        previous = self.state
        self.state = (RallyState.WAITING if math.dist(position, READY_POSITION) <= ARRIVAL_TOLERANCE
                      else RallyState.RECOVERING)
        target = READY_POSITION
        held_target = False
        reason = "no puck; READY"
        direction = "invalid"
        stone = result.curling_state
        fresh = (math.isfinite(now) and math.isfinite(result.frame.timestamp)
                 and 0 <= now - result.frame.timestamp <= core.MAX_FRAME_GAP)
        if not fresh:
            target = None
            self._forget_puck()
            reason = "stale camera frame; target cleared"
        elif stone is not None and (not all(math.isfinite(v) for v in
                                           (stone.x, stone.y, stone.vx, stone.vy, stone.timestamp))
                                    or not 0 <= now - stone.timestamp <= core.MAX_FRAME_GAP
                                    or not core.RINK_LEFT <= stone.x <= core.RINK_RIGHT
                                    or not core.RINK_TOP <= stone.y <= core.RINK_BOTTOM):
            target = None
            self._forget_puck()
            reason = "invalid/stale puck state; target cleared"
        elif result.track_confirmed and stone is not None:
            # 进入和退出回位使用不同速度门槛，避免速度估计抖动时反复切换。
            outgoing_vy = OUTGOING_EXIT_VY if self._letting_go else OUTGOING_ENTER_VY
            if stone.speed <= core.STONE_STOP_SPEED:
                direction = "still"
            elif stone.vy > outgoing_vy:
                direction = "outgoing"
            elif stone.vy < -core.STONE_STOP_SPEED:
                direction = "incoming"
            else:
                direction = "lateral"

            # 中线空间迟滞：若当前正在进攻，冰壶需退回到中线以远（> 中线 + MIDLINE_HYSTERESIS）才解除进攻；
            # 尚未进攻时，冰壶一旦踏入机器半场（<= 中线）立即触发进攻。
            if previous == RallyState.ATTACKING:
                machine_half = stone.y <= (core.RINK_CENTER_Y + MIDLINE_HYSTERESIS)
            else:
                machine_half = stone.y <= core.RINK_CENTER_Y

            puck_stopped = direction == "still"
            # 冰壶明确朝对方飞（direction == "outgoing"）时直接回 READY，绝不在后面猛追再急刹折返；
            # 若打轻了没出半场，等它减速停下（不再是 outgoing）后再上去回收。
            leaving = direction == "outgoing"
            self._letting_go = leaving
            if not leaving:
                # 状态与目标防抖：在 ATTACKING 与 DEFENDING 之间切换时受最小驻留时间保护
                desired_state = RallyState.ATTACKING if machine_half else RallyState.DEFENDING
                held_state = (previous in (RallyState.ATTACKING, RallyState.DEFENDING)
                              and desired_state != previous
                              and now - self._state_changed_at < STATE_DWELL_SECONDS)
                if held_state:
                    self.state = previous
                else:
                    self.state = desired_state
                decision = result.ai_decision
                if decision is None or not all(math.isfinite(v) for v in (decision.target_x, decision.target_y)):
                    target = None
                    self._forget_puck()
                    reason = "invalid/missing AI target; target cleared"
                elif (machine_half
                      and (puck_stopped or stone.speed <= OUTGOING_EXIT_VY
                           or stone.y < position[1] or decision.stalled_stone_phase != "idle")
                      and not self.can_retrieve(stone)):
                    # 不能盲目直穿身后的球回 READY，也绝不在后场/死角不可达区里跟着噪点乱跑。
                    self.state = RallyState.RECOVERING
                    target = None
                    reason = (f"puck unreachable (stopped at y={stone.y:.0f}, "
                              f"no goal-side contact): target cleared; move puck manually")
                    self._last_target = None
                    self._unreachable_active = True
                    self._unreachable_clear_since = None
                else:
                    debouncing_unreachable = False
                    if not machine_half:
                        self._unreachable_active = False
                        self._unreachable_clear_since = None
                    elif self._unreachable_active:
                        if direction == "incoming" and stone.speed > OUTGOING_ENTER_VY:
                            self._unreachable_active = False
                            self._unreachable_clear_since = None
                        else:
                            if self._unreachable_clear_since is None:
                                self._unreachable_clear_since = now
                            if now - self._unreachable_clear_since < UNREACHABLE_RECOVER_DEBOUNCE_SECONDS:
                                debouncing_unreachable = True
                                self.state = RallyState.RECOVERING
                                target = None
                                self._last_target = None
                                reason = "puck leaving unreachable zone: debounce before retrieve"
                            else:
                                self._unreachable_active = False
                                self._unreachable_clear_since = None
                    if not debouncing_unreachable:
                        if machine_half and puck_stopped:
                            # 死球（冰壶在自己半场停住）必须上去回收，否则回合停住
                            reason = "machine-half puck stopped: retrieve"
                        elif machine_half:
                            reason = "machine-half puck moving: pursue"
                        else:
                            reason = "human-half puck: defend/prepare"
                        if held_state and self._last_target is not None:
                            # 驻留只锁策略对应的纵向位置，横向拦截点继续跟最新决策走：
                            # 整个坐标冻住会把 X 也压 80ms，随后再一起跳，拦快球更吃反应。
                            target = (decision.target_x, self._last_target[1])
                        else:
                            target = (decision.target_x, decision.target_y)
                        # 防守线后方（后场盲区边缘）不保留遮挡保持目标，避免盲区丢帧/重现时来回乱跑
                        self._last_target = None if stone.y < core.AI_HOME_Y else target
                        self._last_active_state = self.state
            else:
                reason = "puck moving away; READY"
                # 主动回 READY 时清掉旧目标，否则之后一次遮挡会把陈旧的追击点复活
                self._last_target = None
                self._unreachable_active = False
                self._unreachable_clear_since = None
            # 保持期只能从真实观测算起：漏检帧的 stone 是 Kalman 外推值，
            # 用当前帧时间续期会让低帧率下的遮挡保持被盲预测帧无限拉长。
            self._last_seen_at = (result.track.last_timestamp
                                  if result.track is not None else now)
        else:
            self._unreachable_clear_since = None
            # 遮挡保持（见 OCCLUSION_* 常量）
            if (self._last_target is not None
                    and 0 <= now - self._last_seen_at <= OCCLUSION_HOLD_SECONDS
                    and math.dist(position, self._last_target) <= OCCLUSION_KEEP_RADIUS):
                target = self._last_target
                self.state = self._last_active_state
                held_target = True
                reason = "puck hidden by mallet: hold target"
            elif self._last_target is not None:
                # 没保持成功时写明是超时还是球槌离太远；age 取整到秒，免得每帧都变、把日志刷屏
                age = now - self._last_seen_at
                gap = math.dist(position, self._last_target)
                reason = f"no puck; READY (hold rejected: age={age:.0f}s gap={gap:.0f})"
        if self.state != previous:
            self._state_changed_at = now
            transitions = (f"{previous.value} -> {self.state.value}: {reason}",)
        else:
            transitions = ()
        return RallyDecision(self.state, target, reason, direction, position, source, transitions,
                             held_target=held_target)
