"""电脑球槌的目标决策。"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from . import core_config as core
from .physics import StoneMotion, clamp
from .game_state import GameState
from .prediction import PredictionState, TrajectoryPredictor

AI_SERVE_SETUP_GAP = 6.0

# 冲门快球"守门线"模式的迟滞。守门线（Y=防守线）和追球（Y≈冰壶）两种目标在 Y 上
# 相差约 160 单位（≈210mm），判据若只是单个阈值，速度估计的噪声就会让 Y 目标在两者
# 之间来回跳（仿真：±15 速度噪声下 1.2s 内跳 37 次），实机表现为前后急刹、反复折返。
# 进入要求明确冲门，退出要求明确减速或明确偏离球门，中间保持上一次的判断。
# （2026-10-29 场地 Y 方向改为各向同性单位，原 -60 / -20 按 ×1.449 换算，毫米含义不变。）
FAST_SHOT_ENTER_VY = -87.0
FAST_SHOT_EXIT_VY = -29.0
# 非冲门来球的判据（同上换算，原 -25）
INCOMING_VY = -36.0
FAST_SHOT_ENTER_MARGIN = core.STONE_RADIUS
FAST_SHOT_EXIT_MARGIN = core.STONE_RADIUS * 3.0
# 迎击：终点模式下球槌开到目标就停住，球只是撞上一个静止的球槌弹回去。
# 冰壶再过 STRIKE_WINDOW 秒就碰到球槌时，把目标沿来球方向往回推 STRIKE_THROUGH，
# 球槌在接触瞬间还在朝球冲，把球打回去。窗口之前照常等在原位，不提前离开防守位置。
STRIKE_WINDOW = 0.20
STRIKE_WINDOW_EXIT = 0.22       # 迎击时间迟滞退出阈值（秒），承诺迎击后防止边界时间抖动退回
STRIKE_THROUGH = 80.0
SLOW_ATTACK_SPEED = 120.0       # 慢球可控进攻速度上限（先完成 X 横向对齐，再沿 Y 纵向击球）
FAST_STRIKE_SPEED = 240.0       # 迎击满冲量速度门槛（低速按比例衰减并限制过冲）
ATTACK_ALIGN_ENTER = core.STONE_RADIUS * 0.75
ATTACK_ALIGN_EXIT = core.STONE_RADIUS + core.MALLET_RADIUS * 0.35
RETRIEVE_EXIT_SPEED = 25.0      # 死球回收退出速度门槛（覆盖 ±15 卡尔曼速度噪声，防阶段反复重置）
RETRIEVE_SLIDING_VY = 18.0      # 身后球向底线滑行让道门槛（高于静止视觉噪声）
ATTACK_HYSTERESIS = 17.0        # 进攻区空间迟滞（与 Rally MIDLINE_HYSTERESIS 保持一致，约 15.5mm）
@dataclass
class AIDecision:
    target_x: float
    target_y: float
    stalled_stone_phase: str
    reaction_timer: float = 0.0


class AirHockeyAI:
    """只根据状态快照给目标，不直接改游戏实体。"""

    def __init__(self, predictor=None, mallet_speed=None, recovery_bounds=None) -> None:
        self.predictor = predictor or TrajectoryPredictor()
        self._random = random.Random()
        # 球槌速度估计（球台单位/秒）；给了才做"提前量"，None 时直接瞄冰壶当前位置
        self.mallet_speed = float(mallet_speed) if mallet_speed else None
        # 死球回收的粘性开关：绕到球后面时已离球超出门限，不粘住会被拉回球边来回震荡
        self._retrieving = False
        # 回收走到第几步（只前进不后退）。实机没人推进 GameState.stalled_stone_phase，由 AI 自己算
        self._retrieve_step = 0
        self._retrieve_side: float | None = None
        self._retrieve_anchor: tuple[float, float] | None = None
        # 可覆盖范围（left, right, top, bottom，游戏坐标），来自 plc.reachable_bounds；None = 不额外限制
        self.recovery_bounds = recovery_bounds
        # 冲门快球"守门线"模式（带迟滞，见 FAST_SHOT_* 常量）
        self._goal_guard = False
        # 进攻区追击粘性状态（带迟滞，防止中线处目标在进攻与防守之间大幅横跳）
        self._attacking = False
        # 慢球进攻横向对齐状态（带迟滞，未对齐前禁止横梁提前跨球）
        self._attack_aligned = False
        # 迎击承诺阶段（防止迎击时间窗口边界产生约 54.5mm 目标跳变）
        self._striking = False
    def reset(self) -> None:
        """清掉跨帧的粘性状态（换了一颗球 / 轨迹丢失时由调用方调用）。

        死球回收和冲门迟滞都是"针对这颗球"的记忆；不清的话，上一颗球回收到 striking
        之后，新放的一颗静止球会直接从 striking 开始，跳过侧移/绕后/对齐斜着去推。
        """
        self._retrieving = False
        self._retrieve_step = 0
        self._retrieve_side = None
        self._retrieve_anchor = None
        self._goal_guard = False
        self._attacking = False
        self._attack_aligned = False
        self._striking = False

    def update(self, state: GameState, dt: float, *, prediction: PredictionState | None = None) -> AIDecision:
        """按难度反应延迟刷新目标。"""
        if state.awaiting_serve and state.current_server == "ai":
            return replace(self.choose_target(state, prediction=prediction), reaction_timer=state.reaction_timer)
        reaction_timer = state.reaction_timer - dt
        if reaction_timer <= 0:
            reaction_timer = state.difficulty.reaction_delay
            return replace(self.choose_target(state, prediction=prediction), reaction_timer=reaction_timer)
        return AIDecision(state.target_x, state.target_y, state.stalled_stone_phase, reaction_timer)

    def choose_target(self, state: GameState, *, prediction: PredictionState | None = None) -> AIDecision:
        if state.awaiting_serve:
            return self._choose_serve_target(state)

        difficulty = state.difficulty
        error = self._random.uniform(-difficulty.aim_error, difficulty.aim_error)
        safe_left = core.RINK_LEFT + core.MALLET_RADIUS
        safe_right = core.RINK_RIGHT - core.MALLET_RADIUS
        # 下限放到球槌边缘贴后墙，防守线后方的行程也能用
        safe_top = core.RINK_TOP + core.MALLET_RADIUS
        safe_bottom = core.RINK_CENTER_Y - core.MALLET_RADIUS
        # 机器真实可达范围在这里统一收窄、覆盖所有分支：否则 AI 会瞄轴够不到的点，
        # 下发时被夹到包络边缘，机械臂长期顶在边上。只收窄不放宽。
        if self.recovery_bounds is not None:
            left, right, top, bottom = self.recovery_bounds
            safe_left, safe_right = max(safe_left, left), min(safe_right, right)
            safe_top, safe_bottom = max(safe_top, top), min(safe_bottom, bottom)
        stone_speed = math.hypot(state.stone.vx, state.stone.vy)
        stone_behind_ai = state.stone.y < state.ai_y - core.STONE_RADIUS * 0.35
        anchor_moved = (
            self._retrieve_anchor is not None
            and math.hypot(state.stone.x - self._retrieve_anchor[0],
                           state.stone.y - self._retrieve_anchor[1]) > core.STONE_RADIUS * 0.8
        )
        # 球真正动起来才退出死球回收；静止球在 ±15 卡尔曼速度噪声下保持回收阶段不重置
        if (stone_speed > RETRIEVE_EXIT_SPEED
                or (stone_speed > core.STONE_STOP_SPEED and anchor_moved)
                or (state.stone.vy > core.STONE_STOP_SPEED and not stone_behind_ai)):
            self._retrieving = False
            self._retrieve_step = 0
            self._retrieve_side = None
            self._retrieve_anchor = None
        stone_near_center = state.stone.y <= core.RINK_CENTER_Y + core.STONE_RADIUS + 2.0
        # 冲门判断与下面的防守分支共用一次预测（实时链路会直接传进来）
        if prediction is None and state.stone.vy < FAST_SHOT_EXIT_VY:
            prediction = self.predictor.predict(state.stone)
        if stone_behind_ai and stone_speed <= RETRIEVE_EXIT_SPEED and state.stone.vy >= -RETRIEVE_SLIDING_VY:
            self._retrieving = True
        if stone_behind_ai or (
            (self._retrieving or state.stalled_stone_phase != "idle")
            and stone_speed <= RETRIEVE_EXIT_SPEED
        ):
            self._goal_guard = False
            self._attacking = False
            self._attack_aligned = False
            self._striking = False
            if self._retrieve_anchor is None:
                self._retrieve_anchor = (state.stone.x, state.stone.y)
            phase = self._retrieve_phase(state, safe_left, safe_right, safe_top, safe_bottom)
            if (state.stalled_stone_phase in self.RETRIEVE_PHASES
                    and self.RETRIEVE_PHASES.index(state.stalled_stone_phase) > self._retrieve_step):
                self._retrieve_step = self.RETRIEVE_PHASES.index(state.stalled_stone_phase)
                phase = state.stalled_stone_phase
            return self._choose_stalled_stone_target(
                replace(state, stalled_stone_phase=phase),
                safe_left, safe_right, safe_top, safe_bottom)
        stalled_stone_phase = "idle"

        contact = core.STONE_RADIUS + core.MALLET_RADIUS
        attack_threshold = difficulty.attack_line + (ATTACK_HYSTERESIS if self._attacking else 0.0)
        stone_in_attack_zone = state.stone.y <= attack_threshold
        if stone_speed <= RETRIEVE_EXIT_SPEED and stone_near_center:
            self._goal_guard = False
            self._attacking = False
            self._striking = False
            # 球槌还没到球边：照旧瞄球心；已在球边而球不动：改用停滞球规划器绕到后面推。
            # 击球点 stone.y + MALLET_RADIUS 必须在行程内才推得动；进入回收后保持粘性直到球动起来。
            reach = contact * 1.6
            can_push = state.stone.y + core.MALLET_RADIUS <= safe_bottom
            if not can_push:
                self._retrieving = False
                self._retrieve_step = 0
                self._retrieve_side = None
                self._retrieve_anchor = None
            elif self._retrieving or math.hypot(state.ai_x - state.stone.x,
                                                state.ai_y - state.stone.y) <= reach:
                self._retrieving = True
                if self._retrieve_anchor is None:
                    self._retrieve_anchor = (state.stone.x, state.stone.y)
                phase = self._retrieve_phase(state, safe_left, safe_right, safe_top, safe_bottom)
                if (state.stalled_stone_phase in self.RETRIEVE_PHASES
                        and self.RETRIEVE_PHASES.index(state.stalled_stone_phase) > self._retrieve_step):
                    self._retrieve_step = self.RETRIEVE_PHASES.index(state.stalled_stone_phase)
                    phase = state.stalled_stone_phase
                return self._choose_stalled_stone_target(
                    replace(state, stalled_stone_phase=phase),
                    safe_left, safe_right, safe_top, safe_bottom)
            aim_x = clamp(state.stone.x + error, safe_left, safe_right)
            aim_y = clamp(state.stone.y, safe_top, safe_bottom)
            align_limit = ATTACK_ALIGN_EXIT if self._attack_aligned else ATTACK_ALIGN_ENTER
            self._attack_aligned = abs(state.ai_x - aim_x) <= align_limit
            # 若横梁已逼近静止球接触范围而 X 仍未对齐，先停住 Y 完成 X 对齐，防止横梁提前跨球
            if not self._attack_aligned and state.stone.y - state.ai_y <= contact:
                aim_y = clamp(min(state.ai_y, state.stone.y - contact), safe_top, safe_bottom)
            return AIDecision(aim_x, aim_y, stalled_stone_phase)

        # 冲门快球拦截优先：冰壶冲向我方球门（vy 足够负、在球槌前方），
        # 预测轨迹真的能滑到防守线，且穿过防守线的位置落在球门有效防御区内：
        # 不前扑迎球（迎球会缩短反应时间导致漏球），守在防守线（Y = ai_home_y）
        # 提前横移到预判截获点堵截。进入/退出带迟滞，见 FAST_SHOT_* 常量。
        guard = self._goal_guard_decision(state, prediction, error,
                                          safe_left, safe_right, safe_top, safe_bottom)
        if guard is not None:
            self._attacking = False
            self._attack_aligned = False
            return guard

        # 冰壶在自己前方且进了攻击区才主动追；可控慢球先完成 X 对齐再纵向击球，快球直接协同拦截
        if stone_in_attack_zone and not stone_behind_ai:
            self._attacking = True
            lead_x, lead_y = self._lead_target(state, prediction)
            aim_x = clamp(lead_x + error, safe_left, safe_right)
            align_limit = ATTACK_ALIGN_EXIT if self._attack_aligned else ATTACK_ALIGN_ENTER
            # 按预测拦截点 aim_x 判定对齐；叠加 |ai_x - stone.x| <= contact 在高速斜射
            # （|lead_x - stone.x| > contact）时会数学互斥，导致球槌站到 lead_x 仍锁死 Y。
            self._attack_aligned = abs(state.ai_x - aim_x) <= align_limit
            live_incoming = (
                self.mallet_speed is not None
                and state.stone.vy < -core.STONE_STOP_SPEED
            )
            if (
                not self._attack_aligned
                and (
                    live_incoming
                    or (
                        stone_speed <= SLOW_ATTACK_SPEED
                        and (state.stone.vy < -core.STONE_STOP_SPEED or state.stone.y - state.ai_y <= contact)
                    )
                )
            ):
                self._striking = False
                if state.stone.vy < -core.STONE_STOP_SPEED:
                    # X 未对齐前稳住 Y（单轴模式下防止 Y 独立全速前冲造成侧擦偏球），在防守线附近锁回 ai_home_y
                    hold_y = (state.ai_home_y
                              if abs(state.ai_y - state.ai_home_y) <= 8.0
                              else state.ai_y)
                else:
                    hold_y = min(state.ai_y, state.stone.y - contact)
                return AIDecision(
                    aim_x,
                    clamp(hold_y, safe_top, safe_bottom),
                    stalled_stone_phase,
                )
            if state.stone.y <= state.ai_y + contact:
                lead_y = max(lead_y, state.ai_y)
                if not self._attack_aligned:
                    lead_y = min(lead_y, max(state.ai_y, state.stone.y - core.STONE_RADIUS))
            strike_x, strike_y = self._strike_through(state, aim_x, lead_y)
            return AIDecision(
                clamp(strike_x, safe_left, safe_right),
                clamp(strike_y, safe_top, safe_bottom),
                stalled_stone_phase,
            )

        self._attacking = False
        self._attack_aligned = False
        if state.stone.vy < INCOMING_VY:
            # 冲门快球之外的来球（含先撞墙再进门的）：预判它从防守线哪个 X 穿过。
            # 仿真难度的 prediction 系数靠这一支区分强弱，不能并进冲门快球那一支。
            predicted_x = self._predict_stone_x(state, state.ai_home_y, prediction)
            target_x = clamp(self._blend_with_center(predicted_x, difficulty) + error, safe_left, safe_right)
        elif difficulty.attack_line >= core.RINK_CENTER_Y:
            # 实时首帧速度尚未知，先按当前位置对齐防守；仿真难度不变。
            lead_x, _lead_y = self._lead_target(state, prediction)
            target_x = clamp(lead_x + error, safe_left, safe_right)
        else:
            target_x = clamp(core.RINK_CENTER_X + error * 0.35, safe_left, safe_right)
        strike_x, strike_y = self._strike_through(state, target_x, state.ai_home_y)
        return AIDecision(clamp(strike_x, safe_left, safe_right), clamp(strike_y, safe_top, safe_bottom),
                          stalled_stone_phase)

    def _goal_guard_decision(self, state, prediction, error, safe_left, safe_right, safe_top, safe_bottom):
        """冲门球：守在防守线上、横移到穿线点堵截；不是冲门球返回 None。"""
        guard_y = (state.ai_home_y if state.stone.y >= state.ai_home_y
                   else max(safe_top, min(state.ai_y, state.stone.y - core.STONE_RADIUS)))
        vy_limit = FAST_SHOT_EXIT_VY if self._goal_guard else FAST_SHOT_ENTER_VY
        margin = FAST_SHOT_EXIT_MARGIN if self._goal_guard else FAST_SHOT_ENTER_MARGIN
        self._goal_guard = False
        if state.stone.vy >= vy_limit:
            return None
        approach = self._current_approach(prediction.trajectory)
        # 滑不到这条线就停下的慢球不算冲门 —— 这种球应该上前击打
        if not any(point_y <= guard_y for _x, point_y in approach):
            return None
        threat_x = self._predict_stone_x(state, core.RINK_TOP, prediction)
        if not core.GOAL_LEFT - margin <= threat_x <= core.GOAL_RIGHT + margin:
            return None
        self._goal_guard = True
        predicted_x = self._predict_stone_x(state, guard_y, prediction)
        blended_x = self._blend_with_center(predicted_x, state.difficulty)
        strike_x, strike_y = self._strike_through(state, blended_x + error, guard_y)
        return AIDecision(clamp(strike_x, safe_left, safe_right), clamp(strike_y, safe_top, safe_bottom), "idle")

    @staticmethod
    def _blend_with_center(predicted_x, difficulty):
        """按难度的 prediction 系数，在场地中线和预测穿线点之间取值。"""
        return core.RINK_CENTER_X * (1.0 - difficulty.prediction) + predicted_x * difficulty.prediction

    def _strike_through(self, state: GameState, target_x: float, target_y: float):
        """冰壶快要碰到等在 target 的球槌时，把目标沿来球方向往回推，让球槌迎着球打出去。"""
        vx, vy = state.stone.vx, state.stone.vy
        speed = math.hypot(vx, vy)
        if speed <= RETRIEVE_EXIT_SPEED or vy >= -core.STONE_STOP_SPEED or state.stone.y < state.ai_y:
            self._striking = False
            return target_x, target_y
        dx, dy = target_x - state.stone.x, target_y - state.stone.y
        contact = core.STONE_RADIUS + core.MALLET_RADIUS
        gap_target = math.hypot(dx, dy) - contact
        gap_mallet = math.hypot(state.ai_x - state.stone.x, state.ai_y - state.stone.y) - contact
        gap = max(gap_target, gap_mallet)
        approaching = (dx * vx + dy * vy) > 0.0 or (
            (state.ai_x - state.stone.x) * vx + (state.ai_y - state.stone.y) * vy > 0.0
        )
        on_path = abs(dx * vy - dy * vx) / speed <= contact
        time_to_contact = gap / speed - state.control_delay
        strike_dist = STRIKE_THROUGH * min(1.0, speed / FAST_STRIKE_SPEED)

        if self._striking:
            # 迎击承诺阶段与退出条件：球反弹离开、横向失准、偏离轨迹、或超出退出迟滞时间窗口
            aligned_x = abs(state.ai_x - target_x) <= ATTACK_ALIGN_EXIT
            if not aligned_x or not approaching or not on_path or time_to_contact > STRIKE_WINDOW_EXIT:
                self._striking = False
                return target_x, target_y
        else:
            # 球槌必须已在目标位置附近且已完成横向对齐：X 未对齐时前推会让横梁提前跨过球
            aligned_x = abs(state.ai_x - target_x) <= ATTACK_ALIGN_ENTER
            waiting = aligned_x and math.hypot(state.ai_x - target_x, state.ai_y - target_y) <= STRIKE_THROUGH
            if not waiting or not approaching or not on_path or time_to_contact > STRIKE_WINDOW:
                return target_x, target_y
            self._striking = True

        strike_x = target_x - vx / speed * strike_dist
        strike_y = target_y - vy / speed * strike_dist
        if speed <= SLOW_ATTACK_SPEED:
            strike_y = min(strike_y, state.stone.y + core.MALLET_RADIUS)
        return strike_x, strike_y
    def advance_serve_phase(self, state: GameState, dt: float) -> str:
        """AI 开球时，就位了才切到击球阶段。"""
        if not (state.awaiting_serve and state.current_server == "ai" and state.serve_phase == "positioning"):
            return state.serve_phase
        arrival_tolerance = max(2.0, state.difficulty.ai_speed * dt)
        if math.hypot(state.ai_x - core.RINK_CENTER_X, state.ai_y - self._serve_setup_y()) <= arrival_tolerance:
            return "striking"
        return state.serve_phase

    @staticmethod
    def _serve_setup_y() -> float:
        """AI 开球时球槌的站位：中线后方隔一个冰壶。"""
        return core.RINK_CENTER_Y - core.MALLET_RADIUS - core.STONE_RADIUS - AI_SERVE_SETUP_GAP

    def _choose_serve_target(self, state: GameState) -> AIDecision:
        if state.current_server == "ai":
            if state.serve_phase == "positioning":
                target_y = self._serve_setup_y()
            else:
                target_y = core.RINK_CENTER_Y
        else:
            target_y = state.ai_home_y
        return AIDecision(core.RINK_CENTER_X, target_y, state.stalled_stone_phase)

    def _choose_stalled_stone_target(self, state, safe_left, safe_right, safe_top, safe_bottom) -> AIDecision:
        """先侧移、后退、对齐，避免穿过身后的冰壶造成乌龙球。"""
        clearance, tolerance, staging_y = self._retrieve_geometry(state.stone.y)
        staging_y = clamp(staging_y, safe_top, safe_bottom)
        # 同一颗球回收期间锁定绕行方向，不因阶段切换或球心观测抖动而反复换边。
        if self._retrieve_side is None:
            side_x = state.target_x if state.stalled_stone_phase == "sidestepping" else state.ai_x
            side = 1.0 if side_x >= state.stone.x else -1.0
            if not safe_left <= state.stone.x + side * clearance <= safe_right:
                side = -side
            self._retrieve_side = side
        else:
            side = self._retrieve_side
            if (not safe_left <= state.stone.x + side * clearance <= safe_right
                    and safe_left <= state.stone.x - side * clearance <= safe_right):
                side = -side
                self._retrieve_side = side
        staging_x = clamp(state.stone.x + side * clearance, safe_left, safe_right)
        striking_x = clamp(state.stone.x, safe_left, safe_right)
        phase_idx = (self.RETRIEVE_PHASES.index(state.stalled_stone_phase)
                     if state.stalled_stone_phase in self.RETRIEVE_PHASES else 0)
        striking = phase_idx >= 3 and state.stone.y >= state.ai_y - core.STONE_RADIUS * 0.35
        aligning = phase_idx >= 2 and state.ai_y <= staging_y + tolerance * 2.0
        if not striking and not aligning and state.ai_y > staging_y + tolerance:
            side_gap = (core.STONE_RADIUS + core.MALLET_RADIUS
                        if phase_idx >= 1 else clearance - tolerance)
            if abs(state.ai_x - state.stone.x) < side_gap or state.stone.vy < -RETRIEVE_SLIDING_VY:
                return AIDecision(staging_x, state.ai_y, "sidestepping")
            return AIDecision(staging_x, staging_y, "positioning")
        # 实机若连球心后方都退不到，不能对齐后从前侧把球推向自家门。
        if self.recovery_bounds is not None and state.stone.y <= safe_top:
            return AIDecision(staging_x, staging_y, "positioning")
        if not striking and abs(state.ai_x - striking_x) > tolerance:
            return AIDecision(striking_x, staging_y, "aligning")
        return AIDecision(
            striking_x,
            clamp(state.stone.y + core.MALLET_RADIUS, safe_top, safe_bottom),
            "striking",
        )

    # 提前量的上限（秒）。再长没有意义 —— 球早就变向或被撞了。
    MAX_LEAD_TIME = 0.6

    RETRIEVE_PHASES = ("sidestepping", "positioning", "aligning", "striking")

    @staticmethod
    def _retrieve_geometry(stone_y):
        """回收用的 (侧移间距, 到位容差, 未夹取的绕后站位 y)。"""
        contact = core.STONE_RADIUS + core.MALLET_RADIUS
        clearance = contact + 8.0
        back_line = core.RINK_TOP + core.MALLET_RADIUS + core.GOAL_POST_RADIUS + 8.0
        return clearance, max(3.0, contact * 0.1), max(back_line, stone_y - clearance)

    def _retrieve_phase(
        self,
        state,
        safe_left: float = core.RINK_LEFT + core.MALLET_RADIUS,
        safe_right: float = core.RINK_RIGHT - core.MALLET_RADIUS,
        safe_top: float = core.RINK_TOP + core.MALLET_RADIUS,
        safe_bottom: float = core.RINK_CENTER_Y - core.MALLET_RADIUS,
    ) -> str:
        """按球槌当前位置判断回收走到哪一步，只前进不后退。

        推球时球槌会越过绕后站位线，若按位置重算就会退回侧移、又绕一圈。
        必须按夹取后的可达站位（staging_y / striking_x）判定到位，否则实机行程受限时永远卡在 positioning。
        """
        clearance, tolerance, staging_y = self._retrieve_geometry(state.stone.y)
        staging_y = clamp(staging_y, safe_top, safe_bottom)
        striking_x = clamp(state.stone.x, safe_left, safe_right)
        behind = state.ai_y <= staging_y + tolerance
        aligned = abs(state.ai_x - striking_x) <= tolerance
        if behind and aligned:
            natural = "striking"
        elif behind:
            natural = "aligning"
        elif abs(state.ai_x - state.stone.x) < clearance - tolerance:
            natural = "sidestepping"
        else:
            natural = "positioning"
        current = self.RETRIEVE_PHASES[self._retrieve_step]
        if self.RETRIEVE_PHASES.index(natural) > self._retrieve_step:
            current = natural
            self._retrieve_step = self.RETRIEVE_PHASES.index(natural)
        return current

    def _lead_target(self, state: GameState, prediction: PredictionState | None):
        """把目标从"冰壶现在的位置"提前到"球槌来得及赶到的、冰壶将要经过的位置"。

        按真实物理（摩擦、撞墙反弹）逐微步推演冰壶，取第一个满足
            |冰壶(t) − 球槌| ≤ mallet_speed · (t - control_delay)
        的点；MAX_LEAD_TIME 内都赶不上时，瞄冰壶在 MAX_LEAD_TIME 时的位置（仍在它前方的路径上）。
        追不上时不能退回瞄冰壶当前位置（会把球槌从拦截点叫走、一路追在球后面），
        也不能反复迭代"距离/速度"（冰壶比球槌快时会发散）。没有球槌速度模型时原样返回。
        """
        if self.mallet_speed is None or self.mallet_speed <= 0.0:
            return state.stone.x, state.stone.y
        stone = state.stone
        if math.hypot(stone.vx, stone.vy) <= RETRIEVE_EXIT_SPEED:
            return state.stone.x, state.stone.y          # 基本静止或处于噪声带内，提前量没有意义
        delay = state.control_delay
        # 横向高速球的目标过早跨过对齐窗口会让 Y 一直等待。
        # 只用一半的进入容差做额外横移，给跟随误差和观测抖动留余量。
        if stone.vx:
            delay = min(delay, 0.5 * ATTACK_ALIGN_ENTER / abs(stone.vx))
        if prediction is not None and prediction.source_state is stone and prediction.lead_samples:
            for elapsed, x, y in prediction.lead_samples:
                if elapsed > self.MAX_LEAD_TIME + 1e-9:
                    break
                if max(abs(x - state.ai_x), abs(y - state.ai_y)) <= self.mallet_speed * (elapsed - delay):
                    return x, y
            last_t, x, y = prediction.lead_samples[-1]
            if last_t <= self.MAX_LEAD_TIME + 1e-9 and (
                    last_t >= self.MAX_LEAD_TIME - 1e-9 or last_t >= prediction.duration):
                return x, y
        # 独立调用 AI 或自定义预测器未提供完整微步时保留原推演路径。
        motion = StoneMotion(stone.x, stone.y)
        motion.set_immediate_velocity(stone.vx, stone.vy)
        substep = core.PREDICTION_SUBSTEP
        elapsed = 0.0
        while elapsed < self.MAX_LEAD_TIME - 1e-9:
            step_dt = min(substep, self.MAX_LEAD_TIME - elapsed)
            motion.step(step_dt)
            elapsed += step_dt
            # 单轴 X/Y 独立全速运动，到达时间由较大轴位移（切比雪夫距离）决定
            if max(abs(motion.x - state.ai_x), abs(motion.y - state.ai_y)) <= self.mallet_speed * (elapsed - delay):
                break
            if abs(motion.vx) < 1e-9 and abs(motion.vy) < 1e-9 and not motion.response_active:
                break
        return motion.x, motion.y

    @staticmethod
    def _current_approach(trajectory):
        """只取冰壶本次朝本方球门逼近的轨迹段；一旦反弹远离（y 回升），后续折返不算本次威胁。"""
        if not trajectory:
            return []
        approach = [trajectory[0]]
        for point in trajectory[1:]:
            if point[1] > approach[-1][1] + core.COLLISION_EPSILON:
                break
            approach.append(point)
        return approach

    def _predict_stone_x(
        self, state: GameState, target_y: float, prediction: PredictionState | None = None
    ) -> float:
        """从共享 TrajectoryPredictor 的 PredictionState 中获取冰壶本次逼近到达 target_y 横线附近时的横坐标。"""
        trajectory = self._current_approach(
            (prediction if prediction is not None else self.predictor.predict(state.stone)).trajectory
        )
        if not trajectory:
            return state.stone.x
        if len(trajectory) == 1:
            return trajectory[0][0]

        for (x0, y0), (x1, y1) in zip(trajectory[:-1], trajectory[1:]):
            if (y0 <= target_y <= y1) or (y1 <= target_y <= y0):
                dy = y1 - y0
                if abs(dy) > 1e-9:
                    t = (target_y - y0) / dy
                    return x0 + t * (x1 - x0)
                return (x0 + x1) * 0.5

        closest_point = min(trajectory, key=lambda pt: abs(pt[1] - target_y))
        return closest_point[0]
