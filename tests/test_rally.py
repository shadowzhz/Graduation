"""直接防守/主动击球、回位及 PLC 目标边界。"""

from dataclasses import replace
import math
import time
from unittest.mock import patch

import cv2
import numpy as np

from air_hockey import core_config as core
from air_hockey.ai import AirHockeyAI
from air_hockey.app.rally import (
    MIDLINE_HYSTERESIS,
    OCCLUSION_HOLD_SECONDS,
    OCCLUSION_KEEP_RADIUS,
    READY_POSITION,
    RallyController,
    RallyState,
)
from air_hockey.app.vision_runtime import VisionResult, VisionRuntime
from air_hockey.camera.types import Frame
from air_hockey.control import PLCLink, PlcControlAdapter
from air_hockey.control import PLCFeedback
from air_hockey.prediction import TrajectoryPredictor
from air_hockey.vision.types import Detection, Track, TrackState
from air_hockey.game_state import CurlingState, GameState
from air_hockey.app.live import LiveSession, submit_rally_target


def observation(t, *, x=420.0, y=704.0, vx=0.0, vy=-300.0, hard=True,
                confirmed=True, identity=1, mallet=READY_POSITION, ai=None):
    stone = CurlingState(x, y, vx, vy, timestamp=t)
    prediction = TrajectoryPredictor().predict(stone)
    state = GameState(
        ai_x=mallet[0], ai_y=mallet[1], ai_home_y=READY_POSITION[1],
        target_x=mallet[0], target_y=mallet[1], stone=stone,
        awaiting_serve=False, current_server="player", serve_phase="idle",
        stalled_stone_phase="idle", reaction_timer=0,
        difficulty=replace(core.DIFFICULTIES["普通"], aim_error=0, prediction=1,
                           reaction_delay=0, attack_line=core.RINK_CENTER_Y),
    )
    decision = (ai or AirHockeyAI()).choose_target(state, prediction=prediction)
    return VisionResult(
        frame=Frame(np.zeros((20, 20, 3), np.uint8), timestamp=t),
        detection=Detection(x, y, 14, 700, t) if hard else None,
        track=Track(identity, x, y, 14, vx=vx, vy=vy, last_timestamp=t,
                    state=TrackState.ACTIVE if confirmed else TrackState.LOST),
        track_confirmed=confirmed, curling_state=stone, prediction=prediction,
        ai_decision=decision,
    )


def tick(controller, result, feedback=None, now=None, mallet=READY_POSITION):
    result.rally = controller.update(result, now=result.frame.timestamp if now is None else now,
                                     feedback=feedback, mallet_position=mallet)
    return result.rally


def test_first_machine_half_detection_is_immediately_attacked():
    controller = RallyController()
    result = observation(1, x=420, y=250, vy=0)
    decision = tick(controller, result)
    assert result.track.hits == 1
    assert decision.state == RallyState.ATTACKING
    assert decision.target == (420, 250)
    request = submit_rally_target(result, PlcControlAdapter(), None)
    assert (request.target_x, request.target_y) == (420, 250)


def test_stopped_machine_half_puck_is_retrieved():
    """自己半场里**已经停住**的冰壶必须上去回收，否则回合会停住。"""
    for y, vy in ((340, 0), (core.RINK_CENTER_Y, 0)):
        result = observation(1, x=420, y=y, vy=vy)
        decision = tick(RallyController(), result)
        assert decision.state == RallyState.ATTACKING
        assert decision.target == (420, min(y, core.RINK_CENTER_Y - core.MALLET_RADIUS))


def test_moving_machine_half_puck_pursuit_matches_ai_target():
    """机器半场运动中的冰壶：x/y 都跟 AI 目标走，不限制离开防守线的深度。"""
    decision = tick(RallyController(), observation(1, x=420, y=250, vy=-200))
    assert decision.state == RallyState.ATTACKING
    assert decision.target == (420.0, 250.0)


def test_human_half_unknown_velocity_prepares_defense_immediately():
    result = observation(1, x=420, y=704, vy=0)
    decision = tick(RallyController(), result)
    assert decision.state == RallyState.DEFENDING
    assert decision.target == (420, READY_POSITION[1])


def test_stationary_human_half_puck_does_not_flip_state_every_frame():
    """静止冰壶在人类半场时，状态与目标不能每帧翻转。

    回归：这一支原来判的是 `stone.vy <= 0`，而 stone.vy 是卡尔曼滤波的估计值 ——
    静止冰壶的 vy 会在 0 附近抖正负。vy 略正时走 else（状态留在 RECOVERING、
    target 保持 READY），vy 略负时走 if（状态 DEFENDING、target 换成 AI 目标），
    于是每帧翻转。

    实机 165 FPS 下实测：DEFENDING<->RECOVERING 各 119/118 次，
    目标 (300,140)<->(338,140) 交替 207/102 次；机械臂被反复中止而几乎不动。
    """
    controller = RallyController()
    current = (364, 344)          # 不在 READY 位，所以每帧会先被置为 RECOVERING
    states, targets = set(), set()
    for i in range(80):
        vy = 0.5 if i % 2 == 0 else -0.5      # 模拟卡尔曼估计在 0 附近抖动
        result = observation(1 + i * 0.01, x=338, y=756, vx=0.0, vy=vy, mallet=current)
        decision = tick(controller, result, mallet=current)
        states.add(decision.state)
        targets.add(decision.target)

    assert states == {RallyState.DEFENDING}, f"状态在每帧抖动：{states}"
    assert len(targets) == 1, f"目标在每帧抖动：{targets}"


def test_incoming_can_interrupt_recovery_without_ready_busy_or_rearm_wait():
    controller = RallyController()
    current = (480, 300)
    outgoing = observation(1, x=400, y=704, vy=200, mallet=current)
    assert tick(controller, outgoing, mallet=current).state == RallyState.RECOVERING
    incoming = observation(1.1, x=100, y=704, vy=-300, mallet=current)
    feedback = PLCFeedback(stamp=1.1, valid=True, x=current[0], y=current[1], busy=True)
    decision = tick(controller, incoming, feedback)
    assert decision.state == RallyState.DEFENDING
    assert decision.target == (100, READY_POSITION[1])
    assert decision.mallet_position == current and decision.mallet_source == "PLC"


def test_new_identity_and_predict_frame_do_not_delay_active_target():
    controller = RallyController()
    tick(controller, observation(1))
    result = observation(1.1, x=200, y=300, vy=0, identity=2, hard=False)
    decision = tick(controller, result)
    assert decision.state == RallyState.ATTACKING and decision.target == (200, 300)


def test_behind_mallet_puck_uses_existing_goal_side_retrieval():
    current = (300, 250)
    result = observation(1, x=300, y=180, vy=0, mallet=current)
    decision = tick(RallyController(), result, mallet=current)
    assert decision.state == RallyState.ATTACKING
    assert result.ai_decision.stalled_stone_phase == "sidestepping"
    assert decision.target == (300 + core.STONE_RADIUS + core.MALLET_RADIUS + 8, 250)


def test_returned_human_half_puck_requests_ready_on_same_observation():
    controller = RallyController()
    tick(controller, observation(1, y=250, vy=0))
    current = (420, 250)
    result = observation(1.1, x=420, y=602, vy=200, mallet=current)
    decision = tick(controller, result, mallet=current)
    assert decision.state == RallyState.RECOVERING and decision.target == READY_POSITION
    again = observation(1.2, x=420, y=646, vy=200)
    assert tick(controller, again).state == RallyState.WAITING
    assert tick(controller, observation(1.3, x=100, y=704, vy=-300)).state == RallyState.DEFENDING


def test_missing_puck_returns_ready_without_timeout():
    controller = RallyController()
    result = VisionResult(Frame(np.zeros((20, 20, 3), np.uint8), timestamp=1))
    decision = tick(controller, result, mallet=(420, 250))
    assert decision.state == RallyState.RECOVERING and decision.target == READY_POSITION
    assert tick(controller, result).state == RallyState.WAITING


def test_real_detection_loss_stops_chasing_estimated_puck():
    result = observation(1, x=420, y=250, vy=0, confirmed=False)
    decision = tick(RallyController(), result, mallet=(420, 250))
    assert decision.state == RallyState.RECOVERING and decision.target == READY_POSITION


def test_stale_and_nonfinite_input_clears_motion_target():
    for field in ("x", "y", "vx", "vy", "timestamp"):
        for value in (math.nan, math.inf):
            result = observation(1)
            result.curling_state = replace(result.curling_state, **{field: value})
            assert tick(RallyController(), result).target is None
    for now in (0.5, 1.5):
        assert tick(RallyController(), observation(1), now=now).target is None
    for x, y in ((core.RINK_LEFT - 1, 300), (300, core.RINK_BOTTOM + 1)):
        result = observation(1)
        result.curling_state = replace(result.curling_state, x=x, y=y)
        assert tick(RallyController(), result).target is None


def test_missing_or_nonfinite_ai_target_cannot_be_sent():
    for decision in (None, replace(observation(1).ai_decision, target_x=math.nan)):
        result = observation(1)
        result.ai_decision = decision
        assert tick(RallyController(), result).target is None
        assert submit_rally_target(result, PlcControlAdapter(), None) is None


def test_active_target_needs_no_prediction_timing_or_reachability_gate():
    result = observation(1, x=480, y=704, vy=-1000)
    result.prediction = None
    decision = tick(RallyController(), result, mallet=(100, 300))
    assert decision.state == RallyState.DEFENDING
    assert decision.target == (480, READY_POSITION[1])


def test_dry_run_and_manual_plc_arm_remain_independent_of_play():
    class Transport:
        connected = True
        last_send_state = "idle"
        def __init__(self, *args):
            pass
    plc = PLCLink("offline", client_factory=Transport)
    adapter = PlcControlAdapter()
    result = observation(time.perf_counter(), x=420, y=250, vy=0)
    tick(RallyController(), result)
    request = submit_rally_target(result, adapter, plc, dry_run=True)
    assert (request.target_x, request.target_y) == (420, 250)
    assert plc._target is None and not plc.armed
    submit_rally_target(result, adapter, plc)
    assert plc._target == (420, 250) and not plc.armed
    result.track_confirmed = False
    assert submit_rally_target(result, adapter, plc) is None
    assert plc._target is None
    result.rally = replace(result.rally, state=RallyState.RECOVERING, target=READY_POSITION)
    assert submit_rally_target(result, adapter, plc) is not None
    assert plc._target == READY_POSITION and not plc.armed


def test_occluded_puck_keeps_target_while_mallet_is_on_it():
    """★ 遮挡保持：球槌压到球上、检测消失时，不该放弃目标退回 READY。

    现场症状（相机斜视，球槌挡住冰壶）：逼近球 → ATTACKING->RECOVERING(no puck)
    → 目标回 READY → 退开 → 球又可见 → 再去 → 再次遮挡，来回好几轮
    （日志里 mallet 239→175→143 退开 → 246→…→143 再来）。
    """
    controller = RallyController()
    # 1) 球停在自己半场 → 正常追击，拿到目标
    decision = tick(controller, observation(1, x=420, y=250, vy=0))
    assert decision.state == RallyState.ATTACKING
    held = decision.target
    assert held is not None

    # 2) 球槌正压在那个目标上（就是它挡住了球），这一帧没有检测
    occluded = observation(1.05, x=420, y=250, vy=0, hard=False, confirmed=False,
                           mallet=held)
    decision = tick(controller, occluded, now=1.05, mallet=held)
    assert decision.state == RallyState.ATTACKING, "遮挡时不该退回 RECOVERING"
    assert decision.target == held, "遮挡时应保持原目标"
    assert "hidden by mallet" in decision.reason

    # 2b) ★ 回归：**连续多帧**遮挡也必须一直保持。
    #     现场实测收紧参数时会"只保持一帧、下一帧就放弃"，然后又冲回去。
    for i in range(1, 6):
        t = 1.05 + i * 0.006
        near = (held[0] + i * 3.0, held[1] + 2.0)
        decision = tick(controller,
                        observation(t, x=420, y=250, vy=0, hard=False, confirmed=False,
                                    mallet=near),
                        now=t, mallet=near)
        assert decision.target == held, f"第 {i} 帧遮挡保持断了"
        assert decision.state == RallyState.ATTACKING

    # 3) 球槌离得很远时不能保持 —— 那是真丢了，该回 READY
    far = (READY_POSITION[0] + 400.0, READY_POSITION[1])
    assert math.dist(far, held) > OCCLUSION_KEEP_RADIUS, "用例本身要足够远"
    decision = tick(controller,
                    observation(1.1, x=420, y=250, vy=0, hard=False, confirmed=False,
                                mallet=far),
                    now=1.1, mallet=far)
    assert decision.target == READY_POSITION

    # 4) 超过保持窗口之后也必须放弃
    late = 1.0 + OCCLUSION_HOLD_SECONDS + 0.15
    decision = tick(controller,
                    observation(late, x=420, y=250, vy=0, hard=False, confirmed=False,
                                mallet=held),
                    now=late, mallet=held)
    assert decision.target == READY_POSITION


def test_rally_allows_goal_side_contact_without_full_diameter_retreat():
    bounds = (118.0, 486.0, 125.0, 314.0)
    controller = RallyController(reachable_bounds=bounds)
    result = observation(1, x=300, y=140, vx=0, vy=0, mallet=(300, 250))
    decision = tick(controller, result, mallet=(300, 250))
    assert controller.can_retrieve(result.curling_state)
    assert decision.state is RallyState.ATTACKING
    request = submit_rally_target(result, PlcControlAdapter(), None)
    assert request is not None
    assert abs(request.target_x - result.curling_state.x) > core.STONE_RADIUS + core.MALLET_RADIUS
    assert request.target_y == 250


def test_rally_gives_up_on_puck_it_cannot_get_behind():
    bounds = (118.0, 486.0, 125.0, 314.0)
    controller = RallyController(reachable_bounds=bounds)
    result = observation(1, x=217, y=112, vx=0, vy=0, mallet=(217, 250))
    decision = tick(controller, result, mallet=(217, 250))
    assert decision.target is None
    assert decision.state is RallyState.RECOVERING, decision
    assert submit_rally_target(result, PlcControlAdapter(), None) is None
    # 后场不可达盲区即使检测框抖动带有速度，也必须清空目标不乱跑
    moving_blind = observation(1.1, x=217, y=112, vx=20, vy=-30, mallet=(217, 250))
    assert tick(controller, moving_blind, mallet=(217, 250)).target is None


def test_rally_without_bounds_still_retrieves_stopped_puck():
    """没有 bounds（仿真 / 没接 PLC）时行为完全不变 —— 不引入回归。"""
    controller = RallyController()
    assert controller.can_retrieve(observation(1, x=217, y=112, vx=0, vy=0).curling_state)
    result = observation(1, x=217, y=112, vx=0, vy=0)
    assert tick(controller, result).state is RallyState.ATTACKING


def test_rally_retrieves_stopped_puck_that_is_deep_enough():
    """够得着的停球仍然照常回收 —— 不要把正常回收一起挡掉。"""
    controller = RallyController(reachable_bounds=(118.0, 486.0, 125.0, 314.0))
    result = observation(1, x=217, y=250, vx=0, vy=0)
    decision = tick(controller, result)
    assert decision.state is RallyState.ATTACKING, decision
    assert decision.target == (217, 250)


def test_rally_rejects_stopped_pucks_outside_contact_reach():
    controller = RallyController(reachable_bounds=(118.0, 486.0, 125.0, 314.0))
    beyond_reach_y = 314.0 + core.STONE_RADIUS + core.MALLET_RADIUS + 1.0
    for x, y in ((50, 250), (550, 250), (300, beyond_reach_y), (300, 125)):
        result = observation(1, x=x, y=y, vx=0, vy=0)
        assert not controller.can_retrieve(result.curling_state)
        assert tick(controller, result).target is None


def test_new_track_identity_resets_rally_memory():
    """换轨迹代号后，遮挡保持不能恢复上一颗球的目标。"""
    controller = RallyController()
    old = observation(1.0, identity=1, x=400, y=400, vy=0)
    previous_target = tick(controller, old).target
    assert previous_target != READY_POSITION
    occluded = observation(1.05, identity=1, x=400, y=400, vy=0, hard=False, confirmed=False)
    assert tick(controller, occluded, mallet=previous_target).held_target
    new = observation(1.1, identity=2, x=200, y=400, vy=0, confirmed=False)
    decision = tick(controller, new, mallet=previous_target)
    assert decision.target == READY_POSITION and not decision.held_target


def test_invalid_state_does_not_let_hold_revive_the_old_target():
    """★ F11 回归：无效帧清目标后，下一帧无球不能从保持记忆恢复旧目标。"""
    controller = RallyController()
    result = observation(1.0, x=420, y=250, vy=0)
    held = tick(controller, result).target
    assert held is not None and held != READY_POSITION
    # 无效状态帧：位置非有限 -> 目标清空，保持记忆也必须作废
    bad = observation(1.05, x=420, y=250, vy=0)
    bad.curling_state = replace(bad.curling_state, x=float("nan"))
    assert tick(controller, bad, mallet=held).target is None
    occluded = observation(1.1, x=420, y=250, vy=0, hard=False, confirmed=False, mallet=held)
    decision = tick(controller, occluded, now=1.1, mallet=held)
    assert decision.target == READY_POSITION and not decision.held_target


def test_invalid_ai_target_does_not_let_hold_revive_the_old_target():
    """★ F11 回归：AI 目标缺失/非有限时同样要作废保持记忆，下一帧无球不能复活旧目标。"""
    for invalid in (None, math.nan):
        controller = RallyController()
        result = observation(1.0, x=420, y=250, vy=0)
        held = tick(controller, result).target
        assert held is not None and held != READY_POSITION
        # 球仍可见、状态有效，但这一帧 AI 给不出目标
        bad = observation(1.05, x=420, y=250, vy=0)
        bad.ai_decision = (None if invalid is None
                           else replace(bad.ai_decision, target_x=invalid))
        assert tick(controller, bad, mallet=held).target is None
        occluded = observation(1.1, x=420, y=250, vy=0, hard=False, confirmed=False, mallet=held)
        decision = tick(controller, occluded, now=1.1, mallet=held)
        assert decision.target == READY_POSITION and not decision.held_target


def test_plc_disarm_clears_cross_puck_rally_memory():
    """★ F11 回归：撤权/回零/复位/重连（armed True->False）要清掉 Rally 与 AI 记忆。"""
    class FakePLC:
        def __init__(self, armed, generation=0):
            self.armed = armed
            self.arm_generation = generation

    class FakeRuntime:
        def __init__(self):
            self.resets = 0
            self.ai = AirHockeyAI()
            self.ai._retrieving = True
            self.ai._retrieve_step = 2
            self.ai._striking = True
            self.ai._goal_guard = True

        def _reset_ai_memory(self):
            self.resets += 1
            self.ai.reset()

    session = LiveSession.__new__(LiveSession)
    session.rally = RallyController()
    session.runtime = FakeRuntime()
    session._plc_armed = True
    session._plc_arm_generation = 0
    session.rally._last_target = (350.0, 350.0)
    assert not session._note_plc_arming(FakePLC(False, 1))
    assert session.rally._last_target is None
    assert session.runtime.resets == 1
    assert not (session.runtime.ai._retrieving or session.runtime.ai._retrieve_step
                or session.runtime.ai._striking or session.runtime.ai._goal_guard)
    assert session._note_plc_arming(FakePLC(True, 2))
    assert session.runtime.resets == 2


def test_rearm_clears_rally_memory_accumulated_while_disarmed():
    """★ F11 回归：撤权期间处理线程仍在跑，复权那一帧必须清掉这期间攒下的 Rally 与 AI 记忆。"""
    class FakePLC:
        def __init__(self, armed, generation):
            self.armed = armed
            self.arm_generation = generation

    class FakeRuntime:
        def __init__(self):
            self.resets = 0
            self.ai = AirHockeyAI()

        def _reset_ai_memory(self):
            self.resets += 1
            self.ai.reset()

    controller = RallyController()
    session = LiveSession.__new__(LiveSession)
    session.rally = controller
    session.runtime = FakeRuntime()
    session._plc_armed = True
    session._plc_arm_generation = 0

    held = tick(controller, observation(1.0, x=420, y=250, vy=0)).target
    assert held is not None and held != READY_POSITION

    # 撤权后视觉处理继续运行，会逐帧更新保持目标与 AI 记忆。
    assert not session._note_plc_arming(FakePLC(False, 1))
    for t in (1.1, 1.2, 1.3):
        tick(controller, observation(t, x=420, y=250, vy=0), mallet=held)
    assert controller._last_target is not None
    session.runtime.ai._retrieving = True
    session.runtime.ai._retrieve_step = 3
    session.runtime.ai._striking = True
    session.runtime.ai._goal_guard = True

    # 重新授权：先清 Rally 和 AI 记忆，再从本帧观测重新建立目标
    assert session._note_plc_arming(FakePLC(True, 2))
    assert controller._last_target is None
    assert session.runtime.resets == 2
    assert not (session.runtime.ai._retrieving or session.runtime.ai._retrieve_step
                or session.runtime.ai._striking or session.runtime.ai._goal_guard)
    decision = tick(controller, observation(1.4, x=300, y=250, vy=0))
    assert decision.target is not None and decision.target != held
    assert not decision.held_target


def test_arm_generation_catches_disarm_blip_between_frames():
    """★ F11 回归：两帧之间撤权再复权，逐帧布尔采样看不到，授权代号能看到。"""
    class FakePLC:
        def __init__(self, armed, generation):
            self.armed = armed
            self.arm_generation = generation

    class FakeRuntime:
        def __init__(self):
            self.resets = 0
            self.ai = AirHockeyAI()
            self.ai._striking = True

        def _reset_ai_memory(self):
            self.resets += 1
            self.ai.reset()

    controller = RallyController()
    session = LiveSession.__new__(LiveSession)
    session.rally = controller
    session.runtime = FakeRuntime()
    session._plc_armed = True
    session._plc_arm_generation = 0
    controller._last_target = (350.0, 350.0)
    assert session._note_plc_arming(FakePLC(True, 2))
    assert controller._last_target is None
    assert session.runtime.resets == 1
    assert not session.runtime.ai._striking


def test_log_gate_change_ignores_active_lost_flicker_while_confirmed():
    """漏检宽限期内 ACTIVE↔LOST 逐帧闪烁不该重复刷 [rally] 日志；确认态或轨迹 ID 变化仍记录。"""
    session = LiveSession.__new__(LiveSession)
    session._last_gate = None
    lines = []

    active = observation(1.0, x=300, y=700, vy=0, identity=1, confirmed=True)
    active.rally = RallyController().update(active, now=1.0)
    lost_but_confirmed = observation(1.01, x=300, y=700, vy=0, identity=1, hard=False, confirmed=True)
    lost_but_confirmed.track = replace(lost_but_confirmed.track, state=TrackState.LOST)
    lost_but_confirmed.rally = active.rally
    unconfirmed = observation(1.02, x=300, y=700, vy=0, identity=1, hard=False, confirmed=False)
    unconfirmed.rally = active.rally
    new_id = observation(1.03, x=300, y=700, vy=0, identity=2, confirmed=True)
    new_id.rally = active.rally

    with patch("builtins.print", side_effect=lambda *args, **kwargs: lines.append(" ".join(map(str, args)))):
        session._log_gate_change(active, active.frame, None, "ok", None)
        session._log_gate_change(lost_but_confirmed, lost_but_confirmed.frame, None, "ok", None)
        session._log_gate_change(active, active.frame, None, "ok", None)
        assert len(lines) == 1
        session._log_gate_change(unconfirmed, unconfirmed.frame, None, "ok", None)
        assert len(lines) == 2
        session._log_gate_change(new_id, new_id.frame, None, "ok", None)
        assert len(lines) == 3


def test_submit_rally_target_reuses_adapter_when_bounds_already_applied():
    """adapter 已收敛到 plc.reachable_bounds 内时，不得每帧重复构造 PlcControlAdapter。"""
    link = PLCLink("offline")
    adapter = PlcControlAdapter(link.reachable_bounds)
    result = observation(time.perf_counter(), x=350, y=350, vy=0)
    tick(RallyController(), result)
    with patch("air_hockey.app.live.PlcControlAdapter", side_effect=AssertionError("should not allocate")):
        req = submit_rally_target(result, adapter, link, dry_run=True)
    assert req is not None


def test_occlusion_hold_is_published_after_track_deletion_and_expires():
    runtime = VisionRuntime(table_roi=(0, 0, 1280, 720),
                            table_calibration_file=None, disable_undistort=True)
    controller = RallyController()
    adapter = PlcControlAdapter()
    link = PLCLink("offline")
    last_target = None
    for sequence in range(1, runtime.tracker.max_missed_frames + 3):
        timestamp = 10 + sequence * 0.01
        image = np.zeros((720, 1280, 3), np.uint8)
        if sequence == 1:
            cv2.circle(image, (900, 220), 30, (0, 0, 255), -1)
        feedback = PLCFeedback(stamp=timestamp, valid=True, x=400, y=220,
                               x_en=True, y_en=True, axes_ready=True)
        with patch("air_hockey.app.vision_runtime.time.perf_counter", return_value=timestamp), \
                patch("air_hockey.control.link.time.perf_counter", return_value=timestamp):
            runtime.set_ai_feedback(feedback)
            result = runtime.process_frame(Frame(image, timestamp=timestamp, sequence=sequence))
            tick(controller, result, feedback=feedback)
            request = submit_rally_target(result, adapter, link)
        assert request is not None
        if result.track is not None:
            last_target = (request.target_x, request.target_y)
        else:
            assert result.curling_state is None and not result.track_confirmed
            assert link._target == last_target
            assert not link.armed

    expired = timestamp + OCCLUSION_HOLD_SECONDS + 0.1
    feedback = replace(feedback, stamp=expired)
    with patch("air_hockey.app.vision_runtime.time.perf_counter", return_value=expired), \
            patch("air_hockey.control.link.time.perf_counter", return_value=expired):
        runtime.set_ai_feedback(feedback)
        result = runtime.process_frame(Frame(image, timestamp=expired, sequence=sequence + 1))
        tick(controller, result, feedback=feedback)
        request = submit_rally_target(result, adapter, link)
    assert request is not None
    assert link._target == READY_POSITION
    assert not link.armed

def test_low_fps_occlusion_hold_counts_from_last_real_observation():
    """★ F10 回归：10FPS 下漏检帧不能给确认和遮挡保持续命。

    旧行为：最后观测后 0.8s 仍 confirmed，保持期再从预测帧起算，约 1.8s 才回 READY。
    现在盲预测受物理时间限制，保持期固定从最后真实观测起算。
    """
    runtime = VisionRuntime(table_roi=(0, 0, 1280, 720),
                            table_calibration_file=None, disable_undistort=True)
    controller = RallyController()
    visible = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(visible, (900, 220), 30, (0, 0, 255), -1)
    hidden = np.zeros_like(visible)
    mallet = READY_POSITION
    seen = {}
    for sequence in range(1, 14):
        t = 1.0 + (sequence - 1) * 0.1
        result = runtime.process_frame(
            Frame(visible if sequence == 1 else hidden, timestamp=t, sequence=sequence))
        decision = controller.update(result, now=t, mallet_position=mallet)
        seen[round(t, 2)] = (result.track_confirmed, decision.held_target, decision.target)
        if sequence == 1:
            assert decision.target is not None
            mallet = decision.target
    # 最后真实观测 1.0s；按帧续命会在 1.8s 仍 confirmed
    assert not seen[1.8][0]
    # 保持窗口从观测算 1.0s：窗口内仍保持，之后回 READY 且球槌停在旧目标附近也不再续期
    assert seen[1.9][1]
    assert not seen[2.1][1] and seen[2.1][2] == READY_POSITION
    assert not seen[2.2][1] and seen[2.2][2] == READY_POSITION


def test_midline_hysteresis_and_velocity_deadband_prevent_chatter():
    """验证中线迟滞带与速度死区彻底消除边界高频横跳。"""
    controller = RallyController()

    # 1. 冰壶从中线切入机器半场立即进入进攻态
    mid, band = core.RINK_CENTER_Y, MIDLINE_HYSTERESIS
    dec1 = tick(controller, observation(1.0, x=300, y=mid - 1.0, vy=0))
    assert dec1.state == RallyState.ATTACKING

    # 2. 冰壶在中线 ~ 中线+迟滞带之间微弱漂移，状态必须锁死在进攻态，严禁跳回 DEFENDING
    for y in (mid + 1.0, mid + band * 0.5, mid + band - 1.0):
        dec = tick(controller, observation(1.1, x=300, y=y, vy=0))
        assert dec.state == RallyState.ATTACKING, f"y={y} 应保持 ATTACKING"

    # 3. 冰壶退过迟滞带之后，才平滑切回 DEFENDING
    dec_def = tick(controller, observation(1.3, x=300, y=mid + band + 3.0, vy=0))
    assert dec_def.state == RallyState.DEFENDING

    # 4. 在人类半场，冰壶速度在零点附近波动（vy=10）不应误判为 outgoing 放弃防守
    dec_slow = tick(controller, observation(1.4, x=450, y=704.0, vy=10.0))
    assert dec_slow.state == RallyState.DEFENDING

    # 5. 明确向玩家球门飞去时触发回位 READY。
    dec_out = tick(controller, observation(1.5, x=450, y=704.0, vy=100.0))
    assert dec_out.state in (RallyState.RECOVERING, RallyState.WAITING) and dec_out.target == READY_POSITION


def test_puck_hit_away_in_machine_half_is_not_chased_again():
    """球槌把冰壶打出去之后（还在机器半场、往对方飞），回 READY，不能再追上去打第二次。

    回归 play2 现场日志 3.866s：冰壶被击出 v=(460,627)，目标却变成 (497,335) 追着打。
    """
    controller = RallyController()
    mallet = (330, 195)     # 击出那一刻球槌就贴在冰壶后面
    hit = tick(controller, observation(1.0, x=340, y=250, vx=460, vy=627, mallet=mallet), mallet=mallet)
    assert hit.target == READY_POSITION, hit
    # 即使碰撞瞬间遮挡未记到接触或球速较慢（vy=60~300），只要还在往外飞就不追上去折返震台
    for vy in (60.0, 300.0):
        outgoing = tick(RallyController(), observation(1.0, x=340, y=250, vx=0, vy=vy))
        assert outgoing.target == READY_POSITION, outgoing
    # 冰壶停在机器半场以后，照常上去回收
    still = tick(controller, observation(2.0, x=340, y=300, vx=0, vy=0))
    assert still.target is not None and still.target != READY_POSITION, still


def test_production_ai_defaults_midline_target_no_chatter():
    """生产默认参数下，球在 y=529 与 531 之间抖动时，物理 Y 目标严禁在 172 与 -75.3mm 之间横跳。"""
    from air_hockey.control.limits import DEFAULT_ZONE, DEFAULT_LIMITS, game_to_physical
    controller = RallyController()
    ai = AirHockeyAI()
    # 连续跨中线抖动：y 从 529 切入机器半场后，在 529 与 531 间交替
    puck_seq = [(1.0, 529.0), (1.05, 531.0), (1.1, 529.0), (1.15, 531.0)]
    phys_y_targets = []
    for t, y in puck_seq:
        dec = tick(controller, observation(t, x=300.0, y=y, vx=0.0, vy=-20.0, ai=ai))
        assert dec.state == RallyState.ATTACKING
        _px, py = game_to_physical(DEFAULT_ZONE, DEFAULT_LIMITS, *dec.target)
        phys_y_targets.append(py)
    # 物理 Y 目标跳变必须小于 10mm（之前是 247.3mm 跳变）
    for i in range(1, len(phys_y_targets)):
        assert abs(phys_y_targets[i] - phys_y_targets[i - 1]) < 10.0, (
            f"物理 Y 目标发生大幅跳变: {phys_y_targets[i-1]} -> {phys_y_targets[i]}"
        )


def test_state_dwell_keeps_lateral_target_updating():
    """★ 回归：30ms 驻留仅保持 RallyState 显示/日志状态，目标坐标直接透传 AI 连续决策。"""
    ai = AirHockeyAI()
    controller = RallyController()
    first = tick(controller, observation(1.0, x=300.0, y=704.0, vx=0.0, vy=-300.0, ai=ai))
    assert first.state == RallyState.DEFENDING
    line_y = first.target[1]
    xs = []
    # 驻留期内跨中线，冰壶持续横向滑动
    for t, x in ((1.008, 380.0), (1.016, 420.0), (1.024, 460.0)):
        result = observation(t, x=x, y=519.0, vx=0.0, vy=-300.0, ai=ai)
        decision = tick(controller, result)
        assert decision.state == RallyState.DEFENDING
        assert decision.target == (result.ai_decision.target_x, result.ai_decision.target_y), decision
        xs.append(decision.target[0])
    assert xs[0] < xs[1] < xs[2]
    # 驻留结束：状态切到 ATTACKING，目标仍直接透传 AI 决策
    result = observation(1.035, x=500.0, y=519.0, vx=0.0, vy=-300.0, ai=ai)
    decision = tick(controller, result)
    assert decision.state == RallyState.ATTACKING
    assert decision.target == (result.ai_decision.target_x, result.ai_decision.target_y)
    assert abs(decision.target[0] - xs[-1]) < 60.0
    assert decision.target[1] - line_y > 100.0


def test_state_dwell_fast_shot_keeps_lateral_intercept_updating():
    """★ 回归：快速来球的驻留期内仅保持 RallyState，X/Y 目标均直接透传 AI 决策。"""
    ai = AirHockeyAI()
    controller = RallyController()
    first = tick(controller, observation(1.0, x=300.0, y=704.0, vx=0.0, vy=-900.0, ai=ai))
    assert first.state == RallyState.DEFENDING
    xs = []
    for t, vx in ((1.008, -30.0), (1.016, -60.0), (1.024, -90.0)):
        result = observation(t, x=300.0, y=500.0, vx=vx, vy=-900.0, ai=ai)
        decision = tick(controller, result)
        assert decision.state == RallyState.DEFENDING
        assert decision.target == (result.ai_decision.target_x, result.ai_decision.target_y), decision
        xs.append(decision.target[0])
    assert len(set(round(x, 3) for x in xs)) == 3
    assert xs[0] > xs[1] > xs[2]
    result = observation(1.035, x=300.0, y=490.0, vx=-120.0, vy=-900.0, ai=ai)
    decision = tick(controller, result)
    assert decision.state == RallyState.ATTACKING
    assert decision.target == (result.ai_decision.target_x, result.ai_decision.target_y)
    assert abs(decision.target[0] - xs[-1]) < 40.0


def test_strike_threshold_commitment_no_target_jump():
    """迎击时间窗口边界（~0.15s）时间轻微抖动时，承诺阶段保持迎击，严禁 54.5mm 目标抽搐。"""
    from air_hockey.control.limits import DEFAULT_ZONE, DEFAULT_LIMITS, game_to_physical
    ai = AirHockeyAI()
    home = core.AI_HOME_Y
    # y=388 触发迎击（gap/speed < 0.15），y=389 略超窗口（gap/speed > 0.15）
    # 迎击承诺建立后，在 388 与 389 间抖动目标必须锁在迎击点，不退回防守线
    puck_y = [388.0, 389.0, 388.0, 389.0]
    targets = []
    for y in puck_y:
        stone = CurlingState(300.0, y, 0.0, -1000.0)
        state = GameState(
            ai_x=300.0, ai_y=home, ai_home_y=home,
            target_x=300.0, target_y=home, stone=stone,
            awaiting_serve=False, current_server="player", serve_phase="idle",
            stalled_stone_phase="idle", reaction_timer=0,
            difficulty=replace(core.DIFFICULTIES["普通"], aim_error=0, prediction=1,
                               reaction_delay=0, attack_line=core.RINK_CENTER_Y),
        )
        dec = ai.choose_target(state)
        _px, py = game_to_physical(DEFAULT_ZONE, DEFAULT_LIMITS, dec.target_x, dec.target_y)
        targets.append(py)
    # 一旦进入迎击，后续在 388 与 389 之间抖动不能退回 -75.3mm（产生约 54.5mm 跳变）
    for i in range(1, len(targets)):
        assert abs(targets[i] - targets[i - 1]) < 5.0, (
            f"迎击边界产生跳变: {targets[i-1]} -> {targets[i]}"
        )
    # 球反弹离开后（vy 变为正数），退出条件触发，平滑退回防守线
    rebound_stone = CurlingState(300.0, 600.0, 0.0, 800.0)
    rebound_state = GameState(
        ai_x=300.0, ai_y=home, ai_home_y=home,
        target_x=300.0, target_y=home, stone=rebound_stone,
        awaiting_serve=False, current_server="player", serve_phase="idle",
        stalled_stone_phase="idle", reaction_timer=0,
        difficulty=replace(core.DIFFICULTIES["普通"], aim_error=0, prediction=1,
                           reaction_delay=0, attack_line=core.RINK_CENTER_Y),
    )
    exit_dec = ai.choose_target(rebound_state)
    _px, py = game_to_physical(DEFAULT_ZONE, DEFAULT_LIMITS, exit_dec.target_x, exit_dec.target_y)
    assert abs(py - (-75.3)) < 1.0, f"反弹后应退出迎击回到防守线，实际为: {py}"


def test_live_frame_keeps_generation_captured_before_computation():
    """真实 _handle_frame 路径：处理中撤权再授权，不能给旧计算贴上新代号。"""
    from types import SimpleNamespace
    from test_plc_motion import MemoryPLC, memory_binding
    with memory_binding(), patch('time.perf_counter', return_value=100.0):
        client = MemoryPLC()
        assert client.connect()
        link = PLCLink('memory', client_factory=lambda *args: client)
        link._echo_seen = True
        link._echo_change_at = 100.0
        link._last_plc_heartbeat = False
        link._enable_on_worker()
        link._cycle()
        session = LiveSession.__new__(LiveSession)
        session.plc = link
        session.samples = None
        session.rally = RallyController()
        session.plc_adapter = PlcControlAdapter()
        session._plc_armed = True
        session._plc_arm_generation = link.arm_generation
        session.args = SimpleNamespace(dry_run=False)
        session.decision_ages = []
        session.recorder = None
        session.headless = True
        session._stats_timer = 100.0
        session._log_gate_change = lambda *args: None
        result = observation(100.0, x=350, y=350, vy=0)
        def process(frame):
            with link._lock:
                link._disarm_locked()
            link._enable_on_worker()
            link._cycle()
            return result
        session.runtime = SimpleNamespace(
            set_ai_feedback=lambda feedback: None, process_frame=process,
            ai_current_pos=READY_POSITION, camera_geometry=SimpleNamespace(enabled=False))
        try:
            with patch('air_hockey.app.live.format_status', return_value=''), \
                    patch('air_hockey.app.live.plc_status_text', return_value=('', None)):
                session._handle_frame(result.frame)
            assert link._target is None
            link._cycle()
            assert client.transport.moves == []
        finally:
            client.disconnect()


def test_slow_outgoing_puck_velocity_hysteresis_prevents_chatter():
    """慢球朝对方滑动（vy 在 28、30 交替 8 帧）时，追球与回 READY 严禁来回切换。"""
    controller = RallyController()
    vys = (28.0, 30.0) * 4
    modes = []
    for i, vy in enumerate(vys):
        dec = tick(controller, observation(1.0 + i * 0.01, x=420.0, y=320.0, vx=0.0, vy=vy))
        modes.append("ready" if dec.target == READY_POSITION else "pursue")
    switches = sum(a != b for a, b in zip(modes, modes[1:]))
    assert switches == 0 and modes == ["pursue"] * 8, f"切换了 {switches} 次: {modes}"

    # 明确打出去的快球应当帧回位
    fast_out = tick(controller, observation(1.10, x=420.0, y=320.0, vx=0.0, vy=200.0))
    assert fast_out.target == READY_POSITION

    # 已进入放手回位后，vy 在 28、30 之间交替 8 帧应保持回位，0 次切换
    hold_modes = []
    for i, vy in enumerate(vys):
        dec = tick(controller, observation(1.11 + i * 0.01, x=420.0, y=320.0, vx=0.0, vy=vy))
        hold_modes.append("ready" if dec.target == READY_POSITION else "pursue")
    hold_switches = sum(a != b for a, b in zip(hold_modes, hold_modes[1:]))
    assert hold_switches == 0 and hold_modes == ["ready"] * 8, f"切换了 {hold_switches} 次: {hold_modes}"

    # 明确反向的来球应当帧解除放手
    incoming = tick(controller, observation(1.20, x=420.0, y=320.0, vx=0.0, vy=-200.0))
    assert incoming.state == RallyState.ATTACKING and incoming.target != READY_POSITION

    # 再次打出去进入放手后，慢球停在机器半场仍能回收
    assert tick(controller, observation(1.21, x=420.0, y=320.0, vx=0.0, vy=200.0)).target == READY_POSITION
    stopped = tick(controller, observation(1.30, x=420.0, y=320.0, vx=0.0, vy=0.0))
    assert stopped.state == RallyState.ATTACKING and stopped.target != READY_POSITION


def test_unreachable_rear_corner_puck_clears_target_even_with_velocity_noise():
    """无法安全回收的后场边角死球（复现视频 17~25s 右后死角）即使带速度噪声也必须清目标。"""
    link = PLCLink("offline")
    bounds = link.reachable_bounds
    controller = RallyController(reachable_bounds=bounds)
    ai = AirHockeyAI(mallet_speed=1000.0, recovery_bounds=bounds)
    # (505, 180) 位于右命令极限 (515.05) 旁且 y < safe_top + contact (195.95)，无法绕到后方或外侧
    for vy in (0.0, -12.0, 10.0):
        result = observation(1.0, x=505.0, y=180.0, vx=5.0, vy=vy,
                             mallet=(440.0, bounds[2]), ai=ai)
        assert not controller.can_retrieve(result.curling_state)
        decision = tick(controller, result, mallet=(440.0, bounds[2]))
        assert decision.target is None, f"边角死球不应生成危险目标: {decision}"
        assert submit_rally_target(result, PlcControlAdapter(bounds), link) is None


def test_submitted_targets_respect_both_collision_and_plc_command_bounds():
    """下发目标必须同时符合球槌防撞边界与 PLC 命令包络，非法余量配置立即报错。"""
    from air_hockey.control.limits import MotionLimits

    link = PLCLink("offline", limits=MotionLimits(margin_mm=20.0))
    left, right, top, bottom = link.reachable_bounds
    # 即使传入未绑定 bounds 的默认 PlcControlAdapter()，submit_rally_target 也会按 plc.reachable_bounds 限幅
    for raw_x, raw_y in ((70.0, 140.0), (530.0, 490.0)):
        result = observation(time.perf_counter(), x=300.0, y=300.0, vx=0.0, vy=0.0)
        result.rally = replace(tick(RallyController(), result), target=(raw_x, raw_y))
        req = submit_rally_target(result, PlcControlAdapter(), link, dry_run=True)
        assert req is not None
        assert left <= req.target_x <= right
        assert top <= req.target_y <= bottom

    for bad_margin in (-1.0, 500.0, float("nan")):
        try:
            MotionLimits(margin_mm=bad_margin)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法余量 {bad_margin} 未被拦截")


def test_unreachable_recovery_debounces_brief_exit_but_allows_settled_or_fast_incoming():
    """从死角恢复时：42ms 短暂离开死角不去追；静止满 100ms 可回收；高速来球立即拦截。"""
    link = PLCLink("offline")
    bounds = link.reachable_bounds
    mallet = (300.0, READY_POSITION[1])

    # 场景 1：死角 -> 42ms 间歇低速离开死角（target 保持 None）-> 加速 outgoing 平滑回 READY
    c1 = RallyController(reachable_bounds=bounds)
    ai1 = AirHockeyAI(mallet_speed=1000.0, recovery_bounds=bounds)
    d0 = tick(c1, observation(1.00, x=505.0, y=180.0, vx=0.0, vy=0.0, mallet=mallet, ai=ai1), mallet=mallet)
    assert d0.state == RallyState.RECOVERING and d0.target is None
    d1 = tick(c1, observation(1.042, x=480.0, y=260.0, vx=-10.0, vy=10.0, mallet=mallet, ai=ai1), mallet=mallet)
    assert d1.state == RallyState.RECOVERING and d1.target is None
    d2 = tick(c1, observation(1.080, x=460.0, y=320.0, vx=0.0, vy=150.0, mallet=mallet, ai=ai1), mallet=mallet)
    assert d2.target == READY_POSITION

    # 场景 2：死角 -> 回到可达区并连续静止满 100ms -> 正常发起 ATTACKING 回收
    c2 = RallyController(reachable_bounds=bounds)
    ai2 = AirHockeyAI(mallet_speed=1000.0, recovery_bounds=bounds)
    assert tick(c2, observation(2.00, x=505.0, y=180.0, vx=0.0, vy=0.0, mallet=mallet, ai=ai2), mallet=mallet).target is None
    assert tick(c2, observation(2.05, x=420.0, y=300.0, vx=0.0, vy=0.0, mallet=mallet, ai=ai2), mallet=mallet).target is None
    settled = tick(c2, observation(2.16, x=420.0, y=300.0, vx=0.0, vy=0.0, mallet=mallet, ai=ai2), mallet=mallet)
    assert settled.state == RallyState.ATTACKING and settled.target is not None and settled.target != READY_POSITION

    # 场景 3：死角 -> 下一帧明确高速 incoming -> 不延迟，立即 ATTACKING 拦截
    c3 = RallyController(reachable_bounds=bounds)
    ai3 = AirHockeyAI(mallet_speed=1000.0, recovery_bounds=bounds)
    assert tick(c3, observation(3.00, x=505.0, y=180.0, vx=0.0, vy=0.0, mallet=mallet, ai=ai3), mallet=mallet).target is None
    fast_in = tick(c3, observation(3.02, x=420.0, y=300.0, vx=0.0, vy=-300.0, mallet=mallet, ai=ai3), mallet=mallet)
    assert fast_in.state == RallyState.ATTACKING and fast_in.target is not None
