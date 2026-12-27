from dataclasses import replace
import math
from unittest.mock import patch

from air_hockey import ai as ai_module
from air_hockey import core_config as layout
from air_hockey.ai import AirHockeyAI
from air_hockey.control import PLCLink
from air_hockey.prediction import TrajectoryPredictor
from air_hockey.game_state import GameState, StoneState

# 关掉瞄准误差，决策才可复现
NO_ERROR = replace(layout.DIFFICULTIES["普通"], aim_error=0.0)


class CountingPredictor(TrajectoryPredictor):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def predict(self, stone, *args, **kwargs):
        self.calls += 1
        return super().predict(stone, *args, **kwargs)


def ai_home_y():
    return layout.AI_HOME_Y


def make_state(stone_x, stone_y, vx=0.0, vy=0.0, ai_y=None):
    home = ai_home_y()
    return GameState(
        ai_x=layout.RINK_CENTER_X,
        ai_y=home if ai_y is None else ai_y,
        ai_home_y=home,
        target_x=layout.RINK_CENTER_X,
        target_y=home,
        stone=StoneState(x=stone_x, y=stone_y, vx=vx, vy=vy),
        awaiting_serve=False,
        current_server="player",
        serve_phase="idle",
        stalled_stone_phase="idle",
        reaction_timer=0.0,
        difficulty=NO_ERROR,
    )


def test_behind_puck_recovery_avoids_crossing_and_contacts_from_goal_side():
    minimum_distance = layout.STONE_RADIUS + layout.MALLET_RADIUS
    for x, y in ((300, 180), (100, 180), (500, 180), (300, 100)):
        ai = AirHockeyAI()
        state = make_state(x, y, ai_y=250)
        for _ in range(1000):
            decision = ai.choose_target(state)
            dx, dy = decision.target_x - state.ai_x, decision.target_y - state.ai_y
            distance = math.hypot(dx, dy)
            travel = min(distance, state.difficulty.ai_speed / 240)
            next_x = state.ai_x + dx * travel / distance if distance else state.ai_x
            next_y = state.ai_y + dy * travel / distance if distance else state.ai_y
            if decision.stalled_stone_phase in ("sidestepping", "positioning"):
                assert math.hypot(x - next_x, y - next_y) >= minimum_distance
            state.ai_x, state.ai_y = next_x, next_y
            state.stalled_stone_phase = decision.stalled_stone_phase
            if math.hypot(x - next_x, y - next_y) < minimum_distance:
                assert next_y < y  # 接触法线朝玩家端，不能从前方推向自家球门。
                break
        else:
            raise AssertionError("AI did not reach the behind puck")


def test_rear_recovery_contacts_from_reachable_goal_side():
    link = PLCLink("offline")
    bounds = link.reachable_bounds
    minimum_distance = layout.STONE_RADIUS + layout.MALLET_RADIUS
    for x, y, mallet_x in ((300, 182, 300), (480, 240, 480), (70, 240, 150)):
        ai = AirHockeyAI(recovery_bounds=bounds)
        state = make_state(x, y, ai_y=342)
        state.ai_x = mallet_x
        for _ in range(1000):
            decision = ai.choose_target(state)
            actual_target = link.physical_to_game(*link.game_to_physical(decision.target_x, decision.target_y))
            assert math.dist(actual_target, (decision.target_x, decision.target_y)) < 1e-8
            dx, dy = actual_target[0] - state.ai_x, actual_target[1] - state.ai_y
            distance = math.hypot(dx, dy)
            travel = min(distance, state.difficulty.ai_speed / 240)
            state.ai_x += dx * travel / distance if distance else 0.0
            state.ai_y += dy * travel / distance if distance else 0.0
            state.target_x, state.target_y = decision.target_x, decision.target_y
            state.stalled_stone_phase = decision.stalled_stone_phase
            if math.hypot(x - state.ai_x, y - state.ai_y) < minimum_distance:
                assert state.ai_y < y
                break
        else:
            raise AssertionError(("Rear recovery never contacted puck", (x, y), state))


def test_recovery_keeps_chosen_side_while_observation_crosses_mallet_center():
    ai = AirHockeyAI(recovery_bounds=PLCLink("offline").reachable_bounds)
    state = make_state(300, 180, ai_y=250)
    first = ai.choose_target(state)
    assert first.target_x > state.stone.x
    state.target_x, state.target_y = first.target_x, first.target_y
    state.stalled_stone_phase = first.stalled_stone_phase
    state.stone.x = 301
    following = ai.choose_target(state)
    assert following.target_x > state.stone.x
    assert following.stalled_stone_phase == "sidestepping"


def test_front_interception_is_unchanged_by_recovery_travel_limits():
    state = make_state(420, 250, vx=100, vy=-80)
    free = AirHockeyAI(mallet_speed=500)
    bounded = AirHockeyAI(mallet_speed=500, recovery_bounds=PLCLink("offline").reachable_bounds)
    assert bounded.choose_target(state) == free.choose_target(state)


def test_moving_behind_puck_is_bypassed_and_outgoing_puck_ends_recovery():
    ai = AirHockeyAI()
    state = make_state(300, 180, vy=-20, ai_y=250)
    decision = ai.choose_target(state)
    assert abs(decision.target_x - state.stone.x) > layout.STONE_RADIUS + layout.MALLET_RADIUS
    assert decision.target_y == state.ai_y
    state.stalled_stone_phase = decision.stalled_stone_phase
    state.stone.y, state.stone.vy = 450, 100
    assert ai.choose_target(state).stalled_stone_phase == "idle"
    # 已经横移让开但身后球仍在向底线滑行时，保持当前 Y 不后退包球
    sliding_rear = make_state(300, 180, vy=-100, ai_y=250)
    sliding_rear.ai_x = 400
    assert ai.choose_target(sliding_rear).target_y == 250
    # 侧前方近距离追击时，lead_y 不得退到球槌当前位置后方
    side_close = make_state(420.0, 290.0, vx=200.0, vy=-400.0, ai_y=260.0)
    assert AirHockeyAI(mallet_speed=500.0).choose_target(side_close).target_y >= 260.0


def test_recovery_aligns_to_puck_near_own_goal():
    """现场要求"全部追球"：冰壶离自家球门很近时也对齐 X 去回收。"""
    state = make_state(300, 70, ai_y=91)
    state.ai_x = 353
    state.stalled_stone_phase = "positioning"
    decision = AirHockeyAI().choose_target(state)
    assert abs(decision.target_x - state.stone.x) <= layout.STONE_RADIUS + layout.MALLET_RADIUS


def test_mallet_speed_adds_lead_in_front_of_moving_puck():
    """提前量：目标要落在冰壶**行进方向的前方**，而不是它现在的位置。

    回归现场反馈："球离开这个位置，轴才追上去"。
    """
    state = make_state(420.0, 250.0, vx=400.0, vy=-200.0)
    plain = AirHockeyAI().choose_target(state)
    lead = AirHockeyAI(mallet_speed=500.0).choose_target(state)
    assert (plain.target_x, plain.target_y) == (420.0, 250.0)           # 无参数 = 原行为
    assert lead.target_x > plain.target_x + 20.0                        # 球在往右跑
    assert lead.target_y < plain.target_y - 10.0                        # 球在往上跑


def test_mallet_speed_does_not_lead_a_still_puck():
    state = make_state(420.0, 250.0, vx=0.0, vy=0.0)
    lead = AirHockeyAI(mallet_speed=500.0).choose_target(state)
    assert (lead.target_x, lead.target_y) == (420.0, 250.0)


def test_lead_aims_ahead_on_path_when_puck_outruns_mallet():
    """球比球槌快时要瞄它**将要经过**的位置，不能退回瞄它现在的位置（那样永远追在后面），
    也不能发散到场地角落。

    回归：实时链路里冰壶进入机器半场、又不是正对球门时，旧写法无解就瞄冰壶当前位置，
    球槌离开防守线上本来正确的拦截点，往前冲 200 多单位后一路追在球后面。
    """
    state = make_state(420.0, 250.0, vx=400.0, vy=-200.0)
    decision = AirHockeyAI(mallet_speed=300.0).choose_target(state)     # 比球慢
    ahead = (decision.target_x - 420.0) * 400.0 + (decision.target_y - 250.0) * -200.0
    assert ahead > 0.0, decision
    assert layout.RINK_LEFT + layout.MALLET_RADIUS <= decision.target_x <= layout.RINK_RIGHT - layout.MALLET_RADIUS
    assert layout.RINK_TOP + layout.MALLET_RADIUS <= decision.target_y


def test_lead_target_accounts_for_wall_bounce():
    """提前量遇到侧墙反弹时：必须按物理微步计算反弹后的位置，而不是向墙外线性外推，
    并且取球槌**来得及赶到**的最早那个点。"""
    state = make_state(530.0, 250.0, vx=400.0, vy=0.0, ai_y=139.52)
    state = replace(state, ai_x=300.0)

    plain = AirHockeyAI().choose_target(state)
    assert (plain.target_x, plain.target_y) == (530.0, 250.0)

    decision = AirHockeyAI(mallet_speed=500.0).choose_target(state)
    # 冰壶撞右墙后往左弹回：目标在反弹后的路径上（x < 530），没有被钉在右极限
    assert decision.target_x < 530.0 and abs(decision.target_y - 250.0) < 0.1
    # 是"最早来得及"的点：比旧写法的 0.6s 位置（约 350.9）更靠前
    assert decision.target_x > 360.0, decision

def test_defense_uses_injected_predictor():
    # 注入不同参数的预测器，防守预测的目标横坐标必须不同
    from air_hockey.prediction import TrajectoryPredictor

    state = make_state(300.0, 500.0, vx=60.0, vy=-80.0)
    normal = AirHockeyAI().choose_target(state)
    short_stop = AirHockeyAI(predictor=TrajectoryPredictor(stop_speed=90.0)).choose_target(state)
    assert normal.target_x != short_stop.target_x


def test_default_forecast_reaches_home_line_and_guides_defense():
    # 场地 Y 拉长 + 摩擦按实测调大后，原来 (180, -250) 的球滑不到防守线，初速相应加大
    state = make_state(260.0, 704.0, vx=300.0, vy=-900.0)
    ai = AirHockeyAI()
    prediction = ai.predictor.predict(state.stone)
    home = state.ai_home_y
    crossings = [
        x0 + (home - y0) / (y1 - y0) * (x1 - x0)
        for (x0, y0), (x1, y1) in zip(prediction[:-1], prediction[1:])
        if y1 <= home < y0
    ]
    assert crossings
    assert abs(crossings[0] - 434.16) < 0.1
    assert abs(ai._predict_stone_x(state, home, prediction) - crossings[0]) < 1e-9
    decision = ai.choose_target(state, prediction=prediction)
    expected_x = layout.RINK_CENTER_X * (1.0 - NO_ERROR.prediction) + crossings[0] * NO_ERROR.prediction
    assert abs(decision.target_x - expected_x) < 1e-9
    assert decision.target_y == home


def _assert_realtime_threat_reuses_prediction(stone_y):
    state = make_state(260.0, stone_y, vx=180.0, vy=-250.0)
    predictor = CountingPredictor()
    ai = AirHockeyAI(predictor=predictor)

    # Standalone callers still compute their own prediction on every reaction tick.
    baseline = ai.update(state, 1 / 60)
    assert predictor.calls == 1

    prediction = predictor.predict(state.stone)
    assert predictor.calls == 2
    reused = ai.update(state, 1 / 60, prediction=prediction)
    assert (reused.target_x, reused.target_y) == (baseline.target_x, baseline.target_y)
    assert reused.stalled_stone_phase == baseline.stalled_stone_phase
    assert predictor.calls == 2

    direct = ai.choose_target(state, prediction=prediction)
    assert (direct.target_x, direct.target_y) == (baseline.target_x, baseline.target_y)
    assert predictor.calls == 2
    standalone = ai.choose_target(state)
    assert (standalone.target_x, standalone.target_y) == (baseline.target_x, baseline.target_y)
    assert predictor.calls == 3


def test_realtime_threat_outside_attack_zone_reuses_prediction():
    _assert_realtime_threat_reuses_prediction(500.0)


def test_reaction_timer_holds_previous_target():
    ai = AirHockeyAI()
    state = make_state(300.0, 200.0)
    state.reaction_timer = 0.05
    decision = ai.update(state, 0.01)
    assert decision.target_x == state.target_x
    assert abs(decision.reaction_timer - 0.04) < 1e-9


def test_serve_phase_switches_to_striking_after_arrival():
    ai = AirHockeyAI()
    state = make_state(0.0, 0.0)
    state.awaiting_serve = True
    state.current_server = "ai"
    state.serve_phase = "positioning"
    state.ai_x = layout.RINK_CENTER_X
    state.ai_y = layout.RINK_CENTER_Y - layout.MALLET_RADIUS - layout.STONE_RADIUS - 6.0
    assert ai.advance_serve_phase(state, 1 / 60) == "striking"


LIVE = replace(layout.DIFFICULTIES["普通"], aim_error=0.0, prediction=1.0,
               reaction_delay=0.0, attack_line=layout.RINK_CENTER_Y)


def _live_state(stone_x, stone_y, vx, vy):
    return replace(make_state(stone_x, stone_y, vx, vy), difficulty=LIVE)


def test_fast_shot_guard_has_hysteresis_against_velocity_noise():
    """冲门球的预测穿线点在门柱附近抖动时，Y 目标不能在防守线和冰壶之间来回跳。"""
    home = ai_home_y()
    inside = layout.GOAL_RIGHT + layout.STONE_RADIUS * 0.5    # 进入门限内
    wobble = layout.GOAL_RIGHT + layout.STONE_RADIUS * 2.0    # 进入门限外、退出门限内
    outside = layout.GOAL_RIGHT + layout.STONE_RADIUS * 4.0   # 明确偏离球门
    ai = AirHockeyAI()
    # 没进入守门模式时，门柱外 2R 的球不算冲门（上前击打）
    assert ai.choose_target(_live_state(wobble, 330.0, 0.0, -300.0)).target_y > home + 100.0
    # 明确冲门：进入守门线模式；之后穿线点在门柱附近抖动也保持
    for x in (inside, wobble, inside, wobble, wobble):
        assert ai.choose_target(_live_state(x, 330.0, 0.0, -300.0)).target_y == home
    # 明确偏离球门才退出
    assert ai.choose_target(_live_state(outside, 330.0, 0.0, -300.0)).target_y > home + 100.0
    # 速度迟滞：守门模式下 vy 落在进入阈值以上、退出阈值以下仍保持（这里只看守门判断，关掉迎击）
    ai = AirHockeyAI()
    with patch.object(ai_module, "STRIKE_THROUGH", 0.0):
        assert ai.choose_target(_live_state(300.0, 200.0, 0.0, -300.0)).target_y == home
        assert ai.choose_target(_live_state(300.0, 195.0, 0.0, -100.0)).target_y == home
        assert ai.choose_target(_live_state(300.0, 184.0, 0.0, -45.0)).target_y == home
        assert ai._goal_guard
        # 冰壶已越过防守线且仍在球槌前方时，退守球门侧拦截而非倒退回 home
        past_home = replace(_live_state(300.0, 160.0, 60.0, -300.0), ai_y=120.0)
        decision = ai.choose_target(past_home)
        assert decision.target_y == 120.0 and decision.target_x > 300.0


def test_goal_guard_strikes_through_only_when_puck_is_about_to_arrive():
    """守门线等球时，冰壶快到了才迎着来球方向冲出去打，远的时候老老实实等在防守线。"""
    home = ai_home_y()
    contact = layout.STONE_RADIUS + layout.MALLET_RADIUS
    far = AirHockeyAI().choose_target(_live_state(300.0, 380.0, 0.0, -600.0))
    assert far.target_y == home
    # 再过约 0.05s 就碰到球槌：目标沿来球方向（+y）往前推
    near = AirHockeyAI().choose_target(_live_state(300.0, home + contact + 30.0, 0.0, -600.0))
    assert near.target_x == 300.0
    assert near.target_y == home + ai_module.STRIKE_THROUGH


def test_slow_ball_that_stops_before_defense_line_is_attacked_not_guarded():
    """vy 足够负但滑不到防守线就会停下的慢球，应上前击打而不是退守。"""
    ai = AirHockeyAI()
    decision = ai.choose_target(_live_state(300.0, 330.0, 0.0, -70.0))
    assert decision.target_y > ai_home_y() + 100.0


def test_reset_clears_retrieve_memory_so_next_puck_starts_from_idle():
    """上一颗球回收到 striking 后，新放的静止球不能直接从 striking 开始斜着推。"""
    ai = AirHockeyAI()
    first = make_state(300.0, 250.0, ai_y=250.0 - 65.0)   # 已在球后方且对齐
    assert ai.choose_target(first).stalled_stone_phase == "striking"
    ai.reset()
    second = make_state(480.0, 300.0, ai_y=200.0)
    second.ai_x = 300.0
    assert ai.choose_target(second) == AirHockeyAI().choose_target(second)


def test_diagonal_fast_shots_separate_goal_threat_from_defense_line_intercept():
    """斜射守门：用本次逼近底线的预测判断进球威胁，用防守线交点选择拦截位置。"""
    home = ai_home_y()
    predictor = TrajectoryPredictor()

    # 1. 斜射进门球：穿防守线时 x≈425（在门柱外），但无人拦截会进门 -> 必须进入守门模式并在防守线 x≈425 拦截
    diag_in = _live_state(507.0, 300.0, -400.0, -575.0)
    pred_in = predictor.predict(diag_in.stone)
    ai_in = AirHockeyAI(predictor=predictor)
    dec_in = ai_in.choose_target(diag_in, prediction=pred_in)
    assert ai_in._goal_guard and not ai_in._attacking
    assert dec_in.target_y == home
    assert abs(dec_in.target_x - 424.58) < 1.0

    # 2. 斜射偏出球：穿防守线时 x≈350（在门内），但到本方底墙时已偏出 -> 不进守门模式，走普通追击
    diag_out = _live_state(210.0, 350.0, 500.0, -600.0)
    pred_out = predictor.predict(diag_out.stone)
    ai_out = AirHockeyAI(predictor=predictor)
    dec_out = ai_out.choose_target(diag_out, prediction=pred_out)
    assert not ai_out._goal_guard and ai_out._attacking
    assert (dec_out.target_x, dec_out.target_y) == (210.0, 350.0)

    # 若偏出球反弹远离后又绕回球门，也不能把后续折返威胁提前算到当前
    rebound_return = replace(pred_out, trajectory=list(pred_out.trajectory) + [(300.0, 20.0)])
    ai_rebound = AirHockeyAI(predictor=predictor)
    dec_rebound = ai_rebound.choose_target(diag_out, prediction=rebound_return)
    assert not ai_rebound._goal_guard and ai_rebound._attacking
    assert (dec_rebound.target_x, dec_rebound.target_y) == (210.0, 350.0)

    # 3. 正面快球：威胁点与防守线交点都在门内 -> 进入守门模式
    front = _live_state(300.0, 380.0, 0.0, -600.0)
    pred_front = predictor.predict(front.stone)
    ai_front = AirHockeyAI(predictor=predictor)
    dec_front = ai_front.choose_target(front, prediction=pred_front)
    assert ai_front._goal_guard and not ai_front._attacking
    assert (dec_front.target_x, dec_front.target_y) == (300.0, home)


def test_slow_ball_unaligned_x_holds_y_and_realigns_if_target_invalidated():
    """慢球到来时 X 轴未对齐，Y 轴不得提前跨球；运动中击球点失准时退回对齐。"""
    bounds = PLCLink("offline").reachable_bounds
    ai = AirHockeyAI(mallet_speed=1000.0, recovery_bounds=bounds)
    # 复现视频 13.4s 场景：推手在左后方 (118.5, 144.8)，慢球在 (380.0, 490.0) 緩慢滑入
    state = replace(_live_state(380.0, 490.0, 20.0, -55.0), ai_x=118.5, ai_y=144.8)
    dec_unaligned = ai.choose_target(state)
    assert abs(dec_unaligned.target_x - 380.0) < 30.0
    assert dec_unaligned.target_y == 144.8, f"X 未对齐时 Y 不得提前前冲: {dec_unaligned}"

    # X 轴完成对齐后，才允许沿 Y 轴纵向出击
    aligned_state = replace(state, ai_x=dec_unaligned.target_x, ai_y=144.8)
    dec_aligned = ai.choose_target(aligned_state)
    assert dec_aligned.target_y > 400.0, f"X 对齐后应纵向出击: {dec_aligned}"

    # 纵向出击途中球发生横向偏折（原定击球点失效），立即中止纵向推进重新对齐 X
    deflected_state = replace(_live_state(460.0, 420.0, 60.0, -55.0), ai_x=380.0, ai_y=260.0)
    dec_deflected = ai.choose_target(deflected_state)
    assert dec_deflected.target_y == 260.0, f"原击球点失效后应停住 Y 重新对齐 X: {dec_deflected}"


def test_low_speed_close_range_strike_does_not_overshoot():
    """低速近距离迎击不会产生 STRIKE_THROUGH=80 的危险过冲，且 X 未对齐时不触发迎击。"""
    ai = AirHockeyAI(mallet_speed=1000.0)
    # 近距离慢球（y=260, vy=-50），推手已对齐在 (300, 210)
    close_slow = replace(_live_state(300.0, 260.0, 0.0, -50.0), ai_x=300.0, ai_y=210.0)
    dec = ai.choose_target(close_slow)
    assert dec.target_y <= close_slow.stone.y + layout.MALLET_RADIUS

    # 若 X 未对齐（ai_x=235 偏离 65 单位），即使总距离在 80 以内也严禁触发 _strike_through
    unaligned_close = replace(_live_state(300.0, 220.0, 0.0, -400.0), ai_x=235.0, ai_y=ai_home_y())
    dec_unaligned = ai.choose_target(unaligned_close)
    assert not ai._striking
    assert dec_unaligned.target_y == ai_home_y()


def test_behind_puck_recovery_does_not_reset_under_velocity_and_position_noise():
    """球落到推手身后且伴随卡尔曼速度抖动（±15）时，回收阶段单调推进不反复重置。"""
    bounds = PLCLink("offline").reachable_bounds
    ai = AirHockeyAI(mallet_speed=1000.0, recovery_bounds=bounds)
    state = replace(_live_state(320.0, 185.0, 0.0, 0.0), ai_x=320.0, ai_y=260.0)
    phases = []
    phase_order = ai.RETRIEVE_PHASES
    noise_seq = [(-8.0, -14.0), (10.0, 12.0), (-12.0, -16.0), (6.0, -11.0)]
    for step in range(120):
        nvx, nvy = noise_seq[step % len(noise_seq)]
        jitter_x = 1.5 if step % 2 == 0 else -1.5
        state.stone = StoneState(x=320.0 + jitter_x, y=185.0, vx=nvx, vy=nvy)
        decision = ai.choose_target(state)
        assert decision.stalled_stone_phase in phase_order, decision
        if phases:
            assert phase_order.index(decision.stalled_stone_phase) >= phase_order.index(phases[-1]), (
                f"回收阶段发生倒退重置: {phases[-1]} -> {decision.stalled_stone_phase}"
            )
        phases.append(decision.stalled_stone_phase)
        dx, dy = decision.target_x - state.ai_x, decision.target_y - state.ai_y
        dist = math.hypot(dx, dy)
        travel = min(dist, 8.0)
        if dist > 1e-6:
            state.ai_x += dx * travel / dist
            state.ai_y += dy * travel / dist
        state.target_x, state.target_y = decision.target_x, decision.target_y
        state.stalled_stone_phase = decision.stalled_stone_phase
        if decision.stalled_stone_phase == "striking" and state.ai_y >= 185.0:
            break
    assert "striking" in phases, f"实机行程下未能完成绕后推进到 striking: {phases}"


def test_stationary_puck_with_visual_noise_does_not_oscillate_wildly():
    """静止球在视觉/卡尔曼速度噪声下，不会在死球后撤与迎击前冲之间大幅往返。"""
    bounds = PLCLink("offline").reachable_bounds
    ai = AirHockeyAI(mallet_speed=1000.0, recovery_bounds=bounds)
    # 情况 1：球槌尚在远处 READY 位，静止球在 (360, 300) 带 ±15 速度噪声
    targets_far = []
    for i in range(20):
        vx = 12.0 if i % 2 == 0 else -12.0
        vy = -14.0 if i % 3 == 0 else 10.0
        state = replace(_live_state(360.0 + (i % 2), 300.0 - (i % 2), vx, vy),
                        ai_x=300.0, ai_y=ai_home_y())
        dec = ai.choose_target(state)
        targets_far.append((dec.target_x, dec.target_y))
    for (x0, y0), (x1, y1) in zip(targets_far[:-1], targets_far[1:]):
        assert math.hypot(x1 - x0, y1 - y0) <= 5.0, f"远处静止球目标大幅跳变: {(x0, y0)} -> {(x1, y1)}"

    # 情况 2：球槌已贴近静止球进入回收，速度在 5 与 16 单位/秒之间抖动，严禁跳出回收前冲 +80
    ai.reset()
    state_near = replace(_live_state(300.0, 260.0, 0.0, -5.0), ai_x=300.0, ai_y=240.0)
    first = ai.choose_target(state_near)
    assert first.stalled_stone_phase == "sidestepping"
    for vy in (-15.0, -4.0, 12.0, -16.0):
        noisy = replace(state_near, stone=StoneState(300.0, 260.0, 0.0, vy),
                        target_x=first.target_x, target_y=first.target_y,
                        stalled_stone_phase=first.stalled_stone_phase)
        dec = ai.choose_target(noisy)
        assert dec.stalled_stone_phase != "idle"
        assert abs(dec.target_y - first.target_y) < 5.0


def test_independent_xy_axes_never_cross_slow_ball_before_x_alignment():
    """独立 X/Y 轴仿真（即使 X 比 Y 快但 Y 距离极近、X 距离极远）：横梁绝不提前跨球，最终从球门侧击中。"""
    bounds = PLCLink("offline").reachable_bounds
    ai = AirHockeyAI(mallet_speed=1000.0, recovery_bounds=bounds)
    # Y 仅差 35 单位，X 相差 360 单位；即便 X 轴速度 (700) 比 Y 轴 (500) 快，不锁 Y 也会在 0.07s 内跨球
    state = replace(_live_state(460.0, 445.0, 0.0, -45.0), ai_x=100.0, ai_y=410.0)
    dt = 0.01
    vx_axis_max, vy_axis_max = 700.0, 500.0
    contact = layout.STONE_RADIUS + layout.MALLET_RADIUS
    contacted = False
    for _ in range(100):
        dec = ai.choose_target(state)
        # X 尚未进入接触宽度前，横梁 Y 坐标绝不能越过球心 Y
        if abs(state.ai_x - state.stone.x) > contact:
            assert state.ai_y < state.stone.y, (
                f"X 未对齐时横梁已跨过球: ai=({state.ai_x:.1f},{state.ai_y:.1f}), stone=({state.stone.x:.1f},{state.stone.y:.1f})"
            )
        # 模拟 PLC 两个独立 MC_MoveAbsolute 分别以各自速度逼近终点
        dx = dec.target_x - state.ai_x
        dy = dec.target_y - state.ai_y
        state.ai_x += math.copysign(min(abs(dx), vx_axis_max * dt), dx) if abs(dx) > 1e-9 else 0.0
        state.ai_y += math.copysign(min(abs(dy), vy_axis_max * dt), dy) if abs(dy) > 1e-9 else 0.0
        state.stone = StoneState(
            x=state.stone.x + state.stone.vx * dt,
            y=state.stone.y + state.stone.vy * dt,
            vx=state.stone.vx,
            vy=max(0.0, abs(state.stone.vy) - layout.STONE_FRICTION_DECELERATION * dt) * -1.0,
        )
        if math.hypot(state.ai_x - state.stone.x, state.ai_y - state.stone.y) <= contact:
            assert state.ai_y <= state.stone.y, "必须从球门侧（后方）完成接触击球"
            assert abs(state.ai_x - state.stone.x) <= layout.STONE_RADIUS + 2.0
            contacted = True
            break
    assert contacted, "独立 X/Y 轴在对齐后未能完成纵向击球接触"


def test_fast_incoming_unaligned_x_holds_defense_y_without_jitter():
    """实机快球进入半场但 X 尚未对齐时，即使 vy 观测剧烈抖动，target_y 也保持稳定在防守线。"""
    bounds = PLCLink("offline").reachable_bounds
    ai = AirHockeyAI(mallet_speed=1000.0, recovery_bounds=bounds)
    home = ai_home_y()
    for py, vy in ((357.0, -782.0), (345.0, -1212.0), (309.0, -1470.0), (274.0, -1246.0), (251.0, -771.0)):
        state = replace(_live_state(62.0, py, 20.0, vy), ai_x=210.0, ai_y=home + 2.0)
        dec = ai.choose_target(state)
        assert dec.target_y == home, f"vy={vy} 时 target_y 不应抖动: {dec}"
        assert dec.target_x < 180.0


def test_medium_diagonal_incoming_holds_y_until_x_aligned():
    """单轴实机面对中速斜向来球（speed > SLOW_ATTACK_SPEED 且 vy > FAST_SHOT_ENTER_VY），X 未对齐前必须先锁住 Y。"""
    bounds = PLCLink("offline").reachable_bounds
    ai = AirHockeyAI(mallet_speed=1000.0, recovery_bounds=bounds)
    home = ai_home_y()
    # vx=140, vy=-70 => speed=156.5 (>120) 且 vy=-70 (>-87)，原先落入两档之间的空隙
    unaligned = replace(_live_state(380.0, 360.0, 140.0, -70.0), ai_x=220.0, ai_y=home)
    dec_wait = ai.choose_target(unaligned)
    assert dec_wait.target_y == home, f"X 未对齐时 Y 不应提前前冲: {dec_wait}"
    assert dec_wait.target_x > 380.0

    # X 对齐到 ATTACK_ALIGN_ENTER 以内后，才放行 Y 前冲迎击
    aligned = replace(unaligned, ai_x=dec_wait.target_x)
    dec_go = ai.choose_target(aligned)
    assert dec_go.target_y > home + 50.0, f"X 已对齐后 Y 应前冲迎击: {dec_go}"


def test_fast_diagonal_incoming_unlocks_y_when_aligned_to_lead_x():
    """高速斜射 |lead_x - stone.x| > contact 时，球槌站到 lead_x 必须放行 Y；未对齐 lead_x 时仍锁 Y。"""
    bounds = PLCLink("offline").reachable_bounds
    ai = AirHockeyAI(mallet_speed=500.0, recovery_bounds=bounds)
    home = ai_home_y()
    contact = layout.STONE_RADIUS + layout.MALLET_RADIUS
    # 球在 (160, 480) 高速斜向右上方冲向右侧 (vx=450, vy=-180)
    base = replace(_live_state(160.0, 480.0, 450.0, -180.0), ai_x=320.0, ai_y=home)
    lead_x, lead_y = ai._lead_target(base, None)
    assert abs(lead_x - base.stone.x) > contact, (lead_x, base.stone.x, contact)
    assert lead_y > home + 50.0, (lead_y, home)

    # 1. 球槌已站到 lead_x：不应因 |ai_x - stone.x| > contact 而死锁 Y
    at_lead = replace(base, ai_x=lead_x)
    dec_go = ai.choose_target(at_lead)
    assert dec_go.target_y > home + 50.0, f"已对齐 lead_x 仍锁死 Y: {dec_go}"

    # 2. 球槌远离 lead_x（即使紧贴当前 stone.x）：必须先锁住 Y 去对齐拦截点
    ai_far = AirHockeyAI(mallet_speed=500.0, recovery_bounds=bounds)
    at_stone = replace(base, ai_x=base.stone.x)
    dec_wait = ai_far.choose_target(at_stone)
    assert dec_wait.target_y == home, f"未对齐 lead_x 时 Y 不应提前前冲: {dec_wait}"


