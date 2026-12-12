"""鼠标对战电脑的虚拟空气冰壶，只用 tkinter。

运行：python sim_gui/game.py（或 python main.py --sim）
玩家按住左键控制下方蓝色球槌，电脑控制上方红色球槌。
"""

import argparse
from contextlib import ExitStack
import json
import math
import os
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gui_config
from air_hockey import core_config as core
from air_hockey.core_config import (
    COLLISION_EPSILON,
    DIFFICULTIES,
    FRAME_INTERVAL_MS,
    GOAL_DEPTH,
    GOAL_LEFT,
    GOAL_POST_RADIUS,
    GOAL_POSTS,
    GOAL_RIGHT,
    MALLET_RADIUS,
    MALLET_RESTITUTION,
    MAX_FRAME_GAP,
    MAX_FRAME_TIME,
    MAX_PHYSICS_STEP,
    PLAYER_IMPACT_SPEED_SCALE,
    AI_IMPACT_SPEED_SCALE,
    PLAYER_MAX_SPEED,
    PREDICTION_COLOR,
    PREDICTION_DISPLAY_SMOOTHING,
    PREDICTION_REFRESH_INTERVAL,
    RINK_BOTTOM,
    RINK_CENTER_X,
    RINK_CENTER_Y,
    RINK_LEFT,
    RINK_RIGHT,
    RINK_TOP,
    STONE_RADIUS,
    STONE_STOP_SPEED,
)
from air_hockey.ai import AirHockeyAI
from air_hockey.app.diagnostics import close_on_interrupt, record_window
from air_hockey.physics import (
    StoneMotion,
    bounce_off_post,
    circle_post_contact,
    clamp,
    goal_scorer,
    stone_inside_goal_mouth,
)
from air_hockey.game_state import GameState, StoneState, TrackingState
from air_hockey.control import PLCLink
from air_hockey.control.protocol import PLC_HELP
from air_hockey.prediction import TrajectoryPredictor


class AirHockeyGame:
    def __init__(self, root: tk.Tk, plc_ip: str = None, ui_scale: float = None,
                 plc_rate: float = 30.0, diagnostics_log=None) -> None:
        self.root = root
        self.diagnostics_log = diagnostics_log
        self._last_diagnostic_sample = 0.0
        self.ui_scale = float(ui_scale if ui_scale is not None else gui_config.UI_SCALE)
        self.predictor = TrajectoryPredictor()
        self.ai_controller = AirHockeyAI(predictor=self.predictor)
        self.closed = False
        self.game_loop_id = None
        self.player_score = self.ai_score = 0
        self.running = False
        self.started = False
        initial_message = self._serve_instruction("player")
        self.mouse_button_down = False
        self.mouse_control_active = False
        self.ai_home_y = core.AI_HOME_Y
        self.score_var = tk.StringVar(value="0 : 0")
        self.status_text = initial_message
        self.status_header_var = tk.StringVar(value=initial_message)
        self.last_rendered_status = initial_message
        self.transient_status = ""
        self.transient_status_until = 0.0
        self.plc_warning = ""
        self.axis_status_text = ""
        self.plc_axis_alarm = False
        self.plc_feedback_ready = False
        self.plc = PLCLink(plc_ip, period=1.0 / plc_rate, zone=(RINK_LEFT, RINK_RIGHT, RINK_TOP, RINK_CENTER_Y)) if plc_ip else None
        if self.plc is not None:
            self.ai_controller.recovery_bounds = self.plc.reachable_bounds
        self.difficulty = DIFFICULTIES["普通"]
        self.prediction_cache = []
        self.prediction_display_points = []
        self.prediction_cache_age = PREDICTION_REFRESH_INTERVAL
        self.prediction_cache_origin = (RINK_CENTER_X, RINK_CENTER_Y)
        self.prediction_cache_velocity = (0.0, 0.0, 0.0, 0.0)
        self.prediction_cache_response_active = False
        self.prediction_line_visible = False
        self.prediction_render_counter = 0
        self.difficulty_var = tk.StringVar(value="普通")
        self.start_button_var = tk.StringVar(value="开始游戏")
        self._configure_window()
        self._build_ui()
        self._bind_controls()
        self._reset_round(initial_message, "player")
        if self.plc:
            self.plc.start()
            self._sync_plc()
        self._render()
        self.last_frame_time = time.perf_counter()
        self._schedule_game_loop()

    def _schedule_game_loop(self) -> None:
        if self.closed:
            return
        try:
            self.game_loop_id = self.root.after(FRAME_INTERVAL_MS, self._game_loop)
        except tk.TclError:
            self.game_loop_id = None
            self.closed = True

    def _configure_window(self) -> None:
        self.root.title("虚拟空气冰壶")
        self.root.configure(bg="#0b2239")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Difficulty.TRadiobutton", background="#102f4c", foreground="#eaf7ff", font=("Microsoft YaHei UI", 10), padding=(8, 5))
        style.map("Difficulty.TRadiobutton", background=[("active", "#174469")], foreground=[("active", "#ffffff")])

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#0b2239", height=188 if self.plc else 154)
        header.pack(fill="x", padx=16, pady=(12, 7))
        header.pack_propagate(False)
        title_row = tk.Frame(header, bg="#0b2239")
        title_row.pack(fill="x")
        title_box = tk.Frame(title_row, bg="#0b2239")
        title_box.pack(side="left")
        tk.Label(title_box, text="虚拟空气冰壶", bg="#0b2239", fg="#ffffff", font=("Microsoft YaHei UI", 18, "bold")).pack(anchor="w")
        tk.Label(title_box, text="红方电脑在上 · 蓝方玩家在下", bg="#0b2239", fg="#9fc6df", font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(2, 0))
        tk.Label(title_box, textvariable=self.status_header_var, bg="#0b2239", fg="#f5cf70", font=("Microsoft YaHei UI", 9, "bold"), anchor="w", wraplength=max(240, int(gui_config.CANVAS_WIDTH * 0.58))).pack(anchor="w", pady=(2, 0))
        score_box = tk.Frame(title_row, bg="#0b2239")
        score_box.pack(side="right")
        tk.Label(score_box, text="玩家          电脑", bg="#0b2239", fg="#9fc6df", font=("Microsoft YaHei UI", 9)).pack()
        self.score_label = tk.Label(score_box, textvariable=self.score_var, bg="#0b2239", fg="#ffffff", font=("Consolas", 24, "bold"), anchor="center")
        self.score_label.pack()
        controls = tk.Frame(header, bg="#0b2239")
        controls.pack(fill="x", pady=(8, 0))
        difficulty_box = tk.Frame(controls, bg="#102f4c", padx=5, pady=3)
        difficulty_box.pack(side="left")
        tk.Label(difficulty_box, text="难度", bg="#102f4c", fg="#9fc6df", font=("Microsoft YaHei UI", 9)).pack(side="left", padx=(4, 2))
        for name in DIFFICULTIES:
            ttk.Radiobutton(difficulty_box, text=name, value=name, variable=self.difficulty_var, command=self._difficulty_changed, style="Difficulty.TRadiobutton", takefocus=False).pack(side="left")
        button_box = tk.Frame(controls, bg="#0b2239")
        button_box.pack(side="right")
        tk.Button(button_box, textvariable=self.start_button_var, command=self.toggle_pause, width=10, relief="flat", bd=0, bg="#18a7d6", activebackground="#36b9e3", fg="#ffffff", activeforeground="#ffffff", font=("Microsoft YaHei UI", 10, "bold"), cursor="hand2").pack(side="left", padx=(0, 8))
        tk.Button(button_box, text="重新开局", command=self.reset_match, width=9, relief="flat", bd=0, bg="#274c69", activebackground="#356685", fg="#ffffff", activeforeground="#ffffff", font=("Microsoft YaHei UI", 10), cursor="hand2").pack(side="left")
        if self.plc:
            axis_buttons = tk.Frame(header, bg="#0b2239")
            axis_buttons.pack(anchor="e", pady=(4, 0))
            for text, command in (("轴使能 E", self._enable_axes), ("轴回零 H", self._home_axes), ("轴复位 C", self._reset_axes)):
                tk.Button(axis_buttons, text=text, command=command, relief="flat", bd=0, bg="#3b5a2e", activebackground="#4e7440", fg="#ffffff", activeforeground="#ffffff", font=("Microsoft YaHei UI", 9), cursor="hand2").pack(side="left", padx=(6, 0))
        self.canvas = tk.Canvas(self.root, width=gui_config.CANVAS_WIDTH, height=gui_config.CANVAS_HEIGHT, bg="#dff4fc", highlightthickness=0, cursor="arrow")
        self.canvas.pack(padx=20, pady=(0, 7))
        self._draw_rink()
        tk.Label(self.root, text="按住左键拖动：控制球槌    空格：开始/暂停    R：重新开局" + ("    E/H/C：轴使能/回零/复位" if self.plc else ""), bg="#0b2239", fg="#86adc5", font=("Microsoft YaHei UI", 9), wraplength=gui_config.CANVAS_WIDTH).pack(pady=(0, 12))

    def _draw_rink(self) -> None:
        c = self.canvas
        scale = self.ui_scale
        line_width_4 = max(1, round(4 * scale))
        line_width_3 = max(1, round(3 * scale))
        line_width_2 = max(1, round(2 * scale))
        goal_ranges = (
            ((RINK_TOP - GOAL_DEPTH) * scale, RINK_TOP * scale),
            (RINK_BOTTOM * scale, (RINK_BOTTOM + GOAL_DEPTH) * scale),
        )
        for y1, y2 in goal_ranges:
            c.create_rectangle(GOAL_LEFT * scale, y1, GOAL_RIGHT * scale, y2, fill="#c7e8f4", outline="#e84b5f", width=line_width_4)
        for y1, y2 in goal_ranges:
            for x in range(int((GOAL_LEFT + 14) * scale), int(GOAL_RIGHT * scale), max(1, round(16 * scale))):
                c.create_line(x, y1, x, y2, fill="#98c6d7")
        c.create_rectangle(RINK_LEFT * scale, RINK_TOP * scale, RINK_RIGHT * scale, RINK_BOTTOM * scale, fill="#edfaff", outline="#167ca8", width=max(1, round(5 * scale)))
        c.create_line((RINK_LEFT + 3) * scale, RINK_CENTER_Y * scale, (RINK_RIGHT - 3) * scale, RINK_CENTER_Y * scale, fill="#e45b69", width=line_width_4)
        c.create_oval((RINK_CENTER_X - 82) * scale, (RINK_CENTER_Y - 82) * scale, (RINK_CENTER_X + 82) * scale, (RINK_CENTER_Y + 82) * scale, outline="#55aacf", width=line_width_3)
        c.create_oval((RINK_CENTER_X - 7) * scale, (RINK_CENTER_Y - 7) * scale, (RINK_CENTER_X + 7) * scale, (RINK_CENTER_Y + 7) * scale, fill="#e45b69", outline="")
        for y in ((RINK_TOP + 205) * scale, (RINK_BOTTOM - 205) * scale):
            c.create_line((RINK_LEFT + 3) * scale, y, (RINK_RIGHT - 3) * scale, y, fill="#7cc5df", width=line_width_2)
            for x in ((RINK_CENTER_X - 145) * scale, (RINK_CENTER_X + 145) * scale):
                c.create_oval(x - 29 * scale, y - 29 * scale, x + 29 * scale, y + 29 * scale, outline="#7cc5df", width=line_width_2)
                c.create_oval(x - 5 * scale, y - 5 * scale, x + 5 * scale, y + 5 * scale, fill="#e45b69", outline="")
        for y, text in (((RINK_TOP + 25) * scale, "电脑半场"), ((RINK_BOTTOM - 25) * scale, "玩家半场")):
            c.create_text(RINK_CENTER_X * scale, y, text=text, fill="#5b9fbd", font=("Microsoft YaHei UI", max(8, round(11 * scale)), "bold"))
        self.prediction_line_item = c.create_line(0, 0, 0, 0, fill=PREDICTION_COLOR, width=max(2, round(3.2 * scale)), capstyle=tk.BUTT, joinstyle=tk.ROUND, state="hidden")
        self.player_item = c.create_oval(0, 0, 0, 0, fill="#118fc5", outline="#075e83", width=max(1, round(4 * scale)))
        self.ai_item = c.create_oval(0, 0, 0, 0, fill="#eb4f5d", outline="#9f2633", width=max(1, round(4 * scale)))
        self.stone_item = c.create_oval(0, 0, 0, 0, fill="#172b3b", outline="#07121b", width=max(1, round(3 * scale)))
        self.player_glint = c.create_oval(0, 0, 0, 0, fill="#76d1ee", outline="")
        self.ai_glint = c.create_oval(0, 0, 0, 0, fill="#ff9ca5", outline="")
        if self.plc:
            self.plc_status_item = c.create_text(10 * scale, (gui_config.BASE_CANVAS_HEIGHT - 20) * scale, text="", anchor="w", fill="#173e55", font=("Microsoft YaHei UI", max(8, round(10 * scale)), "bold"))
            self.plc_debug_item = c.create_text(10 * scale, (gui_config.BASE_CANVAS_HEIGHT - 38) * scale, text="", anchor="w", fill="#4a6b80", font=("Microsoft YaHei UI", max(8, round(9 * scale))))

    def _bind_controls(self) -> None:
        self.canvas.bind("<ButtonPress-1>", self._mouse_pressed)
        self.canvas.bind("<B1-Motion>", self._mouse_dragged)
        self.root.bind("<ButtonRelease-1>", self._mouse_released)
        self.root.bind("<space>", self._space_pressed)
        self.root.bind("<Key-r>", lambda _event: self.reset_match())
        self.root.bind("<Key-R>", lambda _event: self.reset_match())
        self.root.bind("1", lambda _event: self._set_difficulty("简单"))
        self.root.bind("2", lambda _event: self._set_difficulty("普通"))
        self.root.bind("3", lambda _event: self._set_difficulty("困难"))
        if self.plc:
            for key, command in (("e", self._enable_axes), ("h", self._home_axes), ("c", self._reset_axes)):
                self.root.bind(key, lambda _event, action=command: action())
                self.root.bind(key.upper(), lambda _event, action=command: action())

    def _update_mouse_target(self, event) -> None:
        self.mouse_target_x = float(event.x) / self.ui_scale
        self.mouse_target_y = float(event.y) / self.ui_scale

    def _mouse_pressed(self, event) -> None:
        self._update_mouse_target(event)
        self.mouse_button_down = True
        self._sync_player_mouse_control()

    def _mouse_dragged(self, event: tk.Event) -> None:
        if self.mouse_button_down:
            self._update_mouse_target(event)

    def _stop_player_control(self) -> None:
        self.mouse_control_active = False
        self.player_vx = self.player_vy = 0.0
        self.canvas.configure(cursor="arrow")

    def _sync_player_mouse_control(self) -> None:
        self.mouse_control_active = self.running and self.mouse_button_down
        if self.mouse_control_active:
            self.canvas.configure(cursor="none")
        else:
            self._stop_player_control()

    def _mouse_released(self, _event) -> None:
        self.mouse_button_down = False
        self._sync_player_mouse_control()

    def _space_pressed(self, event):
        if event.widget.winfo_class() in {"Button", "TButton", "Radiobutton", "TRadiobutton"}:
            return None
        self.toggle_pause()
        return "break"

    def read_player_target(self):
        return self.mouse_target_x, self.mouse_target_y

    def toggle_pause(self) -> None:
        if not self.running and self.plc:
            self._sync_plc()
            if not self.plc_feedback_ready or self.plc_warning:
                self._flash_status(self.plc_warning or "PLC 反馈未就绪，不能启动实机模式", seconds=6.0)
                return
        self.running = not self.running
        self.started = True
        self.last_frame_time = time.perf_counter()
        self.prediction_cache_age = PREDICTION_REFRESH_INTERVAL
        if self.running:
            self._sync_player_mouse_control()
            self.start_button_var.set("暂停")
        else:
            self._stop_player_control()
            self.start_button_var.set("继续")
            self.status_text = "已暂停"
            if self.plc:
                self.plc.clear_target()

    def reset_match(self) -> None:
        if self.plc:
            self.plc.clear_target()
        self.player_score = self.ai_score = 0
        self.running = False
        self.started = False
        self.start_button_var.set("开始游戏")
        self._reset_round(self._serve_instruction("player"), "player")
        self._update_score_text()
        self._render()

    def _difficulty_changed(self) -> None:
        self.ai_reaction_timer = 0.0
        self.difficulty = DIFFICULTIES[self.difficulty_var.get()]
        if self.started and not self.running:
            self.status_text = f"当前难度：{self.difficulty_var.get()}"

    def _set_difficulty(self, name: str) -> None:
        self.difficulty_var.set(name)
        self._difficulty_changed()

    @staticmethod
    def _serve_instruction(server):
        return "玩家开球：按住左键，用球槌击球" if server == "player" else "电脑开球"

    def _reset_round(self, message, server) -> None:
        previous_player_position = (self.player_x, self.player_y) if self.running and self.mouse_button_down else None
        previous_mouse_target = (self.mouse_target_x, self.mouse_target_y) if self.mouse_button_down else None
        self.mouse_control_active = False
        self.canvas.configure(cursor="arrow")
        self.current_server = server
        if previous_player_position is None:
            self.player_x = RINK_CENTER_X
            self.player_y = RINK_BOTTOM - (RINK_BOTTOM - RINK_CENTER_Y) * 0.47
        else:
            player_min_y = RINK_CENTER_Y + MALLET_RADIUS
            if server == "ai":
                player_min_y += STONE_RADIUS + 8.0
            self.player_x = clamp(previous_player_position[0], RINK_LEFT + MALLET_RADIUS, RINK_RIGHT - MALLET_RADIUS)
            self.player_y = clamp(previous_player_position[1], player_min_y, RINK_BOTTOM - MALLET_RADIUS)
        self.player_vx = self.player_vy = 0.0
        if previous_mouse_target is None:
            self.mouse_target_x = self.player_x
            self.mouse_target_y = self.player_y
        else:
            self.mouse_target_x, self.mouse_target_y = previous_mouse_target
        if not self.plc or not self.plc_feedback_ready:
            self.ai_x = RINK_CENTER_X
            self.ai_y = self.ai_home_y
            self.ai_vx = self.ai_vy = 0.0
        self.ai_target_x = RINK_CENTER_X
        self.ai_target_y = self.ai_home_y
        self.ai_reaction_timer = 0.0
        self.ai_controller.reset()
        self.ai_serve_phase = "positioning" if server == "ai" else "idle"
        self.ai_stalled_stone_phase = "idle"
        self.stone = StoneMotion(x=RINK_CENTER_X, y=RINK_CENTER_Y)
        self.awaiting_serve = True
        self.round_message = message
        self.status_text = message
        self.prediction_cache = []
        self.prediction_display_points = []
        self.prediction_cache_age = PREDICTION_REFRESH_INTERVAL
        self.prediction_cache_origin = (RINK_CENTER_X, RINK_CENTER_Y)
        self.prediction_cache_velocity = (0.0, 0.0, 0.0, 0.0)
        self.prediction_cache_response_active = False
        if self.plc:
            self.plc.clear_target()
            self.plc.reset_tracking()
        self._sync_player_mouse_control()

    def _game_loop(self) -> None:
        self.game_loop_id = None
        if self.closed:
            return
        self._sync_plc()
        now = time.perf_counter()
        elapsed = now - self.last_frame_time
        self.last_frame_time = now
        if elapsed > MAX_FRAME_GAP:
            dt = 0.0
            self.ai_reaction_timer = 0.0
            self.prediction_cache_age = PREDICTION_REFRESH_INTERVAL
        else:
            dt = min(elapsed, MAX_FRAME_TIME)
        self.prediction_cache_age += dt
        if self.running:
            step_count = max(1, math.ceil(dt / MAX_PHYSICS_STEP))
            step_time = dt / step_count
            for _ in range(step_count):
                player_previous = (self.player_x, self.player_y)
                ai_previous = (self.ai_x, self.ai_y)
                self._move_player(step_time)
                self._move_ai(step_time)
                if self._move_stone(step_time, player_previous, ai_previous):
                    break
        if self.closed:
            return
        if self.plc:
            if self.running and self.plc_feedback_ready and not self.plc_warning:
                self.plc.set_target(self.ai_target_x, self.ai_target_y)
            else:
                self.plc.clear_target()
        self._render()
        if self.diagnostics_log is not None and now - self._last_diagnostic_sample >= 0.1:
            self._record_diagnostic_sample(now)
        self._schedule_game_loop()

    def _record_diagnostic_sample(self, now):
        self._last_diagnostic_sample = now
        vx, vy = self.stone.collision_velocity()
        sample = {
            "timestamp": now, "running": self.running, "score": self.score_var.get(),
            "awaiting_serve": self.awaiting_serve, "server": self.current_server,
            "stone": {"x": self.stone.x, "y": self.stone.y, "vx": vx, "vy": vy},
            "player": [self.player_x, self.player_y],
            "ai": [self.ai_x, self.ai_y], "ai_target": [self.ai_target_x, self.ai_target_y],
            "plc": None if self.plc is None else self.plc.motion_snapshot(),
        }
        try:
            self.diagnostics_log.write(json.dumps(sample, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"[diag] 仿真数据写入失败：{exc}", flush=True)
            self.diagnostics_log = None

    def _move_player(self, dt) -> None:
        if not self.mouse_control_active:
            self.player_vx = self.player_vy = 0.0
            self.player_x, self.player_y, self.player_vx, self.player_vy = self._resolve_mallet_goal_posts(self.player_x, self.player_y, self.player_vx, self.player_vy)
            self.player_x, self.player_y, self.player_vx, self.player_vy = self._keep_mallet_clear_of_outer_corners(self.player_x, self.player_y, self.player_vx, self.player_vy)
            return
        target_x, target_y = self.read_player_target()
        target_x = clamp(target_x, RINK_LEFT + MALLET_RADIUS, RINK_RIGHT - MALLET_RADIUS)
        player_min_y = RINK_CENTER_Y + MALLET_RADIUS
        if self.awaiting_serve and self.current_server == "ai":
            player_min_y = RINK_CENTER_Y + MALLET_RADIUS + STONE_RADIUS + 8.0
        target_y = clamp(target_y, player_min_y, RINK_BOTTOM - MALLET_RADIUS)
        self.player_x, self.player_y, self.player_vx, self.player_vy = self._move_towards(self.player_x, self.player_y, target_x, target_y, PLAYER_MAX_SPEED, dt)
        self.player_x, self.player_y, self.player_vx, self.player_vy = self._resolve_mallet_goal_posts(self.player_x, self.player_y, self.player_vx, self.player_vy)
        self.player_x, self.player_y, self.player_vx, self.player_vy = self._keep_mallet_clear_of_outer_corners(self.player_x, self.player_y, self.player_vx, self.player_vy)

    def _move_ai(self, dt) -> None:
        difficulty = self.difficulty
        self._apply_ai_decision(self.ai_controller.update(self._game_state(), dt))
        ai_min_y = RINK_TOP + MALLET_RADIUS
        ai_max_y = RINK_CENTER_Y - MALLET_RADIUS
        if self.awaiting_serve and self.current_server == "player":
            ai_max_y = RINK_CENTER_Y - MALLET_RADIUS - STONE_RADIUS - 8.0
            if not self.plc:
                self.ai_y = min(self.ai_y, ai_max_y)
        self.ai_target_y = clamp(self.ai_target_y, ai_min_y, ai_max_y)
        if not self.plc:
            self.ai_x, self.ai_y, self.ai_vx, self.ai_vy = self._move_towards(self.ai_x, self.ai_y, self.ai_target_x, self.ai_target_y, difficulty.ai_speed, dt)
            self.ai_x, self.ai_y, self.ai_vx, self.ai_vy = self._resolve_mallet_goal_posts(self.ai_x, self.ai_y, self.ai_vx, self.ai_vy)
            self.ai_x, self.ai_y, self.ai_vx, self.ai_vy = self._keep_mallet_clear_of_outer_corners(self.ai_x, self.ai_y, self.ai_vx, self.ai_vy)
        self.ai_serve_phase = self.ai_controller.advance_serve_phase(self._game_state(), dt)

    def _game_state(self):
        stone_velocity_x, stone_velocity_y = self.stone.collision_velocity()
        return GameState(
            ai_x=self.ai_x,
            ai_y=self.ai_y,
            ai_home_y=self.ai_home_y,
            target_x=self.ai_target_x,
            target_y=self.ai_target_y,
            stone=StoneState(
                x=self.stone.x,
                y=self.stone.y,
                vx=stone_velocity_x,
                vy=stone_velocity_y,
                tracking_state=TrackingState.ACTIVE,
            ),
            awaiting_serve=self.awaiting_serve,
            current_server=self.current_server,
            serve_phase=self.ai_serve_phase,
            stalled_stone_phase=self.ai_stalled_stone_phase,
            reaction_timer=self.ai_reaction_timer,
            difficulty=self.difficulty,
        )

    def _apply_ai_decision(self, decision) -> None:
        self.ai_target_x = decision.target_x
        self.ai_target_y = decision.target_y
        self.ai_stalled_stone_phase = decision.stalled_stone_phase
        self.ai_reaction_timer = decision.reaction_timer

    def _sync_plc(self) -> None:
        """主线程只读取工作线程的反馈快照，绝不直接访问 PLC 网络。"""
        if not self.plc:
            return
        for message in self.plc.drain_messages():
            self._flash_status(message)
            if self.diagnostics_log is not None:
                print(f"[PLC] {message}", flush=True)

        feedback = self.plc.feedback
        # PLC 暂时连着但反馈停止更新时，上一笔位置同样不再可信。
        fresh = feedback.valid and 0 <= time.perf_counter() - feedback.stamp < 0.25
        online = bool(self.plc.connected and fresh)
        self.plc_feedback_ready = online and feedback.plc_echo_ok
        self.plc_axis_alarm = bool(online and (feedback.kinematics_error or feedback.x_err or feedback.y_err))
        if not online:
            self.plc_warning = "⚠️ PLC 未连接或位置反馈失效，实机不可启动；请检查连接"
            self.axis_status_text = ""
            self.ai_vx = self.ai_vy = 0.0
        else:
            if self.plc_feedback_ready:
                self.ai_x = clamp(feedback.x, 0.0, core.BASE_CANVAS_WIDTH)
                self.ai_y = clamp(feedback.y, 0.0, core.BASE_CANVAS_HEIGHT)
                self.ai_vx, self.ai_vy = feedback.vx, feedback.vy
            else:
                self.ai_vx = self.ai_vy = 0.0
            self.axis_status_text = (
                f"X轴{'✓' if feedback.x_en else '✗'}  Y轴{'✓' if feedback.y_en else '✗'}"
                f"{'  轴已就绪' if feedback.axes_ready else '  轴未就绪，请核对 PLC 状态'}"
                f"{'  运动中' if feedback.busy else ''}"
            )
            if feedback.kinematics_error:
                self.plc_warning = f"⚠️ XY轴报警 {feedback.kinematics_error} 未清除；请按 C 复位后再开始"
            elif feedback.x_err or feedback.y_err:
                self.plc_warning = "⚠️ X/Y 轴报警未清除；请按 C 复位后再开始"
            elif not feedback.plc_echo_ok:
                self.plc_warning = "⚠️ PLC 心跳无回显，CPU 可能处于 STOP；位置不可用"
            elif feedback.group_stop:
                self.plc_warning = "⚠️ PLC 停止所有运动触发置位；请先解除停止状态"
            elif feedback.comm_lost or feedback.comm_lost_latch:
                self.plc_warning = "⚠️ PLC 判定通信丢失；请检查连接并复位"
            elif not self.plc.armed:
                self.plc_warning = "⚠️ 实机未授权运动；请按 E 重新授权运动后手动开始"
            elif not feedback.axes_ready or not feedback.x_en or not feedback.y_en:
                self.plc_warning = "⚠️ 轴未就绪，请核对 PLC 状态。回零可能移动轴"
            else:
                self.plc_warning = ""

        if self.running and self.plc_warning:
            self.running = False
            self._stop_player_control()
            self.start_button_var.set("继续")
            self.plc.clear_target()
            self._flash_status("实机状态不安全，游戏已暂停；排除告警后手动继续", seconds=6.0)

    def _flash_status(self, message: str, seconds: float = 3.0) -> None:
        self.transient_status = message
        self.transient_status_until = time.monotonic() + seconds

    def _enable_axes(self) -> None:
        if self.plc:
            self._flash_status("轴使能指令已排队" if self.plc.enable_axes() else "PLC 未连接，使能指令未发送")

    def _home_axes(self) -> None:
        if self.plc:
            self._flash_status("轴回零指令已排队" if self.plc.home_axes() else "PLC 未连接，回零指令未发送")

    def _reset_axes(self) -> None:
        if self.plc:
            self._flash_status("轴复位指令已排队" if self.plc.axes_reset() else "PLC 未连接，复位指令未发送")

    @staticmethod
    def _resolve_mallet_goal_posts(mallet_x, mallet_y, mallet_vx, mallet_vy):
        minimum_distance = MALLET_RADIUS + GOAL_POST_RADIUS
        for post_x, post_y in GOAL_POSTS:
            hit = bounce_off_post(mallet_x, mallet_y, mallet_vx, mallet_vy, post_x, post_y, minimum_distance)
            if hit is not None:
                mallet_x, mallet_y, mallet_vx, mallet_vy, _bounced = hit
        return mallet_x, mallet_y, mallet_vx, mallet_vy

    @staticmethod
    def _keep_mallet_clear_of_outer_corners(mallet_x, mallet_y, mallet_vx, mallet_vy):
        # 球槌和冰壶球心能到的四个角至少保持一个接触距离
        minimum_distance = MALLET_RADIUS + STONE_RADIUS
        for corner_x in (RINK_LEFT + STONE_RADIUS, RINK_RIGHT - STONE_RADIUS):
            for corner_y in (RINK_TOP + STONE_RADIUS, RINK_BOTTOM - STONE_RADIUS):
                contact = circle_post_contact(mallet_x, mallet_y, corner_x, corner_y, minimum_distance)
                if contact is None:
                    continue
                _distance, nx, ny = contact
                mallet_x = corner_x + nx * minimum_distance
                mallet_y = corner_y + ny * minimum_distance
                mallet_vx = mallet_vy = 0.0
        return mallet_x, mallet_y, mallet_vx, mallet_vy

    @staticmethod
    def _move_towards(x, y, target_x, target_y, max_speed, dt):
        dx = target_x - x
        dy = target_y - y
        distance = math.hypot(dx, dy)
        if distance <= 1e-6 or dt <= 0 or max_speed <= 0:
            return x, y, 0.0, 0.0
        travel = min(distance, max_speed * dt)
        if travel <= 1e-9:
            return x, y, 0.0, 0.0
        new_x = x + dx / distance * travel
        new_y = y + dy / distance * travel
        return new_x, new_y, (new_x - x) / dt, (new_y - y) / dt

    def _move_stone(self, dt, player_previous, ai_previous) -> bool:
        stone = self.stone
        stone_previous = (stone.x, stone.y)
        # Swept mallet collisions must run before this frame's velocity response.
        stone.advance_position(dt)
        stone.resolve_walls()
        stone.resolve_goal_posts()
        self._swept_collide_with_mallet(stone_previous, player_previous, self.player_x, self.player_y, self.player_vx * PLAYER_IMPACT_SPEED_SCALE, self.player_vy * PLAYER_IMPACT_SPEED_SCALE)
        self._collide_with_mallet(self.player_x, self.player_y, self.player_vx * PLAYER_IMPACT_SPEED_SCALE, self.player_vy * PLAYER_IMPACT_SPEED_SCALE)

        # 防守只改 AI 的移动目标，碰撞照常算
        self._swept_collide_with_mallet(stone_previous, ai_previous, self.ai_x, self.ai_y, self.ai_vx * AI_IMPACT_SPEED_SCALE, self.ai_vy * AI_IMPACT_SPEED_SCALE)
        self._collide_with_mallet(self.ai_x, self.ai_y, self.ai_vx * AI_IMPACT_SPEED_SCALE, self.ai_vy * AI_IMPACT_SPEED_SCALE)

        stone.resolve_walls()
        stone.resolve_goal_posts()
        if self._check_goal():
            return True
        stone.advance_velocity(dt)
        moving_speed = math.hypot(stone.vx, stone.vy)
        if stone.response_active:
            moving_speed = max(moving_speed, math.hypot(stone.target_vx, stone.target_vy))
        if self.awaiting_serve and moving_speed > STONE_STOP_SPEED:
            self.awaiting_serve = False
        return False

    def _swept_collide_with_mallet(self, stone_previous, mallet_previous, mallet_x, mallet_y, mallet_vx, mallet_vy) -> None:
        # 相对运动检测，防止高速时球槌和冰壶互相穿过
        stone = self.stone
        start_x = stone_previous[0] - mallet_previous[0]
        start_y = stone_previous[1] - mallet_previous[1]
        minimum_distance = STONE_RADIUS + MALLET_RADIUS
        minimum_distance_sq = minimum_distance * minimum_distance
        end_x = stone.x - mallet_x
        end_y = stone.y - mallet_y
        # 只处理帧内穿过但帧末没重叠的情况，接触态交给普通碰撞
        if start_x * start_x + start_y * start_y <= minimum_distance_sq or end_x * end_x + end_y * end_y <= minimum_distance_sq:
            return
        delta_x = (stone.x - stone_previous[0]) - (mallet_x - mallet_previous[0])
        delta_y = (stone.y - stone_previous[1]) - (mallet_y - mallet_previous[1])
        delta_length_sq = delta_x * delta_x + delta_y * delta_y
        if delta_length_sq <= COLLISION_EPSILON:
            return
        impact_time = clamp(-(start_x * delta_x + start_y * delta_y) / delta_length_sq, 0.0, 1.0)
        relative_x = start_x + delta_x * impact_time
        relative_y = start_y + delta_y * impact_time
        distance_sq = relative_x * relative_x + relative_y * relative_y
        if distance_sq >= minimum_distance * minimum_distance:
            return
        distance = math.sqrt(distance_sq)
        if distance <= COLLISION_EPSILON:
            nx, ny = self._fallback_mallet_contact_normal(stone.x, stone.y)
        else:
            nx, ny = relative_x / distance, relative_y / distance
        impact_mallet_x = mallet_previous[0] + (mallet_x - mallet_previous[0]) * impact_time
        impact_mallet_y = mallet_previous[1] + (mallet_y - mallet_previous[1]) * impact_time
        stone.x = impact_mallet_x + nx * (minimum_distance - 1e-6)
        stone.y = impact_mallet_y + ny * (minimum_distance - 1e-6)
        self._collide_with_mallet(impact_mallet_x, impact_mallet_y, mallet_vx, mallet_vy)

    def _check_goal(self) -> bool:
        scorer = goal_scorer(self.stone)
        if scorer is None:
            return False
        if scorer == "player":
            self.player_score += 1
            scorer_name = "玩家"
        else:
            self.ai_score += 1
            scorer_name = "电脑"
        self._update_score_text()
        next_server = "ai" if self.current_server == "player" else "player"
        self._reset_round(f"{scorer_name}得分！{self._serve_instruction(next_server)}", next_server)
        return True

    @staticmethod
    def _fallback_mallet_contact_normal(x, y):
        candidates = ((1.0, 0.0, RINK_RIGHT - STONE_RADIUS - x), (-1.0, 0.0, x - RINK_LEFT - STONE_RADIUS))
        if stone_inside_goal_mouth(x):
            if y <= RINK_CENTER_Y:
                candidates += ((0.0, 1.0, RINK_BOTTOM - STONE_RADIUS - y),)
            else:
                candidates += ((0.0, -1.0, y - RINK_TOP - STONE_RADIUS),)
        else:
            candidates += ((0.0, 1.0, RINK_BOTTOM - STONE_RADIUS - y), (0.0, -1.0, y - RINK_TOP - STONE_RADIUS))
        nx, ny, _ = max(candidates, key=lambda candidate: candidate[2])
        return nx, ny

    def _collide_with_mallet(self, mallet_x, mallet_y, mallet_vx, mallet_vy) -> None:
        stone = self.stone
        dx = stone.x - mallet_x
        dy = stone.y - mallet_y
        minimum_distance = STONE_RADIUS + MALLET_RADIUS
        distance_sq = dx * dx + dy * dy
        if distance_sq >= minimum_distance * minimum_distance:
            return
        collision_vx, collision_vy = stone.collision_velocity()
        if distance_sq <= COLLISION_EPSILON:
            relative_x = collision_vx - mallet_vx
            relative_y = collision_vy - mallet_vy
            relative_length = math.hypot(relative_x, relative_y)
            if relative_length > COLLISION_EPSILON:
                nx, ny = -relative_x / relative_length, -relative_y / relative_length
            else:
                nx, ny = self._fallback_mallet_contact_normal(stone.x, stone.y)
            distance = 0.0
        else:
            distance = math.sqrt(distance_sq)
            nx, ny = dx / distance, dy / distance
        overlap = minimum_distance - distance
        stone.x += nx * overlap
        stone.y += ny * overlap
        relative_normal_speed = (collision_vx - mallet_vx) * nx + (collision_vy - mallet_vy) * ny
        if relative_normal_speed < 0:
            impulse = (1.0 + MALLET_RESTITUTION) * relative_normal_speed
            impact_vx = collision_vx - impulse * nx
            impact_vy = collision_vy - impulse * ny
            if math.hypot(stone.vx, stone.vy) <= STONE_STOP_SPEED:
                stone.set_immediate_velocity(impact_vx, impact_vy)
            else:
                stone.set_target_velocity(impact_vx, impact_vy)

    def _update_score_text(self) -> None:
        score_text = f"{self.player_score} : {self.ai_score}"
        self.score_var.set(score_text)
        if hasattr(self, "score_label"):
            score_width = max(5, len(score_text))
            score_font_size = max(12, min(24, 24 - max(0, len(score_text) - 7)))
            self.score_label.configure(width=score_width, font=("Consolas", score_font_size, "bold"))

    def _render(self) -> None:
        self.prediction_render_counter += 1
        if self.prediction_render_counter >= 2:
            self.prediction_render_counter = 0
            self._render_stone_prediction()
        stone = self.stone
        glint_offset = MALLET_RADIUS * 0.27
        glint_radius = MALLET_RADIUS * 0.2
        self._position_circle(self.player_item, self.player_x, self.player_y, MALLET_RADIUS)
        self._position_circle(self.ai_item, self.ai_x, self.ai_y, MALLET_RADIUS)
        self._position_circle(self.stone_item, stone.x, stone.y, STONE_RADIUS)
        self._position_circle(self.player_glint, self.player_x - glint_offset, self.player_y - glint_offset, glint_radius)
        self._position_circle(self.ai_glint, self.ai_x - glint_offset, self.ai_y - glint_offset, glint_radius)
        if self.plc:
            # 反馈丢失时隐藏旧球槌，不能把最后一个采样位置伪装成实机当前位置。
            ai_state = "normal" if self.plc_feedback_ready else "hidden"
            self.canvas.itemconfigure(self.ai_item, state=ai_state)
            self.canvas.itemconfigure(self.ai_glint, state=ai_state)
            self.canvas.itemconfigure(self.plc_status_item, text=self.plc_warning or self.axis_status_text)
            self.canvas.itemconfigure(
                self.plc_debug_item,
                text=(f"目标({self.ai_target_x:.0f},{self.ai_target_y:.0f}) "
                      f"实际({self.ai_x:.0f},{self.ai_y:.0f})  "
                      f"{'运行中' if self.running else '目标已清除'}") if self.plc_feedback_ready else "反馈不可用",
            )
        if self.plc and self.plc_axis_alarm:
            self.status_text = self.plc_warning
        elif time.monotonic() < self.transient_status_until:
            self.status_text = self.transient_status
        elif self.plc and self.plc_warning:
            self.status_text = self.plc_warning
        elif self.running and self.awaiting_serve:
            self.status_text = self.round_message
        elif self.running:
            self.status_text = ""
        elif self.started:
            self.status_text = "已暂停"
        else:
            self.status_text = self._serve_instruction("player")
        if self.status_text != self.last_rendered_status:
            self.status_header_var.set(self.status_text)
            self.last_rendered_status = self.status_text

    def _render_stone_prediction(self) -> None:
        stone = self.stone
        current_velocity = (stone.vx, stone.vy, stone.target_vx, stone.target_vy)
        cached_vx, cached_vy, cached_target_vx, cached_target_vy = self.prediction_cache_velocity
        velocity_delta = math.hypot(stone.vx - cached_vx, stone.vy - cached_vy)
        target_delta = math.hypot(stone.target_vx - cached_target_vx, stone.target_vy - cached_target_vy)
        reference_speed = max(math.hypot(cached_vx, cached_vy), math.hypot(cached_target_vx, cached_target_vy), 1.0)
        cache_state_changed = stone.response_active != self.prediction_cache_response_active or velocity_delta > max(10.0, reference_speed * 0.25) or target_delta > max(10.0, reference_speed * 0.25)
        if self.prediction_cache_age >= PREDICTION_REFRESH_INTERVAL or cache_state_changed:
            self.prediction_cache = self._calculate_predicted_trajectory()
            self.prediction_cache_origin = (stone.x, stone.y)
            self.prediction_cache_velocity = current_velocity
            self.prediction_cache_response_active = stone.response_active
            self.prediction_cache_age = 0.0
        origin_x, origin_y = self.prediction_cache_origin
        target_points = [(point_x - origin_x, point_y - origin_y) for point_x, point_y in self.prediction_cache]
        if not target_points:
            self.prediction_display_points = []
        elif cache_state_changed or len(self.prediction_display_points) != len(target_points):
            self.prediction_display_points = target_points
        else:
            blend = PREDICTION_DISPLAY_SMOOTHING
            self.prediction_display_points = [(display_x + (target_x - display_x) * blend, display_y + (target_y - display_y) * blend) for (display_x, display_y), (target_x, target_y) in zip(self.prediction_display_points, target_points)]
        predicted_points = [(stone.x + point_x, stone.y + point_y) for point_x, point_y in self.prediction_display_points]
        path_points = [(stone.x, stone.y)]
        minimum_render_distance = 2.5
        for point_x, point_y in predicted_points:
            last_x, last_y = path_points[-1]
            if (point_x - last_x) ** 2 + (point_y - last_y) ** 2 >= minimum_render_distance ** 2:
                path_points.append((point_x, point_y))
        segment_count = len(path_points) - 1
        if segment_count == 0:
            if self.prediction_line_visible:
                self.canvas.itemconfigure(self.prediction_line_item, state="hidden")
                self.prediction_line_visible = False
            return
        coordinates = [coordinate * self.ui_scale for point in path_points for coordinate in point]
        self.canvas.coords(self.prediction_line_item, *coordinates)
        if not self.prediction_line_visible:
            self.canvas.itemconfigure(self.prediction_line_item, state="normal")
            self.prediction_line_visible = True

    def _calculate_predicted_trajectory(self):
        if self.awaiting_serve:
            return []
        obstacles = ((self.player_x, self.player_y), (self.ai_x, self.ai_y))
        traj = self.predictor.predict(self.stone, obstacles=obstacles)
        if len(traj) <= 1:
            return []
        return traj

    def _position_circle(self, item, x, y, radius) -> None:
        s = self.ui_scale
        self.canvas.coords(item, (x - radius) * s, (y - radius) * s, (x + radius) * s, (y + radius) * s)

    def _close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.plc:
            self.plc.clear_target()
        if self.game_loop_id is not None:
            try:
                self.root.after_cancel(self.game_loop_id)
            except tk.TclError:
                pass
            finally:
                self.game_loop_id = None
        if self.plc:
            self.status_header_var.set("正在撤使能并断开 PLC，请稍候…")
            self.root.update_idletasks()
            if not self.plc.stop():
                # 工作线程仍在等一次网络请求返回；不能提前退出进程，
                # 否则守护线程可能来不及撤销轴使能。
                self.root.after(100, self._finish_close)
                return
        self._destroy_window()

    def _finish_close(self) -> None:
        if self.plc and not self.plc.stop(timeout=0):
            self.root.after(100, self._finish_close)
            return
        self._destroy_window()

    def _destroy_window(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plc", metavar="IP", help=PLC_HELP)
    parser.add_argument("--plc-rate", type=float, default=30.0, help="直接启动本脚本的 PLC 通信频率（Hz，默认 %(default)g）")
    args = parser.parse_args()
    if args.plc and (not math.isfinite(args.plc_rate) or args.plc_rate <= 0.0):
        parser.error("--plc-rate 必须为有限正数")

    root = tk.Tk()
    gui_config.configure_responsive_layout(root)
    diagnostic_dir = os.getenv("GRADUATION_DIAGNOSTICS_DIR")
    with ExitStack() as recording:
        state_log = None
        if diagnostic_dir:
            folder = Path(diagnostic_dir)
            state_log = recording.enter_context(
                (folder / "sim-state.jsonl").open("w", encoding="utf-8", buffering=1)
            )
        game = AirHockeyGame(root, plc_ip=args.plc, plc_rate=args.plc_rate, diagnostics_log=state_log)
        gui_config.center_window(root)
        if diagnostic_dir and os.getenv("GRADUATION_DIAGNOSTICS_VIDEO") == "1":
            recording.enter_context(record_window(root, folder))
        if not diagnostic_dir:
            root.mainloop()
            return

        with close_on_interrupt(root, game._close):
            root.mainloop()


if __name__ == "__main__":
    main()
