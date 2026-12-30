"""实时视觉回合：相机 -> VisionRuntime -> RallyController -> PLCLink。

线程分工：
    主线程    Tk mainloop + 显示定时器（GUI 模式）/ 等待退出（headless 模式）
    处理线程  取最新帧 -> VisionRuntime 处理 -> 保存最新 VisionResult 与状态（不限速）
    编码线程  最新 VisionResult -> render 标注 -> 缩放 -> PPM（按预览帧率限速，仅 GUI 模式）
"""

import json
import threading
import time
import traceback
from collections import deque
from contextlib import ExitStack
from pathlib import Path

from ..camera import CameraConfig, CameraManager
from ..control import MotionLimits, PLCLink, PlcControlAdapter
from ..control.limits import TRAVEL_X_MAX, TRAVEL_X_MIN, TRAVEL_Y_MAX, TRAVEL_Y_MIN
from ..control.link import TARGET_MAX_AGE
from ..control.protocol import PLC_PROFILE
from ..recording import RuntimeRecorder
from .diagnostics import PreviewVideo, close_on_interrupt
from .perf import LatencySamples, build_perf_report, print_latency_report
from .preview import PreviewBrightness, VisionWindow, bgr_to_ppm, render_preview_frame
from .rally import READY_POSITION, RallyController, RallyState
from .renderer import format_status
from .vision_runtime import VisionRuntime

STATS_INTERVAL = 5.0        # 统计间隔


def submit_rally_target(result, adapter, plc, *, dry_run=False, arm_generation=None):
    """直接发布防守/击球意图，PLCLink 仍负责人工授权和实机互锁。"""
    rally = result.rally
    if (rally is None or rally.target is None or
            (rally.state in (RallyState.DEFENDING, RallyState.ATTACKING) and
             not rally.held_target and
             (not result.track_confirmed or result.ai_decision is None or result.curling_state is None))):
        if plc is not None:
            plc.clear_target()
        return None
    try:
        bounds = getattr(plc, "reachable_bounds", None) if plc is not None else None
        effective_adapter = adapter
        if bounds is not None and not (
            adapter.x_min >= bounds[0]
            and adapter.x_max <= bounds[1]
            and adapter.y_min >= bounds[2]
            and adapter.y_max <= bounds[3]
        ):
            effective_adapter = PlcControlAdapter(
                (max(adapter.x_min, bounds[0]), min(adapter.x_max, bounds[1]),
                 max(adapter.y_min, bounds[2]), min(adapter.y_max, bounds[3]))
            )
        request = effective_adapter.build_target(*rally.target, result.frame.timestamp)
    except ValueError:
        if plc is not None:
            plc.clear_target()
        raise
    if plc is not None:
        if dry_run:
            plc.clear_target()
        elif not plc.set_target(request.target_x, request.target_y, request.timestamp,
                                arm_generation=arm_generation):
            plc.clear_target()
            return None
    return request


def start_plc(args, runtime, rally):
    """按命令行参数配置并启动 PLCLink，打印行程包络。"""
    limits = MotionLimits(margin_mm=args.motion_margin_mm)
    print(f"[PLC] 命令余量 {limits.margin_mm:.0f}mm → "
          f"X {limits.command_x_min:.0f}..{limits.command_x_max:.0f} "
          f"Y {limits.command_y_min:.0f}..{limits.command_y_max:.0f}"
          f"（机械行程 {TRAVEL_X_MIN:.0f}..{TRAVEL_X_MAX:.0f} / "
          f"{TRAVEL_Y_MIN:.0f}..{TRAVEL_Y_MAX:.0f}，两端为限位开关）")
    plc = PLCLink(args.plc, period=1.0 / args.plc_rate, limits=limits)
    # 把轴的实际可达范围交给 AI，免得它瞄轴到不了的边角
    runtime.ai.recovery_bounds = plc.reachable_bounds
    # 回收按相同命令范围判断能否接触；不可达时清目标，不能直穿冰壶回位。
    rally.reachable_bounds = plc.reachable_bounds
    print(f"[PLC] 预期协议 {PLC_PROFILE}，双单轴绝对定位或直线插补，运动参数由 PLC 决定")
    if args.dry_run:
        print("[PLC] 预演仍写心跳，退出时尝试撤销轴使能")
    else:
        print("[PLC] 请核对运动模式。项目22 预期 MC_Home Mode=3，回零可能移动轴")
    print("[PLC] 行程保护：命令夹在机械行程内缩余量之内；越界由硬件限位开关负责")
    plc.start()
    return plc


def plc_status_text(plc, feedback, now, *, dry_run=False):
    """状态栏的 PLC 部分；返回 (文字, (armed, safe))。"""
    safe = (feedback is not None and PLCLink._motion_safe(feedback)
            and 0 <= now - feedback.stamp <= TARGET_MAX_AGE
            and plc.connected)
    armed = plc.armed
    text = f" | PLC armed={armed} safe={safe}"
    if (not plc.connected or feedback is None or not feedback.valid
            or now - feedback.stamp > TARGET_MAX_AGE):
        text += " | PLC 未连接/反馈失效：禁止运动"
    elif feedback.comm_lost_latch:
        text += " | PLC 通信丢失锁存：请现场检查并复位"
    elif feedback.kinematics_error or feedback.axis_fault or feedback.group_stop:
        # 三个来源的错误码全部打出来：轴自己的码、运动指令的码、ErrorDetail.Number
        which = ("X" if feedback.x_err else "") + ("Y" if feedback.y_err else "")
        parts = [f"轴故障位={which or '无'}", feedback.fault_detail()]
        if feedback.group_stop:
            parts.append("停止位=1")
        text += " | PLC " + " / ".join(parts) + "：禁止运动"
    elif not feedback.axes_ready or not feedback.plc_echo_ok or feedback.comm_lost:
        reasons = []
        if feedback.comm_lost:
            reasons.append("通信丢失")
        if not feedback.plc_echo_ok:
            reasons.append("心跳回声超时")
        if not feedback.axes_ready:
            reasons.append("轴未就绪")
        text += f" | PLC {' / '.join(reasons)}：禁止运动"
    elif dry_run:
        text += " | PLC 联机预演，写心跳，不下发目标"
    elif feedback.motion_mode not in ("single", "linear"):
        text += " | PLC 模式未选、冲突或未知，请核对模式。程序仍可能下发目标"
    elif not armed:
        text += " | PLC 未授权，需人工使能"
    else:
        text += f" | PLC 实际位置 ({feedback.x:.0f},{feedback.y:.0f})"
    return text, (armed, safe)


def run_vision(args):
    LiveSession(args).run()


class LiveSession:
    """一次实时运行：构造时打开相机 / 记录器 / PLC，run() 启动线程直到退出并收尾。"""

    def __init__(self, args):
        self.args = args
        self.headless = args.headless
        self.window = None
        self.preview_lock = None
        self.shared = None
        self.samples = LatencySamples() if self.headless or args.perf_json else None
        self.failure = None
        self.recorder = None
        self.preview_video = None
        self.plc = None

        self.stop = threading.Event()
        self.skipped_frames = 0
        # 延迟排查：帧读出（frame.timestamp）到目标交给 PLC 线程的耗时（ms）
        self.decision_ages = deque(maxlen=4096)
        self.gst_pts_count = 0

        self.table_calibration_file = None if args.disable_homography else args.table_calibration
        if self.table_calibration_file is not None and not Path(self.table_calibration_file).is_file():
            raise SystemExit(
                f"缺少球台标定文件: {self.table_calibration_file}。先运行 "
                "python3 air_hockey/tools/calibrate_table.py 完成实台标定；"
                "仅调试线性映射时使用 --disable-homography。"
            )
        self.runtime = VisionRuntime(
            table_roi=tuple(args.roi),
            lower=tuple(args.lower),
            upper=tuple(args.upper),
            calibration_file=args.calibration,
            table_calibration_file=self.table_calibration_file,
            disable_undistort=args.disable_undistort,
            # 球槌速度估计，用来做"提前量"（补偿轴的反应延迟）；0 或负数 = 直接瞄冰壶当前位置
            mallet_speed=args.mallet_speed if args.mallet_speed > 0 else None,
            profile=self.samples is not None,
        )

        if not self.headless:
            self.window = VisionWindow(dry_run=args.dry_run)
            self.preview_lock = threading.Lock()
            self.shared = {
                "result": None,
                "result_seq": -1,
                "ppm": None,
                "ppm_seq": 0,
                "plc": None,
                "fatal": None,
            }

        self.camera = CameraManager(CameraConfig(device=args.camera_device, backend=args.camera_backend))
        try:
            self.camera.start()
            if args.record:
                self.recorder = RuntimeRecorder(
                    args.record,
                    source="runtime",
                    meta={"mode": "headless" if self.headless else "display", "control": "direct_play",
                          "plc_mode": "dry_run" if args.dry_run else "live" if args.plc else "no_plc"},
                    async_write=True,
                )
        except Exception as exc:
            try:
                self.camera.stop()
            finally:
                if self.window is not None:
                    self.window.close()
            raise SystemExit(f"实时运行启动失败：{exc}") from exc

        self.plc_adapter = PlcControlAdapter()
        self.rally = RallyController()
        self._plc_armed = False
        self._plc_arm_generation = None
        if args.plc:
            self.plc = start_plc(args, self.runtime, self.rally)
            self.plc_adapter = PlcControlAdapter(self.plc.reachable_bounds)
            if self.window is not None and not args.dry_run:
                self.window.attach_plc(self.plc)
            print(f"PLC 通信线程已启动，地址 {args.plc}，目标频率 {1 / self.plc.period:g} Hz")

        if not args.no_delay_compensation and args.mallet_speed > 0:
            self.runtime.delivery_seconds = self.plc.latency.delivery_seconds if self.plc else lambda: 0.0
            self.runtime.extra_delay = args.extra_delay_ms / 1000.0
        self._print_banner()

    def _print_banner(self):
        args = self.args
        mode_label = "headless 性能测试" if self.headless else "实时视觉演示"
        print(f"{mode_label}开始{'，Ctrl+C 退出' if self.headless else '，Q / ESC 或关闭窗口退出'}")
        if self.camera.info is not None:
            info = self.camera.info
            print(
                f"{info.backend}: {info.device} | 协商 {info.width}x{info.height} "
                f"@ {info.negotiated_fps:g} FPS ({info.source_format} -> {info.output_format}); "
                "实际采集速度以帧计数为准"
            )
        print("视觉管线：每帧对最新帧做检测")
        print(f"Direct play: READY={READY_POSITION}; 检测到就防守/击球，不等二次确认；"
              f"{'DRY-RUN 不下发运动目标' if args.dry_run else '连接 PLC 后需人工使能'}")
        print("机器半场主动击球/回收，真人半场准备防守；无 PLC 时球槌为 software fallback。")
        print("视觉校正:")
        print(f"  camera calibration: {args.calibration}")
        print(f"  undistort: {'OFF' if args.disable_undistort else 'ON'}")
        print(f"  table mapping: {'linear ROI' if args.disable_homography else 'Homography'}")
        print(f"  table calibration: {self.table_calibration_file if self.table_calibration_file is not None else 'None (linear ROI)'}")
        if self.recorder is not None:
            print(f"运行数据记录: {args.record}")

    def run(self):
        processing_thread = threading.Thread(target=self._processing_loop, name="processing", daemon=True)
        processing_thread.start()

        with ExitStack() as recording:
            try:
                if self.headless:
                    self.stop.wait(self.args.benchmark_seconds or None)
                else:
                    folder = getattr(self.args, "diagnostics_dir", None)
                    if folder is not None:
                        recording.enter_context(close_on_interrupt(self.window.root, self.window.root.quit))
                        if self.args.diagnostics_video:
                            self.preview_video = recording.enter_context(PreviewVideo(folder))
                    threading.Thread(target=self._encoding_loop, name="encoder", daemon=True).start()
                    self.window.start(self.preview_lock, self.shared, preview_fps=self.args.preview_fps)
                    self.window.root.mainloop()
            except KeyboardInterrupt:
                pass
            finally:
                self.stop.set()
                self._shutdown(processing_thread)

        if self.failure is not None:
            raise SystemExit(f"实时处理失败：{self.failure}") from self.failure

    # ------------------------------------------------------------------
    # 处理线程
    # ------------------------------------------------------------------
    def _processing_loop(self):
        """处理线程：取最新帧 -> VisionRuntime 处理 -> 保存最新 VisionResult 与状态。"""
        last_sequence = -1
        self._last_gate = None
        self._stats_timer = time.perf_counter()

        window = self.window
        window_closed = (lambda: window.closed) if window is not None else (lambda: False)

        try:
            while not self.stop.is_set() and not window_closed():
                frame = self.camera.wait_next_frame(last_sequence)
                if self.stop.is_set() or window_closed():
                    break
                if frame is None:
                    if self.camera.error is not None:
                        raise RuntimeError(f"摄像头采集已停止：{self.camera.error}") from self.camera.error
                    continue
                self.skipped_frames += max(0, frame.sequence - (last_sequence if last_sequence >= 0 else 0) - 1)
                last_sequence = frame.sequence
                self._handle_frame(frame)
        except Exception as exc:
            self.failure = exc
            traceback.print_exc()
            if self.preview_lock is not None and self.shared is not None:
                with self.preview_lock:
                    self.shared["fatal"] = f"处理线程异常退出：{exc!r}"
        finally:
            self.stop.set()

    def _note_plc_arming(self, plc):
        """撤权/回零/复位/故障/断线重连都会让授权代号变化。

        撤权期间视觉仍在逐帧写回保持目标与接触时间；重新授权这一帧必须先把这些记忆清掉，
        再从本帧的有效观测重新开始，否则会把停机期间攒下的决策带进新回合。
        只看 armed 布尔值还会漏掉两帧之间撤权再复权的跳变，所以同时比对授权代号。
        """
        armed_now = plc is not None and plc.armed
        generation = None if plc is None else plc.arm_generation
        if ((self._plc_armed and not armed_now)
                or (self._plc_arm_generation is not None and generation != self._plc_arm_generation)):
            self.rally.reset()
            self.runtime._reset_ai_memory()
        self._plc_armed = armed_now
        self._plc_arm_generation = generation
        return armed_now

    def _handle_frame(self, frame):
        plc, samples, runtime = self.plc, self.samples, self.runtime

        feedback = plc.feedback if plc is not None else None
        if plc is not None:
            for message in plc.drain_messages():
                print(f"[PLC] {message}")
        self._plc_armed = self._note_plc_arming(plc)
        # 捕获与本次记忆重置对应的代号，计算完成后不得换成最新代号。
        decision_generation = self._plc_arm_generation
        runtime.set_ai_feedback(feedback)
        process_start = time.perf_counter() if samples is not None else 0.0
        result = runtime.process_frame(frame)
        vision_ms = (time.perf_counter() - process_start) * 1000.0 if samples is not None else 0.0
        if samples is not None and frame.gst_pts_ns is not None:
            self.gst_pts_count += 1

        # PLC 只接收 AI 半场目标；轴反馈在本帧 AI 计算前更新。
        decision = result.ai_decision
        result.rally = self.rally.update(result, now=time.perf_counter(), feedback=feedback,
                                         mallet_position=runtime.ai_current_pos)
        plc_prepare_start = time.perf_counter() if samples is not None else 0.0
        plc_request = submit_rally_target(result, self.plc_adapter, plc, dry_run=self.args.dry_run,
                                          arm_generation=decision_generation)
        if plc_request is not None:
            self.decision_ages.append((time.perf_counter() - frame.timestamp) * 1000.0)
        if samples is not None:
            plc_prepare_submit_ms = (time.perf_counter() - plc_prepare_start) * 1000.0
            items = [
                ("capture_read_ms", frame.capture_read_ms),
                ("color_convert_ms", frame.color_convert_ms),
                ("post_read_wait_ms", max(0.0, (process_start - frame.timestamp) * 1000.0)),
                ("vision_ms", vision_ms),
                ("detect_ms", runtime.last_detect_ms),
                ("prediction_ms", runtime.last_predict_ms),
                ("ai_ms", runtime.last_ai_ms),
                ("plc_prepare_submit_ms", plc_prepare_submit_ms),
            ]
            if result.ai_decision is not None:
                items.append(("control_delay_ms", runtime.last_control_delay * 1000.0))
            samples.add_many(items)
        if self.recorder is not None:
            self.recorder.record(result, ai_decision=decision, plc_request=plc_request,
                                 plc_state=None if plc is None else plc.motion_snapshot())

        now = time.perf_counter()
        plc_gate = plc_text = None
        if plc is not None:
            plc_text, plc_gate = plc_status_text(plc, feedback, now, dry_run=self.args.dry_run)
        track = result.track
        track_key = None if track is None else (track.track_id, result.track_confirmed)
        gate = result.rally.state, result.rally.reason, track_key, plc_gate
        gate_changed = gate != getattr(self, "_last_gate", None)
        stats_interval = 1.0 if self.headless else STATS_INTERVAL
        stats_due = now - self._stats_timer >= stats_interval

        status_text = None
        if gate_changed or stats_due:
            status_text = format_status(
                result,
                runtime.camera_geometry.enabled and runtime.camera_geometry.camera_matrix is not None,
            )
            if self.args.dry_run:
                status_text += " | DRY-RUN: motion blocked"
            if plc_text is not None:
                status_text += plc_text
        if gate_changed:
            self._log_gate_change(result, frame, feedback, status_text, plc_gate)
        if not self.headless:
            with self.preview_lock:
                self.shared["result"] = result
                self.shared["result_seq"] = result.frame.sequence
                self.shared["plc"] = None if plc is None else (plc_text, plc_gate)

        if stats_due:
            self._stats_timer = now
            self._print_stats(result, status_text)

    def _log_gate_change(self, result, frame, feedback, status_text, plc_gate):
        """回合状态 / 追踪 / PLC 门控任一变化时打印一行 [rally]。"""
        track = result.track
        # 只看身份与确认状态：漏检宽限期内 ACTIVE↔LOST 逐帧闪烁不该刷屏并阻塞视觉线程
        track_key = None if track is None else (track.track_id, result.track_confirmed)
        gate = result.rally.state, result.rally.reason, track_key, plc_gate
        if gate == self._last_gate:
            return
        track_text = "none" if track is None else f"{track.track_id}/{track.state.value}"
        position = None if result.curling_state is None else tuple(round(v, 1) for v in result.curling_state.position)
        prefix = "; ".join(result.rally.transitions) or "gate changed"
        print(f"[rally] {prefix} | {status_text} | track={track_text} "
              f"hard_hit={result.detection is not None} puck={position} "
              f"frame_age_ms={(time.perf_counter() - frame.timestamp) * 1000:.1f} "
              f"plc_busy={None if feedback is None else feedback.busy}")
        self._last_gate = gate

    def _print_stats(self, result, status_text):
        runtime, plc = self.runtime, self.plc
        if self.recorder is not None and self.recorder.dropped_frame_count:
            status_text += f" | 录制队列满导致累计缺帧 {self.recorder.dropped_frame_count}"
        print(f"[rally] {status_text}")
        capture = self.camera.get_stats()
        track_state = result.track.state.value if result.track else "none"
        if self.headless:
            stage = self.samples.snapshot() if self.samples is not None else {}
            timing = " | ".join(
                f"{name} p50/p95 {stage[name]['p50']:.2f}/{stage[name]['p95']:.2f} ms"
                for name in ("capture_read_ms", "vision_ms", "prediction_ms", "post_read_wait_ms")
                if name in stage
            )
            print(
                f"[perf] FPS {result.fps:.1f} | 处理 {runtime.frame_ms:.1f} ms "
                f"| 检测 {runtime.detect_ms:.1f} ms | 采集 {capture.current_fps:.1f} FPS "
                f"| Tracker {track_state} | {timing}"
            )
        else:
            plc_line = f" | [plc] {plc.diagnostics()}" if plc is not None else ""
            print(
                f"[stats] 处理 {result.fps:.1f} FPS | 单帧 {runtime.frame_ms:.1f} ms "
                f"(检测 {runtime.detect_ms:.1f} ms) | 采集 {capture.current_fps:.1f} FPS"
                f"{plc_line}"
            )
        if capture.current_fps and capture.current_fps < 30.0:
            print(f"[stats] [!] 相机采集只有 {capture.current_fps:.1f} FPS：目标每 "
                  f"{1000.0 / capture.current_fps:.0f} ms 才更新一次，反应必然慢。"
                  "检查相机是否协商到 MJPEG（启动行会打印协商格式）")
        print_latency_report(self.decision_ages, plc)

    # ------------------------------------------------------------------
    # 编码线程（仅 GUI 模式）
    # ------------------------------------------------------------------
    def _encoding_loop(self):
        """预览转换线程：最新 VisionResult -> render 标注 -> 缩放 -> PPM（按预览帧率限速）。"""
        seen = -1
        brightness = PreviewBrightness()
        try:
            while not self.stop.wait(1.0 / self.args.preview_fps):
                with self.preview_lock:
                    result = self.shared["result"]
                    seq = self.shared["result_seq"]
                if result is None or seq == seen:
                    continue
                seen = seq

                encode_start = time.perf_counter() if self.samples is not None else 0.0
                frame_bgr = render_preview_frame(
                    result, self.runtime.table_roi, self.runtime.camera_geometry,
                    brightness.gain(result.frame.image),
                )
                ppm_data = bgr_to_ppm(frame_bgr)
                if self.preview_video is not None:
                    self.preview_video.offer(frame_bgr, result.frame.timestamp)
                if self.samples is not None:
                    self.samples.add("preview_encode_ms", (time.perf_counter() - encode_start) * 1000.0)
                with self.preview_lock:
                    self.shared["ppm"] = ppm_data
                    self.shared["ppm_seq"] += 1
        except Exception as exc:
            self.failure = exc
            traceback.print_exc()
            with self.preview_lock:
                self.shared["fatal"] = f"预览线程异常退出：{exc!r}"
            self.stop.set()

    # ------------------------------------------------------------------
    # 收尾
    # ------------------------------------------------------------------
    def _shutdown(self, processing_thread):
        plc = self.plc
        if plc is not None:
            plc.clear_target()
            if not plc.stop():
                print("[PLC] 仍在等待通信线程撤销使能；请留意实机，必要时使用硬件急停")
                while not plc.stop(timeout=1.0):
                    pass
            for message in plc.drain_messages():
                print(f"[PLC] {message}")
        try:
            self.camera.stop()
        except RuntimeError as exc:
            self.failure = self.failure or exc
        processing_thread.join()
        if self.recorder is not None:
            dropped = self.recorder.dropped_frame_count
            try:
                recorded_path = self.recorder.close()
            except Exception as exc:
                self.failure = self.failure or exc
                print(f"[record] 关闭失败：{exc} | 录制队列满导致累计缺帧 {dropped}")
            else:
                if recorded_path is not None:
                    print(f"运行数据已记录 {self.recorder.frame_count} 帧，"
                          f"录制队列满导致累计缺帧 {dropped} -> {recorded_path}")
        if self.samples is not None:
            capture = self.camera.get_stats()
            print(f"[perf] 采集 {capture.frame_count} 帧 | 处理 {self.runtime.frame_index} 帧 | 跳过 {self.skipped_frames} 帧")
            if self.args.perf_json:
                report = build_perf_report(self.camera, self.runtime, self.samples,
                                           self.skipped_frames, self.gst_pts_count)
                output = Path(self.args.perf_json)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"性能报告已写入: {output}")
        if self.window is not None:
            self.window.close()
