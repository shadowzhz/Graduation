"""按运行归档日志、性能数据和项目窗口录像。"""

from collections import Counter, deque
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
import json
from pathlib import Path
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from tkinter import TclError
import traceback

import cv2
import numpy as np


def _clock():
    return {
        "wall_time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "perf_counter": time.perf_counter(),
    }


def _write_json(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


class _LoggedStream:
    def __init__(self, terminal, log, lock):
        self.terminal = terminal
        self.log = log
        self.lock = lock

    def write(self, text):
        written = self.terminal.write(text)
        if text.strip():
            with self.lock:
                if self.log is None:
                    return written
                try:
                    for line in text.splitlines():
                        self.log.write(f"{time.perf_counter():.6f} {line}\n")
                except OSError as exc:
                    self.terminal.write(f"[diag] 日志写入失败：{exc}\n")
                    self.log = None
        return written

    def __getattr__(self, name):
        return getattr(self.terminal, name)


def _summarize(folder, perf_path, start, exit_code):
    events = deque(maxlen=20)
    axis_codes = Counter()
    limit_codes = Counter()
    revoked = 0
    with (folder / "terminal.log").open(encoding="utf-8") as log:
        for line in log:
            if "运动撤销快照" in line:
                revoked += 1
            for axis, raw_code in re.findall(r"\b([XY])=16#([0-9A-Fa-f]{4})\b", line):
                code = raw_code.upper()
                if code == "0000":
                    continue
                key = f"{axis} 16#{code}"
                axis_codes[key] += 1
                # 16#8001 是 MC 指令的通用 TO 报警封装码，不代表限位故障
                if code in ("8002", "8003", "8004"):
                    limit_codes[key] += 1
            if "[PLC]" in line or "Traceback" in line or "[diag]" in line:
                events.append(line.rstrip())
    result = {
        "exit_code": exit_code,
        "duration_seconds": round(time.perf_counter() - start["perf_counter"], 3),
        "motion_revocations": revoked,
        "axis_error_codes": dict(axis_codes),
        "limit_error_codes": dict(limit_codes),
        "recent_events": list(events),
    }
    if perf_path is not None and perf_path.is_file():
        report = json.loads(perf_path.read_text(encoding="utf-8"))
        capture = report["capture"]
        elapsed = capture["elapsed"]
        skipped = report["skipped_sequence_frames"]
        result["vision"] = {
            "capture_fps": capture["average_fps"],
            "processed_fps": report["processed_frames"] / elapsed if elapsed > 0 else None,
            "skipped_frames": skipped,
            "skipped_fraction": skipped / capture["frame_count"] if capture["frame_count"] else None,
            "vision_p95_ms": (report["stages_ms"].get("vision_ms") or {}).get("p95"),
        }
    _write_json(folder / "summary.json", result)


MAX_DIAGNOSTIC_RUNS = 20
_AUTO_RUN_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{6}_(sim|vision)_.+$")


def _prune_diagnostics(parent, max_runs=MAX_DIAGNOSTIC_RUNS):
    """仅轮转自动创建的诊断目录，保留手工命名的排查目录与 README。"""
    if max_runs < 1:
        return
    candidates = sorted(
        path for path in parent.iterdir()
        if path.is_dir() and _AUTO_RUN_DIR_RE.match(path.name)
    )
    overflow = len(candidates) - (max_runs - 1)
    for stale in candidates[:max(0, overflow)]:
        try:
            shutil.rmtree(stale)
        except OSError as exc:
            print(f"[diag] 无法清理旧诊断目录 {stale.name}：{exc}", file=sys.stderr)


@contextmanager
def record_run(args, project_root, max_runs=MAX_DIAGNOSTIC_RUNS):
    parent = project_root / "runs" / "diagnostics"
    parent.mkdir(parents=True, exist_ok=True)
    _prune_diagnostics(parent, max_runs=max_runs)
    mode = "sim" if args.sim else "vision"
    folder = Path(tempfile.mkdtemp(
        prefix=f"{datetime.now():%Y-%m-%d_%H%M%S}_{mode}_", dir=str(parent)
    ))
    args.diagnostics_dir = folder
    perf_path = None
    if not args.sim:
        if args.record is None and getattr(args, "diagnostics_record", False):
            args.record = str(folder / "vision.json")
        if args.perf_json is None:
            args.perf_json = str(folder / "perf.json")
        perf_path = Path(args.perf_json).resolve()

    start = _clock()
    _write_json(folder / "session.json", {
        "start": start, "mode": mode, "headless": args.headless,
        "plc_requested": bool(args.plc), "dry_run": args.dry_run,
        "camera_device": args.camera_device, "options": {**vars(args), "diagnostics_dir": str(folder)},
    })
    exit_code = 0
    with (folder / "terminal.log").open("w", encoding="utf-8", buffering=1) as log:
        lock = threading.Lock()
        with redirect_stdout(_LoggedStream(sys.stdout, log, lock)), redirect_stderr(
            _LoggedStream(sys.stderr, log, lock)
        ):
            print(f"[diag] 本次记录：{folder}", flush=True)
            try:
                yield
            except SystemExit as exc:
                exit_code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
                if exc.code is not None and not isinstance(exc.code, int):
                    print(f"[diag] {exc.code}", file=log)
                raise
            except BaseException:
                exit_code = 1
                traceback.print_exc(file=log)
                raise
            finally:
                try:
                    _summarize(folder, perf_path, start, exit_code)
                except (OSError, ValueError, KeyError) as exc:
                    print(f"[diag] 无法生成本次汇总：{exc}", file=sys.stderr)


class PreviewVideo:
    """从已渲染的相机预览取样，编码慢时让出实时线程。"""

    fps = 8

    def __init__(self, folder):
        self.folder = folder
        self.pending = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.last_scheduled = None
        self.thread = threading.Thread(target=self._write, name="diagnostic-video", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def offer(self, frame_bgr, timestamp):
        """直接接收渲染后的 BGR ndarray，避免经过 PPM 编解码和 RGB/BGR 来回转换。"""
        if self.stop.is_set() or (
            self.last_scheduled is not None and timestamp - self.last_scheduled < 1 / self.fps
        ):
            return
        try:
            self.pending.put_nowait((frame_bgr, timestamp))
        except queue.Full:
            return
        self.last_scheduled = timestamp

    def _write(self):
        video = None
        try:
            with (self.folder / "preview-timestamps.jsonl").open("w", encoding="utf-8", buffering=1) as stamps:
                index = 0
                while not self.stop.is_set() or not self.pending.empty():
                    try:
                        frame_bgr, timestamp = self.pending.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    height, width = frame_bgr.shape[:2]
                    if video is None:
                        video = cv2.VideoWriter(
                            str(self.folder / "preview.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                            self.fps, (width, height),
                        )
                        if not video.isOpened():
                            raise OSError("无法创建 preview.avi")
                    video.write(frame_bgr)
                    stamps.write(json.dumps({"index": index, "timestamp": timestamp}) + "\n")
                    index += 1
        except (OSError, ValueError, cv2.error) as exc:
            print(f"[diag] 相机预览录像失败：{exc}", flush=True)
            self.stop.set()
        finally:
            if video is not None:
                video.release()

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.stop.set()
        self.thread.join(timeout=2.0)
        if self.thread.is_alive():
            print("[diag] 相机预览录像仍在收尾", flush=True)


def _start_window_capture(root, folder, gst):
    # XGetImage 只能读取落在显示器内的像素。现场小屏可能只容得下窗口的一部分。
    x, y = root.winfo_rootx(), root.winfo_rooty()
    left, top = max(0, 4 - x), max(0, 4 - y)
    right = min(root.winfo_width(), root.winfo_screenwidth() - x - 8) - 1
    bottom = min(root.winfo_height(), root.winfo_screenheight() - y - 8) - 1
    width, height = right - left + 1, bottom - top + 1
    if width < 2 or height < 2:
        print("[diag] 项目窗口当前不在显示器范围内", flush=True)
        return None
    scale = min(1.0, 800 / width)
    width = max(2, int(width * scale) // 2 * 2)
    height = max(2, int(height * scale) // 2 * 2)
    output = folder / "screen.mkv"
    command = [
        gst, "-q", "-e", "ximagesrc", f"xid={root.winfo_id()}", "use-damage=false",
        "show-pointer=false", f"startx={left}", f"starty={top}", f"endx={right}",
        f"endy={bottom}", "!", "video/x-raw,framerate=8/1", "!",
        "queue", "max-size-buffers=2", "leaky=downstream", "!",
        "videoscale", "!", "videoconvert", "!",
        f"video/x-raw,format=I420,width={width},height={height}", "!",
        "x264enc", "speed-preset=ultrafast", "tune=zerolatency", "bitrate=900",
        "key-int-max=8", "!", "matroskamux", "streamable=true", "!",
        "filesink", f"location={output}",
    ]
    capture_log = None
    try:
        capture_log = (folder / "screen.log").open("wb")
        _write_json(folder / "screen-start.json", {
            **_clock(), "window_crop": [left, top, right, bottom],
        })
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=capture_log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as exc:
        if capture_log is not None:
            capture_log.close()
        print(f"[diag] 窗口录像启动失败：{exc}", flush=True)
        return None
    return process, capture_log, output


@contextmanager
def close_on_interrupt(root, close):
    """Tk 在回调期间收到 Ctrl+C 时，仍从正常的窗口退出流程收尾。"""
    def request_close(*_):
        try:
            root.after_idle(close)
        except TclError:
            pass

    previous = signal.signal(signal.SIGINT, request_close)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


@contextmanager
def record_window(root, folder):
    """通过窗口 ID 录制项目窗口，退出时让 GStreamer 收尾录像。"""
    if folder is None:
        yield
        return
    gst = shutil.which("gst-launch-1.0")
    if gst is None or root.tk.call("tk", "windowingsystem") != "x11":
        print("[diag] 窗口录像需要 X11 和 GStreamer", flush=True)
        yield
        return

    capture = None

    def start():
        nonlocal capture
        capture = _start_window_capture(root, folder, gst)

    # 等待窗口管理器完成首次定位，避免按布局过程中的坐标取屏。
    timer = root.after(300, start)
    try:
        yield
    finally:
        if capture is None:
            try:
                root.after_cancel(timer)
            except TclError:
                pass
        else:
            process, capture_log, output = capture
            try:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    try:
                        process.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if not output.is_file() or output.stat().st_size == 0:
                    print(f"[diag] 没有录到窗口画面，详情见 {capture_log.name}", flush=True)
            finally:
                capture_log.close()
