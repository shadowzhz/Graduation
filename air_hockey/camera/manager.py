"""Latest-frame camera capture with observable startup and runtime failures."""

import glob
import os
import threading
import time

from .buffer import FrameBuffer
from .gst_backend import GStreamerBackend
from .opencv_backend import OpenCVCameraBackend
from .stats import FPSStats
from .types import CameraConfig, Frame, resolve_backend


class CameraManager:
    def __init__(self, config=None) -> None:
        self.config = config if config is not None else CameraConfig()
        self.frame_buffer = FrameBuffer()
        self._stats = FPSStats(self.config.requested_fps)
        self._backend = None
        self._info = None
        self._error = None
        self._thread = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.RLock()
        # Serializes start/stop across the entire join and device-selection phase.
        self._lifecycle_lock = threading.RLock()
        self._running = False

    @property
    def info(self):
        with self._lock:
            return self._info

    @property
    def error(self):
        with self._lock:
            return self._error

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def _resolve_backend_name(self) -> str:
        return resolve_backend(self.config.backend)

    def _create_backend(self, backend_name: str):
        if backend_name == "gstreamer":
            return GStreamerBackend(self.config)
        return OpenCVCameraBackend(self.config)

    def _devices(self, backend_name=None):
        if self.config.device is not None and str(self.config.device).strip() != "":
            return [self.config.device]
        resolved = self._resolve_backend_name() if backend_name is None else backend_name
        if resolved == "gstreamer":
            devices = glob.glob("/dev/video*")
            return sorted(
                (device for device in devices if device.rsplit("video", 1)[-1].isdigit()),
                key=lambda device: int(device.rsplit("video", 1)[-1]),
            )
        if os.name == "nt":
            return [0, 1, 2, 3, 4]
        devices = glob.glob("/dev/video*")
        if devices:
            return sorted(
                (device for device in devices if device.rsplit("video", 1)[-1].isdigit()),
                key=lambda device: int(device.rsplit("video", 1)[-1]),
            )
        return [0, 1, 2, 3, 4]

    def _stop_locked(self):
        with self._lock:
            self._stop.set()
            thread, backend = self._thread, self._backend
            self._running = False
        try:
            if thread is not None:
                if thread is not threading.current_thread():
                    thread.join(2.0)
                if thread.is_alive():
                    raise RuntimeError("摄像头采集线程未停止，不能重新打开设备")
            elif backend is not None:
                backend.release()
            with self._lock:
                self._thread = None
                self._backend = None
        finally:
            self.frame_buffer.clear()

    def start(self, timeout: float = 2.0) -> None:
        with self._lifecycle_lock:
            with self._lock:
                if self._running:
                    return
            if self._thread is not None or self._backend is not None:
                self._stop_locked()
            self.frame_buffer.clear()
            self._stats.reset()
            with self._lock:
                self._info = None
                self._error = None

            errors = []
            backend_name = self._resolve_backend_name()
            devices = self._devices(backend_name)
            for device in devices:
                backend = self._create_backend(backend_name)
                try:
                    backend.open(device)
                except Exception as exc:
                    errors.append(f"{device}: {exc}")
                    try:
                        backend.release()
                    except Exception as release_exc:
                        errors.append(f"{device} 清理失败: {release_exc}")
                    continue

                with self._lock:
                    self._stop.clear()
                    self._ready.clear()
                    self._error = None
                    self._backend = backend
                    self._running = True
                    self._thread = threading.Thread(
                        target=self.capture_loop, name="camera-capture", daemon=True
                    )
                    self._thread.start()
                ready = self._ready.wait(max(0.0, timeout))
                with self._lock:
                    failure = self._error
                    first_frame = self.frame_buffer.get_latest_frame() is not None
                if ready and first_frame and failure is None:
                    return
                errors.append(
                    f"{device}: {failure}" if failure is not None
                    else f"{device}: {timeout:g}s 内未返回首帧"
                )
                self._stop_locked()

            failure = RuntimeError(
                "摄像头启动失败；已尝试设备："
                + ("; ".join(errors) if errors else "找不到可用设备")
            )
            with self._lock:
                self._error = failure
            raise failure

    def capture_loop(self) -> None:
        backend = self._backend
        last_sample = time.perf_counter()
        first_frame = False
        try:
            while not self._stop.is_set():
                ok, image = backend.read()
                if self._stop.is_set():
                    break
                if not ok or image is None:
                    if time.perf_counter() - last_sample >= max(
                        5.0, 10.0 / max(1.0, self.config.requested_fps)
                    ):
                        raise RuntimeError("摄像头采集长时间没有返回图像")
                    self._stop.wait(0.005)
                    continue
                now = time.perf_counter()
                last_sample = now
                if not first_frame and backend.info is None:
                    raise RuntimeError("摄像头首帧缺少实际采集模式信息")
                frame = self.frame_buffer.put(
                    Frame(
                        image, timestamp=now,
                        capture_read_ms=backend.last_read_ms,
                        color_convert_ms=backend.last_convert_ms,
                        gst_pts_ns=backend.last_pts_ns,
                    )
                )
                self._stats.record_frame(frame.timestamp)
                if not first_frame:
                    with self._lock:
                        self._info = backend.info
                    first_frame = True
                    self._ready.set()
        except Exception as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._error = exc
        finally:
            try:
                backend.release()
            except Exception as exc:
                if not self._stop.is_set():
                    with self._lock:
                        if self._error is None:
                            self._error = exc
            with self._lock:
                self._running = False
            self._ready.set()

    def get_latest_frame(self):
        return self.frame_buffer.get_latest_frame()

    def wait_next_frame(self, after, timeout=0.05):
        return self.frame_buffer.wait_next(after, timeout)

    def get_stats(self):
        return self._stats.snapshot()

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_locked()
