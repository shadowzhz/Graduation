"""OpenCV camera backend (BGR frames), defaulting to CAP_DSHOW + MJPG on Windows."""

import math
import os
import sys
import time

import numpy as np

from .types import CameraInfo, resolve_backend


def _parse_device(device):
    """Convert numeric string indices (e.g. '0') to int for cv2.VideoCapture."""
    if isinstance(device, int) and not isinstance(device, bool):
        return device
    text = str(device).strip()
    if text.isdigit():
        return int(text)
    return text


def _decode_fourcc(value) -> str:
    """Decode cv2 CAP_PROP_FOURCC integer/float into a 4-character format name."""
    try:
        code = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        return "UNKNOWN"
    if code <= 0:
        return "UNKNOWN"
    chars = "".join(chr((code >> (8 * shift)) & 0xFF) for shift in range(4))
    if all(32 <= ord(ch) <= 126 for ch in chars):
        return chars.strip() or "UNKNOWN"
    return f"0x{code:08x}"


def _resolve_capture_api(cv2, backend_name: str):
    """Pick OpenCV capture API flag and display label for the resolved backend."""
    if backend_name == "dshow":
        return cv2.CAP_DSHOW, "OpenCV-DSHOW"
    if backend_name == "msmf":
        return cv2.CAP_MSMF, "OpenCV-MSMF"
    if os.name == "nt":
        return cv2.CAP_DSHOW, "OpenCV-DSHOW"
    if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
        return cv2.CAP_V4L2, "OpenCV-V4L2"
    return cv2.CAP_ANY, "OpenCV"


class OpenCVCameraBackend:
    """OpenCV VideoCapture backend matching GStreamerBackend's interface contract."""

    def __init__(self, config):
        self.config = config
        self._cap = None
        self._device = None
        self._backend_label = "OpenCV"
        self.info = None
        self.last_read_ms = 0.0
        self.last_convert_ms = 0.0
        self.last_pts_ns = None

    def open(self, device):
        import cv2

        backend_name = resolve_backend(self.config.backend)
        if backend_name == "gstreamer":
            raise ValueError("OpenCVCameraBackend 不能用于 gstreamer 后端")
        api, backend_label = _resolve_capture_api(cv2, backend_name)
        target = _parse_device(device)
        self._device = str(device)
        self._backend_label = backend_label
        self.info = None
        self.last_read_ms = 0.0
        self.last_convert_ms = 0.0
        self.last_pts_ns = None

        cap = None
        try:
            cap = cv2.VideoCapture(target, api)
            if cap is None or not cap.isOpened():
                raise RuntimeError(f"无法通过 {backend_label} 打开摄像头设备 {device!r}")
            self._cap = cap

            # Some Windows DirectShow drivers ignore resolution/FPS unless FOURCC is set first.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.config.width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.config.height))
            cap.set(cv2.CAP_PROP_FPS, float(self.config.requested_fps))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
            height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            negotiated_fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 0.0
            source_format = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
            self.info = CameraInfo(
                device=self._device,
                backend=backend_label,
                width=width,
                height=height,
                requested_fps=self.config.requested_fps,
                negotiated_fps=negotiated_fps,
                source_format=source_format,
                output_format="BGR",
            )
        except Exception:
            if cap is not None and self._cap is None:
                try:
                    cap.release()
                except Exception:
                    pass
            self.release()
            raise

    def read(self):
        if self._cap is None:
            raise RuntimeError("OpenCV 摄像头未启动")
        started = time.perf_counter()
        ok, image = self._cap.read()
        self.last_read_ms = (time.perf_counter() - started) * 1000.0
        self.last_convert_ms = 0.0
        self.last_pts_ns = None
        if not ok or image is None:
            if not self._cap.isOpened():
                raise RuntimeError(f"OpenCV 摄像头 {self._device} 已断开")
            return False, None
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.shape[0] <= 0
            or image.shape[1] <= 0
        ):
            shape = getattr(image, "shape", None)
            dtype = getattr(image, "dtype", None)
            raise RuntimeError(
                f"OpenCV {self._device} 返回了无效 BGR 帧 (shape={shape}, dtype={dtype})"
            )
        height, width = image.shape[:2]
        if self.info is None:
            self.info = CameraInfo(
                device=self._device,
                backend=self._backend_label,
                width=width,
                height=height,
                requested_fps=self.config.requested_fps,
                negotiated_fps=0.0,
                source_format="UNKNOWN",
                output_format="BGR",
            )
        elif self.info.width != width or self.info.height != height:
            self.info = CameraInfo(
                device=self.info.device,
                backend=self.info.backend,
                width=width,
                height=height,
                requested_fps=self.info.requested_fps,
                negotiated_fps=self.info.negotiated_fps,
                source_format=self.info.source_format,
                output_format=self.info.output_format,
            )
        return True, image

    def release(self):
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None
