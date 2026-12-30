"""摄像头层数据结构，定义数据格式"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import time

VALID_CAMERA_BACKENDS = ("auto", "gstreamer", "opencv", "dshow", "msmf")


def is_jetson_platform() -> bool:
    """Detect NVIDIA Jetson (L4T) platform via /etc/nv_tegra_release."""
    return Path("/etc/nv_tegra_release").is_file()


def resolve_backend(backend: str = "auto", *, is_jetson: Optional[bool] = None) -> str:
    """Resolve camera backend name.

    "auto" keeps GStreamer on Jetson and selects OpenCV elsewhere.
    Explicit backend names are returned as-is after validation.
    """
    normalized = str(backend).strip().lower()
    if normalized not in VALID_CAMERA_BACKENDS:
        raise ValueError(
            f"不支持的相机后端: {backend!r}；可选值: {', '.join(VALID_CAMERA_BACKENDS)}"
        )
    if normalized == "auto":
        jetson = is_jetson_platform() if is_jetson is None else is_jetson
        return "gstreamer" if jetson else "opencv"
    return normalized


@dataclass
class Frame:
    """一帧图像；timestamp 是采样读取和颜色转换完成后的 host 单调时钟。"""

    image: Any
    timestamp: float = field(default_factory=time.perf_counter)
    sequence: int = 0       # 帧编号
    capture_read_ms: float = 0.0  # pull + map + conversion (host time)
    color_convert_ms: float = 0.0
    gst_pts_ns: Optional[int] = None  # Gst clock domain, not exposure latency


@dataclass
class CameraConfig:
    """摄像头的请求参数，实际开成什么模式要看 CameraInfo。"""

    device: Optional[str] = None
    backend: str = "auto"

    # 请求分辨率
    width: int = 1280
    height: int = 720

    # 请求帧率
    requested_fps: float = 200.0

@dataclass
class CameraInfo:
    """后端协商出的实际模式。

    negotiated_fps 是驱动报的值，不代表真实采集速度，真实速度看 CameraStats。
    """

    device: str
    backend: str
    width: int
    height: int
    requested_fps: float
    negotiated_fps: float
    source_format: str
    output_format: str
