"""摄像头采集层。"""

from .types import Frame, CameraInfo, CameraConfig, VALID_CAMERA_BACKENDS, resolve_backend
from .gst_backend import GStreamerBackend
from .opencv_backend import OpenCVCameraBackend
from .buffer import FrameBuffer
from .stats import FPSStats, CameraStats
from .manager import CameraManager
