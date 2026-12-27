"""只保留最新帧的线程安全缓存，处理摄像头采集速度和视觉处理速度不一致的问题"""

from dataclasses import replace
from threading import Condition

from .types import Frame


class FrameBuffer:
    def __init__(self) -> None:
        self._lock = Condition()
        self._latest = None
        self._sequence = 0

    # 相机线程调用
    def put(self, frame: Frame) -> Frame:
        """存为最新帧（替换旧帧），序号在这里统一分配。"""
        with self._lock:
            self._sequence += 1     # 每采到一帧就把帧序号 + 1
            self._latest = replace(frame, sequence=self._sequence)      # 直接覆盖旧帧
            self._lock.notify_all()
            return self._latest

    # 视觉线程调用
    def wait_next(self, after, timeout):
        """检查序号和等待使用同一把锁，处理慢时只返回最新帧。"""
        with self._lock:
            ready = self._lock.wait_for(
                lambda: self._latest is not None and self._sequence > after, timeout)
            return self._latest if ready else None

    def get_latest_frame(self):
        with self._lock:
            return self._latest

    def clear(self) -> None:
        with self._lock:
            self._latest = None
