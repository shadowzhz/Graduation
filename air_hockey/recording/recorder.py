"""真实运行数据记录。

RuntimeRecorder 从实时 VisionResult 中抽取 CurlingState / PredictionState / timestamp / FPS，
逐帧写入日志（每帧 flush 到系统缓存，fsync 按 sync_interval 限频），
结束时流式写出统一 JSON；异常退出的日志可恢复。
未设置输出路径时仅在内存中记录。
"""

from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Optional

if os.name == "posix":
    import fcntl

from ..game_state import CurlingState
from .schema import RECORDING_FORMAT, RECORDING_VERSION, build_document, build_frame

_MAX_PENDING_FRAMES = 256
_FLUSH_BATCH_SIZE = 32
_LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
_LOCKFILE_EXCLUSIVE_LOCK = 0x00000002
_ERROR_SHARING_VIOLATION = 32
_ERROR_LOCK_VIOLATION = 33
# Windows LockFileEx is mandatory; lock a sentinel byte far past EOF so active
# writers and recover() stay mutually exclusive without blocking reads of [0, EOF).
_LOCK_OFFSET_LOW = 0
_LOCK_OFFSET_HIGH = 0x7FFFFFFF


def _lock_journal_windows(journal) -> None:
    """Acquire a non-blocking exclusive byte-range lock on Windows via LockFileEx."""
    import ctypes as _ctypes
    import msvcrt as _msvcrt

    class _OVERLAPPED(_ctypes.Structure):
        _fields_ = [
            ("Internal", _ctypes.c_size_t),
            ("InternalHigh", _ctypes.c_size_t),
            ("Offset", _ctypes.c_uint32),
            ("OffsetHigh", _ctypes.c_uint32),
            ("hEvent", _ctypes.c_void_p),
        ]

    kernel32 = _ctypes.WinDLL("kernel32", use_last_error=True)
    lock_file_ex = kernel32.LockFileEx
    lock_file_ex.argtypes = [
        _ctypes.c_void_p,
        _ctypes.c_uint32,
        _ctypes.c_uint32,
        _ctypes.c_uint32,
        _ctypes.c_uint32,
        _ctypes.POINTER(_OVERLAPPED),
    ]
    lock_file_ex.restype = _ctypes.c_int

    handle = _msvcrt.get_osfhandle(journal.fileno())
    overlapped = _OVERLAPPED()
    overlapped.Offset = _LOCK_OFFSET_LOW
    overlapped.OffsetHigh = _LOCK_OFFSET_HIGH
    ok = lock_file_ex(
        handle,
        _LOCKFILE_EXCLUSIVE_LOCK | _LOCKFILE_FAIL_IMMEDIATELY,
        0,
        1,
        0,
        _ctypes.byref(overlapped),
    )
    if not ok:
        err = _ctypes.get_last_error()
        if err in (_ERROR_LOCK_VIOLATION, _ERROR_SHARING_VIOLATION):
            raise BlockingIOError(err, f"recording journal is locked (WinError {err})")
        raise _ctypes.WinError(err)


def _lock_journal(journal) -> None:
    journal.seek(0)
    if os.name == "posix":
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif os.name == "nt":
        _lock_journal_windows(journal)
    else:
        raise NotImplementedError(f"当前平台不支持日志排他锁: {os.name}")


def _sync_directory(directory: Path) -> None:
    if os.name != "posix":
        return
    descriptor = os.open(str(directory), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_document(journal, path: Path, indent: int) -> int:
    header = json.loads(journal.readline())
    if (set(header) != {"format", "version", "source", "meta"}
            or header["format"] != RECORDING_FORMAT or header["version"] != RECORDING_VERSION):
        raise ValueError("invalid recording journal header")
    temporary = path.with_name(path.name + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8") as output:
        output.write(json.dumps(header, ensure_ascii=False, indent=indent)[:-1] + ',"frames":[\n')
        for line in journal:
            if not line.endswith("\n"):
                break  # 崩溃只可能留下最后一帧的残片；完整行中的错误必须报出。
            frame = json.loads(line)
            if frame["index"] != count:
                raise ValueError("recording journal frame index is out of order")
            if count:
                output.write(",\n")
            output.write(line.rstrip("\n"))
            count += 1
        output.write("\n]}\n")
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)
    _sync_directory(path.parent)
    return count


class RuntimeRecorder:
    """单写者记录器：有路径时逐帧落盘，内存不随运行时长增长。"""

    def __init__(
        self,
        path: Optional[str | Path] = None,
        source: str = "runtime",
        meta: Optional[dict[str, Any]] = None,
        sync_interval: float = 0.5,
        async_write: bool = False,
    ) -> None:
        """sync_interval：两次 fsync 的最小间隔（秒），0 = 每帧 fsync。

        写入的帧都会 flush 到系统缓存，进程异常退出后可恢复日志里的完整帧。
        fsync 将数据同步到磁盘。在 Jetson eMMC/SD 卡上单次可达数毫秒到数十毫秒。
        async_write=True 时由后台线程序列化与写盘。队列满时跳过当前帧，并累计缺帧数。
        """
        sync_interval = float(sync_interval)
        if not math.isfinite(sync_interval) or sync_interval < 0.0:
            raise ValueError("sync_interval must be finite and non-negative")
        self.sync_interval = sync_interval
        self._last_sync = 0.0
        self.path = None if path is None else Path(path)
        self.source = source
        self.meta = dict(meta or {})
        self._frames: list[dict] = []
        self._frame_count = 0
        self._dropped_frame_count = 0
        self._closed = False
        self._error = None
        self._journal = None
        self._queue: Optional[queue.Queue] = None
        self._writer_stop = None
        self._writer_thread: Optional[threading.Thread] = None
        if self.path is not None:
            if self.path.is_file():
                raise FileExistsError(f"recording file already exists: {self.path}")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            journal_path = self.path.with_name(self.path.name + ".journal")
            self._journal = journal_path.open("x+", encoding="utf-8")
            try:
                _lock_journal(self._journal)
                header = build_document(self.source, [], self.meta)
                del header["frames"]
                self._journal.write(json.dumps(header, ensure_ascii=False) + "\n")
                self._journal.flush()
                os.fsync(self._journal.fileno())
                _sync_directory(self.path.parent)
            except Exception:
                self._journal.close()
                raise
            if async_write:
                self._queue = queue.Queue(maxsize=_MAX_PENDING_FRAMES)
                self._writer_stop = object()
                self._writer_thread = threading.Thread(
                    target=self._writer_loop, name="recorder-writer", daemon=True
                )
                self._writer_thread.start()

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def dropped_frame_count(self) -> int:
        """异步写入队列满时累计跳过的帧数。"""
        return self._dropped_frame_count

    @property
    def closed(self) -> bool:
        return self._closed

    def record(self, result, *, ai_decision=None, plc_request=None, plc_state=None) -> None:
        """记录一帧 VisionResult（取 curling_state / prediction / timestamp / fps 及控制输出）。"""
        self.record_frame(
            timestamp=result.frame.timestamp,
            fps=result.fps,
            curling_state=result.curling_state,
            prediction=result.prediction,
            ai_decision=ai_decision,
            plc_request=plc_request,
            plc_state=plc_state,
        )

    def _flush_journal(self) -> None:
        self._journal.flush()
        now = time.monotonic()
        if now - self._last_sync >= self.sync_interval:
            os.fsync(self._journal.fileno())
            self._last_sync = now

    def _write_journal_entry(
        self,
        frame_index: int,
        timestamp: float,
        fps: float,
        curling_state: Optional[CurlingState],
        prediction,
        ai_decision,
        plc_request,
        plc_state,
        flush: bool = True,
    ) -> None:
        frame = build_frame(
            frame_index,
            timestamp,
            fps,
            curling_state,
            prediction,
            ai_decision,
            plc_request,
            plc_state,
        )
        line = json.dumps(frame, ensure_ascii=False, separators=(",", ":")) + "\n"
        self._journal.write(line)
        if flush:
            self._flush_journal()

    def _writer_loop(self) -> None:
        assert self._queue is not None
        unflushed = 0
        while True:
            item = self._queue.get()
            try:
                if item is self._writer_stop:
                    if unflushed > 0 and self._journal is not None:
                        try:
                            self._flush_journal()
                        except Exception as exc:
                            if self._error is None:
                                self._error = exc
                        unflushed = 0
                    return
                if self._error is None:
                    # Positional flush flag keeps 8+1 *args mocks working without **kwargs.
                    self._write_journal_entry(*item, False)
                    unflushed += 1
                    if unflushed >= _FLUSH_BATCH_SIZE or self._queue.empty():
                        self._flush_journal()
                        unflushed = 0
            except Exception as exc:
                # Flush already-written frames before surfacing the error so recovery/to_dict stay complete.
                if unflushed > 0 and self._journal is not None:
                    try:
                        self._journal.flush()
                    except OSError:
                        pass
                    unflushed = 0
                # 出错后继续取走队列里的帧，让前台的 join 能结束。
                if self._error is None:
                    self._error = exc
            finally:
                self._queue.task_done()

    def _raise_write_error(self) -> None:
        error = self._error
        if error is not None:
            raise RuntimeError(f"记录日志写入失败：{error}") from error

    def _drain(self) -> None:
        if self._writer_thread is not None and self._queue is not None:
            self._queue.join()
        self._raise_write_error()

    def record_frame(
        self,
        timestamp: float,
        fps: float,
        curling_state: Optional[CurlingState] = None,
        prediction=None,
        ai_decision=None,
        plc_request=None,
        plc_state=None,
    ) -> None:
        """记录一帧原始字段。"""
        if self._closed:
            raise RuntimeError("recorder already closed")
        self._raise_write_error()
        if self._journal is None:
            frame = build_frame(
                self._frame_count,
                timestamp,
                fps,
                curling_state,
                prediction,
                ai_decision,
                plc_request,
                plc_state,
            )
            self._frames.append(frame)
        elif self._writer_thread is not None and self._queue is not None:
            try:
                self._queue.put_nowait((
                    self._frame_count,
                    timestamp,
                    fps,
                    curling_state,
                    prediction,
                    ai_decision,
                    plc_request,
                    plc_state,
                ))
            except queue.Full:
                self._dropped_frame_count += 1
                return
        else:
            try:
                self._write_journal_entry(
                    self._frame_count,
                    timestamp,
                    fps,
                    curling_state,
                    prediction,
                    ai_decision,
                    plc_request,
                    plc_state,
                )
            except OSError as exc:
                self._error = exc
                raise
        self._frame_count += 1

    def to_dict(self) -> dict:
        """显式导出完整文档时才把磁盘帧读入内存。"""
        if self.path is not None:
            if self._closed:
                return json.loads(self.path.read_text(encoding="utf-8"))
            self._drain()
            # 复用持锁句柄读日志，不另开文件。
            self._journal.seek(0)
            try:
                document = json.loads(self._journal.readline())
                document["frames"] = [json.loads(line) for line in self._journal if line.endswith("\n")]
                return document
            finally:
                self._journal.seek(0, os.SEEK_END)
        return build_document(self.source, self._frames, self.meta)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def flush(self, indent: int = 2) -> Optional[Path]:
        """流式导出快照（原子替换），保留日志供继续记录或失败恢复。"""
        if self.path is None:
            return None
        if not self._closed:
            self._drain()
            self._journal.flush()
            os.fsync(self._journal.fileno())
            self._journal.seek(0)
            try:
                self._frame_count = _write_document(self._journal, self.path, indent)
            finally:
                self._journal.seek(0, os.SEEK_END)
        return self.path

    def close(self) -> Optional[Path]:
        """结束记录并落盘，重复调用安全。"""
        if self._closed:
            return None
        try:
            path = self.flush()
        except Exception:
            if self._error is not None:
                # 日志写入失败，释放文件锁并保留日志，供后续恢复完整帧。
                self._close_stream()
            raise
        self._close_stream()
        if self._journal is not None:
            Path(self._journal.name).unlink()
            _sync_directory(self.path.parent)
        return path

    def _close_stream(self) -> None:
        if self._writer_thread is not None and self._queue is not None:
            self._queue.put(self._writer_stop)
            self._writer_thread.join()
            self._writer_thread = None
        try:
            if self._journal is not None:
                self._journal.close()
        finally:
            self._closed = True

    @classmethod
    def recover(cls, path: str | Path) -> Path:
        """恢复已退出进程的日志；拒绝恢复仍由其他记录器持有的文件。"""
        path = Path(path)
        journal_path = path.with_name(path.name + ".journal")
        with journal_path.open(encoding="utf-8") as journal:
            _lock_journal(journal)
            _write_document(journal, path, 2)
        journal_path.unlink()
        _sync_directory(path.parent)
        return path

    def __enter__(self) -> "RuntimeRecorder":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
