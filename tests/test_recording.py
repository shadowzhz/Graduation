"""真实运行数据记录测试。

覆盖：
- 统一格式的字段序列化（CurlingState / PredictionState / AIDecision / PLC request）
- RuntimeRecorder 记录 VisionResult 并写出 JSON
- 仿真数据写入同一格式（真实/仿真格式统一）
"""

import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np

from air_hockey.ai import AIDecision
from air_hockey.camera.types import Frame
from air_hockey.app.vision_runtime import VisionResult, VisionRuntime
from air_hockey.control import PlcTarget
from air_hockey.prediction import PredictionState
from air_hockey.recording import (
    RECORDING_FORMAT,
    RECORDING_VERSION,
    RuntimeRecorder,
    ai_decision_to_dict,
    build_frame,
    curling_state_to_dict,
    plc_request_to_dict,
    prediction_to_dict,
)
from air_hockey.vision.types import Detection
from air_hockey.game_state import CurlingState

CALIB_FILE = Path(__file__).resolve().parents[1] / "calibration" / "camera_calibration.npz"

DOCUMENT_KEYS = {"format", "version", "source", "meta", "frames"}
FRAME_KEYS = {"index", "timestamp", "fps", "curling_state", "prediction", "ai_decision", "plc_request",
              "plc_state"}
STATE_KEYS = {"x", "y", "vx", "vy", "timestamp", "confidence", "radius"}
PREDICTION_KEYS = {"trajectory", "endpoint", "duration", "source_state"}
DECISION_KEYS = {"target_x", "target_y", "stalled_stone_phase", "reaction_timer"}


def _curling_state():
    return CurlingState(x=100.0, y=200.0, vx=10.0, vy=-20.0, timestamp=1.0, confidence=0.9, radius=14.0)


def _prediction(source=None):
    return PredictionState(
        trajectory=[(100.0, 200.0), (110.0, 180.0)],
        endpoint=(110.0, 180.0),
        duration=0.5,
        source_state=source if source is not None else _curling_state(),
    )


def test_curling_state_to_dict_fields():
    payload = curling_state_to_dict(_curling_state())
    assert set(payload.keys()) == STATE_KEYS
    assert payload["x"] == 100.0 and payload["y"] == 200.0
    assert payload["confidence"] == 0.9 and payload["radius"] == 14.0


def test_prediction_to_dict_fields():
    payload = prediction_to_dict(_prediction())
    assert set(payload.keys()) == PREDICTION_KEYS
    assert payload["trajectory"] == [[100.0, 200.0], [110.0, 180.0]]
    assert payload["endpoint"] == [110.0, 180.0]
    assert payload["duration"] == 0.5
    assert payload["source_state"]["x"] == 100.0


def _decision():
    return AIDecision(target_x=120.0, target_y=340.0, stalled_stone_phase="idle", reaction_timer=0.02)


def _plc_request():
    return PlcTarget(target_x=120.0, target_y=340.0, timestamp=3.5)


def test_ai_decision_to_dict_fields():
    payload = ai_decision_to_dict(_decision())
    assert set(payload.keys()) == DECISION_KEYS
    assert payload["target_x"] == 120.0 and payload["target_y"] == 340.0
    assert payload["stalled_stone_phase"] == "idle"
    assert payload["reaction_timer"] == 0.02
    assert ai_decision_to_dict(None) is None


def test_plc_request_to_dict_includes_timestamp():
    payload = plc_request_to_dict(_plc_request())
    assert payload["target_x"] == 120.0
    assert payload["target_y"] == 340.0
    assert payload["timestamp"] == 3.5
    assert plc_request_to_dict(None) is None


def test_build_frame_includes_control_outputs():
    frame = build_frame(0, 1.0, 60.0, _curling_state(), _prediction(), _decision(), _plc_request())
    assert set(frame.keys()) == FRAME_KEYS
    assert frame["ai_decision"]["target_x"] == 120.0
    assert frame["plc_request"]["timestamp"] == 3.5


def test_recorder_records_control_outputs_and_defaults_to_none():
    recorder = RuntimeRecorder(None)
    recorder.record_frame(0.0, 30.0, _curling_state(), _prediction(), _decision(), _plc_request())
    recorder.record_frame(0.1, 30.0, _curling_state())

    frames = recorder.to_dict()["frames"]
    assert set(frames[0].keys()) == FRAME_KEYS
    assert frames[0]["ai_decision"]["stalled_stone_phase"] == "idle"
    assert frames[0]["plc_request"]["target_y"] == 340.0
    assert frames[1]["ai_decision"] is None
    assert frames[1]["plc_request"] is None


def test_recorder_record_accepts_control_outputs():
    result = VisionResult(
        frame=Frame(image=None, timestamp=2.5, sequence=7),
        curling_state=_curling_state(),
        prediction=_prediction(),
        fps=58.0,
    )
    recorder = RuntimeRecorder(None)
    recorder.record(result, ai_decision=_decision(), plc_request=_plc_request())
    frame = recorder.to_dict()["frames"][0]
    assert frame["ai_decision"]["target_y"] == 340.0
    assert frame["plc_request"]["target_x"] == 120.0


def test_build_frame_shape_with_empty_values():
    frame = build_frame(3, 1.5, 59.9)
    assert set(frame.keys()) == FRAME_KEYS
    assert frame["index"] == 3
    assert frame["curling_state"] is None and frame["prediction"] is None


def test_recorder_records_vision_result_and_writes_json():
    result = VisionResult(
        frame=Frame(image=None, timestamp=2.5, sequence=7),
        curling_state=_curling_state(),
        prediction=_prediction(),
        fps=58.0,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "runtime.json"
        with RuntimeRecorder(path, meta={"mode": "headless"}) as recorder:
            recorder.record(result)
            assert recorder.frame_count == 1
        assert recorder.closed

        document = json.loads(path.read_text(encoding="utf-8"))
        assert set(document.keys()) == DOCUMENT_KEYS
        assert document["format"] == RECORDING_FORMAT
        assert document["version"] == RECORDING_VERSION
        assert document["source"] == "runtime"
        assert document["meta"] == {"mode": "headless"}

        frame = document["frames"][0]
        assert set(frame.keys()) == FRAME_KEYS
        assert frame["timestamp"] == 2.5
        assert frame["fps"] == 58.0
        assert frame["curling_state"]["x"] == 100.0
        assert frame["prediction"]["endpoint"] == [110.0, 180.0]


def test_recorder_manual_frames_and_close_is_idempotent():
    recorder = RuntimeRecorder(None)
    recorder.record_frame(0.0, 30.0, _curling_state())
    recorder.record_frame(0.1, 30.0, None, _prediction())
    assert recorder.frame_count == 2

    document = recorder.to_dict()
    assert document["frames"][0]["prediction"] is None
    assert document["frames"][1]["curling_state"] is None

    recorder.close()
    recorder.close()  # 重复 close 安全
    assert recorder.closed

    try:
        recorder.record_frame(0.2, 30.0)
        assert False, "closed 后记录应抛 RuntimeError"
    except RuntimeError:
        pass


def test_empty_recorder_serializes_valid_document():
    recorder = RuntimeRecorder(None, source="runtime")
    document = json.loads(recorder.to_json())
    assert set(document.keys()) == DOCUMENT_KEYS
    assert document["frames"] == []


class _MockDetector:
    def __init__(self):
        self._count = 0

    def detect(self, frame, dynamic_roi=None):
        self._count += 1
        return Detection(
            center_x=500.0 + 6.0 * self._count,
            center_y=300.0 + 3.0 * self._count,
            radius=25.0,
            area=1960.0,
            timestamp=frame.timestamp,
            score=0.8,
        )


def test_runtime_pipeline_records_in_unified_format():
    """真实运行链路（VisionRuntime -> recorder）产出统一格式的记录。"""
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    runtime = VisionRuntime(
        table_roi=(350, 0, 580, 650),
        calibration_file=str(CALIB_FILE),
        table_calibration_file=None,
        disable_undistort=True,
        detector=_MockDetector(),
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "runtime.json"
        with RuntimeRecorder(path, source="runtime") as recorder:
            for index in range(9):
                result = runtime.process_frame(
                    Frame(image=image, timestamp=1.0 + 0.033 * index, sequence=index + 1)
                )
                recorder.record(result)
        assert recorder.frame_count == 9
        document = json.loads(path.read_text(encoding="utf-8"))

    assert set(document.keys()) == DOCUMENT_KEYS
    assert document["source"] == "runtime"
    assert len(document["frames"]) == 9
    for frame in document["frames"]:
        assert set(frame.keys()) == FRAME_KEYS
        assert set(frame["curling_state"].keys()) == STATE_KEYS
        assert set(frame["prediction"].keys()) == PREDICTION_KEYS
        assert frame["curling_state"]["radius"] == 25.0
        assert frame["curling_state"]["confidence"] == 0.8


def test_recording_survives_process_exit_and_partial_last_frame():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "crash.json"
        code = """
import os, sys
from air_hockey.recording import RuntimeRecorder
from air_hockey.game_state import CurlingState
recorder = RuntimeRecorder(sys.argv[1], meta={"run": "crash"})
recorder.record_frame(1.5, 60.0, CurlingState(x=123.0, y=456.0, timestamp=1.5))
recorder.record_frame(2.0, 60.0, CurlingState(x=234.0, y=345.0, timestamp=2.0))
os._exit(0)
"""
        completed = subprocess.run(
            [sys.executable, "-c", code, str(path)],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True, text=True, timeout=20,
        )
        assert completed.returncode == 0, completed.stderr
        journal = path.with_name(path.name + ".journal")
        with journal.open("a", encoding="utf-8") as output:
            output.write('{"index":2,"timestamp":')
        RuntimeRecorder.recover(path)
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["meta"] == {"run": "crash"}
        assert [(frame["index"], frame["timestamp"], frame["curling_state"]["x"])
                for frame in document["frames"]] == [(0, 1.5, 123.0), (1, 2.0, 234.0)]
        assert not journal.exists()


def test_active_recording_cannot_be_recovered_or_overwritten():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "active.json"
        with RuntimeRecorder(path) as recorder:
            recorder.record_frame(1.0, 60.0)
            for operation, expected in (
                    (lambda: RuntimeRecorder.recover(path), BlockingIOError),
                    (lambda: RuntimeRecorder(path), FileExistsError)):
                try:
                    operation()
                except expected:
                    pass
                else:
                    raise AssertionError("live recording must remain owned by its writer")
            recorder.flush()
            assert [frame["timestamp"] for frame in json.loads(path.read_text())["frames"]] == [1.0]
            recorder.record_frame(2.0, 60.0)
        assert [frame["timestamp"] for frame in recorder.to_dict()["frames"]] == [1.0, 2.0]


def test_live_and_failed_snapshots_preserve_recorded_frames():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "快照.json"
        with RuntimeRecorder(path, meta={"name": "实验记录"}) as recorder:
            recorder.record_frame(1.0, 60.0, CurlingState(x=100.0, y=200.0))
            assert recorder.to_dict()["meta"] == {"name": "实验记录"}
            recorder.flush()
            recorder.record_frame(2.0, 60.0, CurlingState(x=200.0, y=200.0))
            temporary = path.with_name(path.name + ".tmp")
            temporary.mkdir()
            try:
                try:
                    recorder.flush()
                except OSError:
                    pass
                else:
                    raise AssertionError("snapshot export must fail over a directory")
            finally:
                temporary.rmdir()
            recorder.record_frame(3.0, 60.0, CurlingState(x=300.0, y=200.0))
            assert [(frame["index"], frame["timestamp"], frame["curling_state"]["x"])
                    for frame in recorder.to_dict()["frames"]] == [
                        (0, 1.0, 100.0), (1, 2.0, 200.0), (2, 3.0, 300.0)]
        assert json.loads(path.read_text(encoding="utf-8"))["frames"][-1]["timestamp"] == 3.0


def test_failed_close_preserves_journal_and_can_be_retried():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "blocked.json"
        path.mkdir()
        recorder = RuntimeRecorder(path)
        try:
            recorder.record_frame(1.0, 60.0, _curling_state())
            try:
                recorder.close()
            except OSError:
                pass
            else:
                raise AssertionError("export over a directory must fail")
            assert not recorder.closed
            assert recorder.to_dict()["frames"][0]["curling_state"]["x"] == 100.0
        finally:
            path.rmdir()
            recorder.close()
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["frames"][0]["timestamp"] == 1.0
        assert document["frames"][0]["curling_state"]["x"] == 100.0


def test_existing_recording_file_cannot_be_overwritten():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "existing.json"
        with RuntimeRecorder(path, meta={"run": "original"}) as recorder:
            recorder.record_frame(1.0, 60.0, _curling_state())
        original_bytes = path.read_bytes()

        try:
            RuntimeRecorder(path)
        except FileExistsError:
            pass
        else:
            raise AssertionError("creating recorder over existing final file must raise FileExistsError")

        assert path.read_bytes() == original_bytes
        assert not path.with_name(path.name + ".journal").exists()


def test_recover_works_when_earlier_snapshot_file_exists():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "snapshot_and_crash.json"
        recorder = RuntimeRecorder(path, meta={"run": "recovering"})
        recorder.record_frame(1.0, 60.0, _curling_state())
        recorder.flush()
        recorder.record_frame(2.0, 60.0, _curling_state())
        recorder._journal.close()

        try:
            RuntimeRecorder(path)
        except FileExistsError:
            pass
        else:
            raise AssertionError("creating recorder over existing final file must raise FileExistsError")

        RuntimeRecorder.recover(path)
        document = json.loads(path.read_text(encoding="utf-8"))
        assert len(document["frames"]) == 2
        assert [frame["timestamp"] for frame in document["frames"]] == [1.0, 2.0]
        assert not path.with_name(path.name + ".journal").exists()


def _count_fsyncs_while_recording(sync_interval, frames=200):
    from unittest.mock import patch
    import air_hockey.recording.recorder as recorder_module
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "throttle.json"
        recorder = RuntimeRecorder(path, sync_interval=sync_interval)
        real_fsync = recorder_module.os.fsync
        calls = []
        with patch.object(recorder_module.os, "fsync", side_effect=lambda fd: (calls.append(fd), real_fsync(fd))):
            for index in range(frames):
                recorder.record_frame(timestamp=float(index), fps=200.0)
            # 未 close 前每一帧都已 flush 到日志文件（进程崩溃可恢复）
            journal = path.with_name(path.name + ".journal")
            assert len(journal.read_text(encoding="utf-8").splitlines()) == frames + 1
            recording_calls = len(calls)
        recorder.close()
        assert len(json.loads(path.read_text(encoding="utf-8"))["frames"]) == frames
        return recording_calls


def test_journal_fsync_is_rate_limited_but_every_frame_is_flushed():
    assert _count_fsyncs_while_recording(sync_interval=60.0) <= 1
    assert _count_fsyncs_while_recording(sync_interval=0.0) == 200


def test_async_writer_records_flushes_and_closes_cleanly():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "async_runtime.json"
        with RuntimeRecorder(path, meta={"async": True}, sync_interval=60.0, async_write=True) as recorder:
            for index in range(25):
                recorder.record_frame(float(index), 200.0, CurlingState(x=10.0 + index, y=200.0))
            assert recorder.frame_count == 25
            doc_mid = recorder.to_dict()
            assert len(doc_mid["frames"]) == 25
            recorder.flush()
            assert len(json.loads(path.read_text(encoding="utf-8"))["frames"]) == 25
            recorder.record_frame(25.0, 200.0, CurlingState(x=35.0, y=200.0))
        final_doc = json.loads(path.read_text(encoding="utf-8"))
        assert len(final_doc["frames"]) == 26
        assert final_doc["frames"][-1]["curling_state"]["x"] == 35.0
        assert not path.with_name(path.name + ".journal").exists()


def test_async_writer_failed_close_can_be_retried():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "async_blocked.json"
        path.mkdir()
        recorder = RuntimeRecorder(path, async_write=True)
        try:
            recorder.record_frame(1.0, 60.0, _curling_state())
            try:
                recorder.close()
            except OSError:
                pass
            else:
                raise AssertionError("export over a directory must fail")
            assert not recorder.closed
            assert recorder.to_dict()["frames"][0]["curling_state"]["x"] == 100.0
        finally:
            path.rmdir()
            recorder.close()
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["frames"][0]["curling_state"]["x"] == 100.0


def test_async_writer_drops_frames_when_the_queue_is_full():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "slow_disk.json"
        with RuntimeRecorder(path, async_write=True) as recorder:
            entered, resume = threading.Event(), threading.Event()
            write_entry = recorder._write_journal_entry

            def slow_write(*entry):
                entered.set()
                assert resume.wait(2.0)
                write_entry(*entry)

            with patch.object(recorder, "_write_journal_entry", side_effect=slow_write):
                recorder.record_frame(0.0, 200.0)
                try:
                    assert entered.wait(1.0)
                    for index in range(1, 401):
                        recorder.record_frame(float(index), 200.0)
                    assert recorder.frame_count == 257
                    assert recorder.dropped_frame_count == 144
                finally:
                    resume.set()
                recorder.flush()
            recorder.record_frame(401.0, 200.0)

        frames = json.loads(path.read_text(encoding="utf-8"))["frames"]
        assert [frame["index"] for frame in frames] == list(range(258))
        assert frames[-2]["timestamp"] == 256.0
        assert frames[-1]["timestamp"] == 401.0


def test_async_serialization_error_reaches_close_and_leaves_a_recoverable_journal():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "serialization_error.json"
        recorder = RuntimeRecorder(path, async_write=True)
        resume = threading.Event()
        write_entry = recorder._write_journal_entry
        errors = []

        def delayed_write(*entry):
            assert resume.wait(2.0)
            write_entry(*entry)

        def close():
            try:
                recorder.close()
            except Exception as exc:
                errors.append(exc)

        with patch.object(recorder, "_write_journal_entry", side_effect=delayed_write):
            try:
                recorder.record_frame(1.0, 60.0)
                recorder.record_frame(2.0, 60.0, plc_state={"invalid": object()})
                recorder.record_frame(3.0, 60.0)
            finally:
                resume.set()
            closer = threading.Thread(target=close, daemon=True)
            closer.start()
            closer.join(2.0)
        assert not closer.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
        assert isinstance(errors[0].__cause__, TypeError)
        assert recorder.closed
        RuntimeRecorder.recover(path)
        frames = json.loads(path.read_text(encoding="utf-8"))["frames"]
        assert [frame["timestamp"] for frame in frames] == [1.0]


def test_sync_directory_skips_non_posix():
    import air_hockey.recording.recorder as recorder_module

    with patch.object(recorder_module.os, "name", "nt"), \
            patch.object(recorder_module.os, "open", side_effect=AssertionError("must not call os.open on Windows")):
        recorder_module._sync_directory(Path("."))


def test_recover_unlinks_journal_after_closing_handle():
    import air_hockey.recording.recorder as recorder_module

    events = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "close_before_unlink.json"
        recorder = RuntimeRecorder(path)
        recorder.record_frame(1.0, 60.0, _curling_state())
        recorder._journal.close()
        journal_path = path.with_name(path.name + ".journal")

        real_open = Path.open
        real_unlink = Path.unlink

        class TrackedFile:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *exc):
                events.append("close")
                return self._inner.__exit__(*exc)

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def __iter__(self):
                return iter(self._inner)

        def tracked_open(self, *args, **kwargs):
            handle = real_open(self, *args, **kwargs)
            if self == journal_path:
                events.append("open")
                return TrackedFile(handle)
            return handle

        def tracked_unlink(self, *args, **kwargs):
            if self == journal_path:
                events.append("unlink")
            return real_unlink(self, *args, **kwargs)

        with patch.object(Path, "open", tracked_open), patch.object(Path, "unlink", tracked_unlink):
            recorder_module.RuntimeRecorder.recover(path)

        assert events == ["open", "close", "unlink"]
        assert not journal_path.exists()


def test_windows_lock_journal_uses_lockfileex_and_maps_contention():
    import types
    import air_hockey.recording.recorder as recorder_module

    lock_result = {"ok": 1, "last_error": 0, "calls": []}

    class FakeLockFileEx:
        argtypes = None
        restype = None

        def __call__(self, handle, flags, reserved, low, high, overlapped):
            ov = overlapped._obj
            lock_result["calls"].append((handle, flags, reserved, low, high, ov.OffsetHigh, ov.Offset))
            return lock_result["ok"]

    fake_kernel32 = types.SimpleNamespace(LockFileEx=FakeLockFileEx())
    fake_msvcrt = types.SimpleNamespace(get_osfhandle=lambda fd: 4242)

    class FakeJournal:
        def seek(self, pos):
            pass

        def fileno(self):
            return 7

    with patch.dict("sys.modules", {"msvcrt": fake_msvcrt}), \
            patch("ctypes.WinDLL", return_value=fake_kernel32, create=True), \
            patch("ctypes.get_last_error", side_effect=lambda: lock_result["last_error"], create=True):
        recorder_module._lock_journal_windows(FakeJournal())
        assert lock_result["calls"] == [(4242, 0x00000002 | 0x00000001, 0, 1, 0, 0x7FFFFFFF, 0)]

        lock_result["ok"] = 0
        lock_result["last_error"] = 33  # ERROR_LOCK_VIOLATION
        try:
            recorder_module._lock_journal_windows(FakeJournal())
        except BlockingIOError:
            pass
        else:
            raise AssertionError("ERROR_LOCK_VIOLATION must raise BlockingIOError")
