"""Camera startup and runtime failures without a physical GStreamer device."""

import threading
import time
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from air_hockey.camera import CameraConfig, CameraManager
from air_hockey.camera import manager as camera_manager


def test_start_tries_next_device_after_first_frame_failure():
    attempts = []
    gate = threading.Event()
    image = object()

    class Backend:
        def __init__(self, config):
            self.config = config
            self.info = None
            self.last_read_ms = 12.5
            self.last_convert_ms = 1.25
            self.last_pts_ns = 123456

        def open(self, device):
            self.device = device
            attempts.append(device)
            self.calls = 0

        def read(self):
            if self.device == "/dev/video2":
                raise RuntimeError("decoder ERROR")
            self.calls += 1
            if self.calls > 1:
                time.sleep(0.02)
                return False, None
            self.info = SimpleNamespace(
                device=self.device, width=640, height=480, negotiated_fps=30.0
            )
            gate.wait(1.0)  # keep the capture thread alive until startup observes first frame
            return True, image

        def release(self):
            pass

    backend_patch = patch.object(camera_manager, "GStreamerBackend", Backend)
    devices_patch = patch.object(camera_manager.glob, "glob", lambda _: ["/dev/video10", "/dev/video2"])
    backend_patch.start()
    devices_patch.start()
    manager = CameraManager(CameraConfig(backend="gstreamer"))
    try:
        # Gate is set by a short timer so start cannot observe the second fake
        # device's frame before its first fake device has failed.
        timer = threading.Timer(0.02, gate.set)
        timer.start()
        manager.start(timeout=0.5)
        timer.join(1.0)
        assert attempts == ["/dev/video2", "/dev/video10"]
        assert manager.info.device == "/dev/video10"
        assert manager.info.negotiated_fps == 30.0
        frame = manager.get_latest_frame()
        assert frame.image is image
        assert (frame.capture_read_ms, frame.color_convert_ms, frame.gst_pts_ns) == (
            12.5, 1.25, 123456
        )
        assert manager.error is None
    finally:
        manager.stop()
        devices_patch.stop()
        backend_patch.stop()


def test_runtime_read_failure_stops_capture_and_reports_error():
    next_read = threading.Event()

    class Backend:
        def __init__(self, config):
            self.info = SimpleNamespace(device="/dev/video0")
            self.calls = 0
            self.last_read_ms = 0.0
            self.last_convert_ms = 0.0
            self.last_pts_ns = None

        def open(self, device):
            pass

        def read(self):
            self.calls += 1
            if self.calls == 1:
                return True, object()
            next_read.wait(1.0)
            raise RuntimeError("GStreamer ERROR: camera disconnected")

        def release(self):
            pass

    backend_patch = patch.object(camera_manager, "GStreamerBackend", Backend)
    backend_patch.start()
    manager = CameraManager(CameraConfig(device="/dev/video0", backend="gstreamer"))
    try:
        manager.start(timeout=0.5)
        assert manager.error is None
        next_read.set()
        manager._thread.join(1.0)
        assert not manager.is_running()
        assert isinstance(manager.error, RuntimeError)
        assert "camera disconnected" in str(manager.error)
        assert manager.get_latest_frame() is not None
    finally:
        next_read.set()
        manager.stop()
        backend_patch.stop()


def test_stop_timeout_keeps_ownership_until_capture_thread_exits():
    blocked = threading.Event()
    resume = threading.Event()
    opened, released = [], []

    class Backend:
        info = SimpleNamespace(device="/dev/video0")
        last_read_ms = last_convert_ms = 0.0
        last_pts_ns = None

        def __init__(self, config):
            self.first_read = True

        def open(self, device):
            opened.append(self)

        def read(self):
            if self.first_read:
                self.first_read = False
                return True, object()
            blocked.set()
            resume.wait()
            return False, None

        def release(self):
            released.append(self)

    manager = CameraManager(CameraConfig(device="/dev/video0", backend="gstreamer"))
    with patch.object(camera_manager, "GStreamerBackend", Backend):
        try:
            manager.start()
            assert blocked.wait(1.0)
            old_thread = manager._thread
            with patch.object(old_thread, "join", return_value=None):
                with TestCase().assertRaisesRegex(RuntimeError, "采集线程未停止"):
                    manager.stop()
                assert manager._thread is old_thread and old_thread.is_alive()
                assert not manager.is_running()
                with TestCase().assertRaisesRegex(RuntimeError, "采集线程未停止"):
                    manager.start()
                assert opened == [manager._backend]
                assert released == []
            resume.set()
            old_thread.join(1.0)
            assert not old_thread.is_alive()
            manager.start()
            assert len(opened) == 2 and released == opened[:1]
        finally:
            resume.set()
            manager.stop()
    assert released == opened


def test_gst_requires_jetson_hardware_decode_plugins():
    from air_hockey.camera.gst_backend import GStreamerBackend

    for jetson_plugins in (False, True):
        descriptions = []

        class Pipeline:
            def get_by_name(self, name):
                return object()

            def get_bus(self):
                return SimpleNamespace(pop_filtered=lambda mask: None)

            def set_state(self, state):
                return 1

        pipeline = Pipeline()
        gi = ModuleType("gi")
        gi.__path__ = []
        gi.require_version = lambda *args: None
        repository = ModuleType("gi.repository")
        gst = SimpleNamespace(
            init=lambda *args: None,
            ElementFactory=SimpleNamespace(find=lambda name: object() if jetson_plugins else None),
            parse_launch=lambda description: (descriptions.append(description) or pipeline),
            State=SimpleNamespace(PLAYING=1, NULL=0),
            StateChangeReturn=SimpleNamespace(FAILURE=-1),
            MessageType=SimpleNamespace(ERROR=1, EOS=2),
        )
        repository.Gst = gst
        with patch.dict("sys.modules", {"gi": gi, "gi.repository": repository}):
            backend = GStreamerBackend(CameraConfig())
            if jetson_plugins:
                backend.open("/dev/video2")
                backend.release()
                description = descriptions[0]
                assert "nvv4l2decoder mjpeg=1 ! nvvidconv ! video/x-raw,format=BGRx" in description
                assert "jpegdec" not in description
            else:
                try:
                    backend.open("/dev/video2")
                except RuntimeError as exc:
                    assert "nvv4l2decoder" in str(exc) and "nvvidconv" in str(exc)
                else:
                    raise AssertionError("缺少 Jetson 硬件解码插件时应报错")


def test_gst_bus_eos_and_error_are_not_silent():
    from air_hockey.camera.gst_backend import GStreamerBackend

    gst = SimpleNamespace(MessageType=SimpleNamespace(ERROR=1, EOS=2))

    class Bus:
        def __init__(self, message):
            self.message = message

        def pop_filtered(self, mask):
            message, self.message = self.message, None
            return message

    backend = GStreamerBackend(CameraConfig())
    backend._gst = gst
    backend._device = "/dev/video0"
    backend._bus = Bus(SimpleNamespace(type=2))
    try:
        backend._check_bus()
    except RuntimeError as exc:
        assert "EOS" in str(exc)
    else:
        raise AssertionError("GStreamer EOS must stop capture")
    backend._bus = Bus(SimpleNamespace(
        type=1, src=None, parse_error=lambda: ("device lost", "source stopped")
    ))
    try:
        backend._check_bus()
    except RuntimeError as exc:
        assert "device lost" in str(exc) and "source stopped" in str(exc)
    else:
        raise AssertionError("GStreamer ERROR must stop capture")


def test_gst_sample_caps_diagnostics_and_pixel_ownership():
    from air_hockey.camera.gst_backend import GStreamerBackend

    raw = bytearray([3, 7, 11, 0, 13, 17, 19, 0])
    def get_value(key):
        if key == "framerate":
            raise TypeError("unknown type GstFraction")
        return {"width": 2, "height": 1, "format": "BGRx"}[key]

    structure = SimpleNamespace(
        get_value=get_value,
        get_fraction=lambda key: (True, 30, 1) if key == "framerate" else (False, 0, 0),
    )
    caps = SimpleNamespace(get_size=lambda: 1, get_structure=lambda index: structure)

    class Buffer:
        pts = 123456789
        unmapped = False

        def map(self, flags):
            return True, SimpleNamespace(data=raw)

        def unmap(self, mapped):
            self.unmapped = True

    buffer = Buffer()
    sample = SimpleNamespace(get_caps=lambda: caps, get_buffer=lambda: buffer)
    backend = GStreamerBackend(CameraConfig(requested_fps=200.0))
    backend._gst = SimpleNamespace(SECOND=1_000_000_000, CLOCK_TIME_NONE=2**64 - 1,
                                   MapFlags=SimpleNamespace(READ=1))
    backend._device = "/dev/video0"
    backend._appsink = SimpleNamespace(emit=lambda signal, timeout: sample)
    ok, image = backend.read()

    assert ok and buffer.unmapped
    assert (backend.info.width, backend.info.height, backend.info.negotiated_fps) == (2, 1, 30.0)
    assert backend.info.output_format == "BGRx"
    assert backend.info.requested_fps == 200.0
    assert backend.last_pts_ns == 123456789
    assert backend.last_convert_ms == 0.0
    assert backend.last_read_ms >= backend.last_convert_ms >= 0.0
    np.testing.assert_array_equal(image, np.array([[[3, 7, 11, 0], [13, 17, 19, 0]]], dtype=np.uint8))
    raw[:] = bytes(len(raw))
    assert image[0, 0, 0] == 3  # frame owns pixels beyond GstBuffer unmap


def test_bgrx_frame_matches_bgr_for_detector_and_preview():
    import cv2
    from air_hockey.app.renderer import render_preview
    from air_hockey.app.vision_runtime import VisionResult
    from air_hockey.camera.types import Frame
    from air_hockey.vision import CameraGeometry, StoneDetector
    from air_hockey.vision.types import ROI

    bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.circle(bgr, (160, 120), 28, (20, 20, 220), -1)
    bgrx = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgrx[:, :, 3] = 255  # non-zero padding byte like hardware BGRx

    det = StoneDetector(roi=(0, 0, 320, 240), lower=(170, 100, 80), upper=(10, 255, 255),
                        min_area=500.0, min_radius=20.0)
    res_bgr = det.detect_candidates(Frame(image=bgr, timestamp=1.0, sequence=1), dynamic_roi=ROI(100, 60, 120, 120))
    res_bgrx = det.detect_candidates(Frame(image=bgrx, timestamp=1.0, sequence=1), dynamic_roi=ROI(100, 60, 120, 120))
    assert len(res_bgr) == 1 and len(res_bgrx) == 1
    assert abs(res_bgr[0].x - res_bgrx[0].x) < 1e-6
    assert abs(res_bgr[0].y - res_bgrx[0].y) < 1e-6

    geom = CameraGeometry.from_calibration_file(
        "calibration/camera_calibration.npz",
        table_roi=(0, 0, 320, 240),
        rink_bounds=(0, 500, 0, 1000),
        enabled=False,
    )
    out_bgr = render_preview(VisionResult(frame=Frame(image=bgr, timestamp=1.0, sequence=1)), (0, 0, 320, 240), geom, 160)
    out_bgrx = render_preview(VisionResult(frame=Frame(image=bgrx, timestamp=1.0, sequence=1)), (0, 0, 320, 240), geom, 160)
    assert out_bgrx.shape == out_bgr.shape and out_bgrx.shape[2] == 3
    np.testing.assert_array_equal(out_bgrx, out_bgr)


def test_gst_rejects_invalid_negotiated_framerate():
    from air_hockey.camera.gst_backend import GStreamerBackend

    for fraction in ((False, 0, 0), (True, 30, 0), (True, -1, 1)):
        structure = SimpleNamespace(
            get_fraction=lambda key: fraction,
            get_value=lambda key: "BGRx",
        )
        sample = SimpleNamespace(get_caps=lambda: SimpleNamespace(get_structure=lambda index: structure))
        backend = GStreamerBackend(CameraConfig())
        try:
            backend._record_info(sample, 1280, 720)
        except RuntimeError as exc:
            assert "帧率无效" in str(exc)
        else:
            raise AssertionError("invalid negotiated FPS must not be reported as camera info")


def test_gst_rejects_unknown_padded_stride():
    from air_hockey.camera.gst_backend import GStreamerBackend

    structure = SimpleNamespace(
        get_value=lambda key: {"width": 2, "height": 1, "format": "BGRx"}[key],
        get_fraction=lambda key: (True, 30, 1),
    )
    caps = SimpleNamespace(get_size=lambda: 1, get_structure=lambda index: structure)
    buffer = SimpleNamespace(
        pts=0, map=lambda flags: (True, SimpleNamespace(data=b"\0" * 12)),
        unmap=lambda mapped: None,
    )
    sample = SimpleNamespace(get_caps=lambda: caps, get_buffer=lambda: buffer)
    backend = GStreamerBackend(CameraConfig())
    backend._gst = SimpleNamespace(SECOND=1_000_000_000, MapFlags=SimpleNamespace(READ=1))
    backend._device = "/dev/video0"
    backend._appsink = SimpleNamespace(emit=lambda signal, timeout: sample)
    try:
        backend.read()
    except RuntimeError as exc:
        assert "stride/offset" in str(exc)
    else:
        raise AssertionError("padded frames must not be interpreted as tightly packed")


def test_resolve_backend_routing():
    from air_hockey.camera import resolve_backend

    assert resolve_backend("auto", is_jetson=True) == "gstreamer"
    assert resolve_backend("auto", is_jetson=False) == "opencv"
    for explicit in ("gstreamer", "opencv", "dshow", "msmf"):
        assert resolve_backend(explicit, is_jetson=True) == explicit
        assert resolve_backend(explicit, is_jetson=False) == explicit
    try:
        resolve_backend("invalid")
    except ValueError as exc:
        assert "invalid" in str(exc)
    else:
        raise AssertionError("unsupported backend must raise ValueError")


def test_device_enumeration_by_backend_and_platform():
    with patch.object(camera_manager.glob, "glob", lambda _: ["/dev/video10", "/dev/video2"]):
        assert CameraManager(CameraConfig(backend="gstreamer"))._devices() == ["/dev/video2", "/dev/video10"]
        assert CameraManager(CameraConfig(device="/dev/video7", backend="gstreamer"))._devices() == ["/dev/video7"]
    assert CameraManager(CameraConfig(device=0, backend="dshow"))._devices() == [0]
    assert CameraManager(CameraConfig(device="0", backend="dshow"))._devices() == ["0"]
    with patch.object(camera_manager.os, "name", "nt"):
        assert CameraManager(CameraConfig(backend="opencv"))._devices() == [0, 1, 2, 3, 4]
        assert CameraManager(CameraConfig(device="   ", backend="opencv"))._devices() == [0, 1, 2, 3, 4]
        assert CameraManager(CameraConfig(backend="dshow"))._devices() == [0, 1, 2, 3, 4]


def test_opencv_backend_negotiates_mjpg_order_and_reads_bgr():
    from air_hockey.camera.opencv_backend import OpenCVCameraBackend

    PROP_FOURCC, PROP_WIDTH, PROP_HEIGHT, PROP_FPS, PROP_BUFFERSIZE = 6, 3, 4, 5, 38
    CAP_DSHOW, CAP_MSMF = 700, 1400
    mjpg_code = int.from_bytes(b"MJPG", "little")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[10, 20] = (1, 2, 3)

    calls = []
    released = []

    class FakeCapture:
        def __init__(self, target, api):
            calls.append(("open", target, api))
            self.props = {
                PROP_FOURCC: float(mjpg_code),
                PROP_WIDTH: 1280.0,
                PROP_HEIGHT: 720.0,
                PROP_FPS: 120.0,
            }

        def isOpened(self):
            return True

        def set(self, prop, value):
            calls.append(("set", prop, value))
            return True

        def get(self, prop):
            return self.props.get(prop, 0.0)

        def read(self):
            return True, frame

        def release(self):
            released.append(True)

    fake_cv2 = SimpleNamespace(
        CAP_DSHOW=CAP_DSHOW,
        CAP_MSMF=CAP_MSMF,
        CAP_V4L2=200,
        CAP_ANY=0,
        CAP_PROP_FOURCC=PROP_FOURCC,
        CAP_PROP_FRAME_WIDTH=PROP_WIDTH,
        CAP_PROP_FRAME_HEIGHT=PROP_HEIGHT,
        CAP_PROP_FPS=PROP_FPS,
        CAP_PROP_BUFFERSIZE=PROP_BUFFERSIZE,
        VideoWriter_fourcc=lambda *chars: int.from_bytes("".join(chars).encode("ascii"), "little"),
        VideoCapture=FakeCapture,
    )

    with patch.dict("sys.modules", {"cv2": fake_cv2}):
        backend = OpenCVCameraBackend(CameraConfig(backend="dshow", width=1280, height=720, requested_fps=200.0))
        backend.open("0")
        assert calls == [
            ("open", 0, CAP_DSHOW),
            ("set", PROP_FOURCC, mjpg_code),
            ("set", PROP_WIDTH, 1280),
            ("set", PROP_HEIGHT, 720),
            ("set", PROP_FPS, 200.0),
            ("set", PROP_BUFFERSIZE, 1),
        ]
        assert backend.info.backend == "OpenCV-DSHOW"
        assert backend.info.source_format == "MJPG"
        assert backend.info.output_format == "BGR"
        assert (backend.info.width, backend.info.height, backend.info.negotiated_fps) == (1280, 720, 120.0)
        ok, image = backend.read()
        assert ok and image is frame
        assert backend.last_read_ms >= 0.0
        assert backend.last_convert_ms == 0.0
        assert backend.last_pts_ns is None
        backend.release()
        assert released == [True]
        assert backend._cap is None

        calls.clear()
        msmf_backend = OpenCVCameraBackend(CameraConfig(backend="msmf"))
        msmf_backend.open("1")
        assert calls[0] == ("open", 1, CAP_MSMF)
        assert msmf_backend.info.backend == "OpenCV-MSMF"
        msmf_backend.release()


def test_opencv_backend_rejects_invalid_frame_shape():
    from air_hockey.camera.opencv_backend import OpenCVCameraBackend

    class FakeCapture:
        def __init__(self, target, api):
            pass

        def isOpened(self):
            return True

        def set(self, prop, value):
            return True

        def get(self, prop):
            return 0.0

        def read(self):
            return True, np.zeros((10, 10, 4), dtype=np.uint8)

        def release(self):
            pass

    fake_cv2 = SimpleNamespace(
        CAP_DSHOW=700,
        CAP_MSMF=1400,
        CAP_V4L2=200,
        CAP_ANY=0,
        CAP_PROP_FOURCC=6,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        CAP_PROP_BUFFERSIZE=38,
        VideoWriter_fourcc=lambda *chars: 1,
        VideoCapture=FakeCapture,
    )
    with patch.dict("sys.modules", {"cv2": fake_cv2}):
        backend = OpenCVCameraBackend(CameraConfig(backend="dshow"))
        backend.open(0)
        try:
            backend.read()
        except RuntimeError as exc:
            assert "无效 BGR 帧" in str(exc)
        else:
            raise AssertionError("non-3-channel frame must raise RuntimeError")
        finally:
            backend.release()


def test_opencv_backend_sanitizes_fps_updates_dims_and_reports_disconnect():
    from air_hockey.camera.opencv_backend import OpenCVCameraBackend

    state = {"opened": True, "ok": True, "frame": np.zeros((480, 640, 3), dtype=np.uint8), "fps": -1.0}

    class FakeCapture:
        def __init__(self, target, api):
            pass

        def isOpened(self):
            return state["opened"]

        def set(self, prop, value):
            return True

        def get(self, prop):
            return {3: 1280.0, 4: 720.0, 5: state["fps"], 6: 0.0}.get(prop, 0.0)

        def read(self):
            return state["ok"], state["frame"]

        def release(self):
            state["opened"] = False

    fake_cv2 = SimpleNamespace(
        CAP_DSHOW=700,
        CAP_MSMF=1400,
        CAP_V4L2=200,
        CAP_ANY=0,
        CAP_PROP_FOURCC=6,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        CAP_PROP_BUFFERSIZE=38,
        VideoWriter_fourcc=lambda *chars: 1,
        VideoCapture=FakeCapture,
    )
    with patch.dict("sys.modules", {"cv2": fake_cv2}):
        for bad_fps in (-1.0, float("nan"), float("inf")):
            state.update(opened=True, ok=True, fps=bad_fps)
            backend = OpenCVCameraBackend(CameraConfig(backend="dshow"))
            backend.open(0)
            assert backend.info.negotiated_fps == 0.0
            ok, image = backend.read()
            assert ok and image.shape == (480, 640, 3)
            assert (backend.info.width, backend.info.height) == (640, 480)
            state["ok"] = False
            state["opened"] = False
            try:
                backend.read()
            except RuntimeError as exc:
                assert "已断开" in str(exc)
            else:
                raise AssertionError("disconnected OpenCV capture must raise immediately")
            backend.release()


def test_manager_auto_routes_to_opencv_and_tries_next_index():
    attempts = []
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    class FakeOpenCVBackend:
        def __init__(self, config):
            self.info = None
            self.last_read_ms = 2.0
            self.last_convert_ms = 0.0
            self.last_pts_ns = None

        def open(self, device):
            attempts.append(device)
            if device == 0:
                raise RuntimeError("no camera at index 0")
            self.device = device

        def read(self):
            self.info = SimpleNamespace(device=str(self.device), backend="OpenCV-DSHOW", width=320, height=240)
            return True, frame

        def release(self):
            pass

    manager = CameraManager(CameraConfig(backend="auto"))
    with patch.object(camera_manager, "resolve_backend", return_value="opencv"), \
            patch.object(camera_manager.os, "name", "nt"), \
            patch.object(camera_manager, "OpenCVCameraBackend", FakeOpenCVBackend):
        try:
            manager.start(timeout=0.5)
            assert attempts == [0, 1]
            assert manager.info.device == "1"
            assert manager.info.backend == "OpenCV-DSHOW"
        finally:
            manager.stop()
