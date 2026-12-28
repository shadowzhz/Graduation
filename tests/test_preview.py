"""预览的缩放、坐标标注和 RGB 像素输出回归。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from air_hockey.app.diagnostics import PreviewVideo
from air_hockey.app.rally import RallyDecision, RallyState
from air_hockey.app.vision_runtime import VisionResult
from air_hockey.camera.types import Frame
from air_hockey.game_state import CurlingState
from air_hockey.prediction import PredictionState
from air_hockey.vision.types import Detection
from air_hockey.app.preview import DISPLAY_WIDTH, PreviewBrightness, encode_preview_ppm, render_preview_frame
from air_hockey.app.renderer import COLOR_PUCK, COLOR_TABLE, COLOR_TARGET


def rgb_of(bgr):
    return tuple(reversed(bgr))


TABLE_ROI = (350, 0, 580, 650)


class MockGeometry:
    def table_to_raw(self, tx, ty):
        return float(tx), float(ty)

    def table_to_raw_batch(self, points):
        return [(float(x), float(y)) for x, y in points]


def split_ppm(ppm):
    header, pixels = ppm.split(b"\n", 1)
    magic, width, height, maxval = header.split(b" ")
    assert magic == b"P6"
    return int(width), int(height), int(maxval), pixels


def make_result(fps):
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    return VisionResult(frame=Frame(image=img, timestamp=1.0, sequence=1), fps=fps)


def test_encode_preview_ppm_draws_in_scaled_raw_pixel_coordinates():
    result = make_result(42.0)
    result.frame.image[:] = (10, 20, 30)
    result.detection = Detection(center_x=500.0, center_y=300.0, radius=25.0, area=1960.0, timestamp=1.0)
    result.rally = RallyDecision(
        state=RallyState.ATTACKING, target=(1000.0, 400.0), reason="", direction="incoming",
        mallet_position=(300.0, 100.0), mallet_source="software",
    )
    result.prediction = PredictionState(
        [(1050.0, 500.0), (1150.0, 600.0)], (1150.0, 600.0), 1.0, CurlingState(1050.0, 500.0)
    )

    width, height, maxval, pixels = split_ppm(encode_preview_ppm(result, TABLE_ROI, MockGeometry()))
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape((height, width, 3))

    assert (width, height, maxval) == (DISPLAY_WIDTH, 360, 255)
    assert tuple(rgb[330, 500]) == (30, 20, 10)  # BGR 输入被转换为 RGB，不在标注区
    assert tuple(rgb[120, 175]) == rgb_of(COLOR_TABLE)  # 球台 ROI 左边框缩放到一半
    assert tuple(rgb[150, 250]) == rgb_of(COLOR_PUCK)  # 冰壶观测中心
    assert tuple(rgb[200, 500]) == rgb_of(COLOR_TARGET)  # table->raw 后的目标十字中心
    assert tuple(rgb[275, 550]) != (30, 20, 10)  # 预测轨迹连线
    assert np.all(result.frame.image == (10, 20, 30))  # 绘制不污染处理帧


def test_encode_preview_ppm_preserves_non_default_aspect_ratio():
    result = make_result(60.0)
    result.frame.image = np.zeros((400, 800, 3), dtype=np.uint8)
    result.detection = Detection(center_x=400.0, center_y=200.0, radius=15.0, area=700.0, timestamp=1.0)
    width, height, _, pixels = split_ppm(encode_preview_ppm(result, TABLE_ROI, MockGeometry()))
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape((height, width, 3))
    assert (width, height) == (640, 320)
    assert tuple(rgb[160, 320]) == rgb_of(COLOR_PUCK)


def test_encode_preview_brightness_gain_does_not_change_camera_frame():
    result = make_result(30.0)
    result.frame.image[:] = (100, 80, 60)

    width, height, _, pixels = split_ppm(
        encode_preview_ppm(result, TABLE_ROI, MockGeometry(), brightness_gain=0.5)
    )
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape((height, width, 3))

    assert tuple(rgb[330, 500]) == (30, 40, 50)
    assert np.all(result.frame.image == (100, 80, 60))


def test_preview_brightness_compensates_flicker_and_follows_slowly():
    brightness = PreviewBrightness()
    bright = np.full((80, 80, 3), 120, dtype=np.uint8)
    dark = np.full((80, 80, 3), 60, dtype=np.uint8)

    assert brightness.gain(bright) == 1.0
    # 突然变暗一半：放大补偿，但不超过 1.33 上限
    assert brightness.gain(dark) == 1.33
    # 参考亮度缓慢跟随（每帧 0.5%），不会一帧就跳到新亮度
    assert 119.0 < brightness.reference < 120.0


def test_diagnostic_video_uses_the_actual_preview_and_its_source_timestamp():
    result = make_result(42.0)
    result.frame.image[:] = (10, 20, 30)
    frame_bgr = render_preview_frame(result, TABLE_ROI, MockGeometry())

    with TemporaryDirectory() as temporary, patch("air_hockey.app.diagnostics.cv2.VideoWriter") as writer:
        folder = Path(temporary)
        with PreviewVideo(folder) as recording:
            recording.offer(frame_bgr, result.frame.timestamp)

        assert writer.call_args.args[-1] == (DISPLAY_WIDTH, 360)
        frame = writer.return_value.write.call_args.args[0]
        assert tuple(frame[330, 500]) == (10, 20, 30)
        stamps = (folder / "preview-timestamps.jsonl").read_text().splitlines()
        assert [json.loads(line) for line in stamps] == [{"index": 0, "timestamp": result.frame.timestamp}]
        writer.return_value.release.assert_called_once()


def test_prune_diagnostics_rotates_only_auto_created_dirs():
    from air_hockey.app.diagnostics import _prune_diagnostics

    with TemporaryDirectory() as temporary:
        parent = Path(temporary)
        manual = parent / "2026-12-09_1419_X轴限位"
        manual.mkdir()
        (parent / "README.md").write_text("keep", encoding="utf-8")
        names = [
            "2026-12-09_140001_sim_a",
            "2026-12-09_140002_vision_b",
            "2026-12-09_140003_sim_c",
            "2026-12-09_140004_vision_d",
        ]
        for name in names:
            (parent / name).mkdir()

        # max_runs=3 表示为即将新建的目录留出 1 个位置，最多保留 2 个旧自动目录
        _prune_diagnostics(parent, max_runs=3)

        remaining = sorted(p.name for p in parent.iterdir())
        assert remaining == [
            "2026-12-09_140003_sim_c",
            "2026-12-09_140004_vision_d",
            "2026-12-09_1419_X轴限位",
            "README.md",
        ]


def test_diagnostics_summarize_captures_all_axis_and_limit_error_codes():
    from air_hockey.app.diagnostics import _summarize

    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        (folder / "terminal.log").write_text(
            "10.0 [PLC] 运动撤销快照: kin=0 轴码 X=16#800C(32780) Y=16#0000(0)\n"
            "10.1 [PLC] 轴故障码变化: physical=(20.445,-74.040) 轴码 X=16#8004(32772) Y=16#0000(0)\n"
            "10.2 [PLC] 轴故障码变化: physical=(98.430,-75.337) 轴码 X=16#8001(32769) Y=16#0000(0)\n",
            encoding="utf-8",
        )
        _summarize(folder, None, {"perf_counter": 0.0}, 0)
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        assert summary["motion_revocations"] == 1
        assert summary["axis_error_codes"] == {"X 16#800C": 1, "X 16#8004": 1, "X 16#8001": 1}
        assert summary["limit_error_codes"] == {"X 16#8004": 1}


def test_plc_status_text_distinguishes_axes_ready_and_heartbeat():
    from types import SimpleNamespace
    from air_hockey.app.live import plc_status_text
    from air_hockey.control.feedback import PLCFeedback

    plc = SimpleNamespace(connected=True, armed=False)
    base = dict(stamp=10.0, valid=True, x_en=True, y_en=True, axes_ready=True,
                plc_echo_ok=True, comm_lost=False, motion_mode="single")

    text, (_, safe) = plc_status_text(plc, PLCFeedback(**{**base, "axes_ready": False}), 10.01)
    assert not safe
    assert "轴未就绪：禁止运动" in text and "心跳" not in text

    text, (_, safe) = plc_status_text(plc, PLCFeedback(**{**base, "plc_echo_ok": False}), 10.01)
    assert not safe
    assert "心跳回声超时：禁止运动" in text and "轴未就绪" not in text

    text, (_, safe) = plc_status_text(plc, PLCFeedback(**{**base, "comm_lost": True, "axes_ready": False}), 10.01)
    assert not safe
    assert "通信丢失 / 轴未就绪：禁止运动" in text
