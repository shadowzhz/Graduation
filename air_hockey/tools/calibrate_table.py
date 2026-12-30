"""球台四点透视（Homography）标定工具。

流程：
  1. 从相机抓取一帧原始图像（或使用 --image 提供的静态图片）；
  2. 依次点击球台墙内四角 TL -> TR -> BR -> BL（游戏坐标的四角，见 CORNER_HINT），坐标为 raw pixel；
  3. 使用 CameraGeometry.raw_to_undistorted() 把四点转换到 undistorted pixel；
  4. cv2.getPerspectiveTransform() 求解 undistorted pixel -> table/rink 的 3x3 单应矩阵；
  5. 保存 homography_matrix / raw_points / undistorted_points 到 npz。

用法: python3 air_hockey/tools/calibrate_table.py
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from air_hockey import core_config as core
from air_hockey.camera import CameraConfig, CameraManager, VALID_CAMERA_BACKENDS
from air_hockey.vision.geometry import CameraGeometry

# 点击顺序是【游戏坐标】的四角，不是屏幕上的左上右上：TL=(RINK_LEFT, RINK_TOP) 在机器端。
# 相机可以横着看球台（现场就是：机器端在画面左边），所以只要求屏幕上顺时针，不要求 TL 在屏幕左上。
CORNER_LABELS = ("TL", "TR", "BR", "BL")
CORNER_HINT = "TL/TR = machine end, BR/BL = human end; clockwise on screen"
RINK_CORNERS = np.array(
    [
        [core.RINK_LEFT, core.RINK_TOP],
        [core.RINK_RIGHT, core.RINK_TOP],
        [core.RINK_RIGHT, core.RINK_BOTTOM],
        [core.RINK_LEFT, core.RINK_BOTTOM],
    ],
    dtype=np.float32,
)


def parse_args():
    parser = argparse.ArgumentParser(description="球台四点 Homography 标定（undistorted -> table）")
    parser.add_argument("--calibration", default="calibration/camera_calibration.npz", help="相机内参标定文件")
    parser.add_argument("--output", default="calibration/table_homography.npz", help="输出单应矩阵文件")
    parser.add_argument("--backend", choices=VALID_CAMERA_BACKENDS, default="auto",
                        help="相机采集后端（auto/gstreamer/opencv/dshow/msmf）")
    parser.add_argument("--device", default=None,
                        help="摄像头设备（Linux 传 /dev/video0 等路径，Windows 传编号如 0、1）；不给则自动探测")
    parser.add_argument("--image", default=None, help="改用静态图片而非相机")
    return parser.parse_args()


def resolve_output(path: str) -> Path:
    output = Path(path)
    if not output.is_absolute():
        output = Path(__file__).resolve().parents[2] / output
    return output


def validate_corner_points(points, image_size) -> float:
    """验证 raw pixel 四角按 TL -> TR -> BR -> BL 排列且覆盖有效球台区域。"""
    quad = np.asarray(points, dtype=np.float64)
    if quad.shape != (4, 2):
        raise ValueError(f"需要恰好 4 个二维角点，收到形状 {quad.shape}")
    if not np.isfinite(quad).all():
        raise ValueError("角点必须全部是有限坐标")
    width, height = (int(value) for value in image_size)
    if width <= 0 or height <= 0:
        raise ValueError(f"图像宽高必须为正数，收到 {image_size}")
    if (np.any(quad[:, 0] < 0) or np.any(quad[:, 0] >= width)
            or np.any(quad[:, 1] < 0) or np.any(quad[:, 1] >= height)):
        raise ValueError(f"角点必须位于图像范围内 0..{width - 1}, 0..{height - 1}")
    if any(np.linalg.norm(quad[i] - quad[j]) < 5.0 for i in range(4) for j in range(i + 1, 4)):
        raise ValueError("角点重复或距离过近（小于 5 像素）")

    # 只查绕向：游戏四角 TL->TR->BR->BL 在 y 向下的坐标里是顺时针，屏幕上也必须顺时针
    # （旋转可以，镜像/交叉不行）。不查"TL 在屏幕左上"，相机横放时那样反而点不对。
    edges = np.roll(quad, -1, axis=0) - quad
    crosses = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if not np.all(crosses > 0):
        raise ValueError("角点顺序错误或四边形自交；必须按 TL -> TR -> BR -> BL 在屏幕上顺时针点击")
    area = abs(float(np.dot(quad[:, 0], np.roll(quad[:, 1], -1))
                     - np.dot(quad[:, 1], np.roll(quad[:, 0], -1)))) / 2.0
    if area < width * height * 0.05:
        raise ValueError(f"四边形面积过小：{area:.1f} 像素，至少需要图像面积的 5%")
    return area


def grab_frame(args) -> np.ndarray:
    """获取一帧原始 BGR 图像。"""
    if args.image:
        image = cv2.imread(str(Path(args.image)), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"无法读取图片: {args.image}")
        return image

    camera = CameraManager(CameraConfig(device=args.device, backend=args.backend))
    try:
        camera.start(timeout=3.0)
    except Exception as exc:
        raise SystemExit(f"摄像头启动失败：{exc}") from exc
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            frame = camera.get_latest_frame()
            if frame is not None:
                if frame.image.ndim == 3 and frame.image.shape[2] == 4:
                    return cv2.cvtColor(frame.image, cv2.COLOR_BGRA2BGR)
                return frame.image.copy()
            if camera.error is not None:
                raise SystemExit(f"摄像头采集失败：{camera.error}")
            time.sleep(0.01)
        raise SystemExit("未能在超时前获取相机帧")
    finally:
        camera.stop()


class CornerCollector:
    """在静态帧上收集 4 个 raw pixel 角点。"""

    def __init__(self, image: np.ndarray) -> None:
        self.image = image
        self.points = []
        self.window = "Table Homography Calibration"

    def on_mouse(self, event, x, y, _flags, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < len(CORNER_LABELS):
            self.points.append((float(x), float(y)))

    def render(self) -> np.ndarray:
        view = self.image.copy()
        for index, (px, py) in enumerate(self.points):
            center = (round(px), round(py))
            cv2.circle(view, center, 6, (0, 255, 0), -1)
            cv2.putText(view, CORNER_LABELS[index], (center[0] + 8, center[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if len(self.points) < len(CORNER_LABELS):
            tip = f"click {CORNER_LABELS[len(self.points)]}  ({len(self.points)}/4)   r: reset   q/ESC: quit"
        else:
            tip = "4 corners done   s: save   r: reset   q/ESC: quit"
        cv2.putText(view, tip, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(view, f"order: {' -> '.join(CORNER_LABELS)}   {CORNER_HINT}", (16, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return view


def save_homography(geometry: CameraGeometry, raw_points, image_size, output: Path) -> None:
    """把 4 个 raw 角点转换到 undistorted 并求解 undistorted -> table 的 Homography。"""
    if image_size is None:
        raise SystemExit("缺少标定图像分辨率，无法保存 Homography")
    raw = np.asarray(raw_points, dtype=np.float64)
    area = validate_corner_points(raw, image_size)
    undistorted = np.array(
        [geometry.raw_to_undistorted(px, py) for px, py in raw],
        dtype=np.float32,
    )
    if not np.isfinite(undistorted).all():
        raise ValueError("去畸变后的四角包含 NaN 或 Inf，无法保存 Homography")
    homography = cv2.getPerspectiveTransform(undistorted, RINK_CORNERS)
    if not np.isfinite(homography).all():
        raise ValueError("四点退化，无法求解 Homography，请重新点击四角")
    condition = float(np.linalg.cond(homography))
    if not np.isfinite(condition) or condition > 1e12:
        raise ValueError(f"Homography 矩阵退化（condition number={condition:.3g}），请重新点击四角")
    projected = cv2.perspectiveTransform(undistorted.reshape(1, 4, 2), homography)[0]
    reprojection_error = float(np.max(np.linalg.norm(projected - RINK_CORNERS, axis=1)))
    if not np.isfinite(reprojection_error) or reprojection_error > 1e-2:
        raise ValueError(f"Homography 重投影误差异常：{reprojection_error:.3g}")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        homography_matrix=homography.astype(np.float64),
        raw_points=raw,
        undistorted_points=undistorted.astype(np.float64),
        image_size=np.asarray(image_size, dtype=np.int32),
    )
    print(f"已保存: {output}")
    print(f"标定分辨率: {int(image_size[0])}x{int(image_size[1])}")
    print("raw 四角坐标 (TL, TR, BR, BL):")
    print(raw)
    print("undistorted 四角坐标 (TL, TR, BR, BL):")
    print(undistorted)
    print(f"四边形面积: {area:.1f} 像素")
    print(f"condition number: {condition:.3g}")
    print("homography_matrix (undistorted -> table):")
    print(homography)


def main():
    args = parse_args()
    image = grab_frame(args)
    height, width = image.shape[:2]

    geometry = CameraGeometry.from_calibration_file(
        args.calibration,
        rink_bounds=(core.RINK_LEFT, core.RINK_RIGHT, core.RINK_TOP, core.RINK_BOTTOM),
        enabled=True,
    )
    try:
        geometry.set_image_size((width, height))
    except ValueError as exc:
        calibrated_width, calibrated_height = geometry.calibration_image_size
        raise SystemExit(
            f"当前图像：{width}x{height}\ncamera calibration：{calibrated_width}x{calibrated_height}\n"
            "要求重新使用相机标定分辨率采集标定图像。"
        ) from exc

    output = resolve_output(args.output)
    collector = CornerCollector(image)
    cv2.namedWindow(collector.window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(collector.window, collector.on_mouse)

    print("依次点击球台墙内四角 TL -> TR -> BR -> BL（屏幕上顺时针）：")
    print("  TL = 机器端、靠 PLC X 负方向那一侧；TR = 机器端另一侧；BR、BL = 人类端，与 TR、TL 隔着球台相对")
    print("  点白色台面与墙的交线；圆角处点两条直墙延长线的交点")
    print("点击完成后按 s 保存，r 重置，q / ESC 退出")
    while True:
        cv2.imshow(collector.window, collector.render())
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            collector.points.clear()
        elif key == ord("s"):
            if len(collector.points) != len(CORNER_LABELS):
                print(f"还需要点击 {len(CORNER_LABELS) - len(collector.points)} 个角点")
                continue
            try:
                save_homography(geometry, collector.points, geometry.image_size, output)
            except ValueError as exc:
                print(f"标定点无效：{exc}")
                continue
            break
        if cv2.getWindowProperty(collector.window, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
