"""项目统一入口：解析命令行并分发到实时视觉回合或仿真游戏。

用法：
    python main.py                      # 默认：实时视觉演示（摄像头 -> 检测 -> 追踪 -> AI）
    python main.py --headless           # 视觉模式：无显示性能基准测试
    python main.py --sim                # 仿真模式：启动冰壶仿真游戏（也可写作 --game）

实时运行的线程编排见 air_hockey/app/live.py。
"""

import argparse
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent  # 找到 main.py 所在文件夹
SIM_ROOT = PROJECT_ROOT / "sim_gui"              # 仿真代码（仅 --sim 子进程使用）

# Windows 控制台默认 GBK，打印编不出的字符（² ³ 等）会抛 UnicodeEncodeError 打断程序；
# 改成 replace，编不出的字符显示成 "?"。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError, OSError):
        pass  # 被重定向到不支持 reconfigure 的对象：忽略

from air_hockey.app.diagnostics import record_run
from air_hockey.app.live import run_vision
from air_hockey.camera import VALID_CAMERA_BACKENDS
from air_hockey.control.protocol import PLC_HELP
from air_hockey.control.link import DEFAULT_PERIOD
from air_hockey.control.limits import (
    DEFAULT_MOTION_MARGIN_MM, TRAVEL_X_MAX, TRAVEL_X_MIN, TRAVEL_Y_MAX, TRAVEL_Y_MIN,
)


def run_game(plc_ip=None, plc_rate=30.0, diagnostics_dir=None, diagnostics_video=False):
    """启动仿真子进程，显式设置 cwd 避免相对路径资源加载报错。"""
    command = [sys.executable, str(SIM_ROOT / "game.py")]
    if plc_ip:
        command.extend(("--plc", plc_ip, "--plc-rate", str(plc_rate)))
    if diagnostics_dir is None:
        raise SystemExit(subprocess.run(command, cwd=str(SIM_ROOT)).returncode)
    command.insert(1, "-u")
    env = {**os.environ, "GRADUATION_DIAGNOSTICS_DIR": str(diagnostics_dir),
           "GRADUATION_DIAGNOSTICS_VIDEO": "1" if diagnostics_video else "0"}
    with subprocess.Popen(
        command, cwd=str(SIM_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as process:
        previous = None
        if os.name == "posix":
            previous = signal.signal(signal.SIGINT, lambda *_: process.send_signal(signal.SIGINT))
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
        raise SystemExit(process.wait())


def build_parser():
    parser = argparse.ArgumentParser(description="空气冰壶项目入口")
    is_jetson = Path("/etc/nv_tegra_release").is_file()

    # 模式开关：默认运行视觉模式；传入 --sim / --game 运行仿真游戏
    parser.add_argument("--sim", "--game", dest="sim", action="store_true", help="启动冰壶仿真游戏（默认运行实时视觉演示）")

    # 视觉模式相关参数
    parser.add_argument("--headless", action="store_true", help="无显示性能测试模式")
    parser.add_argument("--benchmark-seconds", type=float, default=0.0, metavar="SEC", help="headless 模式自动停止时间；默认持续运行")
    parser.add_argument("--perf-json", default=None, metavar="PATH", help="退出时保存最近 4096 样本的阶段耗时分布")
    parser.add_argument("--record", default=None, metavar="PATH", help="记录运行数据到 JSON 文件（CurlingState/PredictionState/timestamp/FPS）")
    parser.add_argument("--dry-run", action="store_true", help="视觉预演，不下发目标。连接 PLC 时仍写心跳，退出时尝试撤销使能")
    parser.add_argument("--plc", default=None, metavar="IP", help=PLC_HELP)
    parser.add_argument("--plc-rate", type=float, default=1.0 / DEFAULT_PERIOD, help="PLC 通信周期频率（Hz，默认 %(default)g）")
    parser.add_argument("--extra-delay-ms", type=float, default=0.0,
                        help="额外补偿曝光到读帧、写完指令到轴响应的合计延迟（毫秒，默认 0）")
    parser.add_argument("--no-delay-compensation", action="store_true",
                        help="关闭延迟补偿，保留球槌移动提前量")
    parser.add_argument("--mallet-speed", type=float, default=1000.0, metavar="UNITS_PER_SEC",
                        help="球槌可达速度估计（球台单位/秒，默认 %(default)g）。用来算提前量："
                             "目标瞄冰壶再走 lead_time 之后的位置，而不是它现在的位置 —— "
                             "不然轴总是慢一拍、球走了才追到。设 0 关闭提前量。"
                             "这不是 PLC 轴速度设置，需要在现场实测后调准")
    parser.add_argument("--motion-margin-mm", type=float, default=DEFAULT_MOTION_MARGIN_MM, metavar="MM",
                        help=f"命令余量：下发目标离机械行程端点（硬件限位开关）再内缩多少毫米，"
                             f"默认 {DEFAULT_MOTION_MARGIN_MM:g}（冲到边上可能碰限位开关停轴，频繁发生就调大）。"
                             f"机械行程 X {TRAVEL_X_MIN:g}..{TRAVEL_X_MAX:g} / Y {TRAVEL_Y_MIN:g}..{TRAVEL_Y_MAX:g}，"
                             "包络 = 行程内缩它，X/Y 另有固定附加余量。程序不另设软件行程保护")
    parser.add_argument("--preview-fps", type=float, default=20.0, help="预览刷新率上限")
    parser.add_argument("--opencv-threads", type=int, default=2 if is_jetson else None,
                        metavar="N", help="视觉 OpenCV 并行线程数（Jetson 默认 2，其他平台沿用 OpenCV 默认）")
    parser.add_argument("--camera-backend", choices=VALID_CAMERA_BACKENDS, default="auto",
                        help="相机采集后端（auto：Jetson 用 gstreamer，其他平台用 opencv；Windows 可选 dshow/msmf）")
    parser.add_argument("--camera-device", default=None,
                        help="相机设备（Linux 传 /dev/video2 等路径，Windows 传摄像头编号如 0、1）；不给则自动探测")
    parser.add_argument("--calibration", default="calibration/camera_calibration.npz", help="相机内参标定文件")
    parser.add_argument("--table-calibration", default="calibration/table_homography.npz", help="球台四点 Homography 标定文件")
    parser.add_argument("--disable-undistort", action="store_true", help="关闭相机畸变校正（必须同时 --disable-homography）")
    parser.add_argument("--disable-homography", action="store_true", help="关闭 Homography，回退到旧 ROI 线性映射（调试用）")
    parser.add_argument("--roi", type=int, nargs=4, default=(35, 52, 1070, 610), metavar=("X", "Y", "W", "H"))
    parser.add_argument("--lower", type=int, nargs=3, default=(170, 100, 80), metavar=("C1", "C2", "C3"))
    parser.add_argument("--upper", type=int, nargs=3, default=(10, 255, 255), metavar=("C1", "C2", "C3"))
    parser.add_argument("--diagnostics", action="store_true",
                        help="自动保存运行日志和性能汇总（默认不录逐帧数据与录像）")
    parser.add_argument("--no-diagnostics", dest="diagnostics", action="store_false",
                        help="关闭本次自动记录")
    parser.add_argument("--diagnostics-record", dest="diagnostics_record", action="store_true",
                        help="开启自动逐帧数据记录（vision.json）")
    parser.add_argument("--no-diagnostics-record", dest="diagnostics_record", action="store_false",
                        help="关闭自动逐帧数据记录")
    parser.add_argument("--diagnostics-video", dest="diagnostics_video", action="store_true",
                        help="开启自动窗口/预览录像")
    parser.add_argument("--no-diagnostics-video", dest="diagnostics_video", action="store_false",
                        help="保留自动数据记录，关闭窗口录像")
    parser.set_defaults(diagnostics=is_jetson, diagnostics_record=False, diagnostics_video=False)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if not 0 <= args.extra_delay_ms <= 100:
        parser.error("--extra-delay-ms 必须在 0 到 100 之间")
    if args.extra_delay_ms and args.no_delay_compensation:
        parser.error("关闭延迟补偿时不能设置额外延迟")
    if args.sim and (args.extra_delay_ms or args.no_delay_compensation):
        parser.error("延迟补偿参数仅适用于视觉模式")

    if args.sim and args.dry_run:
        parser.error("--dry-run 只适用于实时视觉回合；仿真不接受该安全开关")

    if args.opencv_threads is not None and args.opencv_threads < 1:
        parser.error("--opencv-threads 必须为正整数")

    if args.plc and (not math.isfinite(args.plc_rate) or args.plc_rate <= 0.0):
        parser.error("--plc-rate 必须为有限正数")

    if args.plc and not args.sim and (args.disable_undistort or args.disable_homography):
        parser.error("实机 --plc 必须启用相机内参及球台 Homography 标定")

    if not math.isfinite(args.benchmark_seconds) or args.benchmark_seconds < 0 or (args.benchmark_seconds and not args.headless):
        parser.error("--benchmark-seconds 必须为非负数，且只适用于 --headless")

    if args.sim and (args.benchmark_seconds or args.perf_json):
        parser.error("--benchmark-seconds 和 --perf-json 只适用于视觉模式")

    if not args.sim and args.disable_undistort and not args.disable_homography:
        parser.error(
            "--disable-undistort 必须与 --disable-homography 一起使用："
            "Homography 基于去畸变坐标标定，二者不能只关一半"
        )

    return args


def _run(args):
    if args.sim:
        run_game(args.plc, args.plc_rate, getattr(args, "diagnostics_dir", None),
                 args.diagnostics_video)
    else:
        if args.opencv_threads is not None:
            cv2.setNumThreads(args.opencv_threads)
        print(f"OpenCV 并行线程数：{cv2.getNumThreads()}")
        run_vision(args)


def main(argv=None):
    args = parse_args(argv)
    if args.diagnostics:
        with record_run(args, PROJECT_ROOT):
            _run(args)
    else:
        _run(args)


if __name__ == "__main__":
    main()
