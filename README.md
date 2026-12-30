# 毕业设计：基于计算机视觉与 PLC 的空气冰壶实时检测与智能对弈系统 🥌

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB.svg?logo=python&logoColor=white" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/Platform-NVIDIA%20Jetson%20%7C%20Linux-76B900.svg?logo=nvidia&logoColor=white" alt="Platform: Jetson">
  <img src="https://img.shields.io/badge/Industrial%20PLC-Siemens%20S7--1500T-006487.svg?logo=siemens&logoColor=white" alt="Siemens S7-1500T">
  <img src="https://img.shields.io/badge/Vision-OpenCV%20%7C%20GStreamer-blue.svg?logo=opencv&logoColor=white" alt="Vision">
  <img src="https://img.shields.io/badge/Status-Completed-brightgreen.svg" alt="Status: Completed">
</p>

> **Air Hockey: Real-Time Vision Tracking, Trajectory Prediction and Intelligent Control**  
> 毕业设计工程项目 | 结合嵌入式边缘计算（NVIDIA Jetson）与工业控制（西门子 S7-1500T PLC）的空气冰壶实时对弈系统。

---

## 📌 课题简介 (Overview)

空气冰壶（Air Hockey）是一项典型的高速桌面竞技运动。冰壶滑行速度快、碰撞反弹频繁，对视觉感知系统的采集帧率、图像处理时效性、弹墙轨迹预判精度以及下位机控制响应均有极高要求。

本课题结合嵌入式边缘计算与工业自动化控制技术，开发了一套完整的空气冰壶目标检测、运动追踪、状态估计、轨迹预测、控制规划与智能对弈系统：
- 依托 **NVIDIA Jetson** 边缘计算平台实现高帧率视觉捕获与微步物理弹墙预测；
- 驱动 AI 算法进行攻防对战决策；
- 通过 **西门子 S7-1500T PLC** 工业通信接口输出控制指令驱动电机轴定位，实现软硬件深度闭环。

---

## ✨ 核心特性与技术指标 (Features)

- ⚡ **超高帧率采集管线**：Linux / Jetson 原生 GStreamer appsink 采集解码与单帧覆盖式缓存，支持最高 200 FPS 高速工业相机输入。
- 🎯 **自适应 ROI 与机动卡尔曼滤波**：HSV + 几何约束快速识别，动态局部 ROI 显著压缩计算量；引入机动门限检测，弹墙与击球突变 50ms 内即可收敛收敛。
- 📐 **各向同性物理投影**：`raw → undistorted → table` 三层几何解耦，支持球台四点单应性透视变换（Homography），消除光学畸变与视角倾斜。
- 🔮 **微步物理轨迹预测**：微步积分阻尼滑行、边墙弹性碰撞、球门圆弧柱反弹与进球判定，视觉、仿真、AI 三端共用统一物理核心。
- 🤖 **纯连续导引 AI 决策**：全面采用纯连续物理导引生成击球与防守目标，状态机退化为纯观察器，杜绝边界模式切换跳变。
- 🔒 **S7-1500T PLC 闭环通信**：通过 Snap7 实现 DB1/DB18 读写、心跳检测、序号握手和目标限幅，支持双单轴绝对定位与直线插补。

---

## 🏗️ 系统软件架构 (Architecture)

### 1. 端到端数据链路

实时链路使用 `CurlingState` / `PredictionState` / `PlcTarget` 与实际轴位置反馈闭环，上位机将运动目标限制在配置的行程范围内：

```text
CameraManager（Jetson / Linux: GStreamer appsink）
  │  Frame(raw BGR)
  ▼
StoneDetector            HSV/Lab 阈值 + 轮廓几何 + 动态 ROI
  │  CurlingState(raw 像素, confidence)
  ▼
StoneTracker             常速关联 + 漏检维持（仅服务关联与 ROI）
  │  Track(raw)
  ▼
CameraGeometry           raw → undistorted → table（支持四点 Homography）
  │  table 坐标
  ▼
KalmanFilter             实时默认 collision_aware，考虑摩擦和墙面碰撞
  │  CurlingState / StoneState(table)
  ▼
TrajectoryPredictor      微步物理：摩擦减速 + 弹墙 + 门柱 + 进球
  │  PredictionState(trajectory / endpoint / duration / source_state)
  ▼
AirHockeyAI              守门 / 前压 / 回防决策
  │  AIDecision(target_x, target_y, ...)
  ▼
RallyController         纯连续物理导引（架空模式决策）：
  │  直接由物理连续导引生成目标；WAITING/DEFENDING/ATTACKING/RECOVERING 退化为纯观察器标签
  ▼
PlcControlAdapter        AI 半场限幅 + 时间戳
  │  PlcTarget（固定 600×1060 场地逻辑坐标，各向同性：1 单位 ≈ 0.909mm）
  ▼
PLCLink(后台周期线程)      反馈/心跳/安全互锁/序号握手 → DB1.20～55 目标块 → DB1.142 序号
  │  DB1/DB18 状态位置反馈（mm → 场地逻辑坐标）
  └─────────────────────────────────────────────────→ VisionRuntime / AirHockeyAI / RallyController
```

### 2. 模块依赖方向

视觉运行链单向依赖，共享物理/AI/状态核心均归位于 `air_hockey/` 包内，**视觉核心不依赖 `sim_gui/` 目录**：

```text
Camera -> VisionRuntime
            -> Detector
            -> Tracker
            -> KalmanFilter
            -> CameraGeometry
            -> TrajectoryPredictor
            -> AirHockeyAI
            -> PlcControlAdapter (可选)
```

> *注：仿真端（`sim_gui/`）复用同一套 `physics` / `ai` / `prediction` / `game_state` 和 `air_hockey/control`（PLCLink），仅保留独立的 Tkinter GUI 与交互配置。*

### 3. 场地坐标系定义

游戏与实机坐标系采用**各向同性**映射：
- 真实台面墙内 480mm × 880mm 映射为逻辑坐标 `RINK_LEFT..RINK_RIGHT = 36..564`、`RINK_TOP..RINK_BOTTOM = 46..1014`；
- X、Y 轴均为 1 单位 = 480/528 ≈ 0.909mm，球台中线为 `y=530`；
- 保证圆形半径、速度模长、摩擦系数及碰撞距离计算在几何上各向同性。

### 4. 统一数据契约（`air_hockey/game_state.py`）

| 数据结构 | 核心职责 |
|---|---|
| `CurlingState` | 统一冰壶状态：`x/y`（坐标）、`vx/vy`（速度）、`timestamp`、`confidence`、`radius` |
| `StoneState` | `CurlingState` + `tracking_state`（视觉追踪路径状态） |
| `GameState` | AI 决策快照：球槌位置 + 冰壶状态 + 开球/难度等 |
| `PredictionState` | 预测结果：`trajectory` / `endpoint` / `duration` / `source_state` |

---

## ⚡ 快速复现与运行 (Quick Start)

### PLC 连接前核对

本项目按 **S7-1500T（CPU 1511T-1 PN，项目22）** 编写。连接前请对照 [交接手册中的数据块与握手说明](HANDOFF.md#数据块与握手) 核实在线工程。Python 不自动识别协议版本。现场回零模式由 PLC 决定，项目22 预期 `MC_Home Mode=3`，回零可能移动轴。

- 主入口 `main.py` 的 PLC 通信默认 100 Hz，终点死区为 1.5 mm。单轴定位和直线插补共用同一目标块。视觉窗口按 `m` 切换模式，未选或冲突时程序仍可能发目标。
- 不传 `--plc` 时不连接设备。`--sim --plc` 会连接实际 PLC。视觉模式的 `--plc --dry-run` 仍写心跳，退出时尝试撤销使能。
- [协议常量](air_hockey/control/protocol.py) 和 [数据读写](air_hockey/control/interface.py) 描述当前上位机行为。历史网络测试未验证完整的项目22 布局。

### 1. 标定与运行命令

统一通过根目录入口 `main.py` 启动：

```bash
# 1. 相机内参标定 (棋盘格)
python3 air_hockey/tools/calibrate_camera.py --cols 10 --rows 7 --square-size 25 --output calibration/camera_calibration.npz

# 2. 球台四角单应性标定
python3 air_hockey/tools/calibrate_table.py --output calibration/table_homography.npz

# 3. 启动实时视觉演示（Camera -> Detection -> AI）
python3 main.py

# 4. 启动虚拟仿真对战游戏（无摄像头纯软件算法验证）
python3 main.py --sim

# 5. 无窗口的相机采集与视觉处理基准
python3 main.py --headless --benchmark-seconds 30 --perf-json benchmark.json

# 6. 联动西门子 S7-1500T 实机对弈
python3 -u main.py --plc 192.168.0.64 --record play.json
```

### 2. 实机现场调试辅助工具

```bash
# 离线打印五点坐标映射，不连接设备
python3 air_hockey/tools/probe_rally_points.py --dry-run

# 不开相机的人工五点对齐与电机行程测试
python3 air_hockey/tools/probe_rally_points.py --plc 192.168.0.64

# 联机预演，记录目标但不下发，仍写心跳且退出时尝试撤销使能
python3 -u main.py --plc 192.168.0.64 --dry-run --record shadow.json

# 无摄像头运动仿真与控制评估
python3 air_hockey/simulation/run_simulation.py
python3 air_hockey/evaluation/run_evaluation.py --runs 20 --noise 0 --seed 42 --compare-estimators

# 全量自动化回归测试
python3 tests/run_tests.py
```

#### 实时延迟补偿和拦截评估

视觉模式在球槌速度估计开启时默认补偿延迟。程序在 AI 决策前计算帧读出后的耗时，加上目标发布到 PLC 写完序号的近期中位数（近 3 秒最多 31 条，暂无样本时用半个通信周期，无 PLC 时为零）。程序保留原帧时间戳和目标有效期。可用 `--perf-json` 查看 `stages_ms.control_delay_ms` 的分布。

- `--extra-delay-ms N` 补入曝光到读帧、PLC 写完到轴开始响应等未测时间的合计值，默认 0。请按现场测量设置，避免重复加入通信时间、起步位移和球槌行程。
- 总补偿最多 100 ms。迎击窗口使用总补偿，追球时还会按横向速度限制补偿时间，给 X 轴对齐留出一半进入容差。防守线交点仍由整条轨迹计算。
- `--no-delay-compensation` 关闭时间补偿，保留球槌移动提前量。`--mallet-speed 0` 同时关闭两者。
- 实时预测保留前 0.6 秒的物理微步供 AI 复用，录像继续保存原采样轨迹。相机有新帧就通知处理线程，处理落后时只取最新帧。

以下命令在本机进行离线对照实验，无需相机和 PLC。

```bash
python3 -m air_hockey.evaluation.interception --runs 10 --seed 200 --delays 0 30 60 100 --json interception.json
```

每个延迟分别开关补偿，使用相同噪声测试 10 种来球，包括直射、斜射、左右弹墙、门柱和短时遮挡。用 `--speed` 设置单轴速度（场地单位/秒），用 `--noise` 设置位置噪声标准差（场地单位）。延迟按 10 ms 递增，范围 0 到 100 ms。JSON 记录每次首次接触时间和漏接距离。场景标签按无球槌时的自由轨迹划分。

模型按 100 Hz 采样，以双单轴恒速上限执行延迟目标。球心与槌心距离不超过两者半径之和即算接触。模型没有模拟电机加减速、PLC 握手、真实图像误检和接触后的反弹，接触率不能直接当作实机守门成功率。

### 3. Windows 原生环境安装与运行

推荐使用 **64 位 Python 3.10 ~ 3.12**（官方安装包，勾选 `tcl/tk and IDLE`）。Windows 上默认使用 OpenCV（`CAP_DSHOW` + `MJPG`）采集并输出 BGR 帧，PLC 复用 `python-snap7` 3.x 纯 Python 协议栈，无需手动放置 `snap7.dll`。

```powershell
# 安装依赖
pip install -r requirements.txt

# 1. 实测相机采集 FPS（建议固定传入 --device 索引，避免笔记本自带摄像头抢占 0）
python air_hockey/tools/probe_camera.py --backend dshow --device 0 --benchmark --duration 10

# 2. 相机内参标定与球台四点 Homography 标定
python air_hockey/tools/calibrate_camera.py --backend dshow --device 0 --cols 10 --rows 7 --square-size 25
python air_hockey/tools/calibrate_table.py --backend dshow --device 0

# 3. 启动实时视觉演示 / 实机 PLC 预演
python main.py --camera-backend dshow --camera-device 0
python -u main.py --camera-backend dshow --camera-device 0 --plc 192.168.0.64 --dry-run

# 4. 自动化回归测试
python tests/run_tests.py
```

> 说明：Windows 默认系统时钟粒度为 15.6 ms；`PLCLink` 工作线程运行期间会自动通过 `winmm.timeBeginPeriod(1)` 提精并在退出时恢复，确保 100 Hz 通信节奏。`python-snap7` 版本已在 `requirements.txt` 中锁定，连实机前建议先用 `--dry-run` 核对心跳位读写。

### 4. Jetson 部署与硬件解码

现场 Xavier NX 使用 L4T R35.6.5、系统 Python 3.8.10、NumPy 1.17.4、OpenCV 4.5.4、GStreamer 1.16.3 和 PyGObject 3.36.0。图形界面依赖 Tkinter，PLC 通信使用已验证的 `python-snap7` 1.3。

在已配置的现场 Jetson 上，可从 SSH 运行以下命令。启动器会选中工业 USB 相机，图形窗口显示在 Jetson 的桌面上。

```bash
~/.local/bin/graduation --sim
~/.local/bin/graduation
```

新部署可在 Jetson 桌面终端直接运行 `python3 main.py`。有多台相机时，建议用 `--camera-device` 指定 `/dev/v4l/by-id/` 下对应的采集设备。GStreamer 仅使用 Jetson NVIDIA 硬解插件（`nvv4l2decoder`、`nvvidconv`）。相机位置或球台几何有变化时，应重新标定。

现场 45 秒无窗口测试平均采集 182 FPS、处理 132 FPS。200 FPS 是相机的协商规格，性能报告中的采集和处理速率均来自实测。详情见 [Jetson 现场部署复核](docs/Jetson系统.md#2026-12-09-现场部署复核)。

Jetson 上视觉模式默认使用 2 个 OpenCV 并行线程。现场开启预览和自动录制、未连接 PLC 的四次短测中，2 线程实际处理 122–123 FPS，6 线程处理 113–117 FPS。可用 `--opencv-threads N` 临时覆盖。实际线程数会写入终端日志。

### 5. 自动保存诊断数据

用 `python3 main.py --diagnostics` 启动项目，每次运行会在 `runs/diagnostics/` 新建一个目录。视觉模式保存终端日志、逐帧数据、PLC 反馈（连接时）和性能统计。加 `--sim` 时改为记录仿真状态。正常结束后，`summary.json` 汇总帧率、跳帧和 PLC 事件。

视觉窗口模式会录制带识别标注的相机预览。仿真在 X11 下通过 GStreamer 录制项目窗口。用 `--no-diagnostics-video` 只保存数据，用 `--headless` 跑无窗口测试。在 Jetson 上，通过 `python3 main.py` 或已配置的 `~/.local/bin/graduation` 启动时，默认开启自动记录。用 `--no-diagnostics` 临时停用。

日志和帧数据使用主机单调时间。`preview-timestamps.jsonl` 把相机预览视频中的帧对齐到视觉记录。`screen-start.json` 保存仿真录像进程的启动时间，可用来近似对齐录像与日志。

---

## 💡 核心技术与系统实现 (Core Implementation)

1. **高速图像采集**：GStreamer 原生 appsink 解码 + 线程安全单帧覆盖缓存；不以请求/协商 FPS 替代实测帧率。
2. **目标检测与动态局部 ROI**：HSV 颜色阈值 + 面积/半径/圆形度几何筛选，基于上一帧预测位置的动态 ROI 降低计算量，输出统一 `CurlingState`。
3. **单目标追踪**：原始像素坐标下的常速关联与漏检维持，负责目标关联与动态 ROI 预测。
4. **卡尔曼状态估计**：实时默认使用墙碰撞感知模型（`[px, py, vx, vy]`），并启用机动检测：归一化新息平方超过门限时从最近两次观测拟合速度。仿真中被击打后 50ms 内速度估计收敛到 92%（传统滤波需 420ms）。
5. **坐标系几何映射**：`raw → undistorted → table` 三层解耦；支持**球台四点 Homography**（透视校正），速度采用空间微元有限差分换算。
6. **微步物理轨迹预测**：微步积分处理摩擦阻尼、边墙弹性碰撞、门柱圆弧反弹与进球穿透判定；视觉、仿真、AI 共用同一物理预测核心。
7. **AI 智能防守与对弈决策**：实时模式复用预测轨迹计算门线截距；身后球按侧移、后退、对齐、击球分段回收，杜绝自家门乌龙。
8. **PLC 通信与安全互锁**：按项目22 的 DB1/DB18 布局读写。后台线程检查授权、心跳、轴状态和目标时效，先写 LREAL 目标块，再写 DINT 序号。序号确认与轴到位分别判断。

---

## 📊 实验数据与统一日志格式 (Experiments & Logs)

通过 `--record <path>` 选项可流式落盘版本化（Version 4）的结构化 JSON 运行实验记录：

```json
{
  "format": "curling_recording", "version": 4, "source": "runtime", "meta": {...},
  "frames": [
    {
      "index": 0, "timestamp": 1.0, "fps": 59.8,
      "curling_state": {"x":0,"y":0,"vx":0,"vy":0,"timestamp":0,"confidence":0,"radius":0},
      "prediction": {"trajectory":[[x,y],...],"endpoint":[x,y],"duration":0,"source_state":{...}},
      "ai_decision": {"target_x":0,"target_y":0,"stalled_stone_phase":"idle","reaction_timer":0},
      "plc_request": {"target_x":0,"target_y":0,"timestamp":0}
    }
  ]
}
```

- 后台写入队列最多等待 256 帧。队列满时跳过新来的帧，运行统计和退出日志会报告累计缺帧数。
- 后台逐帧写入带 `fcntl.flock` 进程锁保护的 `.journal` 临时文件。异常退出后可用 `RuntimeRecorder.recover('run.json')` 恢复日志里的完整帧。

---

## 📁 项目工程目录 (Project Structure)

```text
Graduation/
├── main.py                     # 统一命令行入口：参数解析与实时/仿真/测试调度
├── HANDOFF.md                  # 现场调试与技术交接手册
├── air_hockey/                 # 核心算法与系统闭环包
│   ├── game_state.py           # 共享数据契约（CurlingState / StoneState / GameState）
│   ├── core_config.py          # 场地几何、动力学参数、难度等级配置
│   ├── physics.py              # StoneMotion 物理仿真与碰撞模型
│   ├── ai.py                   # AI 攻防决策引擎
│   ├── camera/                 # 采集层（GStreamer / 最新帧缓存 / FPS 统计）
│   ├── vision/                 # 目标检测 + 追踪 + 坐标几何映射
│   ├── estimation/             # 状态估计与机动检测卡尔曼滤波
│   ├── prediction/             # 微步物理轨迹预测核心 (TrajectoryPredictor)
│   ├── control/                # PLC 闭环：协议封装、行程限幅、PLCLink 周期通讯
│   ├── recording/              # 结构化运行实验日志记录器
│   ├── simulation/             # 纯软件运动仿真引擎
│   ├── evaluation/             # 多场景误差量化评估工具
│   ├── calibration/            # 相机内参标定与去畸变模块
│   ├── app/                    # 实时运行调度、回合控制与渲染预览
│   └── tools/                  # 标定辅助与硬件诊断工具
├── calibration/                # 相机内参与球台单应性矩阵存储目录
├── sim_gui/                    # 独立桌面仿真 GUI
├── docs/                       # 硬件选型、平台调研与历史交接文档
└── tests/                      # 自动化单元测试套件
```

---

## 🎯 课题研究进展与展望 (Roadmap)

### 已完成工作
* [x] Jetson / Linux GStreamer 高帧率相机采集后端
* [x] HSV 阈值与几何约束快速目标检测与动态局部 ROI 加速
* [x] 原始像素单目标常速追踪与漏检维持
* [x] **卡尔曼滤波状态估计层**（常量速度模型 + 机动门限检测）
* [x] 单目内参标定与**球台四点 Homography 透视校正**
* [x] 视觉、仿真、AI 三端统一的微步物理轨迹预测核心
* [x] 西门子 S7-1500T DB1/DB18 闭环控制与安全限幅机制
* [x] 桌面仿真环境、多组实验评估与统一日志容灾记录器
* [x] 自动化功能回归测试套件

### 后续展望与改进方向
* [ ] **实台物理参数辨识**：在真实气浮台采集滑行与反弹数据，进一步精细拟合摩擦与恢复系数。
* [ ] **视觉 AI → PLC 实机深度调优**：持续优化通信往返延迟与机械运动加速度参数。
* [ ] **多目标协同跟踪**：拓展为多个冰壶与击球槌的同场识别与追踪。

---

## 📑 技术交接与开发文档 (Handoff & Docs)

- **现场调试与状态交接手册**：[HANDOFF.md](HANDOFF.md)
- **底层模块接口与几何推导**：[docs/archive/交接文档-2026-10-10.md](docs/archive/交接文档-2026-10-10.md)
- **Jetson Xavier NX 硬件平台调研报告**：[docs/Jetson系统.md](docs/Jetson系统.md)

---

## 📄 开源许可证与版权声明 (License)

本项目为毕业设计学术与工程研究课题成果。版权归属原作者所有，代码仅供学术交流与非商业研究使用。
