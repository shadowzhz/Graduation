"""S7-1500T（CPU 1511T-1 PN，工程 项目22）DB1 / DB18 的变量布局（偏移、位）与 python-snap7 的兼容导入。

[!] 这里的每个偏移都必须和 TIA 里【实际排布】一致 —— 读错偏移会静默返回垃圾值。

snap7 / Areas / WordLen / HAS_SNAP7 由 interface.py、link.py 通过 `protocol.xxx`
模块属性访问（不要 from-import），测试用 patch.multiple(protocol, ...) 换成内存传输。
"""

try:
    import snap7
    try:
        from snap7.type import Areas, S7DataItem, WordLen
    except ModuleNotFoundError as exc:
        if exc.name != "snap7.type":
            raise
        from snap7.types import Areas, S7DataItem, WordLen
    SNAP7_ERROR = ""
except ImportError as exc:
    snap7 = None
    Areas = None
    S7DataItem = None
    WordLen = None
    SNAP7_ERROR = f"PLC 无法加载 python-snap7：{exc}"

HAS_SNAP7 = snap7 is not None

# 入口和界面共享此标识。它描述 Python 预期的布局，不代表已识别在线 CPU。
PLC_PROFILE = "S7-1500T（CPU 1511T-1 PN，项目22）"
PLC_HELP = f"连接 {PLC_PROFILE}，需匹配 DB1/DB18 布局，轴需人工使能"

DB_MOTION = 1
DB_COMM = 18
# 两个 DB 都是 Standard（非优化）布局，偏移按 TIA 排布规则从 项目22 XML（数据块.xml / 通讯块.xml）精确算出：
#   Bool 按位连续排；其他类型从偶数字节开始；Real 4 字节，LReal 8 字节。
#   DB1 共 192 字节，DB18 共 96 字节。
#
# DB1（数据块）
#   0.0~0.7  X轴绝对Done X轴绝对Busy Y轴绝对Done Y轴绝对Busy X复位 Y复位 X启动 Y启动
#   1.0~1.5  X回原点 Y回原点 X使能反馈 Y使能反馈 X回原点完成 Y回原点完成
#   2.0 / 10.0  X/Y轴实时位置 LReal（8 字节）
#   18.0 XY轴直线busy（FC1 网络 8：按当前模式汇总直线插补或双单轴 Busy）
#   20.0 XY轴直线绝对 Array[1..4] of LReal（32 字节；X=[1]@20，Y=[3]@36）
#   52.0 XY轴直线绝对buffermode DInt（4 字节；MC_MoveLinearAbsolute 仅支持 1/2/5，用 5=Blending 高速混合，单轴模式忽略）
#   140.2 停止所有运动触发  140.3 XY系统复位  140.4 通信丢失锁存
#   142.0 指令序号 DInt   146.0 上次序号 DInt
#   190.0 气缸启动   190.1 直线插补启动   190.2 单绝对值启动
MOTION_CMD_BYTE = 0
HOMING_BYTE = 1
AXIS_ENABLE_BITS = {"x": 6, "y": 7}
AXIS_RESET_BITS = {"x": 4, "y": 5}
AXIS_HOME_BITS = {"x": 0, "y": 1}
AXIS_NAMES = ("x", "y")
MOTION_STATUS_BYTE = 1
X_POS_OFFSET = 2
Y_POS_OFFSET = 10
MOTION_BUSY_BYTE = 18
MOTION_BLOCK_START = 20
MOTION_BLOCK_SIZE = 36       # XY轴直线绝对[1..4] (32B) + XY轴直线绝对buffermode (4B)
LINEAR_BUFFER_MODE = 5       # MC_MoveLinearAbsolute 仅支持 1/2/5（不支持 0）；5 = 以较高速度混合
GROUP_CTRL_BYTE = 140
GROUP_STOP_BIT = 2
GROUP_RESET_BIT = 3
GROUP_COMM_LOST_LATCH_BIT = 4
# 序号握手（FC1 网络 5）：Python 先写目标块再写指令序号，PLC 发现序号变了就执行并记到上次序号。
COMM_SEQ_OFFSET = 142
COMM_SEQ_ACK_OFFSET = 146
CYLINDER_BYTE = 190
CYLINDER_START_BIT = 0
MODE_CTRL_BYTE = 190
MODE_LINEAR_BIT = 1          # DB1.190.1 直线插补启动（FC1 网络 6）
MODE_SINGLE_BIT = 2          # DB1.190.2 单绝对值启动（FC1 网络 7）
STATUS_READ_START = 0
STATUS_READ_SIZE = 191       # 覆盖 0..190（含 上次序号@146 与 气缸/模式位@190，DB1 共 192B）

# DB18（通讯块）
#   0.0 Python心跳  0.1 plc心跳  0.2 通信丢失  0.3 轴已就绪  0.4 X轴ERROR
#   2.0 X轴ERRORID Word  4.0 Y轴ERROR  6.0 Y轴ERRORID Word
#   8.0~55.7 冰球/玩家坐标与 X/Y 轴实时速度（6 个 LReal，共 48 字节）
#   56.0 XY轴ErrorDetail.Number UInt  58.3 error  60.0 errorid Word
#   62.0 XY轴ErrorDetail.Reaction DInt  66.0 XY轴.WarningWord DWord
#   70.0 XY轴RemainingDistance LReal  78.0~95.7 mcRemaining / infoData / ret_Val
COMM_READ_START = 0
COMM_READ_SIZE = 96
COMM_BYTE = 0
COMM_HEARTBEAT_BIT = 0
COMM_PLC_HEARTBEAT_BIT = 1
COMM_LINK_LOST_BIT = 2
COMM_AXES_READY_BIT = 3
COMM_X_ERR_BIT = 4
COMM_X_ERRID_OFFSET = 2
COMM_Y_ERR_OFFSET = 4
COMM_Y_ERR_BIT = 0
COMM_Y_ERRID_OFFSET = 6
COMM_KIN_ERROR_OFFSET = 56
COMM_MC_ERR_OFFSET = 58
COMM_MC_ERR_BIT = 3
COMM_MC_ERRID_OFFSET = 60
COMM_KIN_REACTION_OFFSET = 62
COMM_MC_REMAINING_OFFSET = 70
