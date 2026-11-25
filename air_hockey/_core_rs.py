"""ctypes C-ABI wrapper for the Rust acceleration library (Python 3.8+ compatible)."""

from __future__ import annotations

import ctypes
import platform
import sys
import threading
from pathlib import Path
from typing import Sequence

_NATIVE_DIR = Path(__file__).resolve().parent / "native"
_MODEL_CODES = {
    "constant_velocity": 0,
    "friction": 1,
    "collision_aware": 2,
}


def _find_library() -> Path | None:
    arch = platform.machine().lower() or "unknown"
    if sys.platform == "darwin":
        ext = "dylib"
    elif sys.platform == "win32":
        ext = "dll"
    else:
        ext = "so"
    candidate = _NATIVE_DIR / f"lib_core_rs_{arch}.{ext}"
    if candidate.is_file():
        return candidate
    return None


def _load_lib():
    path = _find_library()
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
    except OSError:
        return None

    c_double_p = ctypes.POINTER(ctypes.c_double)
    c_size_p = ctypes.POINTER(ctypes.c_size_t)
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.ah_predict_trajectory.argtypes = [
        ctypes.c_double,  # x
        ctypes.c_double,  # y
        ctypes.c_double,  # vx
        ctypes.c_double,  # vy
        ctypes.c_double,  # target_vx
        ctypes.c_double,  # target_vy
        ctypes.c_int,     # response_active
        c_double_p,       # obstacles_xy
        ctypes.c_size_t,  # num_obstacles
        ctypes.c_double,  # obstacle_radius
        ctypes.c_double,  # substep
        ctypes.c_double,  # point_interval
        ctypes.c_size_t,  # max_simulation_steps
        ctypes.c_double,  # stop_speed
        c_double_p,       # cfg_ptr
        c_double_p,       # out_traj_xy
        ctypes.c_size_t,  # max_out_pts
        c_size_p,         # out_len
        c_double_p,       # out_end_x
        c_double_p,       # out_end_y
        c_double_p,       # out_duration
    ]
    lib.ah_predict_trajectory.restype = ctypes.c_int

    lib.ah_kalman_advance_inplace.argtypes = [
        c_double_p,       # x_ptr
        c_double_p,       # p_ptr
        ctypes.c_double,  # dt
        ctypes.c_int,     # model_code
        ctypes.c_int,     # friction_started
        ctypes.c_double,  # accel_noise
        c_double_p,       # cfg_ptr
    ]
    lib.ah_kalman_advance_inplace.restype = ctypes.c_int

    lib.ah_kalman_update_inplace.argtypes = [
        c_double_p,       # x_ptr
        c_double_p,       # p_ptr
        ctypes.c_double,  # mx
        ctypes.c_double,  # my
        ctypes.c_double,  # dt
        ctypes.c_double,  # timestamp
        ctypes.c_int,     # has_prev_meas
        ctypes.c_double,  # pmx
        ctypes.c_double,  # pmy
        ctypes.c_double,  # pm_ts
        ctypes.c_int,     # model_code
        ctypes.c_int,     # friction_started
        ctypes.c_double,  # meas_noise
        ctypes.c_double,  # accel_noise
        ctypes.c_double,  # init_vel_var
        ctypes.c_int,     # has_gate
        ctypes.c_double,  # gate
        c_double_p,       # cfg_ptr
    ]
    lib.ah_kalman_update_inplace.restype = ctypes.c_int

    lib.ah_fused_hsv_threshold.argtypes = [
        c_uint8_p,        # img_ptr
        ctypes.c_size_t,  # img_h
        ctypes.c_size_t,  # img_w
        ctypes.c_size_t,  # channels
        ctypes.c_ssize_t, # img_row_stride
        ctypes.c_ssize_t, # img_col_stride
        ctypes.c_ssize_t, # img_ch_stride
        c_uint8_p,        # mask_ptr
        ctypes.c_size_t,  # out_h
        ctypes.c_size_t,  # out_w
        ctypes.c_ssize_t, # mask_row_stride
        ctypes.c_ssize_t, # mask_col_stride
        ctypes.c_uint8,   # lh
        ctypes.c_uint8,   # ls
        ctypes.c_uint8,   # lv
        ctypes.c_uint8,   # uh
        ctypes.c_uint8,   # us
        ctypes.c_uint8,   # uv
        ctypes.c_size_t,  # step
    ]
    lib.ah_fused_hsv_threshold.restype = ctypes.c_int

    return lib


_LIB = _load_lib()
AVAILABLE: bool = _LIB is not None

_CfgArray18 = ctypes.c_double * 18
_traj_local = threading.local()


def _get_traj_scratch(min_pts: int):
    buf = getattr(_traj_local, "buf", None)
    cap = getattr(_traj_local, "cap", 0)
    if buf is None or cap < min_pts:
        cap = max(256, min_pts)
        buf = (ctypes.c_double * (cap * 2))()
        _traj_local.buf = buf
        _traj_local.cap = cap
    return buf, cap


def predict_trajectory(
    x: float,
    y: float,
    vx: float,
    vy: float,
    target_vx: float,
    target_vy: float,
    response_active: bool,
    obstacles: Sequence[tuple[float, float]],
    obstacle_radius: float,
    substep: float,
    point_interval: float,
    max_simulation_steps: int,
    stop_speed: float,
    cfg_tuple: Sequence[float],
) -> tuple[list[tuple[float, float]], tuple[float, float], float]:
    assert _LIB is not None
    cfg_arr = _CfgArray18(*cfg_tuple)
    num_obs = len(obstacles)
    if num_obs > 0:
        obs_arr = (ctypes.c_double * (num_obs * 2))()
        for i, (ox, oy) in enumerate(obstacles):
            obs_arr[i * 2] = ox
            obs_arr[i * 2 + 1] = oy
        obs_ptr = ctypes.cast(obs_arr, ctypes.POINTER(ctypes.c_double))
    else:
        obs_ptr = ctypes.POINTER(ctypes.c_double)()

    out_len = ctypes.c_size_t(0)
    out_end_x = ctypes.c_double(0.0)
    out_end_y = ctypes.c_double(0.0)
    out_duration = ctypes.c_double(0.0)

    needed = max(256, int(max_simulation_steps * substep / max(point_interval, 1e-6)) + 32)
    while True:
        buf, cap = _get_traj_scratch(needed)
        rc = _LIB.ah_predict_trajectory(
            x,
            y,
            vx,
            vy,
            target_vx,
            target_vy,
            1 if response_active else 0,
            obs_ptr,
            num_obs,
            obstacle_radius,
            substep,
            point_interval,
            max_simulation_steps,
            stop_speed,
            cfg_arr,
            buf,
            cap,
            ctypes.byref(out_len),
            ctypes.byref(out_end_x),
            ctypes.byref(out_end_y),
            ctypes.byref(out_duration),
        )
        if rc == -2:
            needed = cap * 2
            continue
        if rc == -1:
            raise RuntimeError(
                f"prediction exceeded max_simulation_steps={max_simulation_steps} before reaching a terminal state"
            )
        if rc != 0:
            raise RuntimeError(f"ah_predict_trajectory failed with code {rc}")
        break

    n = out_len.value
    trajectory = [(buf[i * 2], buf[i * 2 + 1]) for i in range(n)]
    return trajectory, (out_end_x.value, out_end_y.value), out_duration.value


def kalman_advance_inplace(
    x_arr,
    p_arr,
    dt: float,
    motion_model: str,
    friction_started: bool,
    accel_noise: float,
    cfg_tuple: Sequence[float],
) -> bool:
    assert _LIB is not None
    model_code = _MODEL_CODES[motion_model]
    cfg_arr = _CfgArray18(*cfg_tuple)
    rc = _LIB.ah_kalman_advance_inplace(
        x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dt,
        model_code,
        1 if friction_started else 0,
        accel_noise,
        cfg_arr,
    )
    if rc < 0:
        raise ValueError(f"ah_kalman_advance_inplace failed with code {rc}")
    return bool(rc)


def kalman_update_inplace(
    x_arr,
    p_arr,
    mx: float,
    my: float,
    dt: float,
    timestamp: float,
    prev_meas,
    motion_model: str,
    friction_started: bool,
    meas_noise: float,
    accel_noise: float,
    init_vel_var: float,
    maneuver_gate,
    cfg_tuple: Sequence[float],
) -> bool:
    assert _LIB is not None
    model_code = _MODEL_CODES[motion_model]
    cfg_arr = _CfgArray18(*cfg_tuple)
    if prev_meas is not None:
        has_prev = 1
        pmx, pmy, pm_ts = prev_meas
    else:
        has_prev = 0
        pmx = pmy = pm_ts = 0.0
    if maneuver_gate is not None:
        has_gate = 1
        gate = float(maneuver_gate)
    else:
        has_gate = 0
        gate = 0.0
    rc = _LIB.ah_kalman_update_inplace(
        x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mx,
        my,
        dt,
        timestamp,
        has_prev,
        pmx,
        pmy,
        pm_ts,
        model_code,
        1 if friction_started else 0,
        meas_noise,
        accel_noise,
        init_vel_var,
        has_gate,
        gate,
        cfg_arr,
    )
    if rc == -1:
        raise ValueError("singular innovation covariance S")
    if rc < 0:
        raise ValueError(f"ah_kalman_update_inplace failed with code {rc}")
    return bool(rc)


def fused_hsv_threshold(
    image,
    out_mask,
    lower: tuple[int, int, int],
    upper: tuple[int, int, int],
    step: int,
) -> None:
    assert _LIB is not None
    img_h, img_w, channels = image.shape
    out_h, out_w = out_mask.shape
    rc = _LIB.ah_fused_hsv_threshold(
        image.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        img_h,
        img_w,
        channels,
        image.strides[0],
        image.strides[1],
        image.strides[2],
        out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_h,
        out_w,
        out_mask.strides[0],
        out_mask.strides[1],
        lower[0],
        lower[1],
        lower[2],
        upper[0],
        upper[1],
        upper[2],
        step,
    )
    if rc != 0:
        raise ValueError(f"ah_fused_hsv_threshold failed with code {rc}")
