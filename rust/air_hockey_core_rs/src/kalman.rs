use crate::physics::{
    apply_friction_velocity, resolve_wall_axis, stone_inside_goal_mouth, PhysicsConfig,
};

type Mat4 = [[f64; 4]; 4];
type Vec4 = [f64; 4];

const MAX_DT: f64 = 0.5;

#[inline]
fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for k in 0..4 {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..4 {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

#[inline]
fn mat4_mul_transpose(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[i][k] * b[j][k];
            }
            out[i][j] = sum;
        }
    }
    out
}

#[inline]
fn mat4_add_inplace(a: &mut Mat4, b: &Mat4) {
    for i in 0..4 {
        for j in 0..4 {
            a[i][j] += b[i][j];
        }
    }
}

#[inline]
fn process_noise(accel_noise: f64, dt: f64) -> Mat4 {
    let var = accel_noise * accel_noise;
    let dt2 = dt * dt;
    let dt3 = dt2 * dt;
    let dt4 = dt2 * dt2;
    let q00 = var * (dt4 / 4.0);
    let q02 = var * (dt3 / 2.0);
    let q22 = var * dt2;
    [
        [q00, 0.0, q02, 0.0],
        [0.0, q00, 0.0, q02],
        [q02, 0.0, q22, 0.0],
        [0.0, q02, 0.0, q22],
    ]
}

#[inline]
fn friction_velocity_jacobian(vx: f64, vy: f64, dt: f64, cfg: &PhysicsConfig) -> [[f64; 2]; 2] {
    let speed = vx.hypot(vy);
    let decel = cfg.friction_decel * dt;
    if speed <= 1e-9 || speed - decel <= 1e-9 {
        return [[0.0, 0.0], [0.0, 0.0]];
    }
    let scale = 1.0 - decel / speed;
    let radial = decel / (speed * speed * speed);
    let off = radial * vx * vy;
    [[scale + radial * vx * vx, off], [off, scale + radial * vy * vy]]
}

#[inline]
fn advance_walls(x: &mut Vec4, p: &mut Mat4, dt: f64, accel_noise: f64, cfg: &PhysicsConfig) {
    let vx_in = x[2];
    let vy_in = x[3];
    let px_raw = x[0] + vx_in * dt;
    let py_raw = x[1] + vy_in * dt;
    let (next_x, mut vx, hit_x) = resolve_wall_axis(
        px_raw,
        vx_in,
        cfg.rink_left + cfg.stone_radius,
        cfg.rink_right - cfg.stone_radius,
        cfg,
    );
    let mut vy = vy_in;
    if hit_x {
        vy *= cfg.wall_tangent_retention;
    }
    let mut next_y = py_raw;
    let mut hit_y = false;
    if !stone_inside_goal_mouth(next_x, cfg) {
        let (ny, rvy, hy) = resolve_wall_axis(
            py_raw,
            vy,
            cfg.rink_top + cfg.stone_radius,
            cfg.rink_bottom - cfg.stone_radius,
            cfg,
        );
        next_y = ny;
        vy = rvy;
        hit_y = hy;
        if hit_y {
            vx *= cfg.wall_tangent_retention;
        }
    }

    let mut transition: Mat4 = [
        [1.0, 0.0, dt, 0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    if hit_x || next_x != px_raw {
        transition[0] = [0.0; 4];
    }
    if hit_y || next_y != py_raw {
        transition[1] = [0.0; 4];
    }
    if hit_x {
        transition[2][2] = -cfg.wall_restitution;
        transition[3][3] *= cfg.wall_tangent_retention;
    }
    if hit_y {
        transition[3][3] *= -cfg.wall_restitution;
        transition[2][2] *= cfg.wall_tangent_retention;
    }
    let jac = friction_velocity_jacobian(vx, vy, dt, cfg);
    let r2 = transition[2];
    let r3 = transition[3];
    for j in 0..4 {
        transition[2][j] = jac[0][0] * r2[j] + jac[0][1] * r3[j];
        transition[3][j] = jac[1][0] * r2[j] + jac[1][1] * r3[j];
    }

    let (next_vx, next_vy) = apply_friction_velocity(vx, vy, dt, cfg);
    *x = [next_x, next_y, next_vx, next_vy];
    let tp = mat4_mul(&transition, p);
    *p = mat4_mul_transpose(&tp, &transition);
    mat4_add_inplace(p, &process_noise(accel_noise, dt));
}

#[inline]
fn advance_state(
    x: &mut Vec4,
    p: &mut Mat4,
    dt: f64,
    model_code: i32,
    friction_started: &mut bool,
    accel_noise: f64,
    cfg: &PhysicsConfig,
) {
    if model_code == 2 && *friction_started && dt > 0.0 {
        advance_walls(x, p, dt, accel_noise, cfg);
        return;
    }
    if (model_code == 1 || model_code == 2) && *friction_started {
        let vx = x[2];
        let vy = x[3];
        let jac = friction_velocity_jacobian(vx, vy, dt, cfg);
        let (next_vx, next_vy) = apply_friction_velocity(vx, vy, dt, cfg);
        let transition: Mat4 = [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, jac[0][0], jac[0][1]],
            [0.0, 0.0, jac[1][0], jac[1][1]],
        ];
        x[0] += vx * dt;
        x[1] += vy * dt;
        x[2] = next_vx;
        x[3] = next_vy;
        let tp = mat4_mul(&transition, p);
        *p = mat4_mul_transpose(&tp, &transition);
        mat4_add_inplace(p, &process_noise(accel_noise, dt));
        return;
    }

    let transition: Mat4 = [
        [1.0, 0.0, dt, 0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    x[0] += x[2] * dt;
    x[1] += x[3] * dt;
    let tp = mat4_mul(&transition, p);
    *p = mat4_mul_transpose(&tp, &transition);
    mat4_add_inplace(p, &process_noise(accel_noise, dt));
    if (model_code == 1 || model_code == 2) && dt > 0.0 {
        *friction_started = true;
    }
}

#[inline]
unsafe fn read_state(x_ptr: *const f64, p_ptr: *const f64) -> (Vec4, Mat4) {
    let xs = std::slice::from_raw_parts(x_ptr, 4);
    let ps = std::slice::from_raw_parts(p_ptr, 16);
    let x = [xs[0], xs[1], xs[2], xs[3]];
    let p = [
        [ps[0], ps[1], ps[2], ps[3]],
        [ps[4], ps[5], ps[6], ps[7]],
        [ps[8], ps[9], ps[10], ps[11]],
        [ps[12], ps[13], ps[14], ps[15]],
    ];
    (x, p)
}

#[inline]
unsafe fn write_state(x_ptr: *mut f64, p_ptr: *mut f64, x: &Vec4, p: &Mat4) {
    let xs = std::slice::from_raw_parts_mut(x_ptr, 4);
    let ps = std::slice::from_raw_parts_mut(p_ptr, 16);
    xs.copy_from_slice(x);
    for i in 0..4 {
        ps[i * 4..i * 4 + 4].copy_from_slice(&p[i]);
    }
}

/// model_code: 0 = constant_velocity, 1 = friction, 2 = collision_aware
/// Returns 0 or 1 for updated friction_started, or -3 on null pointer.
#[no_mangle]
pub unsafe extern "C" fn ah_kalman_advance_inplace(
    x_ptr: *mut f64,
    p_ptr: *mut f64,
    dt: f64,
    model_code: i32,
    friction_started: i32,
    accel_noise: f64,
    cfg_ptr: *const f64,
) -> i32 {
    if x_ptr.is_null() || p_ptr.is_null() || cfg_ptr.is_null() {
        return -3;
    }
    let cfg = PhysicsConfig::from(&*(cfg_ptr as *const [f64; 18]));
    let (mut x, mut p) = read_state(x_ptr, p_ptr);
    let mut fs = friction_started != 0;
    advance_state(&mut x, &mut p, dt, model_code, &mut fs, accel_noise, &cfg);
    write_state(x_ptr, p_ptr, &x, &p);
    if fs { 1 } else { 0 }
}

/// Returns 0 or 1 for updated friction_started, -1 if singular S, -3 on null pointer.
#[no_mangle]
pub unsafe extern "C" fn ah_kalman_update_inplace(
    x_ptr: *mut f64,
    p_ptr: *mut f64,
    mx: f64,
    my: f64,
    dt: f64,
    timestamp: f64,
    has_prev_meas: i32,
    pmx: f64,
    pmy: f64,
    pm_ts: f64,
    model_code: i32,
    friction_started: i32,
    meas_noise: f64,
    accel_noise: f64,
    init_vel_var: f64,
    has_gate: i32,
    gate: f64,
    cfg_ptr: *const f64,
) -> i32 {
    if x_ptr.is_null() || p_ptr.is_null() || cfg_ptr.is_null() {
        return -3;
    }
    let cfg = PhysicsConfig::from(&*(cfg_ptr as *const [f64; 18]));
    let (mut x, mut p) = read_state(x_ptr, p_ptr);
    let mut fs = friction_started != 0;

    advance_state(&mut x, &mut p, dt, model_code, &mut fs, accel_noise, &cfg);

    let r_diag = meas_noise * meas_noise;
    let mut innov0 = mx - x[0];
    let mut innov1 = my - x[1];
    let mut s00 = p[0][0] + r_diag;
    let mut s01 = p[0][1];
    let mut s10 = p[1][0];
    let mut s11 = p[1][1] + r_diag;
    let mut det = s00 * s11 - s01 * s10;
    if det.abs() <= 1e-30 {
        return -1;
    }

    if has_gate != 0 && has_prev_meas != 0 && dt > 0.0 {
        let inv_s00 = s11 / det;
        let inv_s01 = -s01 / det;
        let inv_s10 = -s10 / det;
        let inv_s11 = s00 / det;
        let nis = innov0 * (inv_s00 * innov0 + inv_s01 * innov1)
            + innov1 * (inv_s10 * innov0 + inv_s11 * innov1);
        if nis > gate {
            let measurement_dt = (timestamp - pm_ts).max(0.0).min(MAX_DT);
            x = [pmx, pmy, 0.0, 0.0];
            p = [
                [r_diag, 0.0, 0.0, 0.0],
                [0.0, r_diag, 0.0, 0.0],
                [0.0, 0.0, init_vel_var, 0.0],
                [0.0, 0.0, 0.0, init_vel_var],
            ];
            fs = false;
            advance_state(
                &mut x,
                &mut p,
                measurement_dt,
                model_code,
                &mut fs,
                accel_noise,
                &cfg,
            );
            innov0 = mx - x[0];
            innov1 = my - x[1];
            s00 = p[0][0] + r_diag;
            s01 = p[0][1];
            s10 = p[1][0];
            s11 = p[1][1] + r_diag;
            det = s00 * s11 - s01 * s10;
            if det.abs() <= 1e-30 {
                return -1;
            }
        }
    }

    let inv_s00 = s11 / det;
    let inv_s01 = -s01 / det;
    let inv_s10 = -s10 / det;
    let inv_s11 = s00 / det;

    let mut gain = [[0.0_f64; 2]; 4];
    for i in 0..4 {
        let p0 = p[i][0];
        let p1 = p[i][1];
        gain[i][0] = p0 * inv_s00 + p1 * inv_s10;
        gain[i][1] = p0 * inv_s01 + p1 * inv_s11;
    }

    for i in 0..4 {
        x[i] += gain[i][0] * innov0 + gain[i][1] * innov1;
    }

    let p0_row = p[0];
    let p1_row = p[1];
    for i in 0..4 {
        let g0 = gain[i][0];
        let g1 = gain[i][1];
        for j in 0..4 {
            p[i][j] -= g0 * p0_row[j] + g1 * p1_row[j];
        }
    }

    write_state(x_ptr, p_ptr, &x, &p);
    if fs { 1 } else { 0 }
}
