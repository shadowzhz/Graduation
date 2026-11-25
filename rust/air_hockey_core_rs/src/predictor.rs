use crate::physics::{goal_scorer, PhysicsConfig, StoneMotion};

/// Predict stone trajectory until rest, goal, or obstacle collision.
///
/// Returns:
///   0 on success
///  -1 if max_simulation_steps exceeded
///  -2 if output buffer capacity (`max_out_pts`) is too small
///  -3 if any required pointer is null
#[no_mangle]
pub unsafe extern "C" fn ah_predict_trajectory(
    x: f64,
    y: f64,
    vx: f64,
    vy: f64,
    target_vx: f64,
    target_vy: f64,
    response_active: i32,
    obstacles_xy: *const f64,
    num_obstacles: usize,
    obstacle_radius: f64,
    substep: f64,
    point_interval: f64,
    max_simulation_steps: usize,
    stop_speed: f64,
    cfg_ptr: *const f64,
    out_traj_xy: *mut f64,
    max_out_pts: usize,
    out_len: *mut usize,
    out_end_x: *mut f64,
    out_end_y: *mut f64,
    out_duration: *mut f64,
) -> i32 {
    if cfg_ptr.is_null()
        || out_traj_xy.is_null()
        || out_len.is_null()
        || out_end_x.is_null()
        || out_end_y.is_null()
        || out_duration.is_null()
        || (num_obstacles > 0 && obstacles_xy.is_null())
    {
        return -3;
    }

    let cfg_slice = &*(cfg_ptr as *const [f64; 18]);
    let cfg = PhysicsConfig::from(cfg_slice);

    let (lvx, lvy) = StoneMotion::limited_velocity(vx, vy, &cfg);
    let (ltvx, ltvy) = StoneMotion::limited_velocity(target_vx, target_vy, &cfg);

    let mut motion = StoneMotion {
        x,
        y,
        vx: lvx,
        vy: lvy,
        target_vx: ltvx,
        target_vy: ltvy,
        response_active: response_active != 0,
    };

    let obstacles = if num_obstacles > 0 {
        std::slice::from_raw_parts(obstacles_xy, num_obstacles * 2)
    } else {
        &[]
    };

    let collision_dist_sq = (cfg.stone_radius + obstacle_radius).powi(2);
    let hit_obstacle = |mx: f64, my: f64| -> bool {
        let mut idx = 0;
        while idx < obstacles.len() {
            let dx = mx - obstacles[idx];
            let dy = my - obstacles[idx + 1];
            if dx * dx + dy * dy <= collision_dist_sq {
                return true;
            }
            idx += 2;
        }
        false
    };

    let origin = (motion.x, motion.y);
    let current_speed = motion.vx.hypot(motion.vy);
    let target_speed = motion.target_vx.hypot(motion.target_vy);

    if max_out_pts < 1 {
        return -2;
    }

    let out_buf = std::slice::from_raw_parts_mut(out_traj_xy, max_out_pts * 2);
    out_buf[0] = origin.0;
    out_buf[1] = origin.1;
    let mut count: usize = 1;
    let mut last_pt = origin;

    if goal_scorer(&motion, &cfg)
        || hit_obstacle(motion.x, motion.y)
        || (current_speed <= stop_speed
            && (!motion.response_active || target_speed <= stop_speed))
    {
        *out_len = count;
        *out_end_x = origin.0;
        *out_end_y = origin.1;
        *out_duration = 0.0;
        return 0;
    }

    let push_pt = |pt: (f64, f64), count: &mut usize, last_pt: &mut (f64, f64), out_buf: &mut [f64]| -> bool {
        if *last_pt == pt {
            return true;
        }
        if *count >= max_out_pts {
            return false;
        }
        out_buf[*count * 2] = pt.0;
        out_buf[*count * 2 + 1] = pt.1;
        *count += 1;
        *last_pt = pt;
        true
    };

    let mut sample_elapsed = 0.0_f64;
    let mut duration = 0.0_f64;
    let mut finished = false;

    for _ in 0..max_simulation_steps {
        duration += substep;
        let bounced_this_step = motion.step(substep, &cfg);

        if goal_scorer(&motion, &cfg) {
            if !push_pt((motion.x, motion.y), &mut count, &mut last_pt, out_buf) {
                return -2;
            }
            finished = true;
            break;
        }

        if bounced_this_step {
            if !push_pt((motion.x, motion.y), &mut count, &mut last_pt, out_buf) {
                return -2;
            }
            sample_elapsed = 0.0;
        }

        if num_obstacles > 0 && hit_obstacle(motion.x, motion.y) {
            if !push_pt((motion.x, motion.y), &mut count, &mut last_pt, out_buf) {
                return -2;
            }
            finished = true;
            break;
        }

        let speed = motion.vx.hypot(motion.vy);
        if speed <= stop_speed && !motion.response_active {
            if !push_pt((motion.x, motion.y), &mut count, &mut last_pt, out_buf) {
                return -2;
            }
            finished = true;
            break;
        }

        sample_elapsed += substep;
        if sample_elapsed + 1e-9 >= point_interval {
            sample_elapsed -= point_interval;
            if !push_pt((motion.x, motion.y), &mut count, &mut last_pt, out_buf) {
                return -2;
            }
        }
    }

    if !finished {
        return -1;
    }

    *out_len = count;
    *out_end_x = motion.x;
    *out_end_y = motion.y;
    *out_duration = duration;
    0
}
