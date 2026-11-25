#[derive(Clone, Copy)]
pub struct PhysicsConfig {
    pub rink_left: f64,
    pub rink_right: f64,
    pub rink_top: f64,
    pub rink_bottom: f64,
    pub rink_center_x: f64,
    pub rink_center_y: f64,
    pub goal_left: f64,
    pub goal_right: f64,
    pub stone_radius: f64,
    pub goal_post_radius: f64,
    pub max_stone_speed: f64,
    pub friction_decel: f64,
    pub wall_restitution: f64,
    pub wall_tangent_retention: f64,
    pub goal_post_restitution: f64,
    pub min_wall_bounce_speed: f64,
    pub response_accel: f64,
    pub collision_epsilon: f64,
}

pub type ConfigTuple = [f64; 18];

impl From<&[f64; 18]> for PhysicsConfig {
    fn from(t: &[f64; 18]) -> Self {
        Self {
            rink_left: t[0],
            rink_right: t[1],
            rink_top: t[2],
            rink_bottom: t[3],
            rink_center_x: t[4],
            rink_center_y: t[5],
            goal_left: t[6],
            goal_right: t[7],
            stone_radius: t[8],
            goal_post_radius: t[9],
            max_stone_speed: t[10],
            friction_decel: t[11],
            wall_restitution: t[12],
            wall_tangent_retention: t[13],
            goal_post_restitution: t[14],
            min_wall_bounce_speed: t[15],
            response_accel: t[16],
            collision_epsilon: t[17],
        }
    }
}

impl From<ConfigTuple> for PhysicsConfig {
    fn from(t: ConfigTuple) -> Self {
        Self {
            rink_left: t[0],
            rink_right: t[1],
            rink_top: t[2],
            rink_bottom: t[3],
            rink_center_x: t[4],
            rink_center_y: t[5],
            goal_left: t[6],
            goal_right: t[7],
            stone_radius: t[8],
            goal_post_radius: t[9],
            max_stone_speed: t[10],
            friction_decel: t[11],
            wall_restitution: t[12],
            wall_tangent_retention: t[13],
            goal_post_restitution: t[14],
            min_wall_bounce_speed: t[15],
            response_accel: t[16],
            collision_epsilon: t[17],
        }
    }
}

#[inline]
pub fn apply_friction_velocity(vx: f64, vy: f64, dt: f64, cfg: &PhysicsConfig) -> (f64, f64) {
    let speed = vx.hypot(vy);
    let new_speed = (speed - cfg.friction_decel * dt).max(0.0);
    if speed <= 1e-9 || new_speed <= 1e-9 {
        return (0.0, 0.0);
    }
    let scale = new_speed / speed;
    (vx * scale, vy * scale)
}

#[inline]
pub fn stone_inside_goal_mouth(x: f64, cfg: &PhysicsConfig) -> bool {
    cfg.goal_left + cfg.stone_radius < x && x < cfg.goal_right - cfg.stone_radius
}

#[inline]
pub fn resolve_wall_axis(
    mut position: f64,
    velocity: f64,
    lower: f64,
    upper: f64,
    cfg: &PhysicsConfig,
) -> (f64, f64, bool) {
    let eps = cfg.collision_epsilon;
    let bounced;
    if position < lower - eps {
        position = lower;
        bounced = velocity < -eps;
    } else if position > upper + eps {
        position = upper;
        bounced = velocity > eps;
    } else if position <= lower + eps && velocity < -eps {
        position = lower;
        bounced = true;
    } else if position >= upper - eps && velocity > eps {
        position = upper;
        bounced = true;
    } else {
        bounced = false;
    }
    let out_v = if bounced {
        -velocity * cfg.wall_restitution
    } else {
        velocity
    };
    (position, out_v, bounced)
}

#[inline]
fn circle_post_contact(
    circle_x: f64,
    circle_y: f64,
    post_x: f64,
    post_y: f64,
    minimum_distance: f64,
    cfg: &PhysicsConfig,
) -> Option<(f64, f64, f64)> {
    let dx = circle_x - post_x;
    let dy = circle_y - post_y;
    let distance_sq = dx * dx + dy * dy;
    if distance_sq >= minimum_distance * minimum_distance {
        return None;
    }
    if distance_sq > cfg.collision_epsilon {
        let distance = distance_sq.sqrt();
        return Some((distance, dx / distance, dy / distance));
    }
    let nx = cfg.rink_center_x - post_x;
    let ny = cfg.rink_center_y - post_y;
    let length = nx.hypot(ny);
    if length <= cfg.collision_epsilon {
        return Some((0.0, 0.0, 1.0));
    }
    Some((0.0, nx / length, ny / length))
}

#[inline]
fn bounce_off_post(
    x: f64,
    y: f64,
    mut vx: f64,
    mut vy: f64,
    post_x: f64,
    post_y: f64,
    minimum_distance: f64,
    cfg: &PhysicsConfig,
) -> Option<(f64, f64, f64, f64, bool)> {
    let (_distance, nx, ny) = circle_post_contact(x, y, post_x, post_y, minimum_distance, cfg)?;
    let normal_speed = vx * nx + vy * ny;
    let bounced = normal_speed < 0.0;
    if bounced {
        let impulse = (1.0 + cfg.goal_post_restitution) * normal_speed;
        vx -= impulse * nx;
        vy -= impulse * ny;
    }
    Some((
        post_x + nx * minimum_distance,
        post_y + ny * minimum_distance,
        vx,
        vy,
        bounced,
    ))
}

#[derive(Clone, Copy)]
pub struct StoneMotion {
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub target_vx: f64,
    pub target_vy: f64,
    pub response_active: bool,
}

impl StoneMotion {
    #[inline]
    pub fn limited_velocity(vx: f64, vy: f64, cfg: &PhysicsConfig) -> (f64, f64) {
        let speed = vx.hypot(vy);
        if speed <= cfg.max_stone_speed {
            return (vx, vy);
        }
        let scale = cfg.max_stone_speed / speed;
        (vx * scale, vy * scale)
    }

    #[inline]
    fn collision_velocity(&self) -> (f64, f64) {
        if self.response_active && self.target_vx.hypot(self.target_vy) > 1e-9 {
            (self.target_vx, self.target_vy)
        } else {
            (self.vx, self.vy)
        }
    }

    #[inline]
    fn set_immediate_velocity(&mut self, vx: f64, vy: f64, cfg: &PhysicsConfig) {
        let (lvx, lvy) = Self::limited_velocity(vx, vy, cfg);
        self.vx = lvx;
        self.vy = lvy;
        self.target_vx = lvx;
        self.target_vy = lvy;
        self.response_active = false;
    }

    #[inline]
    fn set_wall_reflection(
        &mut self,
        vx: f64,
        vy: f64,
        target_vx: f64,
        target_vy: f64,
        cfg: &PhysicsConfig,
    ) {
        let (lvx, lvy) = Self::limited_velocity(vx, vy, cfg);
        self.vx = lvx;
        self.vy = lvy;
        if self.response_active {
            let (tvx, tvy) = Self::limited_velocity(target_vx, target_vy, cfg);
            self.target_vx = tvx;
            self.target_vy = tvy;
            self.response_active = (tvx - lvx).hypot(tvy - lvy) > cfg.collision_epsilon;
        } else {
            self.target_vx = lvx;
            self.target_vy = lvy;
        }
    }

    #[inline]
    fn advance_velocity(&mut self, dt: f64, cfg: &PhysicsConfig) {
        if self.response_active && dt > 0.0 {
            let delta_x = self.target_vx - self.vx;
            let delta_y = self.target_vy - self.vy;
            let delta_speed = delta_x.hypot(delta_y);
            let velocity_step = cfg.response_accel * dt;
            if delta_speed <= velocity_step + 1e-9 {
                self.vx = self.target_vx;
                self.vy = self.target_vy;
                self.response_active = false;
            } else {
                let scale = velocity_step / delta_speed;
                self.vx += delta_x * scale;
                self.vy += delta_y * scale;
            }
        }
        let (mut vx, mut vy) = (self.vx, self.vy);
        let speed = vx.hypot(vy);
        let new_speed = (speed - cfg.friction_decel * dt).max(0.0);
        if speed <= 1e-9 || new_speed <= 1e-9 {
            self.vx = 0.0;
            self.vy = 0.0;
        } else {
            let scale = new_speed / speed;
            vx *= scale;
            vy *= scale;
            if new_speed > cfg.max_stone_speed {
                let max_scale = cfg.max_stone_speed / new_speed;
                vx *= max_scale;
                vy *= max_scale;
            }
            self.vx = vx;
            self.vy = vy;
        }
    }

    #[inline]
    fn resolve_walls(&mut self, cfg: &PhysicsConfig) -> bool {
        let eps = cfg.collision_epsilon;
        let left_limit = cfg.rink_left + cfg.stone_radius;
        let right_limit = cfg.rink_right - cfg.stone_radius;
        let top_limit = cfg.rink_top + cfg.stone_radius;
        let bottom_limit = cfg.rink_bottom - cfg.stone_radius;

        if left_limit + eps < self.x
            && self.x < right_limit - eps
            && top_limit + eps < self.y
            && self.y < bottom_limit - eps
        {
            return false;
        }

        let (vx, vy) = (self.vx, self.vy);
        let (target_vx, target_vy) = (self.target_vx, self.target_vy);
        let mut reflected_vy = vy;
        let (mut reflected_target_vx, mut reflected_target_vy) = (target_vx, target_vy);

        let (nx, mut reflected_vx, mut bounced) =
            resolve_wall_axis(self.x, vx, left_limit, right_limit, cfg);
        self.x = nx;
        if bounced {
            let (_, rtvx, _) = resolve_wall_axis(self.x, target_vx, left_limit, right_limit, cfg);
            reflected_target_vx = rtvx;
            reflected_vy *= cfg.wall_tangent_retention;
            reflected_target_vy *= cfg.wall_tangent_retention;
        }

        if !stone_inside_goal_mouth(self.x, cfg) {
            let (ny, rvy, y_bounced) =
                resolve_wall_axis(self.y, reflected_vy, top_limit, bottom_limit, cfg);
            self.y = ny;
            reflected_vy = rvy;
            if y_bounced {
                let (_, rtvy, _) =
                    resolve_wall_axis(self.y, reflected_target_vy, top_limit, bottom_limit, cfg);
                reflected_target_vy = rtvy;
                reflected_vx *= cfg.wall_tangent_retention;
                reflected_target_vx *= cfg.wall_tangent_retention;
            }
            bounced = bounced || y_bounced;
        }

        let at_left_or_right = self.x <= left_limit + eps || self.x >= right_limit - eps;
        let at_top_or_bottom = self.y <= top_limit + eps || self.y >= bottom_limit - eps;
        let mut current_speed: Option<f64> = None;
        if at_left_or_right && at_top_or_bottom {
            let cs = vx.hypot(vy);
            current_speed = Some(cs);
            if cs <= eps {
                let dir_x = if self.x <= left_limit + eps { 1.0 } else { -1.0 };
                let dir_y = if self.y <= top_limit + eps { 1.0 } else { -1.0 };
                let comp = cfg.min_wall_bounce_speed / std::f64::consts::SQRT_2;
                reflected_vx = dir_x * comp;
                reflected_vy = dir_y * comp;
                bounced = true;
            } else if bounced {
                let reflected_speed = reflected_vx.hypot(reflected_vy);
                if reflected_speed < cfg.min_wall_bounce_speed {
                    let scale = cfg.min_wall_bounce_speed / reflected_speed;
                    reflected_vx *= scale;
                    reflected_vy *= scale;
                }
            }
        }

        if bounced {
            let cs = current_speed.unwrap_or_else(|| vx.hypot(vy));
            if cs <= eps {
                self.set_immediate_velocity(reflected_vx, reflected_vy, cfg);
            } else {
                self.set_wall_reflection(
                    reflected_vx,
                    reflected_vy,
                    reflected_target_vx,
                    reflected_target_vy,
                    cfg,
                );
            }
        }
        bounced
    }

    #[inline]
    fn resolve_goal_posts(&mut self, cfg: &PhysicsConfig) -> bool {
        let minimum_distance = cfg.stone_radius + cfg.goal_post_radius;
        let y = self.y;
        let top = cfg.rink_top;
        let bottom = cfg.rink_bottom;
        if !((top - minimum_distance < y && y < top + minimum_distance)
            || (bottom - minimum_distance < y && y < bottom + minimum_distance))
        {
            return false;
        }
        let posts = [
            (cfg.goal_left, top),
            (cfg.goal_right, top),
            (cfg.goal_left, bottom),
            (cfg.goal_right, bottom),
        ];
        let mut bounced = false;
        for (post_x, post_y) in posts {
            if (self.y - post_y).abs() >= minimum_distance
                || (self.x - post_x).abs() >= minimum_distance
            {
                continue;
            }
            let (cvx, cvy) = self.collision_velocity();
            if let Some((nx, ny, vx, vy, post_bounce)) =
                bounce_off_post(self.x, self.y, cvx, cvy, post_x, post_y, minimum_distance, cfg)
            {
                self.x = nx;
                self.y = ny;
                if post_bounce {
                    self.set_immediate_velocity(vx, vy, cfg);
                    bounced = true;
                }
            }
        }
        bounced
    }

    #[inline]
    pub fn step(&mut self, dt: f64, cfg: &PhysicsConfig) -> bool {
        if dt == 0.0 {
            return false;
        }
        self.x += self.vx * dt;
        self.y += self.vy * dt;
        let mut bounced = self.resolve_walls(cfg);
        bounced = self.resolve_goal_posts(cfg) || bounced;
        self.advance_velocity(dt, cfg);
        bounced
    }
}

#[inline]
pub fn goal_scorer(motion: &StoneMotion, cfg: &PhysicsConfig) -> bool {
    if !stone_inside_goal_mouth(motion.x, cfg) {
        return false;
    }
    (motion.y + cfg.stone_radius < cfg.rink_top)
        || (motion.y - cfg.stone_radius > cfg.rink_bottom)
}
