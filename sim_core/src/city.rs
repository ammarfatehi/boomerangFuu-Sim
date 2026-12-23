//! Level parts of the Street Food and Just Desserts maps: trams and carts on rails, the bull, floors that
//! drop away underfoot and come back, manholes. (Rafts driven by switches are in movers.rs.)
//!
//! MovingObstacleBezier / Cycling / Bull run with MovingObstacle at -15, before discs and players. Their new
//! pose is worked out in `step_paths`, and the wall itself follows in `place_paths` once the discs have run,
//! because queries only see a moved collider after the next Physics2D.SyncTransforms.

use crate::config::{PathMoverDef, Shape};
use crate::geom::signed_distance_shape;
use crate::state::{Player, SimEvent, SimWorld, NUM_PLAYERS};
use rand::Rng;
use std::sync::Arc;

#[derive(Debug, Clone, Default)]
pub struct PathState {
    /// How far along the path (0..1).
    pub t: f32,
    pub x: f32,
    pub y: f32,
    /// Degrees, arena frame.
    pub rot: f32,
    pub vel: (f32, f32),
    /// MovingObstacleBull: speedSlowdown, targetTurn, desiredTurn, turnVelocity, directionTimer.
    pub slow: f32,
    pub turn: f32,
    pub want: f32,
    pub turn_vel: f32,
    pub dir_timer: f32,
    /// Parity: the turn the game drew for the next change of direction.
    pub draw: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrapPhase {
    Idle,
    Warning,
    Falling,
    Respawning,
    Rising,
}

#[derive(Debug, Clone, Copy)]
pub struct TrapState {
    pub phase: TrapPhase,
    pub timer: f32,
    /// On the Floor layer: it can be stood on.
    pub solid: bool,
}

const TRAP_WARNING_S: f32 = 2.5;
const TRAP_FALL_S: f32 = 1.0;
const TRAP_RESPAWN_S: f32 = 4.0;
const TRAP_RISE_S: f32 = 0.5;
const TRAP_SOLID_S: f32 = 0.2;

const MANHOLE_ENTER_S: f32 = 0.5;
const MANHOLE_EXIT_S: f32 = 0.1;
/// Manhole.IsEnterable: this long since anyone went in or came out.
const MANHOLE_COOLDOWN_S: f32 = 0.5;
const MANHOLE_PUSH_R_WU: f32 = 2.5;

/// AnimationCurve.Evaluate on [time, value, inSlope, outSlope] keys.
pub fn eval_curve(keys: &[[f32; 4]], t: f32) -> f32 {
    let (Some(a), Some(b)) = (keys.first(), keys.last()) else { return 0.0 };
    if t <= a[0] {
        return a[1];
    }
    if t >= b[0] {
        return b[1];
    }
    let i = keys.windows(2).position(|w| t < w[1][0]).unwrap_or(0);
    let (k0, k1) = (keys[i], keys[i + 1]);
    let dx = k1[0] - k0[0];
    let u = (t - k0[0]) / dx;
    let (u2, u3) = (u * u, u * u * u);
    (2.0 * u3 - 3.0 * u2 + 1.0) * k0[1] + (u3 - 2.0 * u2 + u) * dx * k0[3] + (3.0 * u2 - 2.0 * u3) * k1[1] + (u3 - u2) * dx * k1[2]
}

/// Mathf.DeltaAngle
fn delta_angle(a: f32, b: f32) -> f32 {
    let d = (b - a).rem_euclid(360.0);
    if d > 180.0 { d - 360.0 } else { d }
}

/// Mathf.LerpAngle
pub fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    a + delta_angle(a, b) * t.clamp(0.0, 1.0)
}

fn path_pose(path: &[[f32; 3]], t: f32) -> [f32; 3] {
    let n = path.len() - 1;
    let f = t.clamp(0.0, 1.0) * n as f32;
    let i = (f as usize).min(n - 1);
    let (a, b, u) = (path[i], path[i + 1], f - i as f32);
    [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, lerp_angle(a[2], b[2], u)]
}

impl Player {
    /// Actor.IsInManhole
    #[inline]
    pub fn in_manhole(&self) -> bool {
        self.manhole != 0
    }

    /// IsStunned || IsInManhole: the pair that refuses walking, dashes, swings and throws.
    #[inline]
    pub fn is_held(&self) -> bool {
        self.stun_timer > 0.0 || self.manhole != 0
    }

    /// Going down a manhole: physicsCollider and pickupCollider are off.
    #[inline]
    pub fn no_body(&self) -> bool {
        self.manhole == 1
    }

    /// Alive with its DamageCollider on. (FinishExitingManhole turns that back on; the shield's is on at the exit.)
    #[inline]
    pub fn can_be_hit(&self) -> bool {
        self.alive && (self.manhole == 0 || (self.manhole == 2 && self.has_powerup(crate::state::PowerUpKind::Shield)))
    }
}

impl SimWorld {
    // ------------------------------------------------------------------ set-up
    pub fn reset_city(&mut self) {
        let a = self.arena.clone();
        self.paths = a
            .path_movers
            .iter()
            .map(|p| PathState { t: p.at_dump, x: p.x, y: p.y, rot: p.rot_deg, slow: 1.0, ..PathState::default() })
            .collect();
        self.traps = vec![TrapState { phase: TrapPhase::Idle, timer: 0.0, solid: true }; a.trap_floors.len()];
        self.manhole_clock = vec![(f32::NEG_INFINITY, f32::NEG_INFINITY); a.manholes.len()];
    }

    /// The trams have been running since the level loaded; the stored pose is the one at GO with four players.
    pub fn run_paths_before_go(&mut self, seconds: f32) {
        if self.paths.is_empty() {
            return;
        }
        let a = self.arena.clone();
        let dt = self.dt;
        for (i, p) in a.path_movers.iter().enumerate() {
            if let Some(b) = &p.bull {
                let rot = self.rng.gen_range(0.0f32..360.0);
                self.paths[i] = PathState { x: b.x, y: b.y, rot, ..PathState::default() };
            } else {
                let four = crate::movers::PRE_GO_BASE_S + crate::movers::PRE_GO_PER_PLAYER_S * 4.0;
                self.paths[i].t = (p.at_dump + (seconds - four) / p.lap_s).rem_euclid(1.0);
            }
        }
        if a.path_movers.iter().any(|p| p.bull.is_some()) {
            for _ in 0..(seconds / dt).round() as u32 {
                self.step_paths(dt);
            }
        } else {
            for (st, p) in self.paths.iter_mut().zip(&a.path_movers) {
                [st.x, st.y, st.rot] = path_pose(&p.path, st.t);
            }
        }
        self.place_paths(false);
    }

    // ------------------------------------------------------------------ trams, carts, the bull
    /// MovingObstacleBezier / Cycling / Bull.FixedUpdate, without moving the walls yet.
    pub fn step_paths(&mut self, dt: f32) {
        if self.paths.is_empty() {
            return;
        }
        let a = self.arena.clone();
        for (i, p) in a.path_movers.iter().enumerate() {
            let (ox, oy) = (self.paths[i].x, self.paths[i].y);
            if p.bull.is_some() {
                self.step_bull(i, p, dt);
            } else {
                let st = &mut self.paths[i];
                st.t += dt / p.lap_s;
                if st.t >= 1.0 {
                    st.t -= 1.0;
                }
                // MovingObstacleCycling starts its next lap from the very first point
                let at = if p.path.len() == 2 && st.t < dt / p.lap_s { 0.0 } else { st.t };
                [st.x, st.y, st.rot] = path_pose(&p.path, at);
            }
            let st = &mut self.paths[i];
            st.vel = ((st.x - ox) / dt, (st.y - oy) / dt);
        }
    }

    fn step_bull(&mut self, i: usize, p: &PathMoverDef, dt: f32) {
        let Some(b) = &p.bull else { return };
        self.paths[i].dir_timer -= dt;
        if self.paths[i].dir_timer <= 0.0 {
            let r = self.rng.gen_range(-1.0f32..=1.0);
            let st = &mut self.paths[i];
            st.want = st.draw.take().unwrap_or(r);
            st.dir_timer = b.interval;
        }
        let st = &mut self.paths[i];
        if st.slow < 1.0 {
            st.slow = (st.slow + dt * b.speed_up_rate).min(1.0);
        }
        let goal = st.turn + delta_angle(st.turn, st.want);
        st.turn = crate::movers::smooth_damp(st.turn, goal, &mut st.turn_vel, b.smooth, dt);
        let v = eval_curve(&b.curve, st.turn.abs()) * b.speed * st.slow;
        st.rot += st.turn * b.turning_speed * dt;
        let (s, c) = st.rot.to_radians().sin_cos();
        let up = (-s, c);
        st.x += v * dt * up.0;
        st.y += v * dt * up.1;
        // KeepInsideRadius
        let (dx, dy) = (b.x - (st.x + v * b.look_ahead * up.0), b.y - (st.y + v * b.look_ahead * up.1));
        if dx.hypot(dy) > b.radius {
            let ang = (up.0 * dy - up.1 * dx).atan2(up.0 * dx + up.1 * dy).to_degrees();
            st.want = (ang / 120.0).clamp(-1.0, 1.0);
        }
    }

    /// Path mover `i`'s wall at its newest pose.
    pub fn path_shape(&self, i: usize) -> Shape {
        let (p, st) = (&self.arena.path_movers[i], &self.paths[i]);
        let (s, c) = (st.rot - p.rot_deg).to_radians().sin_cos();
        self.arena.base.paths[i].posed(p.x, p.y, st.x, st.y, c, s)
    }

    pub fn place_paths(&mut self, breaking: bool) {
        if self.paths.is_empty() {
            return;
        }
        if breaking {
            let moves: Vec<(usize, f32, f32)> = self.arena.path_movers.iter().zip(&self.paths).map(|(p, s)| (p.wall_index, s.x, s.y)).collect();
            self.break_props_under_walls(&moves);
        }
        for i in 0..self.paths.len() {
            let shape = self.path_shape(i);
            if breaking {
                self.cells_extinguish_under(&shape);
            }
            let wi = self.arena.path_movers[i].wall_index;
            Arc::make_mut(&mut self.arena).solid_walls[wi] = shape;
        }
    }

    /// Actor.CheckForSquishing, bouncePlayer: a player in front of a tram is thrown out of its way.
    /// (nx, ny): from the tram to the player at (x, y).
    pub fn bounce_off_path(&mut self, idx: usize, i: usize, x: f32, y: f32, nx: f32, ny: f32) {
        let (wvx, wvy) = self.paths[i].vel;
        let m = wvx.hypot(wvy);
        if !self.arena.path_movers[i].bounce || m < 1e-6 {
            return;
        }
        let along = (wvx * nx + wvy * ny) / m;
        if along <= 0.5 {
            return;
        }
        let angle = along.clamp(-1.0, 1.0).acos().to_degrees();
        let (mut dx, mut dy) = (nx, ny);
        if angle < 45.0 {
            let (s, c) = self.paths[i].rot.to_radians().sin_cos();
            let side = -s * (x - self.paths[i].x) + c * (y - self.paths[i].y);
            let turn = (45.0 - angle).to_radians() * if side > 0.0 { 1.0 } else { -1.0 };
            let (s, c) = turn.sin_cos();
            (dx, dy) = (nx * c - ny * s, nx * s + ny * c);
        }
        self.start_pushback(idx, dx * 40.0 * along, dy * 40.0 * along, 0.5, 0.6);
        self.players[idx].dash_timer = self.players[idx].dash_total_duration;
        self.events.push(SimEvent {
            event_type: "tram_hit",
            tick: self.tick,
            killer_id: None,
            victim_id: Some(idx as u8),
            cause: None,
            x,
            y,
        });
        self.bull_bounced(i);
    }

    /// MovingObstacleBull.OnBounce
    pub fn bull_bounced(&mut self, i: usize) {
        if self.arena.path_movers[i].bull.is_some() {
            self.paths[i].slow = -0.1;
            self.paths[i].turn = 0.0;
        }
    }

    // ------------------------------------------------------------------ trap floors
    /// Actor.OnTriggerStay2D: standing on nothing but trap floors sets off every one that is touched. Unity
    /// reports the first step of a touch as Enter, so a tile starts one step after it is stepped on.
    pub fn step_trap_triggers(&mut self) {
        if self.traps.is_empty() {
            return;
        }
        let r = self.constants.movement.player_radius;
        for idx in 0..NUM_PLAYERS {
            let p = &self.players[idx];
            if !p.alive || p.no_body() {
                self.players[idx].trap_touch = 0;
                continue;
            }
            let (x, y, off) = (p.x, p.y, p.dashing || p.is_falling);
            let now = self.traps_touched(x, y);
            let mut stay = now & std::mem::replace(&mut self.players[idx].trap_touch, now);
            if stay == 0 || off || self.on_solid_ground(x, y, r * 0.95) {
                continue;
            }
            while stay != 0 {
                let t = stay.trailing_zeros() as usize;
                stay &= stay - 1;
                if self.traps[t].phase == TrapPhase::Idle {
                    self.traps[t] = TrapState { phase: TrapPhase::Warning, timer: 0.0, solid: true };
                }
            }
        }
    }

    fn traps_touched(&self, x: f32, y: f32) -> u128 {
        let reach = self.constants.movement.player_radius + 0.01 / self.world_scale();
        (0..self.traps.len().min(128))
            .filter(|&t| signed_distance_shape(x, y, &self.arena.floor_shapes[self.arena.trap_floors[t].floor]).0 < reach)
            .fold(0, |m, t| m | 1 << t)
    }

    /// Parity windows: the tiles touched in the step before the loaded one.
    pub fn seed_trap_touch(&mut self, prev: &[Option<(f32, f32)>]) {
        for (idx, p) in prev.iter().enumerate().take(NUM_PLAYERS) {
            if let Some((x, y)) = *p {
                self.players[idx].trap_touch = self.traps_touched(x, y);
            }
        }
    }

    /// TrapFloor.Update
    pub fn step_trap_floors(&mut self, update_dt: f32) {
        if self.traps.is_empty() || update_dt <= 0.0 {
            return;
        }
        for t in 0..self.traps.len() {
            let mut st = self.traps[t];
            if st.phase == TrapPhase::Idle {
                continue;
            }
            st.timer += update_dt;
            let (dur, next) = match st.phase {
                TrapPhase::Warning => (TRAP_WARNING_S, TrapPhase::Falling),
                TrapPhase::Falling => (TRAP_FALL_S, TrapPhase::Respawning),
                TrapPhase::Respawning => (TRAP_RESPAWN_S, TrapPhase::Rising),
                _ => (TRAP_RISE_S, TrapPhase::Idle),
            };
            if st.phase == TrapPhase::Rising && st.timer >= TRAP_SOLID_S {
                st.solid = true;
            }
            if st.timer >= dur {
                st.timer = 0.0;
                st.phase = next;
                if next == TrapPhase::Falling {
                    st.solid = false;
                    let shape = self.arena.floor_shapes[self.arena.trap_floors[t].floor].clone();
                    self.pw_books_fall(&shape);
                    self.cells_extinguish_under(&shape);
                }
            }
            self.set_trap(t, st);
        }
    }

    /// Store a trap floor's state and add or take away its floor.
    pub fn set_trap(&mut self, t: usize, st: TrapState) {
        let was = std::mem::replace(&mut self.traps[t], st).solid;
        if was == st.solid {
            return;
        }
        let Some(home) = self.home_arena.clone() else { return };
        let f = home.trap_floors[t].floor;
        let m = Arc::make_mut(&mut self.arena);
        if st.solid {
            m.floor_shapes[f] = home.floor_shapes[f].clone();
        } else {
            m.floor_shapes[f].remove();
        }
        m.grid.refresh_hazard(home.floor_shapes[f].aabb, &m.floor_shapes);
    }

    // ------------------------------------------------------------------ manholes
    fn manhole_touched(&self, x: f32, y: f32) -> u16 {
        let r = self.constants.movement.player_radius;
        self.arena.manholes.iter().enumerate().filter(|(_, m)| (x - m.x).hypot(y - m.y) < r + m.radius).fold(0, |b, (i, _)| b | 1 << i)
    }

    /// Actor.OnTriggerEnter2D with a manhole, from the last physics step's new contacts.
    pub fn step_manhole_triggers(&mut self) {
        if self.arena.manholes.is_empty() {
            return;
        }
        for idx in 0..NUM_PLAYERS {
            let p = &self.players[idx];
            if !p.alive || p.no_body() {
                self.players[idx].manhole_touch = 0;
                continue;
            }
            let now = self.manhole_touched(p.x, p.y);
            let new = now & !p.manhole_touch;
            self.players[idx].manhole_touch = now;
            if new != 0 {
                self.try_enter_manhole(idx, new.trailing_zeros() as usize);
            }
        }
    }

    /// Actor.CheckForCollisions: the Teleportal cast along this step's move meets one too.
    pub fn cast_into_manhole(&mut self, idx: usize, dt: f32) {
        let p = &self.players[idx];
        let (mx, my) = (p.vx * dt, p.vy * dt);
        let len = mx.hypot(my);
        if len <= 1e-7 || p.no_body() {
            return;
        }
        let (x, y, r, d) = (p.x, p.y, self.constants.movement.player_radius, self.world_scale());
        let hit = (0..self.arena.manholes.len()).find(|&i| {
            let m = &self.arena.manholes[i];
            crate::geom::toi_cast_circle(x, y, r, mx / len, my / len, len, m.x, m.y, m.radius, d).is_some()
                && (x - m.x).hypot(y - m.y) >= r + m.radius
        });
        if let Some(i) = hit {
            self.try_enter_manhole(idx, i);
        }
    }

    /// Actor.StopDash's own look for a manhole underfoot.
    pub fn manhole_after_dash(&mut self, idx: usize) {
        let mask = self.manhole_touched(self.players[idx].x, self.players[idx].y);
        if mask != 0 {
            self.try_enter_manhole(idx, mask.trailing_zeros() as usize);
        }
    }

    fn try_enter_manhole(&mut self, idx: usize, m: usize) {
        let now = self.keeper_time;
        let (went_in, came_out) = self.manhole_clock[m];
        let p = &self.players[idx];
        if p.teleport_lock > 0 || p.dashing || p.is_falling || p.pw.ice.frozen || !(now - went_in > MANHOLE_COOLDOWN_S && now - came_out > MANHOLE_COOLDOWN_S) {
            return;
        }
        self.manhole_clock[m].0 = now;
        let p = &mut self.players[idx];
        (p.manhole, p.manhole_id, p.manhole_timer) = (1, m as u8, 0.0);
        p.slashing = false;
        p.is_disarming = false;
        p.is_on_fire = false;
        p.burn_timer = 0.0;
        p.is_disguised = false;
        p.disguise_timer = 0.0;
        p.floor = None;
        self.manhole_push(idx, m);
    }

    /// PushOtherPlayersAwayFromPosition
    fn manhole_push(&mut self, idx: usize, m: usize) {
        let (mx, my) = (self.arena.manholes[m].x, self.arena.manholes[m].y);
        let d = self.world_scale();
        for j in 0..NUM_PLAYERS {
            if j == idx || !self.players[j].alive {
                continue;
            }
            let (dx, dy) = (self.players[j].x - mx, self.players[j].y - my);
            let l = dx.hypot(dy);
            if l * d >= MANHOLE_PUSH_R_WU || self.segment_blocked_by_wall(mx, my, self.players[j].x, self.players[j].y) {
                continue;
            }
            let k = 30.0 * ((MANHOLE_PUSH_R_WU - l * d * 0.25) / MANHOLE_PUSH_R_WU).clamp(0.0, 1.0);
            let (ux, uy) = if l > 1e-6 { (dx / l, dy / l) } else { (0.0, 0.0) };
            self.start_pushback(j, ux * k, uy * k, 0.2, 0.0);
            self.set_killer(j, idx, 2.0);
        }
    }

    /// Actor.Update: down for half a second, then up out of another one.
    pub fn step_manhole_timers(&mut self, idx: usize, update_dt: f32) {
        let n = self.arena.manholes.len();
        if n == 0 || self.players[idx].manhole == 0 || !self.players[idx].alive {
            return;
        }
        // half a step of slack, as for the other whole-frame timers (pwd_frame_eps)
        let eps = self.pwd_frame_eps();
        self.players[idx].manhole_timer += update_dt;
        let t = self.players[idx].manhole_timer;
        if self.players[idx].manhole == 2 {
            if t >= MANHOLE_EXIT_S - eps {
                self.players[idx].manhole = 0;
            }
            return;
        }
        if t < MANHOLE_ENTER_S - eps {
            return;
        }
        // LevelManager.GetRandomOtherManhole: the first other one from a random start
        let from = self.players[idx].manhole_id as usize;
        let start = self.rng.gen_range(0..n);
        let drawn = self.players[idx].manhole_draw.take();
        let Some(to) = drawn.map(usize::from).or_else(|| (0..n).map(|k| (start + k) % n).find(|&k| k != from)) else { return };
        let (mx, my) = (self.arena.manholes[to].x, self.arena.manholes[to].y);
        {
            let p = &mut self.players[idx];
            (p.x, p.y, p.prev_x, p.prev_y, p.prev_ride) = (mx, my, mx, my, (mx, my));
            p.teleport_lock = 3; // see step_portal_trigger
        }
        self.manhole_push(idx, to);
        let p = &mut self.players[idx];
        let (ix, iy) = p.fixed_move;
        let (gx, gy) = if ix.hypot(iy) > 0.1 { (ix, iy) } else { (p.last_rot_x, p.last_rot_y) };
        let l = gx.hypot(gy);
        let (ux, uy) = if l > 1e-5 { (gx / l, gy / l) } else { (0.0, 0.0) };
        (p.manhole, p.manhole_id, p.manhole_timer) = (2, to as u8, 0.0);
        p.manhole_touch = 1 << to;
        self.manhole_clock[to].1 = self.keeper_time + update_dt;
        self.rotate_snap_to(idx, ux, uy);
        self.start_pushback(idx, ux * 25.0, uy * 25.0, 0.2, 0.0);
    }

    /// Actor.FixedUpdate while going down: the player slides to the middle, and nothing else happens to it.
    pub fn sink_into_manhole(&mut self, idx: usize, dt: f32) {
        let m = &self.arena.manholes[self.players[idx].manhole_id as usize];
        let k = dt * 15.0;
        let p = &mut self.players[idx];
        p.x += (m.x - p.x) * k;
        p.y += (m.y - p.y) * k;
    }
}
