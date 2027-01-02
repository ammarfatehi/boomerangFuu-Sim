//! Moving level parts other than switch-driven sliding walls: spinning obstacles, moving floors that
//! carry players and dropped discs, and floors that fall away tile by tile.
//!
//! Script order in the game (MonoScript.m_ExecutionOrder): MovingObstacle -15, MovingFloor -13,
//! Disc -10, Player -2, everything else here 0. `m_AutoSyncTransforms` is off, so a collider moved in
//! FixedUpdate reaches physics queries only at the next Physics2D.SyncTransforms, which is the first
//! Actor.MoveActor of the step (or a disc's squish push).

use crate::config::{FloorMovement, Shape, Teleportal};
use crate::geom::{overlap_circle_shape, point_in_shape, signed_distance_shape};
use crate::state::{BoomerangState, SimWorld, WallPhase, NUM_PLAYERS};
use rand::Rng;
use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

/// MovingObstacle.isRotatingObstacle runtime state.
#[derive(Debug, Clone)]
pub struct RotatorState {
    /// Turn since the stored pose, as Unity's float32 quaternion (z, w).
    pub q: (f32, f32),
    /// rotatingDur: seconds per turn right now.
    pub dur: f32,
    /// SmoothDamp velocity of `dur` (angularVelocityAcceleration).
    pub dur_vel: f32,
    pub pos_index: usize,
    pub clockwise: bool,
    /// Moving from the first FixedUpdate on.
    pub moving: bool,
    pub owner: Option<u8>,
}

/// MovingFloor runtime state. Rotations are Unity degrees.
#[derive(Debug, Clone)]
pub struct FloorState {
    pub x: f32,
    pub y: f32,
    pub rot: f32,
    pub pos_index: usize,
    pub start: [f32; 3],
    pub target: [f32; 3],
    pub move_percent: f32,
    pub move_dur: f32,
    pub new_move_dur: f32,
    pub vel: (f32, f32),
    /// How far this step turned it (rad).
    pub turn: f32,
    pub moving: bool,
    // MovingFloorReactive, as MovingWallState
    pub phase: WallPhase,
    pub phase_timer: f32,
    pub reverse: bool,
    pub springing_back: bool,
    pub owner: Option<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TilePhase {
    Idle,
    Warning,
    Falling,
    Fallen,
}

#[derive(Debug, Clone, Default)]
pub struct FallingState {
    /// (phase, warningTimer or fallTimer) per tile.
    pub tiles: Vec<(TilePhase, f32)>,
    /// fallingFloorPlaylist: tiles still to drop, next one last.
    pub playlist: Vec<usize>,
    pub timer: f32,
    /// Level.isFallingApart: cleared once at most one player stands.
    pub active: bool,
    /// Every other frame a warning tile jumps to a new random spot (FallingFloor.shakeTimer).
    pub shake_odd: bool,
}

/// Seconds from GameManager.PrepareRound (floors start) to GO: fixed part + per spawning player.
pub const PRE_GO_BASE_S: f32 = 1.0;
pub const PRE_GO_PER_PLAYER_S: f32 = 0.4;

const TILE_WARNING_S: f32 = 2.0;
const TILE_FALL_S: f32 = 0.75;
/// FallingFloor.Update: a warning tile, with the walls and crates on it, sits up to this far off (wu, each axis).
const TILE_SHAKE_WU: f32 = 0.2;
/// Level.Update stops dropping tiles when this few are left.
const TILES_KEPT: usize = 6;

fn ease_in(t: f32) -> f32 {
    1.0 - (FRAC_PI_2 * t).cos()
}
fn ease_out(t: f32) -> f32 {
    (FRAC_PI_2 * t).sin()
}
fn ease_in_out(t: f32) -> f32 {
    0.5 * (1.0 - (PI * t).cos())
}
fn cubic_in_out(t: f32) -> f32 {
    let mut t = t * 2.0;
    if t < 1.0 {
        return 0.5 * t * t * t;
    }
    t -= 2.0;
    0.5 * (t * t * t + 2.0)
}
fn subtle_out_in(t: f32) -> f32 {
    (t * 7.15 + (t * t * (3.0 - 2.0 * t)) * 2.85) * 0.1
}
/// Mathf.Lerp / Vector2.Lerp: t is clamped to [0, 1].
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

/// Mathf.SmoothDamp with maxSpeed = infinity.
pub fn smooth_damp(current: f32, target: f32, vel: &mut f32, smooth_time: f32, dt: f32) -> f32 {
    let st = smooth_time.max(0.0001);
    let omega = 2.0 / st;
    let x = omega * dt;
    let exp = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x);
    let change = current - target;
    let temp = (*vel + omega * change) * dt;
    *vel = (*vel - omega * temp) * exp;
    let mut out = target + (change + temp) * exp;
    if (target - current > 0.0) == (out > target) {
        out = target;
        *vel = (out - target) / dt;
    }
    out
}

/// Which mover a solid wall belongs to, for the push and squish rules.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MoverRef {
    Slide(usize),
    Rotate(usize),
    /// A tram or cart, or the bull (city.rs)
    Path(usize),
}

/// No floors touched, for `floor_order`.
pub const NO_FLOORS: [u8; 8] = [u8::MAX; 8];

/// Keep the floors of `keep` in the order they were first touched and add those of `add` at the end.
fn touch_order(order: &mut [u8; 8], keep: u16, add: u16) {
    let mut out = NO_FLOORS;
    let mut n = 0;
    for &k in order.iter().filter(|&&k| k != u8::MAX) {
        if keep & (1 << k) != 0 {
            out[n] = k;
            n += 1;
        }
    }
    for k in 0..16u8 {
        if add & (1 << k) != 0 && !out[..n].contains(&k) && n < out.len() {
            out[n] = k;
            n += 1;
        }
    }
    *order = out;
}

/// Carry teleportals `ids` along with what they are mounted on: from the stored pose at `from` to `to`, turned.
fn pose_portals(now: &mut [Teleportal], home: &[Teleportal], ids: &[usize], from: (f32, f32), to: (f32, f32), (cs, sn): (f32, f32)) {
    for &i in ids {
        now[i].shape = home[i].shape.posed(from.0, from.1, to.0, to.1, cs, sn);
        // and the way out of every portal that leads here
        for (t, h) in now.iter_mut().zip(home).filter(|(_, h)| h.exit_index == Some(i)) {
            let (dx, dy) = (h.exit.0 - from.0, h.exit.1 - from.1);
            t.exit = (to.0 + dx * cs - dy * sn, to.1 + dx * sn + dy * cs);
            t.exit_up = (h.exit_up.0 * cs - h.exit_up.1 * sn, h.exit_up.0 * sn + h.exit_up.1 * cs);
        }
    }
}

impl SimWorld {
    // ------------------------------------------------------------------ setup
    /// Level load: every moving part back at the pose the level loads with.
    pub fn reset_movers(&mut self) {
        let a = self.arena.clone();
        self.rotators = a
            .rotators
            .iter()
            .map(|r| RotatorState {
                q: (0.0, 1.0),
                dur: if r.durations.len() > 1 { r.durations[0] } else { r.dur },
                dur_vel: 0.0,
                pos_index: 0,
                clockwise: r.clockwise,
                moving: false,
                owner: None,
            })
            .collect();
        self.floors = a
            .moving_floors
            .iter()
            .map(|f| FloorState {
                x: f.x,
                y: f.y,
                rot: f.rot_deg,
                pos_index: 0,
                start: [f.x, f.y, f.rot_deg],
                target: [f.x, f.y, f.rot_deg],
                move_percent: 0.0,
                move_dur: f.dur_min,
                new_move_dur: f.dur_min,
                vel: (0.0, 0.0),
                turn: 0.0,
                moving: false,
                phase: WallPhase::Static,
                phase_timer: 0.0,
                reverse: false,
                springing_back: false,
                owner: None,
            })
            .collect();
        self.reset_city();
        self.falling = FallingState::default();
        self.floors_stale = false;
        self.turntables = a.turntables.iter().map(|t| t.angle_deg).collect();
        if let Some(fall) = &a.falling {
            // Level.Init: tiles sorted by distance to a random point, dropped from the far end.
            let world = (
                self.rng.gen_range(-1.0f32..=1.0) * fall.r#box[0] * 0.4,
                self.rng.gen_range(-1.0f32..=1.0) * fall.r#box[1] * 0.4,
            );
            let d = self.world_scale();
            let (bx, by) = (world.0 - a.box_center_wu[0] / d, world.1 - a.box_center_wu[1] / d);
            let (s, c) = (-a.box_rot_deg).to_radians().sin_cos();
            let fin = (bx * c - by * s, bx * s + by * c);
            let mut order: Vec<usize> = (0..fall.tiles.len()).collect();
            let dist = |i: usize| (fall.tiles[i].x - fin.0).hypot(fall.tiles[i].y - fin.1);
            order.sort_by(|&i, &j| dist(i).total_cmp(&dist(j)));
            self.falling = FallingState {
                tiles: vec![(TilePhase::Idle, 0.0); fall.tiles.len()],
                playlist: order,
                timer: fall.interval,
                active: true,
                shake_odd: false,
            };
        }
        // Undo last round's poses and fallen tiles.
        if !a.rotators.is_empty() || !a.turntables.is_empty() || a.has_dynamic_floor() {
            let home = self.home_arena.get_or_insert_with(|| a.clone()).clone();
            drop(a);
            let m = Arc::make_mut(&mut self.arena);
            for r in &home.rotators {
                m.solid_walls[r.wall_index] = home.solid_walls[r.wall_index].clone();
            }
            for t in &home.turntables {
                for &i in &t.walls {
                    m.solid_walls[i] = home.solid_walls[i].clone();
                }
                m.teleportals = home.teleportals.clone();
            }
            if home.has_dynamic_floor() {
                m.floor_shapes = home.floor_shapes.clone();
                m.wet_floor_shapes = home.wet_floor_shapes.clone();
                m.teleportals = home.teleportals.clone();
                m.grid.haz_cells = home.grid.haz_cells.clone();
                m.grid.has_any_hazard = true;
                for i in home.falling.iter().flat_map(|f| f.tiles.iter().flat_map(|t| t.walls.iter())) {
                    m.solid_walls[*i] = home.solid_walls[*i].clone();
                }
                // and what stands on a raft: one that waits for a switch is not moved again before somebody hits it
                for f in &home.moving_floors {
                    for &i in &f.walls {
                        m.solid_walls[i] = home.solid_walls[i].clone();
                    }
                    for &i in &f.switches {
                        m.switches[i] = home.switches[i].clone();
                    }
                }
                for (p, h) in m.breakable_props.iter_mut().zip(home.breakable_props.iter()) {
                    p.shape = h.shape.clone();
                }
            }
        }
    }

    /// GameManager.PrepareRound starts the floors when the level is ready; they have been moving for a
    /// while (spawn-in, round titles) by GO, with the players already riding.
    pub fn run_floors_before_go(&mut self, seconds: f32) {
        if self.floors.is_empty() {
            return;
        }
        for i in 0..self.floors.len() {
            if self.arena.moving_floors[i].reactive.is_none() {
                self.toggle_floor(i);
            }
        }
        // the first contact only counts as a touch, the next one takes them along (OnTriggerEnter, then Stay)
        self.update_floor_riders();
        self.update_floor_riders();
        let dt = self.dt;
        for _ in 0..(seconds / dt).round() as u32 {
            self.step_moving_floors(dt);
            self.sync_floors();
        }
        for p in self.players.iter_mut() {
            p.prev_x = p.x;
            p.prev_y = p.y;
            p.prev_ride = (p.x, p.y);
        }
    }

    pub fn mover_of_wall(&self, wi: usize) -> Option<MoverRef> {
        if let Some(i) = self.arena.moving_walls.iter().position(|m| m.wall_index == wi) {
            return Some(MoverRef::Slide(i));
        }
        if let Some(i) = self.arena.path_movers.iter().position(|p| p.wall_index == wi) {
            return Some(MoverRef::Path(i));
        }
        self.arena.rotators.iter().position(|r| r.wall_index == wi).map(MoverRef::Rotate)
    }

    /// How fast wall `wi` travels. Box2D takes a collider out of its tree and puts it back as it moves, and a
    /// query lists the latest arrival first: of two walls at one height the faster comes first (r58_LevelIsland t503, t539).
    pub fn wall_speed(&self, wi: usize) -> f32 {
        match self.mover_of_wall(wi) {
            Some(MoverRef::Slide(i)) if self.moving_walls[i].phase == crate::state::WallPhase::Moving => {
                self.moving_walls[i].vel.0.hypot(self.moving_walls[i].vel.1)
            }
            Some(MoverRef::Path(i)) => self.paths[i].vel.0.hypot(self.paths[i].vel.1),
            _ => 0.0,
        }
    }

    // ------------------------------------------------------------------ spinning obstacles
    /// What the next MovingObstacle.FixedUpdate gives rotator `i`: (quaternion, dur, dur velocity).
    fn rotator_next(&self, i: usize, dt: f32) -> ((f32, f32), f32, f32) {
        let (def, st) = (&self.arena.rotators[i], &self.rotators[i]);
        let (mut dur, mut vel) = (st.dur, st.dur_vel);
        if def.durations.len() > 1 {
            let want = def.durations[st.pos_index];
            dur = if dur < want { smooth_damp(dur, want, &mut vel, 0.5, dt) } else { want };
        }
        // Transform.Rotate(0, 0, deg): localRotation * Euler(0, 0, deg), in float32
        let deg = (if st.clockwise { -1.0 } else { 1.0 }) * 360.0 / dur * dt;
        let (s, c) = (deg * 0.5).to_radians().sin_cos();
        let (z, w) = (st.q.1 * s + st.q.0 * c, st.q.1 * c - st.q.0 * s);
        let n = (z * z + w * w).sqrt();
        ((z / n, w / n), dur, vel)
    }

    fn rotator_shape(&self, i: usize, q: (f32, f32)) -> Shape {
        let r = &self.arena.rotators[i];
        let (cos, sin) = (q.1 * q.1 - q.0 * q.0, 2.0 * q.0 * q.1);
        self.arena.base.rotators[i].posed(r.cx, r.cy, r.cx, r.cy, cos, sin)
    }

    /// Rotator `i`'s wall as the next step's SyncTransforms will place it.
    pub fn rotator_synced_shape(&self, i: usize) -> Shape {
        if self.arena.rotators[i].late {
            return self.rotator_shape(i, self.rotators[i].q);
        }
        self.rotator_shape(i, self.rotator_next(i, self.dt).0)
    }

    /// Turn the rotators that run early (MovingObstacle, order -15) or late (RollingPin, order 0).
    pub fn step_rotators(&mut self, dt: f32, late: bool) {
        for i in 0..self.rotators.len() {
            if self.arena.rotators[i].late != late {
                continue;
            }
            let (q, dur, vel) = self.rotator_next(i, dt);
            let shape = self.rotator_shape(i, q);
            let wi = self.arena.rotators[i].wall_index;
            Arc::make_mut(&mut self.arena).solid_walls[wi] = shape;
            let st = &mut self.rotators[i];
            st.q = q;
            st.dur = dur;
            st.dur_vel = vel;
            st.moving = true;
        }
    }

    pub fn set_rotator_pose(&mut self, i: usize, q: (f32, f32)) {
        let shape = self.rotator_shape(i, q);
        let wi = self.arena.rotators[i].wall_index;
        Arc::make_mut(&mut self.arena).solid_walls[wi] = shape;
        self.rotators[i].q = q;
    }

    /// MovingObstacle.Toggle for a spinning obstacle: next speed if it has several, else reverse.
    pub fn toggle_rotator(&mut self, i: usize, owner: Option<u8>) {
        let n = self.arena.rotators[i].durations.len();
        let st = &mut self.rotators[i];
        if n >= 2 {
            st.pos_index = (st.pos_index + 1) % n;
        } else {
            st.clockwise = !st.clockwise;
            if owner.is_some() {
                st.owner = owner;
            }
        }
    }

    /// The velocity a spinning obstacle gives whatever touches it at depth 0 of CheckForSquishing
    /// (Actor.cs:1066-1076): rim speed at the middle of the overlap, along the turn. (x, y) and `r`
    /// are the body's circle, `sdist`/(nx, ny) its signed distance to the wall and outward normal.
    #[allow(clippy::too_many_arguments)]
    pub fn rotator_push(&self, i: usize, dur: f32, x: f32, y: f32, r: f32, sdist: f32, nx: f32, ny: f32) -> (f32, f32) {
        let def = &self.arena.rotators[i];
        // pointA is on the obstacle, pointB on the body's circle
        let mid = (sdist + r) * 0.5;
        let (vx, vy) = (x - nx * mid - def.cx, y - ny * mid - def.cy);
        let m = vx.hypot(vy);
        if m < 1e-6 {
            return (0.0, 0.0);
        }
        let w = 360.0 / dur * (PI / 180.0);
        let k = if self.rotators[i].clockwise { w } else { -w };
        (vy * k, -vx * k)
    }

    /// rotatingDur a disc's FixedUpdate sees: MovingObstacle already ran this step, RollingPin not.
    pub fn rotator_next_dur(&self, i: usize) -> f32 {
        if self.arena.rotators[i].late {
            return self.rotators[i].dur;
        }
        self.rotator_next(i, self.dt).1
    }

    // ------------------------------------------------------------------ moving floors
    /// MovingFloor.ToggleTargetPosition.
    fn toggle_floor(&mut self, i: usize) {
        let f = self.arena.moving_floors[i].clone();
        let new_dur = if f.dur_max > f.dur_min { self.rng.gen_range(f.dur_min..=f.dur_max) } else { f.dur_min };
        let st = &mut self.floors[i];
        st.new_move_dur = new_dur;
        st.start = f.stops[st.pos_index];
        if f.use_rotations && st.start[2] == 0.0 && f.counter_clockwise {
            st.start[2] = 360.0;
        }
        st.pos_index = (st.pos_index + 1) % f.stops.len();
        st.target = f.stops[st.pos_index];
        if f.use_rotations {
            let mut z = st.rot.rem_euclid(360.0);
            if z > 359.999 && st.start[2] == 0.0 {
                z = 0.0; // stored a hair below 0
            }
            if st.target[2] == 0.0 && z > 180.0 && !f.counter_clockwise {
                st.target[2] = 360.0;
            }
            st.move_percent = (z - st.start[2] % 360.0) / (st.start[2] - st.target[2]);
        } else {
            let to_start = (st.x - st.start[0]).hypot(st.y - st.start[1]);
            st.move_percent = to_start / (st.start[0] - st.target[0]).hypot(st.start[1] - st.target[1]);
        }
        if f.skip_last && st.pos_index == 0 {
            st.x = st.target[0];
            st.y = st.target[1];
            st.move_percent = 1.0;
        }
        st.moving = true;
    }

    /// MovingFloor.FixedUpdate for every floor, carrying the players and discs parented to it.
    pub fn step_moving_floors(&mut self, dt: f32) {
        for i in 0..self.floors.len() {
            let curved = !self.arena.moving_floors[i].rot_curve.is_empty();
            let reactive = self.arena.moving_floors[i].reactive;
            if let Some(r) = reactive {
                if !self.reactive_floor_runs(i, r) {
                    self.floors[i].turn = 0.0;
                    continue;
                }
            } else if !self.floors[i].moving {
                continue;
            }
            let (movement, use_rot) = {
                let f = &self.arena.moving_floors[i];
                (f.movement, f.use_rotations)
            };
            let (ox, oy, orot) = (self.floors[i].x, self.floors[i].y, self.floors[i].rot);
            if curved {
                // MovingFloorAnimationCurve counts first and looks at the end after
                let st = &mut self.floors[i];
                st.move_dur = lerp(st.move_dur, st.new_move_dur, dt);
                st.move_percent = (st.move_percent as f64 + dt as f64 / st.move_dur as f64) as f32;
            }
            if let Some(r) = reactive {
                self.move_reactive_floor(i, r, dt);
            } else if self.floors[i].move_percent < 1.0 {
                let (p, s, t, even) = {
                    let st = &mut self.floors[i];
                    if !curved {
                        st.move_dur = lerp(st.move_dur, st.new_move_dur, dt);
                        st.move_percent = (st.move_percent as f64 + dt as f64 / st.move_dur as f64) as f32;
                    }
                    (st.move_percent, st.start, st.target, st.pos_index % 2 == 0)
                };
                let (x, y) = match movement {
                    FloorMovement::Linear => (lerp(s[0], t[0], p), lerp(s[1], t[1], p)),
                    FloorMovement::Circular => {
                        self.circular_lerp(i, s, t, if even { ease_in(p) } else { ease_out(p) }, if even { ease_out(p) } else { ease_in(p) })
                    }
                    FloorMovement::Eased => self.circular_lerp(i, s, t, cubic_in_out(p), ease_in_out(p)),
                    FloorMovement::Easedsoft => self.circular_lerp(i, s, t, ease_in_out(p), ease_in_out(p)),
                    FloorMovement::Supercircular => {
                        let (e, k) = (ease_in_out(p), subtle_out_in(p));
                        let a = (lerp(s[0], s[0] + t[0], e), lerp(s[1], s[1] + t[1], e));
                        let b = (lerp(s[0] + t[0], t[0], e), lerp(s[1] + t[1], t[1], e));
                        (lerp(a.0, b.0, k), lerp(a.1, b.1, k))
                    }
                };
                self.floors[i].x = x;
                self.floors[i].y = y;
                if use_rot {
                    let k = if curved { crate::city::eval_curve(&self.arena.moving_floors[i].rot_curve, p) } else { p };
                    self.floors[i].rot = lerp(s[2], t[2], k);
                }
            } else {
                let st = &mut self.floors[i];
                (st.x, st.y) = (st.target[0], st.target[1]);
                if use_rot {
                    st.rot = st.target[2];
                }
                self.toggle_floor(i);
                if curved {
                    let st = &mut self.floors[i];
                    st.move_percent = (st.move_percent as f64 + dt as f64 / st.move_dur as f64 * 0.5) as f32;
                }
            }
            let st = &mut self.floors[i];
            st.vel = ((st.x - ox) / dt, (st.y - oy) / dt);
            let (nx, ny, turn) = (st.x, st.y, crate::geom::wrap_angle((st.rot - orot).to_radians()));
            st.turn = turn;
            let (sn, cs) = turn.sin_cos();
            let carry = |x: f32, y: f32| -> (f32, f32) {
                if turn == 0.0 {
                    return (x + (nx - ox), y + (ny - oy));
                }
                let (dx, dy) = (x - ox, y - oy);
                (nx + dx * cs - dy * sn, ny + dx * sn + dy * cs)
            };
            let bodies = self.players.iter_mut().chain(self.decoys.iter_mut().map(|d| &mut d.body));
            for p in bodies.filter(|p| p.alive && p.floor == Some(i as u8)) {
                p.prev_ride = carry(p.x, p.y);
                (p.x, p.y) = p.prev_ride;
                p.facing = crate::geom::wrap_angle(p.facing + turn);
            }
            for b in self.boomerangs.iter_mut().filter(|b| b.active && b.floor == Some(i as u8)) {
                (b.x, b.y) = carry(b.x, b.y);
            }
            for (b, f) in self.books.iter_mut().zip(self.pm.book_floor) {
                if b.active && f == Some(i as u8) {
                    (b.x, b.y) = carry(b.x, b.y);
                }
            }
            self.floors_stale = true;
        }
    }

    /// MovingFloorReactive.ToggleTargetPosition: as toggle_moving_wall.
    pub fn toggle_reactive_floor(&mut self, i: usize, owner: Option<u8>) {
        if self.arena.moving_floors[i].reactive.is_none() {
            return;
        }
        let now = self.keeper_time;
        let f = &self.arena.moving_floors[i];
        let n = f.stops.len();
        let st = &mut self.floors[i];
        st.phase_timer = now;
        st.owner = owner;
        if st.phase == WallPhase::SpringPausing {
            st.phase = WallPhase::Moving;
            st.springing_back = false;
            return;
        }
        st.start = f.stops[st.pos_index];
        let in_motion = matches!(st.phase, WallPhase::Moving | WallPhase::PreMoving);
        if in_motion && !st.reverse && n > 1 {
            st.pos_index = (st.pos_index + n - 1) % n;
            st.reverse = true;
        } else {
            st.pos_index = (st.pos_index + 1) % n;
            st.reverse = false;
        }
        st.target = f.stops[st.pos_index];
        st.move_percent = if in_motion && n > 1 { 1.0 - st.move_percent } else { 0.0 };
        st.phase = WallPhase::PreMoving;
        st.springing_back = false;
    }

    /// The waiting part of MovingFloorReactive.FixedUpdate: false while it stands still.
    fn reactive_floor_runs(&mut self, i: usize, r: crate::config::ReactiveDef) -> bool {
        // TimeKeeper.CurrentTime of this frame's Update; keeper_time catches up in step_dynamic_geometry
        let now = self.keeper_time + self.frame_dt();
        let st = &mut self.floors[i];
        let wait = match st.phase {
            WallPhase::Static => return false,
            WallPhase::Moving => return true,
            WallPhase::PreMoving => r.pre_move_dur,
            WallPhase::SpringPausing => r.spring_pause_dur,
        };
        if now - st.phase_timer < wait {
            st.vel = (0.0, 0.0);
            return false;
        }
        st.phase = WallPhase::Moving;
        true
    }

    fn move_reactive_floor(&mut self, i: usize, r: crate::config::ReactiveDef, dt: f32) {
        let now = self.keeper_time + self.frame_dt();
        let f = self.arena.moving_floors[i].clone();
        let st = &mut self.floors[i];
        if st.move_percent < 1.0 {
            let dur = if st.springing_back { r.spring_wind_back_dur } else { f.dur_min };
            st.move_percent = (st.move_percent as f64 + dt as f64 / dur as f64) as f32;
            let p = st.move_percent.clamp(0.0, 1.0);
            let e = if st.reverse { ease_in(p) } else { ease_out(p) };
            (st.x, st.y) = (lerp(st.start[0], st.target[0], e), lerp(st.start[1], st.target[1], e));
            if f.use_rotations {
                st.rot = crate::city::lerp_angle(st.start[2], st.target[2], ease_in_out(p));
            }
            return;
        }
        (st.x, st.y) = (st.target[0], st.target[1]);
        if f.use_rotations {
            st.rot = st.target[2];
        }
        st.phase = WallPhase::Static;
        if r.is_spring && !st.springing_back && st.pos_index == 1 {
            st.start = f.stops[1];
            st.pos_index = (st.pos_index + 1) % f.stops.len();
            st.target = f.stops[st.pos_index];
            st.move_percent = 0.0;
            st.phase = WallPhase::SpringPausing;
            st.phase_timer = now;
            st.springing_back = true;
        }
        st.reverse = false;
    }

    /// Lerp with a different easing on each of the parent transform's axes.
    fn circular_lerp(&self, i: usize, s: [f32; 3], t: [f32; 3], ex: f32, ey: f32) -> (f32, f32) {
        let rot = self.arena.moving_floors[i].axis_deg;
        if rot == 0.0 {
            return (lerp(s[0], t[0], ex), lerp(s[1], t[1], ey));
        }
        let (sn, cs) = rot.to_radians().sin_cos();
        let local = |p: [f32; 3]| (p[0] * cs + p[1] * sn, -p[0] * sn + p[1] * cs);
        let (a, b) = (local(s), local(t));
        let w = (lerp(a.0, b.0, ex), lerp(a.1, b.1, ey));
        (w.0 * cs - w.1 * sn, w.0 * sn + w.1 * cs)
    }

    /// AutoRotate.Update
    pub fn step_turntables(&mut self, update_dt: f32) {
        if self.turntables.is_empty() || update_dt <= 0.0 {
            return;
        }
        for (a, t) in self.turntables.iter_mut().zip(&self.arena.turntables) {
            *a += update_dt * t.deg_per_s;
        }
        self.floors_stale = true;
    }

    /// DestructableObstacleDestroyer.Update: rollers smash the crates and pots under them, and decoys.
    pub fn crush(&mut self) {
        if self.arena.crushers.is_empty() {
            return;
        }
        let under: Vec<(usize, f32, f32)> = self.arena.crushers.iter().map(|&w| (w, 0.0, 0.0)).collect();
        self.break_props_under_walls(&under);
        let reach = self.constants.movement.player_radius + 0.01 / self.world_scale();
        for d in self.decoys.iter_mut().filter(|d| d.body.alive) {
            let (x, y) = (d.body.x, d.body.y);
            if self.arena.crushers.iter().any(|&w| signed_distance_shape(x, y, &self.arena.solid_walls[w]).0 < reach) {
                d.body.alive = false;
            }
        }
    }

    /// Physics2D.SyncTransforms for the moving floors and turntables.
    pub fn sync_floors(&mut self) {
        if !self.floors_stale {
            return;
        }
        self.floors_stale = false;
        // read from the as-loaded arena: a second reference to self.arena would make make_mut copy it
        let Some(a) = self.home_arena.clone() else { return };
        let m = Arc::make_mut(&mut self.arena);
        let (mut nf, mut nw, mut np, mut nt) = (0, 0, 0, 0);
        for (f, st) in a.moving_floors.iter().zip(self.floors.iter()) {
            let (sn, cs) = (st.rot - f.rot_deg).to_radians().sin_cos();
            let pose = |s: &Shape| s.posed(f.x, f.y, st.x, st.y, cs, sn);
            for &i in &f.floors {
                let new = pose(&a.base.floors[nf]);
                let area = m.floor_shapes[i].aabb.union(new.aabb);
                m.floor_shapes[i] = new;
                m.grid.refresh_hazard(area, &m.floor_shapes);
                nf += 1;
            }
            for &i in &f.walls {
                m.solid_walls[i] = pose(&a.base.walls[nw]);
                nw += 1;
            }
            for &i in &f.props {
                m.breakable_props[i].shape = pose(&a.base.props[np]);
                np += 1;
            }
            for &i in &f.wet {
                m.wet_floor_shapes[i] = pose(&a.base.wet[nt]);
                nt += 1;
            }
            pose_portals(&mut m.teleportals, &a.teleportals, &f.portals, (f.x, f.y), (st.x, st.y), (cs, sn));
            for &i in &f.switches {
                let (home, now) = (&a.switches[i], &mut m.switches[i]);
                let (dx, dy) = (home.x - f.x, home.y - f.y);
                now.shape = pose(&home.shape);
                (now.x, now.y) = (st.x + dx * cs - dy * sn, st.y + dx * sn + dy * cs);
                now.up = (home.up.0 * cs - home.up.1 * sn, home.up.0 * sn + home.up.1 * cs);
            }
        }
        for (t, &angle) in a.turntables.iter().zip(&self.turntables) {
            let (sn, cs) = (angle - t.angle_deg).to_radians().sin_cos();
            for &i in &t.walls {
                m.solid_walls[i] = a.solid_walls[i].posed(t.x, t.y, t.x, t.y, cs, sn);
            }
            pose_portals(&mut m.teleportals, &a.teleportals, &t.portals, (t.x, t.y), (t.x, t.y), (cs, sn));
        }
    }

    /// Distance to the edge of a moving floor (negative inside); a ring is stored as two halves.
    fn floor_gap(&self, i: usize, x: f32, y: f32) -> f32 {
        self.arena.moving_floors[i].floors.iter().map(|&k| signed_distance_shape(x, y, &self.arena.floor_shapes[k]).0).fold(f32::INFINITY, f32::min)
    }

    pub fn on_floor(&self, i: usize, x: f32, y: f32) -> bool {
        self.arena.moving_floors[i].floors.iter().any(|&k| point_in_shape(x, y, &self.arena.floor_shapes[k]))
    }

    fn floors_touched(&self, x: f32, y: f32, reach: f32) -> u16 {
        (0..self.floors.len()).filter(|&i| self.floor_gap(i, x, y) < reach).fold(0, |m, i| m | 1 << i)
    }

    /// Parity windows: the touches of the step before the loaded one.
    pub fn seed_floor_touch(&mut self, prev: &[Option<(f32, f32)>]) {
        let reach = self.constants.movement.player_radius + 0.01 / self.world_scale();
        for (idx, p) in prev.iter().enumerate().take(NUM_PLAYERS) {
            let Some((x, y)) = *p else { continue };
            let mut mask = 0;
            for i in 0..self.floors.len() {
                // the floor has moved one step since: shift the point along instead
                let (vx, vy) = self.floors[i].vel;
                if self.floor_gap(i, x + vx * self.dt, y + vy * self.dt) < reach {
                    mask |= 1 << i;
                }
            }
            self.players[idx].floor_touch = mask;
            // which touch is older isn't recorded: the floor a player rides is normally the first
            let mut order = NO_FLOORS;
            let ride = self.players[idx].floor;
            for k in ride.into_iter().chain((0..self.floors.len() as u8).filter(|&k| Some(k) != ride)) {
                touch_order(&mut order, mask, 1 << k);
            }
            self.players[idx].floor_order = order;
        }
        for b in &mut self.boomerangs {
            b.floor_touch = u16::MAX;
        }
    }

    /// Trigger callbacks between a body and the moving floors, on the poses the last physics step saw:
    /// Actor.OnTriggerStay2D / OnTriggerExit2D (Actor.cs:1227, 1282), Projectile.cs:648-666. Only the
    /// player's body circle and the disc's trigger circle collide with the MovingFloor layer.
    pub fn update_floor_riders(&mut self) {
        if self.floors.is_empty() {
            return;
        }
        let skin = 0.01 / self.world_scale();
        let pr = self.constants.movement.player_radius;
        for idx in 0..NUM_PLAYERS {
            if !self.players[idx].alive {
                self.players[idx].floor = None;
                continue;
            }
            let (x, y) = (self.players[idx].x, self.players[idx].y);
            let before = self.players[idx].floor_touch;
            self.players[idx].floor_touch = self.floors_touched(x, y, pr + skin);
            // Actor.OnTriggerExit2D does not ask which floor was left: leaving a neighbour of the floor it rides
            // also drops the player off (Split r86 t557). A step's callbacks run oldest contact first (13 of 14
            // recorded changes): off the older floor and onto the newer one in one step, but off the newer one
            // leaves the player loose until the next step's OnTriggerStay2D (Split r86 t588, r88 t547).
            let now = self.players[idx].floor_touch;
            let mut order = self.players[idx].floor_order;
            let ride = self.players[idx].floor.map_or(0, |f| 1 << f);
            touch_order(&mut order, before | ride, before | ride); // state set from outside
            for k in order.into_iter().take_while(|&k| k != u8::MAX) {
                let i = k as usize;
                if now & (1 << i) == 0 {
                    self.players[idx].floor = None;
                } else if self.players[idx].floor.is_none()
                    && (self.on_floor(i, x, y) || self.hazard_contact_points(x, y, pr * 0.95, true) > 4)
                {
                    self.players[idx].floor = Some(k);
                }
            }
            touch_order(&mut order, now, now);
            self.players[idx].floor_order = order;
        }
        let dr = 0.7125 / self.world_scale();
        for k in 0..self.boomerangs.len() {
            let b = self.boomerangs[k];
            if !b.active {
                continue;
            }
            let touch = self.floors_touched(b.x, b.y, dr + skin);
            // u16::MAX: the touches before a loaded state are not known
            let before = if b.floor_touch == u16::MAX { touch | b.floor.map_or(0, |f| 1 << f) } else { b.floor_touch };
            let mut order = if b.floor_touch == u16::MAX { NO_FLOORS } else { b.floor_order };
            touch_order(&mut order, before, before);
            let mut floor = b.floor;
            for i in order.into_iter().take_while(|&i| i != u8::MAX) {
                if touch & (1 << i) == 0 {
                    floor = None; // Projectile.OnTriggerExit2D, any floor
                } else if b.state == BoomerangState::Dropped && self.on_floor(i as usize, b.x, b.y) {
                    floor = Some(i);
                }
            }
            if floor.is_some_and(|f| touch & (1 << f) == 0) {
                floor = None;
            }
            touch_order(&mut order, touch, touch);
            let b = &mut self.boomerangs[k];
            (b.floor, b.floor_touch, b.floor_order) = (floor, touch, order);
        }
    }

    /// Actor.IsPointOnMovingFloor: the floor collider under a player-sized circle, when it moves.
    /// OverlapCircle returns the collider with the lowest z, so a fixed floor there usually wins.
    fn moving_floor_at(&self, x: f32, y: f32) -> Option<usize> {
        let r = self.constants.movement.player_radius;
        let mut best: Option<(f32, usize)> = None;
        for (i, s) in self.arena.floor_shapes.iter().enumerate() {
            if overlap_circle_shape(x, y, r, s) && best.map_or(true, |(z, _)| s.pos_z < z) {
                best = Some((s.pos_z, i));
            }
        }
        let (_, i) = best?;
        self.arena.moving_floors.iter().position(|m| m.floors.contains(&i))
    }

    /// How far Actor.IsDashSafeFromPosition shifts a dash's end points for moving floors
    /// (Actor.cs:2284-2304). `v2`/`v3`: end of the invulnerable part / of the whole dash.
    pub fn dash_floor_shift(&self, x: f32, y: f32, v2: (f32, f32), v3: (f32, f32), rider_of: Option<u8>, dash_s: f32) -> (f32, f32) {
        if self.floors.is_empty() {
            return (0.0, 0.0);
        }
        let (mut sx, mut sy) = (0.0, 0.0);
        if let Some(f) = self.moving_floor_at(v2.0, v2.1).or_else(|| self.moving_floor_at(v3.0, v3.1)) {
            if rider_of != Some(f as u8) {
                sx -= self.floors[f].vel.0 * dash_s;
                sy -= self.floors[f].vel.1 * dash_s;
            }
        }
        if let Some(f) = rider_of {
            let f = f as usize;
            let (ex, ey) = (v2.0 + sx, v2.1 + sy);
            let (dx, dy) = (x - ex, y - ey);
            let len = dx.hypot(dy);
            let mut num = 1.0;
            if len > 1e-6 {
                // Raycast from the end back to the start; it ignores floors it starts inside.
                let (ux, uy) = (dx / len, dy / len);
                let mut hit: Option<(f32, usize)> = None;
                for (i, s) in self.arena.floor_shapes.iter().enumerate() {
                    if point_in_shape(ex, ey, s) {
                        continue;
                    }
                    if let Some(t) = crate::geom::ray_shape_dist(ex, ey, ux, uy, len, s) {
                        if hit.map_or(true, |(b, _)| t < b) {
                            hit = Some((t, i));
                        }
                    }
                }
                if let Some((t, i)) = hit {
                    if self.arena.moving_floors[f].floors.contains(&i) {
                        num = (len - t) / len;
                    }
                }
            }
            sx += self.floors[f].vel.0 * dash_s * num;
            sy += self.floors[f].vel.1 * dash_s * num;
        }
        (sx, sy)
    }

    // ------------------------------------------------------------------ falling floors
    /// Level.Update and FallingFloor.Update, once per Update frame.
    pub fn step_falling_floors(&mut self, update_dt: f32) {
        if self.falling.tiles.is_empty() || update_dt <= 0.0 {
            return;
        }
        let interval = self.arena.falling.as_ref().map_or(0.5, |f| f.interval);
        let standing = self.players.iter().filter(|p| p.alive).count();
        if self.falling.active && self.falling.playlist.len() > TILES_KEPT && standing > 1 {
            if self.falling.timer > 0.0 {
                self.falling.timer -= self.dt; // Time.fixedDeltaTime, in Update
            } else {
                self.falling.timer = interval * self.rng.gen_range(0.9f32..=1.111);
                if let Some(t) = self.falling.playlist.pop() {
                    self.falling.tiles[t] = (TilePhase::Warning, 0.0);
                }
            }
        }
        if standing <= 1 {
            self.falling.active = false;
        }
        self.falling.shake_odd = !self.falling.shake_odd;
        for t in 0..self.falling.tiles.len() {
            let (phase, timer) = self.falling.tiles[t];
            match phase {
                TilePhase::Warning => {
                    let timer = timer + update_dt;
                    let drop = self.falling.active && timer >= TILE_WARNING_S;
                    self.falling.tiles[t] = if drop { (TilePhase::Falling, 0.0) } else { (TilePhase::Warning, timer) };
                    // Recordings feed the tile state but not the random shake: replays keep tiles still.
                    if self.falling.active && self.update_dt < 0.0 && self.falling.shake_odd {
                        self.shake_tile(t, false);
                    }
                    if drop {
                        self.apply_tile_phase(t);
                    }
                }
                TilePhase::Falling => {
                    if timer == 0.0 && self.update_dt < 0.0 {
                        self.shake_tile(t, true); // sinks straight down from its own place
                    }
                    let timer = timer + update_dt;
                    self.falling.tiles[t] = (if timer >= TILE_FALL_S { TilePhase::Fallen } else { TilePhase::Falling }, timer);
                    if timer >= TILE_FALL_S {
                        self.apply_tile_phase(t);
                    }
                }
                _ => {}
            }
        }
    }

    /// Move what stands on tile `t` to a random spot around its place, or back to it. The floor's own collider
    /// is on the parent object and stays put.
    fn shake_tile(&mut self, t: usize, home_pose: bool) {
        let Some(home) = self.home_arena.clone() else { return };
        let Some(fall) = &home.falling else { return };
        let tile = &fall.tiles[t];
        if tile.walls.is_empty() && tile.props.is_empty() {
            return;
        }
        let r = if home_pose { 0.0 } else { TILE_SHAKE_WU / self.world_scale() };
        let (dx, dy) = (self.rng.gen_range(-1.0f32..=1.0) * r, self.rng.gen_range(-1.0f32..=1.0) * r);
        let m = Arc::make_mut(&mut self.arena);
        for &i in &tile.walls {
            m.solid_walls[i] = home.solid_walls[i].posed(0.0, 0.0, dx, dy, 1.0, 0.0);
        }
        for &i in &tile.props {
            m.breakable_props[i].shape = home.breakable_props[i].shape.posed(0.0, 0.0, dx, dy, 1.0, 0.0);
        }
    }

    /// The tile stops being floor when it starts to drop; what stood on it goes when it is gone.
    pub fn apply_tile_phase(&mut self, t: usize) {
        let Some(home) = self.home_arena.clone() else { return };
        let Some(fall) = &home.falling else { return };
        let (tile, phase) = (&fall.tiles[t], self.falling.tiles[t].0);
        let m = Arc::make_mut(&mut self.arena);
        if matches!(phase, TilePhase::Falling | TilePhase::Fallen) {
            for &i in &tile.floors {
                let area = home.floor_shapes[i].aabb;
                if m.floor_shapes[i].aabb.min_x < 1.0e5 {
                    m.floor_shapes[i].remove();
                    m.grid.refresh_hazard(area, &m.floor_shapes);
                }
            }
        }
        if phase == TilePhase::Fallen {
            for &i in &tile.walls {
                m.solid_walls[i].remove();
            }
            for &i in &tile.props {
                m.breakable_props[i].shape.remove();
                self.prop_broken[i] = true;
            }
        }
    }
}
