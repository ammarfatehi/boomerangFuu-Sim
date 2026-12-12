use crate::geom::{circle_cast_circle, circle_cast_obstacles, resolve_obstacle_overlap};
use crate::map::ArenaMap;
use crate::math::{easing, lerp, Vec2};

pub const WALK_SPEED: f32 = 200.0; // Actor.walkSpeed (armed)
pub const WALK_SPEED_UNARMED: f32 = 230.0; // Player.walkSpeedUnarmed
pub const DRAG: f32 = 11.0; // Actor.drag (dry floor)
pub const WET_DRAG: f32 = 1.0; // Actor.drag on WetFloor
pub const WET_SLIDE_FACTOR: f32 = 0.25; // Actor.slideFactor on WetFloor
pub const SLIDE_RECOVERY_RATE: f32 = 7.0; // Actor.FixedUpdate lerp rate
pub const SPEED_LIMIT: f32 = 40.0; // Actor.speedLimit
pub const DASH_SPEED: f32 = 660.0; // Actor.dashSpeed
pub const DASH_DURATION: f32 = 0.2; // Actor.dashDuration
pub const DASH_COOLDOWN: f32 = 0.55; // Actor.dashCooldown
pub const LUNGE_SPEED: f32 = 800.0; // Actor.lungeSpeed
pub const LUNGE_DURATION: f32 = 0.1125; // Actor.lungeDuration
pub const AIM_MOVE_LAG_DURATION: f32 = 0.5; // Actor.aimMoveLagDuration
pub const PUSH_SPEED: f32 = 500.0; // Actor.pushSpeed
pub const BOUNCINESS: f32 = 1.0; // Actor.bounciness

#[derive(Debug, Clone, Copy)]
pub struct PlayerInputStep {
    pub move_vec: Vec2,
    pub dash: bool,
    pub attack: bool,
}

impl Default for PlayerInputStep {
    fn default() -> Self {
        Self {
            move_vec: Vec2::ZERO,
            dash: false,
            attack: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PlayerBody {
    pub pos: Vec2,
    pub vel: Vec2,
    pub vel_stored: Vec2,
    pub radius: f32,
    pub alive: bool,
    pub is_disarmed: bool,
    pub is_aiming: bool,
    pub aim_move_lag: f32,
    pub retrieve_charge: f32,
    pub can_walk: bool,
    pub can_rotate: bool,
    pub can_dash: bool,
    pub slide_factor: f32,
    pub drag: f32,
    pub is_dashing: bool,
    pub dash_timer: f32,
    pub dash_cd: f32,
    pub dash_dir: Vec2,
    pub dash_force: f32,
    pub is_lunging: bool,
    pub lunge_timer: f32,
    pub lunge_dir: Vec2,
    pub push_timer: f32,
    pub push_duration: f32,
    pub push_strength: f32,
    pub push_dir: Vec2,
    pub is_stunned: bool,
    pub last_input_move: Vec2,
}

impl Default for PlayerBody {
    fn default() -> Self {
        Self::new(Vec2::ZERO, 0.8778)
    }
}

impl PlayerBody {
    pub fn new(pos: Vec2, radius: f32) -> Self {
        Self {
            pos,
            vel: Vec2::ZERO,
            vel_stored: Vec2::ZERO,
            radius,
            alive: true,
            is_disarmed: false,
            is_aiming: false,
            aim_move_lag: 0.0,
            retrieve_charge: 0.0,
            can_walk: true,
            can_rotate: true,
            can_dash: true,
            slide_factor: 1.0,
            drag: DRAG,
            is_dashing: false,
            dash_timer: DASH_DURATION,
            dash_cd: 0.0,
            dash_dir: Vec2::UP,
            dash_force: DASH_SPEED,
            is_lunging: false,
            lunge_timer: 0.0,
            lunge_dir: Vec2::UP,
            push_timer: 0.0,
            push_duration: 0.0,
            push_strength: 0.0,
            push_dir: Vec2::ZERO,
            is_stunned: false,
            last_input_move: Vec2::UP,
        }
    }

    /// Trigger `Actor.StartPushback` (`Actor.cs:1451-1474`).
    pub fn start_pushback(&mut self, direction: Vec2, duration: f32, stun_duration: f32, dt: f32) {
        self.vel += direction * (2.5 * dt) * self.slide_factor;
        self.push_duration = duration;
        self.push_timer = duration;
        self.push_dir = direction.normalized();
        self.push_strength = PUSH_SPEED * direction.mag();
        if stun_duration > 0.0 {
            self.is_stunned = true;
        }
    }

    /// Trigger `Actor.Dash()` (`Actor.cs:2143-2168`).
    pub fn start_dash(&mut self, dir: Vec2) {
        let d = if dir.sqr_mag() > 1e-8 {
            dir.normalized()
        } else if self.last_input_move.sqr_mag() > 1e-8 {
            self.last_input_move.normalized()
        } else {
            Vec2::UP
        };
        self.dash_dir = d;
        self.is_dashing = true;
        self.dash_timer = 0.0;
        self.dash_cd = DASH_COOLDOWN;
        self.dash_force = DASH_SPEED;
        self.can_walk = false;
        self.can_rotate = false;
        self.can_dash = false;
        self.vel += d * (SPEED_LIMIT * 1.5);
    }

    /// Trigger `Actor.Attack()` lunge (`Actor.cs:2565-2616`).
    pub fn start_lunge(&mut self, dir: Vec2) {
        let d = if dir.sqr_mag() > 1e-8 {
            dir.normalized()
        } else if self.last_input_move.sqr_mag() > 1e-8 {
            self.last_input_move.normalized()
        } else {
            Vec2::UP
        };
        if self.is_dashing {
            self.dash_cd = (self.dash_cd - (DASH_DURATION - self.dash_timer)).max(0.0);
            self.dash_timer = DASH_DURATION;
            self.is_dashing = false;
        }
        self.lunge_dir = d;
        self.is_lunging = true;
        self.lunge_timer = LUNGE_DURATION;
        self.can_walk = false;
        self.can_rotate = false;
        self.vel += d * (SPEED_LIMIT * 0.66);
    }

    fn update_wet_floor(&mut self, map: &ArenaMap, dt: f32) {
        let on_wet = map.is_point_on_wet_floor(self.pos);
        if (!self.is_dashing || self.dash_timer > DASH_DURATION * 0.8) && on_wet {
            self.slide_factor = WET_SLIDE_FACTOR;
            self.drag = WET_DRAG;
        } else if 1.0 - self.slide_factor < 0.1 {
            self.slide_factor = 1.0;
            self.drag = DRAG;
        } else {
            let t = dt * SLIDE_RECOVERY_RATE;
            self.slide_factor = lerp(self.slide_factor, 1.0, t);
            self.drag = lerp(self.drag, DRAG, t);
        }
    }

    fn calculate_pushback(&mut self, dt: f32) -> Vec2 {
        if self.push_timer > 0.0 && self.push_duration > 1e-6 {
            let t = (self.push_timer / self.push_duration).clamp(0.0, 1.0);
            let num = lerp(0.0, self.push_strength, t);
            self.push_timer -= dt;
            self.push_dir * (num * dt)
        } else {
            self.push_timer = 0.0;
            self.push_strength = 0.0;
            Vec2::ZERO
        }
    }

    fn get_move_speed(&mut self, dt: f32) -> f32 {
        let mut num = if self.is_disarmed {
            WALK_SPEED_UNARMED
        } else {
            WALK_SPEED
        };
        if self.is_aiming {
            num = 0.0;
        } else if self.aim_move_lag > 0.0 {
            self.aim_move_lag = (self.aim_move_lag - dt / AIM_MOVE_LAG_DURATION).max(0.0);
            num = lerp(num, 0.0, easing::ease_out(self.aim_move_lag));
        }
        if self.retrieve_charge > 0.0 {
            num = 0.0;
        }
        num
    }

    fn calculate_walk(&mut self, input: Vec2, dt: f32) -> Vec2 {
        if self.can_rotate {
            if input.mag() > 0.0 {
                self.last_input_move = input;
            } else {
                self.aim_move_lag = 0.0;
            }
        }
        if !self.can_walk || self.is_stunned || self.is_lunging || !self.alive {
            return Vec2::ZERO;
        }
        input * self.get_move_speed(dt)
    }

    fn calculate_dash(&mut self, dt: f32) -> Vec2 {
        if self.dash_timer < DASH_DURATION {
            let t = (self.dash_timer / DASH_DURATION).clamp(0.0, 1.0);
            let amt = self.dash_force * (1.0 - easing::ease_in(t));
            self.dash_timer += dt;
            self.dash_dir * amt
        } else {
            if self.is_dashing {
                self.is_dashing = false;
            }
            Vec2::ZERO
        }
    }

    fn cooldown_dash(&mut self, dt: f32) {
        if self.dash_cd > 0.0 {
            self.dash_cd -= dt;
            if self.dash_cd > 0.0 {
                self.can_walk = false;
                self.can_rotate = false;
            } else {
                self.dash_cd = 0.0;
                self.can_walk = true;
                self.can_rotate = true;
                self.can_dash = true;
            }
        }
    }

    fn calculate_lunge(&mut self, dt: f32) -> Vec2 {
        if self.lunge_timer > 0.0 {
            let u = (self.lunge_timer / LUNGE_DURATION).clamp(0.0, 1.0);
            let amt = LUNGE_SPEED * easing::cubic_in(u);
            self.lunge_timer = (self.lunge_timer - dt).max(0.0);
            self.lunge_dir * amt
        } else {
            Vec2::ZERO
        }
    }

    /// One FixedUpdate of walking (single-body convenience wrapper).
    pub fn step_walk(&mut self, map: &ArenaMap, input: Vec2, dt: f32) {
        let mut slice = [*self];
        let inps = [PlayerInputStep {
            move_vec: input,
            dash: false,
            attack: false,
        }];
        step_players(&mut slice, map, &inps, dt);
        *self = slice[0];
    }

    /// One FixedUpdate of full single-player mechanics (walk/unarmed/dash/lunge/aim_lag/wet/pushback).
    pub fn step_single(&mut self, map: &ArenaMap, inp: PlayerInputStep, dt: f32) {
        let mut slice = [*self];
        let inps = [inp];
        step_players(&mut slice, map, &inps, dt);
        *self = slice[0];
    }
}

enum HitKind {
    Obstacle { normal: Vec2 },
    Player { other_idx: usize, centroid: Vec2, normal: Vec2 },
}

fn circle_cast_world(
    map: &ArenaMap,
    players: &[PlayerBody],
    self_idx: usize,
    pos: Vec2,
    r: f32,
    mv: Vec2,
    dt: f32,
) -> Option<HitKind> {
    let len = mv.mag();
    if len <= 1e-6 {
        return None;
    }
    let dir = mv / len;
    let max_dist = len * dt;

    let mut best_dist = f32::INFINITY;
    let mut best: Option<HitKind> = None;

    if let Some(h) = circle_cast_obstacles(map, pos, r, dir, max_dist) {
        best_dist = h.dist;
        best = Some(HitKind::Obstacle { normal: h.normal });
    }

    if players[self_idx].alive {
        for (j, other) in players.iter().enumerate() {
            if j == self_idx || !other.alive {
                continue;
            }
            if let Some((dist, _pt, normal)) =
                circle_cast_circle(pos, r, dir, max_dist, other.pos, other.radius)
            {
                if dist < best_dist {
                    best_dist = dist;
                    best = Some(HitKind::Player {
                        other_idx: j,
                        centroid: pos + dir * dist,
                        normal,
                    });
                }
            }
        }
    }
    best
}

/// Apply `Actor.CollisionEnter2D` player-vs-player impulse/pushback (`Actor.cs:1165-1219`).
fn apply_player_collision(
    a: &mut PlayerBody,
    other_vel_stored: Vec2,
    other_is_dashing: bool,
    normal: Vec2,
    dt: f32,
) {
    if !a.alive {
        return;
    }
    if !a.is_lunging {
        a.vel = a.vel_stored.reflect(normal) * BOUNCINESS * a.slide_factor;
    }
    let rel_refl = (a.vel_stored - other_vel_stored).reflect(normal);
    if !a.is_dashing {
        if other_is_dashing {
            a.is_aiming = false;
            a.is_lunging = false;
            a.lunge_timer = 0.0;
            a.start_pushback(other_vel_stored.normalized() * (DASH_SPEED * 0.5), 0.19, 0.4, dt);
        } else {
            a.vel += other_vel_stored * a.slide_factor;
            a.start_pushback(rel_refl, 0.2, 0.0, dt);
        }
    } else if other_is_dashing {
        a.start_pushback(rel_refl * 0.75, 0.2, 0.66, dt);
    } else {
        if a.dash_timer < DASH_DURATION * 0.66 {
            a.dash_timer = DASH_DURATION * 0.66;
        }
        a.vel = Vec2::ZERO;
    }
}

/// `Actor.CollideWithObstacles`: cast against obstacles + alive players, project out wall normal
/// (`v - n*dot(v,n) - dir*0.01`), recurse once; depth 2 zeroes velocity/moveAmount.
fn collide_with_obstacles(
    map: &ArenaMap,
    players: &mut [PlayerBody],
    self_idx: usize,
    mv: Vec2,
    depth: u32,
    dt: f32,
) -> Vec2 {
    let depth = depth + 1;
    let len = mv.mag();
    if len <= 1e-6 {
        return mv;
    }
    let pos = players[self_idx].pos;
    let r = players[self_idx].radius;
    match circle_cast_world(map, players, self_idx, pos, r, mv, dt) {
        Some(HitKind::Player { other_idx, centroid, normal }) => {
            let a_vstored = players[self_idx].vel_stored;
            let a_dash = players[self_idx].is_dashing;
            let b_vstored = players[other_idx].vel_stored;
            let b_dash = players[other_idx].is_dashing;
            let b_normal = (players[other_idx].pos - pos).normalized();
            apply_player_collision(&mut players[self_idx], b_vstored, b_dash, normal, dt);
            apply_player_collision(&mut players[other_idx], a_vstored, a_dash, b_normal, dt);
            centroid - pos - (mv / len) * 0.01
        }
        Some(HitKind::Obstacle { normal }) => {
            let out = if depth < 2 {
                let slid = mv - normal * mv.dot(normal) - (mv / len) * 0.01;
                collide_with_obstacles(map, players, self_idx, slid, depth, dt)
            } else {
                Vec2::ZERO
            };
            players[self_idx].vel = out;
            out
        }
        None => mv,
    }
}

/// Step all players one `FixedUpdate` tick sequentially (matching Unity `Player.FixedUpdate` order).
pub fn step_players(
    players: &mut [PlayerBody],
    map: &ArenaMap,
    inputs: &[PlayerInputStep],
    dt: f32,
) {
    let n = players.len().min(inputs.len());
    for i in 0..n {
        if !players[i].alive {
            continue;
        }
        let inp = inputs[i];

        // Trigger Update-phase action starts if requested
        if inp.dash {
            players[i].start_dash(inp.move_vec);
        }
        if inp.attack {
            players[i].start_lunge(inp.move_vec);
        }

        // 1. WetFloor slide_factor / drag update (Actor.cs:695-718)
        players[i].update_wet_floor(map, dt);

        // 2. Pushback force BEFORE ApplyForces (Actor.cs:738)
        let push_f = players[i].calculate_pushback(dt);
        let sf = players[i].slide_factor;
        players[i].vel += push_f * dt * sf;

        // 3. ApplyForces: walk + dash + CooldownDash + lunge (Actor.cs:871-882)
        let walk_f = players[i].calculate_walk(inp.move_vec, dt);
        players[i].vel += walk_f * dt * sf;
        let dash_f = players[i].calculate_dash(dt);
        players[i].vel += dash_f * dt * sf;
        players[i].cooldown_dash(dt);
        let lunge_f = players[i].calculate_lunge(dt);
        players[i].vel += lunge_f * dt * sf;

        // 4. MoveActor: drag -> CheckForSquishing -> clamp -> CollideWithObstacles -> pos += mv*dt
        let drag = players[i].drag;
        if players[i].vel.mag() > 0.0 {
            players[i].vel *= (1.0 - drag * dt).clamp(0.0, 1.0);
        } else {
            players[i].vel = Vec2::ZERO;
        }
        players[i].pos = resolve_obstacle_overlap(map, players[i].pos, players[i].radius);

        let limit = SPEED_LIMIT * if players[i].is_dashing { 2.0 } else { 1.0 };
        players[i].vel = players[i].vel.clamp_magnitude(limit);

        let move_in = players[i].vel;
        let mv = collide_with_obstacles(map, players, i, move_in, 0, dt);
        players[i].pos += mv * dt;
        players[i].vel_stored = players[i].vel;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::FIXED_DT;

    #[test]
    fn armed_and_unarmed_walk_terminal_speeds() {
        let map = ArenaMap::empty_box(100.0);
        let mut armed = PlayerBody::new(Vec2::ZERO, 0.8778);
        let mut unarmed = PlayerBody::new(Vec2::ZERO, 0.8778);
        unarmed.is_disarmed = true;
        for _ in 0..180 {
            armed.step_walk(&map, Vec2::new(1.0, 0.0), FIXED_DT);
            unarmed.step_walk(&map, Vec2::new(1.0, 0.0), FIXED_DT);
        }
        assert!((armed.vel.x - 14.8486).abs() < 0.01, "armed={}", armed.vel.x);
        assert!((unarmed.vel.x - 17.0759).abs() < 0.01, "unarmed={}", unarmed.vel.x);
    }

    #[test]
    fn dash_runs_13_ticks_at_exact_unity_dt() {
        let map = ArenaMap::empty_box(100.0);
        let mut p = PlayerBody::new(Vec2::ZERO, 0.8778);
        let mut dashing_ticks = 0;
        let mut x_at_dash_end = 0.0;
        for tick in 0..30 {
            p.step_single(
                &map,
                PlayerInputStep {
                    move_vec: Vec2::new(1.0, 0.0),
                    dash: tick == 0,
                    attack: false,
                },
                FIXED_DT,
            );
            if p.is_dashing {
                dashing_ticks += 1;
                x_at_dash_end = p.pos.x;
            }
        }
        assert_eq!(dashing_ticks, 13, "expected 13 dashing ticks at dt=0.016666");
        // Unity Player.prefab dashDistanceInvulnerable = 9.45 wu over the 13 active dash ticks
        assert!((x_at_dash_end - 9.4546).abs() < 0.05, "dash travel x={x_at_dash_end}");
        // Post-dash coast (ticks 13..30) continues sliding forward under drag
        assert!(p.pos.x > x_at_dash_end + 1.0);
    }

    #[test]
    fn wet_floor_sets_slide_factor_and_drag() {
        let js = r#"{
            "scene": "Ice", "fixed_dt": 0.016666, "allow_oob": false, "destroy_discs_oob": false,
            "player_starting_discs": 1, "bounds": {"cx": 0, "cy": 0, "w": 50, "h": 50, "rot_z": 0},
            "player_spawns": [], "obstacles": [], "floors": [],
            "wet_floors": [{"shape": "box", "name": "Ice", "layer": "WetFloor", "is_trigger": true, "cx": 0, "cy": 0, "w": 20, "h": 20, "rot_z": 0}]
        }"#;
        let map = ArenaMap::from_json_str(js).unwrap();
        let mut p = PlayerBody::new(Vec2::ZERO, 0.8778);
        p.step_walk(&map, Vec2::new(1.0, 0.0), FIXED_DT);
        assert!((p.slide_factor - 0.25).abs() < 1e-6);
        assert!((p.drag - 1.0).abs() < 1e-6);
    }

    #[test]
    fn aim_move_lag_ramps_and_resets_on_stick_release() {
        let map = ArenaMap::empty_box(100.0);
        let mut p = PlayerBody::new(Vec2::ZERO, 0.8778);
        p.aim_move_lag = 1.0;
        p.step_walk(&map, Vec2::new(1.0, 0.0), FIXED_DT);
        assert!(p.aim_move_lag > 0.9 && p.aim_move_lag < 1.0);
        assert!(p.vel.x < 1.0, "expected heavily damped walk speed, got {}", p.vel.x);
        // Releasing stick resets aim_move_lag to 0 immediately
        p.step_walk(&map, Vec2::ZERO, FIXED_DT);
        assert_eq!(p.aim_move_lag, 0.0);
    }

    #[test]
    fn dash_slam_pushes_and_stuns_victim_and_stops_dasher() {
        let map = ArenaMap::empty_box(50.0);
        let mut a = PlayerBody::new(Vec2::new(0.0, 0.0), 0.8778);
        let b = PlayerBody::new(Vec2::new(2.0, 0.0), 0.8778);
        a.start_dash(Vec2::new(1.0, 0.0));
        a.vel_stored = a.vel;
        let mut players = [a, b];
        let inps = [
            PlayerInputStep { move_vec: Vec2::new(1.0, 0.0), dash: false, attack: false },
            PlayerInputStep::default(),
        ];
        step_players(&mut players, &map, &inps, FIXED_DT);
        assert!(players[1].is_stunned, "victim should be stunned by dash-slam");
        assert!(players[1].push_timer > 0.1, "victim should receive pushback");
        assert!(players[0].vel.mag() < 1e-4, "dasher should stop on impact, got {:?}", players[0].vel);
    }

    #[test]
    fn corner_stops_player_at_depth_2() {
        let map = ArenaMap::empty_box(10.0);
        let r = 0.8778;
        let mut p = PlayerBody::new(Vec2::new(10.0 - r, 10.0 - r), r);
        p.vel = Vec2::new(10.0, 10.0);
        p.step_walk(&map, Vec2::new(1.0, 1.0), FIXED_DT);
        assert!(p.vel.mag() < 1e-4, "corner depth-2 should zero velocity, got {:?}", p.vel);
    }
}
