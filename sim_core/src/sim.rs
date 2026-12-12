use std::f32::consts::FRAC_PI_2;

use rand::Rng;

use crate::config::Shape;
use crate::geom::{
    circle_shape_mtv, clamp_magnitude, point_in_shape, ray_bounds_dist, ray_shape_dist, wrap_angle,
};
use crate::state::{
    Boomerang, BoomerangState, Explosion, PowerUpBook, PowerUpKind, SimEvent, SimWorld, MAX_BOOKS,
    MAX_BOOMERANGS, MAX_EXPLOSIONS, NUM_PLAYERS, OBS_DIM,
};

const RAY_COUNT: usize = 16;

// Ground-truth Boomerang Fu physics constants from Assembly-CSharp.dll (Actor.cs, Player.cs, Disc.cs, Projectile.cs)
const ACTOR_DRAG: f32 = 11.0; // 1/s
const UNARMED_WALK_RATIO: f32 = 230.0 / 200.0; // +15% faster when disarmed
const AIM_MOVE_LAG_DUR: f32 = 0.5; // Actor.aimMoveLagDuration = 0.5f
const LUNGE_DURATION: f32 = 0.1125; // Actor.lungeDuration = 0.1125f
const DISC_MASS: f32 = 0.6; // Disc.prefab Rigidbody2D mass
const DISC_DRAG: f32 = 2.8; // Disc.prefab drag
const DISC_BOUNCINESS: f32 = 0.8; // Disc.cs: bounciness = 0.8f
const DISC_WALL_CAST_WU: f32 = 0.5; // Projectile.projectileColliderRadius = 0.5f wu
const MIN_DIST_FROM_OWNER_WU: f32 = 4.5; // Projectile.minDistanceFromOwner = 4.5f wu
const RELIFT_SPEED_WU: f32 = 22.5; // Disc.cs:638 relift threshold wu/s
const PROP_BREAK_BOOM_SPEED_WU: f32 = 15.0; // DestructableObstacle break speed wu/s
#[allow(dead_code)]
const DISC_OOB_MARGIN: f32 = 20.0; // pd beyond arena bounds before a disc is walled in
const PUSH_SPEED: f32 = 500.0; // Actor.pushSpeed
const OOB_DURATION_S: f32 = 3.0; // Player.outOfBoundsDuration (3.75 while boundary shrinks)
const FALL_AFFORDANCE_S: f32 = 0.33; // Actor.fallAffordance = 0.33f
const EXPLOSIVE_RESPAWN_S: f32 = 1.75; // Explosive disc respawn delay
const EXPLOSION_DURATION_S: f32 = 0.8; // Explosion.prefab explosionDuration
const EXPLOSION_LETHAL_S: f32 = 0.7; // explosionDuration - fadeDuration

const fn build_ray_dirs() -> [(f32, f32); RAY_COUNT] {
    [
        (1.0, 0.0),
        (0.92387953, 0.38268343),
        (0.70710678, 0.70710678),
        (0.38268343, 0.92387953),
        (0.0, 1.0),
        (-0.38268343, 0.92387953),
        (-0.70710678, 0.70710678),
        (-0.92387953, 0.38268343),
        (-1.0, 0.0),
        (-0.92387953, -0.38268343),
        (-0.70710678, -0.70710678),
        (-0.38268343, -0.92387953),
        (0.0, -1.0),
        (0.38268343, -0.92387953),
        (0.70710678, -0.70710678),
        (0.92387953, -0.38268343),
    ]
}

const RAY_DIRS: [(f32, f32); RAY_COUNT] = build_ray_dirs();

#[inline]
fn rotate_deg(x: f32, y: f32, deg: f32) -> (f32, f32) {
    let rad = deg.to_radians();
    let c = rad.cos();
    let s = rad.sin();
    (x * c - y * s, x * s + y * c)
}

#[derive(Debug, Clone, Copy)]
pub struct ParsedAction {
    pub move_x: f32,
    pub move_y: f32,
    pub throw_hold: bool,
    pub dash: bool,
    pub slash: bool,
}

impl ParsedAction {
    #[inline]
    pub fn from_slice(raw: &[f32]) -> Self {
        let mut mx = if raw.first().copied().unwrap_or(0.0).is_finite() {
            raw[0].clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let mut my = if raw.get(1).copied().unwrap_or(0.0).is_finite() {
            raw[1].clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let len_sq = mx * mx + my * my;
        if len_sq > 1.0 {
            let inv = 1.0 / len_sq.sqrt();
            mx *= inv;
            my *= inv;
        }
        let throw_hold = raw.get(2).copied().unwrap_or(0.0) >= 0.5;
        let dash = raw.get(3).copied().unwrap_or(0.0) >= 0.5;
        let slash = raw.get(4).copied().unwrap_or(0.0) >= 0.5;
        Self {
            move_x: mx,
            move_y: my,
            throw_hold,
            dash,
            slash,
        }
    }
}

impl SimWorld {
    #[inline]
    fn world_scale(&self) -> f32 {
        self.constants.meta.player_diameter_world_units.max(1e-3)
    }

    #[inline]
    fn actor_speed_limit(&self) -> f32 {
        40.0 / self.world_scale() // 22.7842 pd/s
    }

    #[inline]
    fn disc_throw_force(&self) -> f32 {
        self.constants.boomerang.recall_acceleration * DISC_MASS // 190.0 / 1.7556 = 108.2251 pd/s²
    }

    /// Advance simulation by exactly one 60 Hz tick.
    pub fn step(&mut self, raw_actions: &[[f32; 5]; NUM_PLAYERS]) {
        self.events.clear();
        for p in &mut self.players {
            p.clear_tick_counters();
        }
        if self.done {
            return;
        }

        self.tick += 1;
        let dt = self.dt;
        let mut actions = [ParsedAction {
            move_x: 0.0,
            move_y: 0.0,
            throw_hold: false,
            dash: false,
            slash: false,
        }; NUM_PLAYERS];
        for i in 0..NUM_PLAYERS {
            actions[i] = ParsedAction::from_slice(&raw_actions[i]);
        }

        // 1. Slash initiation (checked early so Dash-Slash Cancel works seamlessly!) & active slash frames
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            self.step_player_timers_and_respawns(i, dt);
        }

        // 1a. Active slash checks (prop break, PARRY, melee kill/clash/disarm). In the game these
        // are OnTriggerEnter2D callbacks that run after the previous tick's physics, so their
        // effects (velocity = 0, pushback) land BEFORE this tick's movement (verified: a disarmed
        // player's next velocity is exactly (1.25 + 4.17) * 0.8167 along the push).
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            self.step_player_slash_active(i, dt);
        }

        // 1b. Player.IsDisarmed bookkeeping (sticky; see Player::disarmed)
        for i in 0..NUM_PLAYERS {
            if self.players[i].boomerangs_held > 0 {
                self.players[i].disarmed = false;
            }
        }
        for b in self.boomerangs.iter() {
            if b.active && b.state == BoomerangState::Free {
                let o = b.owner_id as usize;
                if o < NUM_PLAYERS && self.players[o].boomerangs_held == 0 {
                    self.players[o].disarmed = true;
                }
            }
        }

        // 2. Character movement, Dash, Lunge forces + Multiplicative Drag + Swept Collisions
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            self.step_player_movement_and_dash(i, actions[i], dt);
        }

        // 3. Player-player separation & Dash-Slam collision
        self.resolve_player_player_collisions();

        // 5. Boomerang Aim / Charge / Pre-release Flick / Throw / Telekinetic Retrieve
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            self.step_player_throw_recall(i, actions[i], dt);
        }

        // 6. Advance Boomerangs (Throwing -> Returning -> Free -> Dropped, ApplySpin, Retrieve, Wall Ricochet, Catch, Kill)
        self.step_boomerangs(dt);

        // 7. Advance Wall-Occluded Expanding Explosions (Explosion.prefab)
        self.step_explosions(dt);

        // 8. Power-up book spawning & pickup
        self.step_powerups(dt);

        // 9. Lethal hazards (water / cliff / pit with 0.33s fall affordance)
        self.step_lethal_hazards(dt);

        // 9b. Out-of-bounds death timer
        self.step_out_of_bounds(dt);

        // 10. Sudden-death shrinking zone
        self.step_sudden_death(dt);

        // 11. Round end check
        let mut alive_count = 0usize;
        let mut last_alive = 0u8;
        for p in &self.players {
            if p.alive {
                alive_count += 1;
                last_alive = p.id;
            }
        }
        if self.active_players <= 1 {
            if alive_count == 0 {
                self.done = true;
                self.truncated = false;
                self.winner_id = None;
            }
        } else if alive_count <= 1 {
            self.done = true;
            self.truncated = false;
            self.winner_id = if alive_count == 1 {
                Some(last_alive)
            } else {
                None
            };
        } else if self.tick >= self.max_ticks {
            self.done = true;
            self.truncated = true;
            self.winner_id = None;
        }
    }

    fn step_player_timers_and_respawns(&mut self, idx: usize, dt: f32) {
        let p = &mut self.players[idx];
        if p.slash_cd > 0.0 {
            p.slash_cd = (p.slash_cd - dt).max(0.0);
        }
        if p.invuln_timer > 0.0 {
            p.invuln_timer = (p.invuln_timer - dt).max(0.0);
        }
        if p.stun_timer > 0.0 {
            p.stun_timer = (p.stun_timer - dt).max(0.0);
        }
        if p.lunge_lock_timer > 0.0 {
            p.lunge_lock_timer = (p.lunge_lock_timer - dt).max(0.0);
        }
        for slot in &mut p.disc_respawn_timers {
            if *slot > 0.0 {
                *slot = (*slot - dt).max(0.0);
                if *slot <= 0.0 && p.boomerangs_held < p.max_boomerangs {
                    p.boomerangs_held += 1;
                }
            }
        }
    }

    /// Actor.StartPushback. `direction` is in game units (its magnitude scales strength:
    /// pushStrength = pushSpeed * |direction|), converted to player-diameter units here.
    #[allow(dead_code)]
    pub fn start_pushback(&mut self, idx: usize, dir_x: f32, dir_y: f32, duration: f32, stun: f32) {
        let d = self.world_scale();
        let dt = 1.0 / 60.0;
        let p = &mut self.players[idx];
        if !p.alive {
            return;
        }
        // velocity += AddForce(direction * 2.5) (AddForce multiplies by dt)
        p.vx += dir_x * 2.5 * dt / d;
        p.vy += dir_y * 2.5 * dt / d;
        let mag = (dir_x * dir_x + dir_y * dir_y).sqrt();
        p.push_duration = duration;
        p.push_timer = duration;
        if mag > 1e-6 {
            p.push_dir_x = dir_x / mag;
            p.push_dir_y = dir_y / mag;
        } else {
            p.push_dir_x = 0.0;
            p.push_dir_y = 0.0;
        }
        p.push_strength = PUSH_SPEED * mag / d;
        if stun > 0.0 {
            p.stun_timer = stun;
        }
    }

    /// Swept circle (radius r) vs other alive players (radius r). Returns distance along
    /// the displacement to contact, the other player, and the contact normal (other -> me).
    fn cast_against_players(&self, idx: usize, dx: f32, dy: f32) -> Option<(f32, usize, f32, f32)> {
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-7 {
            return None;
        }
        let (ux, uy) = (dx / len, dy / len);
        let rs = self.constants.movement.player_radius * 2.0;
        let (px, py) = (self.players[idx].x, self.players[idx].y);
        let mut best: Option<(f32, usize, f32, f32)> = None;
        for j in 0..NUM_PLAYERS {
            if j == idx || !self.players[j].alive {
                continue;
            }
            let (ox, oy) = (px - self.players[j].x, py - self.players[j].y);
            let c = ox * ox + oy * oy - rs * rs;
            let b = ox * ux + oy * uy;
            if c <= 0.0 || b >= 0.0 {
                continue; // overlapping already (handled by separation) or moving away
            }
            let disc = b * b - c;
            if disc < 0.0 {
                continue;
            }
            let t = -b - disc.sqrt();
            if t < 0.0 || t > len {
                continue;
            }
            if best.map_or(true, |bb| t < bb.0) {
                let (cx, cy) = (px + ux * t - self.players[j].x, py + uy * t - self.players[j].y);
                let cl = (cx * cx + cy * cy).sqrt().max(1e-6);
                best = Some((t, j, cx / cl, cy / cl));
            }
        }
        best
    }

    /// Actor.CollisionEnter2D for a Player collider (Actor.cs ~1165-1218), mover = idx.
    fn player_collision_enter(&mut self, idx: usize, other: usize, nx: f32, ny: f32) {
        let d = self.world_scale();
        let reflect = |vx: f32, vy: f32| {
            let dn = vx * nx + vy * ny;
            (vx - 2.0 * dn * nx, vy - 2.0 * dn * ny)
        };
        let me_lunging = self.players[idx].lunge_lock_timer > 0.0;
        let me_dash = self.players[idx].dashing;
        let (mvs_x, mvs_y) = (self.players[idx].vs_x, self.players[idx].vs_y);
        let (ovs_x, ovs_y) = (self.players[other].vs_x, self.players[other].vs_y);
        let other_dash = self.players[other].dashing;
        if !me_lunging {
            let (rx, ry) = reflect(mvs_x, mvs_y);
            self.players[idx].vx = rx;
            self.players[idx].vy = ry;
        }
        // Pushback directions are in game units (start_pushback converts).
        let (rvx, rvy) = reflect((mvs_x - ovs_x) * d, (mvs_y - ovs_y) * d);
        if !me_dash {
            if other_dash {
                // StopLunge + dash-slam: push along dasher's velocity * dashSpeed * 0.5
                if self.players[idx].lunge_timer > 0.0 {
                    self.players[idx].lunge_timer = 0.0;
                    let lim = self.actor_speed_limit();
                    let p = &mut self.players[idx];
                    clamp_magnitude(&mut p.vx, &mut p.vy, lim);
                    p.vx *= 0.15;
                    p.vy *= 0.15;
                }
                let l = (ovs_x * ovs_x + ovs_y * ovs_y).sqrt().max(1e-6);
                self.start_pushback(idx, ovs_x / l * 660.0 * 0.5, ovs_y / l * 660.0 * 0.5, 0.19, 0.4);
            } else {
                self.players[idx].vx += ovs_x;
                self.players[idx].vy += ovs_y;
                self.start_pushback(idx, rvx, rvy, 0.2, 0.0);
            }
        } else if other_dash {
            self.start_pushback(idx, rvx * 0.75, rvy * 0.75, 0.2, 0.66);
        } else {
            let p = &mut self.players[idx];
            if p.dash_timer < p.dash_total_duration * 0.66 {
                p.dash_timer = p.dash_total_duration * 0.66;
            }
            p.vx = 0.0;
            p.vy = 0.0;
        }
    }

    fn point_over_hazard(&self, x: f32, y: f32) -> bool {
        self.arena.lethal_hazards.iter().any(|h| h.kills_player && point_in_shape(x, y, &h.shape))
    }

    fn circle_touches_hazard(&self, x: f32, y: f32, r: f32) -> bool {
        self.arena.lethal_hazards.iter().any(|h| {
            h.kills_player && (point_in_shape(x, y, &h.shape) || circle_shape_mtv(x, y, r, &h.shape).is_some())
        })
    }

    /// !Actor.IsDashSafeFromPosition (simplified: no moving floors / dash-through-walls branch).
    /// Uses the pre-dash velocity, as Dash() evaluates it before adding the dash impulse.
    pub fn dash_is_unsafe(&self, x: f32, y: f32, vx: f32, vy: f32, dx: f32, dy: f32) -> bool {
        let d = self.world_scale();
        let dt = self.dt;
        let r = self.constants.movement.player_radius;
        let carry = (1.0 - ACTOR_DRAG * dt).clamp(0.0, 1.0).powf(0.2 / dt) * 0.8;
        let (cx, cy) = (vx * carry, vy * carry);
        let mut p2 = (x + dx * 9.45 / d + cx, y + dy * 9.45 / d + cy);
        let mut p3 = (x + dx * 11.06 / d + cx, y + dy * 11.06 / d + cy);
        // Stop the projection at the first solid wall along the dash (coarse march).
        let len = ((p3.0 - x).powi(2) + (p3.1 - y).powi(2)).sqrt();
        let steps = (len / 0.1).ceil().max(1.0) as usize;
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            let (px, py) = (x + (p3.0 - x) * t, y + (p3.1 - y) * t);
            if self.overlaps_any_solid_wall(px, py, r) {
                let tb = (i - 1) as f32 / steps as f32;
                let stop = (x + (p3.0 - x) * tb, y + (p3.1 - y) * tb);
                p3 = stop;
                if ((p2.0 - x).powi(2) + (p2.1 - y).powi(2)).sqrt() > len * tb {
                    p2 = stop;
                }
                break;
            }
        }
        let mid = ((p2.0 + p3.0) * 0.5, (p2.1 + p3.1) * 0.5);
        self.point_over_hazard(p2.0, p2.1) || self.point_over_hazard(mid.0, mid.1) || self.point_over_hazard(p3.0, p3.1)
    }

    /// Actor.StopDashOnHazards + ActorWillMoveIntoHazard + StopDash(reduceVelocity).
    fn stop_dash_on_hazards(&mut self, idx: usize) {
        let dt = self.dt;
        let r = self.constants.movement.player_radius;
        let p = &self.players[idx];
        if !(p.stop_dash_on_hazards && !p.can_walk && p.stun_timer <= 0.0 && p.dash_timer > p.dash_total_duration * 0.5) {
            return;
        }
        let (px, py, pvx, pvy) = (p.x, p.y, p.vx, p.vy);
        let spd = (pvx * pvx + pvy * pvy).sqrt();
        if spd < 1e-5 {
            return;
        }
        let (nx, ny) = (px + pvx * dt, py + pvy * dt);
        let ahead = (px + pvx / spd * r * 2.0, py + pvy / spd * r * 2.0);
        let will = self.circle_touches_hazard(nx, ny, r * 0.95)
            && !self.point_over_hazard(px, py)
            && self.point_over_hazard(ahead.0, ahead.1);
        if will {
            let lim = self.actor_speed_limit() * 0.5;
            let p = &mut self.players[idx];
            if p.dash_timer < p.dash_total_duration {
                p.dash_cd -= p.dash_total_duration - p.dash_timer;
                p.dash_timer = p.dash_total_duration;
            }
            clamp_magnitude(&mut p.vx, &mut p.vy, lim);
            p.vx *= -0.5;
            p.vy *= -0.5;
        }
    }

    /// Actor.CalculatePushback, applied as velocity += AddForce(pushback) (dt twice in-game).
    fn apply_pushback(&mut self, idx: usize, dt: f32) {
        let p = &mut self.players[idx];
        if p.push_timer > 0.0 && p.push_duration > 0.0 {
            let t = p.push_timer / p.push_duration;
            let f = p.push_strength * t * dt * dt;
            p.vx += p.push_dir_x * f;
            p.vy += p.push_dir_y * f;
            p.push_timer -= dt;
        } else {
            p.push_timer = 0.0;
            p.push_strength = 0.0;
        }
    }

    fn step_player_movement_and_dash(&mut self, idx: usize, act: ParsedAction, dt: f32) {
        // Actor.FixedUpdate adds pushback before ApplyForces (walk/dash/lunge) and drag.
        self.apply_pushback(idx, dt);
        let d = self.world_scale();
        let speed_limit = self.actor_speed_limit();
        let player_r = self.constants.movement.player_radius;
        let caffeinated = self.players[idx].has_powerup(PowerUpKind::Caffeinated);
        let dash_through = self.players[idx].has_powerup(PowerUpKind::DashThroughWalls);
        let move_mag = (act.move_x * act.move_x + act.move_y * act.move_y).sqrt();

        // A. Check Melee Slash trigger FIRST (supports real Boomerang Fu Dash-Slash Cancel!)
        if act.slash
            && !self.players[idx].slashing
            && self.players[idx].slash_cd <= 0.0
            && self.players[idx].stun_timer <= 0.0
        {
            // Cancel dash cleanly if slashing out of dash (Actor.Attack() line 2578)
            if self.players[idx].dashing {
                self.players[idx].dashing = false;
                if self.players[idx].phasing_wall {
                    self.eject_player_from_interior_walls(idx);
                    self.players[idx].phasing_wall = false;
                }
            }

            let (lx, ly) = if move_mag > 0.05 {
                (act.move_x / move_mag, act.move_y / move_mag)
            } else {
                (self.players[idx].facing.cos(), self.players[idx].facing.sin())
            };

            let cd_mult = if caffeinated {
                self.constants.powerups.caffeinated.slash_cooldown_multiplier
            } else {
                1.0
            };
            let total_dur = self.constants.slash.windup_s
                + self.constants.slash.active_s
                + self.constants.slash.recovery_s;

            let p = &mut self.players[idx];
            p.facing = ly.atan2(lx);
            p.slashing = true;
            p.slash_phase_timer = 0.0;
            p.slash_total_duration = total_dur;
            // Dual-slash with Extra Boomerang (2 boomerangs held allows quick follow-up slash)
            if p.boomerangs_held >= 2 && !p.dual_slash_used {
                p.dual_slash_used = true;
                p.slash_cd = (self.constants.slash.active_s + 0.05) * cd_mult;
            } else {
                p.dual_slash_used = false;
                p.slash_cd = self.constants.slash.cooldown_s * cd_mult;
            }
            p.lunge_timer = LUNGE_DURATION;
            p.lunge_lock_timer = self.constants.slash.active_s + self.constants.slash.recovery_s;
            if p.boomerangs_held == 0 {
                p.lunge_lock_timer *= 0.85; // Player.Attack disarm branch: lungeCooldownTimer *= 0.85
            }
            p.lunge_dir_x = lx;
            p.lunge_dir_y = ly;
            p.slash_hit_players_mask = 0;
            p.slash_parried_boomerangs_mask = 0;
            p.charging = false;
            p.charge_timer = 0.0;
            p.clear_aim_queue();
            p.retrieve_charge = 0.0;
            // Instant lunge velocity impulse (Actor.cs:2591)
            p.vx += speed_limit * 0.66 * lx;
            p.vy += speed_limit * 0.66 * ly;

            let px = p.x;
            let py = p.y;
            self.events.push(SimEvent {
                event_type: "slash",
                tick: self.tick,
                killer_id: Some(idx as u8),
                victim_id: None,
                cause: None,
                x: px,
                y: py,
            });
        }

        // B. Dash trigger (Actor.cs:2143-2168, Player.cs:1402-1416)
        if act.dash
            && !self.players[idx].dashing
            && self.players[idx].dash_cd <= 0.0
            && self.players[idx].stun_timer <= 0.0
            && self.players[idx].lunge_lock_timer <= 0.0 // Actor.Dash: `|| isLunging` -> refuse
        {
            let (dx, dy) = if move_mag > 0.05 {
                (act.move_x / move_mag, act.move_y / move_mag)
            } else {
                (self.players[idx].facing.cos(), self.players[idx].facing.sin())
            };
            let base_dash_force = 660.0 / d;
            let dur_mult = if dash_through {
                self.constants.powerups.dash_through_walls.duration_multiplier
            } else {
                1.0
            };
            let phase_spd_mult = if dash_through {
                self.constants.powerups.dash_through_walls.speed_multiplier
            } else {
                1.0
            };
            let cd_mult = if caffeinated {
                self.constants.powerups.caffeinated.dash_cooldown_multiplier
            } else {
                1.0
            };
            let total_dur = self.constants.dash.duration_s * dur_mult;

            let p = &mut self.players[idx];
            p.dash_dir_x = dx;
            p.dash_dir_y = dy;
            p.facing = dy.atan2(dx);
            p.can_walk = false;
            p.can_rotate = false;
            p.dashing = true;
            p.dash_total_duration = total_dur;
            // Caffeinated starts dashTimer at 0.2 * dur with 1.25x dash force (Player.cs:1404)
            p.dash_timer = if caffeinated { total_dur * 0.2 } else { 0.0 };
            p.dash_force = base_dash_force * (if caffeinated { 1.25 } else { 1.0 }) * phase_spd_mult;
            p.dash_cd = self.constants.dash.cooldown_s * cd_mult;
            p.invuln_timer = p.invuln_timer.max(self.constants.dash.invulnerable_duration_s);
            p.phasing_wall = dash_through;
            p.phasing_extensions = 0;
            p.fall_timer = 0.0; // Dash saves player from water/cliff fall affordance!
            p.charging = false;
            p.charge_timer = 0.0;
            p.clear_aim_queue();
            p.retrieve_charge = 0.0;
            p.slashing = false;
            p.lunge_timer = 0.0;
            p.lunge_lock_timer = 0.0;
            let (sx, sy, svx, svy) = (p.x, p.y, p.vx, p.vy);
            let unsafe_dash = self.dash_is_unsafe(sx, sy, svx, svy, dx, dy);
            let p = &mut self.players[idx];
            p.stop_dash_on_hazards = unsafe_dash;
            // Instant dash velocity impulse (+speedLimit * 1.5, Actor.cs:2164)
            p.vx += speed_limit * 1.5 * dx;
            p.vy += speed_limit * 1.5 * dy;

            let px = p.x;
            let py = p.y;
            self.events.push(SimEvent {
                event_type: "dash",
                tick: self.tick,
                killer_id: Some(idx as u8),
                victim_id: None,
                cause: None,
                x: px,
                y: py,
            });
        }

        // Actor.FixedUpdate: StopDashOnHazards() runs before CalculateDash().
        self.stop_dash_on_hazards(idx);

        // C. CalculateDash() & CooldownDash() (Actor.cs:2171-2223, Player.cs:1427-1447)
        let mut dash_just_finished = false;
        if self.players[idx].dashing {
            if self.players[idx].dash_timer < self.players[idx].dash_total_duration {
                let t = (self.players[idx].dash_timer
                    / self.players[idx].dash_total_duration.max(1e-4))
                .clamp(0.0, 1.0);
                let ease_in = 1.0 - (FRAC_PI_2 * t).cos();
                let force = self.players[idx].dash_force * (1.0 - ease_in);
                let dx = self.players[idx].dash_dir_x;
                let dy = self.players[idx].dash_dir_y;
                self.players[idx].dash_timer += dt;
                self.players[idx].vx += dx * force * dt;
                self.players[idx].vy += dy * force * dt;
            } else {
                // Dash Through Walls dynamic wall-exit extension (Player.cs:1431-1444)
                let still_in_wall = self.players[idx].phasing_wall
                    && self.overlaps_any_interior_wall(
                        self.players[idx].x,
                        self.players[idx].y,
                        0.3 / d,
                    );
                if still_in_wall && self.players[idx].phasing_extensions < 10 {
                    let dur = self.players[idx].dash_total_duration;
                    self.players[idx].dash_timer = dur * 0.4;
                    self.players[idx].phasing_extensions += 1;
                    if self.players[idx].dash_cd < dur {
                        self.players[idx].dash_cd = dur;
                    }
                    self.players[idx].invuln_timer = self.players[idx].invuln_timer.max(0.05);
                } else {
                    self.players[idx].dashing = false;
                    dash_just_finished = true;
                }
            }
        }

        // CooldownDash(): can_walk & can_rotate stay false during entire dash_cd coast unless slashing canceled it
        if self.players[idx].dash_cd > 0.0 {
            self.players[idx].dash_cd = (self.players[idx].dash_cd - dt).max(0.0);
            if self.players[idx].dash_cd > 0.0 && !self.players[idx].slashing {
                self.players[idx].can_walk = false;
                self.players[idx].can_rotate = false;
            } else if self.players[idx].dash_cd <= 0.0 {
                self.players[idx].can_walk = true;
                self.players[idx].can_rotate = true;
            }
        } else {
            self.players[idx].can_walk = true;
            self.players[idx].can_rotate = true;
        }

        // D. CalculateLunge() CubicIn force (Actor.cs:2460)
        if self.players[idx].lunge_timer > 0.0 {
            let u = (self.players[idx].lunge_timer / LUNGE_DURATION).clamp(0.0, 1.0);
            let lunge_force = (800.0 / d) * (u * u * u);
            let lx = self.players[idx].lunge_dir_x;
            let ly = self.players[idx].lunge_dir_y;
            self.players[idx].vx += lx * lunge_force * dt;
            self.players[idx].vy += ly * lunge_force * dt;
            self.players[idx].lunge_timer = (self.players[idx].lunge_timer - dt).max(0.0);
        }

        // E. Walk Force + Multiplicative Drag (Actor.cs:844-897, Player.cs:1335-1373)
        let drag_mult = (1.0 - ACTOR_DRAG * dt).clamp(0.0, 1.0);
        let walk_force_armed = self.constants.movement.max_speed * ACTOR_DRAG / drag_mult.max(1e-4);
        let mut move_force = if self.players[idx].disarmed {
            walk_force_armed * UNARMED_WALK_RATIO
        } else {
            walk_force_armed
        };
        if caffeinated {
            move_force *= self.constants.powerups.caffeinated.move_speed_multiplier;
        }
        // Plant feet immediately on tick 0 when holding throw/retrieve (aimSpeed = 0, retrieveSpeed = 0)
        let will_charge_now = act.throw_hold
            && self.players[idx].boomerangs_held > 0
            && !self.players[idx].dashing
            && !self.players[idx].slashing
            && self.players[idx].stun_timer <= 0.0;
        let will_retrieve_now = act.throw_hold
            && self.players[idx].boomerangs_held == 0
            && !self.players[idx].dashing
            && !self.players[idx].slashing
            && self.players[idx].stun_timer <= 0.0
            && self
                .boomerangs
                .iter()
                .any(|b| b.active && b.owner_id == idx as u8 && !b.explosive);
        if self.players[idx].charging || will_charge_now {
            move_force *= self.constants.movement.charge_move_speed_multiplier; // 0.0 -> feet planted!
        } else if self.players[idx].aim_move_lag > 0.0 {
            self.players[idx].aim_move_lag =
                (self.players[idx].aim_move_lag - dt / AIM_MOVE_LAG_DUR).max(0.0);
            let lag_eased = (FRAC_PI_2 * self.players[idx].aim_move_lag).sin();
            move_force *= 1.0 - lag_eased;
        }
        if self.players[idx].retrieve_charge > 0.0 || will_retrieve_now {
            move_force = 0.0; // retrieveSpeed = 0f: feet planted while pulling disc
        }

        let is_lunging = self.players[idx].lunge_lock_timer > 0.0;
        let is_stunned = self.players[idx].stun_timer > 0.0;

        // Slerp facing rotation (Actor.cs:1490-1495)
        if self.players[idx].can_rotate && !is_lunging && !is_stunned && move_mag > 0.05 {
            let target_angle = act.move_y.atan2(act.move_x);
            let diff = wrap_angle(target_angle - self.players[idx].facing);
            let slerp_t = (dt * self.constants.movement.turn_rate_rad_s).clamp(0.0, 1.0);
            self.players[idx].facing = wrap_angle(self.players[idx].facing + diff * slerp_t);
        }

        if self.players[idx].can_walk && !is_lunging && !is_stunned && !self.players[idx].dashing {
            self.players[idx].vx += act.move_x * move_force * dt;
            self.players[idx].vy += act.move_y * move_force * dt;
        }

        // Apply multiplicative drag & speed cap (MoveActor() lines 847-866)
        self.players[idx].vx *= drag_mult;
        self.players[idx].vy *= drag_mult;
        let cap = if self.players[idx].dashing {
            speed_limit * 2.0
        } else {
            speed_limit
        };
        clamp_magnitude(&mut self.players[idx].vx, &mut self.players[idx].vy, cap);

        // Strict invariant: phasing_wall may ONLY be active while holding DashThroughWalls
        if !dash_through {
            self.players[idx].phasing_wall = false;
        }

        // Actor.CollideWithObstacles vs other players: circle-cast; on hit, stop at contact
        // (centroid - 0.01 along dir) and run CollisionEnter2D on the mover.
        let prev_x = self.players[idx].x;
        let prev_y = self.players[idx].y;
        let mut disp_x = self.players[idx].vx * dt;
        let mut disp_y = self.players[idx].vy * dt;
        let mut hit_player = false;
        if let Some((t_hit, other, nx, ny)) = self.cast_against_players(idx, disp_x, disp_y) {
            let len = (disp_x * disp_x + disp_y * disp_y).sqrt();
            let keep = ((t_hit - 0.01 / self.world_scale()) / len.max(1e-6)).max(0.0);
            disp_x *= keep;
            disp_y *= keep;
            hit_player = true;
            self.player_collision_enter(idx, other, nx, ny);
        }

        // Swept / adaptive fine substepped integration:
        // - When not clamped by a player contact, integrate live post-collision velocity so wall
        //   contact immediately cancels inward velocity and prevents corner hammering.
        // - When clamped by player contact, substep the pre-contact displacement cleanly while
        //   preserving the post-contact reflected/pushback velocity set by player_collision_enter.
        let disp_len = (disp_x * disp_x + disp_y * disp_y).sqrt();
        let max_substep = (player_r * 0.14).max(0.04); // <= 0.07 pd per substep
        let substeps = ((disp_len / max_substep).ceil() as usize).clamp(1, 64);
        let sub_dt = dt / substeps as f32;
        let clamped_dx = disp_x / substeps as f32;
        let clamped_dy = disp_y / substeps as f32;
        let is_dashing_now = self.players[idx].dashing || dash_just_finished;
        let is_phasing = self.players[idx].phasing_wall && dash_through;

        for _ in 0..substeps {
            let (step_dx, step_dy) = if hit_player {
                (clamped_dx, clamped_dy)
            } else {
                (self.players[idx].vx * sub_dt, self.players[idx].vy * sub_dt)
            };
            if step_dx.abs() < 1e-7 && step_dy.abs() < 1e-7 {
                break;
            }
            self.players[idx].x += step_dx;
            self.players[idx].y += step_dy;
            self.resolve_player_world_collisions(idx, is_dashing_now, is_phasing);
        }

        // Swept center-segment anti-tunneling guard when not phasing through walls:
        // guarantees zero tunneling even against razor-thin walls at maximum Caffeinated dash speed.
        if !is_phasing {
            self.guard_player_segment_no_tunnel(idx, prev_x, prev_y, is_dashing_now);
        }

        // MoveActor: velocityStored = velocity (after collisions)
        self.players[idx].vs_x = self.players[idx].vx;
        self.players[idx].vs_y = self.players[idx].vy;

        if dash_just_finished {
            if self.players[idx].phasing_wall {
                self.eject_player_from_interior_walls(idx);
            }
            self.players[idx].phasing_wall = false;
        }
    }

    fn guard_player_segment_no_tunnel(
        &mut self,
        idx: usize,
        prev_x: f32,
        prev_y: f32,
        is_dashing: bool,
    ) {
        let cur_x = self.players[idx].x;
        let cur_y = self.players[idx].y;
        let seg_x = cur_x - prev_x;
        let seg_y = cur_y - prev_y;
        let seg_len = (seg_x * seg_x + seg_y * seg_y).sqrt();
        if seg_len <= 1e-5 {
            return;
        }
        let ux = seg_x / seg_len;
        let uy = seg_y / seg_len;
        let player_r = self.constants.movement.player_radius;

        let mut earliest_t: Option<f32> = None;
        for wall in &self.arena.solid_walls {
            if let Some(t) = ray_shape_dist(prev_x, prev_y, ux, uy, seg_len, wall) {
                if t > 1e-4 && earliest_t.map_or(true, |best| t < best) {
                    earliest_t = Some(t);
                }
            }
        }
        for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
            if self.prop_broken[prop_idx]
                || !prop.blocks_movement
                || (is_dashing && prop.breaks_on_dash)
            {
                continue;
            }
            if let Some(t) = ray_shape_dist(prev_x, prev_y, ux, uy, seg_len, &prop.shape) {
                if t > 1e-4 && earliest_t.map_or(true, |best| t < best) {
                    earliest_t = Some(t);
                }
            }
        }

        if let Some(t_hit) = earliest_t {
            let safe_t = (t_hit - player_r - 1e-3).max(0.0);
            self.players[idx].x = prev_x + ux * safe_t;
            self.players[idx].y = prev_y + uy * safe_t;
            let vn = self.players[idx].vx * ux + self.players[idx].vy * uy;
            if vn > 0.0 {
                self.players[idx].vx -= vn * ux;
                self.players[idx].vy -= vn * uy;
            }
            self.resolve_player_world_collisions(idx, is_dashing, false);
        }
    }

    fn resolve_player_world_collisions(&mut self, idx: usize, is_dashing: bool, is_phasing: bool) {
        let player_r = self.constants.movement.player_radius;
        let num_props = self.arena.breakable_props.len();

        // Unified multi-iteration solver for solid walls + blocking breakable props
        // (early-exits on first clean pass so open-space movement stays fast).
        for _ in 0..4 {
            let mut hit_any = false;

            for prop_idx in 0..num_props {
                if self.prop_broken[prop_idx] {
                    continue;
                }
                let px = self.players[idx].x;
                let py = self.players[idx].y;
                let prop = &self.arena.breakable_props[prop_idx];
                if let Some(mtv) = circle_shape_mtv(px, py, player_r, &prop.shape) {
                    if is_dashing && prop.breaks_on_dash {
                        let (cx, cy, _) = prop.shape.center_and_radius();
                        self.prop_broken[prop_idx] = true;
                        self.events.push(SimEvent {
                            event_type: "prop_break",
                            tick: self.tick,
                            killer_id: Some(idx as u8),
                            victim_id: None,
                            cause: Some("dash".to_string()),
                            x: cx,
                            y: cy,
                        });
                    } else if prop.blocks_movement && !is_phasing {
                        self.players[idx].x += mtv.push_x + mtv.normal_x * 1e-4;
                        self.players[idx].y += mtv.push_y + mtv.normal_y * 1e-4;
                        let vn = self.players[idx].vx * mtv.normal_x
                            + self.players[idx].vy * mtv.normal_y;
                        if vn < 0.0 {
                            self.players[idx].vx -= vn * mtv.normal_x;
                            self.players[idx].vy -= vn * mtv.normal_y;
                        }
                        hit_any = true;
                    }
                }
            }

            for wall in &self.arena.solid_walls {
                if is_phasing && !wall.is_perimeter() {
                    continue;
                }
                let px = self.players[idx].x;
                let py = self.players[idx].y;
                if let Some(mtv) = circle_shape_mtv(px, py, player_r, wall) {
                    self.players[idx].x += mtv.push_x + mtv.normal_x * 1e-4;
                    self.players[idx].y += mtv.push_y + mtv.normal_y * 1e-4;
                    let vn =
                        self.players[idx].vx * mtv.normal_x + self.players[idx].vy * mtv.normal_y;
                    if vn < 0.0 {
                        self.players[idx].vx -= vn * mtv.normal_x;
                        self.players[idx].vy -= vn * mtv.normal_y;
                    }
                    hit_any = true;
                }
            }

            if !hit_any {
                break;
            }
        }
    }

    fn overlaps_any_solid_wall(&self, px: f32, py: f32, r: f32) -> bool {
        for wall in &self.arena.solid_walls {
            if circle_shape_mtv(px, py, r, wall).is_some() {
                return true;
            }
        }
        false
    }

    fn overlaps_any_interior_wall(&self, px: f32, py: f32, r: f32) -> bool {
        for wall in &self.arena.solid_walls {
            if !wall.is_perimeter() && circle_shape_mtv(px, py, r, wall).is_some() {
                return true;
            }
        }
        false
    }

    fn eject_player_from_interior_walls(&mut self, idx: usize) {
        let player_r = self.constants.movement.player_radius;
        let px = self.players[idx].x;
        let py = self.players[idx].y;
        if !self.overlaps_any_solid_wall(px, py, player_r) {
            return;
        }

        let dir_x = self.players[idx].dash_dir_x;
        let dir_y = self.players[idx].dash_dir_y;
        let max_clear = self
            .constants
            .powerups
            .dash_through_walls
            .max_wall_thickness_clearance;
        let bounds = self.arena.bounds.clone();

        let step_dist = 0.15f32;
        let steps = (max_clear / step_dist).ceil() as usize;
        for s in 1..=steps {
            let dist = s as f32 * step_dist;
            let tx = px + dir_x * dist;
            let ty = py + dir_y * dist;
            if tx < bounds.min_x + player_r
                || tx > bounds.max_x - player_r
                || ty < bounds.min_y + player_r
                || ty > bounds.max_y - player_r
            {
                break;
            }
            if !self.overlaps_any_solid_wall(tx, ty, player_r) {
                self.players[idx].x = tx;
                self.players[idx].y = ty;
                return;
            }
        }

        for _ in 0..8 {
            let mut moved = false;
            for wall in &self.arena.solid_walls {
                let cx = self.players[idx].x;
                let cy = self.players[idx].y;
                if let Some(mtv) = circle_shape_mtv(cx, cy, player_r, wall) {
                    self.players[idx].x += mtv.push_x;
                    self.players[idx].y += mtv.push_y;
                    moved = true;
                }
            }
            self.players[idx].x = self.players[idx]
                .x
                .clamp(bounds.min_x + player_r, bounds.max_x - player_r);
            self.players[idx].y = self.players[idx]
                .y
                .clamp(bounds.min_y + player_r, bounds.max_y - player_r);
            if !moved {
                break;
            }
        }
    }

    fn resolve_player_player_collisions(&mut self) {
        let min_dist = self.constants.movement.player_radius * 2.0;
        let min_dist_sq = min_dist * min_dist;

        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            for j in (i + 1)..NUM_PLAYERS {
                if !self.players[j].alive {
                    continue;
                }
                let dx = self.players[j].x - self.players[i].x;
                let dy = self.players[j].y - self.players[i].y;
                let d2 = dx * dx + dy * dy;
                if d2 < min_dist_sq {
                    let dist = d2.sqrt();
                    let (nx, ny) = if dist > 1e-5 {
                        (dx / dist, dy / dist)
                    } else {
                        (1.0, 0.0)
                    };
                    let push = 0.5 * (min_dist - dist);
                    let prev_ix = self.players[i].x;
                    let prev_iy = self.players[i].y;
                    let prev_jx = self.players[j].x;
                    let prev_jy = self.players[j].y;
                    self.players[i].x -= nx * push;
                    self.players[i].y -= ny * push;
                    self.players[j].x += nx * push;
                    self.players[j].y += ny * push;

                    let dash_i = self.players[i].dashing;
                    let dash_j = self.players[j].dashing;
                    let phase_i = self.players[i].phasing_wall
                        && self.players[i].has_powerup(PowerUpKind::DashThroughWalls);
                    let phase_j = self.players[j].phasing_wall
                        && self.players[j].has_powerup(PowerUpKind::DashThroughWalls);
                    self.resolve_player_world_collisions(i, dash_i, phase_i);
                    self.resolve_player_world_collisions(j, dash_j, phase_j);
                    if !phase_i {
                        self.guard_player_segment_no_tunnel(i, prev_ix, prev_iy, dash_i);
                    }
                    if !phase_j {
                        self.guard_player_segment_no_tunnel(j, prev_jx, prev_jy, dash_j);
                    }
                }
            }
        }
    }

    #[inline]
    fn is_in_slash_arc(&self, attacker_idx: usize, tx: f32, ty: f32, target_radius: f32) -> bool {
        let p = &self.players[attacker_idx];
        let dx = tx - p.x;
        let dy = ty - p.y;
        let dist = (dx * dx + dy * dy).sqrt();
        let max_range = self.constants.slash.range + target_radius;
        if dist > max_range {
            return false;
        }
        if dist < 1e-4 {
            return true;
        }
        let angle = dy.atan2(dx);
        let diff = wrap_angle(angle - p.facing).abs();
        let half_arc = (self.constants.slash.arc_angle_deg * 0.5).to_radians();
        diff <= half_arc + 0.12
    }

    #[inline]
    fn is_player_slash_active(&self, idx: usize) -> bool {
        let p = &self.players[idx];
        p.alive
            && p.slashing
            && p.slash_phase_timer >= self.constants.slash.windup_s
            && p.slash_phase_timer <= self.constants.slash.windup_s + self.constants.slash.active_s
    }

    fn step_player_slash_active(&mut self, idx: usize, dt: f32) {
        if !self.players[idx].slashing {
            return;
        }

        // Check active window BEFORE incrementing timer so windup_s == 0.0 is active on tick 0!
        if self.is_player_slash_active(idx) {
            // A. Breakable props in slash arc
            let num_props = self.arena.breakable_props.len();
            for prop_idx in 0..num_props {
                if self.prop_broken[prop_idx]
                    || !self.arena.breakable_props[prop_idx].breaks_on_slash
                {
                    continue;
                }
                let (cx, cy, r) = self.arena.breakable_props[prop_idx]
                    .shape
                    .center_and_radius();
                if self.is_in_slash_arc(idx, cx, cy, r) {
                    self.prop_broken[prop_idx] = true;
                    self.events.push(SimEvent {
                        event_type: "prop_break",
                        tick: self.tick,
                        killer_id: Some(idx as u8),
                        victim_id: None,
                        cause: Some("slash".to_string()),
                        x: cx,
                        y: cy,
                    });
                }
            }

            // B. Mid-air PARRY boomerangs in slash arc
            let boom_r = self.constants.boomerang.radius;
            for b_idx in 0..MAX_BOOMERANGS {
                if !self.boomerangs[b_idx].active {
                    continue;
                }
                if (self.players[idx].slash_parried_boomerangs_mask & (1u16 << b_idx)) != 0 {
                    continue;
                }
                let b = self.boomerangs[b_idx];
                if b.state == BoomerangState::Dropped || b.state == BoomerangState::Inactive {
                    continue;
                }
                if self.is_in_slash_arc(idx, b.x, b.y, boom_r + 0.3) {
                    self.parry_boomerang(idx, b_idx);
                }
            }

            // C. Melee kill other players in slash arc (LOS-checked against solid walls)
            // TODO(parity): the real MeleeCollider is a 9-point polygon (Player.prefab) tested
            // against the target's DamageCollider; this arc approximation registers some hits a
            // tick early. Needs the polygon vertices from the ripped prefab.
            let player_r = self.constants.movement.player_radius;
            for target_idx in 0..NUM_PLAYERS {
                if target_idx == idx || !self.players[target_idx].alive {
                    continue;
                }
                if (self.players[idx].slash_hit_players_mask & (1u8 << target_idx)) != 0 {
                    continue;
                }
                let tx = self.players[target_idx].x;
                let ty = self.players[target_idx].y;
                if self.is_in_slash_arc(idx, tx, ty, player_r)
                    && !self.segment_blocked_by_wall(
                        self.players[idx].x,
                        self.players[idx].y,
                        tx,
                        ty,
                    )
                {
                    self.players[idx].slash_hit_players_mask |= 1u8 << target_idx;
                    self.resolve_melee_hit(idx, target_idx);
                }
            }
        }

        self.players[idx].slash_phase_timer += dt;
        if self.players[idx].slash_phase_timer >= self.players[idx].slash_total_duration {
            self.players[idx].slashing = false;
            self.players[idx].slash_phase_timer = 0.0;
        }
    }

    /// Actor.OnTriggerEnter2D for an attacker's Melee/Disarm collider touching `target`.
    /// - unarmed attacker (no disc): DisarmCollider -> GetDisarmed (push 30u, 0.5s;
    ///   stun 0.8s if target armed else 0.5s; target drops a disc)
    /// - armed attacker vs target mid-attack facing them: blades clash (Actor.cs ~1906):
    ///   each side stops, StopLunge, push 24*1.5u away for 0.4s with 0.4s stun
    /// - otherwise: melee kill
    fn resolve_melee_hit(&mut self, att: usize, target: usize) {
        // Actor.OnDamageColliderTriggered: ignored while target IsDashing or IsInvulnerable
        if self.players[target].dashing || self.players[target].invuln_timer > 0.0 {
            return;
        }
        let (ax, ay) = (self.players[att].x, self.players[att].y);
        let (tx, ty) = (self.players[target].x, self.players[target].y);
        let (dx, dy) = (tx - ax, ty - ay);
        let l = (dx * dx + dy * dy).sqrt().max(1e-6);
        let (ux, uy) = (dx / l, dy / l); // attacker -> target
        if self.players[att].boomerangs_held == 0 {
            let target_armed = self.players[target].boomerangs_held > 0;
            let already_stunned = self.players[target].stun_timer > 0.0;
            {
                let t = &mut self.players[target];
                t.slashing = false; // InterruptAttack
                t.lunge_timer = 0.0;
                t.charging = false;
                t.charge_timer = 0.0;
                t.vx = 0.0;
                t.vy = 0.0;
            }
            let stun = if already_stunned { 0.0 } else if target_armed { 0.8 } else { 0.5 };
            self.start_pushback(target, ux * 30.0, uy * 30.0, 0.5, stun);
            if target_armed {
                self.drop_disc(target, ux * 1.5, uy * 1.5);
            }
            self.events.push(SimEvent {
                event_type: "disarm",
                tick: self.tick,
                killer_id: Some(att as u8),
                victim_id: Some(target as u8),
                cause: Some("slash".to_string()),
                x: tx,
                y: ty,
            });
            return;
        }
        let tf = self.players[target].facing;
        let target_facing_attacker = -(ux * tf.cos() + uy * tf.sin()) > 0.0;
        if self.players[target].slashing && target_facing_attacker {
            for (me, sign) in [(att, -1.0f32), (target, 1.0f32)] {
                let lim = self.actor_speed_limit();
                let p = &mut self.players[me];
                if p.lunge_timer > 0.0 {
                    p.lunge_timer = 0.0;
                    clamp_magnitude(&mut p.vx, &mut p.vy, lim);
                    p.vx *= 0.15;
                    p.vy *= 0.15;
                }
                p.vx = 0.0;
                p.vy = 0.0;
                p.slashing = false;
                self.start_pushback(me, sign * ux * 36.0, sign * uy * 36.0, 0.4, 0.4);
            }
            self.events.push(SimEvent {
                event_type: "clash",
                tick: self.tick,
                killer_id: Some(att as u8),
                victim_id: Some(target as u8),
                cause: None,
                x: tx,
                y: ty,
            });
            return;
        }
        self.apply_lethal_hit(target, Some(att as u8), "slash", false);
    }

    /// Player.DropDisc: one held disc becomes a Dropped disc at the player's feet.
    /// `vel_x/vel_y` in game units/s.
    fn drop_disc(&mut self, idx: usize, vel_x: f32, vel_y: f32) {
        if self.players[idx].boomerangs_held == 0 {
            return;
        }
        let Some(slot) = self.boomerangs.iter().position(|b| !b.active) else { return };
        let d = self.world_scale();
        let id = self.next_boomerang_id;
        self.next_boomerang_id += 1;
        let mut b = Boomerang::empty();
        b.active = true;
        b.id = id;
        b.owner_id = idx as u8;
        b.x = self.players[idx].x;
        b.y = self.players[idx].y;
        b.vx = vel_x / d;
        b.vy = vel_y / d;
        b.state = BoomerangState::Dropped;
        self.boomerangs[slot] = b;
        self.players[idx].boomerangs_held -= 1;
    }

    fn parry_boomerang(&mut self, player_idx: usize, boom_idx: usize) {
        let facing = self.players[player_idx].facing;
        let tap_limit = self.constants.boomerang.tap_throw_speed;
        let max_limit = self.constants.boomerang.max_charge_throw_speed;
        let parry_mult = self.constants.slash.parry_deflect_speed_multiplier;

        let is_own = self.boomerangs[boom_idx].owner_id == player_idx as u8
            && self.boomerangs[boom_idx].deflected_by.is_none();

        let cur_spd = {
            let b = &self.boomerangs[boom_idx];
            (b.vx * b.vx + b.vy * b.vy).sqrt()
        };
        if is_own {
            let b = &mut self.boomerangs[boom_idx];
            // Slashing own boomerang launches a full-power throw (Disc.cs:1195)
            b.aim_power = 1.0;
            b.speed_limit = max_limit;
            b.throw_dir_x = facing.cos();
            b.throw_dir_y = facing.sin();
            b.throw_timer = 0.0;
            b.throw_duration = 0.30;
            b.throw_strength = self.constants.boomerang.recall_acceleration * DISC_MASS * 2.0;
            b.vx = facing.cos() * max_limit;
            b.vy = facing.sin() * max_limit;
            b.state = BoomerangState::Throwing;
            b.is_spinning = false;
        } else {
            // Projectile.CollisionEnter2D(MeleeCollider) for an enemy disc (Projectile.cs:560-610):
            // reflect off the deflector->disc normal, Bounce (x0.8), then StartFreeform(2000) impulse.
            let d = self.world_scale();
            let (px, py) = (self.players[player_idx].x, self.players[player_idx].y);
            let owner = self.boomerangs[boom_idx].owner_id as usize;
            let (ox, oy) = (self.players[owner].x, self.players[owner].y);
            let b = &mut self.boomerangs[boom_idx];
            let norm = |x: f32, y: f32| {
                let l = (x * x + y * y).sqrt();
                if l > 1e-6 { (x / l, y / l) } else { (0.0, 0.0) }
            };
            let reflect = |vx: f32, vy: f32, nx: f32, ny: f32| {
                let k = 2.0 * (vx * nx + vy * ny);
                (vx - k * nx, vy - k * ny)
            };
            let (mut nx, mut ny) = norm(b.x - px, b.y - py);
            let (vx, vy) = (b.vx, b.vy);
            let (v4x, v4y) = (-cur_spd * nx, -cur_spd * ny);
            let (vnx, vny) = norm(vx, vy);
            let dt = vnx * nx + vny * ny;
            let (mut v3x, mut v3y) = if dt > 0.0 {
                (v4x, v4y)
            } else if dt > -0.5 {
                (vx * 0.25 + v4x * 0.75, vy * 0.25 + v4y * 0.75)
            } else {
                (vx, vy)
            };
            if cur_spd < 0.1 / d {
                v3x = -nx;
                v3y = -ny;
            }
            let (rx, ry) = norm(reflect(v3x, v3y, nx, ny).0, reflect(v3x, v3y, nx, ny).1);
            let (tox, toy) = norm(ox - b.x, oy - b.y);
            if rx * tox + ry * toy > 0.9 {
                let (c, sn) = ((-45f32).to_radians().cos(), (-45f32).to_radians().sin());
                (v3x, v3y) = (v3x * c - v3y * sn, v3x * sn + v3y * c);
            }
            let (rx, ry) = norm(reflect(v3x, v3y, nx, ny).0, reflect(v3x, v3y, nx, ny).1);
            let (tdx, tdy) = norm(px - b.x, py - b.y);
            if rx * tdx + ry * tdy > 0.9 {
                nx = -nx;
                ny = -ny;
            }
            // Projectile.Bounce
            let min_v = b.speed_limit * 0.05;
            if (v3x * v3x + v3y * v3y).sqrt() < min_v {
                let (ux, uy) = norm(v3x, v3y);
                v3x = ux * min_v;
                v3y = uy * min_v;
            }
            let (bx2, by2) = reflect(v3x, v3y, nx, ny);
            b.vx = bx2 * DISC_BOUNCINESS;
            b.vy = by2 * DISC_BOUNCINESS;
            // StartFreeform(2000): impulse along the new direction (ForceMode2D.Impulse / mass)
            let (fx, fy) = norm(b.vx, b.vy);
            let imp = 2000.0 / DISC_MASS / d;
            b.vx += fx * imp;
            b.vy += fy * imp;
            b.state = BoomerangState::Free;
            b.deflected_by = Some(player_idx as u8);
            b.is_spinning = false;
            let _ = (tap_limit, parry_mult);
        }
        let b = &mut self.boomerangs[boom_idx];
        b.parry_grace_timer = 0.16;
        b.can_collide_with_owner = true;

        let bx = b.x;
        let by = b.y;
        self.players[player_idx].slash_parried_boomerangs_mask |= 1u16 << boom_idx;
        self.players[player_idx].parries += 1;
        self.players[player_idx].tick_parries += 1;
        // Real game resets attack cooldown to 0.15s after parry (Actor.cs:1878)
        self.players[player_idx].slash_cd = self.players[player_idx].slash_cd.min(0.15);
        self.players[player_idx].invuln_timer = self.players[player_idx].invuln_timer.max(0.15);

        self.events.push(SimEvent {
            event_type: "parry",
            tick: self.tick,
            killer_id: Some(player_idx as u8),
            victim_id: None,
            cause: Some("slash_parry".to_string()),
            x: bx,
            y: by,
        });
    }

    fn segment_blocked_by_wall(&self, ax: f32, ay: f32, bx: f32, by: f32) -> bool {
        let dx = bx - ax;
        let dy = by - ay;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < 1e-4 {
            return false;
        }
        let ux = dx / dist;
        let uy = dy / dist;
        for wall in &self.arena.solid_walls {
            if let Some(t) = ray_shape_dist(ax, ay, ux, uy, dist, wall) {
                if t > 1e-3 && t < dist - 1e-3 {
                    return true;
                }
            }
        }
        false
    }

    fn step_player_throw_recall(&mut self, idx: usize, act: ParsedAction, dt: f32) {
        if self.players[idx].dashing
            || self.players[idx].slashing
            || self.players[idx].stun_timer > 0.0
        {
            self.players[idx].retrieve_charge = 0.0;
            self.players[idx].prev_throw_hold = act.throw_hold;
            return;
        }

        let caffeinated = self.players[idx].has_powerup(PowerUpKind::Caffeinated);
        let prev_hold = self.players[idx].prev_throw_hold;
        let held = self.players[idx].boomerangs_held;
        let move_mag = (act.move_x * act.move_x + act.move_y * act.move_y).sqrt();

        if held > 0 {
            self.players[idx].retrieve_charge = 0.0;
            if act.throw_hold {
                let charge_mult = if caffeinated {
                    self.constants.powerups.caffeinated.charge_speed_multiplier
                } else {
                    1.0
                };
                let max_c = self.constants.boomerang.max_charge_time_s;
                let p = &mut self.players[idx];
                p.charging = true;
                p.charge_timer = (p.charge_timer + dt * charge_mult).min(max_c);
                // Record 10-frame pre-release rotation ring buffer for authentic flick curve!
                if p.charge_timer > 0.05 && move_mag > 0.1 {
                    p.push_aim_dir(act.move_x / move_mag, act.move_y / move_mag);
                }
            } else if prev_hold && self.players[idx].charging {
                self.throw_boomerang(idx);
            }
        } else {
            // Unarmed: holding throw_hold charges telekinetic retrieve pull (Player.cs:1829-1847)
            self.players[idx].charging = false;
            self.players[idx].charge_timer = 0.0;
            self.players[idx].clear_aim_queue();

            let has_recallable_disc = self.boomerangs.iter().any(|b| {
                b.active
                    && b.owner_id == idx as u8
                    && (!b.explosive || self.constants.powerups.explosive.detonates_on_recall)
            });

            if act.throw_hold && has_recallable_disc {
                let first_press = !prev_hold || self.players[idx].retrieve_charge <= 0.0;
                if first_press {
                    self.players[idx].retrieve_charge = 0.22;
                    let px = self.players[idx].x;
                    let py = self.players[idx].y;
                    self.events.push(SimEvent {
                        event_type: "recall",
                        tick: self.tick,
                        killer_id: Some(idx as u8),
                        victim_id: None,
                        cause: None,
                        x: px,
                        y: py,
                    });
                    // Optional recall detonation only if constants explicitly enable it
                    if self.constants.powerups.explosive.detonates_on_recall {
                        let mut to_det = Vec::new();
                        for b_idx in 0..MAX_BOOMERANGS {
                            let b = self.boomerangs[b_idx];
                            if b.active && b.owner_id == idx as u8 && b.explosive && b.age >= 0.05 {
                                to_det.push(b_idx);
                            }
                        }
                        for b_idx in to_det {
                            self.detonate_boomerang(b_idx);
                        }
                    }
                } else {
                    self.players[idx].retrieve_charge =
                        (self.players[idx].retrieve_charge + dt / 2.5).min(1.4);
                }
            } else {
                self.players[idx].retrieve_charge = 0.0;
            }
        }

        self.players[idx].prev_throw_hold = act.throw_hold;
    }

    fn throw_boomerang(&mut self, idx: usize) {
        let slot = match self.boomerangs.iter().position(|b| !b.active) {
            Some(s) => s,
            None => {
                self.players[idx].charging = false;
                self.players[idx].charge_timer = 0.0;
                self.players[idx].clear_aim_queue();
                return;
            }
        };

        // Real Boomerang Fu charge curve (EaseIn over [min_charge_time_s, max_charge_time_s])
        let min_c = self.constants.boomerang.min_charge_time_s;
        let max_c = self.constants.boomerang.max_charge_time_s;
        let charge_timer = self.players[idx].charge_timer;
        let aim_power = if charge_timer < min_c {
            0.0
        } else {
            let t = ((charge_timer - min_c) / (max_c - min_c).max(1e-4)).clamp(0.0, 1.0);
            1.0 - (FRAC_PI_2 * t).cos()
        };

        let base_limit = self.constants.boomerang.tap_throw_speed;
        let max_limit = self.constants.boomerang.max_charge_throw_speed;
        let speed_limit = base_limit + (max_limit - base_limit) * aim_power;
        let throw_duration = 0.45 - 0.15 * aim_power;
        let base_throw_force = self.disc_throw_force();
        let throw_strength = base_throw_force * (1.0 + aim_power);
        let init_spd = (throw_strength / DISC_MASS * self.dt) * 9.0;

        let facing = self.players[idx].facing;
        let dir_x = facing.cos();
        let dir_y = facing.sin();
        let spawn_offset = self.constants.movement.player_radius + 0.15;
        let bx = self.players[idx].x + dir_x * spawn_offset;
        let by = self.players[idx].y + dir_y * spawn_offset;

        let spin_angle_deg = self.players[idx].compute_flick_spin_deg();
        let explosive = self.players[idx].has_powerup(PowerUpKind::Explosive);
        let fuse_s = self.constants.powerups.explosive.fuse_after_impact_s;
        let id = self.next_boomerang_id;
        self.next_boomerang_id += 1;

        let vx = dir_x * init_spd + self.players[idx].vx;
        let vy = dir_y * init_spd + self.players[idx].vy;

        self.boomerangs[slot] = Boomerang {
            active: true,
            id,
            owner_id: idx as u8,
            x: bx,
            y: by,
            vx,
            vy,
            spin_angle: 0.0,
            state: BoomerangState::Throwing,
            throw_dir_x: dir_x,
            throw_dir_y: dir_y,
            throw_timer: 0.0,
            throw_duration,
            throw_strength,
            return_timer: 0.0,
            speed_limit,
            aim_power,
            is_spinning: spin_angle_deg.abs() >= 5.0 && !explosive,
            spin_angle_deg,
            spin_timer: 0.0,
            can_collide_with_owner: false,
            public_timer: 0.0,
            bounces: 0,
            age: 0.0,
            explosive,
            fuse_timer: if explosive { fuse_s } else { 0.0 },
            deflected_by: None,
            parry_grace_timer: 0.0,
        };

        let p = &mut self.players[idx];
        p.boomerangs_held = p.boomerangs_held.saturating_sub(1);
        p.charging = false;
        p.charge_timer = 0.0;
        p.clear_aim_queue();
        p.aim_move_lag = 1.0; // Real 0.5s release ramp (Actor.cs:143)

        self.events.push(SimEvent {
            event_type: "throw",
            tick: self.tick,
            killer_id: Some(idx as u8),
            victim_id: None,
            cause: None,
            x: bx,
            y: by,
        });
    }

    fn detonate_boomerang(&mut self, b_idx: usize) {
        if !self.boomerangs[b_idx].active {
            return;
        }
        let b = self.boomerangs[b_idx];
        let bx = b.x;
        let by = b.y;
        let owner_id = b.owner_id;
        let killer = b.deflected_by.or(Some(owner_id));
        let blast_r = self.constants.powerups.explosive.blast_radius;

        self.boomerangs[b_idx].active = false;
        self.boomerangs[b_idx].state = BoomerangState::Inactive;

        // Schedule owner's explosive boomerang respawn after 1.75s (Disc.cs)
        if self.players[owner_id as usize].alive {
            self.players[owner_id as usize].schedule_disc_respawn(EXPLOSIVE_RESPAWN_S);
        }

        // Spawn wall-occluded expanding Explosion (Explosion.prefab)
        if let Some(ex_slot) = self.explosions.iter().position(|e| !e.active) {
            self.explosions[ex_slot] = Explosion {
                active: true,
                x: bx,
                y: by,
                owner_id,
                killer_id: killer,
                timer: 0.0,
                duration: EXPLOSION_DURATION_S,
                lethal_duration: EXPLOSION_LETHAL_S,
                radius_final: blast_r,
                hit_players_mask: 0,
            };
        }

        self.events.push(SimEvent {
            event_type: "explosion",
            tick: self.tick,
            killer_id: killer,
            victim_id: None,
            cause: Some("explosive".to_string()),
            x: bx,
            y: by,
        });

        // Break any props that explicitly include "explosion" in breaks_on
        let num_props = self.arena.breakable_props.len();
        for prop_idx in 0..num_props {
            if self.prop_broken[prop_idx]
                || !self.arena.breakable_props[prop_idx].breaks_on_explosion
            {
                continue;
            }
            let (cx, cy, r) = self.arena.breakable_props[prop_idx]
                .shape
                .center_and_radius();
            let d = ((cx - bx).powi(2) + (cy - by).powi(2)).sqrt();
            if d <= blast_r + r && !self.segment_blocked_by_wall(bx, by, cx, cy) {
                self.prop_broken[prop_idx] = true;
                self.events.push(SimEvent {
                    event_type: "prop_break",
                    tick: self.tick,
                    killer_id: killer,
                    victim_id: None,
                    cause: Some("explosion".to_string()),
                    x: cx,
                    y: cy,
                });
            }
        }
    }

    fn step_explosions(&mut self, dt: f32) {
        let player_r = self.constants.movement.player_radius;
        let kills_owner = self.constants.powerups.explosive.kills_owner;

        for ex_idx in 0..MAX_EXPLOSIONS {
            if !self.explosions[ex_idx].active {
                continue;
            }
            self.explosions[ex_idx].timer += dt;
            let ex = self.explosions[ex_idx];
            if ex.timer >= ex.duration {
                self.explosions[ex_idx].active = false;
                continue;
            }
            if ex.timer > ex.lethal_duration {
                continue;
            }
            let cur_r = ex.current_radius();
            for p_idx in 0..NUM_PLAYERS {
                if !self.players[p_idx].alive {
                    continue;
                }
                if (self.explosions[ex_idx].hit_players_mask & (1u8 << p_idx)) != 0 {
                    continue;
                }
                if p_idx == ex.owner_id as usize && !kills_owner {
                    continue;
                }
                let px = self.players[p_idx].x;
                let py = self.players[p_idx].y;
                let dist = ((px - ex.x).powi(2) + (py - ex.y).powi(2)).sqrt();
                if dist <= cur_r + player_r && !self.segment_blocked_by_wall(ex.x, ex.y, px, py) {
                    self.explosions[ex_idx].hit_players_mask |= 1u8 << p_idx;
                    self.apply_lethal_hit(p_idx, ex.killer_id, "explosion", false);
                }
            }
        }
    }

    fn step_boomerangs(&mut self, dt: f32) {
        let d = self.world_scale();
        let boom_hit_r = self.constants.boomerang.radius;
        let boom_wall_r = DISC_WALL_CAST_WU / d; // 0.2848 pd exact wall CircleCast radius
        let pickup_r = self.constants.boomerang.pickup_radius;
        let player_r = self.constants.movement.player_radius;
        let min_owner_dist = MIN_DIST_FROM_OWNER_WU / d; // 2.563 pd
        let relift_spd = RELIFT_SPEED_WU / d; // 12.816 pd/s
        let prop_break_spd = PROP_BREAK_BOOM_SPEED_WU / d; // 8.544 pd/s
        let base_throw_force = self.disc_throw_force();
        let disc_drag_mult = (1.0 - DISC_DRAG * dt).clamp(0.0, 1.0);
        let bounds = self.arena.bounds.clone();

        for b_idx in 0..MAX_BOOMERANGS {
            if !self.boomerangs[b_idx].active {
                continue;
            }

            self.boomerangs[b_idx].age += dt;
            if self.boomerangs[b_idx].parry_grace_timer > 0.0 {
                self.boomerangs[b_idx].parry_grace_timer =
                    (self.boomerangs[b_idx].parry_grace_timer - dt).max(0.0);
            }

            // Explosive grenade countdown fuse (Grenade.prefab: 1.33s)
            if self.boomerangs[b_idx].explosive {
                self.boomerangs[b_idx].fuse_timer -= dt;
                if self.boomerangs[b_idx].fuse_timer <= 0.0 {
                    self.detonate_boomerang(b_idx);
                    continue;
                }
            }

            let owner_idx = self.boomerangs[b_idx].owner_id as usize;
            let owner_alive = self.players[owner_idx].alive;
            let owner_x = self.players[owner_idx].x;
            let owner_y = self.players[owner_idx].y;
            let owner_retrieve = if owner_alive && !self.boomerangs[b_idx].explosive {
                self.players[owner_idx].retrieve_charge
            } else {
                0.0
            };

            // Distance-based self-catch enable (Projectile.minDistanceFromOwner = 4.5 wu)
            if !self.boomerangs[b_idx].can_collide_with_owner && owner_alive {
                let dist_owner = ((owner_x - self.boomerangs[b_idx].x).powi(2)
                    + (owner_y - self.boomerangs[b_idx].y).powi(2))
                .sqrt();
                if dist_owner > min_owner_dist {
                    self.boomerangs[b_idx].can_collide_with_owner = true;
                }
            }

            if !owner_alive {
                self.boomerangs[b_idx].public_timer += dt;
            }

            let state = self.boomerangs[b_idx].state;
            match state {
                BoomerangState::Inactive => {
                    self.boomerangs[b_idx].active = false;
                    continue;
                }
                BoomerangState::Dropped => {
                    // Check if owner is telekinetically pulling dropped disc (Disc.CalculateRetrieve)
                    if owner_retrieve > 0.0 {
                        let dx = owner_x - self.boomerangs[b_idx].x;
                        let dy = owner_y - self.boomerangs[b_idx].y;
                        let dist = (dx * dx + dy * dy).sqrt();
                        if dist > 1e-4 {
                            let u = owner_retrieve - 1.0;
                            let quart_out = 1.0 - u * u * u * u;
                            let factor = (quart_out - 0.2).clamp(0.0, 1.0);
                            let accel = base_throw_force * factor / DISC_MASS;
                            self.boomerangs[b_idx].vx += (dx / dist) * accel * dt;
                            self.boomerangs[b_idx].vy += (dy / dist) * accel * dt;
                            self.boomerangs[b_idx].vx *= disc_drag_mult;
                            self.boomerangs[b_idx].vy *= disc_drag_mult;
                            clamp_magnitude(
                                &mut self.boomerangs[b_idx].vx,
                                &mut self.boomerangs[b_idx].vy,
                                self.boomerangs[b_idx].speed_limit,
                            );
                            let spd = (self.boomerangs[b_idx].vx.powi(2)
                                + self.boomerangs[b_idx].vy.powi(2))
                            .sqrt();
                            if spd >= relift_spd && owner_retrieve > 0.1 {
                                self.boomerangs[b_idx].state = BoomerangState::Returning;
                                self.boomerangs[b_idx].return_timer =
                                    self.boomerangs[b_idx].throw_duration;
                                self.boomerangs[b_idx].can_collide_with_owner = true;
                                self.boomerangs[b_idx].deflected_by = None;
                            }
                        }
                    } else {
                        // Dropped discs keep sliding under Rigidbody2D drag (Disc.prefab drag 2.8):
                        // recordings show exactly v *= (1 - 2.8 dt) per tick.
                        self.boomerangs[b_idx].vx *= disc_drag_mult;
                        self.boomerangs[b_idx].vy *= disc_drag_mult;
                    }

                    // Ground pickup check (owner, or public after 1.0s if owner dead)
                    if !self.boomerangs[b_idx].explosive {
                        let bx = self.boomerangs[b_idx].x;
                        let by = self.boomerangs[b_idx].y;
                        if owner_alive
                            && self.players[owner_idx].boomerangs_held
                                < self.players[owner_idx].max_boomerangs
                        {
                            let dist = ((owner_x - bx).powi(2) + (owner_y - by).powi(2)).sqrt();
                            if dist <= pickup_r {
                                self.players[owner_idx].boomerangs_held += 1;
                                self.boomerangs[b_idx].active = false;
                                self.boomerangs[b_idx].state = BoomerangState::Inactive;
                                continue;
                            }
                        } else if !owner_alive && self.boomerangs[b_idx].public_timer >= 1.0 {
                            for p_idx in 0..NUM_PLAYERS {
                                if self.players[p_idx].alive
                                    && self.players[p_idx].boomerangs_held
                                        < self.players[p_idx].max_boomerangs
                                {
                                    let dist = ((self.players[p_idx].x - bx).powi(2)
                                        + (self.players[p_idx].y - by).powi(2))
                                    .sqrt();
                                    if dist <= pickup_r {
                                        self.players[p_idx].boomerangs_held += 1;
                                        self.boomerangs[b_idx].active = false;
                                        self.boomerangs[b_idx].state = BoomerangState::Inactive;
                                        break;
                                    }
                                }
                            }
                            if !self.boomerangs[b_idx].active {
                                continue;
                            }
                        }
                    }

                    // If stationary on ground, skip substep flight
                    if self.boomerangs[b_idx].vx.abs() < 1e-4
                        && self.boomerangs[b_idx].vy.abs() < 1e-4
                    {
                        continue;
                    }
                }
                BoomerangState::Throwing => {
                    if self.boomerangs[b_idx].throw_timer < self.boomerangs[b_idx].throw_duration {
                        self.boomerangs[b_idx].throw_timer += dt;
                        let t = (self.boomerangs[b_idx].throw_timer
                            / self.boomerangs[b_idx].throw_duration.max(1e-4))
                        .min(1.0);
                        let ease_in = 1.0 - (FRAC_PI_2 * t).cos();
                        let f = self.boomerangs[b_idx].throw_strength * (1.0 - ease_in);
                        let tx = self.boomerangs[b_idx].throw_dir_x;
                        let ty = self.boomerangs[b_idx].throw_dir_y;
                        self.boomerangs[b_idx].vx += tx * (f / DISC_MASS) * dt;
                        self.boomerangs[b_idx].vy += ty * (f / DISC_MASS) * dt;
                    } else {
                        // EndThrow() (Disc.cs:916-940): explosive goes Free; normal AUTOMATICALLY returns!
                        if self.boomerangs[b_idx].explosive || !owner_alive {
                            self.boomerangs[b_idx].state = BoomerangState::Free;
                        } else {
                            self.boomerangs[b_idx].can_collide_with_owner = true;
                            self.boomerangs[b_idx].state = BoomerangState::Returning;
                            self.boomerangs[b_idx].return_timer = 0.0;
                        }
                    }
                }
                BoomerangState::Returning => {
                    if !owner_alive {
                        self.boomerangs[b_idx].state = BoomerangState::Free;
                    } else {
                        let dx = owner_x - self.boomerangs[b_idx].x;
                        let dy = owner_y - self.boomerangs[b_idx].y;
                        let dist = (dx * dx + dy * dy).sqrt();
                        if dist > 1e-4 {
                            let rx = dx / dist;
                            let ry = dy / dist;
                            let dur = self.boomerangs[b_idx].throw_duration.max(1e-4);
                            let f = if self.boomerangs[b_idx].return_timer < dur {
                                self.boomerangs[b_idx].return_timer += dt;
                                let t = (self.boomerangs[b_idx].return_timer / dur).min(1.0);
                                base_throw_force * (1.0 - (FRAC_PI_2 * t).cos())
                            } else {
                                base_throw_force
                            };
                            self.boomerangs[b_idx].vx += rx * (f / DISC_MASS) * dt;
                            self.boomerangs[b_idx].vy += ry * (f / DISC_MASS) * dt;
                        }
                    }
                }
                BoomerangState::Free => {
                    // Coasts freely under drag; owner telekinetic retrieve can pull it back!
                    if owner_retrieve > 0.0 {
                        let dx = owner_x - self.boomerangs[b_idx].x;
                        let dy = owner_y - self.boomerangs[b_idx].y;
                        let dist = (dx * dx + dy * dy).sqrt();
                        if dist > 1e-4 {
                            let u = owner_retrieve - 1.0;
                            let quart_out = 1.0 - u * u * u * u;
                            let factor = (quart_out - 0.2).clamp(0.0, 1.0);
                            let accel = base_throw_force * factor / DISC_MASS;
                            self.boomerangs[b_idx].vx += (dx / dist) * accel * dt;
                            self.boomerangs[b_idx].vy += (dy / dist) * accel * dt;
                            self.boomerangs[b_idx].can_collide_with_owner = true;
                            self.boomerangs[b_idx].deflected_by = None;
                        }
                    }
                }
            }

            // ApplySpin curve (Disc.cs:981-1005) while unbounced in Throwing/Returning
            let cur_state = self.boomerangs[b_idx].state;
            if self.boomerangs[b_idx].is_spinning
                && (cur_state == BoomerangState::Throwing || cur_state == BoomerangState::Returning)
            {
                self.boomerangs[b_idx].spin_timer += dt;
                let switch_t = self.boomerangs[b_idx].throw_duration * 1.2;
                let spin_deg = self.boomerangs[b_idx].spin_angle_deg;
                let mag_force = base_throw_force * (spin_deg.abs() / 90.0);
                let cur_speed =
                    (self.boomerangs[b_idx].vx.powi(2) + self.boomerangs[b_idx].vy.powi(2)).sqrt();
                let (px, py) = if self.boomerangs[b_idx].spin_timer <= switch_t {
                    rotate_deg(
                        self.boomerangs[b_idx].throw_dir_x,
                        self.boomerangs[b_idx].throw_dir_y,
                        -spin_deg.signum() * 90.0,
                    )
                } else {
                    let dx = owner_x - self.boomerangs[b_idx].x;
                    let dy = owner_y - self.boomerangs[b_idx].y;
                    let dl = (dx * dx + dy * dy).sqrt().max(1e-4);
                    rotate_deg(dx / dl, dy / dl, spin_deg.signum() * 90.0)
                };
                let ramp = if self.boomerangs[b_idx].spin_timer < switch_t {
                    let u = self.boomerangs[b_idx].spin_timer / switch_t.max(1e-4) - 1.0;
                    (1.0 + u * u * u).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                self.boomerangs[b_idx].vx += px * (mag_force * ramp / DISC_MASS) * dt;
                self.boomerangs[b_idx].vy += py * (mag_force * ramp / DISC_MASS) * dt;
                clamp_magnitude(
                    &mut self.boomerangs[b_idx].vx,
                    &mut self.boomerangs[b_idx].vy,
                    cur_speed.max(1.0),
                );
            }

            // Additional telekinetic retrieve boost if owner is pulling an already-Returning disc
            if cur_state == BoomerangState::Returning && owner_retrieve > 0.0 {
                let dx = owner_x - self.boomerangs[b_idx].x;
                let dy = owner_y - self.boomerangs[b_idx].y;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist > 1e-4 {
                    let u = owner_retrieve - 1.0;
                    let quart_out = 1.0 - u * u * u * u;
                    let factor = (quart_out - 0.2).clamp(0.0, 1.0);
                    let accel = base_throw_force * factor * 0.5 / DISC_MASS;
                    self.boomerangs[b_idx].vx += (dx / dist) * accel * dt;
                    self.boomerangs[b_idx].vy += (dy / dist) * accel * dt;
                }
            }

            // MoveProjectile() drag & speed cap (all non-Dropped active discs)
            if cur_state != BoomerangState::Dropped {
                self.boomerangs[b_idx].vx *= disc_drag_mult;
                self.boomerangs[b_idx].vy *= disc_drag_mult;
                clamp_magnitude(
                    &mut self.boomerangs[b_idx].vx,
                    &mut self.boomerangs[b_idx].vy,
                    self.boomerangs[b_idx].speed_limit,
                );

                // Transition Free -> Dropped when velocity drops below 10 wu/s (5.6961 pd/s)
                if cur_state == BoomerangState::Free
                    && owner_retrieve <= 0.0
                    && !self.boomerangs[b_idx].explosive
                {
                    let spd = (self.boomerangs[b_idx].vx.powi(2)
                        + self.boomerangs[b_idx].vy.powi(2))
                    .sqrt();
                    if spd < self.constants.boomerang.drop_speed_threshold {
                        // Projectile.FixedUpdate: movement = Dropped, velocity untouched (keeps sliding)
                        self.boomerangs[b_idx].state = BoomerangState::Dropped;
                        continue;
                    }
                }
            }

            // Spin visual angle
            let spd =
                (self.boomerangs[b_idx].vx.powi(2) + self.boomerangs[b_idx].vy.powi(2)).sqrt();
            self.boomerangs[b_idx].spin_angle = (self.boomerangs[b_idx].spin_angle
                + (14.0 + spd * 0.85) * dt)
                % std::f32::consts::TAU;

            // Substepped movement for anti-tunneling wall ricochet & hit detection
            let disp_x = self.boomerangs[b_idx].vx * dt;
            let disp_y = self.boomerangs[b_idx].vy * dt;
            let disp_len = (disp_x * disp_x + disp_y * disp_y).sqrt();
            let max_step = (boom_wall_r * 0.6).max(0.08);
            let substeps = ((disp_len / max_step).ceil() as usize).clamp(1, 20);
            let sub_dt = dt / substeps as f32;

            'sub: for _ in 0..substeps {
                if !self.boomerangs[b_idx].active {
                    break 'sub;
                }
                self.boomerangs[b_idx].x += self.boomerangs[b_idx].vx * sub_dt;
                self.boomerangs[b_idx].y += self.boomerangs[b_idx].vy * sub_dt;

                let bx = self.boomerangs[b_idx].x;
                let by = self.boomerangs[b_idx].y;
                let cur_spd = (self.boomerangs[b_idx].vx.powi(2)
                    + self.boomerangs[b_idx].vy.powi(2))
                .sqrt();

                // 1. Check breakable props (DestructableObstacle breaks on fast boomerang > 15 wu/s)
                let num_props = self.arena.breakable_props.len();
                for prop_idx in 0..num_props {
                    if self.prop_broken[prop_idx] {
                        continue;
                    }
                    let prop = &self.arena.breakable_props[prop_idx];
                    if let Some(mtv) = circle_shape_mtv(bx, by, boom_wall_r, &prop.shape) {
                        if prop.breaks_on_boomerang && cur_spd >= prop_break_spd {
                            let (cx, cy, _) = prop.shape.center_and_radius();
                            let killer = self.boomerangs[b_idx]
                                .deflected_by
                                .or(Some(self.boomerangs[b_idx].owner_id));
                            self.prop_broken[prop_idx] = true;
                            self.events.push(SimEvent {
                                event_type: "prop_break",
                                tick: self.tick,
                                killer_id: killer,
                                victim_id: None,
                                cause: Some("boomerang".to_string()),
                                x: cx,
                                y: cy,
                            });
                        } else if prop.blocks_boomerang {
                            self.boomerangs[b_idx].x += mtv.push_x;
                            self.boomerangs[b_idx].y += mtv.push_y;
                            self.handle_boomerang_wall_bounce(
                                b_idx,
                                mtv.normal_x,
                                mtv.normal_y,
                                owner_retrieve > 0.0,
                            );
                        }
                    }
                }

                // 2. Solid wall collisions (ACTIVE in ALL states including Returning & Retrieve!)
                let mut hit_wall_normal: Option<(f32, f32)> = None;
                for wall in &self.arena.solid_walls {
                    if let Some(mtv) = circle_shape_mtv(
                        self.boomerangs[b_idx].x,
                        self.boomerangs[b_idx].y,
                        boom_wall_r,
                        wall,
                    ) {
                        self.boomerangs[b_idx].x += mtv.push_x;
                        self.boomerangs[b_idx].y += mtv.push_y;
                        hit_wall_normal = Some((mtv.normal_x, mtv.normal_y));
                        break;
                    }
                }
                // Arena bounds are not a wall for discs either (recordings: discs fly ~8 pd past
                // them and return). Only a far safety margin keeps a stray disc in the world.
                let bounds = {
                    let mut bb = bounds.clone();
                    bb.min_x -= DISC_OOB_MARGIN;
                    bb.max_x += DISC_OOB_MARGIN;
                    bb.min_y -= DISC_OOB_MARGIN;
                    bb.max_y += DISC_OOB_MARGIN;
                    bb
                };
                if hit_wall_normal.is_none() {
                    if self.boomerangs[b_idx].x < bounds.min_x + boom_wall_r {
                        self.boomerangs[b_idx].x = bounds.min_x + boom_wall_r;
                        hit_wall_normal = Some((1.0, 0.0));
                    } else if self.boomerangs[b_idx].x > bounds.max_x - boom_wall_r {
                        self.boomerangs[b_idx].x = bounds.max_x - boom_wall_r;
                        hit_wall_normal = Some((-1.0, 0.0));
                    } else if self.boomerangs[b_idx].y < bounds.min_y + boom_wall_r {
                        self.boomerangs[b_idx].y = bounds.min_y + boom_wall_r;
                        hit_wall_normal = Some((0.0, 1.0));
                    } else if self.boomerangs[b_idx].y > bounds.max_y - boom_wall_r {
                        self.boomerangs[b_idx].y = bounds.max_y - boom_wall_r;
                        hit_wall_normal = Some((0.0, -1.0));
                    }
                }
                if let Some((nx, ny)) = hit_wall_normal {
                    self.handle_boomerang_wall_bounce(b_idx, nx, ny, owner_retrieve > 0.0);
                }

                // 3. Owner catch check (once can_collide_with_owner == true and not explosive)
                if !self.boomerangs[b_idx].explosive
                    && self.boomerangs[b_idx].can_collide_with_owner
                    && self.boomerangs[b_idx].deflected_by.is_none()
                    && owner_alive
                    && self.players[owner_idx].boomerangs_held
                        < self.players[owner_idx].max_boomerangs
                {
                    let dx = owner_x - self.boomerangs[b_idx].x;
                    let dy = owner_y - self.boomerangs[b_idx].y;
                    if (dx * dx + dy * dy).sqrt() <= pickup_r {
                        self.players[owner_idx].boomerangs_held += 1;
                        self.players[owner_idx].slash_cd =
                            self.players[owner_idx].slash_cd.max(0.06);
                        self.boomerangs[b_idx].active = false;
                        self.boomerangs[b_idx].state = BoomerangState::Inactive;
                        break 'sub;
                    }
                }

                // 4. Player lethal collision (with active-slash mid-air PARRY check first!)
                let cur_spd2 = (self.boomerangs[b_idx].vx.powi(2)
                    + self.boomerangs[b_idx].vy.powi(2))
                .sqrt();
                if self.boomerangs[b_idx].state == BoomerangState::Dropped
                    || cur_spd2 < self.constants.boomerang.min_lethal_speed
                {
                    continue;
                }

                let b_x = self.boomerangs[b_idx].x;
                let b_y = self.boomerangs[b_idx].y;
                let b_owner = self.boomerangs[b_idx].owner_id;
                let b_deflected = self.boomerangs[b_idx].deflected_by;
                let b_parry_grace = self.boomerangs[b_idx].parry_grace_timer;

                for p_idx in 0..NUM_PLAYERS {
                    if !self.players[p_idx].alive {
                        continue;
                    }
                    if p_idx == b_owner as usize && b_deflected.is_none() {
                        if !self.constants.combat.self_boomerang_can_kill
                            || !self.boomerangs[b_idx].can_collide_with_owner
                        {
                            continue;
                        }
                    }
                    if b_deflected == Some(p_idx as u8) && b_parry_grace > 0.0 {
                        continue;
                    }

                    if self.is_player_slash_active(p_idx)
                        && (self.players[p_idx].slash_parried_boomerangs_mask & (1u16 << b_idx))
                            == 0
                        && self.is_in_slash_arc(p_idx, b_x, b_y, boom_hit_r + 0.3)
                    {
                        self.parry_boomerang(p_idx, b_idx);
                        continue;
                    }

                    let dx = self.players[p_idx].x - b_x;
                    let dy = self.players[p_idx].y - b_y;
                    if (dx * dx + dy * dy).sqrt() <= boom_hit_r + player_r {
                        let killer = b_deflected.or(Some(b_owner));
                        self.apply_lethal_hit(p_idx, killer, "boomerang", false);
                    }
                }
            }
        }
    }

    fn handle_boomerang_wall_bounce(
        &mut self,
        b_idx: usize,
        nx: f32,
        ny: f32,
        is_retrieving: bool,
    ) {
        let rest = self.constants.boomerang.wall_bounce_restitution;
        let b = &mut self.boomerangs[b_idx];
        let pre_vx = b.vx;
        let pre_vy = b.vy;
        let vn = pre_vx * nx + pre_vy * ny;

        if vn < 0.0 {
            if is_retrieving {
                // Slide smoothly along wall when telekinetically pulled so it navigates corners
                b.vx = (pre_vx - 1.25 * vn * nx) * 0.92;
                b.vy = (pre_vy - 1.25 * vn * ny) * 0.92;
            } else {
                b.vx = (pre_vx - 2.0 * vn * nx) * rest;
                b.vy = (pre_vy - 2.0 * vn * ny) * rest;
            }
        }
        b.is_spinning = false;
        b.can_collide_with_owner = true;
        b.bounces += 1;

        match b.state {
            BoomerangState::Throwing => {
                // Bank-shot keeps driving along reflected direction (Disc.cs:Bounce)
                let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
                if spd > 1e-3 {
                    b.throw_dir_x = b.vx / spd;
                    b.throw_dir_y = b.vy / spd;
                }
                b.throw_timer = (b.throw_timer - 0.01).max(0.0);
            }
            BoomerangState::Returning => {
                // Returning disc hitting a wall transitions to Free unless actively retrieved
                if !is_retrieving {
                    let owner = &self.players[b.owner_id as usize];
                    let rdx = owner.x - b.x;
                    let rdy = owner.y - b.y;
                    let rlen = (rdx * rdx + rdy * rdy).sqrt().max(1e-4);
                    let pre_len = (pre_vx * pre_vx + pre_vy * pre_vy).sqrt().max(1e-4);
                    let dot = (rdx / rlen) * (pre_vx / pre_len) + (rdy / rlen) * (pre_vy / pre_len);
                    if dot > 0.01 {
                        b.state = BoomerangState::Free;
                    }
                }
            }
            _ => {}
        }
    }

    fn apply_lethal_hit(
        &mut self,
        victim_idx: usize,
        killer_id: Option<u8>,
        cause: &str,
        bypass_shield_and_invuln: bool,
    ) {
        if !self.players[victim_idx].alive {
            return;
        }
        if !bypass_shield_and_invuln && self.players[victim_idx].invuln_timer > 0.0 {
            return;
        }
        let vx = self.players[victim_idx].x;
        let vy = self.players[victim_idx].y;

        if !bypass_shield_and_invuln && self.players[victim_idx].consume_shield() {
            self.players[victim_idx].invuln_timer =
                self.constants.powerups.shield.break_invulnerable_s;
            // Knockback & brief stun on shield break (Player.ShieldTakesDamage:2466)
            if let Some(kid) = killer_id {
                if kid as usize != victim_idx {
                    let dx = vx - self.players[kid as usize].x;
                    let dy = vy - self.players[kid as usize].y;
                    let dl = (dx * dx + dy * dy).sqrt().max(1e-4);
                    let kb = self.actor_speed_limit() * 0.65;
                    self.players[victim_idx].vx += (dx / dl) * kb;
                    self.players[victim_idx].vy += (dy / dl) * kb;
                    self.players[victim_idx].stun_timer =
                        self.players[victim_idx].stun_timer.max(0.25);
                    self.players[kid as usize].shield_breaks_dealt += 1;
                    self.players[kid as usize].tick_shield_breaks_dealt += 1;
                }
            }
            self.events.push(SimEvent {
                event_type: "shield_break",
                tick: self.tick,
                killer_id,
                victim_id: Some(victim_idx as u8),
                cause: Some(cause.to_string()),
                x: vx,
                y: vy,
            });
            return;
        }

        let p = &mut self.players[victim_idx];
        p.alive = false;
        p.vx = 0.0;
        p.vy = 0.0;
        p.dashing = false;
        p.slashing = false;
        p.charging = false;
        p.retrieve_charge = 0.0;
        p.tick_died = true;

        if let Some(kid) = killer_id {
            if kid as usize != victim_idx {
                self.players[kid as usize].kills += 1;
                self.players[kid as usize].tick_kills += 1;
            }
        }

        self.events.push(SimEvent {
            event_type: "kill",
            tick: self.tick,
            killer_id,
            victim_id: Some(victim_idx as u8),
            cause: Some(cause.to_string()),
            x: vx,
            y: vy,
        });
    }

    fn step_powerups(&mut self, dt: f32) {
        let max_books = self.constants.powerups.max_books_on_map.min(MAX_BOOKS);
        let active_count = self.books.iter().filter(|b| b.active).count();
        if active_count < max_books && !self.arena.powerup_spawns.is_empty() {
            self.book_spawn_timer -= dt;
            if self.book_spawn_timer <= 0.0 {
                self.book_spawn_timer = self.constants.powerups.book_spawn_interval_s;
                let n_spawns = self.arena.powerup_spawns.len();
                let mut free_slots: Vec<usize> = Vec::with_capacity(n_spawns);
                for s in 0..n_spawns {
                    let occupied = self.books.iter().any(|b| b.active && b.spawn_slot == s);
                    if !occupied {
                        free_slots.push(s);
                    }
                }
                if !free_slots.is_empty() {
                    if let Some(book_slot) = self.books.iter().position(|b| !b.active) {
                        let pick = free_slots[self.rng.gen_range(0..free_slots.len())];
                        let (sx, sy) = self.arena.powerup_spawns[pick];
                        let kind = PowerUpKind::ALL[self.rng.gen_range(0..PowerUpKind::ALL.len())];
                        let id = self.next_book_id;
                        self.next_book_id += 1;
                        self.books[book_slot] = PowerUpBook {
                            active: true,
                            id,
                            x: sx,
                            y: sy,
                            kind,
                            spawn_slot: pick,
                        };
                    }
                }
            }
        }

        let pickup_r = self.constants.powerups.book_pickup_radius;
        let max_stacked = self.constants.powerups.max_stacked;
        let extra_max = self.constants.powerups.extra_boomerang.max_boomerangs;

        for b_idx in 0..MAX_BOOKS {
            if !self.books[b_idx].active {
                continue;
            }
            let bx = self.books[b_idx].x;
            let by = self.books[b_idx].y;
            let kind = self.books[b_idx].kind;

            for p_idx in 0..NUM_PLAYERS {
                if !self.players[p_idx].alive {
                    continue;
                }
                let dx = self.players[p_idx].x - bx;
                let dy = self.players[p_idx].y - by;
                if (dx * dx + dy * dy).sqrt() <= pickup_r {
                    if self.players[p_idx].grant_powerup(kind, max_stacked, extra_max) {
                        self.players[p_idx].powerups_picked += 1;
                        self.players[p_idx].tick_pickups += 1;
                        self.books[b_idx].active = false;
                        self.events.push(SimEvent {
                            event_type: "powerup_pickup",
                            tick: self.tick,
                            killer_id: Some(p_idx as u8),
                            victim_id: None,
                            cause: Some(kind.as_str().to_string()),
                            x: bx,
                            y: by,
                        });
                        break;
                    }
                }
            }
        }
    }

    fn step_lethal_hazards(&mut self, dt: f32) {
        if !self.constants.combat.water_kills_player {
            return;
        }
        let crosses_water = self.constants.dash.crosses_water;
        let shield_blocks = self.constants.powerups.shield.blocks_water;
        let num_hazards = self.arena.lethal_hazards.len();

        for p_idx in 0..NUM_PLAYERS {
            if !self.players[p_idx].alive {
                continue;
            }
            if crosses_water && self.players[p_idx].dashing {
                self.players[p_idx].fall_timer = 0.0;
                continue;
            }
            let px = self.players[p_idx].x;
            let py = self.players[p_idx].y;
            let mut in_hazard_cause: Option<String> = None;
            for h_idx in 0..num_hazards {
                if !self.arena.lethal_hazards[h_idx].kills_player {
                    continue;
                }
                if point_in_shape(px, py, &self.arena.lethal_hazards[h_idx].shape) {
                    in_hazard_cause = Some(self.arena.lethal_hazards[h_idx].kind.clone());
                    break;
                }
            }

            if let Some(cause) = in_hazard_cause {
                self.players[p_idx].fall_timer += dt;
                if self.players[p_idx].fall_timer >= FALL_AFFORDANCE_S {
                    self.apply_lethal_hit(p_idx, None, &cause, !shield_blocks);
                }
            } else {
                self.players[p_idx].fall_timer = 0.0;
            }
        }
    }

    /// Player.CheckIfPlayerIsInBounds: outside bounds for OOB_DURATION_S -> Die(outofbounds).
    fn step_out_of_bounds(&mut self, dt: f32) {
        let b = self.arena.bounds.clone();
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            let (x, y) = (self.players[i].x, self.players[i].y);
            if x < b.min_x || x > b.max_x || y < b.min_y || y > b.max_y {
                self.players[i].oob_timer += dt;
                if self.players[i].oob_timer >= OOB_DURATION_S {
                    self.apply_lethal_hit(i, None, "out_of_bounds", true);
                }
            } else {
                self.players[i].oob_timer = 0.0;
            }
        }
    }

    fn step_sudden_death(&mut self, dt: f32) {
        if self.active_players <= 1 {
            return;
        }
        let elapsed_s = self.tick as f32 * dt;
        if elapsed_s >= self.constants.competition_rules.sudden_death_start_s {
            self.zone_radius = (self.zone_radius
                - self.constants.competition_rules.sudden_death_shrink_rate_per_s * dt)
                .max(self.constants.competition_rules.sudden_death_min_radius);

            let cx = self.zone_center_x;
            let cy = self.zone_center_y;
            let zr_sq = self.zone_radius * self.zone_radius;
            for p_idx in 0..NUM_PLAYERS {
                if !self.players[p_idx].alive {
                    continue;
                }
                let dx = self.players[p_idx].x - cx;
                let dy = self.players[p_idx].y - cy;
                if dx * dx + dy * dy > zr_sq {
                    self.apply_lethal_hit(p_idx, None, "sudden_death", true);
                }
            }
        }
    }

    /// Write all 6 agents' 179-float observations into a flat slice of length 6 * 179.
    pub fn write_observations(&self, out: &mut [f32]) {
        debug_assert!(out.len() >= NUM_PLAYERS * OBS_DIM);
        let bounds = &self.arena.bounds;
        let arena_w = bounds.width();
        let arena_h = bounds.height();
        let half_w = arena_w * 0.5;
        let half_h = arena_h * 0.5;
        let cx = bounds.center_x();
        let cy = bounds.center_y();
        let diag = bounds.diag();

        let p_vel_scale = self.constants.dash.speed.max(1.0);
        let b_vel_scale = self.constants.boomerang.max_charge_throw_speed.max(1.0);
        let dash_cd_max = self.constants.dash.cooldown_s.max(1e-4);
        let slash_cd_max = self.constants.slash.cooldown_s.max(1e-4);
        let charge_max = self.constants.boomerang.max_charge_time_s.max(1e-4);
        let zone_norm = (self.zone_radius / self.zone_initial_radius.max(1e-4)).clamp(0.0, 1.0);

        for agent_idx in 0..NUM_PLAYERS {
            let base = agent_idx * OBS_DIM;
            let obs = &mut out[base..base + OBS_DIM];
            obs.fill(0.0);

            let me = &self.players[agent_idx];

            // 1. Self state (15 floats: indices 0..15)
            obs[0] = ((me.x - cx) / half_w).clamp(-1.5, 1.5);
            obs[1] = ((me.y - cy) / half_h).clamp(-1.5, 1.5);
            obs[2] = (me.vx / p_vel_scale).clamp(-2.0, 2.0);
            obs[3] = (me.vy / p_vel_scale).clamp(-2.0, 2.0);
            obs[4] = me.facing.cos();
            obs[5] = me.facing.sin();
            obs[6] = if me.boomerangs_held > 0 { 1.0 } else { 0.0 };
            obs[7] = (me.dash_cd / dash_cd_max).clamp(0.0, 1.0);
            obs[8] = (me.slash_cd / slash_cd_max).clamp(0.0, 1.0);
            obs[9] = (me.charge_timer / charge_max).clamp(0.0, 1.0);
            for k in 0..5 {
                obs[10 + k] = if me.powerups[k] { 1.0 } else { 0.0 };
            }

            // 2. Other 5 players sorted by distance (5 x 7 = 35 floats: indices 15..50)
            let mut others: [(f32, usize); NUM_PLAYERS - 1] = [(0.0, 0); NUM_PLAYERS - 1];
            let mut oi = 0;
            for j in 0..NUM_PLAYERS {
                if j == agent_idx {
                    continue;
                }
                let dx = self.players[j].x - me.x;
                let dy = self.players[j].y - me.y;
                others[oi] = (dx * dx + dy * dy, j);
                oi += 1;
            }
            others.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            for (slot, &(_, other_idx)) in others.iter().enumerate() {
                let o = &self.players[other_idx];
                let off = 15 + slot * 7;
                obs[off] = ((o.x - me.x) / arena_w).clamp(-2.0, 2.0);
                obs[off + 1] = ((o.y - me.y) / arena_h).clamp(-2.0, 2.0);
                obs[off + 2] = (o.vx / p_vel_scale).clamp(-2.0, 2.0);
                obs[off + 3] = (o.vy / p_vel_scale).clamp(-2.0, 2.0);
                obs[off + 4] = if o.alive { 1.0 } else { 0.0 };
                obs[off + 5] = if o.boomerangs_held > 0 { 1.0 } else { 0.0 };
                obs[off + 6] = if o.powerups[PowerUpKind::Shield as usize] {
                    1.0
                } else {
                    0.0
                };
            }

            // 3. Active boomerangs up to 12 slots zero-padded (12 x 7 = 84 floats: indices 50..134)
            let mut active_booms: [(f32, u32, usize); MAX_BOOMERANGS] =
                [(0.0, 0, 0); MAX_BOOMERANGS];
            let mut n_booms = 0usize;
            for b_idx in 0..MAX_BOOMERANGS {
                let b = &self.boomerangs[b_idx];
                if !b.active {
                    continue;
                }
                let dx = b.x - me.x;
                let dy = b.y - me.y;
                active_booms[n_booms] = (dx * dx + dy * dy, b.id, b_idx);
                n_booms += 1;
            }
            active_booms[..n_booms]
                .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            for slot in 0..n_booms {
                let b = &self.boomerangs[active_booms[slot].2];
                let off = 50 + slot * 7;
                obs[off] = ((b.x - me.x) / arena_w).clamp(-2.0, 2.0);
                obs[off + 1] = ((b.y - me.y) / arena_h).clamp(-2.0, 2.0);
                obs[off + 2] = (b.vx / b_vel_scale).clamp(-2.0, 2.0);
                obs[off + 3] = (b.vy / b_vel_scale).clamp(-2.0, 2.0);
                obs[off + 4] = if b.owner_id == me.id { 1.0 } else { 0.0 };
                obs[off + 5] = if b.state == BoomerangState::Returning {
                    1.0
                } else {
                    0.0
                };
                obs[off + 6] = if b.explosive { 1.0 } else { 0.0 };
            }

            // 4. Power-up books up to 4 slots zero-padded (4 x 3 = 12 floats: indices 134..146)
            let mut active_books: [(f32, u32, usize); MAX_BOOKS] = [(0.0, 0, 0); MAX_BOOKS];
            let mut n_books = 0usize;
            for k_idx in 0..MAX_BOOKS {
                let bk = &self.books[k_idx];
                if !bk.active {
                    continue;
                }
                let dx = bk.x - me.x;
                let dy = bk.y - me.y;
                active_books[n_books] = (dx * dx + dy * dy, bk.id, k_idx);
                n_books += 1;
            }
            active_books[..n_books]
                .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            for slot in 0..n_books {
                let bk = &self.books[active_books[slot].2];
                let off = 134 + slot * 3;
                obs[off] = ((bk.x - me.x) / arena_w).clamp(-2.0, 2.0);
                obs[off + 1] = ((bk.y - me.y) / arena_h).clamp(-2.0, 2.0);
                obs[off + 2] = bk.kind.obs_norm();
            }

            // 5. Environment: 16 rays x (wall_dist_norm, hazard_dist_norm) + zone_radius_norm (33 floats: 146..179)
            let ox = me.x;
            let oy = me.y;
            for k in 0..RAY_COUNT {
                let (rdx, rdy) = RAY_DIRS[k];
                let mut wall_d = ray_bounds_dist(ox, oy, rdx, rdy, diag, bounds);
                for wall in &self.arena.solid_walls {
                    if let Some(t) = ray_shape_dist(ox, oy, rdx, rdy, wall_d, wall) {
                        if t < wall_d {
                            wall_d = t;
                        }
                    }
                }
                for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
                    if self.prop_broken[prop_idx] || !prop.blocks_movement {
                        continue;
                    }
                    if let Some(t) = ray_shape_dist(ox, oy, rdx, rdy, wall_d, &prop.shape) {
                        if t < wall_d {
                            wall_d = t;
                        }
                    }
                }

                let mut haz_d = diag;
                for haz in &self.arena.lethal_hazards {
                    if !haz.kills_player {
                        continue;
                    }
                    if let Some(t) = ray_shape_dist(ox, oy, rdx, rdy, haz_d, &haz.shape) {
                        if t < haz_d {
                            haz_d = t;
                        }
                    }
                }

                let off = 146 + k * 2;
                obs[off] = (wall_d / diag).clamp(0.0, 1.0);
                obs[off + 1] = (haz_d / diag).clamp(0.0, 1.0);
            }
            obs[178] = zone_norm;
        }
    }

    pub fn player_overlaps_solid_wall(&self, idx: usize) -> bool {
        if idx >= NUM_PLAYERS {
            return false;
        }
        let r = self.constants.movement.player_radius;
        self.overlaps_any_solid_wall(self.players[idx].x, self.players[idx].y, r)
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        let b = &self.arena.bounds;
        let r = self.constants.movement.player_radius;
        let eps = 1e-3;
        for p in &self.players {
            if !p.x.is_finite()
                || !p.y.is_finite()
                || !p.vx.is_finite()
                || !p.vy.is_finite()
                || !p.facing.is_finite()
            {
                return Err(format!("Non-finite state on player {}", p.id));
            }
            // Bounds are not a wall in the real game (verified vs recordings): an alive
            // player may be outside, but only until the out-of-bounds timer kills them.
            let outside = p.x < b.min_x + r - eps
                || p.x > b.max_x - r + eps
                || p.y < b.min_y + r - eps
                || p.y > b.max_y - r + eps;
            if p.alive && outside && p.oob_timer >= OOB_DURATION_S {
                return Err(format!(
                    "Player {} alive out of bounds for {}s at ({}, {})",
                    p.id, p.oob_timer, p.x, p.y
                ));
            }
        }
        for bm in &self.boomerangs {
            if bm.active
                && (!bm.x.is_finite()
                    || !bm.y.is_finite()
                    || !bm.vx.is_finite()
                    || !bm.vy.is_finite())
            {
                return Err(format!("Non-finite state on boomerang {}", bm.id));
            }
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn solid_walls(&self) -> &[Shape] {
        &self.arena.solid_walls
    }
}
