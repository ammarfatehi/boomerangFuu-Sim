use rand::Rng;

use crate::config::Shape;
use crate::geom::{circle_shape_mtv, point_in_shape, ray_bounds_dist, ray_shape_dist, wrap_angle};
use crate::state::{
    Boomerang, BoomerangState, PowerUpBook, PowerUpKind, SimEvent, SimWorld, MAX_BOOKS,
    MAX_BOOMERANGS, NUM_PLAYERS, OBS_DIM,
};

const RAY_COUNT: usize = 16;

const fn build_ray_dirs() -> [(f32, f32); RAY_COUNT] {
    // 16 uniformly spaced angles: k * 2*pi / 16
    // Hardcoded exact f32 trig values for const-fn zero-cost lookup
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

        // 1. Update timers & process player movement / dash initiation
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            let act = actions[i];
            self.step_player_movement(i, act, dt);
        }

        // 2. Player-player soft separation so players don't stack infinitely on the exact same pixel
        self.resolve_player_player_separation();

        // 3. Slash initiation & active slash frames (prop break, mid-air PARRY, melee kill)
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            let act = actions[i];
            self.step_player_slash(i, act, dt);
        }

        // 4. Boomerang charge / throw / recall
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            let act = actions[i];
            self.step_player_throw_recall(i, act, dt);
        }

        // 5. Advance active boomerangs (curve steer, swept wall bounce, recall homing, parry-on-arrival, kill, pickup)
        self.step_boomerangs(&actions, dt);

        // 6. Power-up book spawning & pickup
        self.step_powerups(dt);

        // 7. Lethal hazards (water / cliff / pit)
        self.step_lethal_hazards();

        // 8. Sudden-death shrinking zone
        self.step_sudden_death(dt);

        // 9. Round end check
        let mut alive_count = 0usize;
        let mut last_alive = 0u8;
        for p in &self.players {
            if p.alive {
                alive_count += 1;
                last_alive = p.id;
            }
        }
        if self.active_players <= 1 {
            // Solo practice mode: keep running freely until player_0 dies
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

    fn step_player_movement(&mut self, idx: usize, act: ParsedAction, dt: f32) {
        let player_r = self.constants.movement.player_radius;
        let caffeinated = self.players[idx].has_powerup(PowerUpKind::Caffeinated);
        let dash_through = self.players[idx].has_powerup(PowerUpKind::DashThroughWalls);

        // Decrement timers
        {
            let p = &mut self.players[idx];
            if p.dash_cd > 0.0 {
                p.dash_cd = (p.dash_cd - dt).max(0.0);
            }
            if p.slash_cd > 0.0 {
                p.slash_cd = (p.slash_cd - dt).max(0.0);
            }
            if p.invuln_timer > 0.0 {
                p.invuln_timer = (p.invuln_timer - dt).max(0.0);
            }
        }

        // Turn facing toward movement input (if moving and not dashing)
        let move_mag = (act.move_x * act.move_x + act.move_y * act.move_y).sqrt();
        if move_mag > 0.05 && !self.players[idx].dashing {
            let target_angle = act.move_y.atan2(act.move_x);
            let diff = wrap_angle(target_angle - self.players[idx].facing);
            let max_turn = self.constants.movement.turn_rate_rad_s * dt;
            self.players[idx].facing = wrap_angle(self.players[idx].facing + diff.clamp(-max_turn, max_turn));
        }

        // Start dash if requested and ready
        if act.dash && !self.players[idx].dashing && self.players[idx].dash_cd <= 0.0 {
            let (dx, dy) = if move_mag > 0.05 {
                (act.move_x / move_mag, act.move_y / move_mag)
            } else {
                (self.players[idx].facing.cos(), self.players[idx].facing.sin())
            };
            let dur_mult = if dash_through {
                self.constants.powerups.dash_through_walls.duration_multiplier
            } else {
                1.0
            };
            let cd_mult = if caffeinated {
                self.constants.powerups.caffeinated.dash_cooldown_multiplier
            } else {
                1.0
            };

            let p = &mut self.players[idx];
            p.dashing = true;
            p.dash_timer = 0.0;
            p.dash_total_duration = self.constants.dash.duration_s * dur_mult;
            p.dash_dir_x = dx;
            p.dash_dir_y = dy;
            p.facing = dy.atan2(dx);
            p.dash_cd = self.constants.dash.cooldown_s * cd_mult;
            p.invuln_timer = p.invuln_timer.max(self.constants.dash.invulnerable_duration_s);
            p.phasing_wall = dash_through;
            // Cancel charge/slash cleanly on dash
            p.charging = false;
            p.charge_timer = 0.0;
            p.slashing = false;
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

        // Compute desired velocity
        let mut dash_just_finished = false;
        if self.players[idx].dashing {
            let p = &mut self.players[idx];
            let t = (p.dash_timer / p.dash_total_duration.max(1e-4)).clamp(0.0, 1.0);
            let curve = self.constants.dash.sample_velocity_curve(t);
            let phase_mult = if p.phasing_wall {
                self.constants.powerups.dash_through_walls.speed_multiplier
            } else {
                1.0
            };
            let caff_mult = if caffeinated { 1.1 } else { 1.0 };
            let spd = self.constants.dash.speed * curve * phase_mult * caff_mult;
            p.vx = p.dash_dir_x * spd;
            p.vy = p.dash_dir_y * spd;
            p.dash_timer += dt;
            if p.dash_timer >= p.dash_total_duration {
                p.dashing = false;
                dash_just_finished = true;
            }
        } else {
            let speed_mult = if caffeinated {
                self.constants.powerups.caffeinated.move_speed_multiplier
            } else {
                1.0
            };
            let charge_mult = if self.players[idx].charging {
                self.constants.movement.charge_move_speed_multiplier
            } else {
                1.0
            };
            let max_spd = self.constants.movement.max_speed * speed_mult * charge_mult;
            let tvx = act.move_x * max_spd;
            let tvy = act.move_y * max_spd;

            let p = &mut self.players[idx];
            // Add subtle slash lunge if in windup/active
            let (target_vx, target_vy) = if p.slashing
                && p.slash_phase_timer <= self.constants.slash.windup_s + self.constants.slash.active_s
            {
                let lunge = self.constants.slash.lunge_speed;
                (
                    tvx * 0.4 + p.facing.cos() * lunge,
                    tvy * 0.4 + p.facing.sin() * lunge,
                )
            } else {
                (tvx, tvy)
            };

            let mv = &self.constants.movement;
            if let (Some(force), Some(drag), false) = (mv.walk_force, mv.drag, p.slashing) {
                // Ported from decompiled Actor.ApplyForces + MoveActor (parity-checked vs real recordings).
                let f = force * speed_mult * charge_mult * dt;
                p.vx += act.move_x * f;
                p.vy += act.move_y * f;
                let k = (1.0 - drag * dt).clamp(0.0, 1.0);
                p.vx *= k;
                p.vy *= k;
                if let Some(lim) = mv.speed_limit {
                    let s2 = p.vx * p.vx + p.vy * p.vy;
                    if s2 > lim * lim {
                        let sc = lim / s2.sqrt();
                        p.vx *= sc;
                        p.vy *= sc;
                    }
                }
            } else {
            let dvx = target_vx - p.vx;
            let dvy = target_vy - p.vy;
            let dv_len = (dvx * dvx + dvy * dvy).sqrt();
            let rate = if move_mag > 0.05 || p.slashing {
                self.constants.movement.acceleration
            } else {
                self.constants.movement.deceleration
            };
            let max_dv = rate * dt;
            if dv_len <= max_dv || dv_len <= 1e-6 {
                p.vx = target_vx;
                p.vy = target_vy;
            } else {
                p.vx += (dvx / dv_len) * max_dv;
                p.vy += (dvy / dv_len) * max_dv;
            }
            }
        }

        // Swept / substepped integration to guarantee ZERO wall tunneling
        let vx = self.players[idx].vx;
        let vy = self.players[idx].vy;
        let disp_x = vx * dt;
        let disp_y = vy * dt;
        let disp_len = (disp_x * disp_x + disp_y * disp_y).sqrt();
        let max_substep = (player_r * 0.22).max(0.05);
        let substeps = ((disp_len / max_substep).ceil() as usize).clamp(1, 16);
        let sub_dx = disp_x / substeps as f32;
        let sub_dy = disp_y / substeps as f32;
        let is_dashing_now = self.players[idx].dashing || dash_just_finished;
        let is_phasing = self.players[idx].phasing_wall;

        for _ in 0..substeps {
            self.players[idx].x += sub_dx;
            self.players[idx].y += sub_dy;
            self.resolve_player_world_collisions(idx, is_dashing_now, is_phasing);
        }

        // If Dash Through Walls just ended, guarantee clean wall exit without getting stuck inside
        if dash_just_finished {
            if self.players[idx].phasing_wall {
                self.eject_player_from_interior_walls(idx);
            }
            self.players[idx].phasing_wall = false;
        }
    }

    fn resolve_player_world_collisions(&mut self, idx: usize, is_dashing: bool, is_phasing: bool) {
        let player_r = self.constants.movement.player_radius;
        let bounds = self.arena.bounds.clone();

        // Check breakable props first (dash can smash props!)
        let num_props = self.arena.breakable_props.len();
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
                    self.players[idx].x += mtv.push_x;
                    self.players[idx].y += mtv.push_y;
                    // Cancel inward velocity component along collision normal
                    let vn = self.players[idx].vx * mtv.normal_x + self.players[idx].vy * mtv.normal_y;
                    if vn < 0.0 {
                        self.players[idx].vx -= vn * mtv.normal_x;
                        self.players[idx].vy -= vn * mtv.normal_y;
                    }
                }
            }
        }

        // Resolve against solid walls (2 iterations for corners)
        for _ in 0..2 {
            for wall in &self.arena.solid_walls {
                if is_phasing && !wall.is_perimeter() {
                    continue;
                }
                let px = self.players[idx].x;
                let py = self.players[idx].y;
                if let Some(mtv) = circle_shape_mtv(px, py, player_r, wall) {
                    self.players[idx].x += mtv.push_x;
                    self.players[idx].y += mtv.push_y;
                    let vn = self.players[idx].vx * mtv.normal_x + self.players[idx].vy * mtv.normal_y;
                    if vn < 0.0 {
                        self.players[idx].vx -= vn * mtv.normal_x;
                        self.players[idx].vy -= vn * mtv.normal_y;
                    }
                }
            }

            // Hard clamp inside arena bounds so OOB is mathematically impossible
            self.players[idx].x = self.players[idx]
                .x
                .clamp(bounds.min_x + player_r, bounds.max_x - player_r);
            self.players[idx].y = self.players[idx]
                .y
                .clamp(bounds.min_y + player_r, bounds.max_y - player_r);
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

    fn eject_player_from_interior_walls(&mut self, idx: usize) {
        let player_r = self.constants.movement.player_radius;
        let px = self.players[idx].x;
        let py = self.players[idx].y;
        if !self.overlaps_any_solid_wall(px, py, player_r) {
            return;
        }

        let dir_x = self.players[idx].dash_dir_x;
        let dir_y = self.players[idx].dash_dir_y;
        let max_clear = self.constants.powerups.dash_through_walls.max_wall_thickness_clearance;
        let bounds = self.arena.bounds.clone();

        // Try advancing forward along dash direction to exit the far side of the wall cleanly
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

        // Fallback: push out via MTV iteratively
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

    fn resolve_player_player_separation(&mut self) {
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
                    self.players[i].x -= nx * push;
                    self.players[i].y -= ny * push;
                    self.players[j].x += nx * push;
                    self.players[j].y += ny * push;
                    let phase_i = self.players[i].phasing_wall;
                    let phase_j = self.players[j].phasing_wall;
                    let dash_i = self.players[i].dashing;
                    let dash_j = self.players[j].dashing;
                    self.resolve_player_world_collisions(i, dash_i, phase_i);
                    self.resolve_player_world_collisions(j, dash_j, phase_j);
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
        diff <= half_arc + 0.15 // slight forgiveness for close range
    }

    #[inline]
    fn is_player_slash_active(&self, idx: usize) -> bool {
        let p = &self.players[idx];
        p.alive
            && p.slashing
            && p.slash_phase_timer >= self.constants.slash.windup_s
            && p.slash_phase_timer <= self.constants.slash.windup_s + self.constants.slash.active_s
    }

    fn step_player_slash(&mut self, idx: usize, act: ParsedAction, dt: f32) {
        let caffeinated = self.players[idx].has_powerup(PowerUpKind::Caffeinated);
        let total_dur = self.constants.slash.windup_s
            + self.constants.slash.active_s
            + self.constants.slash.recovery_s;

        if act.slash
            && !self.players[idx].slashing
            && !self.players[idx].dashing
            && self.players[idx].slash_cd <= 0.0
        {
            let cd_mult = if caffeinated {
                self.constants.powerups.caffeinated.slash_cooldown_multiplier
            } else {
                1.0
            };
            let p = &mut self.players[idx];
            p.slashing = true;
            p.slash_phase_timer = 0.0;
            p.slash_total_duration = total_dur;
            p.slash_cd = self.constants.slash.cooldown_s * cd_mult;
            p.slash_hit_players_mask = 0;
            p.slash_parried_boomerangs_mask = 0;
            p.charging = false;
            p.charge_timer = 0.0;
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

        if !self.players[idx].slashing {
            return;
        }

        self.players[idx].slash_phase_timer += dt;
        let in_active = self.is_player_slash_active(idx);

        if in_active {
            // A. Breakable props in slash arc
            let num_props = self.arena.breakable_props.len();
            for prop_idx in 0..num_props {
                if self.prop_broken[prop_idx] {
                    continue;
                }
                if !self.arena.breakable_props[prop_idx].breaks_on_slash {
                    continue;
                }
                let (cx, cy, r) = self.arena.breakable_props[prop_idx].shape.center_and_radius();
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
                if b.state != BoomerangState::Flying && b.state != BoomerangState::Returning {
                    continue;
                }
                if self.is_in_slash_arc(idx, b.x, b.y, boom_r + 0.25) {
                    self.parry_boomerang(idx, b_idx);
                }
            }

            // C. Melee kill other players in slash arc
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
                    self.apply_lethal_hit(target_idx, Some(idx as u8), "slash", false);
                }
            }
        }

        if self.players[idx].slash_phase_timer >= self.players[idx].slash_total_duration {
            self.players[idx].slashing = false;
            self.players[idx].slash_phase_timer = 0.0;
        }
    }

    fn parry_boomerang(&mut self, player_idx: usize, boom_idx: usize) {
        let facing = self.players[player_idx].facing;
        let b = &mut self.boomerangs[boom_idx];
        let cur_spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
        let new_spd = (cur_spd.max(self.constants.boomerang.tap_throw_speed)
            * self.constants.slash.parry_deflect_speed_multiplier)
            .min(self.constants.boomerang.max_charge_throw_speed * 1.35);
        b.vx = facing.cos() * new_spd;
        b.vy = facing.sin() * new_spd;
        b.state = BoomerangState::Flying;
        b.deflected_by = Some(player_idx as u8);
        b.parry_grace_timer = 0.15;
        b.bounces = 0;

        let bx = b.x;
        let by = b.y;
        self.players[player_idx].slash_parried_boomerangs_mask |= 1u16 << boom_idx;
        self.players[player_idx].parries += 1;
        self.players[player_idx].tick_parries += 1;
        // Brief grace so deflecting player cannot die to the same boomerang tick
        self.players[player_idx].invuln_timer = self.players[player_idx]
            .invuln_timer
            .max(self.constants.slash.parry_stun_or_hitstop_s.max(0.05));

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
        if self.players[idx].dashing || self.players[idx].slashing {
            self.players[idx].prev_throw_hold = act.throw_hold;
            return;
        }

        let caffeinated = self.players[idx].has_powerup(PowerUpKind::Caffeinated);
        let prev_hold = self.players[idx].prev_throw_hold;
        let held = self.players[idx].boomerangs_held;

        if held > 0 {
            if act.throw_hold {
                let charge_mult = if caffeinated {
                    self.constants.powerups.caffeinated.charge_speed_multiplier
                } else {
                    1.0
                };
                let p = &mut self.players[idx];
                p.charging = true;
                p.charge_timer = (p.charge_timer + dt * charge_mult)
                    .min(self.constants.boomerang.max_charge_time_s);
            } else if prev_hold && self.players[idx].charging {
                // Release -> Throw!
                self.throw_boomerang(idx);
            }
        } else {
            // Unarmed: tap/press throw_hold triggers recall (or explosive detonation on recall)
            self.players[idx].charging = false;
            self.players[idx].charge_timer = 0.0;
            if act.throw_hold && !prev_hold {
                self.recall_player_boomerangs(idx);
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
                return;
            }
        };

        let min_c = self.constants.boomerang.min_charge_time_s;
        let max_c = self.constants.boomerang.max_charge_time_s;
        let span = (max_c - min_c).max(1e-4);
        let charge_ratio = ((self.players[idx].charge_timer - min_c) / span).clamp(0.0, 1.0);
        let speed = self.constants.boomerang.tap_throw_speed
            + (self.constants.boomerang.max_charge_throw_speed
                - self.constants.boomerang.tap_throw_speed)
                * charge_ratio;

        let facing = self.players[idx].facing;
        let spawn_offset = self.constants.movement.player_radius + 0.15;
        let bx = self.players[idx].x + facing.cos() * spawn_offset;
        let by = self.players[idx].y + facing.sin() * spawn_offset;
        let explosive = self.players[idx].has_powerup(PowerUpKind::Explosive);
        let id = self.next_boomerang_id;
        self.next_boomerang_id += 1;

        self.boomerangs[slot] = Boomerang {
            active: true,
            id,
            owner_id: idx as u8,
            x: bx,
            y: by,
            vx: facing.cos() * speed,
            vy: facing.sin() * speed,
            spin_angle: 0.0,
            state: BoomerangState::Flying,
            bounces: 0,
            age: 0.0,
            explosive,
            deflected_by: None,
            parry_grace_timer: 0.0,
        };

        let p = &mut self.players[idx];
        p.boomerangs_held = p.boomerangs_held.saturating_sub(1);
        p.charging = false;
        p.charge_timer = 0.0;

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

    fn recall_player_boomerangs(&mut self, idx: usize) {
        let mut to_detonate: Vec<usize> = Vec::new();
        let mut recalled_any = false;
        for b_idx in 0..MAX_BOOMERANGS {
            if !self.boomerangs[b_idx].active || self.boomerangs[b_idx].owner_id != idx as u8 {
                continue;
            }
            let b = &mut self.boomerangs[b_idx];
            if b.explosive && self.constants.powerups.explosive.detonates_on_recall && b.age >= 0.05 {
                to_detonate.push(b_idx);
                continue;
            }
            if b.state != BoomerangState::Returning {
                b.state = BoomerangState::Returning;
                b.deflected_by = None;
                recalled_any = true;
            }
        }
        if recalled_any {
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
        }
        for b_idx in to_detonate {
            self.detonate_boomerang(b_idx);
        }
    }

    fn detonate_boomerang(&mut self, b_idx: usize) {
        if !self.boomerangs[b_idx].active {
            return;
        }
        let b = self.boomerangs[b_idx];
        let bx = b.x;
        let by = b.y;
        let owner_id = b.owner_id;
        let blast_r = self.constants.powerups.explosive.blast_radius;
        let kills_owner = self.constants.powerups.explosive.kills_owner;
        let killer = b.deflected_by.or(Some(owner_id));

        // Deactivate boomerang and return slot to owner if alive so they aren't permanently disarmed
        self.boomerangs[b_idx].active = false;
        self.boomerangs[b_idx].state = BoomerangState::Inactive;
        let owner = &mut self.players[owner_id as usize];
        if owner.alive && owner.boomerangs_held < owner.max_boomerangs {
            owner.boomerangs_held += 1;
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

        // Break props within blast radius
        let num_props = self.arena.breakable_props.len();
        for prop_idx in 0..num_props {
            if self.prop_broken[prop_idx] || !self.arena.breakable_props[prop_idx].breaks_on_explosion
            {
                continue;
            }
            let (cx, cy, r) = self.arena.breakable_props[prop_idx].shape.center_and_radius();
            let d = ((cx - bx).powi(2) + (cy - by).powi(2)).sqrt();
            if d <= blast_r + r {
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

        // Hit players within blast radius
        let player_r = self.constants.movement.player_radius;
        for target_idx in 0..NUM_PLAYERS {
            if !self.players[target_idx].alive {
                continue;
            }
            if target_idx == owner_id as usize && !kills_owner && b.deflected_by.is_none() {
                continue;
            }
            let dx = self.players[target_idx].x - bx;
            let dy = self.players[target_idx].y - by;
            if (dx * dx + dy * dy).sqrt() <= blast_r + player_r {
                self.apply_lethal_hit(target_idx, killer, "explosion", false);
            }
        }
    }

    fn step_boomerangs(&mut self, actions: &[ParsedAction; NUM_PLAYERS], dt: f32) {
        let boom_r = self.constants.boomerang.radius;
        let pickup_r = self.constants.boomerang.pickup_radius;
        let player_r = self.constants.movement.player_radius;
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

            let owner_idx = self.boomerangs[b_idx].owner_id as usize;
            let state = self.boomerangs[b_idx].state;

            match state {
                BoomerangState::Inactive => {
                    self.boomerangs[b_idx].active = false;
                    continue;
                }
                BoomerangState::Dropped => {
                    self.boomerangs[b_idx].vx = 0.0;
                    self.boomerangs[b_idx].vy = 0.0;
                    // Check pickup by owner (or any alive player with room if owner is dead)
                    let bx = self.boomerangs[b_idx].x;
                    let by = self.boomerangs[b_idx].y;
                    if self.players[owner_idx].alive
                        && self.players[owner_idx].boomerangs_held < self.players[owner_idx].max_boomerangs
                    {
                        let dx = self.players[owner_idx].x - bx;
                        let dy = self.players[owner_idx].y - by;
                        if (dx * dx + dy * dy).sqrt() <= pickup_r + player_r * 0.5 {
                            self.players[owner_idx].boomerangs_held += 1;
                            self.boomerangs[b_idx].active = false;
                            self.boomerangs[b_idx].state = BoomerangState::Inactive;
                        }
                    } else if !self.players[owner_idx].alive {
                        for p_idx in 0..NUM_PLAYERS {
                            if self.players[p_idx].alive
                                && self.players[p_idx].boomerangs_held < self.players[p_idx].max_boomerangs
                            {
                                let dx = self.players[p_idx].x - bx;
                                let dy = self.players[p_idx].y - by;
                                if (dx * dx + dy * dy).sqrt() <= pickup_r + player_r * 0.5 {
                                    self.players[p_idx].boomerangs_held += 1;
                                    self.boomerangs[b_idx].active = false;
                                    self.boomerangs[b_idx].state = BoomerangState::Inactive;
                                    break;
                                }
                            }
                        }
                    }
                    continue;
                }
                BoomerangState::Flying => {
                    // Mid-flight curve steering by owner's movement direction
                    let spd = (self.boomerangs[b_idx].vx.powi(2) + self.boomerangs[b_idx].vy.powi(2)).sqrt();
                    if spd > 1e-3 {
                        if self.boomerangs[b_idx].deflected_by.is_none() && self.players[owner_idx].alive {
                            let act = actions[owner_idx];
                            let move_len = (act.move_x * act.move_x + act.move_y * act.move_y).sqrt();
                            if move_len > 0.1 {
                                let vx_hat = self.boomerangs[b_idx].vx / spd;
                                let vy_hat = self.boomerangs[b_idx].vy / spd;
                                let mx_hat = act.move_x / move_len;
                                let my_hat = act.move_y / move_len;
                                let cross = vx_hat * my_hat - vy_hat * mx_hat;
                                let dtheta = cross * self.constants.boomerang.curve_steering_rate_rad_s * dt;
                                let ca = dtheta.cos();
                                let sa = dtheta.sin();
                                let nvx = self.boomerangs[b_idx].vx * ca - self.boomerangs[b_idx].vy * sa;
                                let nvy = self.boomerangs[b_idx].vx * sa + self.boomerangs[b_idx].vy * ca;
                                self.boomerangs[b_idx].vx = nvx;
                                self.boomerangs[b_idx].vy = nvy;
                            }
                        }
                        // Flight deceleration
                        let new_spd = (spd - self.constants.boomerang.flight_deceleration * dt).max(0.0);
                        if new_spd <= self.constants.boomerang.drop_speed_threshold {
                            self.boomerangs[b_idx].vx = 0.0;
                            self.boomerangs[b_idx].vy = 0.0;
                            self.boomerangs[b_idx].state = BoomerangState::Dropped;
                            continue;
                        } else {
                            let scale = new_spd / spd;
                            self.boomerangs[b_idx].vx *= scale;
                            self.boomerangs[b_idx].vy *= scale;
                        }
                    } else {
                        self.boomerangs[b_idx].state = BoomerangState::Dropped;
                        continue;
                    }
                }
                BoomerangState::Returning => {
                    if !self.players[owner_idx].alive {
                        // Owner died mid-recall -> drop in place
                        self.boomerangs[b_idx].vx = 0.0;
                        self.boomerangs[b_idx].vy = 0.0;
                        self.boomerangs[b_idx].state = BoomerangState::Dropped;
                        continue;
                    }
                    let ox = self.players[owner_idx].x;
                    let oy = self.players[owner_idx].y;
                    let dx = ox - self.boomerangs[b_idx].x;
                    let dy = oy - self.boomerangs[b_idx].y;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist <= pickup_r {
                        if self.players[owner_idx].boomerangs_held < self.players[owner_idx].max_boomerangs {
                            self.players[owner_idx].boomerangs_held += 1;
                        }
                        self.boomerangs[b_idx].active = false;
                        self.boomerangs[b_idx].state = BoomerangState::Inactive;
                        continue;
                    }
                    let desired_angle = dy.atan2(dx);
                    let cur_spd = (self.boomerangs[b_idx].vx.powi(2) + self.boomerangs[b_idx].vy.powi(2)).sqrt();
                    let next_spd = (cur_spd + self.constants.boomerang.recall_acceleration * dt)
                        .min(self.constants.boomerang.recall_max_speed);
                    let next_angle = if cur_spd < 1.0 {
                        desired_angle
                    } else {
                        let cur_angle = self.boomerangs[b_idx].vy.atan2(self.boomerangs[b_idx].vx);
                        let diff = wrap_angle(desired_angle - cur_angle);
                        let max_turn = self.constants.boomerang.recall_homing_turn_rate_rad_s * dt;
                        wrap_angle(cur_angle + diff.clamp(-max_turn, max_turn))
                    };
                    self.boomerangs[b_idx].vx = next_angle.cos() * next_spd;
                    self.boomerangs[b_idx].vy = next_angle.sin() * next_spd;
                }
            }

            // Spin visual angle
            let spd = (self.boomerangs[b_idx].vx.powi(2) + self.boomerangs[b_idx].vy.powi(2)).sqrt();
            self.boomerangs[b_idx].spin_angle =
                (self.boomerangs[b_idx].spin_angle + (12.0 + spd * 0.9) * dt) % std::f32::consts::TAU;

            // Substepped movement for anti-tunneling wall ricochet & hit checks
            let disp_x = self.boomerangs[b_idx].vx * dt;
            let disp_y = self.boomerangs[b_idx].vy * dt;
            let disp_len = (disp_x * disp_x + disp_y * disp_y).sqrt();
            let max_step = (boom_r * 0.45).max(0.08);
            let substeps = ((disp_len / max_step).ceil() as usize).clamp(1, 16);
            let sub_dt = dt / substeps as f32;

            'sub: for _ in 0..substeps {
                if !self.boomerangs[b_idx].active {
                    break 'sub;
                }
                self.boomerangs[b_idx].x += self.boomerangs[b_idx].vx * sub_dt;
                self.boomerangs[b_idx].y += self.boomerangs[b_idx].vy * sub_dt;

                let bx = self.boomerangs[b_idx].x;
                let by = self.boomerangs[b_idx].y;
                let is_returning = self.boomerangs[b_idx].state == BoomerangState::Returning;

                // 1. Check breakable props
                let num_props = self.arena.breakable_props.len();
                for prop_idx in 0..num_props {
                    if self.prop_broken[prop_idx] {
                        continue;
                    }
                    let prop = &self.arena.breakable_props[prop_idx];
                    if let Some(mtv) = circle_shape_mtv(bx, by, boom_r, &prop.shape) {
                        if prop.breaks_on_boomerang {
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
                            if self.boomerangs[b_idx].explosive {
                                self.detonate_boomerang(b_idx);
                                break 'sub;
                            }
                        } else if prop.blocks_boomerang && !is_returning {
                            self.boomerangs[b_idx].x += mtv.push_x;
                            self.boomerangs[b_idx].y += mtv.push_y;
                            let vn = self.boomerangs[b_idx].vx * mtv.normal_x
                                + self.boomerangs[b_idx].vy * mtv.normal_y;
                            if vn < 0.0 {
                                let rest = self.constants.boomerang.wall_bounce_restitution;
                                self.boomerangs[b_idx].vx =
                                    (self.boomerangs[b_idx].vx - 2.0 * vn * mtv.normal_x) * rest;
                                self.boomerangs[b_idx].vy =
                                    (self.boomerangs[b_idx].vy - 2.0 * vn * mtv.normal_y) * rest;
                            }
                        }
                    }
                }

                // 2. Solid wall collisions (only for Flying; Returning boomerangs home cleanly back to owner over walls)
                if !is_returning {
                    let mut hit_wall_normal: Option<(f32, f32)> = None;
                    for wall in &self.arena.solid_walls {
                        if let Some(mtv) = circle_shape_mtv(
                            self.boomerangs[b_idx].x,
                            self.boomerangs[b_idx].y,
                            boom_r,
                            wall,
                        ) {
                            self.boomerangs[b_idx].x += mtv.push_x;
                            self.boomerangs[b_idx].y += mtv.push_y;
                            hit_wall_normal = Some((mtv.normal_x, mtv.normal_y));
                            break;
                        }
                    }

                    // Also bounce off arena outer bounds if no perimeter wall caught it
                    if hit_wall_normal.is_none() {
                        if self.boomerangs[b_idx].x < bounds.min_x + boom_r {
                            self.boomerangs[b_idx].x = bounds.min_x + boom_r;
                            hit_wall_normal = Some((1.0, 0.0));
                        } else if self.boomerangs[b_idx].x > bounds.max_x - boom_r {
                            self.boomerangs[b_idx].x = bounds.max_x - boom_r;
                            hit_wall_normal = Some((-1.0, 0.0));
                        } else if self.boomerangs[b_idx].y < bounds.min_y + boom_r {
                            self.boomerangs[b_idx].y = bounds.min_y + boom_r;
                            hit_wall_normal = Some((0.0, 1.0));
                        } else if self.boomerangs[b_idx].y > bounds.max_y - boom_r {
                            self.boomerangs[b_idx].y = bounds.max_y - boom_r;
                            hit_wall_normal = Some((0.0, -1.0));
                        }
                    }

                    if let Some((nx, ny)) = hit_wall_normal {
                        if self.boomerangs[b_idx].explosive {
                            self.detonate_boomerang(b_idx);
                            break 'sub;
                        }
                        if self.boomerangs[b_idx].bounces < self.constants.boomerang.max_wall_bounces {
                            let vn = self.boomerangs[b_idx].vx * nx + self.boomerangs[b_idx].vy * ny;
                            if vn < 0.0 {
                                let rest = self.constants.boomerang.wall_bounce_restitution;
                                self.boomerangs[b_idx].vx =
                                    (self.boomerangs[b_idx].vx - 2.0 * vn * nx) * rest;
                                self.boomerangs[b_idx].vy =
                                    (self.boomerangs[b_idx].vy - 2.0 * vn * ny) * rest;
                            }
                            self.boomerangs[b_idx].bounces += 1;
                        } else {
                            self.boomerangs[b_idx].vx = 0.0;
                            self.boomerangs[b_idx].vy = 0.0;
                            self.boomerangs[b_idx].state = BoomerangState::Dropped;
                            break 'sub;
                        }
                    }
                } else {
                    // Returning boomerang: keep within bounds and check owner catch
                    self.boomerangs[b_idx].x = self.boomerangs[b_idx]
                        .x
                        .clamp(bounds.min_x + boom_r, bounds.max_x - boom_r);
                    self.boomerangs[b_idx].y = self.boomerangs[b_idx]
                        .y
                        .clamp(bounds.min_y + boom_r, bounds.max_y - boom_r);
                    if self.players[owner_idx].alive {
                        let dx = self.players[owner_idx].x - self.boomerangs[b_idx].x;
                        let dy = self.players[owner_idx].y - self.boomerangs[b_idx].y;
                        if (dx * dx + dy * dy).sqrt() <= pickup_r {
                            if self.players[owner_idx].boomerangs_held
                                < self.players[owner_idx].max_boomerangs
                            {
                                self.players[owner_idx].boomerangs_held += 1;
                            }
                            self.boomerangs[b_idx].active = false;
                            self.boomerangs[b_idx].state = BoomerangState::Inactive;
                            break 'sub;
                        }
                    }
                }

                // 3. Catch own bouncing boomerang if returned near owner after self-delay
                if !is_returning
                    && self.boomerangs[b_idx].deflected_by.is_none()
                    && self.boomerangs[b_idx].age >= self.constants.boomerang.friendly_fire_self_delay_s
                    && self.players[owner_idx].alive
                    && self.players[owner_idx].boomerangs_held < self.players[owner_idx].max_boomerangs
                {
                    let dx = self.players[owner_idx].x - self.boomerangs[b_idx].x;
                    let dy = self.players[owner_idx].y - self.boomerangs[b_idx].y;
                    if (dx * dx + dy * dy).sqrt() <= pickup_r {
                        self.players[owner_idx].boomerangs_held += 1;
                        self.boomerangs[b_idx].active = false;
                        self.boomerangs[b_idx].state = BoomerangState::Inactive;
                        break 'sub;
                    }
                }

                // 4. Player collision (with parry check first!)
                let cur_spd = (self.boomerangs[b_idx].vx.powi(2) + self.boomerangs[b_idx].vy.powi(2)).sqrt();
                let is_lethal_speed = cur_spd >= self.constants.boomerang.min_lethal_speed
                    || (is_returning && cur_spd >= 2.0);
                if !is_lethal_speed {
                    continue;
                }

                let b_x = self.boomerangs[b_idx].x;
                let b_y = self.boomerangs[b_idx].y;
                let b_owner = self.boomerangs[b_idx].owner_id;
                let b_deflected = self.boomerangs[b_idx].deflected_by;
                let b_parry_grace = self.boomerangs[b_idx].parry_grace_timer;
                let b_explosive = self.boomerangs[b_idx].explosive;

                for p_idx in 0..NUM_PLAYERS {
                    if !self.players[p_idx].alive {
                        continue;
                    }
                    // Self-hit rules
                    if p_idx == b_owner as usize && b_deflected.is_none() {
                        if !self.constants.combat.self_boomerang_can_kill
                            || self.boomerangs[b_idx].age
                                < self.constants.boomerang.friendly_fire_self_delay_s
                        {
                            continue;
                        }
                    }
                    if b_deflected == Some(p_idx as u8) && b_parry_grace > 0.0 {
                        continue;
                    }

                    // Check if player is actively slashing this incoming boomerang (mid-air parry!)
                    if self.is_player_slash_active(p_idx)
                        && (self.players[p_idx].slash_parried_boomerangs_mask & (1u16 << b_idx)) == 0
                        && self.is_in_slash_arc(p_idx, b_x, b_y, boom_r + 0.25)
                    {
                        self.parry_boomerang(p_idx, b_idx);
                        continue;
                    }

                    let dx = self.players[p_idx].x - b_x;
                    let dy = self.players[p_idx].y - b_y;
                    if (dx * dx + dy * dy).sqrt() <= boom_r + player_r {
                        if b_explosive {
                            self.detonate_boomerang(b_idx);
                            break 'sub;
                        } else {
                            let killer = b_deflected.or(Some(b_owner));
                            self.apply_lethal_hit(p_idx, killer, "boomerang", false);
                        }
                    }
                }
            }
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
            if let Some(kid) = killer_id {
                if kid as usize != victim_idx {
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

        // Kill victim
        let p = &mut self.players[victim_idx];
        p.alive = false;
        p.vx = 0.0;
        p.vy = 0.0;
        p.dashing = false;
        p.slashing = false;
        p.charging = false;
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
                // Find free spawn slots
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

        // Check pickup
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

    fn step_lethal_hazards(&mut self) {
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
                continue;
            }
            let px = self.players[p_idx].x;
            let py = self.players[p_idx].y;
            for h_idx in 0..num_hazards {
                if !self.arena.lethal_hazards[h_idx].kills_player {
                    continue;
                }
                if point_in_shape(px, py, &self.arena.lethal_hazards[h_idx].shape) {
                    let cause = self.arena.lethal_hazards[h_idx].kind.clone();
                    self.apply_lethal_hit(p_idx, None, &cause, !shield_blocks);
                    break;
                }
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
            let mut active_booms: [(f32, u32, usize); MAX_BOOMERANGS] = [(0.0, 0, 0); MAX_BOOMERANGS];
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

    /// Helper: check if player circle overlaps any solid wall (for unit tests).
    pub fn player_overlaps_solid_wall(&self, idx: usize) -> bool {
        if idx >= NUM_PLAYERS {
            return false;
        }
        let r = self.constants.movement.player_radius;
        self.overlaps_any_solid_wall(self.players[idx].x, self.players[idx].y, r)
    }

    /// Helper: verify all players are inside arena bounds and all values are finite.
    pub fn check_invariants(&self) -> Result<(), String> {
        let b = &self.arena.bounds;
        let r = self.constants.movement.player_radius;
        let eps = 1e-3;
        for p in &self.players {
            if !p.x.is_finite() || !p.y.is_finite() || !p.vx.is_finite() || !p.vy.is_finite() || !p.facing.is_finite() {
                return Err(format!("Non-finite state on player {}", p.id));
            }
            if p.x < b.min_x + r - eps
                || p.x > b.max_x - r + eps
                || p.y < b.min_y + r - eps
                || p.y > b.max_y - r + eps
            {
                return Err(format!(
                    "Player {} out of bounds at ({}, {})",
                    p.id, p.x, p.y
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

    /// Helper: expose solid wall slice for debug/testing.
    #[allow(dead_code)]
    pub fn solid_walls(&self) -> &[Shape] {
        &self.arena.solid_walls
    }
}
