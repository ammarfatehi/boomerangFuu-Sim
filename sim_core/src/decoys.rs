//! Decoy and Disguise.
//!
//! Decoy (Decoy.cs, DecoyInput.cs, DecoyAI.cs, GameManager.CreateDecoy): once per round, the first dash
//! or teleport made while holding the power leaves a second body behind. It dashes off, then wanders.
//! It is an Actor like a player (same walk, dash, falls and wall casts), draws homing discs, lets
//! players run through it, and vanishes at any touch.
//!
//! The Actor code in sim.rs works on `players[idx]`, so a decoy's body takes its owner's place there
//! for the length of its own turn (`as_decoy`), with `decoy_turn` telling the few spots that differ.
//!
//! Disguise (Player.cs:1287-1302): a look only, nothing in the physics reads it.

use super::powerups::pt;
use super::*;
use crate::state::{Player, NUM_PLAYERS};

const DASH_SCAN_WU: f32 = 9.45; // Actor.dashDistanceInvulnerable: also the length of the stick on the first tick
const OWNER_DEAD_S: f32 = 0.333; // GameManager.KillDecoyAfterDelay
const MOVE_FASTER: f32 = 1.4; // Decoy.GetMoveSpeed
const DISGUISE_S: f32 = 0.2; // Player.disguiseStartDuration
const DISGUISE_START_WU: f32 = 0.5;
const DISGUISE_KEEP_WU: f32 = 5.5;

/// What the recorded game's decoy was told to do this tick (parity replays only).
#[derive(Debug, Clone, Copy)]
pub struct DecoyFeed {
    pub mv: (f32, f32),
    pub dash: Option<(f32, f32)>,
}

#[derive(Debug, Clone)]
pub struct Decoy {
    /// `body.alive`: the decoy is out there.
    pub body: Player,
    /// Player.hasCreatedDecoy
    pub created: bool,
    /// Decoy.activePowerup, of which only MoveFaster does anything.
    pub fast: bool,
    pub discs: u8,
    pub age: u32,
    pub owner_dead_s: f32,
    pub owner_was_dead: bool,
    /// Players whose swing, and disc slots whose trigger, its damage circle touched last step.
    melee_touch: u8,
    disc_touch: u16,
    /// Pose after this frame's Update, for the next frame's interpolation.
    pre_fixed: (f32, f32, f32),
    pub mv: (f32, f32),
    dash: Option<(f32, f32)>,
    target: (f32, f32),
    patience_s: f32,
    pub feed: Option<DecoyFeed>,
}

impl Decoy {
    pub fn none(owner: usize) -> Self {
        let mut body = Player::new(owner as u8, 0.0, 0.0, 0.0);
        body.alive = false;
        body.boomerangs_held = 0;
        Self {
            body,
            created: false,
            fast: false,
            discs: 0,
            age: 0,
            owner_dead_s: 0.0,
            owner_was_dead: false,
            melee_touch: 0,
            disc_touch: 0,
            pre_fixed: (0.0, 0.0, 0.0),
            mv: (0.0, 0.0),
            dash: None,
            target: (0.0, 0.0),
            patience_s: 0.0,
            feed: None,
        }
    }
}

impl SimWorld {
    #[inline]
    pub fn any_decoy(&self) -> bool {
        self.decoys.iter().any(|d| d.body.alive)
    }

    /// Run Actor code on decoy `o`. Its stats and events are not the owner's; props it breaks are.
    pub fn as_decoy(&mut self, o: usize, f: impl FnOnce(&mut Self)) {
        let stats = self.tick_stats[o];
        let n = self.events.len();
        std::mem::swap(&mut self.players[o], &mut self.decoys[o].body);
        self.decoy_turn = Some(o as u8);
        f(self);
        self.decoy_turn = None;
        std::mem::swap(&mut self.players[o], &mut self.decoys[o].body);
        self.tick_stats[o] = stats;
        let mut k = 0;
        self.events.retain(|e| {
            k += 1;
            k <= n || e.event_type == "prop_break"
        });
        if self.decoys[o].body.is_on_fire {
            self.decoys[o].body.alive = false; // Decoy.ToggleFire(true) dies
        }
    }

    /// Player.Dash (Player.cs:1392, 1417): after a dash or teleport that went off.
    pub fn decoy_try_create(&mut self, o: usize) {
        if self.decoy_turn.is_some() || self.decoys[o].created || !self.players[o].pw.has(pt::DECOY) {
            return;
        }
        let p = &self.players[o];
        let (x, y, up) = (p.x, p.y, (p.facing.cos(), p.facing.sin()));
        let (discs, bits, floor) = (p.boomerangs_held.max(1), p.pw.bits, p.floor);
        let feed = self.decoys[o].feed;
        let mut d = Decoy::none(o);
        d.body = Player::new(o as u8, x, y, p.facing);
        d.body.boomerangs_held = 0;
        d.body.floor = floor;
        d.body.drag = self.base_drag();
        d.body.dash_total_duration = self.constants.dash.duration_s;
        d.body.dash_timer = d.body.dash_total_duration;
        (d.created, d.discs, d.fast, d.feed) = (true, discs, bits & pt::MOVE_FASTER != 0, feed);
        d.pre_fixed = (x, y, d.body.facing);
        self.decoys[o] = d;
        // GameManager.cs:1677-1682: off in a random direction, not the way the owner faces
        let a = self.pm.rng.range_f(0.0, std::f32::consts::TAU);
        let (mut dx, mut dy) = (a.cos(), a.sin());
        if dx * up.0 + dy * up.1 > 0.5 {
            (dx, dy) = (-dx, -dy);
        }
        // DecoyAI.FindSafePlaceToDash
        let reach = DASH_SCAN_WU / self.world_scale();
        let start = dy.atan2(dx);
        for i in 0..16 {
            let (s, c) = (start + (22.5 * i as f32).to_radians()).sin_cos();
            if self.is_point_on_hazard(x + c * reach, y + s * reach)
                || !self.is_dash_safe_from(x, y, 0.0, 0.0, c, s, 1.0, self.base_drag(), self.constants.dash.duration_s, false, floor)
            {
                continue;
            }
            self.decoys[o].mv = (c * DASH_SCAN_WU, s * DASH_SCAN_WU);
            self.decoys[o].dash = Some((c, s));
            break;
        }
        let (mx, my) = feed.map_or(self.decoys[o].mv, |f| f.mv);
        if mx != 0.0 || my != 0.0 {
            self.as_decoy(o, |w| w.rotate_snap_to(o, mx, my));
        }
    }

    /// Trigger callbacks of the last physics step (Decoy.OnDamageColliderTriggered): any swing and any
    /// flying disc, its owner's included, on entering the damage circle.
    pub fn decoys_callbacks(&mut self, swing_live: &[(bool, bool); NUM_PLAYERS]) {
        let d = self.world_scale();
        for o in 0..NUM_PLAYERS {
            if !self.decoys[o].body.alive {
                continue;
            }
            let (x, y) = (self.decoys[o].body.x, self.decoys[o].body.y);
            let (mut melee, mut discs, mut hit) = (0u8, 0u16, false);
            for a in 0..NUM_PLAYERS {
                if !(swing_live[a].0 || swing_live[a].1) || !self.is_in_melee_polygon(a, x, y, (PLAYER_DAMAGE_R_WU + 0.01) / d) {
                    continue;
                }
                melee |= 1 << a;
                hit |= self.decoys[o].melee_touch & (1 << a) == 0
                    && !self.segment_blocked_by_wall(x, y, self.players[a].x, self.players[a].y);
            }
            for k in 0..MAX_BOOMERANGS {
                let b = &self.boomerangs[k];
                if !b.active || b.spawned_this_tick || matches!(b.state, BoomerangState::Dropped | BoomerangState::Inactive) {
                    continue;
                }
                if (b.x - x).hypot(b.y - y) <= (PLAYER_DAMAGE_R_WU + DISC_TRIGGER_R_WU) / d {
                    discs |= 1 << k;
                    hit |= self.decoys[o].disc_touch & (1 << k) == 0 && !self.segment_blocked_by_wall(x, y, b.x, b.y);
                }
            }
            let dec = &mut self.decoys[o];
            (dec.melee_touch, dec.disc_touch) = (melee, discs);
            if hit && !dec.body.dashing {
                dec.body.alive = false;
            }
        }
    }

    /// Update: timers, the way out when its owner is gone, DecoyAI and DecoyInput.
    pub fn decoys_update(&mut self, update_dt: f32) {
        for o in 0..NUM_PLAYERS {
            if !self.decoys[o].body.alive {
                continue;
            }
            let new = self.decoys[o].age == 0;
            if !new && update_dt > 0.0 {
                self.as_decoy(o, |w| {
                    w.step_player_timers_and_respawns(o, update_dt);
                    let (on, a) = (w.interp_factor < 1.0, w.interp_factor.clamp(0.0, 1.0));
                    w.step_falling_player(o, update_dt, on, a);
                });
                self.decoy_bounds(o, update_dt);
                if !self.players[o].alive {
                    if self.decoys[o].owner_was_dead {
                        self.decoys[o].owner_dead_s += update_dt;
                    }
                    self.decoys[o].owner_was_dead = true;
                    if self.decoys[o].owner_dead_s >= OWNER_DEAD_S {
                        self.decoys[o].body.alive = false;
                    }
                }
            }
            if !self.decoys[o].body.alive {
                continue;
            }
            let dash = match self.decoys[o].feed.take() {
                Some(f) => {
                    self.decoys[o].mv = f.mv;
                    f.dash
                }
                None if new => None, // DecoyInput takes the button on the next frame
                None => {
                    self.decoy_wander(o, update_dt);
                    self.decoys[o].dash.take()
                }
            };
            if let Some((dx, dy)) = dash {
                let act = ParsedAction { move_x: dx, move_y: dy, throw_hold: false, dash: true, slash: false };
                let dt = self.dt;
                self.as_decoy(o, |w| {
                    w.step_player_input_actions_inner(o, act, dt, update_dt, false);
                });
            }
            let dec = &mut self.decoys[o];
            dec.age += 1;
            dec.pre_fixed = (dec.body.x, dec.body.y, dec.body.facing);
            dec.body.prev_ride = (dec.body.x, dec.body.y);
        }
    }

    /// Decoy.FixedUpdate, right after the players'.
    pub fn decoys_fixed(&mut self, dt: f32) {
        for o in 0..NUM_PLAYERS {
            if !self.decoys[o].body.alive {
                continue;
            }
            let (mv, fast) = (self.decoys[o].mv, self.decoys[o].fast);
            let k = if fast && !self.decoys[o].body.dashing { MOVE_FASTER } else { 1.0 };
            let act = ParsedAction { move_x: mv.0, move_y: mv.1, throw_hold: false, dash: false, slash: false };
            self.decoys[o].body.walk_mult = k;
            self.as_decoy(o, |w| w.step_player_fixed_update(o, act, dt));
            let dec = &mut self.decoys[o];
            let (px, py) = dec.body.teleport_forget.take().unwrap_or((dec.pre_fixed.0, dec.pre_fixed.1));
            if (px, py) != (dec.pre_fixed.0, dec.pre_fixed.1) {
                dec.body.prev_ride = (px, py);
            }
            (dec.body.prev_x, dec.body.prev_y, dec.body.prev_facing) = (px, py, dec.pre_fixed.2);
        }
    }

    /// A player's move ran into decoy `j` (Decoy.CollisionEnter2D); the player feels nothing.
    pub fn decoy_bumped(&mut self, j: usize, by: usize, nx: f32, ny: f32) {
        if j == by {
            return;
        }
        if !self.decoys[j].body.dashing {
            self.decoys[j].body.alive = false;
            return;
        }
        let (v, dash, ts) = {
            let p = &self.players[by];
            ((p.vs_x, p.vs_y), p.dashing, p.time_scaler)
        };
        self.as_decoy(j, |w| {
            w.pwd_on_player_touch(j, by);
            let p = &w.players[j];
            let (mine, my_ts) = ((p.vs_x, p.vs_y), p.time_scaler);
            w.apply_single_player_collision(j, nx, ny, mine, v, true, dash, my_ts, ts);
        });
    }

    /// Decoy.CheckForSquishing: no pushing out, a moving wall on top of it ends it.
    pub fn decoy_squished(&mut self, idx: usize) {
        let skin = 0.01 / self.world_scale();
        let r = self.constants.movement.player_radius - skin;
        let (x, y) = (self.players[idx].x, self.players[idx].y);
        let hit = (0..self.moving_walls.len()).any(|m| {
            self.moving_walls[m].phase == crate::state::WallPhase::Moving
                && signed_distance_shape(x, y, &self.arena.solid_walls[self.arena.moving_walls[m].wall_index]).0 < r + skin
        });
        if hit {
            self.players[idx].alive = false;
        }
    }

    /// Decoy.CheckIfPlayerIsInBounds
    fn decoy_bounds(&mut self, o: usize, update_dt: f32) {
        let b = &self.live_bounds;
        let p = &self.decoys[o].body;
        let a = self.interp_factor.clamp(0.0, 1.0);
        let (x, y) = (p.prev_x + (p.x - p.prev_x) * a, p.prev_y + (p.y - p.prev_y) * a);
        let out = !(self.arena.allow_oob && !self.shrink_begun()) && (x <= b.min_x || x >= b.max_x || y <= b.min_y || y >= b.max_y);
        let shrinking = self.sd_shrinking && self.shrink_begun();
        let p = &mut self.decoys[o].body;
        if !out {
            p.oob_timer = 0.0;
        } else {
            if p.oob_timer <= 0.0 {
                p.oob_duration = if shrinking { OOB_SHRINKING_DURATION_S } else { OOB_DURATION_S };
            }
            if p.oob_timer >= p.oob_duration - 1e-4 {
                p.alive = false;
            }
            p.oob_timer += update_dt;
        }
    }

    /// DecoyAI's wandering, simply: walk to random points in view, and keep off the hazards. The real
    /// one follows a navigation grid; which way a bot decides to go is not part of the game's rules.
    fn decoy_wander(&mut self, o: usize, update_dt: f32) {
        let (x, y, up) = {
            let p = &self.decoys[o].body;
            (p.x, p.y, (p.facing.cos(), p.facing.sin()))
        };
        let near = 1.5 / self.world_scale();
        self.decoys[o].patience_s -= update_dt;
        let (tx, ty) = self.decoys[o].target;
        let ahead = |k: f32| (x + up.0 * k, y + up.1 * k);
        let (hx, hy) = ahead(2.0 / self.world_scale());
        let stop = !self.decoys[o].body.dashing && self.is_point_on_hazard(hx, hy);
        if stop || self.decoys[o].patience_s <= 0.0 || (tx - x).hypot(ty - y) < near {
            let b = self.live_bounds.clone();
            let mut best = (-2.0f32, (x, y));
            for _ in 0..12 {
                let at = (self.pm.rng.range_f(b.min_x, b.max_x), self.pm.rng.range_f(b.min_y, b.max_y));
                let (dx, dy) = (at.0 - x, at.1 - y);
                let len = dx.hypot(dy).max(1e-4);
                let mut s = (dx * up.0 + dy * up.1) / len * if stop { -1.0 } else { 1.0 };
                if self.segment_blocked_by_wall(x, y, at.0, at.1) || (1..=4).any(|i| self.is_point_on_hazard(x + dx * i as f32 / 4.0, y + dy * i as f32 / 4.0)) {
                    s -= 2.5;
                }
                if s > best.0 {
                    best = (s, at);
                }
            }
            self.decoys[o].target = best.1;
            self.decoys[o].patience_s = self.pm.rng.range_f(1.25, 2.75);
        }
        let dec = &mut self.decoys[o];
        let (dx, dy) = (dec.target.0 - x, dec.target.1 - y);
        let len = dx.hypot(dy);
        let want = if len > near * 0.5 { (dx / len, dy / len) } else { (0.0, 0.0) };
        // AI.moveDir eases towards the wanted direction at moveInputSpeed 20, every other frame
        if dec.age % 2 == 0 {
            dec.mv.0 += (want.0 - dec.mv.0) / 3.0;
            dec.mv.1 += (want.1 - dec.mv.1) / 3.0;
        }
    }

    /// Player.Update's disguise block, after this frame's input.
    pub fn step_disguise(&mut self, i: usize, busy: bool, update_dt: f32) {
        let d = self.world_scale();
        let frozen = self.pwd_is_frozen(i);
        let p = &mut self.players[i];
        if !p.pw.has(pt::DISGUISE) {
            (p.is_disguised, p.disguise_timer) = (false, 0.0);
            return;
        }
        let v = p.vx.hypot(p.vy) * d;
        let still = v < DISGUISE_KEEP_WU && p.stun_timer <= 0.0 && !p.dashing && !p.is_lunging && !frozen && p.can_walk && !p.is_falling;
        if !still || busy || p.is_on_fire || p.pw.ice.slimed || p.invuln_timer > 0.0 {
            (p.is_disguised, p.disguise_timer) = (false, 0.0);
        } else if !p.is_disguised && v < DISGUISE_START_WU {
            p.disguise_timer += update_dt * p.time_scaler;
            p.is_disguised = p.disguise_timer >= DISGUISE_S;
        }
    }
}
