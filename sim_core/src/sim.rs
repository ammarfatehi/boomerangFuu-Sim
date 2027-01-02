use std::f32::consts::FRAC_PI_2;

use rand::Rng;

use crate::config::Shape;
use crate::geom::{toi_cast_shape, 
    circle_cast_circle, slerp_step, circle_intersects_polygon, circle_shape_mtv,
    clamp_magnitude, overlap_circle_shape, point_in_shape, ray_bounds_dist_inv, ray_shape_dist,
    signed_distance_shape, wrap_angle, CircleCastHit,
};
use crate::movers::MoverRef;
use crate::state::{ContactPush, INPUT_BUF_CAP, 
    Boomerang, BoomerangState, Explosion, PowerUpKind, SimEvent, SimWorld, MAX_BOOKS,
    MAX_BOOMERANGS, MAX_EXPLOSIONS, NUM_PLAYERS, OBS_DIM, OBS_DIM_V2, V2_DISC_FIELDS, V2_DISC_OFF, V2_OPP_FIELDS, V2_OPP_OFF, V2_RAY_OFF, V2_WORLD_OFF, STAT_BOOM_DEATHS, STAT_DASHES,
    STAT_DEATHS, STAT_EXPLOSION_DEATHS, STAT_FALLS_SAVED, STAT_HAZARD_DEATHS, STAT_KILLS,
    STAT_PARRIES, STAT_PICKUPS, STAT_SD_DEATHS, STAT_SELF_KILLS, STAT_SHIELD_BREAKS,
    STAT_SLASHES, STAT_SLASH_DEATHS, STAT_THROWS, TICK_STATS_DIM,
};

const RAY_COUNT: usize = 16;

/// The powerup system (books, pickup roll, per-player and match-level powerup state).
#[path = "powerups.rs"]
pub mod powerups;
#[path = "powerups_disc.rs"]
pub mod powerups_disc;
#[path = "decoys.rs"]
pub mod decoys;

// Ground-truth Boomerang Fu physics constants from Assembly-CSharp.dll (Actor.cs, Player.cs, Disc.cs, Projectile.cs)
const AIM_MOVE_LAG_DUR: f32 = 0.5; // Actor.aimMoveLagDuration = 0.5f
const LUNGE_DURATION: f32 = 0.1125; // Actor.lungeDuration = 0.1125f
const DISC_MASS: f32 = 0.6; // Disc.prefab Rigidbody2D mass
const DISC_DRAG: f32 = 2.8; // Disc.prefab drag
const DISC_WALL_CAST_WU: f32 = 0.5; // Projectile.projectileColliderRadius = 0.5f wu
const CAST_CATCH_PRE_VS: bool = true;
const TRIGGER_PARRY_BLOCK: u32 = 3;
const INPUT_BUF_DASH_S: f32 = 0.25; // PlayerInput.inputBufferDashDelay
const INPUT_BUF_ATTACK_S: f32 = 0.35; // PlayerInput.inputBufferAttackDelay (attack and throw)
const DISC_TRIGGER_R_WU: f32 = 0.7125; // Disc.prefab CircleCollider2D.m_Radius
/// Box2D b2TimeOfImpact (3 - 0.25) * b2_linearSlop (b2_linearSlop = 0.005 wu) reduction applied to
/// circle-vs-circle CircleCast sum of radii: (0.5 + 0.7125) - 0.01375 = 1.19875 wu.
const DISC_CLASH_BOX2D_SLOP_WU: f32 = 2.75 * 0.005;
/// Projectile.cs:37,249 CircleCastNonAlloc(radius = 0.50 wu) vs Player/DamageCollider (0.9975 wu)
/// minus Box2D b2TimeOfImpact circle-vs-circle slop (2.75 * b2_linearSlop = 0.01375 wu) = 1.48375 wu.
const DISC_LETHAL_R_WU: f32 = DISC_WALL_CAST_WU + PLAYER_DAMAGE_R_WU - DISC_CLASH_BOX2D_SLOP_WU;
const DISC_SPAWN_DIST_WU: f32 = 0.75; // Player.discSpawnDistance = 0.75f wu
const DISC_THROW_SPEED_WU: f32 = 190.0; // Projectile.throwSpeed = 190f
const DISC_BASE_LIMIT_WU: f32 = 45.0; // Projectile.OnEnable speedLimit = 45f
const DISC_DROP_SPEED_WU: f32 = 10.0; // Disc.FixedUpdate Free->Dropped threshold
const DISC_DEFLECTED_DUR_S: f32 = 0.15; // Projectile.wasJustDeflectedDuration
const DEFLECT_PHYSICS_FRAMES: u8 = 10; // Actor.DeflectCollider physicsFrameDelay = 10
const MIN_DIST_FROM_OWNER_WU: f32 = 4.5; // Projectile.minDistanceFromOwner = 4.5f wu
const RELIFT_SPEED_WU: f32 = 22.5; // Disc.cs:638 relift threshold wu/s
const INTERACTIVE_DAMP_SPEED_WU: f32 = 15.0; // Projectile.cs:484 InteractiveObstacle speed threshold
const PWD_BOUNCE_KEEPS_HOMING: bool = true;
const PLAYER_DAMAGE_R_WU: f32 = 0.75 * 1.33; // Player/DamageCollider = 0.9975 wu
const PLAYER_PICKUP_R_WU: f32 = 1.10 * 1.33; // Player/PickupCollider = 1.4630 wu
const PLAYER_SHIELD_R_WU: f32 = 1.40 * 1.33; // Player/ShieldCollider = 1.8620 wu
const POWERUP_BOOK_R_WU: f32 = 0.666 * 1.75; // Powerup.prefab = 1.1655 wu
const PUSH_SPEED: f32 = 500.0; // Actor.pushSpeed

/// Raw PolygonCollider2D vertices from `Player.prefab` (`MeleeCollider` & `DisarmCollider`).
const RAW_MELEE_VERTS: [(f32, f32); 9] = [
    (-1.0281132, 0.65424764),
    (-0.5614553, 1.0644764),
    (0.02671758, 1.204608),
    (0.6079602, 1.0797237),
    (1.0266707, 0.70296764),
    (1.1867019, 0.19184022),
    (1.1008831, -0.08461853),
    (-1.1031315, -0.0864089),
    (-1.1599835, 0.15738079),
];
const OOB_DURATION_S: f32 = 3.0; // Player.outOfBoundsDuration (normal)
const OOB_SHRINKING_DURATION_S: f32 = 3.75; // Player.outOfBoundsDuration while boundary shrinks (Player.cs:1537)
const LEVEL_BOUNDARY_SHRINK_SPEED_WU: f32 = 7.0; // LevelManager.levelBoundaryShrinkSpeed (LevelManager.cs:49)
const LEVEL_BOUNDARY_SHRUNK_WIDTH_WU: f32 = 10.0; // LevelManager.levelBoundaryShrunkWidth (LevelManager.cs:53)
const FALL_AFFORDANCE_S: f32 = 0.33; // Actor.fallAffordance = 0.33f
const FALL_DURATION_WATER_S: f32 = 0.66; // Actor.fallDuration = 0.66f (water)
const FALL_DURATION_CLIFF_S: f32 = 0.74; // Actor.fallDuration = 0.74f (cliff)
const EXPLOSIVE_RESPAWN_S: f32 = 1.75; // Explosive disc respawn delay
const EXPLOSION_DURATION_S: f32 = 0.8; // Explosion.prefab explosionDuration
const EXPLOSION_LETHAL_S: f32 = 0.7; // explosionDuration - fadeDuration
const DASH_DIST_INVULN_WU: f32 = 9.45; // Actor.dashDistanceInvulnerable
const DASH_DIST_WU: f32 = 11.06; // Actor.dashDistance
const ATTACK_DIST_WU: f32 = 4.4; // Actor.attackDistance
const INSIDES_COLLIDER_R_WU: f32 = 0.1 * 1.33; // Player.prefab InsidesCollider r=0.1 * scale=1.33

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

const fn build_ray_dirs_inv() -> [(f32, f32, f32, f32); RAY_COUNT] {
    let dirs = build_ray_dirs();
    let mut out = [(0.0f32, 0.0f32, 0.0f32, 0.0f32); RAY_COUNT];
    let mut i = 0;
    while i < RAY_COUNT {
        let (dx, dy) = dirs[i];
        let inv_dx = if dx > 1e-8 || dx < -1e-8 { 1.0 / dx } else { 0.0 };
        let inv_dy = if dy > 1e-8 || dy < -1e-8 { 1.0 / dy } else { 0.0 };
        out[i] = (dx, dy, inv_dx, inv_dy);
        i += 1;
    }
    out
}

const RAY_DIRS_INV: [(f32, f32, f32, f32); RAY_COUNT] = build_ray_dirs_inv();

#[inline]
fn rotate_deg(x: f32, y: f32, deg: f32) -> (f32, f32) {
    let rad = deg.to_radians();
    let c = rad.cos();
    let s = rad.sin();
    (x * c - y * s, x * s + y * c)
}

/// Vector2.magnitude takes its square root in double precision: a 1e-27 stick still counts as input
/// (r177_LevelWheel t1710).
#[inline]
fn stick_magnitude(act: &ParsedAction) -> f32 {
    let (x, y) = (act.move_x as f64, act.move_y as f64);
    (x * x + y * y).sqrt() as f32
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

/// Every seat, as a bit set.
pub const ALL_SEATS: u8 = (1 << NUM_PLAYERS) - 1;

impl SimWorld {
    #[inline]
    pub fn world_scale(&self) -> f32 {
        self.constants.meta.player_diameter_world_units.max(1e-3)
    }

    #[inline]
    fn actor_speed_limit(&self) -> f32 {
        self.constants.movement.speed_limit_wu / self.world_scale() // exact 40.0 / 1.7556
    }

    #[inline]
    fn walk_force_armed(&self) -> f32 {
        self.constants.movement.walk_force_armed_wu / self.world_scale() // exact 200.0 / 1.7556
    }

    #[inline]
    fn walk_force_unarmed(&self) -> f32 {
        self.constants.movement.walk_force_unarmed_wu / self.world_scale() // exact 230.0 / 1.7556
    }

    #[inline]
    fn base_drag(&self) -> f32 {
        self.constants.movement.drag // exact 11.0
    }

    #[inline]
    fn disc_throw_force(&self) -> f32 {
        DISC_THROW_SPEED_WU / self.world_scale() // exact 190.0 / 1.7556 pd/s²
    }

    #[inline]
    fn disc_base_speed_limit(&self) -> f32 {
        DISC_BASE_LIMIT_WU / self.world_scale() // exact 45.0 / 1.7556 pd/s
    }

    /// Advance simulation by exactly one Unity fixed tick (`dt = 0.016666s`).
    pub fn step(&mut self, raw_actions: &[[f32; 5]; NUM_PLAYERS]) {
        self.events.clear();
        self.tick_stats = [[0; TICK_STATS_DIM]; NUM_PLAYERS];
        for p in &mut self.players {
            p.clear_tick_counters();
        }
        if self.done && !self.continue_after_done {
            return;
        }

        self.tick += 1;
        for (prev, b) in self.boom_prev.iter_mut().zip(self.boomerangs.iter()) {
            *prev = (b.id, b.vx, b.vy, b.active);
        }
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
            if !self.clamp_move {
                (actions[i].move_x, actions[i].move_y) = (raw_actions[i][0], raw_actions[i][1]);
            }
        }

        // Snapshot invulnerability and dashing before step 1 decrements timers / step 2 triggers
        // new actions: tick t-1's Box2D OnTriggerEnter2D callbacks ran before tick t's Update().
        let mut invuln_at_start = [false; NUM_PLAYERS];
        let mut dashing_at_start = [false; NUM_PLAYERS];
        let mut pre_update_pos = [(0.0f32, 0.0f32); NUM_PLAYERS];
        for i in 0..NUM_PLAYERS {
            invuln_at_start[i] = self.players[i].invuln_timer > 0.0;
            dashing_at_start[i] = self.players[i].dashing;
            pre_update_pos[i] = (self.players[i].x, self.players[i].y);
        }
        self.disc_col = [None; MAX_BOOMERANGS];
        self.disc_public_at_start = std::array::from_fn(|b| self.boomerangs[b].public_timer >= 1.0);

        // 1. Update-phase cooldowns, falling timer & disc respawns (Actor.Update / Player.Update)
        let update_dt = self.frame_dt();
        let use_interp = self.interp_factor < 1.0;
        let alpha = self.interp_factor.clamp(0.0, 1.0);
        self.step_public_discs(update_dt);
        // Explosion.Update -> RunTimers -> KillPlayersInRange (Explosion.cs:316-333): the blast
        // grows and hits in the Update phase, against where players stood after the previous
        // physics step (full-state recording: a player 9.78 wu away dies in the record whose
        // radius first covers that distance, not one step later). The curve runs on frame time.
        // It runs before the players' own Update timers: a shield pushback started by a blast is
        // already one frame old at its first physics step.
        // CellManager.Update first: a cell dropped by a blast in this frame is not aged by it.
        self.cells_update(update_dt);
        self.step_explosions(update_dt);
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            {
                let p = &mut self.players[i];
                p.gate_attacks = p.attacks_left > 0;
                p.gate_disarms = p.disarms_left > 0;
                p.gate_lunging = p.is_lunging;
                p.gate_stunned = p.stun_timer > 0.0;
                p.gate_manhole = p.in_manhole();
            }
            self.step_player_timers_and_respawns(i, update_dt);
            self.step_manhole_timers(i, update_dt);
        }
        self.step_falling_players(update_dt, use_interp, alpha);
        self.pw_update_phase(update_dt);

        // 1b. Player.IsDisarmed bookkeeping (sticky; see Player::disarmed)
        for i in 0..NUM_PLAYERS {
            if self.players[i].boomerangs_held > 0 && update_dt > 0.0 {
                self.players[i].disarmed = false;
            }
        }

        // Melee/Disarm colliders live in Box2D's contact pass from the previous physics step:
        // every trigger they overlap fires from the start-of-step collider states before this
        // tick's Update() (`step_player_input_actions`), so a player killed or disarmed at the
        // end of tick t-1 cannot fire a phantom ThrowDisc/Attack/Dash in tick t's Update(), and
        // a dash started in tick t's Update() does not retroactively dodge tick t-1's contact pass.
        // Even when a parry/shield/clash hit sets meleeTimer = 0f in the same pass
        // (Actor.cs:1861, 1898), every overlapping trigger from tick t-1 still fires.
        let mut swing_live = [(false, false); NUM_PLAYERS];
        for (i, sl) in swing_live.iter_mut().enumerate() {
            *sl = (self.is_player_slash_active(i), self.is_player_disarm_active(i));
            // A disc parried outside the callback phase (the swing's first physics step, booked by
            // step_boomerangs) zeroes meleeTimer, but Actor.Update only disables the collider next
            // frame: the same step's other contacts still fire (13_r15_LevelMaze(001934) t337-338:
            // parry on the attack's first tick, Switch (3) triggered by the same swing).
            if self.players[i].alive {
                sl.0 |= self.swing_kept_by_parry[i].0;
                sl.1 |= self.swing_kept_by_parry[i].1;
            }
        }
        self.swing_kept_by_parry = [(false, false); NUM_PLAYERS];

        // 1c. Trigger callbacks from the previous physics step land before this tick's Update()
        // and movement: active MeleeCollider / DisarmCollider checks (prop break, parry, shield
        // break, kill, disarm), followed by MeleeCollider-vs-MeleeCollider clashes
        // (Actor.cs:1895-1923, Player.cs:2289-2319), Box2D OnTriggerEnter2D(projectileCollider
        // 0.7125 wu, damageCollider 0.9975 wu) at tick t-1 positions (Actor.cs:1622-1666), and
        // melee Switch triggers (Switch.OnTriggerEnter2D). Running disc damage after melee
        // matches simultaneous kill ticks like Rooms r1 t796 while catching 1.48375..1.71 wu hits
        // across Throwing/Returning/Free that Projectile.CheckForCollisions's 0.50 wu CircleCast
        // misses.
        // Iterate in reverse slot order by default (Box2D LIFO m_contactList); when a recording
        // provides exact trigger callback order, replay that order.
        let trigger_order: [u8; NUM_PLAYERS] = self
            .debug_trigger_player_order
            .take()
            .unwrap_or([5, 4, 3, 2, 1, 0]);
        let parry_before_slash_mask = self.debug_parry_before_slash_mask;
        let slash_before_parry_mask = self.debug_slash_before_parry_mask;
        self.debug_parry_before_slash_mask = 0;
        self.debug_slash_before_parry_mask = 0;
        self.in_callback_phase = true;
        self.in_fixed_phase = false;
        let dead_before_callbacks = (0..NUM_PLAYERS).fold(0u8, |m, i| m | (u8::from(!self.players[i].alive) << i));
        self.update_floor_riders();
        self.step_trap_triggers();
        self.step_manhole_triggers();
        self.contact_pushes.clear();
        let shielded_at_start: [bool; NUM_PLAYERS] = std::array::from_fn(|i| self.players[i].has_powerup(PowerUpKind::Shield));
        // Switch enters run first by default: the clash's and the shield recoil's velocity reset
        // erase the switch bounce (3/3 Dec 17 clash cases, r11_LevelMaze t107; r11 t106 shield
        // break). The order is Box2D's contact order and differs per session: in the Dec 13 one the
        // clash ran first and Player.FlipSwitch then added its bounce to the clash recoil (3/3:
        // r10_LevelMaze(001832) t122 slot 3, r65_LevelMaze t148 slots 0 and 1). A recording with
        // `triggers` replays it per player through debug_switch_after_clash_mask.
        let switch_after_clash_mask = self.debug_switch_after_clash_mask;
        self.debug_switch_after_clash_mask = 0;
        if !self.arena.switches.is_empty() {
            self.step_switch_melee_triggers(&swing_live, !switch_after_clash_mask);
        }
        // Recorded order: these caught their disc before the sword that kills them in this same step (r144_LevelForest t158).
        let catch_before_death_mask = std::mem::take(&mut self.debug_catch_before_death_mask);
        if catch_before_death_mask != 0 {
            self.step_owner_catch_triggers(update_dt, catch_before_death_mask);
        }
        for &i_u8 in &trigger_order {
            let i = i_u8 as usize;
            if i >= NUM_PLAYERS || !self.players[i].alive {
                continue;
            }
            self.step_player_slash_active(
                i,
                swing_live[i].0,
                swing_live[i].1,
                &swing_live,
                &invuln_at_start,
                update_dt,
                (parry_before_slash_mask & (1u8 << i)) != 0,
                (slash_before_parry_mask & (1u8 << i)) != 0,
            );
        }
        self.debug_parry_before_dmg_mask = 0;
        self.debug_catch_before_parry_mask = 0;
        self.debug_charge_before_parry_mask = 0;
        self.step_melee_clashes(&swing_live, update_dt);
        self.settle_contact_pushes();
        if switch_after_clash_mask != 0 && !self.arena.switches.is_empty() {
            self.step_switch_melee_triggers(&swing_live, switch_after_clash_mask);
        }
        self.step_disc_damage_triggers(&swing_live, &invuln_at_start, &dashing_at_start, &shielded_at_start, &pre_update_pos);
        self.decoys_callbacks(&swing_live);
        self.step_owner_catch_triggers(update_dt, u8::MAX);
        if !self.arena.teleportals.is_empty() {
            self.step_portal_triggers();
        }
        self.in_callback_phase = false;
        self.in_fixed_phase = true;
        if self.update_dt != 0.0 {
            self.free_orphan_discs(dead_before_callbacks); // a death in the callbacks comes before this frame's Update
        }

        // Snapshot Update-phase InterpolatedTransform positions (InterpolatedTransform.cs:87)
        // before step 2 action triggers (Attack/Dash call RotateSnapTo -> ForgetPreviousTransforms).
        let mut oob_check_pos = [(0.0f32, 0.0f32); NUM_PLAYERS];
        for i in 0..NUM_PLAYERS {
            let p = &self.players[i];
            oob_check_pos[i] = if use_interp {
                (p.prev_x + (p.x - p.prev_x) * alpha, p.prev_y + (p.y - p.prev_y) * alpha)
            } else {
                (p.x, p.y)
            };
        }

        let mut pre_update_facing = [0.0f32; NUM_PLAYERS];
        for i in 0..NUM_PLAYERS {
            pre_update_facing[i] = self.players[i].facing;
        }

        // 2. PlayerInput.Update action triggers (Attack -> Throw/Aim/Retrieve -> Dash)
        // Newly spawned discs run their first Disc.FixedUpdate() on this same tick (step 3),
        // matching Unity Update() -> FixedUpdate() (`spawn_phase="Update", fixed_steps=1` in
        // 100% of controlled and AI throws). `spawned_this_tick` still suppresses pre-existing
        // Box2D tick-start trigger overlaps until the next physics step.
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                self.input_buf_clear(i);
                continue;
            }
            let act_u = self.pw_update_act(i, actions[i]);
            self.step_player_input_actions(i, act_u, dt, update_dt);
            self.pwd_update_late(i, update_dt);
            let busy = actions[i].throw_hold || actions[i].slash;
            self.step_disguise(i, busy, update_dt);
        }
        self.decoys_update(update_dt);
        // Position entering this FixedUpdate (either pos_{t-1} or ForgetPreviousTransforms snap).
        let mut post_update_pos = [(0.0f32, 0.0f32); NUM_PLAYERS];
        let mut post_update_facing = [0.0f32; NUM_PLAYERS];
        for i in 0..NUM_PLAYERS {
            post_update_pos[i] = (self.players[i].x, self.players[i].y);
            post_update_facing[i] = self.players[i].facing;
        }

        // Advance melee/disarm phase timers AFTER step 2 so swings started in Update() reach
        // slash_phase_timer == update_dt >= windup_s for the next tick's Box2D contact pass.
        // Actor.CooldownAttack counts meleeTimer down by Time.deltaTime * timeScaler. IsAttacking ends in
        // the first Update that finds it already at 0, so the MeleeCollider lives through the tick that
        // gets it there (BambooGrove r156 t237); Player.CooldownAttack ends IsDisarming right in that tick.
        if update_dt > 0.0 {
            for i in 0..NUM_PLAYERS {
                // Player.RunKillerTimer (Player.cs:3700-3712), called from Actor.Update (Actor.cs:1971)
                let p = &mut self.players[i];
                if p.killer as usize != i {
                    if p.killer_timer > 0.0 {
                        p.killer_timer -= update_dt * p.time_scaler;
                    } else {
                        p.killer = i as u8;
                        p.killer_timer = 0.0;
                    }
                }
            }
            for i in 0..NUM_PLAYERS {
                if !self.players[i].alive {
                    continue;
                }
                if self.players[i].slashing || self.players[i].is_disarming {
                    let was_over = self.players[i].slash_phase_timer >= self.constants.slash.active_s;
                    self.players[i].slash_phase_timer += update_dt * self.players[i].time_scaler;
                    let over = self.players[i].slash_phase_timer >= self.constants.slash.active_s;
                    if if self.players[i].is_disarming { over } else { was_over } {
                        self.players[i].slashing = false;
                        self.players[i].is_disarming = false;
                        self.players[i].slash_phase_timer = 0.0;
                    }
                }
            }
        }

        // 2a. Sudden-death boundary (LevelManager.Update), then Player.CheckIfPlayerIsInBounds. Both run in
        // Update, so a player who dies out of bounds stops pulling its disc in this very step (Onsen r132 t777).
        self.step_sudden_death(dt);
        self.step_out_of_bounds(use_interp, &oob_check_pos);

        // 2b. Level.Update / FallingFloor.Update (order 0, after the players' Update), then
        // MovingFloor.FixedUpdate (-13), which carries its riders before discs and players run.
        self.step_falling_floors(update_dt);
        self.step_trap_floors(update_dt);
        self.step_turntables(update_dt);
        if update_dt > 0.0 {
            self.crush();
        }
        for (i, p) in self.players.iter_mut().enumerate() {
            p.prev_ride = post_update_pos[i];
        }
        self.step_paths(dt);
        self.step_moving_floors(dt);

        // 3. Disc.FixedUpdate (-10) BEFORE Player.FixedUpdate (-2) matching Unity Script Execution Order!
        self.step_boomerangs(dt, &pre_update_pos, &pre_update_facing);

        // 3b. MovingObstacle.FixedUpdate runs BEFORE Player.FixedUpdate: on a wall's first Moving
        // tick the real player pressed against it is already carried by its velocity
        // (r10_LevelMaze t143). Also switch cooldowns and teleportal re-enable.
        self.step_dynamic_geometry(dt, update_dt);

        // 4. Player.FixedUpdate -> Actor.FixedUpdate (Hazards, WetFloor, Pushback, ApplyForces, MoveActor)
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            let act_f = self.pw_fixed_act(i, actions[i]);
            self.step_player_fixed_update(i, act_f, dt);
        }
        self.decoys_fixed(dt);
        self.step_rotators(dt, true);
        self.sync_floors();


        // 6. Explosions advance in the Update phase (see above).

        // 6b. CellManager fire grid & Actor burn countdown (CellManager.cs, Actor.cs:740-788, 2025-2056)
        self.step_fire(dt, &post_update_pos);

        // 7. Power-up books: spawned and picked up in `pw_update_phase` (powerups.rs)

        // Save previous FixedUpdate positions for next tick's InterpolatedTransform replay and
        // reset per-step replay timing overrides to deterministic defaults.
        for i in 0..NUM_PLAYERS {
            let (px, py) = self.players[i].teleport_forget.take().unwrap_or(post_update_pos[i]);
            if (px, py) != post_update_pos[i] {
                self.players[i].prev_ride = (px, py);
            }
            self.players[i].prev_x = px;
            self.players[i].prev_y = py;
            self.players[i].prev_facing = post_update_facing[i];
            self.players[i].snap_raw = false;
        }
        self.interp_factor = 1.0;
        self.update_dt = -1.0;
        self.update_dt_estimated = false;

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

    /// Actor.CooldownStun counts stunTimer up and clears IsStunned on the first Update that
    /// starts with stunTimer >= duration, one Update after reaching it. stun_timer holds the
    /// remaining time (duration - stunTimer) with stun_over marking the reached state. The sum is kept the
    /// way the game keeps it: twelve 1/60 s frames make exactly 0.2 (Spin r118 t233), counting down doesn't.
    /// Recordings with a guessed frame time keep the plain countdown.
    fn cooldown_stun(p: &mut crate::state::Player, step: f32, legacy_dt: bool) {
        if p.stun_over {
            p.stun_timer = 0.0;
            p.stun_over = false;
            return;
        }
        if legacy_dt {
            // No per-tick Update timing: the countdown that the older recordings were fitted to.
            p.stun_timer = (p.stun_timer - step).max(0.0);
            return;
        }
        p.stun_elapsed += step;
        p.stun_timer = (p.stun_total - p.stun_elapsed).max(1e-7);
        p.stun_over = p.stun_elapsed >= p.stun_total;
    }

    fn step_player_timers_and_respawns(&mut self, idx: usize, dt: f32) {
        let legacy_dt = self.update_dt_estimated;
        let invuln_sync = std::mem::take(&mut self.debug_invuln_sync[idx]);
        let p = &mut self.players[idx];
        let ts = p.time_scaler;
        if dt > 0.0 {
            // Actor.CooldownAttack (Actor.cs:2416-2454) — exact Unity if/else tick transition
            if p.slash_cd > 0.0 {
                p.slash_cd -= dt * ts;
            } else {
                p.slash_cd = 0.0;
                p.is_cooling_attack = false;
                p.attacks_left = p.boomerangs_held;
                p.disarms_left = if p.boomerangs_held == 0 { 1 } else { 0 };
            }
            if p.lunge_lock_timer > 0.0 {
                p.lunge_lock_timer -= dt * ts;
                p.can_walk = false;
                p.can_rotate = false;
            } else {
                p.lunge_lock_timer = 0.0;
                if p.is_lunging {
                    p.can_walk = true;
                    p.can_rotate = true;
                }
                p.is_lunging = false;
            }
            // Actor.CooldownStun
            // Actor.CooldownStun (Actor.cs:2073-2083)
            if p.stun_timer > 0.0 {
                Self::cooldown_stun(p, dt * ts, legacy_dt);
            }
            if p.is_falling {
                p.invuln_timer = 0.0; // Player.cs:3142
            }
            if p.invuln_timer > 0.0 {
                p.invuln_timer = (p.invuln_timer - dt).max(0.0);
                // Player.TemporaryInvulnerability counts Time.unscaledDeltaTime, and 0.85 s is 51
                // frames to within float noise (51 / 60 = 0.85): which frame ends it is not
                // derivable from the Update dt. A recording's own flag decides when given.
                match invuln_sync {
                    1 => p.invuln_timer = 0.0,
                    -1 => p.invuln_timer = p.invuln_timer.max(1e-6),
                    _ => {}
                }
                if p.invuln_timer == 0.0 {
                    // Actor.TemporaryInvulnerability: justBecomeVulernable = true (latched bool,
                    // cleared only inside Actor.OnDamageColliderStay).
                    p.just_vulnerable = 1;
                }
            }
        }
        // Decrement per-collider deflect timers (Actor.AllowCollisionAfterDelay: 10 physics frames)
        for t in &mut p.deflected_disc_timers {
            if *t > 0 {
                *t -= 1;
            }
        }
        for t in &mut p.deflected_player_timers {
            if *t > 0 {
                *t -= 1;
            }
        }
        if dt > 0.0 {
            let caff = p.has_powerup(PowerUpKind::Caffeinated);
            for slot in &mut p.disc_respawn_timers {
                if *slot > 0.0 {
                    *slot = (*slot - dt).max(0.0);
                    if *slot <= 0.0 {
                        p.pending_discs = p.pending_discs.saturating_sub(1);
                        if p.boomerangs_held < p.max_boomerangs {
                            p.is_cooling_attack = true;
                            p.slash_cd = if caff || p.boomerangs_held > 0 { 0.05 } else { 0.10 };
                            p.boomerangs_held += 1;
                        }
                    }
                }
            }
        }
    }

    /// Actor.StartPushback (Actor.cs:1451-1474). `dir_x, dir_y` are in Unity world units (`wu`).
    pub fn start_pushback(&mut self, idx: usize, dir_x: f32, dir_y: f32, duration: f32, stun: f32) {
        let d = self.world_scale();
        let dt = self.dt;
        let frame = self.frame_dt();
        let p = &mut self.players[idx];
        // `actorState == Alive`: one who is falling takes no push (Spin r120 t165)
        if !p.alive || p.is_falling {
            return;
        }
        // velocity += VectorExt.AddForce(direction * 2.5f * timeScaler) * slideFactor
        let mult = 2.5 * p.time_scaler * dt * p.slide_factor / d;
        p.vx += dir_x * mult;
        p.vy += dir_y * mult;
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
            p.stunned_dir_x = -dir_x;
            p.stunned_dir_y = -dir_y;
            p.stun_timer = stun;
            p.stun_over = false;
            (p.stun_elapsed, p.stun_total) = (0.0, stun);
            // A stun from a Box2D callback (phase 1c) starts before this tick's Update, whose
            // CooldownStun the sim already ran: apply it now (melee clash, disarm, trigger catch).
            if self.in_callback_phase && !self.update_dt_estimated {
                Self::cooldown_stun(p, frame * p.time_scaler, false);
            }
        }
    }

    /// IsStunned as a push sees it. A physics callback runs before this frame's CooldownStun, which the sim
    /// has already stepped: a stun ending this very tick still counts (r147_LevelRing t177).
    fn stunned_for_push(&self, idx: usize) -> bool {
        self.players[idx].stun_timer > 0.0 || (self.in_callback_phase && self.players[idx].gate_stunned)
    }

    /// Time.deltaTime summed over this step's Update frames. A free-running sim has one 60 fps frame per step:
    /// 1/60 s, a hair more than the 0.016666 s fixed step, so 0.1 s takes 6 frames and a 0.2 s swing 12
    /// (2,816 of 3,380 recorded swings), not 7 and 13. The extra 1e-5 keeps f32 sums on that side.
    pub(crate) fn frame_dt(&self) -> f32 {
        if self.update_dt >= 0.0 { self.update_dt } else { self.dt * 1.00005 }
    }

    /// Actor.CalculatePushback (Actor.cs:738, 1476-1488), applied as `velocity += AddForce(pushback) * slideFactor`.
    fn apply_pushback(&mut self, idx: usize, dt: f32) {
        let p = &mut self.players[idx];
        if p.push_timer > 0.0 && !p.is_falling && p.push_duration > 0.0 {
            let t = p.push_timer / p.push_duration;
            let f = p.push_strength * t * dt * dt * p.slide_factor;
            p.vx += p.push_dir_x * f;
            p.vy += p.push_dir_y * f;
            p.push_timer -= dt * p.time_scaler;
        } else {
            p.push_timer = 0.0;
            p.push_strength = 0.0;
        }
    }

    #[inline]
    fn apply_update_interp_forget(&mut self, idx: usize) {
        if self.players[idx].snap_raw {
            // the rider's own step is kept, but the floor under it is still drawn part of its move back
            // (r118_LevelSpin t361: the disc leaves 0.015 wu off the fixed-step pose)
            let p = &mut self.players[idx];
            (p.prev_x, p.prev_y) = (p.x - (p.prev_ride.0 - p.prev_x), p.y - (p.prev_ride.1 - p.prev_y));
            p.prev_ride = (p.x, p.y);
            return;
        }
        if self.interp_factor < 1.0 {
            let a = self.interp_factor.clamp(0.0, 1.0);
            let p = &mut self.players[idx];
            // the rendered pose is unchanged by this: the floor's own move stays interpolated
            let floor_step = (p.prev_ride.0 - p.prev_x, p.prev_ride.1 - p.prev_y);
            p.x = p.prev_ride.0 + (p.x - p.prev_ride.0) * a;
            p.y = p.prev_ride.1 + (p.y - p.prev_ride.1) * a;
            p.prev_ride = (p.x, p.y);
            p.prev_x = p.x - floor_step.0;
            p.prev_y = p.y - floor_step.1;
        }
    }

    #[inline]
    pub(crate) fn rotate_snap_to(&mut self, idx: usize, dx: f32, dy: f32) {
        // Actor.RotateSnapTo(direction): a zero direction still sets lastRotation/lastInputMove to
        // zero and the rotation to Atan2(0,0) - 90 = -90 deg, i.e. facing the world's +x (real
        // r11_LevelMaze t237: a bot's slash with a ~1e-9 stick, normalized to zero, snapped to rot 270).
        let len = (dx * dx + dy * dy).sqrt();
        let (ux, uy) = if len <= 1e-7 { (0.0, 0.0) } else { (dx / len, dy / len) };
        let (fx, fy) = if len <= 1e-7 { self.from_unity(1.0, 0.0) } else { (ux, uy) };
        let p = &mut self.players[idx];
        p.last_rot_x = ux;
        p.last_rot_y = uy;
        p.last_input_x = ux;
        p.last_input_y = uy;
        p.facing = fy.atan2(fx);
        p.prev_facing = p.facing; // RotateSnapTo -> ForgetPreviousTransforms
    }

    /// Actor.StopAiming + Player.StopAiming (Actor.cs:2548-2563, Player.cs:1850-1875).
    fn stop_aiming(&mut self, idx: usize, move_mag: f32, throw_held: bool) {
        let p = &mut self.players[idx];
        if p.is_aiming && move_mag > 0.0 {
            p.aim_move_lag = 1.0;
        }
        p.is_aiming = false;
        p.charging = false;
        p.charge_timer = 0.0;
        p.clear_aim_queue();
        if throw_held {
            p.input_throw_blocked = true;
        }
        if p.retrieve_charge > 0.0 {
            p.retrieve_charge = 0.0;
        }
    }

    /// Actor.StopDash (Actor.cs:2225-2247).
    /// Note: Unity StopDash only sets the animator bool `IsDashing=false` and `dashTimer = dashDuration`;
    /// it does NOT clear `Actor.IsDashing` directly — `CalculateDash()` clears `IsDashing` when
    /// `dashTimer >= dashDuration` (same tick when called from `Attack()` before `FixedUpdate`, or
    /// next tick when called from `StopDashOnHazards()` after `CalculateDash()`).
    fn stop_dash(&mut self, idx: usize, recharge_dash: bool, reduce_velocity: bool) {
        let speed_limit = self.actor_speed_limit();
        let p = &mut self.players[idx];
        if p.dash_timer < p.dash_total_duration {
            p.dash_cd -= p.dash_total_duration - p.dash_timer;
            p.dash_timer = p.dash_total_duration;
        }
        if reduce_velocity {
            let mut vx = p.vx;
            let mut vy = p.vy;
            clamp_magnitude(&mut vx, &mut vy, speed_limit * 0.5);
            p.vx = -0.5 * vx;
            p.vy = -0.5 * vy;
        }
        if recharge_dash {
            p.dash_cd = 0.0;
            if !p.is_lunging {
                p.can_walk = true;
                p.can_rotate = true;
                p.can_dash = true;
            }
        }
    }

    /// Actor.ReverseDash (Actor.cs:2257-2268, triggered by InsidesCollider on OOB walls).
    fn reverse_dash(&mut self, idx: usize) {
        let speed_limit = self.actor_speed_limit();
        let dt = self.dt;
        let (nx, ny) = (-self.players[idx].dash_dir_x, -self.players[idx].dash_dir_y);
        {
            let p = &mut self.players[idx];
            p.dash_dir_x = nx;
            p.dash_dir_y = ny;
            p.dashing = true;
            p.vx = speed_limit * 1.5 * nx * p.time_scaler;
            p.vy = speed_limit * 1.5 * ny * p.time_scaler;
            let dm = (1.0 - p.drag * dt).clamp(0.0, 1.0);
            p.vs_x = p.vx * dm;
            p.vs_y = p.vy * dm;
            if p.dash_timer > p.dash_total_duration * 0.5 {
                p.dash_timer = p.dash_total_duration * 0.5;
            }
        }
        self.rotate_snap_to(idx, nx, ny);
    }

    /// Actor.StopLunge (Actor.cs:2471-2482).
    pub(crate) fn stop_lunge(&mut self, idx: usize, reduce_velocity: bool) {
        let speed_limit = self.actor_speed_limit();
        let p = &mut self.players[idx];
        if p.lunge_timer > 0.0 {
            p.lunge_timer = 0.0;
            if reduce_velocity {
                let cap = speed_limit * p.time_scaler;
                clamp_magnitude(&mut p.vx, &mut p.vy, cap);
                p.vx *= 0.5 * 0.3;
                p.vy *= 0.5 * 0.3;
            }
        }
    }

    /// Mirrors `PlayerInput.Update()`: Attack -> ThrowDisc/StopAiming/Aim/Retrieve -> Dash.
    /// PlayerInput.Update (PlayerInput.cs:86-247): this frame's presses, then the failed-input
    /// buffer. A press whose Attack() / ThrowDisc() / Dash() returned false is stored with the
    /// Update-clock time (TimeKeeper.CurrentTime); any success clears the buffer. On a frame with
    /// no new dash or attack press and the actor Alive (not Falling), the entries are retried
    /// oldest first: dash for 0.25 s, attack and throw for 0.35 s (`TimeSince > delay` expires),
    /// and the first success clears the buffer. A failed throw is only stored, and only retried,
    /// while the player has no thrown disc out (thrownDiscs.Count == 0).
    fn step_player_input_actions(
        &mut self,
        idx: usize,
        act: ParsedAction,
        dt: f32,
        update_dt: f32,
    ) {
        self.players[idx].callback_swing = false;
        if self.players[idx].late_attack && act.slash {
            // Parity: a recorded attack that fired from the input buffer, after this frame's Aim()
            let first = ParsedAction { slash: false, ..act };
            self.step_player_input_actions_inner(idx, first, dt, update_dt, false);
            if stick_magnitude(&act) > 0.99 {
                // the recorded lunge direction: a bot that attacks from a callback snapped to it first
                let p = &mut self.players[idx];
                (p.last_input_x, p.last_input_y) = (act.move_x, act.move_y);
                (p.last_rot_x, p.last_rot_y) = (act.move_x, act.move_y);
            }
            let retry = ParsedAction { dash: false, ..act };
            self.step_player_input_actions_inner(idx, retry, dt, update_dt, true);
            self.players[idx].late_attack = false;
            self.players[idx].press_accepted = false;
            self.players[idx].callback_swing = true;
            return;
        }
        self.players[idx].late_attack = false;
        if !self.input_buffer {
            self.players[idx].input_buf_len = 0;
            self.players[idx].input_buf_pos = 0;
            self.step_player_input_actions_inner(idx, act, dt, update_dt, false);
            self.players[idx].press_accepted = false;
            return;
        }
        // Entries age on the Update clock (timeCounter += Time.deltaTime, TimeKeeper.cs:50).
        let n = self.players[idx].input_buf_len as usize;
        for k in 0..n {
            self.players[idx].input_buf_age[k] += update_dt.max(0.0);
        }
        let (attack_ok, dash_ok, throw_try) =
            self.step_player_input_actions_inner(idx, act, dt, update_dt, false);
        self.players[idx].press_accepted = false;
        // PlayerInput.cs:106-175, in the game's order: attack, throw, dash.
        if act.slash && !self.merged_dash_slash {
            if attack_ok {
                self.input_buf_clear(idx);
            } else {
                self.input_buf_add(idx, 2);
            }
        }
        match throw_try {
            Some(true) => self.input_buf_clear(idx),
            Some(false) => {
                if !self.has_thrown_discs(idx) {
                    self.input_buf_add(idx, 3);
                }
            }
            None => {}
        }
        if act.dash {
            if dash_ok {
                self.input_buf_clear(idx);
            } else {
                self.input_buf_add(idx, 1);
            }
        }
        // PlayerInput.cs:216-247 (inputThrow was reset at :199, so only dash / attack block it).
        if std::mem::take(&mut self.players[idx].refused_press)
            || act.dash
            || (act.slash && !self.merged_dash_slash)
            || !self.players[idx].alive
            || self.players[idx].is_falling
            // a physics step without a frame before it runs no PlayerInput.Update (r68_LevelMaze t136)
            || !(self.update_dt_estimated || update_dt > 0.0)
        {
            return;
        }
        let n = self.players[idx].input_buf_len as usize;
        for i in 0..n {
            // CircularBuffer indexer: (_position - Count + index) % Capacity.
            let pos = self.players[idx].input_buf_pos as usize;
            let slot = (pos - n + i) % INPUT_BUF_CAP;
            let kind = self.players[idx].input_buf_kind[slot];
            let age = self.players[idx].input_buf_age[slot];
            let fired = match kind {
                1 if age <= INPUT_BUF_DASH_S => {
                    let a = ParsedAction { dash: true, slash: false, ..act };
                    self.step_player_input_actions_inner(idx, a, dt, update_dt, true).1
                }
                2 if age <= INPUT_BUF_ATTACK_S && !self.merged_dash_slash => {
                    let a = ParsedAction { dash: false, slash: true, ..act };
                    self.step_player_input_actions_inner(idx, a, dt, update_dt, true).0
                }
                3 if age <= INPUT_BUF_ATTACK_S
                    && !self.players[idx].input_throw_blocked
                    && !self.has_thrown_discs(idx)
                    && self.can_throw_disc(idx) =>
                {
                    self.throw_boomerang(idx);
                    true
                }
                _ => false,
            };
            if fired {
                self.input_buf_clear(idx);
                return;
            }
        }
    }

    #[inline]
    fn input_buf_clear(&mut self, idx: usize) {
        self.players[idx].input_buf_len = 0;
        self.players[idx].input_buf_pos = 0;
    }

    /// CircularBuffer.Add: overwrite the oldest entry once full.
    #[inline]
    fn input_buf_add(&mut self, idx: usize, kind: u8) {
        let p = &mut self.players[idx];
        let slot = p.input_buf_pos as usize % INPUT_BUF_CAP;
        p.input_buf_kind[slot] = kind;
        p.input_buf_age[slot] = 0.0;
        p.input_buf_pos = p.input_buf_pos.wrapping_add(1);
        if (p.input_buf_len as usize) < INPUT_BUF_CAP {
            p.input_buf_len += 1;
        }
    }

    /// Player.thrownDiscs.Count > 0: an owned disc that is out and not yet public
    /// (Disc.cs:254 add; :629, :1228, :1363 remove on pickup / after 1 s ownerless).
    fn has_thrown_discs(&self, idx: usize) -> bool {
        self.boomerangs.iter().any(|b| {
            b.active
                && b.owner_id == idx as u8
                && b.state != BoomerangState::Inactive
                && b.public_timer < 1.0
        })
    }

    /// Player.ThrowDisc's success test (Player.cs:1650).
    #[inline]
    fn can_throw_disc(&self, idx: usize) -> bool {
        let p = &self.players[idx];
        !p.is_falling
            && p.boomerangs_held > 0
            && p.attacks_left > 0
            && !p.is_held()
            && p.retrieve_charge == 0.0
            && !p.pw.ice.frozen
            && p.gate_attacks
            && !p.gate_stunned
            && !p.gate_manhole
    }

    /// One pass over this frame's presses. Returns (attack succeeded, dash succeeded, throw
    /// release attempted -> succeeded). With `replay` only the attack and dash triggers run.
    fn step_player_input_actions_inner(
        &mut self,
        idx: usize,
        act: ParsedAction,
        dt: f32,
        update_dt: f32,
        replay: bool,
    ) -> (bool, bool, Option<bool>) {
        let mut attack_ok = false;
        let mut throw_try: Option<bool> = None;
        // Frozen: attack presses chip at the ice (powerups_disc.rs)
        let (act, chipped) = self.pwd_frozen_input(idx, act);
        attack_ok |= chipped;
        let gated = self.press_gate || (replay && !self.players[idx].late_attack);
        let d = self.world_scale();
        let speed_limit = self.actor_speed_limit();
        let caffeinated = self.players[idx].has_powerup(PowerUpKind::Caffeinated);
        let dash_through = self.players[idx].has_powerup(PowerUpKind::DashThroughWalls);

        // Parity/debug: the game's AI calls RotateSnapTo(target) before every throw attempt, even
        // one that throws nothing (no disc in hand): it rotates and resets the interpolated
        // transform (ForgetPreviousTransforms), costing the player part of a step (r5_LevelMaze t223).
        // PlayerAI runs before PlayerInput (-8, -3), so a press in the same frame sees the new
        // direction (r140_LevelForest t369).
        if let Some((sx, sy)) = self.players[idx].snap_aim.take() {
            let sl = (sx * sx + sy * sy).sqrt();
            self.apply_update_interp_forget(idx);
            if sl > 1e-6 {
                self.players[idx].last_input_x = sx / sl;
                self.players[idx].last_input_y = sy / sl;
                self.players[idx].last_rot_x = sx / sl;
                self.players[idx].last_rot_y = sy / sl;
                self.players[idx].facing = sy.atan2(sx);
            }
            let turn = match self.players[idx].floor {
                Some(f) if self.players[idx].snap_raw => self.floors[f as usize].turn,
                _ => 0.0,
            };
            self.players[idx].prev_facing = self.players[idx].facing - turn;
        }

        // 1. Melee Attack / Unarmed Disarm (Actor.Attack:2565, Player.Attack:2058)
        // Ignored in merged 2-button mode (`merged_dash_slash == true`), where Dash activates slash when armed.
        if !self.merged_dash_slash
            && act.slash
            && !self.players[idx].is_falling
            && !self.players[idx].is_held()
            && !(gated && (self.players[idx].gate_stunned || self.players[idx].gate_manhole))
            && !self.players[idx].is_aiming
            && ((self.players[idx].attacks_left > 0 && (!gated || self.players[idx].gate_attacks))
                || (self.players[idx].boomerangs_held == 0
                    && self.players[idx].disarms_left > 0
                    && (!gated || self.players[idx].gate_disarms)))
        {
            let blocked_in_wall = dash_through
                && self.overlaps_any_solid_or_prop(
                    self.players[idx].x,
                    self.players[idx].y,
                    0.3 / d,
                );
            if !blocked_in_wall {
                attack_ok = true;
                let has_weapon = self.players[idx].boomerangs_held > 0;
                if self.players[idx].dashing {
                    self.stop_dash(idx, false, false);
                }
                if has_weapon {
                    self.players[idx].retrieve_charge = 0.0;
                }

                // Actor.cs:2588: lungeDirection = canWalk ? lastInputMove.normalized : lastRotation.normalized
                let (raw_lx, raw_ly) = if self.players[idx].can_walk {
                    (self.players[idx].last_input_x, self.players[idx].last_input_y)
                } else {
                    (self.players[idx].last_rot_x, self.players[idx].last_rot_y)
                };
                let llen = (raw_lx * raw_lx + raw_ly * raw_ly).sqrt();
                // Unity Vector2.normalized returns zero below magnitude 1e-5: no lunge push, and the
                // snap below turns the player to +x (Atan2(0,0)).
                let (lx, ly) = if llen > 1e-5 { (raw_lx / llen, raw_ly / llen) } else { (0.0, 0.0) };

                self.apply_update_interp_forget(idx);
                self.rotate_snap_to(idx, lx, ly);
                let stop_on_haz = !self.is_lunge_safe(idx, lx, ly);

                // Player.cs:2115-2120 (MoveFaster 0.66x slash CD) is unreachable dead code in Unity
                // after early `return true;` at lines 2103 & 2113 -> real cooldown is always cooldown_s!
                let slash_cd_dur = self.constants.slash.cooldown_s;
                let lunge_cd_dur = if has_weapon {
                    self.constants.slash.active_s + self.constants.slash.recovery_s
                } else {
                    self.constants.slash.disarm_lunge_cooldown_s
                };
                let total_dur = self.constants.slash.windup_s
                    + self.constants.slash.active_s
                    + self.constants.slash.recovery_s;

                let p = &mut self.players[idx];
                // Player.Update() calls Attack() before Actor.Update() runs CooldownAttack(), so
                // attackCooldownTimer and lungeCooldownTimer already decrement by 1 Update frame
                // on the swing-start tick (r3_LevelRooms t192: atk_cd=0.6433, ll=0.4083, mt=0.1833).
                let upd_scaled = update_dt * p.time_scaler;
                p.is_cooling_attack = true;
                p.slash_cd = (slash_cd_dur - upd_scaled).max(0.0);
                p.slash_phase_timer = 0.0;
                p.slash_total_duration = total_dur;
                p.is_lunging = true;
                p.lunge_lock_timer = lunge_cd_dur - upd_scaled;
                p.can_walk = false;
                p.can_rotate = false;
                p.lunge_timer = LUNGE_DURATION;
                p.lunge_dir_x = lx;
                p.lunge_dir_y = ly;
                p.stop_lunge_on_hazards = stop_on_haz;
                // A second swing while the first is still out (two discs in hand) finds the MeleeCollider already
                // on, so nothing it touches enters it again (Turnstile r15 t1065).
                if !(has_weapon && p.slashing && !p.is_disarming) {
                    p.slash_hit_players_mask = 0;
                    p.slash_touch_mask = 0;
                    p.slash_shield_mask = 0;
                    p.slash_prop_mask = 0;
                    p.slash_disc_touch_mask = 0;
                    p.slash_interactive_mask = 0;
                    p.slash_parried_boomerangs_mask = 0;
                    p.slash_switch_mask = 0;
                }
                // Instant lunge velocity impulse (Actor.cs:2591)
                p.vx += speed_limit * 0.66 * lx * p.time_scaler * p.slide_factor;
                p.vy += speed_limit * 0.66 * ly * p.time_scaler * p.slide_factor;
                let dm = (1.0 - p.drag * dt).clamp(0.0, 1.0);
                p.vs_x = p.vx * dm;
                p.vs_y = p.vy * dm;

                if has_weapon {
                    p.slashing = true;
                    p.is_disarming = false;
                    p.attacks_left = p.attacks_left.saturating_sub(1);
                    p.disarms_left = 0;
                    let px = p.x;
                    let py = p.y;
                    self.tick_stats[idx][STAT_SLASHES] += 1;
                    self.events.push(SimEvent {
                        event_type: "slash",
                        tick: self.tick,
                        killer_id: Some(idx as u8),
                        victim_id: None,
                        cause: None,
                        x: px,
                        y: py,
                    });
                } else {
                    p.slashing = false;
                    p.is_disarming = true;
                    p.disarms_left = p.disarms_left.saturating_sub(1);
                    p.attacks_left = 0;
                }
            }
        }

        if !replay {
            throw_try = self.step_throw_and_aim(idx, &act, update_dt, caffeinated);
        }

        // 2. Dash Trigger (Actor.Dash:2119-2169, Player.Dash:1375-1425)
        let mut dashed_this_tick = false;
        // a game bot that calls Player.Teleport itself makes no decoy
        let self_called = self.players[idx].pw.ice.force_teleport;
        // Player.Dash: Teleport() comes first (TeleportDisc); Actor.Dash: a frozen actor chips instead.
        if act.dash
            && (self.players[idx].pw.ice.force_teleport || !(gated && (self.players[idx].gate_stunned || self.players[idx].gate_manhole || self.players[idx].gate_lunging)))
            && self.pwd_try_teleport(idx)
        {
            if !self_called {
                self.decoy_try_create(idx);
            }
            return (attack_ok, true, throw_try);
        }
        if act.dash && self.pwd_is_frozen(idx) {
            if !(self.players[idx].is_falling && self.players[idx].fall_timer > FALL_AFFORDANCE_S) {
                self.pwd_chip(idx);
            }
            return (attack_ok, false, throw_try);
        }
        if act.dash {
            let can_save_fall = if self.players[idx].is_falling {
                // PlayerInput runs before Actor.Update adds this frame to fallTimer (r8_LevelDrift t323)
                self.players[idx].fall_timer - self.players[idx].fall_step <= FALL_AFFORDANCE_S && self.players[idx].falls_saved == 0
            } else {
                true
            };
            if can_save_fall
                && self.players[idx].can_dash
                && !self.players[idx].is_held()
                && !self.players[idx].is_lunging
                && !(gated && (self.players[idx].gate_stunned || self.players[idx].gate_manhole || self.players[idx].gate_lunging))
            {
                dashed_this_tick = true;
                if self.players[idx].is_falling {
                    self.players[idx].is_falling = false;
                    self.players[idx].falls_saved = self.players[idx].falls_saved.saturating_add(1);
                    self.tick_stats[idx][STAT_FALLS_SAVED] += 1;
                }

                // Actor.cs:2143-2150: inputMove.magnitude > 0 ? inputMove.norm : lastRotation.norm
                // Vector2.normalized is zero below 1e-5: a dash that goes nowhere (r86_LevelSplit t467).
                let unit = |x: f32, y: f32| {
                    let len = (x * x + y * y).sqrt();
                    if len > 1e-5 { (x / len, y / len) } else { (0.0, 0.0) }
                };
                let (mx, my) = self.players[idx].fixed_move;
                let (dx, dy) = if self.players[idx].input_mag > 0.0 {
                    unit(mx, my)
                } else {
                    unit(self.players[idx].last_rot_x, self.players[idx].last_rot_y)
                };

                self.stop_aiming(idx, self.players[idx].input_mag, act.throw_hold);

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
                let total_dur = self.constants.dash.duration_s * dur_mult;

                self.players[idx].dash_total_duration = total_dur;
                let stop_on_haz = !self.is_dash_safe(idx, dx, dy);

                {
                    let p = &mut self.players[idx];
                    p.dash_dir_x = dx;
                    p.dash_dir_y = dy;
                    p.can_walk = false;
                    p.can_rotate = false;
                    p.can_dash = false;
                    p.dash_timer = 0.0;
                    p.dash_cd = self.constants.dash.cooldown_s;
                    if p.pw.ice.slimed {
                        p.dash_cd *= 1.5; // Actor.cs:2157
                    }
                    p.dash_force = base_dash_force * phase_spd_mult;
                    p.stop_dash_on_hazards = stop_on_haz;
                    p.dashing = true;
                    // Instant dash velocity impulse (+speedLimit * 1.5, Actor.cs:2164)
                    p.vx += speed_limit * 1.5 * dx * p.time_scaler;
                    p.vy += speed_limit * 1.5 * dy * p.time_scaler;
                    let dm = (1.0 - p.drag * dt).clamp(0.0, 1.0);
                    p.vs_x = p.vx * dm;
                    p.vs_y = p.vy * dm;

                    if caffeinated {
                        p.dash_force *= self.constants.powerups.caffeinated.dash_force_multiplier;
                        p.dash_timer =
                            total_dur * self.constants.powerups.caffeinated.dash_timer_start_fraction;
                        p.dash_cd = self.constants.dash.cooldown_s
                            * self.constants.powerups.caffeinated.dash_cooldown_multiplier;
                    }
                    p.phasing_wall = dash_through;
                    p.phasing_extensions = 0;
                    p.is_disarming = false;
                    p.lunge_timer = 0.0;
                    p.lunge_lock_timer = 0.0;
                    p.is_lunging = false;
                    if self.merged_dash_slash && p.boomerangs_held > 0 {
                        // Armed Dash-Slash: simultaneously activate melee arc without stopping dash!
                        p.slashing = true;
                        p.slash_phase_timer = 0.0;
                        p.slash_total_duration =
                            self.constants.slash.windup_s + self.constants.slash.active_s;
                        p.slash_hit_players_mask = 0;
                        p.slash_touch_mask = 0;
                        p.slash_shield_mask = 0;
                        p.slash_prop_mask = 0;
                        p.slash_disc_touch_mask = 0;
                        p.slash_interactive_mask = 0;
                        p.slash_parried_boomerangs_mask = 0;
                        p.slash_switch_mask = 0;
                    } else {
                        p.slashing = false;
                    }
                }
                self.apply_update_interp_forget(idx);
                self.rotate_snap_to(idx, dx, dy);

                let px = self.players[idx].x;
                let py = self.players[idx].y;
                self.tick_stats[idx][STAT_DASHES] += 1;
                self.events.push(SimEvent {
                    event_type: "dash",
                    tick: self.tick,
                    killer_id: Some(idx as u8),
                    victim_id: None,
                    cause: None,
                    x: px,
                    y: py,
                });
                self.decoy_try_create(idx);
                if self.merged_dash_slash && self.players[idx].slashing {
                    self.tick_stats[idx][STAT_SLASHES] += 1;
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
            }
        }

        (attack_ok, dashed_this_tick, throw_try)
    }

    /// PlayerInput.cs:123-145 (between Attack and Dash): throw on release, aim or retrieve while held.
    /// Returns Some(threw) when a release tried to throw.
    fn step_throw_and_aim(
        &mut self,
        idx: usize,
        act: &ParsedAction,
        update_dt: f32,
        caffeinated: bool,
    ) -> Option<bool> {
        let mut throw_try: Option<bool> = None;
        // 3. Throw Release & Aim / Telekinetic Retrieve (PlayerInput.Update:123-145,195-199, Player.Aim:1801-1848)
        let prev_hold = self.players[idx].prev_throw_hold;
        // released and re-pressed within one frame: the throw comes from the input buffer
        let repress = self.players[idx].tap_repress;
        let hold = act.throw_hold || repress;
        let throw_pressed = hold && !prev_hold;
        let throw_released = prev_hold && !hold;

        if !self.players[idx].is_falling {
            // TriggerOrbiter (Player.cs:1772-1799, Disc.cs:1084-1097):
            // Pressing Throw while an owned boomerang is orbit-charged slings it tangentially
            // (works even while unarmed!).
            if throw_pressed
                && !self.players[idx].input_throw_blocked
                && !self.players[idx].is_held()
                && self.try_trigger_orbiter(idx)
            {
                self.players[idx].input_throw_blocked = true;
            }

            if throw_released {
                if !self.players[idx].input_throw_blocked {
                    if self.can_throw_now(idx) {
                        self.throw_boomerang(idx);
                        throw_try = Some(true);
                    } else {
                        throw_try = Some(false);
                    }
                } else {
                    self.players[idx].input_throw_blocked = false;
                }
                self.stop_aiming(idx, self.players[idx].input_mag, false);
            }

            if hold && !self.players[idx].input_throw_blocked {
                let held = self.players[idx].boomerangs_held;
                let charge_mult = if caffeinated {
                    self.constants.powerups.caffeinated.charge_speed_multiplier
                } else {
                    1.0
                };
                if held > 0 && self.players[idx].retrieve_charge == 0.0 && !self.pwd_is_frozen(idx) {
                    let aim_start = self.constants.boomerang.min_charge_time_s;
                    let p = &mut self.players[idx];
                    p.charging = true;
                    p.charge_timer += update_dt * p.time_scaler * charge_mult;
                    // CRITICAL: IsAiming stays FALSE while aimTimer < aimStartTime (0.10s)!
                    if p.charge_timer >= aim_start {
                        p.is_aiming = true;
                    }
                } else {
                    let has_recallable = self.boomerangs.iter().any(|b| {
                        b.active
                            && b.owner_id == idx as u8
                            && b.public_timer < 1.0 // ownerless discs left Player.thrownDiscs
                            && (!b.explosive || self.constants.powerups.explosive.detonates_on_recall)
                    });
                    if self.players[idx].charge_timer == 0.0
                        && !self.players[idx].dashing
                        // Aim() runs in PlayerInput.Update, before this frame's Actor.CooldownAttack clears
                        // isLunging: the frame a lunge ends still can't start a retrieve
                        // (20261221 r20_LevelEnclosed t608, 9 of 9).
                        && !(self.players[idx].is_lunging || self.players[idx].gate_lunging)
                        && has_recallable
                        && (self.players[idx].boomerangs_held + self.players[idx].pending_discs) < 2
                    {
                        let first_press = self.players[idx].retrieve_charge <= 0.0;
                        let ret_dur = self.constants.boomerang.retrieve_charge_duration_s.max(1e-4);
                        if self.players[idx].retrieve_charge < 1.4 {
                            let ts = self.players[idx].time_scaler;
                            self.players[idx].retrieve_charge += update_dt / ret_dur * ts;
                        }
                        if first_press {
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
                            if self.constants.powerups.explosive.detonates_on_recall {
                                let mut to_det = Vec::new();
                                for b_idx in 0..MAX_BOOMERANGS {
                                    let b = self.boomerangs[b_idx];
                                    if b.active
                                        && b.owner_id == idx as u8
                                        && b.explosive
                                        && b.age >= 0.05
                                    {
                                        to_det.push(b_idx);
                                    }
                                }
                                for b_idx in to_det {
                                    self.detonate_boomerang(b_idx);
                                }
                            }
                        }
                    } else if (!has_recallable
                        || (self.players[idx].boomerangs_held + self.players[idx].pending_discs)
                            >= 2)
                        && self.players[idx].retrieve_charge > 0.0
                        && update_dt > 0.0
                    {
                        self.players[idx].retrieve_charge = 0.0;
                        self.players[idx].input_throw_blocked = true;
                    }
                }
            }
        }
        if repress {
            // the buffered throw is retried at the end of the frame, after Aim(), and nothing calls
            // StopAiming: aimTimer and IsAiming carry on (r70_LevelMaze t122)
            self.players[idx].tap_repress = false;
            if self.can_throw_now(idx) {
                self.throw_boomerang(idx);
                throw_try = Some(true);
            } else {
                throw_try = Some(false);
            }
        }
        self.players[idx].prev_throw_hold = hold;
        throw_try
    }

    fn can_throw_now(&self, idx: usize) -> bool {
        let p = &self.players[idx];
        p.boomerangs_held > 0
            && p.attacks_left > 0
            && !p.is_held()
            && p.retrieve_charge == 0.0
            && !p.pw.ice.frozen
            && (p.press_accepted || (!p.gate_stunned && !p.gate_manhole && p.gate_attacks))
    }

    /// Mirrors `Player.FixedUpdate()` -> `Actor.FixedUpdate()` -> `ApplyForces()` -> `MoveActor()`.
    fn step_player_fixed_update(&mut self, idx: usize, act: ParsedAction, dt: f32) {
        let d = self.world_scale();
        let speed_limit = self.actor_speed_limit();
        let base_drag = self.base_drag();
        let caffeinated = self.players[idx].has_powerup(PowerUpKind::Caffeinated);
        let dash_through = self.players[idx].has_powerup(PowerUpKind::DashThroughWalls);
        let move_mag = stick_magnitude(&act);
        self.players[idx].fixed_move = (act.move_x, act.move_y);
        self.players[idx].input_mag = move_mag;
        if self.players[idx].no_body() {
            self.sink_into_manhole(idx, dt);
            return;
        }

        // Strict invariant: phasing_wall may ONLY be active while holding DashThroughWalls
        if !dash_through {
            self.players[idx].phasing_wall = false;
        }

        // 1. Hazard Fall Check (Actor.cs:684-689)
        if self.constants.combat.water_kills_player
            && !self.players[idx].dashing
            && !self.players[idx].is_falling
        {
            let vmag = (self.players[idx].vx.powi(2) + self.players[idx].vy.powi(2)).sqrt();
            if self.is_position_over_hazard(self.players[idx].x, self.players[idx].y)
                && vmag < speed_limit * 0.8
            {
                self.start_fall(idx, move_mag, act.throw_hold);
            }
        }

        // 2. WetFloor / Ice Update (Actor.cs:695-718)
        let on_wet = self.is_point_on_wet_floor(self.players[idx].x, self.players[idx].y);
        {
            let wf = &self.constants.movement.wet_floor;
            let p = &mut self.players[idx];
            p.is_on_wet_floor = on_wet;
            if (!p.dashing || p.dash_timer > p.dash_total_duration * 0.8) && on_wet {
                p.slide_factor = wf.slide_factor;
                p.drag = wf.drag;
            } else if 1.0 - p.slide_factor < 0.1 {
                p.slide_factor = 1.0;
                p.drag = base_drag;
            } else {
                let t = (dt * wf.recovery_rate).clamp(0.0, 1.0);
                p.slide_factor = p.slide_factor + (1.0 - p.slide_factor) * t;
                p.drag = p.drag + (base_drag - p.drag) * t;
            }
        }

        // 3. Pushback Force (Actor.cs:738)
        self.apply_pushback(idx, dt);
        // 3b. Frozen drag, fire / ice cells under the actor (Actor.cs:719-834, powerups_disc.rs)
        self.pwd_actor_fixed(idx, dt);
        let pwd_walk = self.pwd_walk_factor(idx);
        let pwd_lunge = self.pwd_lunge_factor(idx);

        // 4. ApplyForces() (Actor.cs:871-897)
        // 4a. CalculateWalk (Actor.cs:1404-1422, Player.cs:1335-1373)
        {
            let walk_armed = self.walk_force_armed();
            let walk_unarmed = self.walk_force_unarmed();
            let caff_mult = self.constants.powerups.caffeinated.move_speed_multiplier;
            let aim_spd_mult = self.constants.movement.charge_move_speed_multiplier;
            let p = &mut self.players[idx];
            if p.can_rotate {
                if move_mag > 0.0 {
                    p.last_input_x = act.move_x;
                    p.last_input_y = act.move_y;
                } else {
                    // Actor.cs:1414: releasing stick immediately clears aimMoveLag!
                    p.aim_move_lag = 0.0;
                }
            }
            if p.can_walk && !p.is_held() && !p.is_lunging && !p.is_falling {
                let mut move_force = if p.disarmed { walk_unarmed } else { walk_armed };
                if caffeinated {
                    move_force *= caff_mult;
                }
                move_force *= p.walk_mult;
                if p.is_aiming {
                    move_force *= aim_spd_mult; // 0.0
                } else if p.aim_move_lag > 0.0 {
                    p.aim_move_lag -= dt * p.time_scaler / AIM_MOVE_LAG_DUR;
                    let lag_eased = (FRAC_PI_2 * p.aim_move_lag).sin().clamp(0.0, 1.0);
                    let aim_speed = move_force * aim_spd_mult;
                    move_force = move_force + (aim_speed - move_force) * lag_eased;
                }
                if p.retrieve_charge > 0.0 {
                    move_force = 0.0;
                }
                move_force *= pwd_walk * p.time_scaler.clamp(1.0, 1.75);
                let scale = dt * p.time_scaler * p.slide_factor;
                p.vx += act.move_x * move_force * scale;
                p.vy += act.move_y * move_force * scale;
            }
        }

        // 4b. CalculateDash (Player.cs:1427-1447, Actor.cs:2171-2200) + InsidesCollider OOB ReverseDash
        let mut dtw_extended = false;
        if self.players[idx].dashing
            && self.players[idx].dash_timer >= self.players[idx].dash_total_duration
        {
            if self.players[idx].phasing_wall {
                let still_in_wall = self.overlaps_any_solid_or_prop(
                    self.players[idx].x,
                    self.players[idx].y,
                    0.3 / d,
                );
                if still_in_wall && self.players[idx].phasing_extensions < 60 {
                    let p = &mut self.players[idx];
                    p.dash_timer = p.dash_total_duration * 0.4;
                    p.phasing_extensions = p.phasing_extensions.saturating_add(1);
                    if p.dash_cd < p.dash_timer {
                        p.dash_cd = p.dash_total_duration;
                    }
                    let f = p.current_dash_amt;
                    let scale = dt * p.time_scaler * p.slide_factor;
                    p.vx += p.dash_dir_x * f * scale;
                    p.vy += p.dash_dir_y * f * scale;
                    dtw_extended = true;
                } else {
                    self.players[idx].phasing_wall = false;
                }
            }
        }
        if !dtw_extended {
            if self.players[idx].dash_timer < self.players[idx].dash_total_duration {
                let p = &mut self.players[idx];
                let t = (p.dash_timer / p.dash_total_duration.max(1e-4)).clamp(0.0, 1.0);
                let ease_in = 1.0 - (FRAC_PI_2 * t).cos();
                p.current_dash_amt = p.dash_force * (1.0 - ease_in);
                p.dash_timer += dt * p.time_scaler;
                let scale = dt * p.time_scaler * p.slide_factor;
                p.vx += p.dash_dir_x * p.current_dash_amt * scale;
                p.vy += p.dash_dir_y * p.current_dash_amt * scale;
            } else if self.players[idx].dashing {
                self.players[idx].dashing = false;
                self.players[idx].dash_timer = self.players[idx].dash_total_duration;
                self.players[idx].phasing_wall = false;
                if self.players[idx].falls_saved > 0
                    && !self.is_position_over_hazard(self.players[idx].x, self.players[idx].y)
                {
                    self.players[idx].falls_saved = 0;
                }
                if !self.arena.manholes.is_empty() {
                    self.manhole_after_dash(idx);
                }
            }
        }

        // InsidesCollider OOB bounce during DashThroughWalls (InsidesCollider.cs:18-20)
        if self.players[idx].dashing
            && self.players[idx].phasing_wall
            && self.overlaps_any_oob_wall(
                self.players[idx].x,
                self.players[idx].y,
                INSIDES_COLLIDER_R_WU / d,
            )
        {
            self.reverse_dash(idx);
        }

        // 4c. StopDashOnHazards (Player.cs:1449-1455, Actor.cs:2249-2255)
        {
            let skip_dtw = self.players[idx].phasing_wall
                && self.overlaps_any_solid_or_prop(
                    self.players[idx].x,
                    self.players[idx].y,
                    0.3 / d,
                );
            if !skip_dtw
                && self.players[idx].stop_dash_on_hazards
                && !self.players[idx].can_walk
                && self.players[idx].stun_timer <= 0.0
                && self.players[idx].dash_timer > self.players[idx].dash_total_duration * 0.5
                && self.actor_will_move_into_hazard(idx)
            {
                self.stop_dash(idx, false, true);
            }
        }

        // 4d. CooldownDash (Actor.cs:2202-2223)
        {
            let p = &mut self.players[idx];
            if p.dash_cd > 0.0 {
                p.dash_cd -= dt * p.time_scaler;
                if p.dash_cd > 0.0 {
                    p.can_walk = false;
                    p.can_rotate = false;
                } else if p.dash_cd < p.dash_total_duration {
                    if !p.is_lunging {
                        p.can_walk = true;
                        p.can_rotate = true;
                    }
                    p.can_dash = true;
                }
            } else {
                p.dash_cd = 0.0;
            }
        }

        // 4e. CalculateLunge (Actor.cs:2456-2469)
        if self.players[idx].lunge_timer > 0.0 {
            let p = &mut self.players[idx];
            let u = (p.lunge_timer / LUNGE_DURATION).clamp(0.0, 1.0);
            let lunge_force = (800.0 / d) * (u * u * u) * pwd_lunge;
            p.lunge_timer -= dt * p.time_scaler;
            let scale = dt * p.time_scaler * p.slide_factor;
            p.vx += p.lunge_dir_x * lunge_force * scale;
            p.vy += p.lunge_dir_y * lunge_force * scale;
        }

        // 4f. StopLungeOnHazards (Actor.cs:2484-2490)
        if self.players[idx].is_lunging
            && self.players[idx].stop_lunge_on_hazards
            && self.actor_will_move_into_hazard(idx)
        {
            self.stop_lunge(idx, true);
        }

        // 4g. RotateSmoothlyTo (Actor.cs:883-897, 1490-1495): continuous slerp even when inputMove == 0!
        if self.players[idx].can_rotate
            && !self.players[idx].is_lunging
            && !self.players[idx].is_falling
            && !self.pwd_is_frozen(idx)
        {
            let turn_rate = self.constants.movement.turn_rate_rad_s;
            let (ux, uy) = self.arena.unity_axes;
            let zero_angle = |x: f32| if x.is_sign_negative() { (-uy).atan2(-ux) } else { uy.atan2(ux) };
            let p = &mut self.players[idx];
            let (tx, ty) = if p.stun_timer > 0.0 {
                (p.stunned_dir_x, p.stunned_dir_y)
            } else {
                (p.last_input_x, p.last_input_y)
            };
            // No dead zone: the direction is Atan2 of whatever is stored, down to 1e-10 stick noise
            // (r6_LevelDrift t311-316). A stored zero is an angle too: 0 deg, or 180 for the -0 of a
            // negated zero stun direction (r106_LevelSquare t443-446), both in the world's axes.
            {
                p.last_rot_x = tx;
                p.last_rot_y = ty;
                let target_angle = if tx == 0.0 && ty == 0.0 { zero_angle(tx) } else { ty.atan2(tx) };
                let diff = wrap_angle(target_angle - p.facing);
                let slerp_t = (dt * p.time_scaler * turn_rate).clamp(0.0, 1.0);
                p.facing = wrap_angle(p.facing + slerp_step(diff, slerp_t));
            }
        }

        // 5. MoveActor() (Actor.cs:844-869)
        {
            let p = &mut self.players[idx];
            p.vx *= p.time_scaler;
            p.vy *= p.time_scaler;
            let vmag = (p.vx * p.vx + p.vy * p.vy).sqrt();
            if vmag > 0.0 {
                let dm = (1.0 - p.drag * dt * p.time_scaler.clamp(1.0, 4.0)).clamp(0.0, 1.0);
                p.vx *= dm;
                p.vy *= dm;
            } else {
                p.vx = 0.0;
                p.vy = 0.0;
            }
        }

        // MoveActor calls Physics2D.SyncTransforms: queries see the moved floors from here on.
        self.sync_floors();

        // CheckForSquishing (Actor.cs:861, 1044-1136; skipped during DashThroughWalls per Player.cs:1459)
        if !(self.players[idx].dashing && self.players[idx].phasing_wall) {
            self.check_for_squishing(idx, 0);
            if !self.players[idx].alive {
                return;
            }
        }

        {
            let p = &mut self.players[idx];
            let cap = speed_limit * (if p.dashing { 2.0 } else { 1.0 }) * p.time_scaler;
            clamp_magnitude(&mut p.vx, &mut p.vy, cap);
        }

        if !self.arena.teleportals.is_empty() {
            self.try_teleport_player(idx, dt);
        }
        if !self.arena.manholes.is_empty() {
            self.cast_into_manhole(idx, dt);
        }
        let mut mv_x = self.players[idx].vx;
        let mut mv_y = self.players[idx].vy;
        if mv_x * mv_x + mv_y * mv_y > 0.0 {
            let (cx, cy) = self.collide_with_obstacles(idx, mv_x, mv_y, 0, dt);
            let (sx, sy) = self.slow_down_for_hazards(idx, cx, cy, dt);
            mv_x = sx;
            mv_y = sy;
        }

        {
            let p = &mut self.players[idx];
            p.x += mv_x * dt;
            p.y += mv_y * dt;
            let creep = self.arena.parent_creep;
            if creep != 0.0 && self.arena.floor_shapes.first().is_some_and(|f| overlap_circle_shape(p.x, p.y, self.constants.movement.player_radius, f)) {
                p.x += p.x * creep;
                p.y += p.y * creep;
            }
            p.vs_x = p.vx;
            p.vs_y = p.vy;
            p.vx /= p.time_scaler;
            p.vy /= p.time_scaler;
        }

        // 6. Player.FixedUpdate tail: rotationQueue enqueue when aimTimer > aimStartTime * 0.5 (Player.cs:1139-1146)
        let aim_half = self.constants.boomerang.min_charge_time_s * 0.5;
        if self.players[idx].charge_timer > aim_half {
            let lx = self.players[idx].last_input_x;
            let ly = self.players[idx].last_input_y;
            let llen = (lx * lx + ly * ly).sqrt();
            if llen > 1e-6 {
                self.players[idx].push_aim_dir(lx / llen, ly / llen);
            }
        }
    }

    /// Actor.CheckForSquishing (Actor.cs:1044-1136): OverlapCircle at `r - 0.01 wu`, push out via
    /// Collider2D.Distance and project through CircleCast against remaining obstacles, up to depth 5.
    /// If still overlapping a MovingObstacle in Moving state at depth > 3, kills with DeathType.squished.
    fn check_for_squishing(&mut self, idx: usize, depth: u8) {
        let (ox, oy) = (self.players[idx].x, self.players[idx].y);
        self.check_for_squishing_from(idx, depth, ox, oy);
    }

    /// (ox, oy): the player's transform position, which stays put through the recursion: only
    /// `newPosition` moves, and `touchingObstacles[i].Distance(physicsCollider)` (Actor.cs:1054)
    /// measures the collider where the transform still is. So every level repeats the depth-0
    /// push of an obstacle the start pose overlaps, projected off whatever the new cast hits, and
    /// an obstacle only the pushed pose touches pushes nothing (13_r22_LevelMaze t142: a moving
    /// wall shoves slot 0 past a wall corner in three projected pushes of the same 0.63 wu).
    fn check_for_squishing_from(&mut self, idx: usize, depth: u8, ox: f32, oy: f32) {
        if depth > 5 || !self.players[idx].alive {
            return;
        }
        if self.decoy_turn.is_some() {
            return self.decoy_squished(idx);
        }
        let r = self.constants.movement.player_radius;
        let skin = 0.01 / self.world_scale();
        let check_r = (r - skin).max(1e-4);
        // b2TestOverlap counts a gap under 10 epsilon as touching (r68_LevelMaze t496, r180_LevelTemple t118).
        let touch_eps = 10.0 * f32::EPSILON / self.world_scale();
        let px = self.players[idx].x;
        let py = self.players[idx].y;

        let mut overlap_push: Option<(f32, f32)> = None;
        let mut moving_hit: Option<(crate::movers::MoverRef, f32, f32, f32)> = None;
        // Only the first overlapped wall in OverlapCircle's order counts (Actor.cs:1125-1133 breaks after it).
        let mut first: Option<(f32, f32)> = None;
        for &wi_iter in &self.arena.wall_overlap_order {
            let wall = &self.arena.solid_walls[wi_iter];
            if first.map_or(false, |f| wall.pos_z > f.0) {
                break;
            }
            let a = wall.aabb;
            // cull with the 0.01 wu polygon skin included (r2_LevelMaze t2099: 0.0035 wu overlap missed)
            if px + check_r + skin < a.min_x
                || px - check_r - skin > a.max_x
                || py + check_r + skin < a.min_y
                || py - check_r - skin > a.max_y
            {
                continue;
            }
            let (sdist_now, _, _, _, _) = signed_distance_shape(px, py, wall);
            // Box/Polygon colliders carry Box2D's 0.01 wu polygon radius: OverlapCircle(r - 0.01)
            // touches them once the bare shape is within r, and Collider2D.Distance pushes the player
            // out to r + 0.01 (real rest separation r + 0.0106 wu, r3_LevelMaze t114).
            let pskin = if matches!(wall.kind, crate::config::ShapeKind::Circle { .. }) { 0.0 } else { skin };
            if sdist_now < check_r + pskin + touch_eps {
                let (sdist, _, _, nx, ny) = if depth == 0 {
                    signed_distance_shape(px, py, wall)
                } else {
                    signed_distance_shape(ox, oy, wall)
                };
                let overlapped = depth == 0 || sdist < r + pskin;
                let d = sdist - pskin;
                let speed = self.wall_speed(wi_iter);
                if overlapped && first.map_or(true, |f| speed > f.1) {
                    first = Some((wall.pos_z, speed));
                    overlap_push = Some((nx * (r - d), ny * (r - d)));
                    moving_hit = match self.mover_of_wall(wi_iter) {
                        Some(MoverRef::Slide(mi)) if self.moving_walls[mi].phase != crate::state::WallPhase::Moving => None,
                        m => m.map(|m| (m, nx, ny, d)),
                    };
                }
            }
        }
        // MovingObstacle in Moving state carries the player along at depth == 0 (Actor.cs:1052-1079)
        // and kills with DeathType.squished when still overlapped at depth > 3 (Actor.cs:1111-1122).
        if let Some((mref, nx, ny, sdist)) = moving_hit {
            let owner = match mref {
                MoverRef::Slide(mi) => self.moving_walls[mi].owner,
                MoverRef::Rotate(ri) => self.rotators[ri].owner,
                MoverRef::Path(_) => None,
            };
            // Actor.cs:1060-1063: a Moving obstacle credits its moveOwner for 1.5 s.
            if let Some(o) = owner {
                if (o as usize) < NUM_PLAYERS {
                    self.set_killer(idx, o as usize, 1.5);
                }
            }
            if let (MoverRef::Rotate(ri), 0) = (mref, depth) {
                let (vx, vy) = self.rotator_push(ri, self.rotators[ri].dur, px, py, r, sdist, nx, ny);
                self.players[idx].vx += vx;
                self.players[idx].vy += vy;
            }
            if let (MoverRef::Slide(mi), 0) = (mref, depth) {
                let (wvx, wvy) = self.moving_walls[mi].vel;
                let m = (wvx * wvx + wvy * wvy).sqrt();
                if m > 1e-6 {
                    let k = ((wvx / m) * nx + (wvy / m) * ny).clamp(0.0, 1.0);
                    let p = &mut self.players[idx];
                    p.vx += wvx * k;
                    p.vy += wvy * k;
                }
            }
            if let (MoverRef::Path(i), 0) = (mref, depth) {
                let (wvx, wvy) = self.paths[i].vel;
                let m = (wvx * wvx + wvy * wvy).sqrt();
                if m > 1e-6 {
                    let k = ((wvx / m) * nx + (wvy / m) * ny).clamp(0.0, 1.0);
                    let p = &mut self.players[idx];
                    p.vx += wvx * k;
                    p.vy += wvy * k;
                    self.bounce_off_path(idx, i, ox, oy, nx, ny);
                }
            }
            if depth > 3 {
                let k = self.credited_killer(idx);
                self.apply_lethal_hit(idx, k, "squished", true);
                return;
            }
        }
        if overlap_push.is_none() {
            for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
                if self.prop_broken[prop_idx] || !prop.blocks_movement {
                    continue;
                }
                let a = prop.shape.aabb;
                // cull with the 0.01 wu polygon skin included (r2_LevelMaze t2099: 0.0035 wu overlap missed)
                if px + check_r + skin < a.min_x
                    || px - check_r - skin > a.max_x
                    || py + check_r + skin < a.min_y
                    || py - check_r - skin > a.max_y
                {
                    continue;
                }
                let (sdist_now, _, _, _, _) = signed_distance_shape(px, py, &prop.shape);
                let pskin = if matches!(prop.shape.kind, crate::config::ShapeKind::Circle { .. }) { 0.0 } else { skin };
                if sdist_now < check_r + pskin + touch_eps {
                    let (sdist, _, _, nx, ny) = if depth == 0 {
                        signed_distance_shape(px, py, &prop.shape)
                    } else {
                        signed_distance_shape(ox, oy, &prop.shape)
                    };
                    if depth > 0 && sdist >= r + pskin {
                        continue;
                    }
                    let pen = r + pskin - sdist;
                    overlap_push = Some((nx * pen, ny * pen));
                    break;
                }
            }
        }

        if let Some((v4x, v4y)) = overlap_push {
            let mag = (v4x * v4x + v4y * v4y).sqrt();
            if mag > 1e-6 {
                let ux = v4x / mag;
                let uy = v4y / mag;
                let cast = self.toi_cast_obstacles_only(px, py, check_r, ux, uy, mag);
                let (v5x, v5y) = if let Some(hit) = cast {
                    let d = v4x * hit.normal_x + v4y * hit.normal_y;
                    (v4x - hit.normal_x * d, v4y - hit.normal_y * d)
                } else {
                    (v4x, v4y)
                };
                self.players[idx].x += v5x;
                self.players[idx].y += v5y;
                // Actor.cs:1131 recurses unconditionally up to depth > 5 so a player pinned against
                // a static wall by a MovingObstacle reaches depth > 3 and triggers DeathType.squished.
                self.check_for_squishing_from(idx, depth + 1, ox, oy);
            }
        }
    }

    /// Projectile.CheckForSquishing (Projectile.cs:279-331), run in MoveProjectile after drag and the
    /// speed clamp: OverlapCircle(r 0.5 - 0.01) against obstacles; Collider2D.Distance is measured
    /// with the 0.7125 wu trigger circle, so the disc is pushed out to a 0.7125 wu gap (skin incl.),
    /// projected off whatever a CircleCast(0.49) along the push hits; vel += push / dt-scaled.
    /// A MovingObstacle in Moving state adds its velocity (normal-clamped) at depth 0.
    fn check_disc_squish(&mut self, b_idx: usize, depth: u8) {
        if depth > 5 {
            return;
        }
        let d = self.world_scale();
        let skin = 0.01 / d;
        let check_r = (DISC_WALL_CAST_WU - 0.01) / d;
        let trig_r = DISC_TRIGGER_R_WU / d;
        let (bx, by) = (self.boomerangs[b_idx].x, self.boomerangs[b_idx].y);
        // where the collider is: Distance() measures from it, OverlapCircle from the transform
        let (cx, cy) = self.disc_col[b_idx].take().unwrap_or((bx, by));
        let mut push: Option<(f32, f32)> = None;
        let mut moving_hit: Option<(MoverRef, f32, f32, f32)> = None;
        for oi in 0..self.arena.wall_overlap_order.len() {
            let wi = self.arena.wall_overlap_order[oi];
            let wall_c = self.disc_wall_shape(wi, self.disc_synced);
            let wall: &crate::config::Shape = &wall_c;
            let a = wall.aabb;
            if bx + check_r + skin < a.min_x || bx - check_r - skin > a.max_x
                || by + check_r + skin < a.min_y || by - check_r - skin > a.max_y
            {
                continue;
            }
            let pskin = if matches!(wall.kind, crate::config::ShapeKind::Circle { .. }) { 0.0 } else { skin };
            if signed_distance_shape(bx, by, wall).0 < check_r + pskin {
                let (sdist, _, _, nx, ny) = signed_distance_shape(cx, cy, wall);
                match self.mover_of_wall(wi) {
                    Some(m @ MoverRef::Slide(mi)) => {
                        let nv = self.moving_wall_next_vel(mi, self.dt);
                        if nv.0 != 0.0 || nv.1 != 0.0 || self.moving_walls[mi].phase == crate::state::WallPhase::Moving {
                            moving_hit = Some((m, nx, ny, sdist - pskin));
                        }
                    }
                    Some(m) => moving_hit = Some((m, nx, ny, sdist - pskin)),
                    None => {}
                }
                let pen = trig_r + pskin - sdist;
                if pen > 0.0 {
                    push = Some((nx * pen, ny * pen));
                    break;
                }
            }
        }
        if push.is_none() {
            for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
                if self.prop_broken[prop_idx] || !prop.blocks_boomerang {
                    continue;
                }
                let a = prop.shape.aabb;
                if bx + check_r + skin < a.min_x || bx - check_r - skin > a.max_x
                    || by + check_r + skin < a.min_y || by - check_r - skin > a.max_y
                {
                    continue;
                }
                let pskin = if matches!(prop.shape.kind, crate::config::ShapeKind::Circle { .. }) { 0.0 } else { skin };
                if signed_distance_shape(bx, by, &prop.shape).0 < check_r + pskin {
                    let (sdist, _, _, nx, ny) = signed_distance_shape(cx, cy, &prop.shape);
                    let pen = trig_r + pskin - sdist;
                    if pen > 0.0 {
                        push = Some((nx * pen, ny * pen));
                        break;
                    }
                }
            }
        }
        // Projectile.cs:313-318: still against a moving wall after 3 nested pushes, the disc is
        // Squished: velocity zeroed, no push (Disc.cs:798-812; r10_LevelMaze t149).
        if depth > 3 && moving_hit.is_some() {
            self.boomerangs[b_idx].vx = 0.0;
            self.boomerangs[b_idx].vy = 0.0;
            self.disc_squished[b_idx] = true;
            return;
        }
        if depth == 0 {
            if let Some((MoverRef::Rotate(ri), nx, ny, sdist)) = moving_hit {
                let (vx, vy) = self.rotator_push(ri, self.rotator_next_dur(ri), cx, cy, trig_r, sdist, nx, ny);
                self.boomerangs[b_idx].vx += vx;
                self.boomerangs[b_idx].vy += vy;
            }
            if let Some((MoverRef::Slide(mi), nx, ny, _)) = moving_hit {
                // this tick's velocity (MovingObstacle.FixedUpdate already ran), last tick's pose
                let (wvx, wvy) = self.moving_wall_next_vel(mi, self.dt);
                let m = (wvx * wvx + wvy * wvy).sqrt();
                if m > 1e-6 {
                    let k = ((wvx / m) * nx + (wvy / m) * ny).clamp(0.0, 1.0);
                    self.boomerangs[b_idx].vx += wvx * k;
                    self.boomerangs[b_idx].vy += wvy * k;
                }
            }
        }
        if let (0, Some((MoverRef::Path(i), nx, ny, _))) = (depth, moving_hit) {
            let (wvx, wvy) = self.paths[i].vel;
            let m = (wvx * wvx + wvy * wvy).sqrt();
            if m > 1e-6 {
                let k = ((wvx / m) * nx + (wvy / m) * ny).clamp(0.0, 1.0);
                self.boomerangs[b_idx].vx += wvx * k;
                self.boomerangs[b_idx].vy += wvy * k;
            }
        }
        if let Some((v4x, v4y)) = push {
            let mag = (v4x * v4x + v4y * v4y).sqrt();
            if mag > 1e-6 {
                let (ux, uy) = (v4x / mag, v4y / mag);
                let (v5x, v5y) = match self.disc_toi_cast(bx, by, check_r, ux, uy, mag, self.disc_synced) {
                    Some(hit) => {
                        let dd = v4x * hit.normal_x + v4y * hit.normal_y;
                        (v4x - hit.normal_x * dd, v4y - hit.normal_y * dd)
                    }
                    None => (v4x, v4y),
                };
                let dt = self.dt;
                let b = &mut self.boomerangs[b_idx];
                b.x += v5x;
                b.y += v5y;
                b.vx += v5x * dt;
                b.vy += v5y * dt;
                self.disc_synced = true;
                self.sync_floors();
                self.check_disc_squish(b_idx, depth + 1);
            }
        }
    }

    /// Projectile.Init (Projectile.cs:126-145): a disc that starts in a wall is pushed out at once, but its
    /// InterpolatedTransform kept the launch position and puts it back before the first step. The collider stays
    /// where the push left it, so that step finds nothing to push and the disc comes out one step later
    /// (r76_LevelHenge t306-307). The velocity is set again after the push.
    fn disc_init_squish(&mut self, b_idx: usize) {
        let (b0, squished, synced) = (self.boomerangs[b_idx], self.disc_squished[b_idx], self.disc_synced);
        self.disc_synced = false;
        self.check_disc_squish(b_idx, 0);
        let b = &self.boomerangs[b_idx];
        let col = (b.x, b.y);
        self.disc_col[b_idx] = (col != (b0.x, b0.y)).then_some(col);
        self.boomerangs[b_idx] = b0;
        self.disc_squished[b_idx] = squished;
        self.disc_synced = synced;
    }

    /// toi_cast_obstacles_only for a disc's squish push cast, against synced geometry if asked.
    fn disc_toi_cast(&self, ox: f32, oy: f32, r: f32, dx: f32, dy: f32, max_dist: f32, synced: bool) -> Option<CircleCastHit> {
        if !synced {
            return self.toi_cast_obstacles_only(ox, oy, r, dx, dy, max_dist);
        }
        let wu_per = self.world_scale();
        let mut best: Option<CircleCastHit> = None;
        for wi in 0..self.arena.solid_walls.len() {
            let w = self.disc_wall_shape(wi, true);
            if let Some(h) = toi_cast_shape(ox, oy, r, dx, dy, max_dist, &w, wu_per) {
                if best.map_or(true, |b| h.dist < b.dist) {
                    best = Some(h);
                }
            }
        }
        for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
            if self.prop_broken[prop_idx] || !prop.blocks_boomerang {
                continue;
            }
            if let Some(h) = toi_cast_shape(ox, oy, r, dx, dy, max_dist, &prop.shape, wu_per) {
                if best.map_or(true, |b| h.dist < b.dist) {
                    best = Some(h);
                }
            }
        }
        best
    }

    /// Swept CircleCast against solid walls + unbroken movement-blocking props (`queriesStartInColliders = false`).
    /// Physics2D.CircleCast against walls and intact props, Box2D TOI semantics (CheckForSquishing).
    pub fn toi_cast_obstacles_only(&self, ox: f32, oy: f32, r: f32, dx: f32, dy: f32, max_dist: f32) -> Option<CircleCastHit> {
        let wu_per = self.world_scale();
        let mut best: Option<CircleCastHit> = None;
        for wall in &self.arena.solid_walls {
            if let Some(h) = toi_cast_shape(ox, oy, r, dx, dy, max_dist, wall, wu_per) {
                if best.map_or(true, |b| h.dist < b.dist) {
                    best = Some(h);
                }
            }
        }
        for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
            if self.prop_broken[prop_idx] || !prop.blocks_movement {
                continue;
            }
            if let Some(h) = toi_cast_shape(ox, oy, r, dx, dy, max_dist, &prop.shape, wu_per) {
                if best.map_or(true, |b| h.dist < b.dist) {
                    best = Some(h);
                }
            }
        }
        best
    }

    /// Actor.CollideWithObstacles (Actor.cs:976-1025): single CircleCast, project-before-move with
    /// `-0.01 wu * dir`, 2-level recursion (depth >= 2 zeroes velocity), plus player-player hits.
    fn collide_with_obstacles(
        &mut self,
        idx: usize,
        mv_x: f32,
        mv_y: f32,
        depth: u8,
        dt: f32,
    ) -> (f32, f32) {
        let depth = depth + 1;
        let len = (mv_x * mv_x + mv_y * mv_y).sqrt();
        if len <= 1e-7 {
            return (mv_x, mv_y);
        }
        let dir_x = mv_x / len;
        let dir_y = mv_y / len;
        let max_dist = len * dt;
        let px = self.players[idx].x;
        let py = self.players[idx].y;
        let r = self.constants.movement.player_radius;
        let is_phasing = self.players[idx].dashing && self.players[idx].phasing_wall;
        let collide_eps = 0.01 / self.world_scale();

        #[derive(Clone, Copy)]
        enum HitKind {
            Wall(bool), // is_oob
            Prop(usize),
            Player(usize),
            /// The decoy of player j.
            Decoy(usize),
        }

        let mut best: Option<(CircleCastHit, HitKind)> = None;

        // Box2D b2TimeOfImpact only reports a hit once the sweep end is past the face by more than
        // 0.5 * b2_linearSlop (0.0025 wu): a move ending 0.0018 wu inside a wall is not blocked
        // (r3_LevelMaze t113, slot0 sliding over the top of a stone wall; teleportal casts agree).
        // Unity Physics2D.CircleCast == Box2D b2TimeOfImpact (geom::toi_cast_shape): a move may
        // sink up to 0.00375 wu into a face unreported; CheckForSquishing resolves it next tick.
        let wu_per = self.world_scale();
        for wall in &self.arena.solid_walls {
            if is_phasing && !wall.is_oob {
                continue;
            }
            if let Some(h) = toi_cast_shape(px, py, r, dir_x, dir_y, max_dist, wall, wu_per) {
                // Two walls at the very same distance are common in a corner (the root finder stops at round
                // fractions of the move): the later one wins (CloudSweep r51 t698, Maze r68 t99).
                if best.map_or(true, |(b, _)| h.dist <= b.dist) {
                    best = Some((h, HitKind::Wall(wall.is_oob)));
                }
            }
        }
        if !is_phasing {
            for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
                if self.prop_broken[prop_idx] || !prop.blocks_movement {
                    continue;
                }
                if let Some(h) = toi_cast_shape(px, py, r, dir_x, dir_y, max_dist, &prop.shape, wu_per) {
                    if best.map_or(true, |(b, _)| h.dist < b.dist) {
                        best = Some((h, HitKind::Prop(prop_idx)));
                    }
                }
            }
        }

        // Box2D b2TimeOfImpact circle-vs-circle cast subtracts 2.75 * b2_linearSlop (0.01375 wu).
        let player_cast_target_r = (r - DISC_CLASH_BOX2D_SLOP_WU / self.world_scale()).max(0.0);
        // Decoy.Init: a decoy's own casts look for obstacles only. So do a falling actor's (Actor.cs:980).
        let n_bodies = match self.decoy_turn {
            Some(_) => 0,
            None if self.players[idx].is_falling => 0,
            None if self.any_decoy() => 2 * NUM_PLAYERS,
            None => NUM_PLAYERS,
        };
        for j in 0..n_bodies {
            if j == idx {
                continue;
            }
            let (body, kind) = if j < NUM_PLAYERS {
                (&self.players[j], HitKind::Player(j))
            } else {
                (&self.decoys[j - NUM_PLAYERS].body, HitKind::Decoy(j - NUM_PLAYERS))
            };
            if !body.alive || body.no_body() {
                continue;
            }
            let ox = body.x;
            let oy = body.y;
            if let Some(h) = circle_cast_circle(
                px,
                py,
                r,
                dir_x,
                dir_y,
                max_dist,
                ox,
                oy,
                player_cast_target_r,
                false,
            ) {
                // A cast that travels: Box2D's own root finder decides where inside its tolerance
                // band it stops (13_r11_LevelMaze(003834) t471: bump normal 0.06 deg off with the
                // band's upper edge, which grew to 0.3 wu after two more bumps).
                let h = if h.dist > 0.0 {
                    match crate::geom::toi_cast_circle(px, py, r, dir_x, dir_y, max_dist, ox, oy, r, wu_per) {
                        Some(t) => t,
                        None => continue,
                    }
                } else {
                    h
                };
                if best.map_or(true, |(b, _)| h.dist < b.dist) {
                    best = Some((h, kind));
                }
            }
        }

        match best {
            Some((hit, HitKind::Player(other_idx))) => {
                // Trigger CollisionEnter2D on BOTH players with pre-collision snapshots (Actor.cs:991-996)
                let other_x = self.players[other_idx].x;
                let other_y = self.players[other_idx].y;
                let ddx = other_x - px;
                let ddy = other_y - py;
                let dl = (ddx * ddx + ddy * ddy).sqrt().max(1e-6);
                let other_nx = ddx / dl;
                let other_ny = ddy / dl;
                self.handle_player_player_collision(
                    idx,
                    other_idx,
                    hit.normal_x,
                    hit.normal_y,
                    other_nx,
                    other_ny,
                );
                // Actor.cs:1004: moveAmount = centroid - pos - moveAmount.normalized * 0.01f
                (
                    hit.centroid_x - px - dir_x * collide_eps,
                    hit.centroid_y - py - dir_y * collide_eps,
                )
            }
            // Actor.cs:997: the whole move goes through, past anything behind the decoy too
            Some((_, HitKind::Decoy(k))) => {
                let (ddx, ddy) = (self.decoys[k].body.x - px, self.decoys[k].body.y - py);
                let dl = ddx.hypot(ddy).max(1e-6);
                self.decoy_bumped(k, idx, ddx / dl, ddy / dl);
                (mv_x, mv_y)
            }
            Some((hit, HitKind::Prop(prop_idx))) => {
                if self.players[idx].dashing && self.arena.breakable_props[prop_idx].breaks_on_dash
                {
                    let (cx, cy, _) = self.arena.breakable_props[prop_idx]
                        .shape
                        .center_and_radius();
                    self.prop_broken[prop_idx] = true;
                    self.events.push(SimEvent {
                        event_type: "prop_break",
                        tick: self.tick,
                        killer_id: Some(idx as u8),
                        victim_id: None,
                        cause: Some("dash"),
                        x: cx,
                        y: cy,
                    });
                    return (mv_x, mv_y);
                }
                // Actor.CollisionEnter2D (Actor.cs:1145-1154): a stunned player shoved into a crate or a
                // pot at speed breaks it. The slide below then no longer meets it.
                let p = &self.players[idx];
                if p.stun_timer > 0.0 && p.vx.hypot(p.vy) > self.actor_speed_limit() * 0.66 {
                    let (cx, cy, _) = self.arena.breakable_props[prop_idx].shape.center_and_radius();
                    self.prop_broken[prop_idx] = true;
                    self.players[idx].vx *= 0.5;
                    self.players[idx].vy *= 0.5;
                    self.events.push(SimEvent {
                        event_type: "prop_break",
                        tick: self.tick,
                        killer_id: Some(idx as u8),
                        victim_id: None,
                        cause: Some("shove"),
                        x: cx,
                        y: cy,
                    });
                }
                self.pwd_on_obstacle_hit(idx);
                let out = if depth < 2 {
                    let vn = mv_x * hit.normal_x + mv_y * hit.normal_y;
                    let sx = mv_x - hit.normal_x * vn - dir_x * collide_eps;
                    let sy = mv_y - hit.normal_y * vn - dir_y * collide_eps;
                    self.collide_with_obstacles(idx, sx, sy, depth, dt)
                } else {
                    (0.0, 0.0)
                };
                self.players[idx].vx = out.0;
                self.players[idx].vy = out.1;
                out
            }
            Some((hit, HitKind::Wall(is_oob))) => {
                if is_phasing && is_oob {
                    self.reverse_dash(idx);
                    return (self.players[idx].vx, self.players[idx].vy);
                }
                self.pwd_on_obstacle_hit(idx);
                let out = if depth < 2 {
                    let vn = mv_x * hit.normal_x + mv_y * hit.normal_y;
                    let sx = mv_x - hit.normal_x * vn - dir_x * collide_eps;
                    let sy = mv_y - hit.normal_y * vn - dir_y * collide_eps;
                    self.collide_with_obstacles(idx, sx, sy, depth, dt)
                } else {
                    (0.0, 0.0)
                };
                self.players[idx].vx = out.0;
                self.players[idx].vy = out.1;
                out
            }
            None => (mv_x, mv_y),
        }
    }

    /// Actor.CollisionEnter2D for Player vs Player (Actor.cs:1165-1219), invoked for both sides.
    fn handle_player_player_collision(
        &mut self,
        a: usize,
        b: usize,
        a_nx: f32,
        a_ny: f32,
        b_nx: f32,
        b_ny: f32,
    ) {
        let a_vs = (self.players[a].vs_x, self.players[a].vs_y);
        let b_vs = (self.players[b].vs_x, self.players[b].vs_y);
        let a_dash = self.players[a].dashing;
        let b_dash = self.players[b].dashing;
        let a_ts = self.players[a].time_scaler;
        let b_ts = self.players[b].time_scaler;
        // Actor.cs:1171-1174: bumping a player credits them for 2.5 s unless a third player holds credit.
        for (me, other) in [(a, b), (b, a)] {
            let k = self.players[me].killer as usize;
            if k == me || k == other {
                self.set_killer(me, other, 2.5);
            }
            self.pwd_on_player_touch(me, other);
        }

        self.apply_single_player_collision(a, a_nx, a_ny, a_vs, b_vs, a_dash, b_dash, a_ts, b_ts);
        self.apply_single_player_collision(b, b_nx, b_ny, b_vs, a_vs, b_dash, a_dash, b_ts, a_ts);
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_single_player_collision(
        &mut self,
        idx: usize,
        nx: f32,
        ny: f32,
        self_vs: (f32, f32),
        other_vs: (f32, f32),
        self_dash: bool,
        other_dash: bool,
        self_ts: f32,
        other_ts: f32,
    ) {
        let d = self.world_scale();
        let reflect = |vx: f32, vy: f32| -> (f32, f32) {
            let dot = vx * nx + vy * ny;
            (vx - 2.0 * dot * nx, vy - 2.0 * dot * ny)
        };
        let self_slide = self.players[idx].slide_factor;
        if !self.players[idx].is_lunging {
            let (rx, ry) = reflect(self_vs.0, self_vs.1);
            self.players[idx].vx = rx * self_slide;
            self.players[idx].vy = ry * self_slide;
        }
        let (rel_rx, rel_ry) = reflect(self_vs.0 - other_vs.0, self_vs.1 - other_vs.1);
        let num = ((1.0 / self_ts) * other_ts).max((1.0 / other_ts) * self_ts);

        if !self_dash {
            if other_dash {
                self.stop_aiming(idx, self.players[idx].input_mag, self.players[idx].prev_throw_hold);
                self.stop_lunge(idx, true);
                let omag = (other_vs.0 * other_vs.0 + other_vs.1 * other_vs.1).sqrt();
                // Vector2.normalized of a dasher already stopped is zero: a push with no direction
                // (r12_LevelMarketplace t734, r106_LevelSquare t444).
                let (odx, ody) = if omag * d > 1e-5 {
                    (other_vs.0 / omag, other_vs.1 / omag)
                } else {
                    (0.0, 0.0)
                };
                // Actor.cs:1197: dashSpeed * 0.5f = 330 wu
                let push_wu = num * 660.0 * 0.5;
                self.start_pushback(idx, odx * push_wu, ody * push_wu, 0.19, 0.4);
            } else {
                self.players[idx].vx += other_vs.0 * num * self_slide;
                self.players[idx].vy += other_vs.1 * num * self_slide;
                self.start_pushback(idx, rel_rx * d, rel_ry * d, 0.2, 0.0);
            }
        } else if other_dash {
            self.start_pushback(idx, rel_rx * 0.75 * d, rel_ry * 0.75 * d, 0.2, 0.66);
        } else {
            let p = &mut self.players[idx];
            if p.dash_timer < p.dash_total_duration * 0.66 {
                p.dash_timer = p.dash_total_duration * 0.66;
            }
            p.vx = 0.0;
            p.vy = 0.0;
        }
    }

    // ---- Floor, WetFloor & Hazard Spatial Queries (LevelManager.cs & Actor.cs) ----

    #[inline]
    pub fn is_point_on_floor(&self, px: f32, py: f32) -> bool {
        if !self.arena.floor_shapes.is_empty() {
            self.arena
                .floor_shapes
                .iter()
                .any(|s| point_in_shape(px, py, s))
        } else {
            !self
                .arena
                .lethal_hazards
                .iter()
                .any(|h| h.kills_player && point_in_shape(px, py, &h.shape))
        }
    }

    /// LevelManager.IsPointOnSolidGround: some point of the body is over floor that is no trap floor.
    pub fn on_solid_ground(&self, px: f32, py: f32, radius: f32) -> bool {
        let diag = radius * std::f32::consts::FRAC_1_SQRT_2;
        let around = [(0.0, 0.0), (0.0, radius * 1.25), (diag, diag), (radius, 0.0), (diag, -diag), (0.0, -radius), (-diag, -diag), (-radius, 0.0), (-diag, diag)];
        around.iter().any(|&(x, y)| {
            let (dx, dy) = self.from_unity(x, y);
            // OverlapPoint gives the floor with the lowest z
            let top = self.arena.floor_shapes.iter().enumerate().filter(|(_, s)| point_in_shape(px + dx, py + dy, s)).min_by(|a, b| a.1.pos_z.total_cmp(&b.1.pos_z));
            top.is_some_and(|(i, _)| !self.arena.trap_floors.iter().any(|t| t.floor == i))
        })
    }

    #[inline]
    pub fn is_point_on_hazard(&self, px: f32, py: f32) -> bool {
        !self.is_point_on_floor(px, py)
    }

    #[inline]
    pub fn is_point_on_wet_floor(&self, px: f32, py: f32) -> bool {
        self.arena
            .wet_floor_shapes
            .iter()
            .any(|s| point_in_shape(px, py, s))
    }

    #[inline]
    fn overlap_circle_any_floor(&self, px: f32, py: f32, r: f32) -> bool {
        if !self.arena.floor_shapes.is_empty() {
            self.arena
                .floor_shapes
                .iter()
                .any(|s| overlap_circle_shape(px, py, r, s))
        } else {
            !self
                .arena
                .lethal_hazards
                .iter()
                .any(|h| h.kills_player && point_in_shape(px, py, &h.shape))
        }
    }

    #[inline]
    fn is_point_in_obstacle(&self, px: f32, py: f32) -> bool {
        for wall in &self.arena.solid_walls {
            if point_in_shape(px, py, wall) {
                return true;
            }
        }
        for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
            if !self.prop_broken[prop_idx]
                && prop.blocks_movement
                && point_in_shape(px, py, &prop.shape)
            {
                return true;
            }
        }
        false
    }

    /// A Unity world direction in the arena's axes (the arena is the level box, which can be turned).
    #[inline]
    fn from_unity(&self, x: f32, y: f32) -> (f32, f32) {
        let (c, s) = self.arena.unity_axes;
        (x * c - y * s, x * s + y * c)
    }

    /// LevelManager.HazardContactPoints (LevelManager.cs:1393-1422): 9-point footprint with north at
    /// `1.25 * r`. The points lie along the world's axes, not the level box's (r66_LevelBridges t151).
    pub fn hazard_contact_points(
        &self,
        px: f32,
        py: f32,
        radius: f32,
        include_obstacles: bool,
    ) -> u32 {
        let diag = radius * std::f32::consts::FRAC_1_SQRT_2;
        let at = |x: f32, y: f32| {
            let (dx, dy) = self.from_unity(x, y);
            (px + dx, py + dy)
        };
        let pts = [
            (px, py),
            at(0.0, radius * 1.25),
            at(diag, diag),
            at(radius, 0.0),
            at(diag, -diag),
            at(0.0, -radius),
            at(-diag, -diag),
            at(-radius, 0.0),
            at(-diag, diag),
        ];
        let mut count = 0u32;
        let mut center_off_floor = false;
        for (i, &(qx, qy)) in pts.iter().enumerate() {
            if !self.is_point_on_floor(qx, qy) {
                count += 1;
                if i == 0 {
                    center_off_floor = true;
                }
            }
            if include_obstacles && center_off_floor && i > 0 && self.is_point_in_obstacle(qx, qy) {
                count += 1;
            }
        }
        count
    }

    /// Actor.IsPositionOverHazard (Actor.cs:1585-1588): `HazardContactPoints(pos, 1.15 * r) > 8`.
    #[inline]
    pub fn is_position_over_hazard(&self, px: f32, py: f32) -> bool {
        self.hazard_contact_points(px, py, self.constants.movement.player_radius * 1.15, true) > 8
    }

    /// Actor.ActorWillMoveIntoHazard (Actor.cs:1595-1602).
    fn actor_will_move_into_hazard(&self, idx: usize) -> bool {
        let p = &self.players[idx];
        let r = self.constants.movement.player_radius;
        let dt = self.dt;
        let vmag = (p.vx * p.vx + p.vy * p.vy).sqrt();
        let (vnx, vny) = if vmag > 1e-6 {
            (p.vx / vmag, p.vy / vmag)
        } else {
            (0.0, 0.0)
        };
        self.hazard_contact_points(p.x + p.vx * dt, p.y + p.vy * dt, r * 0.95, false) > 0
            && self.hazard_contact_points(p.x, p.y, r * 0.95, true) < 8
            && self.is_position_over_hazard(p.x + vnx * r * 2.0, p.y + vny * r * 2.0)
    }

    /// Actor.IsDashSafeFromPosition (Actor.cs:2275-2382).
    #[allow(clippy::too_many_arguments)]
    pub fn is_dash_safe_from(
        &self,
        x: f32,
        y: f32,
        vx: f32,
        vy: f32,
        raw_dx: f32,
        raw_dy: f32,
        slide_factor: f32,
        drag: f32,
        dash_total_duration: f32,
        has_dtw: bool,
        rider_of: Option<u8>,
    ) -> bool {
        let dlen = (raw_dx * raw_dx + raw_dy * raw_dy).sqrt();
        let (dir_x, dir_y) = if dlen > 1e-6 {
            (raw_dx / dlen, raw_dy / dlen)
        } else {
            (0.0, 0.0)
        };
        if slide_factor < 1.0 {
            return false;
        }
        let d = self.world_scale();
        let dt = self.dt;
        let r = self.constants.movement.player_radius;
        let dash_dist_invuln = DASH_DIST_INVULN_WU / d;
        let dash_dist = DASH_DIST_WU / d;
        let drag_pow =
            (1.0 - drag * dt).clamp(0.0, 1.0).powf(dash_total_duration / dt) * 0.8;
        let carry_x = vx * drag_pow;
        let carry_y = vy * drag_pow;
        let mut v2x = x + dir_x * dash_dist_invuln + carry_x;
        let mut v2y = y + dir_y * dash_dist_invuln + carry_y;
        let mut v3x = x + dir_x * dash_dist + carry_x;
        let mut v3y = y + dir_y * dash_dist + carry_y;
        let (fsx, fsy) = self.dash_floor_shift(x, y, (v2x, v2y), (v3x, v3y), rider_of, dash_total_duration);
        v2x += fsx;
        v2y += fsy;
        v3x += fsx;
        v3y += fsy;

        let cast_dist = ((v3x - x).powi(2) + (v3y - y).powi(2)).sqrt();
        // The same Box2D cast as movement: a player leaning on a tree does not hit it at once (r87_LevelMist t283).
        if let Some(hit) = self.toi_cast_obstacles_only(x, y, r, dir_x, dir_y, cast_dist) {
            if !has_dtw {
                if !self.is_point_on_floor(hit.point_x, hit.point_y)
                    || !self.is_point_on_floor(
                        hit.point_x - dir_x / d,
                        hit.point_y - dir_y / d,
                    )
                {
                    return false;
                }
                let vmag = (vx * vx + vy * vy).sqrt();
                let (vnx, vny) = if vmag > 1e-6 {
                    (vx / vmag, vy / vmag)
                } else {
                    (0.0, 0.0)
                };
                let lerp_x = (-hit.normal_x + vnx) * 0.5;
                let lerp_y = (-hit.normal_y + vny) * 0.5;
                let v4x = v2x - x;
                let v4y = v2y - y;
                let v5x = hit.point_x - lerp_x * r * 1.05;
                let v5y = hit.point_y - lerp_y * r * 1.05;
                let v6x = v5x - x;
                let v6y = v5y - y;
                let v7x = v4x - v6x;
                let v7y = v4y - v6y;
                let dot = v7x * hit.normal_x + v7y * hit.normal_y;
                let v8x = v7x - hit.normal_x * dot;
                let v8y = v7y - hit.normal_y * dot;
                let v8len = (v8x * v8x + v8y * v8y).sqrt();
                v2x = v5x + v8x;
                v2y = v5y + v8y;
                if v8len > 1e-6 {
                    v3x = v2x + (v8x / v8len) * (dash_dist - dash_dist_invuln);
                    v3y = v2y + (v8y / v8len) * (dash_dist - dash_dist_invuln);
                } else {
                    v3x = v2x;
                    v3y = v2y;
                }
            }
        }
        let mid_x = (v2x + v3x) * 0.5;
        let mid_y = (v2y + v3y) * 0.5;
        !self.is_position_over_hazard(v2x, v2y)
            && !self.is_position_over_hazard(mid_x, mid_y)
            && !self.is_position_over_hazard(v3x, v3y)
    }

    /// Actor.IsDashSafe (Actor.cs:2270-2273).
    fn is_dash_safe(&self, idx: usize, dir_x: f32, dir_y: f32) -> bool {
        let p = &self.players[idx];
        self.is_dash_safe_from(
            p.x,
            p.y,
            p.vx,
            p.vy,
            dir_x,
            dir_y,
            p.slide_factor,
            p.drag,
            p.dash_total_duration,
            p.has_powerup(PowerUpKind::DashThroughWalls),
            p.floor,
        )
    }

    /// Public parity-harness helper: `!Actor.IsDashSafeFromPosition` evaluated from explicit `(x, y, vx, vy)`.
    pub fn dash_is_unsafe(&self, x: f32, y: f32, vx: f32, vy: f32, dx: f32, dy: f32) -> bool {
        !self.is_dash_safe_from(
            x,
            y,
            vx,
            vy,
            dx,
            dy,
            1.0,
            self.base_drag(),
            self.constants.dash.duration_s,
            false,
            None,
        )
    }

    /// Actor.IsLungeSafe (Actor.cs:2492-2505).
    fn is_lunge_safe(&self, idx: usize, dir_x: f32, dir_y: f32) -> bool {
        let p = &self.players[idx];
        let attack_dist = ATTACK_DIST_WU / self.world_scale();
        let mut best_t = attack_dist;
        for wall in &self.arena.solid_walls {
            if let Some(t) = ray_shape_dist(p.x, p.y, dir_x, dir_y, best_t, wall) {
                if t < best_t {
                    best_t = t;
                }
            }
        }
        let tx = p.x + dir_x * best_t;
        let ty = p.y + dir_y * best_t;
        !self.is_position_over_hazard(tx, ty)
    }

    /// Actor.GetHazardNormal (Actor.cs:1561-1583): 16-sample circle around `pos`.
    fn get_hazard_normal(&self, px: f32, py: f32, radius: f32, circle_r: f32) -> (f32, f32, u32) {
        let mut hits = 0u32;
        let mut acc_x = 0.0f32;
        let mut acc_y = 0.0f32;
        for i in 0..16 {
            // `float num2 = 360 / num` divides integers: the step is 22 degrees, not 22.5
            let deg = -90.0 + 22.0 * (i as f32);
            let rad = deg.to_radians();
            let (ox, oy) = self.from_unity(radius * rad.cos(), radius * rad.sin());
            let sx = px + ox;
            let sy = py + oy;
            if !self.overlap_circle_any_floor(sx, sy, circle_r) {
                acc_x += px - sx;
                acc_y += py - sy;
                hits += 1;
            }
        }
        let mag = (acc_x * acc_x + acc_y * acc_y).sqrt();
        if mag <= 1e-6 {
            (0.0, 0.0, hits)
        } else {
            (acc_x / mag, acc_y / mag, hits)
        }
    }

    /// Player.SlowDownForHazards (Player.cs:911-940): active when `edge_assist > 0` (human players).
    fn slow_down_for_hazards(&self, idx: usize, mv_x: f32, mv_y: f32, dt: f32) -> (f32, f32) {
        let p = &self.players[idx];
        if p.edge_assist <= 0.0 || p.dashing || p.stun_timer > 0.0 {
            return (mv_x, mv_y);
        }
        let r = self.constants.movement.player_radius;
        let mut probe_x = p.x;
        let mut probe_y = p.y;
        if p.edge_assist < 0.95 {
            probe_x += mv_x * dt * 0.5;
            probe_y += mv_y * dt * 0.5;
        }
        let (hnx, hny, hits) = self.get_hazard_normal(probe_x, probe_y, r * 1.5, r * 0.4);
        let dot = hnx * mv_x + hny * mv_y;
        if (hnx == 0.0 && hny == 0.0) || dot >= 0.0 {
            return (mv_x, mv_y);
        }
        let mut out_x = mv_x;
        let mut out_y = mv_y;
        if p.edge_assist >= 0.95 && self.is_point_on_hazard(probe_x, probe_y) {
            let mut move_force = if p.disarmed {
                self.walk_force_unarmed()
            } else {
                self.walk_force_armed()
            };
            if p.has_powerup(PowerUpKind::Caffeinated) {
                move_force *= self.constants.powerups.caffeinated.move_speed_multiplier;
            }
            if p.is_aiming || p.retrieve_charge > 0.0 {
                move_force = 0.0;
            }
            out_x += hnx * move_force * dt * 0.25;
            out_y += hny * move_force * dt * 0.25;
        }
        let num = if p.edge_assist <= 0.95 {
            p.edge_assist * (hits.clamp(1, 5) as f32 / 5.0)
        } else {
            p.edge_assist
        };
        (out_x - dot * hnx * num, out_y - dot * hny * num)
    }

    fn hazard_kind_at(&self, px: f32, py: f32) -> &'static str {
        if let Some(cloud) = self.arena.is_cloud {
            return if cloud { "cliff" } else { "water" };
        }
        for h in &self.arena.lethal_hazards {
            if h.kills_player && point_in_shape(px, py, &h.shape) {
                if h.kind == "cliff" {
                    return "cliff";
                }
                return "water";
            }
        }
        "water"
    }

    /// Actor.StartFall + Player.StartFall (Actor.cs:2898-2937, Player.cs:3734-3740).
    fn start_fall(&mut self, idx: usize, move_mag: f32, throw_held: bool) {
        let d = self.world_scale();
        let speed_limit = self.actor_speed_limit();
        let px = self.players[idx].x;
        let py = self.players[idx].y;
        let vs_x = self.players[idx].vs_x;
        let vs_y = self.players[idx].vs_y;
        let vs_mag = (vs_x * vs_x + vs_y * vs_y).sqrt();
        let (vsn_x, vsn_y) = if vs_mag > 1e-6 {
            (vs_x / vs_mag, vs_y / vs_mag)
        } else {
            (0.0, 0.0)
        };
        let back_over = self.is_position_over_hazard(px - vsn_x / d, py - vsn_y / d);
        let fwd_over = self.is_position_over_hazard(px + vsn_x * (2.0 / d), py + vsn_y * (2.0 / d));
        let is_cliff = self.hazard_kind_at(px, py) == "cliff";

        let ride = self.players[idx].floor.map(|f| self.floors[f as usize].vel);
        {
            let p = &mut self.players[idx];
            if let Some((fx, fy)) = ride {
                // Actor.cs:2903-2909: falling off a moving floor keeps some of its motion, unclamped
                let (fm, vm) = (fx.hypot(fy), p.vx.hypot(p.vy));
                let k = if fm > 1e-5 && vm > 1e-5 { ((fx * p.vx + fy * p.vy) / (fm * vm)).clamp(0.0, 1.0) } else { 0.0 };
                p.vx += fx * 12.0 * k * p.slide_factor;
                p.vy += fy * 12.0 * k * p.slide_factor;
            } else if !back_over && fwd_over {
                let vmag = (p.vx * p.vx + p.vy * p.vy).sqrt();
                if vmag > 1e-6 {
                    p.vx = (p.vx / vmag) * speed_limit * 0.6;
                    p.vy = (p.vy / vmag) * speed_limit * 0.6;
                }
            } else {
                clamp_magnitude(&mut p.vx, &mut p.vy, speed_limit * 0.33);
            }
            p.fall_timer = 0.0;
            p.slide_factor = 1.0;
            p.is_falling = true;
            p.fall_duration = if is_cliff {
                FALL_DURATION_CLIFF_S
            } else {
                FALL_DURATION_WATER_S
            };
        }
        let (dx, dy) = self.from_unity(0.0, -1.0);
        self.rotate_snap_to(idx, dx, dy);
        self.stop_aiming(idx, move_mag, throw_held);
    }

    /// LevelManager.GetRandomPointInLevelBounds, in arena units (`d` = world units per arena unit).
    fn sudden_death_target(&mut self, d: f32) -> (f32, f32) {
        let b = self.live_bounds.clone();
        let (hz_r, ob_r) = (3.0 / d, 1.0 / d);
        let mut p = (0.5 * (b.min_x + b.max_x), 0.5 * (b.min_y + b.max_y));
        for _ in 0..8 {
            let x = self.rng.gen_range(b.min_x..=b.max_x);
            let y = self.rng.gen_range(b.min_y..=b.max_y);
            p = (x, y);
            let near_hazard = self.is_point_on_hazard(x, y)
                || (0..8).any(|k| {
                    let a = k as f32 * std::f32::consts::FRAC_PI_4;
                    self.is_point_on_hazard(x + hz_r * a.cos(), y + hz_r * a.sin())
                });
            if !near_hazard && !self.overlaps_any_solid_wall(x, y, ob_r) {
                return p;
            }
        }
        p
    }

    fn overlaps_any_solid_wall(&self, px: f32, py: f32, r: f32) -> bool {
        for wall in &self.arena.solid_walls {
            if circle_shape_mtv(px, py, r, wall).is_some() {
                return true;
            }
        }
        false
    }

    fn overlaps_any_solid_or_prop(&self, px: f32, py: f32, r: f32) -> bool {
        if self.overlaps_any_solid_wall(px, py, r) {
            return true;
        }
        for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
            if !self.prop_broken[prop_idx]
                && prop.blocks_movement
                && circle_shape_mtv(px, py, r, &prop.shape).is_some()
            {
                return true;
            }
        }
        false
    }

    fn overlaps_any_oob_wall(&self, px: f32, py: f32, r: f32) -> bool {
        for wall in &self.arena.solid_walls {
            if wall.is_oob && overlap_circle_shape(px, py, r, wall) {
                return true;
            }
        }
        false
    }

    /// World `pd` position of `MeleeCollider` / `DisarmCollider` transform (`Player.prefab` localPosition.y).
    #[inline]
    fn attack_collider_pos(&self, attacker_idx: usize, is_disarm: bool) -> (f32, f32) {
        let p = &self.players[attacker_idx];
        let y_off = (if is_disarm { 0.19000053 } else { 0.24 }) * 1.33 / self.world_scale();
        (p.x + p.facing.cos() * y_off, p.y + p.facing.sin() * y_off)
    }

    /// Transform `Player.prefab` 9-vertex `MeleeCollider` or `DisarmCollider` into world `pd` space.
    #[inline]
    fn attack_polygon_world_verts(&self, attacker_idx: usize, is_disarm: bool) -> [(f32, f32); 9] {
        let p = &self.players[attacker_idx];
        self.attack_polygon_world_verts_at(p.x, p.y, p.facing, is_disarm)
    }

    fn attack_polygon_world_verts_at(
        &self,
        px: f32,
        py: f32,
        facing: f32,
        is_disarm: bool,
    ) -> [(f32, f32); 9] {
        let d = self.world_scale();
        let fx = facing.cos();
        let fy = facing.sin();
        // Right vector (+90° CW from forward) so local (+X right, +Y forward) matches Unity transform.right/up
        let rx = fy;
        let ry = -fx;
        let (sx, sy, y_off) = if is_disarm {
            (1.15 * 1.33 / d, 1.15 * 1.33 / d, 0.19000053 * 1.33 / d)
        } else {
            (1.5 * 1.33 / d, 1.9 * 1.33 / d, 0.24 * 1.33 / d)
        };
        let mut verts = [(0.0f32, 0.0f32); 9];
        for i in 0..9 {
            let (raw_x, raw_y) = RAW_MELEE_VERTS[i];
            let lx = raw_x * sx;
            let ly = y_off + raw_y * sy;
            verts[i] = (px + lx * rx + ly * fx, py + lx * ry + ly * fy);
        }
        verts
    }

    // ---------------------------------------------------------------------------------------
    // LevelMaze dynamic geometry: MovingObstacle, Switch, Teleportal
    // ---------------------------------------------------------------------------------------

    fn moving_wall_index_of(&self, wall_index: usize) -> Option<usize> {
        self.arena.moving_walls.iter().position(|m| m.wall_index == wall_index)
    }

    /// MovingObstacle.ToggleTargetPosition (non-spring): reverse mid-move, else advance.
    fn toggle_moving_wall(&mut self, mi: usize, owner: Option<u8>) {
        let n = self.arena.moving_walls[mi].positions.len();
        let st = &mut self.moving_walls[mi];
        if st.phase == crate::state::WallPhase::SpringPausing {
            // MovingObstacle.cs:371: a switch hit during the pause sends it back at once, at full speed
            st.phase = crate::state::WallPhase::Moving;
            st.phase_timer = self.keeper_time;
            st.owner = owner;
            st.springing_back = false;
            return;
        }
        st.start = self.arena.moving_walls[mi].positions[st.pos_index];
        st.springing_back = false;
        let in_motion = matches!(st.phase, crate::state::WallPhase::Moving | crate::state::WallPhase::PreMoving);
        if in_motion && !st.reverse && n > 1 {
            st.pos_index = (st.pos_index + n - 1) % n;
            st.reverse = true;
        } else {
            st.pos_index = (st.pos_index + 1) % n;
            st.reverse = false;
        }
        st.target = self.arena.moving_walls[mi].positions[st.pos_index];
        st.move_percent = if in_motion && n > 1 { 1.0 - st.move_percent } else { 0.0 };
        st.phase = crate::state::WallPhase::PreMoving;
        st.phase_timer = self.keeper_time;
        st.owner = owner;
    }

    /// Switch.Activate: toggle every target wall, start the cooldown.
    fn activate_switch(&mut self, si: usize, owner: Option<u8>) {
        let targets = self.arena.switches[si].targets.clone();
        for mi in targets {
            if mi < self.moving_walls.len() {
                self.toggle_moving_wall(mi, owner);
            }
        }
        for ri in self.arena.switches[si].rot_targets.clone() {
            self.toggle_rotator(ri, owner);
        }
        for fi in self.arena.switches[si].floor_targets.clone() {
            self.toggle_reactive_floor(fi, owner);
        }
        self.switch_used[si] = self.arena.switches[si].one_shot;
        self.switch_cd[si] = self.arena.switches[si].cooldown;
    }

    fn switch_line_of_sight(&self, si: usize, x: f32, y: f32) -> bool {
        let sw = &self.arena.switches[si];
        !self.switch_used[si] && !self.segment_blocked_by_wall(sw.x, sw.y, x, y)
    }

    /// Wall `wi` as Box2D sees it during a disc's MoveProjectile: the pre-move pose until a squish
    /// push calls Physics2D.SyncTransforms (Projectile.cs:328), this tick's post-move pose after.
    fn disc_wall_shape(&self, wi: usize, synced: bool) -> std::borrow::Cow<'_, crate::config::Shape> {
        let w = &self.arena.solid_walls[wi];
        if synced {
            if let Some(ri) = self.arena.rotators.iter().position(|r| r.wall_index == wi) {
                return std::borrow::Cow::Owned(self.rotator_synced_shape(ri));
            }
            if let Some(i) = self.arena.path_movers.iter().position(|p| p.wall_index == wi) {
                return std::borrow::Cow::Owned(self.path_shape(i));
            }
            if let Some(mi) = self.moving_wall_index_of(wi) {
                let (vx, vy) = self.moving_wall_next_vel(mi, self.dt);
                if vx != 0.0 || vy != 0.0 {
                    if let Some((cx, cy)) = w.center() {
                        let mut sh = w.clone();
                        sh.set_center(cx + vx * self.dt, cy + vy * self.dt);
                        return std::borrow::Cow::Owned(sh);
                    }
                }
            }
        }
        std::borrow::Cow::Borrowed(w)
    }

    /// The velocity MovingObstacle.FixedUpdate will give wall `mi` this tick (it runs before the
    /// discs' FixedUpdate in the game, after them here). Mirrors step_dynamic_geometry, no side effects.
    fn moving_wall_next_vel(&self, mi: usize, dt: f32) -> (f32, f32) {
        use crate::state::WallPhase;
        let m = &self.arena.moving_walls[mi];
        let st = &self.moving_walls[mi];
        let upd = self.frame_dt();
        if st.phase == WallPhase::PreMoving {
            if (self.keeper_time + upd) - st.phase_timer < m.pre_move_dur {
                return (0.0, 0.0);
            }
        } else if st.phase == WallPhase::SpringPausing {
            if (self.keeper_time + upd) - st.phase_timer < m.spring_pause_dur {
                return (0.0, 0.0);
            }
        } else if st.phase != WallPhase::Moving {
            return (0.0, 0.0);
        }
        let Some((ox, oy)) = self.arena.solid_walls[m.wall_index].center() else { return (0.0, 0.0) };
        let (nx, ny) = if st.move_percent < 1.0 {
            let dur = if st.springing_back { m.spring_wind_back_dur } else { m.move_dur };
            let t = ((st.move_percent as f64 + dt as f64 / dur as f64) as f32).clamp(0.0, 1.0);
            let e = if st.reverse { 1.0 - (std::f32::consts::FRAC_PI_2 * t).cos() } else { (std::f32::consts::FRAC_PI_2 * t).sin() };
            (st.start.0 + (st.target.0 - st.start.0) * e, st.start.1 + (st.target.1 - st.start.1) * e)
        } else {
            st.target
        };
        ((nx - ox) / dt, (ny - oy) / dt)
    }

    /// MovingObstacle.FixedUpdate for every wall, plus switch cooldowns and teleport locks.
    fn step_dynamic_geometry(&mut self, dt: f32, update_dt: f32) {
        // Switch.Update counts cooldownTimer down in Time.deltaTime (Switch.cs:72-74), and 0.5 s is
        // 30 frames to within float noise: 13_r22_LevelMaze t181 reads -6.6e-7 on the 30th frame
        // and a disc entering on that physics step flips it; 30 fixed steps leave +2e-5.
        let cd_step = if self.update_dt_estimated { dt } else { update_dt };
        for c in self.switch_cd.iter_mut() {
            if *c > 0.0 {
                *c -= cd_step;
            }
        }
        // (counted in rendered frames: a physics step without one before it doesn't advance them)
        if self.update_dt_estimated || update_dt > 0.0 {
            for p in self.players.iter_mut().chain(self.decoys.iter_mut().map(|d| &mut d.body)) {
                p.teleport_lock = p.teleport_lock.saturating_sub(1);
            }
            for b in self.boomerangs.iter_mut() {
                b.teleport_lock = b.teleport_lock.saturating_sub(1);
            }
        }
        self.keeper_time += update_dt;
        use crate::state::WallPhase;
        let mut moves: Vec<(usize, f32, f32)> = Vec::new();
        for mi in 0..self.moving_walls.len() {
            let (move_dur, pre_dur, pause_dur, back_dur, wi) = {
                let m = &self.arena.moving_walls[mi];
                (m.move_dur, m.pre_move_dur, m.spring_pause_dur, m.spring_wind_back_dur, m.wall_index)
            };
            let st = &mut self.moving_walls[mi];
            if st.phase == WallPhase::SpringPausing {
                if self.keeper_time - st.phase_timer < pause_dur {
                    st.vel = (0.0, 0.0);
                    continue;
                }
                st.phase = WallPhase::Moving;
            }
            let move_dur = if st.springing_back { back_dur } else { move_dur };
            if st.phase == WallPhase::PreMoving {
                // TimeKeeper.TimeSince(toggleTimestamp) >= preMoveDur on the f32 Update clock. The
                // elapsed time counts Update deltaTime from the toggle tick on (= 0.5 - the switch's
                // cooldown); all 78 toggles in recordings that log Time.time match this exactly.
                if self.keeper_time - st.phase_timer < pre_dur {
                    st.vel = (0.0, 0.0);
                    continue;
                }
                st.phase = WallPhase::Moving;
            }
            if st.phase != WallPhase::Moving {
                continue;
            }
            let Some((ox, oy)) = self.arena.solid_walls[wi].center() else { continue };
            let (nx, ny);
            if st.move_percent < 1.0 {
                // MovingObstacle.cs:277 adds fixedDeltaTime / moveDur in double, then stores f32
                // (r3_LevelMaze t232: 0.99999994, one more Moving tick, not 1.0).
                st.move_percent = (st.move_percent as f64 + dt as f64 / move_dur as f64) as f32;
                let t = st.move_percent.clamp(0.0, 1.0);
                let e = if st.reverse {
                    1.0 - (std::f32::consts::FRAC_PI_2 * t).cos() // Easing.EaseIn
                } else {
                    (std::f32::consts::FRAC_PI_2 * t).sin() // Easing.EaseOut
                };
                nx = st.start.0 + (st.target.0 - st.start.0) * e;
                ny = st.start.1 + (st.target.1 - st.start.1) * e;
            } else {
                nx = st.target.0;
                ny = st.target.1;
                st.phase = WallPhase::Static;
                st.reverse = false;
                let m = &self.arena.moving_walls[mi];
                if m.is_spring && !st.springing_back && st.pos_index == 1 {
                    // ToggleTargetPosition(moveOwner, springBack: true): pause, then wind back
                    st.start = m.positions[1];
                    st.pos_index = 0;
                    st.target = m.positions[0];
                    st.move_percent = 0.0;
                    st.phase = WallPhase::SpringPausing;
                    st.phase_timer = self.keeper_time;
                    st.springing_back = true;
                }
            }
            st.vel = ((nx - ox) / dt, (ny - oy) / dt);
            moves.push((wi, nx, ny));
        }
        if !moves.is_empty() {
            self.break_props_under_walls(&moves);
            let arena = std::sync::Arc::make_mut(&mut self.arena);
            for (wi, nx, ny) in moves {
                arena.solid_walls[wi].set_center(nx, ny);
            }
        }
        self.place_paths(true);
        self.step_rotators(dt, false);
    }

    /// MovingObstacle.FixedUpdate: Interact() with every InteractiveObstacle its collider overlaps, which
    /// breaks crates and pots in a sliding wall's path. The overlap test sees the pose before this
    /// step's move (transforms aren't synced yet).
    pub(crate) fn break_props_under_walls(&mut self, moves: &[(usize, f32, f32)]) {
        let skin = 0.02 / self.world_scale();
        for &(wi, _, _) in moves {
            for pi in 0..self.arena.breakable_props.len() {
                if self.prop_broken[pi] {
                    continue;
                }
                let (w, p) = (&self.arena.solid_walls[wi], &self.arena.breakable_props[pi].shape);
                if crate::geom::shapes_overlap(w, p, skin) {
                    let (x, y, _) = p.center_and_radius();
                    self.prop_broken[pi] = true;
                    self.events.push(SimEvent {
                        event_type: "prop_break",
                        tick: self.tick,
                        killer_id: None,
                        victim_id: None,
                        cause: Some("moving_wall"),
                        x,
                        y,
                    });
                }
            }
        }
    }

    /// Switch.OnTriggerEnter2D from an active MeleeCollider/DisarmCollider, then Player.FlipSwitch
    /// (StopLunge; velocity += Reflect(velocity * 1.5, dir_to_switch)).
    /// `swing_live`: (slash, disarm) active at tick start, before this tick's melee hits. A swing
    /// started this tick isn't live yet (phase 0 < windup): its collider reaches Box2D next step.
    /// Bit per switch whose 2x2 wu trigger box overlaps a Melee (or Disarm) polygon posed at
    /// (x, y, facing): the same test as `step_switch_melee_triggers`. Parity loader: seeds
    /// `slash_switch_mask` for recordings without a trigger log.
    pub fn attack_switch_overlap_mask_at(&self, x: f32, y: f32, facing: f32, is_disarm: bool) -> u8 {
        let verts = self.attack_polygon_world_verts_at(x, y, facing, is_disarm);
        let skin = 0.02 / self.world_scale();
        let mut mask = 0u8;
        for si in 0..self.arena.switches.len().min(8) {
            if let crate::config::ShapeKind::Obb { cx, cy, half_w, half_h, cos_a, sin_a } = &self.arena.switches[si].shape.kind {
                let mut c = [(0.0f32, 0.0f32); 4];
                for (k, (sx, sy)) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].iter().enumerate() {
                    let (dx, dy) = (sx * half_w, sy * half_h);
                    c[k] = (cx + cos_a * dx - sin_a * dy, cy + sin_a * dx + cos_a * dy);
                }
                if crate::geom::convex_polygons_within(&verts, &c, skin) {
                    mask |= 1u8 << si;
                }
            }
        }
        mask
    }

    fn step_switch_melee_triggers(&mut self, swing_live: &[(bool, bool); NUM_PLAYERS], player_mask: u8) {
        for idx in 0..NUM_PLAYERS {
            let (armed, disarm) = swing_live[idx];
            if player_mask & (1u8 << idx) == 0 {
                continue;
            }
            if (!armed && !disarm) || !self.players[idx].alive {
                continue;
            }
            for si in 0..self.arena.switches.len().min(8) {
                // Switch trigger: its 2x2 wu BoxCollider2D vs the Melee/Disarm PolygonCollider2D.
                let corners = match &self.arena.switches[si].shape.kind {
                    crate::config::ShapeKind::Obb { cx, cy, half_w, half_h, cos_a, sin_a } => {
                        let mut c = [(0.0f32, 0.0f32); 4];
                        for (k, (sx, sy)) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].iter().enumerate() {
                            let (dx, dy) = (sx * half_w, sy * half_h);
                            c[k] = (cx + cos_a * dx - sin_a * dy, cy + sin_a * dx + cos_a * dy);
                        }
                        c
                    }
                    _ => continue,
                };
                let verts = self.attack_polygon_world_verts(idx, !armed);
                // Box2D polygon skin: b2_polygonRadius = 0.01 wu per Polygon/BoxCollider2D (0.02 wu combined).
                let skin = 0.02 / self.world_scale();
                let hit = crate::geom::convex_polygons_within(&verts, &corners, skin);
                let bit = 1u8 << si;
                let touched_before = self.players[idx].slash_switch_mask & bit != 0;
                // Box2D OnTriggerEnter2D is enter-only: entering a switch while it is still on
                // cooldown marks it touched and does not re-fire once cooldown expires while staying inside
                // (Maze r4 t449->451..461).
                if hit {
                    self.players[idx].slash_switch_mask |= bit;
                } else {
                    self.players[idx].slash_switch_mask &= !bit;
                    continue;
                }
                if touched_before {
                    continue;
                }
                let (px, py) = (self.players[idx].x, self.players[idx].y);
                // Switch.cs:169 activates (cooldown and its own raycast permitting). Player.FlipSwitch's
                // bounce has no cooldown check (r5_LevelMaze t553: lunge stops, walls stay Static), but an
                // unarmed swing needs a clear line from the DisarmCollider to the switch's transform
                // (DisarmCollider.cs:17; MeleeCollider's version of that test always passes). Maze's
                // switches sit inside walls, so unarmed flips there never bounce; LevelMoving's do.
                if self.switch_cd[si] <= 0.0 && self.switch_line_of_sight(si, px, py) {
                    self.activate_switch(si, Some(idx as u8));
                }
                if !armed {
                    let (cx, cy) = self.attack_collider_pos(idx, true);
                    let sw = &self.arena.switches[si];
                    let dz = (sw.z + 0.25) / self.world_scale();
                    if self.segment_blocked_by_wall_z(cx, cy, sw.x, sw.y, dz) {
                        continue;
                    }
                }
                // Player.FlipSwitch -> StopLunge() with its default reduceVelocity = true
                // (r50_LevelMaze t107: 39.6 wu/s lunge -> 5.5 wu/s after the flip).
                self.stop_lunge(idx, true);
                let (sx, sy) = (self.arena.switches[si].x, self.arena.switches[si].y);
                let (dx, dy) = (sx - px, sy - py);
                // Player.FlipSwitch normalizes the Vector3 position difference, z included (player at
                // z -0.25, switch transform 1.0 wu away in z), then reflects off the truncated 2D
                // part, so the normal is shorter than 1 (r2_LevelMaze t104: exact to 1.5e-6 wu/s).
                let dz = (self.arena.switches[si].z + 0.25) / self.world_scale();
                let l = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                let (nx, ny) = (dx / l, dy / l);
                let p = &mut self.players[idx];
                let (vx, vy) = (p.vx * 1.5, p.vy * 1.5);
                let dot = vx * nx + vy * ny;
                p.vx += (vx - 2.0 * dot * nx) * p.slide_factor;
                p.vy += (vy - 2.0 * dot * ny) * p.slide_factor;
            }
        }
    }

    /// Bit per switch whose trigger box a disc at (x, y) overlaps: the disc's 0.7125 wu trigger
    /// circle vs the switch box, +0.01 wu Box2D polygon skin (fits the recorded flip ticks).
    fn switch_touch_at(&self, x: f32, y: f32) -> u8 {
        let r = (DISC_TRIGGER_R_WU + 0.01) / self.world_scale();
        let mut touch = 0u8;
        for si in 0..self.arena.switches.len().min(8) {
            let (sdist, _, _, _, _) = signed_distance_shape(x, y, &self.arena.switches[si].shape);
            if sdist < r {
                touch |= 1 << si;
            }
        }
        touch
    }

    /// Switch.OnTriggerEnter2D from a Projectile: flips when the disc isn't travelling along the
    /// switch's up axis (dot < 0.1).
    /// `state`: the disc's state at that contact, before its own FixedUpdate may drop it (r80_LevelMoving t206).
    fn check_disc_switch_trigger(&mut self, b_idx: usize, state: BoomerangState, px: f32, py: f32, vs_x: f32, vs_y: f32) {
        let mut b = self.boomerangs[b_idx];
        b.state = state;
        b.x = px;
        b.y = py;
        let prev = b.switch_touch;
        // One lying on the ground is on the Collectables layer, which switches don't see: called back from
        // beside a switch it enters it anew (LevelCircleMaze r2 t458).
        let touch = if b.state == BoomerangState::Dropped { 0 } else { self.switch_touch_at(b.x, b.y) };
        self.boomerangs[b_idx].switch_touch = touch;
        // Discs that were knocked loose (never thrown since landing) don't flip switches.
        if !matches!(b.state, BoomerangState::Throwing | BoomerangState::Returning | BoomerangState::Free)
            || b.projectile_started_dropped
        {
            return;
        }
        for si in 0..self.arena.switches.len().min(8) {
            // OnTriggerEnter2D only: a disc still touching from an earlier contact can't flip it.
            if touch & (1 << si) == 0 || prev & (1 << si) != 0 || self.switch_cd[si] > 0.0 {
                continue;
            }
            if !self.switch_line_of_sight(si, b.x, b.y) {
                continue;
            }
            let (ux, uy) = self.arena.switches[si].up;
            let m = (vs_x * vs_x + vs_y * vs_y).sqrt();
            let along = if m > 1e-6 { (vs_x * ux + vs_y * uy) / m } else { 1.0 };
            let owner = b.owner_id as usize;
            // Switch.cs:176: flip when moving against switch.up (dot < 0.1) OR when a Throwing
            // disc is still within 3 * projectileColliderRadius (1.5 wu, 3D Vector3 magnitude)
            // of its owner. Thrown discs spawn at z = -0.75 wu relative to z = 0 players
            // (Player.cs:1669), so dz = 0.75 wu enters the 3D magnitude (explaining r43 t133:
            // 2D dist 1.444 wu -> 3D dist 1.627 >= 1.5 wu, while Maze r1 t1560 / r2 t1194 / r2 t646
            // have 2D dist 0.773 / 0.539 / 0.129 wu -> 3D dist < 1.5 wu).
            let near_owner = b.state == BoomerangState::Throwing
                && owner < NUM_PLAYERS
                && self.players[owner].alive
                && {
                    let d = self.world_scale();
                    let dx_wu = (b.x - self.players[owner].x) * d;
                    let dy_wu = (b.y - self.players[owner].y) * d;
                    let dz_wu = -0.75f32;
                    (dx_wu * dx_wu + dy_wu * dy_wu + dz_wu * dz_wu) < (1.5f32 * 1.5f32)
                };
            if along < 0.1 || near_owner {
                self.activate_switch(si, if owner < NUM_PLAYERS { Some(owner as u8) } else { None });
            }
        }
    }

    /// Teleportal: CircleCast along this tick's move; on a hit, jump to
    /// exit + exit.up * (radius + exit.thickness) and keep moving from there.
    fn teleport_target(&self, x: f32, y: f32, r: f32, mx: f32, my: f32) -> Option<(usize, f32, f32)> {
        let len = (mx * mx + my * my).sqrt();
        let d = self.world_scale();
        for (i, tp) in self.arena.teleportals.iter().enumerate() {
            // Actor.CheckForCollisions (Actor.cs:941): a CircleCast along the move, only when moving,
            // with Physics2D.queriesStartInColliders = false (a start overlap is not a hit)
            // Box2D's cast stops 0.00375 wu inside the surface: a move ending 0.0026 past does not teleport,
            // 0.0038 past does (r177_LevelWheel t779, r182_LevelWheel t778).
            let (ux, uy) = if len > 1e-7 { (mx / len, my / len) } else { (0.0, 0.0) };
            let hit = len > 1e-7
                && toi_cast_shape(x, y, r, ux, uy, len, &tp.shape, d).is_some();
            if hit {
                let k = r + tp.exit_thickness / d;
                return Some((i, tp.exit.0 + tp.exit_up.0 * k, tp.exit.1 + tp.exit_up.1 * k));
            }
        }
        None
    }

    /// The teleportal (if any) whose trigger this circle touches, Box2D-style: within the 0.01 u
    /// polygon skin of the collider.
    fn touched_portal(&self, x: f32, y: f32, r: f32) -> Option<usize> {
        const TRIGGER_SKIN_PD: f32 = 0.01 / 1.7556;
        self.arena.teleportals.iter().position(|tp| signed_distance_shape(x, y, &tp.shape).0 - r <= TRIGGER_SKIN_PD)
    }

    /// Player.OnTriggerEnter2D (Player.cs:1607-1614): a DashThroughWalls player passes a portal it meets
    /// from behind or is not moving into.
    fn passes_portal(&self, idx: usize, portal: usize) -> bool {
        let p = &self.players[idx];
        if !p.has_powerup(PowerUpKind::DashThroughWalls) {
            return false;
        }
        let Some(from) = self.arena.teleportals.iter().find(|t| t.exit_index == Some(portal)) else {
            return false;
        };
        let ((ox, oy), (ux, uy)) = (from.exit, from.exit_up);
        (p.x - ox) * ux + (p.y - oy) * uy < 0.0 || p.vx * ux + p.vy * uy >= 0.0
    }

    pub fn player_touches_portal(&self, x: f32, y: f32) -> bool {
        self.touched_portal(x, y, self.constants.movement.player_radius).is_some()
    }

    /// Box2D OnTriggerEnter2D (Actor.cs:1250) fires when the last physics step STARTED a touch with a
    /// portal trigger: the player is teleported before this tick's Update, whose RotateSnapTo can
    /// therefore no longer pull it back out of reach (r71_LevelClouds t109). Recordings: a move
    /// ending flush (or 0.005 pd off, sliding along the face) teleports on the next tick, which the
    /// CircleCast alone never does. No new event while the touch continues, so a player standing at
    /// the exit portal is not sent back once canUseTeleportal returns.
    fn step_portal_triggers(&mut self) {
        for idx in 0..NUM_PLAYERS {
            self.step_portal_trigger(idx);
            if self.decoys[idx].body.alive {
                self.as_decoy(idx, |w| w.step_portal_trigger(idx));
            }
        }
    }

    fn step_portal_trigger(&mut self, idx: usize) {
        let r = self.constants.movement.player_radius;
        let d = self.world_scale();
        if !self.players[idx].alive {
            return;
        }
        let touching = self.touched_portal(self.players[idx].x, self.players[idx].y, r);
        let p = &mut self.players[idx];
        let began = touching.is_some() && !p.portal_touch;
        p.portal_touch = touching.is_some();
        if !began || p.teleport_lock > 0 || p.is_falling || self.passes_portal(idx, touching.unwrap_or(0)) {
            return;
        }
        let tp = &self.arena.teleportals[touching.unwrap_or(0)];
        let k = r + tp.exit_thickness / d;
        let (tx, ty) = (tp.exit.0 + tp.exit_up.0 * k, tp.exit.1 + tp.exit_up.1 * k);
        let now = self.touched_portal(tx, ty, r).is_some();
        let p = &mut self.players[idx];
        (p.x, p.y, p.prev_x, p.prev_y, p.prev_ride) = (tx, ty, tx, ty, (tx, ty));
        // EnableTeleportalCollisionAfterFrames yields twice, starting with this frame's Update;
        // step_dynamic_geometry takes one off before this tick's move.
        p.teleport_lock = 3;
        p.portal_touch = now;
    }

    /// The portal CircleCast of this tick's own move (Actor.cs:941).
    fn try_teleport_player(&mut self, idx: usize, dt: f32) {
        let r = self.constants.movement.player_radius;
        let p = &self.players[idx];
        if p.teleport_lock > 0 || p.is_falling {
            return;
        }
        if let Some((portal, tx, ty)) = self.teleport_target(p.x, p.y, r, p.vx * dt, p.vy * dt) {
            if self.passes_portal(idx, portal) {
                return;
            }
            let now = self.touched_portal(tx, ty, r).is_some();
            let p = &mut self.players[idx];
            p.x = tx;
            p.y = ty;
            // EnableTeleportalCollisionAfterFrames yields twice, starting with the next frame.
            p.teleport_lock = 3;
            p.portal_touch = now;
            p.teleport_forget = Some((tx, ty));
        }
    }

    /// A loaded disc already touching a portal does not re-fire OnTriggerEnter2D.
    pub fn seed_disc_portal_touch(&mut self, b_idx: usize) {
        let r = DISC_TRIGGER_R_WU / self.world_scale();
        let (x, y) = (self.boomerangs[b_idx].x, self.boomerangs[b_idx].y);
        self.disc_portal_touch[b_idx] = self.touched_portal(x, y, r).is_some();
    }

    pub fn seed_disc_portal_touch_from(&mut self, b_idx: usize, prev_x: f32, prev_y: f32) {
        if b_idx >= self.boomerangs.len() {
            return;
        }
        let r = DISC_TRIGGER_R_WU / self.world_scale();
        let (x, y) = (self.boomerangs[b_idx].x, self.boomerangs[b_idx].y);
        self.disc_portal_touch[b_idx] =
            self.touched_portal(x, y, r).is_some() && self.touched_portal(prev_x, prev_y, r).is_some();
    }

    fn try_teleport_disc(&mut self, b_idx: usize, mx: f32, my: f32, dt: f32) -> bool {
        let b = &self.boomerangs[b_idx];
        // EnableTeleportalCollisionAfterFrames (Projectile.cs:668-675) yields null twice. A
        // coroutine started in the fixed phase first resumes in the NEXT frame's Update, so
        // canUseTeleportal is still false for the casts of the next two FixedUpdates (lock 3, 2)
        // and for the trigger callbacks of this and the next two physics steps (lock 3, 2, 1;
        // see step_boomerangs).
        if b.teleport_lock >= 2 {
            return false;
        }
        let r = DISC_WALL_CAST_WU / self.world_scale();
        if let Some((_, tx, ty)) = self.teleport_target(b.x, b.y, r, mx * dt, my * dt) {
            let b = &mut self.boomerangs[b_idx];
            b.x = tx;
            b.y = ty;
            b.teleport_lock = 4;
            return true;
        }
        false
    }

    /// Box2D OnTriggerEnter2D(Projectile.projectileCollider, Actor.damageCollider) from tick t-1
    /// (Actor.cs:1622-1666, DamageCollider.cs:29). Uses tick t-1 positions and exact collider sum
    /// 0.7125 + 0.9975 = 1.71 wu. Runs in step 2b before MeleeCollider kills so a disc that killed
    /// a slasher from behind at tick t-1 prevents their melee kill on tick t (Enclosed r2 t396).
    fn step_disc_damage_triggers(
        &mut self,
        swing_live: &[(bool, bool); NUM_PLAYERS],
        invuln_at_start: &[bool; NUM_PLAYERS],
        dashing_at_start: &[bool; NUM_PLAYERS],
        shielded_at_start: &[bool; NUM_PLAYERS],
        pre_update_pos: &[(f32, f32); NUM_PLAYERS],
    ) {
        let d = self.world_scale();
        let disc_trigger_kill_r = (PLAYER_DAMAGE_R_WU + DISC_TRIGGER_R_WU) / d;
        let shield_trigger_r = (PLAYER_SHIELD_R_WU + DISC_TRIGGER_R_WU) / d;
        for b_idx in 0..MAX_BOOMERANGS {
            let b = self.boomerangs[b_idx];
            if !b.active
                || b.spawned_this_tick
                || self.disc_squished[b_idx]
                || b.state == BoomerangState::Dropped
                || b.state == BoomerangState::Inactive
                || b.projectile_started_dropped
            {
                self.boomerangs[b_idx].damage_touch_mask = 0;
                self.disc_shield_touch[b_idx] = 0;
                continue;
            }
            let b_owner = b.owner_id;
            let prev_touch = b.damage_touch_mask;
            let mut new_touch = 0u8;
            let prev_shield = self.disc_shield_touch[b_idx];
            self.disc_shield_touch[b_idx] = 0;
            for p_idx in 0..NUM_PLAYERS {
                if !self.players[p_idx].can_be_hit() {
                    continue;
                }
                {
                    // Disc.OnTriggerEnter2D (Disc.cs:1199-1202): touching any DamageCollider or
                    // ShieldCollider, the owner's own included, clears canHome. An aim-0 throw is
                    // still inside its owner's DamageCollider after the launch tick: homes once.
                    let (px, py) = pre_update_pos[p_idx];
                    let dist = ((b.x - px).powi(2) + (b.y - py).powi(2)).sqrt();
                    let r = if self.players[p_idx].has_powerup(PowerUpKind::Shield) { shield_trigger_r } else { disc_trigger_kill_r };
                    if dist <= r {
                        self.boomerangs[b_idx].can_home = false;
                    }
                }
                let (px, py) = pre_update_pos[p_idx];
                let dx = b.x - px;
                let dy = b.y - py;
                let dist = (dx * dx + dy * dy).sqrt();
                // Actor.OnDamageColliderStay (Actor.cs:1772-1776) runs for ANY collider staying in the
                // DamageCollider, the owner's own thrown disc included, before OnDamageColliderTriggered
                // applies its dash / deflect / owner gates: the latched justBecomeVulernable is consumed
                // by the first such stay (Dec 17 trigger logs: own throws repeat `dmg` when still within
                // 1.71 wu a step later, and no later disarm re-fires).
                let touching = dist <= disc_trigger_kill_r;
                let touched_before = prev_touch & (1u8 << p_idx) != 0;
                if touching {
                    new_touch |= 1u8 << p_idx;
                }
                let mut stay_refire = false;
                if touching
                    && touched_before
                    && !self.players[p_idx].has_powerup(PowerUpKind::Shield)
                    && self.players[p_idx].just_vulnerable > 0
                    && !invuln_at_start[p_idx]
                {
                    self.players[p_idx].just_vulnerable = 0;
                    stay_refire = true;
                }
                if p_idx == b_owner as usize && !self.constants.combat.self_boomerang_can_kill {
                    continue;
                }
                // Tick-start Box2D OnTriggerEnter2D(ShieldCollider) at 1.862 + 0.7125 = 2.5745 wu
                // (Player.cs:2386-2434, Projectile.cs:559-630). Runs before this tick's
                // Disc.FixedUpdate() so the bounced velocity integrates on this tick.
                // A shield a slash broke in this same step still bounces the disc (r120_LevelSpin t176).
                let shielded = self.players[p_idx].has_powerup(PowerUpKind::Shield);
                if shielded || (shielded_at_start[p_idx] && dist > disc_trigger_kill_r) {
                    // Enter only: a disc that first touched the shield mid-dash (rejected) does nothing
                    // when the dash ends with it still inside (r69_LevelWheel t223, r178_LevelTemple t198).
                    let entered = prev_shield & (1u8 << p_idx) == 0;
                    if dist <= shield_trigger_r {
                        self.disc_shield_touch[b_idx] |= 1u8 << p_idx;
                    }
                    if dist <= shield_trigger_r && entered {
                        // A disc on the player's deflectedColliders list (e.g. just after a disc clash)
                        // doesn't bounce (Projectile.cs:562), but still hits the shield: Player.cs:2385
                        // checks neither that list nor invulnerability (r80_LevelMoving t100, r95_LevelRing t129).
                        let deflected = self.players[p_idx].deflected_disc_timers[b_idx] > 0;
                        // Projectile.cs:566-569: ShieldCollider sets canCollideWithOwner = true even
                        // when the shielded opponent is dashing (only Bounce & ShieldTakesDamage check !IsDashing).
                        if !b.projectile_started_dropped && !b.explosive && !deflected {
                            self.boomerangs[b_idx].can_collide_with_owner = true;
                        }
                        // Projectile.collisionsThisFrame still holds a shield its last cast hit (cleared in
                        // Disc.FixedUpdate): no second bounce now (r200_LevelSlideTraps t189).
                        let seen = self.disc_cast_shield[b_idx] & (1u8 << p_idx) != 0;
                        if !dashing_at_start[p_idx] && !self.players[p_idx].dashing {
                            let blocked = self.segment_blocked_by_wall(px, py, b.x, b.y);
                            let front_attack = swing_live[p_idx].0 && dist > 1e-5 && {
                                (dx / dist) * self.players[p_idx].facing.cos()
                                    + (dy / dist) * self.players[p_idx].facing.sin()
                                    > 0.0
                            };
                            // Only the player's side checks for a wall (ShieldCollider.cs:25) and for its own
                            // attack facing the disc (Player.cs:2392): the disc bounces off the unharmed shield
                            // all the same (r15_LevelTurnstile t619, r121_LevelPier t410).
                            let hurts = shielded && !blocked && !front_attack;
                            // Player.cs:2406: a disc off the ShieldCollider credits its owner for 1.5 s.
                            if hurts && (b_owner as usize) != p_idx && (b_owner as usize) < NUM_PLAYERS {
                                self.set_killer(p_idx, b_owner as usize, 1.5);
                            }
                            let (b_vs_x, b_vs_y) = (self.boomerangs[b_idx].vs_x, self.boomerangs[b_idx].vs_y);
                            self.apply_disc_shield_bounce(b_idx, p_idx, b.x, b.y, px, py, b_vs_x, b_vs_y, !deflected && !seen, hurts);
                        }
                    }
                    continue;
                }
                if dist > disc_trigger_kill_r {
                    continue;
                }
                if self.players[p_idx].deflected_disc_timers[b_idx] > 0 {
                    continue;
                }
                if dashing_at_start[p_idx]
                    || self.players[p_idx].dashing
                    || invuln_at_start[p_idx]
                    || self.players[p_idx].invuln_timer > 0.0
                    || self.players[p_idx].has_powerup(PowerUpKind::Shield)
                {
                    continue;
                }
                // Box2D OnTriggerEnter2D fires once on entry; OnDamageColliderStay only re-triggers
                // when latched justBecomeVulernable is set after TemporaryInvulnerability ends
                // (Actor.cs:1624, 1772-1776), NOT after Dash ends (Enclosed r8 t120-122).
                let mut damage_check = !touched_before || stay_refire;
                if touched_before && self.players[p_idx].just_vulnerable > 0 {
                    self.players[p_idx].just_vulnerable = 0;
                    damage_check = true;
                }
                if !damage_check {
                    continue;
                }
                if self.segment_blocked_by_wall(px, py, b.x, b.y) {
                    continue;
                }
                // Actor.cs:1635: front-facing active attack parries instead of dying.
                if swing_live[p_idx].0 && dist > 1e-5 {
                    let dot_fwd = (dx / dist) * self.players[p_idx].facing.cos()
                        + (dy / dist) * self.players[p_idx].facing.sin();
                    if dot_fwd > 0.0 {
                        continue;
                    }
                }
                self.apply_lethal_hit(p_idx, Some(b_owner), "boomerang", false);
            }
            self.boomerangs[b_idx].damage_touch_mask = new_touch;
        }
    }

    #[inline]
    fn is_in_melee_polygon(&self, attacker_idx: usize, tx: f32, ty: f32, target_radius: f32) -> bool {
        let verts = self.attack_polygon_world_verts(attacker_idx, false);
        circle_intersects_polygon(tx, ty, target_radius, &verts)
    }

    /// MeleeCollider against any solid shape (both polygons carry Box2D's 0.01 wu skin).
    fn melee_touches_shape(&self, idx: usize, shape: &Shape) -> bool {
        if !shape.parts.is_empty() {
            return shape.parts.iter().any(|p| self.melee_touches_shape(idx, p));
        }
        match crate::geom::shape_vertices(shape) {
            Some(v) => crate::geom::convex_polygons_within(&self.attack_polygon_world_verts(idx, false), &v, 0.02 / self.world_scale()),
            None => {
                let (cx, cy, r) = shape.center_and_radius();
                self.is_in_melee_polygon(idx, cx, cy, r)
            }
        }
    }

    #[inline]
    fn is_in_melee_polygon_at(
        &self,
        px: f32,
        py: f32,
        facing: f32,
        tx: f32,
        ty: f32,
        target_radius: f32,
    ) -> bool {
        let verts = self.attack_polygon_world_verts_at(px, py, facing, false);
        circle_intersects_polygon(tx, ty, target_radius, &verts)
    }

    #[inline]
    fn is_in_disarm_polygon(&self, attacker_idx: usize, tx: f32, ty: f32, target_radius: f32) -> bool {
        // Box2D's polygon skin, as for the MeleeCollider: all 419 recorded disarms are within 0.0057 wu.
        let verts = self.attack_polygon_world_verts(attacker_idx, true);
        circle_intersects_polygon(tx, ty, target_radius + 0.01 / self.world_scale(), &verts)
    }

    /// The colliders are on from the press (Actor.cs:534); contacts come with the next physics step, however
    /// short the frame in between was (Pools r36 t183: 16.57 ms).
    #[inline]
    fn is_player_slash_active(&self, idx: usize) -> bool {
        let p = &self.players[idx];
        p.alive
            && p.slashing
            && p.slash_phase_timer > 0.0
    }

    #[inline]
    fn is_player_disarm_active(&self, idx: usize) -> bool {
        let p = &self.players[idx];
        p.alive
            && p.is_disarming
            && p.slash_phase_timer > 0.0
            && p.slash_phase_timer <= self.constants.slash.windup_s + self.constants.slash.active_s
    }

    /// Parity: `idx` was loaded in the middle of a swing. Mark what its collider already touched at
    /// the previous fixed step (its pose then, and the other players' positions then).
    pub fn seed_swing_contacts(&mut self, idx: usize, x: f32, y: f32, facing: f32, others: &[(usize, f32, f32)]) {
        let d = self.world_scale();
        let now = (self.players[idx].x, self.players[idx].y, self.players[idx].facing);
        {
            let p = &mut self.players[idx];
            (p.x, p.y, p.facing) = (x, y, facing);
        }
        let (mut props, mut walls, mut shields, mut bodies) = (0u128, 0u64, 0u8, 0u8);
        if self.players[idx].slashing {
            for (i, b) in self.arena.breakable_props.iter().enumerate() {
                if self.melee_touches_shape(idx, &b.shape) {
                    props |= 1u128 << (i as u32 % 128);
                }
            }
            for (i, w) in self.arena.solid_walls.iter().filter(|w| w.is_interactive).take(64).enumerate() {
                if self.melee_touches_shape(idx, w) {
                    walls |= 1u64 << i;
                }
            }
        }
        for &(j, ox, oy) in others {
            if self.players[idx].slashing && self.is_in_melee_polygon(idx, ox, oy, (PLAYER_SHIELD_R_WU + 0.01) / d) {
                shields |= 1u8 << j;
            }
            if self.players[idx].is_disarming && self.is_in_disarm_polygon(idx, ox, oy, PLAYER_DAMAGE_R_WU / d) {
                bodies |= 1u8 << j;
            }
        }
        let p = &mut self.players[idx];
        (p.x, p.y, p.facing) = now;
        p.slash_prop_mask = props;
        p.slash_interactive_mask = walls;
        p.slash_shield_mask = shields;
        if p.is_disarming {
            p.slash_touch_mask = bodies;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_player_slash_active(
        &mut self,
        idx: usize,
        slash_active: bool,
        disarm_active: bool,
        swing_live: &[(bool, bool); NUM_PLAYERS],
        invuln_at_start: &[bool; NUM_PLAYERS],
        update_dt: f32,
        parry_before_slash: bool,
        slash_before_parry: bool,
    ) {
        if !slash_active && !disarm_active {
            return;
        }
        let d = self.world_scale();
        let damage_r = PLAYER_DAMAGE_R_WU / d;
        // Box2D PolygonCollider2D skin radius (b2_polygonRadius = 0.01 wu): matches recorded melee edge kills.
        let melee_damage_r = (PLAYER_DAMAGE_R_WU + 0.01) / d;
        // Same polygon skin on the shield circle (13_r36_LevelMaze(004559) t761: gap 1.8634 wu vs
        // radius 1.862, shield broken on that step).
        let shield_r = (PLAYER_SHIELD_R_WU + 0.01) / d;
        let disc_trig_r = DISC_TRIGGER_R_WU / d;
        let melee_disc_r = (DISC_TRIGGER_R_WU + 0.01) / d;

        // Check active window from start-of-step Box2D collider states!
        if slash_active {
            // A. Breakable props in MeleeCollider polygon (Actor.cs:1786-1792: raycast hits THIS prop first)
            let num_props = self.arena.breakable_props.len();
            for prop_idx in 0..num_props {
                if self.prop_broken[prop_idx]
                    || !self.arena.breakable_props[prop_idx].breaks_on_slash
                {
                    continue;
                }
                let (cx, cy) = self.arena.breakable_props[prop_idx].shape.position();
                let bit = 1u128 << (prop_idx as u32 % 128);
                let touched_before = self.players[idx].slash_prop_mask & bit != 0;
                let touch_now = self.melee_touches_shape(idx, &self.arena.breakable_props[prop_idx].shape);
                if touch_now {
                    self.players[idx].slash_prop_mask |= bit;
                } else {
                    self.players[idx].slash_prop_mask &= !bit;
                }
                if touch_now
                    && !touched_before
                    && self.ray_hits_prop_first(self.players[idx].x, self.players[idx].y, prop_idx)
                {
                    self.prop_broken[prop_idx] = true;
                    self.stop_lunge(idx, false);
                    let px = self.players[idx].x;
                    let py = self.players[idx].y;
                    let dx = px - cx;
                    let dy = py - cy;
                    // Actor.cs:1824: StartPushback((base.transform.position - collider.transform.position).normalized * 12f, 0.1f)
                    // Players sit at z = -0.25 wu; Pottery/DestructableObstacle sit at pos_z (default 0.0 wu).
                    let dz = (-0.25 - self.arena.breakable_props[prop_idx].shape.pos_z) / d;
                    let dl = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5);
                    self.push_off_prop(idx, ((dx / dl) * 12.0, (dy / dl) * 12.0));
                    self.events.push(SimEvent {
                        event_type: "prop_break",
                        tick: self.tick,
                        killer_id: Some(idx as u8),
                        victim_id: None,
                        cause: Some("slash"),
                        x: cx,
                        y: cy,
                    });
                }
            }

            // A2. Solid InteractiveObstacle recoil (Actor.cs:1786-1825: WobblyObstacle bamboo/tree/shrub):
            // StopLunge(reduceVelocity: false) + StartPushback((pos - obs.pos).norm * 12f, 0.1f) once on enter.
            let mut inter_bit = 0u32;
            let num_walls = self.arena.solid_walls.len();
            for wall_idx in 0..num_walls {
                if !self.arena.solid_walls[wall_idx].is_interactive {
                    continue;
                }
                if inter_bit >= 64 {
                    break;
                }
                let bit = 1u64 << inter_bit;
                inter_bit += 1;
                let (cx, cy) = self.arena.solid_walls[wall_idx].position();
                let touch_now = self.melee_touches_shape(idx, &self.arena.solid_walls[wall_idx]);
                let touched_before = self.players[idx].slash_interactive_mask & bit != 0;
                if touch_now {
                    self.players[idx].slash_interactive_mask |= bit;
                } else {
                    self.players[idx].slash_interactive_mask &= !bit;
                }
                if touch_now
                    && !touched_before
                    && self.ray_hits_wall_first(self.players[idx].x, self.players[idx].y, wall_idx)
                {
                    self.stop_lunge(idx, false);
                    let px = self.players[idx].x;
                    let py = self.players[idx].y;
                    let dx = px - cx;
                    let dy = py - cy;
                    // Actor.cs:1824: StartPushback((base.transform.position - collider.transform.position).normalized * 12f, 0.1f)
                    // Players sit at z = -0.25 wu; Unity's 3D Vector3.normalized cast to Vector2 scales XY by L2/L3.
                    let dz = (-0.25 - self.arena.solid_walls[wall_idx].pos_z) / d;
                    let dl = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5);
                    self.push_off_prop(idx, ((dx / dl) * 12.0, (dy / dl) * 12.0));
                }
            }

            // A3. The bull (Actor.cs:1826-1836): the same recoil, and it stops short. Its bit is the top one.
            for i in 0..self.arena.path_movers.len() {
                if self.arena.path_movers[i].bull.is_none() {
                    continue;
                }
                let wall = &self.arena.solid_walls[self.arena.path_movers[i].wall_index];
                let bit = 1u64 << 63;
                let touch_now = self.melee_touches_shape(idx, wall);
                let touched_before = self.players[idx].slash_interactive_mask & bit != 0;
                let (cx, cy) = wall.position();
                let dz = (-0.25 - wall.pos_z) / d;
                if !touch_now {
                    self.players[idx].slash_interactive_mask &= !bit;
                    continue;
                }
                self.players[idx].slash_interactive_mask |= bit;
                if !touched_before {
                    self.bull_bounced(i);
                    self.events.push(SimEvent { event_type: "bull_hit", tick: self.tick, killer_id: Some(idx as u8), victim_id: None, cause: None, x: cx, y: cy });
                    self.stop_lunge(idx, false);
                    let (dx, dy) = (self.players[idx].x - cx, self.players[idx].y - cy);
                    let dl = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5);
                    self.push_off_prop(idx, ((dx / dl) * 12.0, (dy / dl) * 12.0));
                }
            }

            // B. Mid-air & Dropped disc parry/knock in MeleeCollider polygon (exact radius, no +0.3!)
            // Actor.OnMeleeColliderTriggered(Disc) only sets meleeTimer = 0f; MeleeCollider stays
            // live in Box2D for all other triggers on this same physics step. OnTriggerEnter2D is
            // enter-only (tracked in slash_disc_touch_mask).
            let mut post_slash_deflect_owners: u8 = 0;
            for b_idx in 0..MAX_BOOMERANGS {
                if !self.players[idx].alive {
                    break;
                }
                if !self.boomerangs[b_idx].active
                    || self.boomerangs[b_idx].state == BoomerangState::Inactive
                {
                    self.players[idx].slash_disc_touch_mask &= !(1u16 << b_idx);
                    continue;
                }
                let b = self.boomerangs[b_idx];
                let touch_now = self.is_in_melee_polygon(idx, b.x, b.y, melee_disc_r);
                let touched_before = self.players[idx].slash_disc_touch_mask & (1u16 << b_idx) != 0;
                if touch_now {
                    self.players[idx].slash_disc_touch_mask |= 1u16 << b_idx;
                } else {
                    self.players[idx].slash_disc_touch_mask &= !(1u16 << b_idx);
                }
                if !touch_now || touched_before {
                    continue;
                }
                // Disc.OnTriggerEnter2D (Disc.cs:1183-1197) runs before the parry's own checks: the owner's
                // sword charges their disc even while it can't collide with them yet (r69_LevelWheel t620).
                if b.public_timer < 1.0 {
                    let mc = self.attack_collider_pos(idx, false);
                    if !self.segment_blocked_by_wall(b.x, b.y, mc.0, mc.1) {
                        let bm = &mut self.boomerangs[b_idx];
                        bm.can_home = false;
                        bm.dp.can_be_controlled = false;
                        if b.owner_id == idx as u8 && b.state != BoomerangState::Dropped {
                            bm.aim_power = 1.0;
                        }
                    }
                }
                if self.players[idx].deflected_disc_timers[b_idx] > 0 {
                    continue;
                }
                if b.owner_id == idx as u8 && !b.can_collide_with_owner {
                    continue;
                }
                // Projectile.cs:559 / Disc.cs:1185: a public (ownerless) disc isn't parried or knocked.
                if b.public_timer >= 1.0 {
                    continue;
                }
                if !self.segment_blocked_by_wall(
                    self.players[idx].x,
                    self.players[idx].y,
                    b.x,
                    b.y,
                ) {
                    let ax = self.players[idx].x;
                    let ay = self.players[idx].y;
                    let dx_a = b.x - ax;
                    let dy_a = b.y - ay;
                    let d_att = (dx_a * dx_a + dy_a * dy_a).sqrt();
                    let dot_f = dx_a * self.players[idx].facing.cos()
                        + dy_a * self.players[idx].facing.sin();
                    // Actor.OnDamageColliderTriggered(Projectile) (Actor.cs:1635): an attacking
                    // player is only spared from an enemy flying disc in DamageCollider range when
                    // Dot(disc - player, up) > 0; from behind (dot <= 0) the disc kills the player
                    // and dead actors cannot parry (Actor.cs:1781, Projectile.cs:562; Rooms r1 t796).
                    let vulnerable = !self.players[idx].dashing
                        && !invuln_at_start[idx]
                        && self.players[idx].invuln_timer <= 0.0
                        && !self.players[idx].has_powerup(PowerUpKind::Shield);
                    let hit_from_behind = b.state != BoomerangState::Dropped
                        && !b.projectile_started_dropped
                        && b.owner_id != idx as u8
                        && vulnerable
                        && d_att <= damage_r + disc_trig_r
                        && dot_f <= 0.0;
                    // The other contact order parries the disc and then dies to it all the same (r137_LevelHenge t397).
                    if hit_from_behind && self.debug_parry_before_dmg_mask & (1u8 << idx) == 0 {
                        continue;
                    }
                    // Actor.OnDamageColliderTriggered(Projectile) (Actor.cs:1635-1640):
                    // when a projectile enters an attacking player's DamageCollider from the front
                    // and is closer to the slasher than to its owner, the owner immediately gets
                    // deflectedColliders.Add(slasher.meleeCollider) (sparing the owner from the slash).
                    if !slash_before_parry
                        && b.state != BoomerangState::Dropped
                        && !b.projectile_started_dropped
                        && b.owner_id != idx as u8
                    {
                        let owner = b.owner_id as usize;
                        if owner < NUM_PLAYERS && self.players[owner].alive {
                            let d_own = ((b.x - self.players[owner].x).powi(2)
                                + (b.y - self.players[owner].y).powi(2))
                            .sqrt();
                            if d_att <= damage_r + disc_trig_r && dot_f > 0.0 && d_att < d_own {
                                self.players[owner].deflected_player_timers[idx] =
                                    DEFLECT_PHYSICS_FRAMES;
                            }
                        }
                    }
                    let prev_parries = self.players[idx].parries;
                    if b.owner_id == idx as u8 && self.debug_charge_before_parry_mask & (1u8 << idx) == 0 {
                        // Usually the sword's own callback runs first and still sees the disc uncharged: no recoil
                        // stun (r62_LevelPools t469; the other order: r69_LevelWheel t620).
                        self.boomerangs[b_idx].aim_power = b.aim_power;
                    }
                    let parry_full_charge = self.boomerangs[b_idx].aim_power >= 1.0;
                    let parry_events_before = self.events.len();
                    let deflect_owner = self.parry_boomerang(idx, b_idx);
                    if self.debug_catch_before_parry_mask & (1u8 << idx) != 0 && b.owner_id != idx as u8 {
                        // The disc was in its owner's hand by then: the swing counts as a parry, but nobody is spared.
                        self.boomerangs[b_idx] = b;
                        self.apply_disc_catch(b_idx, b.owner_id as usize, true, b.vs_x, b.vs_y);
                    } else if let Some(deflect_ow) = deflect_owner {
                        if parry_before_slash && !slash_before_parry && self.players[deflect_ow].alive {
                            self.players[deflect_ow].deflected_player_timers[idx] =
                                DEFLECT_PHYSICS_FRAMES;
                        } else {
                            post_slash_deflect_owners |= 1u8 << deflect_ow;
                        }
                    }
                    // Tick t-1 Physics2D.Step() parry runs BEFORE tick t's Actor.Update()
                    // CooldownAttack(), so apply one Update frame decrement to slash_cd
                    // (Maze r33 t678: acd = 0.15 - 1/60 = 0.133).
                    if self.events[parry_events_before..].iter().any(|e| e.event_type == "parry") {
                        self.contact_pushes.push(ContactPush {
                            kind: 1,
                            who: idx as u8,
                            other: u8::MAX,
                            dir: (0.0, 0.0),
                            duration: 0.0,
                            stun: 0.0,
                            after_parry: Some((Box::new(self.players[idx].clone()), parry_full_charge)),
                        });
                    }
                    if self.players[idx].parries > prev_parries && update_dt > 0.0 {
                        let ts = self.players[idx].time_scaler;
                        self.players[idx].slash_cd =
                            (self.players[idx].slash_cd - update_dt * ts).max(0.0);
                    }
                    if hit_from_behind {
                        self.apply_lethal_hit(idx, Some(b.owner_id), "boomerang", false);
                    }
                }
            }

            // C. Melee-vs-Melee clash, Shield hit, & Melee kill (LOS-checked against solid walls)
            let (mc_x, mc_y) = self.attack_collider_pos(idx, false);
            for target_idx in 0..NUM_PLAYERS {
                if !self.players[idx].alive {
                    break;
                }
                if target_idx == idx || !self.players[target_idx].can_be_hit() {
                    self.players[idx].slash_touch_mask &= !(1u8 << target_idx);
                    continue;
                }
                // DamageCollider.OnTriggerEnter2D is enter-only: a victim already inside the slash is
                // only re-checked once via OnDamageColliderStay when justBecomeVulernable is set.
                let touch_now = self.is_in_melee_polygon(idx, self.players[target_idx].x, self.players[target_idx].y, melee_damage_r);
                let touched_before = self.players[idx].slash_touch_mask & (1u8 << target_idx) != 0;
                if touch_now {
                    self.players[idx].slash_touch_mask |= 1u8 << target_idx;
                } else {
                    self.players[idx].slash_touch_mask &= !(1u8 << target_idx);
                }
                // Actor.OnMeleeColliderTriggered (Actor.cs:1785, 1836-1847): the MeleeCollider entering
                // an invulnerable actor's DamageCollider, with no obstacle between the attacker and it,
                // ends the lunge thrust without the velocity cut (StopLunge(reduceVelocity: false)).
                // 13_r23_LevelMaze(004228) t525-526, 13_r81 t247-248, 13_r8(003734) t717-718:
                // lunge_timer 0.0958 -> 0 after one tick next to a spawn-invulnerable player.
                if touch_now
                    && !touched_before
                    && (invuln_at_start[target_idx] || self.players[target_idx].invuln_timer > 0.0)
                    && !self.segment_blocked_by_wall(
                        self.players[idx].x,
                        self.players[idx].y,
                        self.players[target_idx].x,
                        self.players[target_idx].y,
                    )
                {
                    self.stop_lunge(idx, false);
                }
                self.step_slash_on_shield(idx, target_idx, (mc_x, mc_y), swing_live[target_idx].0, shield_r, update_dt);
                if self.players[idx].deflected_player_timers[target_idx] > 0 {
                    continue;
                }
                let ax = self.players[idx].x;
                let ay = self.players[idx].y;
                let tx = self.players[target_idx].x;
                let ty = self.players[target_idx].y;
                // DamageCollider.cs:29, Actor.cs:1674, Player.cs:2435: raycast from victim to
                // attacker's MeleeCollider transform against Obstacle layer.
                if self.segment_blocked_by_wall(tx, ty, mc_x, mc_y) {
                    continue;
                }
                let mut damage_check = !touched_before;
                if touch_now
                    && touched_before
                    && !invuln_at_start[target_idx]
                    && !self.players[target_idx].has_powerup(PowerUpKind::Shield)
                    && self.players[target_idx].just_vulnerable > 0
                {
                    // Actor.OnDamageColliderStay (Actor.cs:1772-1776): consume latched flag once.
                    self.players[target_idx].just_vulnerable = 0;
                    damage_check = true;
                }

                // Do NOT mark permanently hit if target is currently dashing/invulnerable!
                if self.players[target_idx].dashing
                    || invuln_at_start[target_idx]
                    || self.players[target_idx].invuln_timer > 0.0
                {
                    continue;
                }

                // 2. A shielded player never takes DamageCollider hits (Player.cs:2246).
                if self.players[target_idx].has_powerup(PowerUpKind::Shield) {
                    continue;
                }

                // 3. Unshielded DamageCollider melee kill (r = 0.9975 + 0.01 / d). Actor.OnDamageColliderTriggered:
                // a victim that is attacking with the attacker in front of it is not hurt, an attacker
                // disarmed earlier in this pass (!HasWeapon) cannot kill (Actor.cs:1690), and a victim
                // with attacker.meleeCollider in deflectedColliders is spared (Actor.cs:1624, 1639).
                let victim_blocks = swing_live[target_idx].0 // IsAttacking: armed swings only (Actor.Attack)
                    && (ax - tx) * self.players[target_idx].facing.cos() + (ay - ty) * self.players[target_idx].facing.sin() > 0.0;
                if damage_check
                    && !victim_blocks
                    && touch_now
                    && self.players[idx].boomerangs_held > 0
                    && self.players[target_idx].deflected_player_timers[idx] == 0
                {
                    self.apply_lethal_hit(target_idx, Some(idx as u8), "slash", false);
                }
            }
            // Apply Projectile.cs:608-611 owner deflect after same-tick melee kills (Rooms r4 t148,
            // Maze r4 t188) so subsequent ticks spare the owner (Rooms r4 t275->277/278).
            for ow in 0..NUM_PLAYERS {
                if post_slash_deflect_owners & (1u8 << ow) != 0 && self.players[ow].alive {
                    self.players[ow].deflected_player_timers[idx] = DEFLECT_PHYSICS_FRAMES;
                }
            }
        } else if disarm_active {
            // Unarmed DisarmCollider shove (Player.cs:2349-2377, Actor.cs:1719-1743)
            let (dc_x, dc_y) = self.attack_collider_pos(idx, true);
            for target_idx in 0..NUM_PLAYERS {
                if !self.players[idx].alive {
                    break;
                }
                if target_idx == idx || !self.players[target_idx].can_be_hit() {
                    continue;
                }
                // Contact bookkeeping, as for the MeleeCollider: an invulnerable victim's Enter is
                // rejected, and once it turns vulnerable inside the collider the disarm comes from
                // OnDamageColliderStay, which consumes the latch: one GetDisarmed, not two
                // (13_r41_LevelMaze(002452) t220-223: invulnerable to t220, single disarm t222).
                let dis_touch_now = self.is_in_disarm_polygon(idx, self.players[target_idx].x, self.players[target_idx].y, damage_r);
                let dis_touched_before = self.players[idx].slash_touch_mask & (1u8 << target_idx) != 0;
                if dis_touch_now {
                    self.players[idx].slash_touch_mask |= 1u8 << target_idx;
                } else {
                    self.players[idx].slash_touch_mask &= !(1u8 << target_idx);
                }
                if !dis_touch_now {
                    continue;
                }
                // OnTriggerEnter2D is enter-only: a shove that first reaches a dashing player, or one
                // behind a wall, never disarms it later in the same swing (r56_LevelIsland t111,
                // r12_LevelMarketplace t1436, r69_LevelMaze t1691).
                if dis_touched_before {
                    // Actor.OnDamageColliderStay (Actor.cs:1772-1776): a DisarmCollider still inside the
                    // victim's DamageCollider on a later step consumes the latched justBecomeVulernable
                    // and calls OnDamageColliderTriggered again: a second GetDisarmed (velocity zeroed,
                    // pushback restarted from the new direction; 17_r7_LevelMaze t233->234 exact).
                    if self.players[target_idx].just_vulnerable == 0 || invuln_at_start[target_idx] {
                        continue;
                    }
                    self.players[target_idx].just_vulnerable = 0;
                }
                if self.players[target_idx].dashing
                    || invuln_at_start[target_idx]
                    || self.players[target_idx].invuln_timer > 0.0
                    || self.players[target_idx].has_powerup(PowerUpKind::Shield)
                {
                    continue;
                }
                let ax = self.players[idx].x;
                let ay = self.players[idx].y;
                let tx = self.players[target_idx].x;
                let ty = self.players[target_idx].y;
                if self.is_in_disarm_polygon(idx, tx, ty, damage_r)
                    && !self.segment_blocked_by_wall(tx, ty, dc_x, dc_y)
                {
                    // Actor.cs:1728: disarmDirection = -(DisarmCollider.transform.position - pos): away
                    // from the collider (0.2527 wu along the attacker's up), not its centre. Fits all
                    // 178 recorded disarms within 0.01 deg (centre: median 2.3, max 15 deg).
                    let _ = (ax, ay);
                    let ddx = tx - dc_x;
                    let ddy = ty - dc_y;
                    let dl = (ddx * ddx + ddy * ddy).sqrt().max(1e-5);
                    let ux = ddx / dl;
                    let uy = ddy / dl;

                    // Player.OnDisarmColliderTriggered (Player.cs:2348-2377: interrupt swing, reset
                    // cooldown, halve velocity) never fires against players in the real game: in
                    // recorded disarms the attacker keeps its melee timer, cooldown and full lunge
                    // speed (scripted_physics recordings, 10 of 10). Only the victim side applies, and
                    // each target is hit once per swing (OnTriggerEnter2D).
                    self.players[idx].slash_hit_players_mask |= 1 << target_idx;
                    // Actor.cs:1727: an unarmed shove credits the shover for 2 s.
                    self.set_killer(target_idx, idx, 2.0);
                    if dis_touched_before {
                        self.players[target_idx].just_vulnerable = 0;
                    }

                    // Target GetDisarmed (Actor.cs:1729, 2632-2655, Player.cs:2209-2222)
                    let had_weapon = self.players[target_idx].boomerangs_held > 0;
                    let ts_t = self.players[target_idx].time_scaler;
                    let stun_dur = if self.stunned_for_push(target_idx) {
                        0.0
                    } else if had_weapon {
                        0.8
                    } else {
                        0.5
                    };
                    self.players[target_idx].slashing = false;
                    self.players[target_idx].is_disarming = false;
                    let target_throw_held = self.players[target_idx].prev_throw_hold;
                    self.stop_aiming(target_idx, self.players[target_idx].input_mag, target_throw_held);
                    self.players[target_idx].vx = 0.0;
                    self.players[target_idx].vy = 0.0;
                    self.start_pushback(
                        target_idx,
                        ux * 30.0 * ts_t,
                        uy * 30.0 * ts_t,
                        0.5,
                        stun_dur,
                    );
                    if had_weapon {
                        self.drop_disc_on_disarm(target_idx, ux, uy);
                    }
                    self.events.push(SimEvent {
                        event_type: "disarm",
                        tick: self.tick,
                        killer_id: Some(idx as u8),
                        victim_id: Some(target_idx as u8),
                        cause: Some("slash"),
                        x: tx,
                        y: ty,
                    });
                }
            }
        }
    }

    /// `idx`'s MeleeCollider against `target`'s ShieldCollider: two callbacks, each with its own checks.
    /// The attacker recoils (Actor.cs:1896-1924) even when the victim's side rejects the hit because
    /// it is dashing or itself swinging at the attacker (Player.cs:2386-2450).
    fn step_slash_on_shield(&mut self, idx: usize, target: usize, mc: (f32, f32), target_swings: bool, shield_r: f32, update_dt: f32) {
        let bit = 1u8 << target;
        let (tx, ty) = (self.players[target].x, self.players[target].y);
        if !self.players[target].has_powerup(PowerUpKind::Shield) || !self.is_in_melee_polygon(idx, tx, ty, shield_r) {
            self.players[idx].slash_shield_mask &= !bit;
            return;
        }
        if self.players[idx].slash_shield_mask & bit != 0 {
            return;
        }
        self.players[idx].slash_shield_mask |= bit;
        // Both colliders' scripts first raycast between the two transforms.
        if self.segment_blocked_by_wall(tx, ty, mc.0, mc.1) {
            return;
        }
        let (ts_a, ts_t) = (self.players[idx].time_scaler, self.players[target].time_scaler);
        let (ax, ay) = (self.players[idx].x, self.players[idx].y);
        let swinging_at_it = target_swings
            && (mc.0 - tx) * self.players[target].facing.cos() + (mc.1 - ty) * self.players[target].facing.sin() > 0.0;
        if !self.players[target].dashing && !swinging_at_it {
            let num2 = (ts_a / ts_t).max(ts_t / ts_a);
            let stun = if self.stunned_for_push(target) { 0.0 } else { 0.325 };
            // Player.cs:2447: the victim is pushed away from the attacker's MeleeCollider
            // transform (0.3192 wu along its up), not its centre (r9_LevelMaze t228 exact).
            let (vdx, vdy) = (tx - mc.0, ty - mc.1);
            let k = 60.0 * num2 / (vdx * vdx + vdy * vdy).sqrt().max(1e-5);
            // Player.cs:2444: a sword off the ShieldCollider credits the swinger for 1.5 s.
            self.set_killer(target, idx, 1.5);
            self.break_shield_with_pushback(target, Some(idx as u8), "slash", vdx * k, vdy * k, 0.3, stun);
            self.contact_pushes.push(ContactPush {
                kind: 3,
                who: target as u8,
                other: idx as u8,
                dir: (vdx * k, vdy * k),
                duration: 0.3,
                stun,
                after_parry: None,
            });
        }
        if self.segment_blocked_by_wall(ax, ay, tx, ty) {
            return;
        }
        let (dx, dy) = (ax - tx, ay - ty);
        let k = 24.0 * ts_a / (dx * dx + dy * dy).sqrt().max(1e-5);
        let p = &mut self.players[idx];
        p.deflected_player_timers[target] = DEFLECT_PHYSICS_FRAMES;
        p.slashing = false;
        p.slash_phase_timer = 0.0;
        p.slash_cd = self.constants.slash.cooldown_s * 1.2;
        if p.attacks_left > 0 {
            p.attacks_left = 0;
            p.is_cooling_attack = true;
            p.slash_cd = 0.15;
        }
        if update_dt > 0.0 {
            p.slash_cd = (p.slash_cd - update_dt * ts_a).max(0.0);
        }
        self.stop_lunge(idx, true);
        self.players[idx].vx = 0.0;
        self.players[idx].vy = 0.0;
        self.start_pushback(idx, dx * k, dy * k, 0.4, 0.4);
        self.contact_pushes.push(ContactPush {
            kind: 0,
            who: idx as u8,
            other: target as u8,
            dir: (dx * k, dy * k),
            duration: 0.4,
            stun: 0.4,
            after_parry: None,
        });
    }

    /// Actor.cs:1824: a swing that hits a prop bounces back 0.1 s, without zeroing the velocity.
    fn push_off_prop(&mut self, idx: usize, dir: (f32, f32)) {
        self.start_pushback(idx, dir.0, dir.1, 0.1, 0.0);
        self.contact_pushes.push(ContactPush { kind: 4, who: idx as u8, other: 255, dir, duration: 0.1, stun: 0.0, after_parry: None });
    }

    /// Several contacts can push the same player in one physics step. Each callback overwrites the
    /// velocity and the push, so only the order matters; it is Box2D's contact order, which differs
    /// from round to round. Default: shield recoil, disc parry, clash, own shield hit
    /// (13_r27_LevelMaze t150, 13_r28_LevelMaze(004339) t471); a recording's order replaces it.
    fn settle_contact_pushes(&mut self) {
        let order = std::mem::take(&mut self.debug_contact_order);
        let pushes = std::mem::take(&mut self.contact_pushes);
        let prop_hint = std::mem::replace(&mut self.debug_prop_hint, [(0.0, 0.0); NUM_PLAYERS]);
        for i in 0..NUM_PLAYERS {
            let mut mine: Vec<&ContactPush> = pushes.iter().filter(|c| c.who as usize == i).collect();
            if mine.len() < 2 || !self.players[i].alive {
                continue;
            }
            let rank = |c: &ContactPush| {
                let same = |&(k, w, o): &(u8, u8, u8)| k == c.kind && w == c.who && (o == c.other || k == 1 || k == 4);
                // Props are logged without an index: they all take the place of the last one.
                if c.kind == 4 { order.iter().rposition(same) } else { order.iter().position(same) }.unwrap_or(usize::MAX)
            };
            let hint = prop_hint[i];
            let along = |c: &ContactPush| if c.kind == 4 { c.dir.0 * hint.0 + c.dir.1 * hint.1 } else { 0.0 };
            mine.sort_by(|a, b| {
                let key = |c: &ContactPush| (rank(c), if c.kind == 4 { 0 } else { c.kind + 1 });
                key(a).cmp(&key(b)).then(along(a).total_cmp(&along(b)))
            });
            let velocity = mine.iter().all(|c| c.kind == 4).then(|| (self.players[i].vx, self.players[i].vy));
            let mut stunned = false;
            for c in mine {
                if let Some((after, full)) = &c.after_parry {
                    let p = &mut self.players[i];
                    (p.vx, p.vy) = (after.vx, after.vy);
                    if *full {
                        (p.push_timer, p.push_duration, p.push_strength) = (after.push_timer, after.push_duration, after.push_strength);
                        (p.push_dir_x, p.push_dir_y) = (after.push_dir_x, after.push_dir_y);
                        (p.stun_timer, p.stun_over) = (after.stun_timer, after.stun_over);
                        (p.stun_elapsed, p.stun_total) = (after.stun_elapsed, after.stun_total);
                        (p.stunned_dir_x, p.stunned_dir_y) = (after.stunned_dir_x, after.stunned_dir_y);
                        stunned = true;
                    }
                    continue;
                }
                if c.kind != 4 {
                    self.players[i].vx = 0.0;
                    self.players[i].vy = 0.0;
                }
                let stun = if c.kind == 3 && stunned { 0.0 } else { c.stun };
                self.start_pushback(i, c.dir.0, c.dir.1, c.duration, stun);
                stunned |= stun > 0.0;
            }
            if let Some(v) = velocity {
                (self.players[i].vx, self.players[i].vy) = v; // every prop already added its impulse
            }
        }
    }

    /// MeleeCollider-vs-MeleeCollider OnTriggerEnter2D (`Actor.cs:1785, 1837, 1895-1923`,
    /// `Player.cs:2289-2319`). Each slashing player independently tests overlap of its 9-vertex
    /// MeleeCollider polygon against another slashing player's MeleeCollider polygon, checks LOS
    /// from self to other's MeleeCollider transform, and bounces back (36 wu, 0.4s pushback/stun)
    /// when `Dot((self - other_mc).norm, other.up) >= -0.25`.
    /// Runs after DamageCollider/ShieldCollider hits because `DeflectCollider` yields one
    /// FixedUpdate before adding to `deflectedColliders` (`Actor.cs:1939`), so a same-tick kill
    /// on a player facing away is not blocked, while a surviving player still bounces back.
    fn step_melee_clashes(&mut self, swing_live: &[(bool, bool); NUM_PLAYERS], update_dt: f32) {
        let mut active_count = 0usize;
        let mut polys = [[(0.0f32, 0.0f32); 9]; NUM_PLAYERS];
        let mut mc_pos = [(0.0f32, 0.0f32); NUM_PLAYERS];
        for i in 0..NUM_PLAYERS {
            if swing_live[i].0 {
                active_count += 1;
                polys[i] = self.attack_polygon_world_verts(i, false);
                mc_pos[i] = self.attack_collider_pos(i, false);
            }
        }
        if active_count < 2 {
            for p in self.players.iter_mut() {
                p.melee_touch_mask = 0;
            }
            return;
        }
        let mut clashed = [[false; NUM_PLAYERS]; NUM_PLAYERS];
        for i in 0..NUM_PLAYERS {
            if !swing_live[i].0 || !self.players[i].alive {
                self.players[i].melee_touch_mask = 0;
                continue;
            }
            let ix = self.players[i].x;
            let iy = self.players[i].y;
            for j in 0..NUM_PLAYERS {
                let bit = 1u8 << j;
                if j == i || !swing_live[j].0 || !crate::geom::convex_polygons_overlap(&polys[i], &polys[j]) {
                    self.players[i].melee_touch_mask &= !bit;
                    continue;
                }
                // MeleeCollider only has OnTriggerEnter2D (MeleeCollider.cs:19-26): the LOS raycast
                // and clash run once, on the tick the colliders start overlapping (r1_LevelMaze t1333).
                let entered = self.players[i].melee_touch_mask & bit == 0;
                self.players[i].melee_touch_mask |= bit;
                if !entered {
                    continue;
                }
                let (mc_jx, mc_jy) = mc_pos[j];
                // Actor.cs:1785, 1837 & Player.cs:2291: raycast from self to other's MeleeCollider.
                if self.segment_blocked_by_wall(ix, iy, mc_jx, mc_jy) {
                    continue;
                }
                let dx = ix - mc_jx;
                let dy = iy - mc_jy;
                let len = (dx * dx + dy * dy).sqrt().max(1e-5);
                let j_fx = self.players[j].facing.cos();
                let j_fy = self.players[j].facing.sin();
                let dot_j = (dx / len) * j_fx + (dy / len) * j_fy;
                // Actor.cs:1895: !(Dot((base.pos - collider.pos).normalized, collider.up) < -0.25f)
                if dot_j >= -0.25 {
                    let ts_i = self.players[i].time_scaler;
                    let push_x = (dx / len) * 36.0 * ts_i;
                    let push_y = (dy / len) * 36.0 * ts_i;
                    self.players[i].deflected_player_timers[j] = DEFLECT_PHYSICS_FRAMES;
                    self.players[i].slashing = false;
                    self.players[i].slash_phase_timer = 0.0;
                    self.players[i].slash_cd = self.constants.slash.cooldown_s * 1.2;
                    if self.players[i].attacks_left > 0 {
                        self.players[i].attacks_left = 0;
                        self.players[i].is_cooling_attack = true;
                        self.players[i].slash_cd = 0.15;
                    }
                    if update_dt > 0.0 {
                        self.players[i].slash_cd =
                            (self.players[i].slash_cd - update_dt * ts_i).max(0.0);
                    }
                    self.stop_lunge(i, true);
                    self.players[i].vx = 0.0;
                    self.players[i].vy = 0.0;
                    self.start_pushback(i, push_x, push_y, 0.4, 0.4);
                    self.contact_pushes.push(ContactPush {
                        kind: 2,
                        who: i as u8,
                        other: j as u8,
                        dir: (push_x, push_y),
                        duration: 0.4,
                        stun: 0.4,
                        after_parry: None,
                    });
                    clashed[i][j] = true;
                }
            }
        }
        for i in 0..NUM_PLAYERS {
            for j in (i + 1)..NUM_PLAYERS {
                if (clashed[i][j] || clashed[j][i])
                    && self.players[i].alive
                    && self.players[j].alive
                    && !self.players[i].slashing
                    && !self.players[j].slashing
                {
                    self.events.push(SimEvent {
                        event_type: "clash",
                        tick: self.tick,
                        killer_id: Some(i as u8),
                        victim_id: Some(j as u8),
                        cause: None,
                        x: self.players[j].x,
                        y: self.players[j].y,
                    });
                }
            }
        }
    }

    /// Disc.Update (Disc.cs:327-331): a returning disc whose owner is dead goes Free. Discs update before
    /// players, so an owner who dies in Player.Update (fall, burn) or later still pulls it this tick
    /// (r80_LevelPools t492, 230758 r4_LevelRooms t160). `spare`: owners who died in this frame's Update.
    fn free_orphan_discs(&mut self, spare: u8) {
        let drop = -10.0 / self.world_scale();
        for b_idx in 0..MAX_BOOMERANGS {
            let b = &self.boomerangs[b_idx];
            let o = b.owner_id as usize;
            if b.active && b.state == BoomerangState::Returning && (o >= NUM_PLAYERS || (!self.players[o].alive && spare & (1 << o) == 0)) {
                self.start_freeform(b_idx, drop, false);
                self.boomerangs[b_idx].dp.can_be_controlled = false;
                self.boomerangs[b_idx].dp.disable_drill_free = true;
            }
        }
    }

    /// Disc.BecomePublic (Disc.cs:1332-1368), started by the owner's Die: `yield return null`, then
    /// WaitForSeconds(1), both counted in frames. A death in a physics callback comes before that
    /// frame's Update and one in FixedUpdate after the previous frame's, hence dead_wait 1 or 2
    /// (all steady recordings: 61 or 62 records after the first dead one, 62 or 63).
    fn step_public_discs(&mut self, update_dt: f32) {
        self.in_fixed_phase = false;
        if update_dt <= 0.0 {
            return;
        }
        self.free_orphan_discs(0);
        for i in 0..NUM_PLAYERS {
            let p = &mut self.players[i];
            if p.alive {
                continue;
            }
            if p.dead_wait > 0 {
                p.dead_wait -= 1;
                continue;
            }
            p.dead_time += update_dt as f64;
            if p.dead_time >= 0.5 {
                // a mini disc vanishes instead, unless it is one of an ExplosiveDisc burst
                for b in self.boomerangs.iter_mut().filter(|b| b.active && b.is_mini && !b.explosive && b.owner_id as usize == i) {
                    b.active = false;
                    b.state = BoomerangState::Inactive;
                }
            }
            if p.dead_time >= 1.0 {
                for b in self.boomerangs.iter_mut().filter(|b| b.active && b.owner_id as usize == i) {
                    b.public_timer = b.public_timer.max(1.0);
                }
            }
        }
    }

    /// Discs are pooled and nothing resets returnDirection, so a thrown disc starts with the one its
    /// previous flight left. It matters in one tick: a wall hit in the same FixedUpdate as EndThrow
    /// compares against it (Disc.cs:1141). The pool holds 72 discs, so in a round they are all fresh.
    fn next_stale_return_dir(&mut self) -> (f32, f32) {
        if self.debug_stale_return_dirs.is_empty() {
            return (0.0, 0.0);
        }
        self.debug_stale_return_dirs.remove(0)
    }

    /// Player.DropDisc (Player.cs:1731-1770) on unarmed Disarm hit: drops 1 disc in `drop_dir`.
    fn drop_disc_on_disarm(&mut self, idx: usize, dir_x: f32, dir_y: f32) {
        if self.players[idx].boomerangs_held == 0 {
            return;
        }
        let slot = match self.boomerangs.iter().position(|b| !b.active) {
            Some(s) => s,
            None => return,
        };
        let d = self.world_scale();
        let spawn_dist = DISC_SPAWN_DIST_WU / d;
        let px = self.players[idx].x;
        let py = self.players[idx].y;
        let cast_ox = px - dir_x * (0.1 / d);
        let cast_oy = py - dir_y * (0.1 / d);
        let mut dist = spawn_dist;
        // Physics2D.CircleCast (Player.cs:1750), same obstacleLayer cast as ThrowDisc: the Box2D
        // TOI centroid sits 0.005 wu deeper than geometric contact (17_r7_LevelMaze(001423) t233:
        // spawn 0.2603 wu out, not 0.2481; the disc then stops 0.012 wu further along the wall).
        if let Some(hit) = self.toi_cast_obstacles_only(
            cast_ox,
            cast_oy,
            DISC_TRIGGER_R_WU / d,
            dir_x,
            dir_y,
            spawn_dist,
        ) {
            let cd = ((hit.centroid_x - px).powi(2) + (hit.centroid_y - py).powi(2)).sqrt();
            dist = (cd - 0.25 / d).max(0.0);
        }
        let bx = px + dir_x * dist;
        let by = py + dir_y * dist;
        let throw_force = self.disc_throw_force();
        // Player.cs:2219 DropDisc(disarmDirection.normalized * 1.5f) -> StartDropped velocity =
        // throwDirection * throwSpeed * 0.5 (Projectile.cs:378-384): free strength 114, not 76.
        let vx = dir_x * 1.5 * throw_force * 0.5;
        let vy = dir_y * 1.5 * throw_force * 0.5;
        let spd = (vx * vx + vy * vy).sqrt();
        let id = self.next_boomerang_id;
        self.next_boomerang_id += 1;

        self.disc_squished[slot] = false;
        self.disc_shield_touch[slot] = 0;
        let stale_dir = self.next_stale_return_dir();

        self.boomerangs[slot] = Boomerang {
            floor: None,
            floor_touch: 0,
            floor_order: crate::movers::NO_FLOORS,
            parry_tick: None,
            dz_wu: crate::state::DISC_DZ_DROPPED_WU,
            teleport_lock: 0,
            active: true,
            id,
            owner_id: idx as u8,
            x: bx,
            y: by,
            vx,
            vy,
            vs_x: vx,
            vs_y: vy,
            spin_angle: 0.0,
            // Projectile.cs:378-394: StartDropped() sets projectileStartedDropped = true,
            // layer = Collectables, then calls StartFreeform(0f, stayDropped: false, ...)
            // which sets movement = Movement.Free (so CalculateFreeform() runs until < 10 wu/s).
            state: BoomerangState::Free,
            throw_dir_x: dir_x,
            throw_dir_y: dir_y,
            throw_timer: 0.0,
            throw_duration: 0.45,
            throw_strength: throw_force,
            return_timer: 0.0,
            return_dir_x: stale_dir.0,
            return_dir_y: stale_dir.1,
            free_strength: spd * self.constants.boomerang.wall_bounce_restitution,
            speed_limit: self.disc_base_speed_limit(),
            aim_power: 0.0,
            is_spinning: false,
            spin_angle_deg: 0.0,
            spin_timer: 0.0,
            can_home: false,
            homing_radius: 7.0 / d,
            can_collide_with_owner: false,
            can_be_picked_up: true,
            projectile_started_dropped: true,
            is_mini: false,
            switch_touch: 0,
            damage_touch_mask: 0,
            was_just_deflected: false,
            was_just_deflected_timer: 0.0,
            spawned_this_tick: false,
            time_scaler: 1.0,
            public_timer: 0.0,
            bounces: 0,
            age: 0.0,
            explosive: false,
            fuse_timer: 0.0,
            has_fire: false,
            is_burning: false,
            fire_distance: 0.0,
            deflected_by: None,
            parry_grace_timer: 0.0,
            orbit_timer: 0.0,
            orbit_is_charged: false,
            dp: Default::default(),
        };
        self.disc_init_squish(slot);
        // Player.cs:1760-1767: DropDisc calls disc.Init(isDropped: true) -> StartFreeform() BEFORE
        // `HasDiscs--`, so Disc.cs:1117 (`HasDiscs == 0`) is false and DropDisc never sets IsDisarmed.
        self.pwd_on_drop(slot, idx);
        self.players[idx].boomerangs_held = self.players[idx].boomerangs_held.saturating_sub(1);
    }

    /// Exact `Projectile.OnTriggerEnter2D(MeleeCollider)` + `Actor.OnMeleeColliderTriggered(Disc)`
    /// (Projectile.cs:570-625, Disc.cs:1187-1197, Actor.cs:1850-1895).
    /// Returns `Some(owner_idx)` when `Projectile.cs:608-611` requests
    /// `owner.DeflectColliderImmediately(meleeCollider)`.
    fn parry_boomerang(&mut self, player_idx: usize, boom_idx: usize) -> Option<usize> {
        self.boomerangs[boom_idx].parry_tick = Some(self.tick);
        self.disc_parry_in_callback[boom_idx] = self.in_callback_phase;
        if !self.in_callback_phase {
            self.swing_kept_by_parry[player_idx] =
                (self.is_player_slash_active(player_idx), self.is_player_disarm_active(player_idx));
        }
        let mut deflect_owner: Option<usize> = None;
        let d = self.world_scale();
        let px = self.players[player_idx].x;
        let py = self.players[player_idx].y;
        let bx = self.boomerangs[boom_idx].x;
        let by = self.boomerangs[boom_idx].y;
        let owner_idx = self.boomerangs[boom_idx].owner_id as usize;
        let is_own = owner_idx == player_idx;
        // Projectile.cs:598 checks `movement != Movement.Dropped` (NOT projectileStartedDropped),
        // whereas Actor.cs:1857 skips parry recoil/event when `Dropped || projectileStartedDropped`.
        let disc_is_dropped = self.boomerangs[boom_idx].state == BoomerangState::Dropped;
        let actor_ignores_parry = disc_is_dropped || self.boomerangs[boom_idx].projectile_started_dropped;
        let was_full_charge = self.boomerangs[boom_idx].aim_power >= 1.0;
        let pre_disc_vs_x = self.boomerangs[boom_idx].vs_x;
        let pre_disc_vs_y = self.boomerangs[boom_idx].vs_y;
        let disc_ts = self.boomerangs[boom_idx].time_scaler;

        if !self.boomerangs[boom_idx].projectile_started_dropped && !self.boomerangs[boom_idx].explosive {
            self.boomerangs[boom_idx].can_collide_with_owner = true;
        }

        // Deflection normal = (disc.pos - parrier.pos).normalized in 3D, then truncated to 2D
        // (Projectile.cs:570): disc and player sit 0.5 wu apart in z (22 parries, 18 exact).
        let dz2 = (self.boomerangs[boom_idx].dz_wu / d).powi(2);
        let mut nx = bx - px;
        let mut ny = by - py;
        let nlen = (nx * nx + ny * ny + dz2).sqrt();
        if (nx * nx + ny * ny).sqrt() > 1e-5 {
            nx /= nlen;
            ny /= nlen;
        } else {
            nx = self.players[player_idx].facing.cos();
            ny = self.players[player_idx].facing.sin();
        }

        let cur_vx = self.boomerangs[boom_idx].vx;
        let cur_vy = self.boomerangs[boom_idx].vy;
        let cur_spd = (cur_vx * cur_vx + cur_vy * cur_vy).sqrt();
        let mut vin_x = cur_vx;
        let mut vin_y = cur_vy;
        let vaway_x = -nx * cur_spd;
        let vaway_y = -ny * cur_spd;
        if cur_spd > 1e-5 {
            let dot_vn = (cur_vx / cur_spd) * nx + (cur_vy / cur_spd) * ny;
            if dot_vn > 0.0 {
                vin_x = vaway_x;
                vin_y = vaway_y;
            } else if dot_vn > -0.5 {
                vin_x = cur_vx * 0.25 + vaway_x * 0.75;
                vin_y = cur_vy * 0.25 + vaway_y * 0.75;
            }
        }
        if cur_spd < 0.1 / d {
            vin_x = -nx;
            vin_y = -ny;
        }

        // Anti-owner -45° rotation & anti-parrier normal flip (Projectile.cs:587-594)
        let refl_dir = |vx: f32, vy: f32, rnx: f32, rny: f32| -> (f32, f32) {
            let dot = vx * rnx + vy * rny;
            let rx = vx - 2.0 * dot * rnx;
            let ry = vy - 2.0 * dot * rny;
            let rl = (rx * rx + ry * ry).sqrt().max(1e-6);
            (rx / rl, ry / rl)
        };
        if owner_idx < NUM_PLAYERS {
            let ox = self.players[owner_idx].x - bx;
            let oy = self.players[owner_idx].y - by;
            let ol = (ox * ox + oy * oy + dz2).sqrt();
            if ol > 1e-5 {
                let (rx, ry) = refl_dir(vin_x, vin_y, nx, ny);
                if rx * (ox / ol) + ry * (oy / ol) > 0.9 {
                    let (rot_x, rot_y) = rotate_deg(vin_x, vin_y, -45.0);
                    vin_x = rot_x;
                    vin_y = rot_y;
                }
            }
        }
        {
            let pax = px - bx;
            let pay = py - by;
            let pal = (pax * pax + pay * pay + dz2).sqrt();
            if pal > 1e-5 {
                let (rx, ry) = refl_dir(vin_x, vin_y, nx, ny);
                if rx * (pax / pal) + ry * (pay / pal) > 0.9 {
                    nx = -nx;
                    ny = -ny;
                }
            }
        }

        self.boomerangs[boom_idx].can_home = false;
        self.boomerangs[boom_idx].was_just_deflected = true;
        self.boomerangs[boom_idx].was_just_deflected_timer = DISC_DEFLECTED_DUR_S;
        if !disc_is_dropped && is_own {
            self.boomerangs[boom_idx].aim_power = 1.0;
        }

        self.disc_bounce(boom_idx, vin_x, vin_y, nx, ny, false);

        if !disc_is_dropped {
            if is_own {
                // Own boomerang: StartThrow(reset: true) (Projectile.cs:602-603, Disc.cs:869-904)
                let b = &mut self.boomerangs[boom_idx];
                let spd = (b.vx * b.vx + b.vy * b.vy).sqrt().max(1e-5);
                b.throw_dir_x = b.vx / spd;
                b.throw_dir_y = b.vy / spd;
                b.state = BoomerangState::Throwing;
                b.throw_timer = 0.0;
                b.throw_duration = 0.45;
                b.throw_strength = (DISC_THROW_SPEED_WU / d) * (1.0 + b.aim_power);
                let init_spd = (b.throw_strength * (1.0 / DISC_MASS) * self.dt) * 9.0 * b.time_scaler;
                b.vx = b.throw_dir_x * init_spd;
                b.vy = b.throw_dir_y * init_spd;
                b.vs_x = b.vx;
                b.vs_y = b.vy;
                b.is_spinning = false;
                b.orbit_timer = 0.0;
                b.orbit_is_charged = false;
            } else {
                // Enemy boomerang: StartFreeform(2000f) — preserves original owner_id!
                self.start_freeform(boom_idx, 2000.0 / d, false);
                // Projectile.cs:608-611: if the deflected disc is closer to its owner than the
                // slasher's MeleeCollider transform (3D Vector3 magnitude; disc z=-0.75, mc z=0),
                // spare the owner from this MeleeCollider for 10 physics frames.
                if owner_idx < NUM_PLAYERS && self.players[owner_idx].alive {
                    let (mc_x, mc_y) = self.attack_collider_pos(player_idx, false);
                    let ox = self.players[owner_idx].x;
                    let oy = self.players[owner_idx].y;
                    let d_disc_sq = ((bx - ox) * d).powi(2) + ((by - oy) * d).powi(2) + (-0.75f32).powi(2);
                    let d_mc_sq = ((mc_x - ox) * d).powi(2) + ((mc_y - oy) * d).powi(2);
                    if d_disc_sq < d_mc_sq {
                        deflect_owner = Some(owner_idx);
                    }
                }
            }
        } else {
            // Slashing a Dropped disc knocks it away while keeping it Dropped (Projectile.cs:614-621)
            let boost = if self.boomerangs[boom_idx].explosive {
                12.0 / d
            } else {
                24.0 / d
            };
            self.start_freeform(boom_idx, boost, true);
        }

        // Actor.OnMeleeColliderTriggered(Disc) lines 1857-1895: per-collider 10-tick deflect immunity!
        self.players[player_idx].deflected_disc_timers[boom_idx] = DEFLECT_PHYSICS_FRAMES;
        if actor_ignores_parry {
            self.pwd_on_parry(boom_idx);
            return deflect_owner;
        }

        self.players[player_idx].parries += 1;
        self.players[player_idx].tick_parries += 1;
        self.players[player_idx].slashing = false;
        self.players[player_idx].slash_phase_timer = 0.0;
        self.players[player_idx].slash_cd = self.constants.slash.cooldown_s * 1.2;
        if self.players[player_idx].attacks_left > 0 {
            self.players[player_idx].attacks_left = 0;
            self.players[player_idx].is_cooling_attack = true;
            self.players[player_idx].slash_cd = 0.15;
        }
        self.stop_lunge(player_idx, true);

        // Reflect parrier velocity (Actor.cs:1879, 1892): Unity normalizes
        // `(collider.transform.position - base.transform.position)` in 3D (dz = 0.5 wu)
        // before casting to Vector2, shortening the 2D reflection normal by L2 / L3.
        let p_vs_x = self.players[player_idx].vs_x;
        let p_vs_y = self.players[player_idx].vs_y;
        let p_ts = self.players[player_idx].time_scaler;
        let dz = self.boomerangs[boom_idx].dz_wu / d;
        let d_to_disc_x = bx - px;
        let d_to_disc_y = by - py;
        let d_to_disc_len3 =
            (d_to_disc_x * d_to_disc_x + d_to_disc_y * d_to_disc_y + dz * dz).sqrt().max(1e-5);
        let dnx = d_to_disc_x / d_to_disc_len3;
        let dny = d_to_disc_y / d_to_disc_len3;
        let dot_p = p_vs_x * dnx + p_vs_y * dny;
        self.players[player_idx].vx = p_vs_x - 2.0 * dot_p * dnx;
        self.players[player_idx].vy = p_vs_y - 2.0 * dot_p * dny;

        // Full-charge parry pushback + 0.8s stun (Actor.cs:1875-1888)
        if was_full_charge {
            let num = ((1.0 / p_ts) * disc_ts).max((1.0 / disc_ts) * p_ts);
            let mut kb_x = -(p_vs_x - pre_disc_vs_x) * 1.2 * num * d;
            let mut kb_y = -(p_vs_y - pre_disc_vs_y) * 1.2 * num * d;
            if (kb_x * kb_x + kb_y * kb_y).sqrt() < 1.0 {
                kb_x = -dnx * 80.0;
                kb_y = -dny * 80.0;
            }
            self.start_pushback(player_idx, kb_x, kb_y, 0.3, 0.8);
        }

        self.tick_stats[player_idx][STAT_PARRIES] += 1;
        self.events.push(SimEvent {
            event_type: "parry",
            tick: self.tick,
            killer_id: Some(player_idx as u8),
            victim_id: None,
            cause: Some("slash_parry"),
            x: bx,
            y: by,
        });
        self.pwd_on_parry(boom_idx);
        deflect_owner
    }

    /// Exact `Actor.cs:1786-1792` for interactive solid walls (WobblyObstacle bamboo/tree/shrub).
    fn ray_hits_wall_first(&self, ax: f32, ay: f32, target_wall_idx: usize) -> bool {
        let shape = &self.arena.solid_walls[target_wall_idx];
        if point_in_shape(ax, ay, shape) {
            return true;
        }
        let (cx, cy) = shape.position();
        let dx = cx - ax;
        let dy = cy - ay;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < 1e-4 {
            return true;
        }
        let ux = dx / dist;
        let uy = dy / dist;
        // (b - a).magnitude is 3D: the ray runs a little past the object's position
        let reach = dist.hypot((shape.pos_z + 0.25) / self.world_scale());
        let Some(t_target) = ray_shape_dist(ax, ay, ux, uy, reach, shape) else { return false };
        for (other_idx, wall) in self.arena.solid_walls.iter().enumerate() {
            if other_idx == target_wall_idx {
                continue;
            }
            if let Some(t) = ray_shape_dist(ax, ay, ux, uy, t_target, wall) {
                if t > 1e-4 && t < t_target - 1e-4 {
                    return false;
                }
            }
        }
        for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
            if self.prop_broken[prop_idx] || !prop.blocks_movement {
                continue;
            }
            if let Some(t) = ray_shape_dist(ax, ay, ux, uy, t_target, &prop.shape) {
                if t > 1e-4 && t < t_target - 1e-4 {
                    return false;
                }
            }
        }
        true
    }

    /// Exact `Actor.cs:1786-1792`: `Physics2D.Raycast(pos, dir, dist, obstacleLayer).collider == prop`.
    fn ray_hits_prop_first(&self, ax: f32, ay: f32, target_prop_idx: usize) -> bool {
        let shape = &self.arena.breakable_props[target_prop_idx].shape;
        if point_in_shape(ax, ay, shape) {
            return true;
        }
        let (cx, cy) = shape.position();
        let dx = cx - ax;
        let dy = cy - ay;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < 1e-4 {
            return true;
        }
        let ux = dx / dist;
        let uy = dy / dist;
        // (b - a).magnitude is 3D: the ray runs a little past the object's position
        let reach = dist.hypot((shape.pos_z + 0.25) / self.world_scale());
        let Some(t_target) = ray_shape_dist(ax, ay, ux, uy, reach, shape) else { return false };
        for wall in &self.arena.solid_walls {
            if let Some(t) = ray_shape_dist(ax, ay, ux, uy, t_target, wall) {
                if t > 1e-4 && t < t_target - 1e-4 {
                    return false;
                }
            }
        }
        for (other_idx, prop) in self.arena.breakable_props.iter().enumerate() {
            if other_idx == target_prop_idx || self.prop_broken[other_idx] || !prop.blocks_movement
            {
                continue;
            }
            if let Some(t) = ray_shape_dist(ax, ay, ux, uy, t_target, &prop.shape) {
                if t > 1e-4 && t < t_target - 1e-4 {
                    return false;
                }
            }
        }
        true
    }

    /// Physics2D.Raycast(a, (b - a).normalized, (b - a).magnitude) between transforms at different
    /// heights: the length is the 3D distance, so the 2D ray runs past b by a little. LevelMaze's
    /// switches are 0.05 wu in front of a wall and 1 wu above the player: that overshoot hits it.
    fn segment_blocked_by_wall_z(&self, ax: f32, ay: f32, bx: f32, by: f32, dz: f32) -> bool {
        let d2 = (bx - ax).hypot(by - ay);
        if d2 < 1e-4 {
            return false;
        }
        let k = d2.hypot(dz) / d2;
        self.segment_blocked_by_wall(ax, ay, ax + (bx - ax) * k, ay + (by - ay) * k)
    }

    pub(crate) fn segment_blocked_by_wall(&self, ax: f32, ay: f32, bx: f32, by: f32) -> bool {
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

    /// Exact `Player.ThrowDisc()` + `Disc.Init()` double `StartThrow()` (Player.cs:1636-1729, Disc.cs:244,304,869-914).
    fn throw_boomerang(&mut self, idx: usize) {
        let slot = match self.boomerangs.iter().position(|b| !b.active) {
            Some(s) => s,
            None => {
                return;
            }
        };

        let d = self.world_scale();
        // Exact charge curve (Actor.Aim lines 2509-2518)
        let min_c = self.constants.boomerang.min_charge_time_s;
        let max_c = self.constants.boomerang.max_charge_time_s;
        let charge_timer = self.players[idx].charge_timer;
        let aim_power = if charge_timer < min_c {
            0.0
        } else {
            let t = ((charge_timer - min_c) / (max_c - min_c).max(1e-4)).clamp(0.0, 1.0);
            (1.0 - (FRAC_PI_2 * t).cos()).clamp(0.0, 1.0)
        };

        // Disc.Init() calls base.Init()->StartThrow(reset=false) AND StartThrow(reset=false, inherit=true)!
        // Because speedLimit is not reset inside StartThrow, it is scaled TWICE: 45 * (1 + 0.5 * aimPower)^2!
        let base_limit = self.disc_base_speed_limit();
        let s1 = base_limit + base_limit * aim_power * 0.5;
        let speed_limit = s1 + s1 * aim_power * 0.5;
        let throw_duration = 0.45 - aim_power * 0.15;
        let base_throw_force = self.disc_throw_force();
        let throw_strength = base_throw_force * (1.0 + aim_power);
        let time_scaler = self.players[idx].time_scaler;
        let init_spd = (throw_strength * (1.0 / DISC_MASS) * self.dt) * 9.0 * time_scaler;

        // (AI RotateSnapTo before the throw: applied in step_player_input_actions, see snap_aim.)
        // Spawn offset = 0.75 wu along transform.up with wall CircleCast (Player.cs:1663-1668)
        // ThrowDisc runs in PlayerInput.Update: transform is the InterpolatedTransform render pose,
        // lerp/slerp(previous fixed pose, current, interp_factor) (372 controlled launches).
        let (px, py, facing) = {
            let p = &self.players[idx];
            if self.interp_factor < 1.0 {
                let a = self.interp_factor.clamp(0.0, 1.0);
                let dfc = wrap_angle(p.facing - p.prev_facing);
                (p.prev_x + (p.x - p.prev_x) * a, p.prev_y + (p.y - p.prev_y) * a, p.prev_facing + slerp_step(dfc, a))
            } else {
                (p.x, p.y, p.facing)
            }
        };
        let up_x = facing.cos();
        let up_y = facing.sin();
        let spawn_dist = DISC_SPAWN_DIST_WU / d;
        let mut bx = px + up_x * spawn_dist;
        let mut by = py + up_y * spawn_dist;
        let cast_ox = px - up_x * (0.1 / d);
        let cast_oy = py - up_y * (0.1 / d);
        if let Some(hit) = self.toi_cast_obstacles_only(
            cast_ox,
            cast_oy,
            DISC_TRIGGER_R_WU / d,
            up_x,
            up_y,
            spawn_dist * 2.0,
        ) {
            let tdx = hit.point_x - px;
            let tdy = hit.point_y - py;
            let tdl = (tdx * tdx + tdy * tdy).sqrt();
            if tdl > 1e-5 {
                bx = hit.centroid_x - (tdx / tdl) * (0.1 / d);
                by = hit.centroid_y - (tdy / tdl) * (0.1 / d);
            } else {
                bx = hit.centroid_x;
                by = hit.centroid_y;
            }
        }

        // throwDirection = canWalk && lastInputMove.mag > 0 ? lastInputMove.norm : transform.up (Player.cs:1671-1675)
        let (dir_x, dir_y) = {
            let lx = self.players[idx].last_input_x;
            let ly = self.players[idx].last_input_y;
            let llen = (lx * lx + ly * ly).sqrt();
            if self.players[idx].can_walk && llen > 1e-6 {
                (lx / llen, ly / llen)
            } else {
                (up_x, up_y)
            }
        };

        let spin_angle_deg = self.players[idx].compute_flick_spin_deg();
        let explosive = self.players[idx].has_powerup(PowerUpKind::Explosive);
        let fuse_s = self.constants.powerups.explosive.fuse_after_impact_s;
        let id = self.next_boomerang_id;
        self.next_boomerang_id += 1;

        let base_vx = dir_x * init_spd;
        let base_vy = dir_y * init_spd;
        let vx = base_vx + self.players[idx].vx;
        let vy = base_vy + self.players[idx].vy;
        let homing_r = (7.0 / d) + (7.0 / d) * aim_power;

        self.disc_squished[slot] = false;
        self.disc_shield_touch[slot] = 0;
        let stale_dir = self.next_stale_return_dir();

        self.boomerangs[slot] = Boomerang {
            floor: None,
            floor_touch: 0,
            floor_order: crate::movers::NO_FLOORS,
            parry_tick: None,
            dz_wu: crate::state::DISC_DZ_THROWN_WU,
            teleport_lock: 0,
            active: true,
            id,
            owner_id: idx as u8,
            x: bx,
            y: by,
            vx,
            vy,
            vs_x: base_vx,
            vs_y: base_vy,
            spin_angle: 0.0,
            state: BoomerangState::Throwing,
            throw_dir_x: dir_x,
            throw_dir_y: dir_y,
            throw_timer: 0.0,
            throw_duration,
            throw_strength,
            return_timer: 0.0,
            return_dir_x: stale_dir.0,
            return_dir_y: stale_dir.1,
            free_strength: 0.0,
            speed_limit,
            aim_power,
            is_spinning: true,
            spin_angle_deg,
            spin_timer: 0.0,
            can_home: self.homing_enabled,
            homing_radius: homing_r,
            can_collide_with_owner: false,
            can_be_picked_up: !explosive,
            projectile_started_dropped: false,
            is_mini: false,
            switch_touch: 0,
            damage_touch_mask: 0,
            was_just_deflected: false,
            was_just_deflected_timer: 0.0,
            spawned_this_tick: true,
            time_scaler,
            public_timer: 0.0,
            bounces: 0,
            age: 0.0,
            explosive,
            fuse_timer: if explosive { fuse_s } else { 0.0 },
            has_fire: self.players[idx].has_fire_powerup,
            is_burning: false,
            fire_distance: 0.0,
            deflected_by: None,
            parry_grace_timer: 0.0,
            orbit_timer: 0.0,
            orbit_is_charged: false,
            dp: Default::default(),
        };
        self.disc_init_squish(slot);

        self.pwd_on_throw(slot, idx);
        let p = &mut self.players[idx];
        p.attacks_left = p.attacks_left.saturating_sub(1);
        p.boomerangs_held = p.boomerangs_held.saturating_sub(1);

        self.tick_stats[idx][STAT_THROWS] += 1;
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

    /// Exact `Player.TriggerDisc()` -> `Disc.TriggerOrbiter()` (`Player.cs:1772-1799`, `Disc.cs:1084-1097`):
    /// Slings an owned orbit-charged boomerang tangentially along its current velocity direction
    /// (fallback owner facing) at `orbiter_launch_speed` (`34.1764 pd/s`).
    fn try_trigger_orbiter(&mut self, idx: usize) -> bool {
        let mut target_slot: Option<usize> = None;
        for b_idx in 0..MAX_BOOMERANGS {
            let b = self.boomerangs[b_idx];
            if b.active && b.owner_id == idx as u8 && b.orbit_is_charged {
                target_slot = Some(b_idx);
                break;
            }
        }
        let Some(b_idx) = target_slot else {
            return false;
        };

        let base_throw_force = self.disc_throw_force();
        let launch_speed = self.constants.boomerang.orbiter_launch_speed;
        let owner_facing = self.players[idx].facing;
        let bx;
        let by;
        {
            let b = &mut self.boomerangs[b_idx];
            let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
            let (dir_x, dir_y) = if spd > 1e-5 {
                (b.vx / spd, b.vy / spd)
            } else {
                (owner_facing.cos(), owner_facing.sin())
            };
            b.aim_power = 1.0;
            b.speed_limit = launch_speed;
            if spd > 1e-5 {
                b.vx *= 2.0;
                b.vy *= 2.0;
            } else {
                b.vx = dir_x * launch_speed;
                b.vy = dir_y * launch_speed;
            }
            clamp_magnitude(&mut b.vx, &mut b.vy, launch_speed);
            b.vs_x = b.vx;
            b.vs_y = b.vy;
            b.throw_dir_x = dir_x;
            b.throw_dir_y = dir_y;
            b.state = BoomerangState::Throwing;
            b.throw_timer = 0.0;
            b.throw_duration = 0.30;
            b.throw_strength = base_throw_force * 2.0;
            b.spin_angle = 0.0;
            b.spin_angle_deg = 0.0;
            b.is_spinning = false;
            b.spin_timer = 0.0;
            b.can_home = self.homing_enabled;
            b.orbit_is_charged = false;
            b.orbit_timer = 0.0;
            bx = b.x;
            by = b.y;
        }

        self.events.push(SimEvent {
            event_type: "orbiter_launch",
            tick: self.tick,
            killer_id: Some(idx as u8),
            victim_id: None,
            cause: Some("orbit"),
            x: bx,
            y: by,
        });
        true
    }

    fn detonate_boomerang(&mut self, b_idx: usize) {
        if !self.boomerangs[b_idx].active {
            return;
        }
        let b = self.boomerangs[b_idx];
        // Grenade.Explode runs in Update and uses transform.position: the disc's
        // InterpolatedTransform render pose (full-state recordings: blast centre =
        // lerp(previous pose, pose, interpolation factor) to 1e-4 wu, 2 of 2).
        let (bx, by) = self.pwd_render_pos(&b);
        let owner_id = b.owner_id;
        let killer = b.deflected_by.or(Some(owner_id));
        let blast_r = self.constants.powerups.explosive.blast_radius;

        self.boomerangs[b_idx].active = false;
        self.boomerangs[b_idx].state = BoomerangState::Inactive;

        // Schedule owner's explosive boomerang respawn after 1.75s (Grenade.cs:77,135)
        // Disc.Explode: a mini disc does not bring a new disc (Disc.cs:1277-1281)
        if self.players[owner_id as usize].alive && !b.is_mini {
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
                kind: 0,
                fire_spawned: false,
                is_mini: false,
            };
            self.pwd_on_detonate(ex_slot, &b);
        }

        self.events.push(SimEvent {
            event_type: "explosion",
            tick: self.tick,
            killer_id: killer,
            victim_id: None,
            cause: Some("explosive"),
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
                    cause: Some("explosion"),
                    x: cx,
                    y: cy,
                });
            }
        }
    }

    /// Exact `Explosion.RunTimers()` + `KillPlayersInRange()` (Explosion.cs:273-340):
    /// - Weighted cubic Bezier `radiusCurve`
    /// - Fizzles immediately if center is inside an obstacle
    /// - Destroys map Powerup books in unobstructed blast range
    /// - Continuous `OnDamageColliderStay` / `OnShieldColliderStay` (no permanent immunity for dashing players!)
    fn step_explosions(&mut self, dt: f32) {
        let d = self.world_scale();
        let damage_r = PLAYER_DAMAGE_R_WU / d;
        let shield_r = PLAYER_SHIELD_R_WU / d;
        let book_r = POWERUP_BOOK_R_WU / d;
        let kills_owner = self.constants.powerups.explosive.kills_owner;

        for ex_idx in 0..MAX_EXPLOSIONS {
            if !self.explosions[ex_idx].active {
                continue;
            }
            self.explosions[ex_idx].timer += dt;
            let ex = self.explosions[ex_idx];
            if self.is_point_in_obstacle(ex.x, ex.y) || ex.timer >= ex.duration {
                self.explosions[ex_idx].active = false;
                continue;
            }
            self.pwd_explosion_tick(ex_idx);
            if ex.timer <= 0.0 || ex.timer > ex.lethal_duration {
                continue;
            }
            let cur_r = ex.current_radius();

            // Destroy powerup books in blast range (Explosion.cs:290-293)
            for k_idx in 0..MAX_BOOKS {
                if !self.books[k_idx].active {
                    continue;
                }
                let bx = self.books[k_idx].x;
                let by = self.books[k_idx].y;
                let dist = ((bx - ex.x).powi(2) + (by - ex.y).powi(2)).sqrt();
                if dist <= cur_r + book_r && !self.segment_blocked_by_wall(ex.x, ex.y, bx, by) {
                    self.books[k_idx].active = false;
                }
            }

            for k in 0..NUM_PLAYERS {
                let q = &self.decoys[k].body;
                if q.alive
                    && !q.dashing
                    && (q.x - ex.x).hypot(q.y - ex.y) <= cur_r + damage_r
                    && !self.segment_blocked_by_wall(ex.x, ex.y, q.x, q.y)
                {
                    self.decoys[k].body.alive = false;
                }
            }

            // Players: continuous stay check EVERY tick (no permanent hit_players_mask!)
            for p_idx in 0..NUM_PLAYERS {
                if !self.players[p_idx].can_be_hit()
                    || self.players[p_idx].dashing
                    || self.players[p_idx].invuln_timer > 0.0
                {
                    continue;
                }
                if p_idx == ex.owner_id as usize && !kills_owner {
                    continue;
                }
                let px = self.players[p_idx].x;
                let py = self.players[p_idx].y;
                let dist = ((px - ex.x).powi(2) + (py - ex.y).powi(2)).sqrt();
                let is_shielded = self.players[p_idx].has_powerup(PowerUpKind::Shield);
                let col_r = if is_shielded { shield_r } else { damage_r };
                if dist <= cur_r + col_r && !self.segment_blocked_by_wall(ex.x, ex.y, px, py) {
                    if is_shielded {
                        // Player.OnShieldColliderStay (Player.cs:2452-2461): 40 wu, 0.5s push, 0.6s stun
                        let dx = px - ex.x;
                        let dy = py - ex.y;
                        let dl = (dx * dx + dy * dy).sqrt().max(1e-5);
                        // (player - blast).normalized is a Vector3 and the blast sits about
                        // 1.8 wu above the player (z -2.0..-2.15 against -0.25 in full-state
                        // recordings), so the 2D push is shorter than 40: pushStrength
                        // 19457 = 500 * 38.9 at 7.36 wu.
                        let h = dl * d;
                        let ts = self.players[p_idx].time_scaler * h / (h * h + 1.8 * 1.8).sqrt();
                        self.break_shield_with_pushback(
                            p_idx,
                            ex.killer_id,
                            "explosion",
                            (dx / dl) * 40.0 * ts,
                            (dy / dl) * 40.0 * ts,
                            0.5,
                            0.6,
                        );
                    } else if !self.pwd_explosion_hit(ex_idx, p_idx) {
                        self.apply_lethal_hit(p_idx, ex.killer_id, "explosion", false);
                    }
                }
            }
        }
    }

    /// Projectile.StartFreeform + Disc.StartFreeform (Projectile.cs:387-399, Disc.cs:1109-1134).
    fn start_freeform(&mut self, b_idx: usize, speed_boost: f32, stay_dropped: bool) {
        let rest = self.constants.boomerang.wall_bounce_restitution;
        let b = &mut self.boomerangs[b_idx];
        let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
        let (fx, fy) = if spd > 1e-5 {
            (b.vx / spd, b.vy / spd)
        } else {
            (0.0, 0.0)
        };
        b.free_strength = spd * rest;
        b.orbit_timer = 0.0;
        b.orbit_is_charged = false;
        if !stay_dropped {
            b.state = BoomerangState::Free;
        }
        if speed_boost > 0.0 {
            let imp = (speed_boost * (1.0 / DISC_MASS)) * b.time_scaler;
            b.vx += fx * imp;
            b.vy += fy * imp;
        }
        let owner_idx = b.owner_id as usize;
        if owner_idx < NUM_PLAYERS && self.players[owner_idx].boomerangs_held == 0 {
            self.players[owner_idx].disarmed = true;
        }
    }

    /// Disc.ApplyHoming (Disc.cs:942-979).
    fn apply_disc_homing(&mut self, b_idx: usize) {
        let b = self.boomerangs[b_idx];
        if !b.can_home {
            return;
        }
        let vmag = (b.vx * b.vx + b.vy * b.vy).sqrt();
        if vmag <= 1e-5 {
            return;
        }
        let vdx = b.vx / vmag;
        let vdy = b.vy / vmag;
        let mut best_dist = b.homing_radius;
        let mut target: Option<usize> = None;
        let dz = b.dz_wu / self.world_scale();

        for p_idx in 0..NUM_PLAYERS {
            let p = &self.players[p_idx];
            if !p.alive || p_idx == b.owner_id as usize || p.dashing {
                continue;
            }
            let dx = p.x - b.x;
            let dy = p.y - b.y;
            // distance and direction are 3D here (r75_LevelPools 20261222 t307: 0.7493, not 0.7617)
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist < best_dist && dist > 1e-5 {
                let dot = (dx / dist) * vdx + (dy / dist) * vdy;
                if dot > 0.75 {
                    best_dist = dist;
                    target = Some(p_idx);
                }
            }
        }
        // Every decoy is an opponent of every disc, its owner's own included (Disc.cs:942, AreOpponents)
        let mut at = target.map(|i| (self.players[i].x, self.players[i].y));
        for q in self.decoys.iter().map(|q| &q.body).filter(|q| q.alive && !q.dashing) {
            let (dx, dy) = (q.x - b.x, q.y - b.y);
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist < best_dist && dist > 1e-5 && (dx / dist) * vdx + (dy / dist) * vdy > 0.75 {
                best_dist = dist;
                at = Some((q.x, q.y));
            }
        }
        let Some((tx, ty)) = at else { return };

        let mut lhs_x = tx - b.x;
        let mut lhs_y = ty - b.y;
        let mut lhs_mag = (lhs_x * lhs_x + lhs_y * lhs_y).sqrt();
        if lhs_mag <= b.homing_radius && lhs_mag > 1e-5 {
            let lhs_dx = lhs_x / lhs_mag;
            let lhs_dy = lhs_y / lhs_mag;
            let num2 = lhs_x * b.throw_dir_x + lhs_y * b.throw_dir_y;
            if num2 < 0.75 {
                let scale = 0.75 + (b.aim_power * 0.8).clamp(0.0, 1.0) * 0.25;
                lhs_x = lhs_dx * lhs_mag * scale;
                lhs_y = lhs_dy * lhs_mag * scale;
                lhs_mag = (lhs_x * lhs_x + lhs_y * lhs_y).sqrt();
            }
            if !self.segment_blocked_by_wall(b.x, b.y, b.x + lhs_dx * lhs_mag, b.y + lhs_dy * lhs_mag)
            {
                let base_throw = self.disc_throw_force();
                let force_mag = base_throw * 1.25 + base_throw * b.aim_power * 3.0;
                let dv = force_mag * (1.0 / DISC_MASS) * self.dt * b.time_scaler;
                let bm = &mut self.boomerangs[b_idx];
                bm.vx += lhs_dx * dv;
                bm.vy += lhs_dy * dv;
                clamp_magnitude(&mut bm.vx, &mut bm.vy, vmag);
            }
        }
    }

    /// Exact `Projectile.Bounce()` + `Disc.Bounce()` (Projectile.cs:407-422, Disc.cs:1136-1152).
    fn disc_bounce(
        &mut self,
        b_idx: usize,
        coll_vx: f32,
        coll_vy: f32,
        nx: f32,
        ny: f32,
        _collided_with_obstacle: bool,
    ) {
        let rest = self.constants.boomerang.wall_bounce_restitution;
        let base_throw_force = self.disc_throw_force();
        let dt = self.dt;
        let owner_idx = self.boomerangs[b_idx].owner_id as usize;
        let owner_retrieve = if owner_idx < NUM_PLAYERS && self.players[owner_idx].alive {
            self.players[owner_idx].retrieve_charge
        } else {
            0.0
        };

        let mut cvx = coll_vx;
        let mut cvy = coll_vy;
        let cv_spd = (cvx * cvx + cvy * cvy).sqrt();
        let min_floor = self.boomerangs[b_idx].speed_limit * 0.05;
        if cv_spd < min_floor && cv_spd > 1e-6 {
            let s = min_floor / cv_spd;
            cvx *= s;
            cvy *= s;
        }

        let dot_vn = cvx * nx + cvy * ny;
        let refl_x = (cvx - 2.0 * dot_vn * nx) * rest;
        let refl_y = (cvy - 2.0 * dot_vn * ny) * rest;

        let mut trigger_freeform = false;
        {
            let b = &mut self.boomerangs[b_idx];
            b.vx = refl_x;
            b.vy = refl_y;
            b.bounces += 1;

            if b.state == BoomerangState::Throwing {
                if b.throw_timer > b.throw_duration * 0.1 {
                    b.throw_timer -= 0.01;
                }
                let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
                if spd > 1e-5 {
                    b.throw_dir_x = b.vx / spd;
                    b.throw_dir_y = b.vy / spd;
                }
            } else if b.state == BoomerangState::Returning {
                let cv_len = (cvx * cvx + cvy * cvy).sqrt();
                let dot_ret = if cv_len > 1e-5 {
                    b.return_dir_x * (cvx / cv_len) + b.return_dir_y * (cvy / cv_len)
                } else {
                    0.0
                };
                if dot_ret > 0.01 {
                    trigger_freeform = true;
                }
            }
            b.is_spinning = false;
            b.dp.controlled_factor = 0.0;
        }

        if trigger_freeform {
            self.start_freeform(b_idx, 0.0, false);
        }

        // Retrieve counter-force on bounce (Disc.cs:1147-1150)
        if owner_retrieve > 0.0 {
            let b = &mut self.boomerangs[b_idx];
            let u = owner_retrieve - 1.0;
            let quart_out = 1.0 - u * u * u * u;
            let mult = if b.state == BoomerangState::Dropped {
                0.33
            } else {
                0.66
            };
            let f = base_throw_force * quart_out * mult;
            let dv = f * (1.0 / DISC_MASS) * dt * b.time_scaler;
            b.vx -= b.return_dir_x * dv;
            b.vy -= b.return_dir_y * dv;
        }
    }

    /// Exact `Disc.FixedUpdate()` + `Projectile.FixedUpdate()` + `MoveProjectile()` + `CheckForCollisions()`.
    /// Box2D PickupCollider Enter/Stay after the previous physics step (PickupCollider.cs:31-51,
    /// Player.cs:2544-2560): an owner overlapping their catchable disc at tick start catches it
    /// before this tick's Update timers run (the cooldown shows one Update decrement) and the
    /// kick uses the disc's tick-start velocityStored. 431 Dec 15/17 Maze owner catches: every
    /// tick-start overlap <= 2.1755 wu is caught here; the rest are this tick's disc cast.
    fn step_owner_catch_triggers(&mut self, update_dt: f32, owners: u8) {
        let pickup_r = (PLAYER_PICKUP_R_WU + DISC_TRIGGER_R_WU) / self.world_scale();
        for b_idx in 0..MAX_BOOMERANGS {
            let b = self.boomerangs[b_idx];
            if !b.active
                || b.explosive
                || self.disc_squished[b_idx]
                || !b.can_be_picked_up
                || !b.can_collide_with_owner
                || b.public_timer >= 1.0
                || b.state == BoomerangState::Inactive
            {
                continue;
            }
            if let Some(t) = b.parry_tick {
                // Projectile.DisableColliderForOneFrame after a parry (Projectile.cs:700-705).
                // The collider comes back after WaitForSecondsRealtime(0.02 s), i.e. in the second
                // frame after the parry. A parry made by a Box2D callback happened one physics
                // step before the tick the sim books it on, so its block ends one tick sooner
                // (13_r6_LevelMaze(001749): slash parry t412, owner catch + knockback t415).
                let block = if self.disc_parry_in_callback[b_idx] {
                    TRIGGER_PARRY_BLOCK - 1
                } else {
                    TRIGGER_PARRY_BLOCK
                };
                if self.tick.saturating_sub(t) <= block {
                    continue;
                }
            }
            let o = b.owner_id as usize;
            if o >= NUM_PLAYERS || owners & (1u8 << o) == 0 || !self.players[o].alive || self.players[o].no_body() {
                continue;
            }
            let pl = &self.players[o];
            if pl.is_falling && pl.fall_timer > FALL_AFFORDANCE_S {
                continue;
            }
            if pl.boomerangs_held + pl.pending_discs >= pl.max_boomerangs.max(2) {
                continue;
            }
            let dist = ((pl.x - b.x).powi(2) + (pl.y - b.y).powi(2)).sqrt();
            if dist <= pickup_r {
                // The same physics step's Switch trigger still sees the disc (Maze r1 t1560).
                if !self.arena.switches.is_empty() && !b.spawned_this_tick {
                    self.check_disc_switch_trigger(b_idx, b.state, b.x, b.y, b.vs_x, b.vs_y);
                }
                let held_before = self.players[o].boomerangs_held;
                let before = self.players[o].clone();
                self.apply_disc_catch(b_idx, o, true, b.vs_x, b.vs_y);
                // Another disc broke this player's shield in the same physics step: the shield's push comes
                // last and replaces the catch's (r95_LevelRing t129).
                if self.events.iter().any(|e| {
                    e.tick == self.tick && e.event_type == "shield_break" && e.victim_id == Some(o as u8) && e.cause == Some("boomerang")
                }) {
                    let p = &mut self.players[o];
                    (p.vx, p.vy) = (before.vx, before.vy);
                    (p.push_timer, p.push_duration, p.push_strength) = (before.push_timer, before.push_duration, before.push_strength);
                    (p.push_dir_x, p.push_dir_y) = (before.push_dir_x, before.push_dir_y);
                    // A weak hit stuns only someone not stunned yet: after catching a deflected disc the catch's
                    // stun stays (Player.cs:2430). A fully charged disc's 0.75 s always replaces it.
                    if !b.was_just_deflected || before.stun_total > 0.7 {
                        (p.stun_timer, p.stun_over) = (before.stun_timer, before.stun_over);
                        (p.stun_elapsed, p.stun_total) = (before.stun_elapsed, before.stun_total);
                        (p.stunned_dir_x, p.stunned_dir_y) = (before.stunned_dir_x, before.stunned_dir_y);
                    }
                }
                // The callback ran before this tick's Update, which the sim already stepped in
                // phase 1: apply its CooldownAttack decrement and Player.Update's IsDisarmed clear.
                // A mini disc that is not the last of its burst gives nothing (PickUpMiniDisc).
                let p = &mut self.players[o];
                if !b.is_mini || p.boomerangs_held > held_before {
                    if update_dt > 0.0 {
                        p.disarmed = false;
                        p.slash_cd -= update_dt * p.time_scaler;
                    }
                }
            }
        }
    }

    /// Player.OnPickupColliderTriggered (Player.cs:2481-2653): take the disc, set the attack
    /// cooldown and apply the owner's catch knockback from the disc velocity `b_vs`.
    fn apply_disc_catch(&mut self, b_idx: usize, p_idx: usize, is_owner: bool, b_vs_x: f32, b_vs_y: f32) {
        let d = self.world_scale();
        let bx = self.boomerangs[b_idx].x;
        let by = self.boomerangs[b_idx].y;
        let was_def = self.boomerangs[b_idx].was_just_deflected;
        let b_aim = self.boomerangs[b_idx].aim_power;
        let b_ts = self.boomerangs[b_idx].time_scaler;
        // Player.PickUpMiniDisc: only the last mini disc of a burst gives the disc back
        if self.boomerangs[b_idx].is_mini && !self.pwd_pick_mini(b_idx, p_idx) {
            return;
        }

        // A resting (Dropped) disc is picked up by the PickupCollider trigger at the end
        // of the previous physics step, and Player.Update (Player.cs:1210) clears
        // IsDisarmed before this FixedUpdate walks: armed walkSpeed already this tick
        // (r4_LevelMaze t418, r10 t410: real - sim = -0.41 wu/s along the stick).
        if self.boomerangs[b_idx].state == BoomerangState::Dropped {
            self.players[p_idx].disarmed = false;
        }
        self.boomerangs[b_idx].active = false;
        self.boomerangs[b_idx].state = BoomerangState::Inactive;
        self.boomerangs[b_idx].orbit_timer = 0.0;
        self.boomerangs[b_idx].orbit_is_charged = false;

        let caff = self.players[p_idx].has_powerup(PowerUpKind::Caffeinated);
        let had_discs = self.players[p_idx].boomerangs_held;
        self.players[p_idx].is_cooling_attack = true;
        self.players[p_idx].slash_cd = if caff || had_discs > 0 { 0.05 } else { 0.10 };
        self.players[p_idx].boomerangs_held = (self.players[p_idx].boomerangs_held + 1)
            .min(self.players[p_idx].max_boomerangs.max(2));

        // Catch knockback (Player.cs:2610-2629)
        if is_owner {
            let p_vs_x = self.players[p_idx].vs_x;
            let p_vs_y = self.players[p_idx].vs_y;
            let p_ts = self.players[p_idx].time_scaler;
            let num = ((1.0 / p_ts) * b_ts).max((1.0 / b_ts) * p_ts);
            let dx = self.players[p_idx].x - bx;
            let dy = self.players[p_idx].y - by;
            // Normalized in 3D: the disc lies 0.5 wu off the player's plane (r69_LevelWheel t634).
            let dl = (dx * dx + dy * dy + (self.boomerangs[b_idx].dz_wu / d).powi(2)).sqrt();
            if was_def {
                let mut kb_x = -(p_vs_x - b_vs_x) * 1.2 * num * d;
                let mut kb_y = -(p_vs_y - b_vs_y) * 1.2 * num * d;
                if (kb_x * kb_x + kb_y * kb_y).sqrt() < 1.0 {
                    kb_x = (dx / dl) * 50.0;
                    kb_y = (dy / dl) * 50.0;
                }
                self.start_pushback(p_idx, kb_x, kb_y, 0.1, 0.15);
            } else if b_aim > 0.15 {
                let mut kb_x = -(p_vs_x - b_vs_x) * num * d;
                let mut kb_y = -(p_vs_y - b_vs_y) * num * d;
                if (kb_x * kb_x + kb_y * kb_y).sqrt() < 1.0 {
                    kb_x = (dx / dl) * 50.0;
                    kb_y = (dy / dl) * 50.0;
                }
                self.start_pushback(p_idx, kb_x, kb_y, 0.02, 0.0);
            }
        }
    }

    fn step_boomerangs(
        &mut self,
        dt: f32,
        pre_update_pos: &[(f32, f32); NUM_PLAYERS],
        pre_update_facing: &[f32; NUM_PLAYERS],
    ) {
        let d = self.world_scale();
        let disc_cast_r = DISC_WALL_CAST_WU / d;
        let pickup_r = (PLAYER_PICKUP_R_WU + DISC_TRIGGER_R_WU) / d; // 2.1755 / D = 1.2392 pd
        let disc_lethal_r = DISC_LETHAL_R_WU / d; // empirical, see the kill check below
        // Projectile.CheckForCollisions CircleCastNonAlloc against ShieldCollider:
        // 1.8620 + 0.50 - 0.01375 = 2.34825 wu (tick-start 2.5745 wu overlaps run in step_disc_damage_triggers).
        let shield_cast_r = (PLAYER_SHIELD_R_WU + DISC_WALL_CAST_WU - DISC_CLASH_BOX2D_SLOP_WU) / d;
        let disc_clash_target_r = (DISC_TRIGGER_R_WU - DISC_CLASH_BOX2D_SLOP_WU) / d; // cast_r + target_r = 1.19875 / D
        let book_bounce_r = (DISC_WALL_CAST_WU + POWERUP_BOOK_R_WU) / d;
        let min_owner_dist = MIN_DIST_FROM_OWNER_WU / d; // 4.5 / D = 2.5632 pd
        let drop_spd = DISC_DROP_SPEED_WU / d; // 10.0 / D = 5.6961 pd/s
        let relift_spd = RELIFT_SPEED_WU / d; // 22.5 / D = 12.8161 pd/s
        let interactive_damp_spd = INTERACTIVE_DAMP_SPEED_WU / d; // 15.0 / D = 8.5441 pd/s
        let base_throw_force = self.disc_throw_force();
        let free_lerp_t = (dt * 20.0).clamp(0.0, 1.0);
        let ret_lerp_t = (dt * 60.0).clamp(0.0, 1.0);
        let orbit_charge_r = self.constants.boomerang.orbit_charge_radius;
        let orbit_shield_r = self.constants.boomerang.orbit_shield_radius;
        let orbit_dur = self.constants.boomerang.orbit_duration_s.max(1e-4);
        let orbit_shield_dur = self
            .constants
            .boomerang
            .orbit_shield_duration_s
            .max(orbit_dur + 1e-4);

        self.disc_cast_shield = [0; MAX_BOOMERANGS]; // collisionsThisFrame.Clear() in each Disc.FixedUpdate

        // Where along its own cast a disc clashed this tick, and whether its owner could catch it before
        // (real recordings: 5/5 clash-then-catch cases catch one tick after the clash, none same tick).
        let mut clashed_at: [Option<(f32, bool)>; MAX_BOOMERANGS] = [None; MAX_BOOMERANGS];
        // Projectile.Update, before any Disc.FixedUpdate of this step: wasJustDeflectedTimer runs on frame time.
        // 9 frames after a clash the flag is gone for the catch of that same step (Whisk r34 t632).
        let upd = self.frame_dt();
        if upd > 0.0 {
            for b in self.boomerangs.iter_mut().filter(|b| b.active && b.was_just_deflected) {
                if b.was_just_deflected_timer > 0.0 {
                    b.was_just_deflected_timer -= upd;
                } else {
                    b.was_just_deflected = false;
                    b.was_just_deflected_timer = 0.0;
                }
            }
        }

        // Snapshot tick-start disc positions for Physics2D queries.
        // Unity Physics2D.autoSyncTransforms is false: during FixedUpdate(), Transform.position
        // updates immediately on each disc, while Physics2D colliders stay at their tick-start
        // positions until the post-FixedUpdate Physics2D sync.
        let mut start_pos = [(0.0f32, 0.0f32); MAX_BOOMERANGS];
        // Physics2D.SyncTransforms in one disc's squish push holds for every disc after it (r206_LevelSlideTraps t361).
        self.disc_synced = false;
        let start_state: [BoomerangState; MAX_BOOMERANGS] = std::array::from_fn(|i| self.boomerangs[i].state);
        for i in 0..MAX_BOOMERANGS {
            start_pos[i] = (self.boomerangs[i].x, self.boomerangs[i].y);
        }
        // Where this tick's Projectile.CheckForCollisions CircleCast starts: the tick-start
        // transform, or the exit portal after a teleport (r10_LevelMaze t779: sweeping from the
        // entry portal across the arena hit a far-away shield).
        let mut cast_start = start_pos;

        // Disc.FixedUpdate runs in spawn order (Dec 17 `disc_fixed_order`: 16392/16392 ticks
        // with distinct spawn ticks), not pool-slot order: a throw into a freed lower slot
        // still runs after the older discs (13_r27_LevelMaze t323: the older disc casts into
        // the just-thrown one and keeps its pre-clash moveAmount, Projectile.cs:276).
        let mut disc_order: [usize; MAX_BOOMERANGS] = core::array::from_fn(|i| i);
        disc_order.sort_by_key(|&i| (!self.boomerangs[i].active, self.boomerangs[i].id));
        if let Some(id_order) = self.debug_disc_fixed_order.take() {
            let mut ordered = [0usize; MAX_BOOMERANGS];
            let mut used = [false; MAX_BOOMERANGS];
            let mut n_ord = 0usize;
            for wanted_id in id_order {
                for j in 0..MAX_BOOMERANGS {
                    if !used[j] && self.boomerangs[j].active && self.boomerangs[j].id == wanted_id {
                        ordered[n_ord] = j;
                        used[j] = true;
                        n_ord += 1;
                        break;
                    }
                }
            }
            for j in 0..MAX_BOOMERANGS {
                if !used[j] {
                    ordered[n_ord] = j;
                    n_ord += 1;
                }
            }
            disc_order = ordered;
        }

        for &b_idx in &disc_order {
            if !self.boomerangs[b_idx].active || self.boomerangs[b_idx].dp.skip_fixed {
                continue;
            }
            self.boomerangs[b_idx].age += dt;
            if self.boomerangs[b_idx].parry_grace_timer > 0.0 {
                self.boomerangs[b_idx].parry_grace_timer =
                    (self.boomerangs[b_idx].parry_grace_timer - dt).max(0.0);
            }

            // Explosive grenade countdown fuse (Grenade.prefab: 1.33s)
            // Grenade.Update (Grenade.cs:57-69): count down on the Update clock while the timer is
            // above zero, starting the frame after the throw; the blast comes in the Update AFTER
            // the one that used it up (old recordings: an explosive disc thrown before tick N is
            // still there in record N+80 and gone in N+81, 5 of 5; the sim used to drop it at N+79).
            if self.boomerangs[b_idx].explosive && !self.boomerangs[b_idx].spawned_this_tick {
                if self.boomerangs[b_idx].fuse_timer > 0.0 {
                    let upd = self.frame_dt();
                    self.boomerangs[b_idx].fuse_timer -= upd;
                } else {
                    self.detonate_boomerang(b_idx);
                    continue;
                }
            }

            // Disc.Update for the disc powerups (mini disc of a dead owner, ControlledDisc)
            if self.pwd_disc_update(b_idx) {
                continue;
            }
            let owner_idx = self.boomerangs[b_idx].owner_id as usize;
            let owner_alive = owner_idx < NUM_PLAYERS && self.players[owner_idx].alive;
            let owner_x = if owner_idx < NUM_PLAYERS {
                self.players[owner_idx].x
            } else {
                0.0
            };
            let owner_y = if owner_idx < NUM_PLAYERS {
                self.players[owner_idx].y
            } else {
                0.0
            };
            let is_public = self.boomerangs[b_idx].public_timer >= 1.0;
            let owner_retrieve = if owner_alive && !is_public && !self.boomerangs[b_idx].explosive {
                self.players[owner_idx].retrieve_charge
            } else {
                0.0
            };

            // Projectile.OnTriggerEnter2D(Teleportal) (Projectile.cs:541-556): the 0.7125 wu trigger
            // began touching a portal in the last physics step, so the disc is already at the exit
            // when this FixedUpdate computes its force (r1_LevelMaze t2482: return force aims from
            // the exit). Fast discs still teleport through this tick's cast (try_teleport_disc).
            // That callback ran right after the physics step, before the next Update: a disc
            // teleported up to three FixedUpdates earlier still has canUseTeleportal = false and
            // flies on through the portal (13_r41_LevelMaze(002452) t124-128: out of the exit,
            // off a shield and back through the same portal without teleporting).
            if !self.arena.teleportals.is_empty() {
                let st = self.boomerangs[b_idx].state;
                if matches!(st, BoomerangState::Throwing | BoomerangState::Returning | BoomerangState::Free | BoomerangState::Controlled) {
                    let r_trig = DISC_TRIGGER_R_WU / d;
                    let (tbx, tby) = (self.boomerangs[b_idx].x, self.boomerangs[b_idx].y);
                    let touching = self.touched_portal(tbx, tby, r_trig);
                    let began = touching.is_some() && !self.disc_portal_touch[b_idx];
                    // a disc thrown while inside a portal only starts touching it with the next physics step
                    let born = self.boomerangs[b_idx].spawned_this_tick;
                    self.disc_portal_touch[b_idx] = touching.is_some() && !born;
                    if let (Some(ti), true) = (touching, began && !born) {
                        if self.boomerangs[b_idx].teleport_lock == 0 {
                            let tp = &self.arena.teleportals[ti];
                            let k = disc_cast_r + tp.exit_thickness / d;
                            let (tx, ty) = (tp.exit.0 + tp.exit_up.0 * k, tp.exit.1 + tp.exit_up.1 * k);
                            self.boomerangs[b_idx].x = tx;
                            self.boomerangs[b_idx].y = ty;
                            self.boomerangs[b_idx].teleport_lock = 4;
                            cast_start[b_idx] = (tx, ty);
                            self.disc_portal_touch[b_idx] = self.touched_portal(tx, ty, r_trig).is_some();
                        }
                    }
                } else {
                    self.disc_portal_touch[b_idx] = false;
                }
            }

            // Disc.Update (Disc.cs:436-457): a Squished disc with no MovingObstacle within its
            // 0.5 wu circle (at the interpolated pose) drops. Squished skips the state forces,
            // spin, retrieve and Projectile.FixedUpdate below, and is neither lethal nor catchable.
            if self.disc_squished[b_idx] {
                let alpha = self.interp_factor.clamp(0.0, 1.0);
                let b = &self.boomerangs[b_idx];
                let (qx, qy) = (b.x - b.vx * dt * (1.0 - alpha), b.y - b.vy * dt * (1.0 - alpha));
                let r = (DISC_WALL_CAST_WU + 0.01) / d;
                let near = self.arena.moving_walls.iter().any(|m| {
                    signed_distance_shape(qx, qy, &self.arena.solid_walls[m.wall_index]).0 <= r
                });
                if !near {
                    self.disc_squished[b_idx] = false;
                    let b = &mut self.boomerangs[b_idx];
                    b.state = BoomerangState::Dropped;
                    b.can_collide_with_owner = true;
                    b.aim_power = 0.0;
                }
            }
            let squished = self.disc_squished[b_idx];
            if !squished {
            // --- 1. Disc.FixedUpdate() switch (Disc.cs:574-682) ---
            match self.boomerangs[b_idx].state {
                BoomerangState::Inactive => {
                    self.boomerangs[b_idx].active = false;
                    continue;
                }
                BoomerangState::Throwing => {
                    if self.homing_enabled {
                        self.apply_disc_homing(b_idx);
                    }
                }
                BoomerangState::Returning => {
                    if owner_idx < NUM_PLAYERS {
                        let b = &mut self.boomerangs[b_idx];
                        let dx = owner_x - b.x;
                        let dy = owner_y - b.y;
                        let dist = (dx * dx + dy * dy).sqrt();
                        // Disc.CalculateReturn (Disc.cs:1016) normalizes the Vector3 difference, then
                        // drops z: disc and owner are 0.5 wu apart in z (1351/1402 returning ticks exact).
                        let dist3 = (dx * dx + dy * dy + (b.dz_wu / d).powi(2)).sqrt();
                        let (tox, toy) = if dist > 1e-5 {
                            (dx / dist3, dy / dist3)
                        } else {
                            (0.0, 0.0)
                        };
                        let vmag = (b.vx * b.vx + b.vy * b.vy).sqrt();
                        let (vnx, vny) = if vmag > 1e-5 {
                            (b.vx / vmag, b.vy / vmag)
                        } else {
                            (0.0, 0.0)
                        };
                        b.return_dir_x = vnx + (tox - vnx) * ret_lerp_t;
                        b.return_dir_y = vny + (toy - vny) * ret_lerp_t;
                        // Disc.cs:1019-1028: evaluate EaseIn BEFORE incrementing return_timer!
                        let dur = b.throw_duration.max(1e-4);
                        let f = if b.return_timer < dur {
                            let val = base_throw_force
                                * (1.0 - (FRAC_PI_2 * (b.return_timer / dur)).cos());
                            b.return_timer += dt * b.time_scaler;
                            val
                        } else {
                            b.return_timer = dur;
                            base_throw_force
                        };
                        let dv = f * (1.0 / DISC_MASS) * dt * b.time_scaler;
                        b.vx += b.return_dir_x * dv;
                        b.vy += b.return_dir_y * dv;
                    }
                }
                BoomerangState::Free => {
                    // FIRST CalculateFreeform() call (Disc.cs:587)
                    let b = &mut self.boomerangs[b_idx];
                    b.free_strength += (0.0 - b.free_strength) * free_lerp_t;
                    let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
                    if spd > 1e-5 {
                        let dv = b.free_strength * (1.0 / DISC_MASS) * dt * b.time_scaler;
                        b.vx += (b.vx / spd) * dv;
                        b.vy += (b.vy / spd) * dv;
                    }
                    let new_spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
                    if new_spd < drop_spd * b.time_scaler && !b.dp.is_drilling {
                        b.aim_power = 0.0;
                        b.state = BoomerangState::Dropped;
                        b.can_collide_with_owner = true;
                        // Do NOT zero velocity: Dropped disc coasts under drag = 2.8!
                        self.pwd_on_free_drop(b_idx);
                    }
                }
                BoomerangState::Controlled => {
                    self.pwd_controlled_force(b_idx, dt);
                }
                BoomerangState::Dropped => {
                    let b = &mut self.boomerangs[b_idx];
                    let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
                    // Disc.cs:621-637: dropped-from-disarm/death disc becomes public (DiscOwner = null)
                    // once velocity.magnitude < 8 wu/s.
                    if b.projectile_started_dropped && !b.is_mini && spd < 8.0 / d {
                        b.projectile_started_dropped = false;
                        b.public_timer = b.public_timer.max(1.0);
                    }
                    // Relift checks DiscOwner != null && velocityStored (previous tick!) > 22.5 wu/s (Disc.cs:638)
                    let vs_spd = (b.vs_x * b.vs_x + b.vs_y * b.vs_y).sqrt();
                    if owner_alive
                        && b.public_timer < 1.0
                        && !b.explosive
                        && vs_spd > relift_spd
                        && owner_retrieve > 0.1
                    {
                        b.state = BoomerangState::Returning;
                        // Preserves return_timer (matches Disc.cs:641)
                    }
                }
            }

            // --- 2. Disc.ApplySpin() BEFORE base.FixedUpdate() (Disc.cs:684, 981-1005) ---
            if self.boomerangs[b_idx].is_spinning {
                let b = &mut self.boomerangs[b_idx];
                b.spin_timer += dt * b.time_scaler;
                let switch_t = b.throw_duration * 1.2;
                let spin_deg = b.spin_angle_deg;
                let mag_force = base_throw_force * (spin_deg.abs() / 90.0);
                let cur_spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
                let sign = if spin_deg >= 0.0 { 1.0 } else { -1.0 };
                let (px, py) = if b.spin_timer <= switch_t {
                    let tl = (b.throw_dir_x * b.throw_dir_x + b.throw_dir_y * b.throw_dir_y).sqrt();
                    let (tx, ty) = if tl > 1e-5 {
                        (b.throw_dir_x / tl, b.throw_dir_y / tl)
                    } else {
                        (0.0, 0.0)
                    };
                    rotate_deg(tx, ty, sign * -90.0)
                } else {
                    let rl = (b.return_dir_x * b.return_dir_x + b.return_dir_y * b.return_dir_y).sqrt();
                    let (rx, ry) = if rl > 1e-5 {
                        (b.return_dir_x / rl, b.return_dir_y / rl)
                    } else {
                        (0.0, 0.0)
                    };
                    rotate_deg(rx, ry, sign * 90.0)
                };
                let ramp = if b.spin_timer < switch_t {
                    let u = b.spin_timer / switch_t.max(1e-4) - 1.0;
                    1.0 + u * u * u
                } else {
                    1.0
                };
                let dv = (mag_force * ramp) * (1.0 / DISC_MASS) * dt * b.time_scaler;
                b.vx += px * dv;
                b.vy += py * dv;
                clamp_magnitude(&mut b.vx, &mut b.vy, cur_spd);
            }

            // --- 3. Disc.CalculateRetrieve() in ALL non-Squished states (Disc.cs:688-691, 1032-1042) ---
            if owner_alive
                && !self.boomerangs[b_idx].explosive
                && owner_retrieve > 0.0
                && !self.boomerangs[b_idx].was_just_deflected
                && self.boomerangs[b_idx].state != BoomerangState::Controlled
            {
                let b = &mut self.boomerangs[b_idx];
                let dx = owner_x - b.x;
                let dy = owner_y - b.y;
                let dist = (dx * dx + dy * dy).sqrt();
                // Disc.CalculateRetrieve (Disc.cs:1034) normalizes in 3D too (fit dz 0.500, 363 ticks).
                let dist3 = (dx * dx + dy * dy + (b.dz_wu / d).powi(2)).sqrt();
                let (tox, toy) = if dist > 1e-5 {
                    (dx / dist3, dy / dist3)
                } else {
                    (0.0, 0.0)
                };
                let vmag = (b.vx * b.vx + b.vy * b.vy).sqrt();
                let (vnx, vny) = if vmag > 1e-5 {
                    (b.vx / vmag, b.vy / vmag)
                } else {
                    (0.0, 0.0)
                };
                b.return_dir_x = vnx + (tox - vnx) * ret_lerp_t;
                b.return_dir_y = vny + (toy - vny) * ret_lerp_t;
                let u = owner_retrieve - 1.0;
                let quart_out = 1.0 - u * u * u * u;
                let factor = (quart_out - 0.2).clamp(0.0, 1.0);
                let dv = (base_throw_force * factor) * (1.0 / DISC_MASS) * dt * b.time_scaler;
                b.vx += b.return_dir_x * dv;
                b.vy += b.return_dir_y * dv;
            }

            // Disc.FixedUpdate isBurning / isSliming (Disc.cs:692-717)
            self.pwd_trail_flags(b_idx);

            // --- 4. base.FixedUpdate() -> Projectile.FixedUpdate() (Projectile.cs:170-190) ---
            match self.boomerangs[b_idx].state {
                BoomerangState::Throwing => {
                    let b = &mut self.boomerangs[b_idx];
                    if b.throw_timer < b.throw_duration {
                        b.throw_timer += dt;
                        let ease_in =
                            1.0 - (FRAC_PI_2 * (b.throw_timer / b.throw_duration.max(1e-4))).cos();
                        let f = b.throw_strength * (1.0 - ease_in).clamp(0.0, 1.0);
                        let dv = f * (1.0 / DISC_MASS) * dt * b.time_scaler;
                        b.vx += b.throw_dir_x * dv;
                        b.vy += b.throw_dir_y * dv;
                    } else {
                        let is_exp = b.explosive;
                        // Disc.EndThrow: a MultiDisc disc bursts into mini discs here (Disc.cs:923-927)
                        if !is_exp && self.pwd_end_throw_multi(b_idx) {
                            continue;
                        }
                        let b = &mut self.boomerangs[b_idx];
                        b.throw_timer = b.throw_duration;
                        b.throw_strength = 0.0;
                        // Disc.EndThrow (Disc.cs:916-939) starts the return whether or not the owner
                        // is alive (canReturn is only false for explosives); a dead owner's disc
                        // goes Free in the Disc.Update after this FixedUpdate, with freeStrength
                        // from the velocity this tick's drag leaves (the !owner_alive check at the
                        // top of the next tick; 15_r3_LevelMaze(004801) t220-222: Throwing,
                        // Returning, Free, added speed 0.832 not 0.873 wu/s).
                        if is_exp || owner_idx >= NUM_PLAYERS {
                            self.start_freeform(b_idx, 0.0, false);
                        } else {
                            let bm = &mut self.boomerangs[b_idx];
                            bm.can_collide_with_owner = true;
                            bm.state = BoomerangState::Returning;
                            bm.return_timer = 0.0;
                        }
                    }
                }
                BoomerangState::Free => {
                    // SECOND CalculateFreeform() call in the same tick! (Projectile.cs:176-182)
                    let b = &mut self.boomerangs[b_idx];
                    b.free_strength += (0.0 - b.free_strength) * free_lerp_t;
                    let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
                    if spd > 1e-5 {
                        let dv = b.free_strength * (1.0 / DISC_MASS) * dt;
                        b.vx += (b.vx / spd) * dv;
                        b.vy += (b.vy / spd) * dv;
                    }
                    let new_spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
                    if new_spd < drop_spd && !b.dp.is_drilling {
                        b.state = BoomerangState::Dropped;
                        b.can_collide_with_owner = true;
                    }
                }
                _ => {}
            }

            }

            // --- 5. Projectile.MoveProjectile() (Projectile.cs:199-277) ---
            // Disc.MoveProjectile: DrillDisc drilling state and minimum speed (Disc.cs:731-751)
            let (can_drill, drill_k) = self.pwd_drill_pre(b_idx);
            {
                let b = &mut self.boomerangs[b_idx];
                let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
                if spd > 0.0 {
                    let dm = (1.0 - DISC_DRAG * dt * b.time_scaler.clamp(1.0, 2.0)).clamp(0.0, 1.0);
                    b.vx *= dm;
                    b.vy *= dm;
                }
                clamp_magnitude(&mut b.vx, &mut b.vy, b.speed_limit);
            }
            if !can_drill {
                self.check_disc_squish(b_idx, 0);
            }
            let synced = self.disc_synced;

            // Projectile.cs:211-214: a drilling disc moves at drillSpeedModifier x velocity
            let vel_in_x = self.boomerangs[b_idx].vx * drill_k;
            let vel_in_y = self.boomerangs[b_idx].vy * drill_k;
            let vel_in_mag = (vel_in_x * vel_in_x + vel_in_y * vel_in_y).sqrt();
            let mut mv_x = vel_in_x;
            let mut mv_y = vel_in_y;
            if !self.arena.teleportals.is_empty() && vel_in_mag > 1e-5 {
                if self.try_teleport_disc(b_idx, mv_x, mv_y, dt) {
                    cast_start[b_idx] = (self.boomerangs[b_idx].x, self.boomerangs[b_idx].y);
                }
            }

            // 5a. Obstacle + Breakable Prop CircleCast (Projectile.cs:227-248, 479-488, Disc.cs:1156)
            if vel_in_mag > 1e-5 {
                let vdx = vel_in_x / vel_in_mag;
                let vdy = vel_in_y / vel_in_mag;
                let cast_dist = vel_in_mag * dt;
                let bx = self.boomerangs[b_idx].x;
                let by = self.boomerangs[b_idx].y;

                #[derive(Clone, Copy)]
                enum DiscObsHit {
                    Wall(bool),      // is_interactive
                    Prop(usize, bool), // prop_idx, is_interactive
                }
                let mut best: Option<(CircleCastHit, DiscObsHit)> = None;
                for wi in 0..self.arena.solid_walls.len() {
                    let wall_c = self.disc_wall_shape(wi, synced);
                    let wall: &crate::config::Shape = &wall_c;
                    // Box2D b2TimeOfImpact (geom::toi_cast_shape), same as the player casts.
                    if let Some(h) = toi_cast_shape(bx, by, DISC_WALL_CAST_WU / d, vdx, vdy, cast_dist, wall, d) {
                        if best.map_or(true, |(bh, _)| h.dist < bh.dist) {
                            best = Some((h, DiscObsHit::Wall(wall.is_interactive)));
                        }
                    }
                }
                for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
                    if self.prop_broken[prop_idx] || !prop.blocks_boomerang {
                        continue;
                    }
                    if let Some(h) = toi_cast_shape(bx, by, DISC_WALL_CAST_WU / d, vdx, vdy, cast_dist, &prop.shape, d) {
                        if best.map_or(true, |(bh, _)| h.dist < bh.dist) {
                            best = Some((h, DiscObsHit::Prop(prop_idx, prop.shape.is_interactive)));
                        }
                    }
                }

                if let Some((hit, kind)) = best {
                    let is_not_dropped = self.boomerangs[b_idx].state != BoomerangState::Dropped;
                    let is_interactive = match kind {
                        DiscObsHit::Wall(ii) => ii,
                        DiscObsHit::Prop(prop_idx, ii) => {
                            // Disc.CollisionEnter2D:1156 breaks DestructableObstacle at ANY speed while != Dropped!
                            if is_not_dropped && self.arena.breakable_props[prop_idx].breaks_on_boomerang {
                                let (cx, cy, _) = self.arena.breakable_props[prop_idx]
                                    .shape
                                    .center_and_radius();
                                self.prop_broken[prop_idx] = true;
                                let killer = self.boomerangs[b_idx]
                                    .deflected_by
                                    .or(Some(self.boomerangs[b_idx].owner_id));
                                self.events.push(SimEvent {
                                    event_type: "prop_break",
                                    tick: self.tick,
                                    killer_id: killer,
                                    victim_id: None,
                                    cause: Some("boomerang"),
                                    x: cx,
                                    y: cy,
                                });
                            }
                            ii || true
                        }
                    };

                    let mut coll_vx = self.boomerangs[b_idx].vx;
                    let mut coll_vy = self.boomerangs[b_idx].vy;
                    // Projectile.CollisionEnter2D:479-488: extra 0.8x on InteractiveObstacle at vel > 15 wu/s!
                    let cur_spd = (coll_vx * coll_vx + coll_vy * coll_vy).sqrt();
                    if is_interactive && is_not_dropped && cur_spd > interactive_damp_spd {
                        coll_vx *= 0.8;
                        coll_vy *= 0.8;
                    }

                    // A drill disc goes through obstacles: no canCollideWithOwner, no Bounce, the
                    // move is not cut (Projectile.cs:236-239, 513, Disc.cs:1136-1138).
                    let drill_now = self.pwd_can_drill(b_idx);
                    if !self.boomerangs[b_idx].can_collide_with_owner
                        && !self.boomerangs[b_idx].explosive
                        && !self.boomerangs[b_idx].projectile_started_dropped
                        && !drill_now
                    {
                        self.boomerangs[b_idx].can_collide_with_owner = true;
                    }
                    // Disc.CollisionEnter2D returns at `collisionsThisFrame.Contains(collider)`
                    // (the base call just added it, Disc.cs:1160-1163), so its `canHome = false`
                    // never runs: a disc still homes after a wall bounce (full-state recording:
                    // a mini disc with canHome 1 after its bounce picks a target 14 ticks later).
                    if !PWD_BOUNCE_KEEPS_HOMING {
                        self.boomerangs[b_idx].can_home = false;
                    }
                    if !drill_now {
                        self.boomerangs[b_idx].dp.controlled_factor = 0.0;
                        self.disc_bounce(b_idx, coll_vx, coll_vy, hit.normal_x, hit.normal_y, true);

                        // Exact Projectile.cs:242 dt-scaled stall: moveAmount = centroid - pos - dir * 0.001 wu
                        mv_x = hit.centroid_x - bx - vdx * (0.001 / d);
                        mv_y = hit.centroid_y - by - vdy * (0.001 / d);
                    }
                }
            }

            // 5b. Swept triggers: Boomerang-vs-Boomerang Clash & Powerup Book Bounce (Projectile.cs:249-275, 434-463, 633-636)
            if self.boomerangs[b_idx].state != BoomerangState::Dropped
                && !self.boomerangs[b_idx].projectile_started_dropped
            {
                let bx = self.boomerangs[b_idx].x;
                let by = self.boomerangs[b_idx].y;
                let mv_mag = (mv_x * mv_x + mv_y * mv_y).sqrt();
                let (mv_dx, mv_dy) = if mv_mag > 1e-5 {
                    (mv_x / mv_mag, mv_y / mv_mag)
                } else {
                    (0.0, 0.0)
                };
                let sweep_dist = mv_mag * dt;

                // Boomerang-vs-Boomerang clash (Projectile.cs:249-275, 434-462, 530-535):
                // Unity Physics2DSettings has queriesStartInColliders = false and autoSyncTransforms = false.
                // Each flying disc sweeps its 0.5 wu cast circle along moveAmount * dt against other flying
                // discs' Box2D CircleCollider2D at their tick-start positions (start_pos), with Box2D TOI
                // effective radius sum (0.5 + 0.7125 - 2.75 * 0.005 = 1.19875 wu). Discs starting already
                // overlapped (< 1.19875 wu) are ignored by CircleCastNonAlloc and pass through each other.
                // A mini disc's cast still knocks a full disc away, but the mini itself flies on
                // (Disc.OnTriggerEnter2D returns early for it), and nothing reacts to touching a mini.
                let self_mini = self.boomerangs[b_idx].is_mini;
                if sweep_dist > 1e-5 {
                    for other_idx in 0..MAX_BOOMERANGS {
                        if other_idx == b_idx || !self.boomerangs[other_idx].active {
                            continue;
                        }
                        // Discs spawned in Update() already exist in Box2D before Disc.FixedUpdate()
                        // runs CheckForCollisions() (Rooms r8 t181: same-tick throws clash in air).
                        let ob = self.boomerangs[other_idx];
                        if ob.state == BoomerangState::Dropped
                            || ob.state == BoomerangState::Inactive
                            || ob.projectile_started_dropped
                            || ob.is_mini
                        {
                            continue;
                        }
                        let (ocx, ocy) = start_pos[other_idx];
                        let hit_clash = circle_cast_circle(
                            bx,
                            by,
                            disc_cast_r,
                            mv_dx,
                            mv_dy,
                            sweep_dist,
                            ocx,
                            ocy,
                            disc_clash_target_r,
                            false,
                        );
                        if let Some(clash) = hit_clash {
                            let cco_before = self.boomerangs[b_idx].can_collide_with_owner;
                            // Contact normal uses live Transform.position (Projectile.cs:534):
                            // other.OnTriggerEnter2D runs first (normal = self.pos - other.pos),
                            // then self.OnTriggerEnter2D (normal = other.pos - self.pos).
                            let dx = ob.x - bx;
                            let dy = ob.y - by;
                            let dist = (dx * dx + dy * dy).sqrt();
                            let (nx, ny) = if dist > 1e-5 {
                                (dx / dist, dy / dist)
                            } else {
                                (1.0, 0.0)
                            };
                            let self_vs_x = self.boomerangs[b_idx].vs_x;
                            let self_vs_y = self.boomerangs[b_idx].vs_y;
                            let other_rel_vx = ob.vx - self_vs_x;
                            let other_rel_vy = ob.vy - self_vs_y;
                            let rel_vx = self.boomerangs[b_idx].vx - ob.vs_x;
                            let rel_vy = self.boomerangs[b_idx].vy - ob.vs_y;

                            self.boomerangs[other_idx].was_just_deflected = true;
                            self.boomerangs[other_idx].was_just_deflected_timer = DISC_DEFLECTED_DUR_S;
                            if !self.boomerangs[other_idx].can_collide_with_owner
                                && !self.boomerangs[other_idx].explosive
                                && !self.boomerangs[other_idx].projectile_started_dropped
                            {
                                self.boomerangs[other_idx].can_collide_with_owner = true;
                            }
                            self.disc_bounce(other_idx, other_rel_vx, other_rel_vy, -nx, -ny, false);

                            if !self_mini {
                                self.boomerangs[b_idx].was_just_deflected = true;
                                self.boomerangs[b_idx].was_just_deflected_timer = DISC_DEFLECTED_DUR_S;
                                if !self.boomerangs[b_idx].can_collide_with_owner
                                    && !self.boomerangs[b_idx].explosive
                                    && !self.boomerangs[b_idx].projectile_started_dropped
                                {
                                    self.boomerangs[b_idx].can_collide_with_owner = true;
                                }
                                self.disc_bounce(b_idx, rel_vx, rel_vy, nx, ny, false);
                            }
                            // Only the casting disc: one that is hit before its own FixedUpdate then
                            // casts along its new velocity and can reach its owner's PickupCollider
                            // (r29_LevelWasher t133).
                            if !self_mini && clashed_at[b_idx].is_none() {
                                clashed_at[b_idx] = Some((clash.dist, cco_before));
                            }

                            // Close-owner deflect immunity for both discs (Projectile.cs:450-457)
                            if ob.owner_id != self.boomerangs[b_idx].owner_id {
                                if owner_alive && !self_mini {
                                    let d_self = ((bx - owner_x).powi(2) + (by - owner_y).powi(2)).sqrt();
                                    let d_other = ((ob.x - owner_x).powi(2) + (ob.y - owner_y).powi(2)).sqrt();
                                    if d_self < min_owner_dist * 2.0 && d_self < d_other {
                                        self.players[owner_idx].deflected_disc_timers[other_idx] =
                                            DEFLECT_PHYSICS_FRAMES;
                                    }
                                }
                                let other_owner_idx = ob.owner_id as usize;
                                if other_owner_idx < NUM_PLAYERS && self.players[other_owner_idx].alive {
                                    let ox = self.players[other_owner_idx].x;
                                    let oy = self.players[other_owner_idx].y;
                                    let d_other_self = ((ob.x - ox).powi(2) + (ob.y - oy).powi(2)).sqrt();
                                    let d_other_b = ((bx - ox).powi(2) + (by - oy).powi(2)).sqrt();
                                    if d_other_self < min_owner_dist * 2.0 && d_other_self < d_other_b {
                                        self.players[other_owner_idx].deflected_disc_timers[b_idx] =
                                            DEFLECT_PHYSICS_FRAMES;
                                    }
                                }
                            }
                            // Projectile.cs:276 returns the pre-clash moveAmount unchanged; the
                            // casting disc still advances by its old velocity this tick.
                        }
                    }
                }

                // Boomerang-vs-Powerup book bounce (Projectile.cs:633-636)
                for k_idx in 0..MAX_BOOKS {
                    if !self.books[k_idx].active || self.pm.book_collected[k_idx] {
                        continue;
                    }
                    let kx = self.books[k_idx].x;
                    let ky = self.books[k_idx].y;
                    let dx = bx - kx;
                    let dy = by - ky;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist <= book_bounce_r {
                        let (nx, ny) = if dist > 1e-5 {
                            (dx / dist, dy / dist)
                        } else {
                            (1.0, 0.0)
                        };
                        let cvx = self.boomerangs[b_idx].vx;
                        let cvy = self.boomerangs[b_idx].vy;
                        self.disc_bounce(b_idx, cvx, cvy, nx, ny, false);
                        break;
                    }
                }
            }

            // 5b2. Trigger sweep vs active MeleeColliders (Projectile.CheckForCollisions, Projectile.cs:250-275):
            // the disc casts along this tick's moveAmount; touching an active slash (with line of
            // sight) runs the parry now, and the disc moves along its velocity reflected off the
            // slasher. velocity keeps the unclamped StartFreeform(2000) kick until next tick's
            // clamp, matching the recordings (b.vel ~3300 wu/s on these ticks). Discs already
            // inside a slash at tick start are parried earlier, in step_player_slash_active.
            let b_state = self.boomerangs[b_idx].state;
            // Projectile.cs:249 uses collisionLayersDropped (no MeleeCollider) for Dropped OR
            // projectileStartedDropped discs (Rooms r5 t394).
            if b_state != BoomerangState::Dropped
                && !self.boomerangs[b_idx].projectile_started_dropped
                && b_state != BoomerangState::Inactive
                && (mv_x != 0.0 || mv_y != 0.0)
            {
                // Box2D b2TimeOfImpact circle-vs-polygon: 0.50 + b2_polygonRadius(0.01) - 0.01375 = 0.49625 wu.
                let cast_r = (DISC_WALL_CAST_WU + 0.01 - DISC_CLASH_BOX2D_SLOP_WU) / d;
                let (bx0, by0) = (self.boomerangs[b_idx].x, self.boomerangs[b_idx].y);
                let owner = self.boomerangs[b_idx].owner_id as usize;
                let cco = self.boomerangs[b_idx].can_collide_with_owner;
                let mut hit: Option<(usize, f32, f32)> = None;
                'sweep: for k in 1..=4 {
                    let f = k as f32 / 4.0;
                    let (qx, qy) = (bx0 + mv_x * dt * f, by0 + mv_y * dt * f);
                    for p_idx in 0..NUM_PLAYERS {
                        // Unity Physics2D.autoSyncTransforms = false: Attack() in Update() calls
                        // RotateSnapTo() then sets meleeCollider.enabled = true (Actor.cs:534, 2588, 2595).
                        // During Disc.FixedUpdate (-10, before Actor.FixedUpdate -2 calls SyncTransforms),
                        // the MeleeCollider fixture sits at the body's tick-start pose
                        // (pre_update_pos[p_idx], pre_update_facing[p_idx]), NOT post-Update Transform!
                        let b2_facing = pre_update_facing[p_idx];
                        let (sx, sy) = pre_update_pos[p_idx];
                        if !self.players[p_idx].alive
                            || !self.is_player_slash_active(p_idx)
                            // a swing whose turn is not synced yet touches nothing (r62_LevelPools t468,
                            // r15_LevelTurnstile t290); one without a turn does (r20_LevelEnclosed t133)
                            || (self.players[p_idx].callback_swing && self.players[p_idx].facing != b2_facing)
                            || self.players[p_idx].deflected_disc_timers[b_idx] > 0
                            || (p_idx == owner && !cco)
                            // Unity Physics2DSettings.queriesStartInColliders = false: a disc
                            // starting already inside MeleeCollider is ignored by CircleCastNonAlloc
                            // (Enclosed r5 t1380-1384, Enclosed r5 t105).
                            || self.is_in_melee_polygon_at(sx, sy, b2_facing, bx0, by0, cast_r)
                        {
                            continue;
                        }
                        // Only a disc coming at the slasher's front is parried; one that sweeps
                        // through from behind kills (round_20261214_034857 r2 t944: real killed, sim parried).
                        let (fx, fy) = (b2_facing.cos(), b2_facing.sin());
                        // discs beside or slightly behind still parry (Maze r20 t144 etc.: cos -0.15..-0.41)
                        let (rx, ry) = (bx0 - sx, by0 - sy);
                        let from_front = rx * fx + ry * fy > -0.6 * (rx * rx + ry * ry).sqrt();
                        // Projectile.cs:252-267 + Actor.cs:1635: if an enemy disc enters a vulnerable
                        // slasher's DamageCollider from behind (dot <= 0) along the sweep, DamageCollider
                        // kills the slasher (InterruptAttack) so no parry occurs (Enclosed r2 t648).
                        let behind_lethal = p_idx != owner
                            && !self.players[p_idx].dashing
                            && self.players[p_idx].invuln_timer <= 0.0
                            && !self.players[p_idx].has_powerup(PowerUpKind::Shield)
                            && (qx - sx) * fx + (qy - sy) * fy <= 0.0
                            && ((qx - sx).powi(2) + (qy - sy).powi(2)).sqrt() <= disc_lethal_r;
                        if from_front
                            && !behind_lethal
                            && self.boomerangs[b_idx].public_timer < 1.0
                            && self.is_in_melee_polygon_at(sx, sy, b2_facing, qx, qy, cast_r)
                            && !self.segment_blocked_by_wall(sx, sy, qx, qy)
                        {
                            hit = Some((p_idx, qx, qy));
                            break 'sweep;
                        }
                    }
                }
                if let Some((p_idx, qx, qy)) = hit {
                    let (sx, sy) = (self.players[p_idx].x, self.players[p_idx].y);
                    let (vx0, vy0) = (mv_x, mv_y);
                    if let Some(deflect_ow) = self.parry_boomerang(p_idx, b_idx) {
                        if self.players[deflect_ow].alive {
                            self.players[deflect_ow].deflected_player_timers[p_idx] =
                                DEFLECT_PHYSICS_FRAMES;
                        }
                    }
                    if self.boomerangs[b_idx].active {
                        // Projectile.cs:265 reflects off (pos - MeleeCollider.transform.position):
                        // the collider sits 0.3192 wu along the slasher's up, not at its centre.
                        let _ = (sx, sy);
                        let (sx, sy) = self.attack_collider_pos(p_idx, false);
                        let (nx, ny) = {
                            // Normalized in 3D (Projectile.cs:270): best fit dz 0.48 wu over the
                            // 10 Dec 17 in-step parries (post-parry pos error 0.023 -> 0.0007 wu).
                            let (dx, dy) = (bx0 - sx, by0 - sy);
                            let dzm = (self.boomerangs[b_idx].dz_wu - 0.02) / d;
                            let l = (dx * dx + dy * dy + dzm * dzm).sqrt().max(1e-6);
                            (dx / l, dy / l)
                        };
                        let k = 2.0 * (vx0 * nx + vy0 * ny);
                        // moveAmount = centroid - pos + Reflect(vel, n)  (then * dt, as in the game)
                        mv_x = (qx - bx0) + (vx0 - k * nx);
                        mv_y = (qy - by0) + (vy0 - k * ny);
                    }
                }
            }

            // 5c. Integrate position & store velocityStored (Projectile.cs:216-217)
            let (pre_vs_x, pre_vs_y) = (self.boomerangs[b_idx].vs_x, self.boomerangs[b_idx].vs_y);
            {
                let b = &mut self.boomerangs[b_idx];
                b.x += mv_x * dt;
                b.y += mv_y * dt;
                b.vs_x = b.vx;
                b.vs_y = b.vy;
                let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
                b.spin_angle =
                    (b.spin_angle + (14.0 + spd * 0.85) * dt) % std::f32::consts::TAU;
            }
            // Disc.MoveProjectile fire / ice trail (Disc.cs:753-790, powerups_disc.rs)
            self.pwd_trail(b_idx, mv_x, mv_y, dt);
            if !self.arena.switches.is_empty() {
                // A disc thrown already overlapping a switch gets its enter on the next step.
                if !self.boomerangs[b_idx].spawned_this_tick {
                    // Box2D builds trigger contacts before integrating: the switch sees the
                    // disc where it was at the start of this tick and its tick-start velocityStored.
                    let (sx0, sy0) = start_pos[b_idx];
                    self.check_disc_switch_trigger(b_idx, start_state[b_idx], sx0, sy0, pre_vs_x, pre_vs_y);
                }
            }

            // Distance-based self-catch enable (Projectile.cs:193-196)
            if !self.boomerangs[b_idx].can_collide_with_owner
                && owner_alive
                && !self.boomerangs[b_idx].explosive
            {
                let dist_owner = ((owner_x - self.boomerangs[b_idx].x).powi(2)
                    + (owner_y - self.boomerangs[b_idx].y).powi(2))
                .sqrt();
                if dist_owner > min_owner_dist {
                    self.boomerangs[b_idx].can_collide_with_owner = true;
                }
            }

            // --- 6. Pickup / Catch Check (Player.OnPickupColliderTriggered:2481-2653) ---
            // OnTriggerEnter2D does not fire during the disc's Update->FixedUpdate spawn tick
            // (even after a point-blank wall bounce: Enclosed r5 t390 stays active, catches at t391).
            let bx = self.boomerangs[b_idx].x;
            let by = self.boomerangs[b_idx].y;
            // Projectile.DisableColliderForOneFrame after a parry (Projectile.cs:700-705)
            let since_parry = self.boomerangs[b_idx].parry_tick.map(|t| self.tick.saturating_sub(t));
            // A parry booked by the disc's own FixedUpdate cast (not a Box2D callback) happened one
            // physics step later than a callback parry of the same tick, and its second-tick cast
            // catches (13_r15_LevelMaze(001934): cast parry t337, owner cast catch t339).
            let parry_catch_ok = !matches!(since_parry, Some(0) | Some(2))
                || (since_parry == Some(2) && !self.disc_parry_in_callback[b_idx])
                // A callback parry belongs to the previous physics step: this tick's cast is the
                // kicked disc's first, and it can run straight into its owner's PickupCollider
                // (13_r33_LevelMaze(002317): parried and caught 2.4 wu away on record t434).
                || (since_parry == Some(0) && self.disc_parry_in_callback[b_idx]);
            let parry_sweep_only = since_parry == Some(1);
            if self.boomerangs[b_idx].can_be_picked_up
                && !self.boomerangs[b_idx].explosive
                && !self.disc_squished[b_idx]
                && !self.boomerangs[b_idx].spawned_this_tick
            {
                let mut picked_by: Option<usize> = None;
                let is_public_now = self.boomerangs[b_idx].public_timer >= 1.0;
                // The pickup trigger comes with a physics step, so a disc that lost its owner in this
                // tick is free from the next one on (r125_LevelWhisk t273).
                if is_public_now
                    && self.disc_public_at_start[b_idx]
                    && self.boomerangs[b_idx].state == BoomerangState::Dropped
                    && !self.boomerangs[b_idx].is_mini
                {
                    // Player.cs:2537, 2643: any alive player with HasDiscs < 2 can pick up a
                    // public (DiscOwner == null) Dropped disc, even without ExtraBoomerang.
                    for p_idx in 0..NUM_PLAYERS {
                        if self.players[p_idx].alive
                            && !self.players[p_idx].no_body()
                            && !(self.players[p_idx].is_falling
                                && self.players[p_idx].fall_timer > FALL_AFFORDANCE_S)
                            && self.players[p_idx].boomerangs_held
                                < self.players[p_idx].max_boomerangs.max(2)
                        {
                            // The PickupCollider trigger fired in the previous physics step, at the
                            // tick-start position: an Update-phase RotateSnapTo pin (the AI turning
                            // as it picks the disc up) must not move the player out of range
                            // (13_r8_LevelMaze(001810) t337: 2.119 wu at tick start, 2.214 pinned).
                            let (ppx, ppy) = pre_update_pos[p_idx];
                            let dist = ((ppx - bx).powi(2) + (ppy - by).powi(2)).sqrt();
                            if dist <= pickup_r {
                                picked_by = Some(p_idx);
                                break;
                            }
                        }
                    }
                } else if owner_alive
                    && !is_public_now
                    && parry_catch_ok
                    && self.boomerangs[b_idx].can_collide_with_owner
                    && !self.players[owner_idx].no_body()
                    && !(self.players[owner_idx].is_falling
                        && self.players[owner_idx].fall_timer > FALL_AFFORDANCE_S)
                    && (self.players[owner_idx].boomerangs_held + self.players[owner_idx].pending_discs)
                        < self.players[owner_idx].max_boomerangs.max(2)
                {
                    let dist = ((owner_x - bx).powi(2) + (owner_y - by).powi(2)).sqrt();
                    if parry_sweep_only {
                        // The tick after a parry the PickupCollider only sees the disc through
                        // the disc's own CircleCast along the kicked direction, which ignores a
                        // collider it starts inside (53 recorded parries: start > R, closest <= R).
                        let r_cast = (0.5 + 1.463 - DISC_CLASH_BOX2D_SLOP_WU) / d;
                        let (sx0, sy0) = cast_start[b_idx];
                        let (ex, ey) = (bx - sx0, by - sy0);
                        let el2 = (ex * ex + ey * ey).max(1e-12);
                        let tq = (((owner_x - sx0) * ex + (owner_y - sy0) * ey) / el2).clamp(0.0, 1.0);
                        let closest = ((sx0 + ex * tq - owner_x).powi(2) + (sy0 + ey * tq - owner_y).powi(2)).sqrt();
                        let start_d = ((sx0 - owner_x).powi(2) + (sy0 - owner_y).powi(2)).sqrt();
                        if start_d > r_cast && closest <= r_cast {
                            picked_by = Some(owner_idx);
                        }
                    } else {
                        // Projectile.CheckForCollisions (Projectile.cs:246-262): this tick's
                        // CircleCast hits the owner's PickupCollider where Box2D last synced it
                        // (tick start). Overlaps the cast starts inside are the Box2D trigger's
                        // job: step_owner_catch_triggers, next tick.
                        let _ = dist;
                        let (ox0, oy0) = pre_update_pos[owner_idx];
                        let r_cast = (0.5 + 1.463 - DISC_CLASH_BOX2D_SLOP_WU) / d;
                        let (sx0, sy0) = cast_start[b_idx];
                        let (ex, ey) = (bx - sx0, by - sy0);
                        let el2 = (ex * ex + ey * ey).max(1e-12);
                        let tq = (((ox0 - sx0) * ex + (oy0 - sy0) * ey) / el2).clamp(0.0, 1.0);
                        let closest = ((sx0 + ex * tq - ox0).powi(2) + (sy0 + ey * tq - oy0).powi(2)).sqrt();
                        let start_d = ((sx0 - ox0).powi(2) + (sy0 - oy0).powi(2)).sqrt();
                        // The cast's hits run in order: after a clash (which sets canCollideWithOwner) the
                        // disc is still caught if it meets the PickupCollider further along the same
                        // cast (r40_LevelSquare t209).
                        let el = el2.sqrt();
                        let reachable = clashed_at[b_idx].is_none_or(|(at, cco_before)| {
                            cco_before
                                || circle_cast_circle(sx0, sy0, r_cast, ex / el, ey / el, el, ox0, oy0, 0.0, false)
                                    .is_some_and(|h| h.dist > at)
                        });
                        if start_d > r_cast && closest <= r_cast && reachable {
                            picked_by = Some(owner_idx);
                        }
                    }
                }

                if let Some(p_idx) = picked_by {
                    let is_owner = !is_public_now && p_idx == owner_idx;
                    // A cast catch happens inside the disc's CircleCast, before this tick's
                    // velocityStored update: the catch kick uses the tick-start velocity.
                    let (b_vs_x, b_vs_y) = if parry_sweep_only || (is_owner && CAST_CATCH_PRE_VS) {
                        (pre_vs_x, pre_vs_y)
                    } else {
                        (self.boomerangs[b_idx].vs_x, self.boomerangs[b_idx].vs_y)
                    };
                    self.apply_disc_catch(b_idx, p_idx, is_owner, b_vs_x, b_vs_y);
                    if is_public_now {
                        // A public disc is taken by the PickupCollider trigger of the previous
                        // physics step, before this tick's Update: apply that Update's
                        // CooldownAttack decrement, as step_owner_catch_triggers does
                        // (15_r4_LevelMaze(004817) t269: attack_cd 0.083 on the pickup record).
                        let upd = self.frame_dt();
                        let p = &mut self.players[p_idx];
                        if upd > 0.0 {
                            p.slash_cd -= upd * p.time_scaler;
                        }
                    }
                    continue;
                }
            }

            // --- 6b. Boomerang Orbit -> Free Shield timer (Disc.cs:405-435) ---
            if self.boomerangs[b_idx].state == BoomerangState::Returning
                && owner_alive
                && !self.boomerangs[b_idx].explosive
            {
                let dx = owner_x - bx;
                let dy = owner_y - by;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist < orbit_charge_r {
                    let mut emit_charged = false;
                    let mut emit_shield = false;
                    {
                        let b = &mut self.boomerangs[b_idx];
                        if !b.orbit_is_charged {
                            if b.orbit_timer < orbit_dur {
                                b.orbit_timer += upd * b.time_scaler; // Disc.Update
                            }
                            if b.orbit_timer >= orbit_dur {
                                b.orbit_is_charged = true;
                                b.aim_power = 1.0;
                                emit_charged = true;
                            }
                        } else if dist < orbit_shield_r {
                            b.orbit_timer = (b.orbit_timer + upd * b.time_scaler).min(orbit_shield_dur);
                            if b.orbit_timer >= orbit_shield_dur {
                                emit_shield = true;
                            }
                        }
                    }
                    if emit_charged {
                        self.events.push(SimEvent {
                            event_type: "orbit_charged",
                            tick: self.tick,
                            killer_id: Some(owner_idx as u8),
                            victim_id: None,
                            cause: Some("orbit"),
                            x: bx,
                            y: by,
                        });
                    }
                    if emit_shield && self.players[owner_idx].grant_free_shield() {
                        self.events.push(SimEvent {
                            event_type: "orbit_shield",
                            tick: self.tick,
                            killer_id: Some(owner_idx as u8),
                            victim_id: None,
                            cause: Some("orbit"),
                            x: owner_x,
                            y: owner_y,
                        });
                    }
                } else {
                    self.boomerangs[b_idx].orbit_is_charged = false;
                    self.boomerangs[b_idx].orbit_timer = 0.0;
                }
            } else {
                self.boomerangs[b_idx].orbit_is_charged = false;
                self.boomerangs[b_idx].orbit_timer = 0.0;
            }

            // --- 7. Lethal & Shield Collision (ANY non-Dropped disc is lethal, EVEN at 0 wu/s apex!) ---
            if self.boomerangs[b_idx].state == BoomerangState::Dropped
                || self.boomerangs[b_idx].projectile_started_dropped
                || self.disc_squished[b_idx]
            {
                continue;
            }
            let b_owner = self.boomerangs[b_idx].owner_id;
            for p_idx in 0..NUM_PLAYERS {
                if !self.players[p_idx].can_be_hit() {
                    continue;
                }
                // The casts meet the colliders where the last sync left them: before this frame's snap and before
                // the moving floor carried the player (r118_LevelSpin t431), unless a disc's squish synced them.
                let (hx, hy) = if self.disc_synced { (self.players[p_idx].x, self.players[p_idx].y) } else { pre_update_pos[p_idx] };
                // Own disc NEVER kills owner (Actor.cs:1632: `!(component.owner != this)`)
                if p_idx == b_owner as usize && !self.constants.combat.self_boomerang_can_kill {
                    continue;
                }
                let shielded = self.players[p_idx].has_powerup(PowerUpKind::Shield);
                let deflected = self.players[p_idx].deflected_disc_timers[b_idx] > 0;
                if deflected && !shielded {
                    continue;
                }

                // Active melee parry takes priority (Projectile.cs:266). A disc entering the
                // MeleeCollider during this physics step is parried by the trigger callback, which
                // lands before the NEXT tick's movement (step_player_slash_active runs first there).
                // Recordings confirm: parrying here, mid-step, was one tick early. So here the
                // slasher is only protected from this disc's damage; the parry happens next tick.
                // Only a cast that reaches the blade stops there: a disc coming from behind goes on to the
                // DamageCollider (Projectile.cs:268, Actor.cs:1635; r150_LevelPinball t178).
                let cast_r = DISC_WALL_CAST_WU / self.world_scale();
                if self.is_player_slash_active(p_idx)
                    && self.is_in_melee_polygon(p_idx, bx, by, cast_r)
                    && !self.is_in_melee_polygon(p_idx, cast_start[b_idx].0, cast_start[b_idx].1, cast_r)
                    && !self.segment_blocked_by_wall(self.players[p_idx].x, self.players[p_idx].y, bx, by)
                {
                    continue;
                }

                if self.players[p_idx].dashing {
                    // Projectile.cs:566-569: CircleCastNonAlloc hitting a dashing opponent's ShieldCollider
                    // still sets canCollideWithOwner = true even though Bounce is skipped (Rooms r12 t186).
                    if shielded && !deflected {
                        let (px, py) = (hx, hy);
                        let (sbx, sby) = cast_start[b_idx];
                        let start_inside = ((sbx - px).powi(2) + (sby - py).powi(2)).sqrt() <= shield_cast_r;
                        let seg_x = bx - sbx;
                        let seg_y = by - sby;
                        let seg_len_sq = seg_x * seg_x + seg_y * seg_y;
                        let t_c = if seg_len_sq > 1e-10 {
                            (((px - sbx) * seg_x + (py - sby) * seg_y) / seg_len_sq).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        let sd = ((sbx + seg_x * t_c - px).powi(2) + (sby + seg_y * t_c - py).powi(2)).sqrt();
                        if sd <= shield_cast_r && !start_inside {
                            self.disc_cast_shield[b_idx] |= 1u8 << p_idx;
                            if !self.boomerangs[b_idx].projectile_started_dropped && !self.boomerangs[b_idx].explosive {
                                self.boomerangs[b_idx].can_collide_with_owner = true;
                            }
                        }
                    }
                    continue;
                }
                if self.players[p_idx].invuln_timer > 0.0 && !shielded {
                    continue;
                }
                let px = self.players[p_idx].x;
                let py = self.players[p_idx].y;
                let dx = bx - px;
                let dy = by - py;
                let dist = (dx * dx + dy * dy).sqrt();

                // Wall LOS raycast (DamageCollider.cs:29, ShieldCollider.cs:25)
                let mut shield_hurts = true;
                if self.segment_blocked_by_wall(px, py, bx, by) {
                    if !shielded {
                        continue;
                    }
                    shield_hurts = false;
                }

                // Ignore damage/shield if actively slashing toward incoming disc (Actor.cs:1636, Player.cs:2392)
                if self.players[p_idx].slashing && dist > 1e-5 {
                    let dot_fwd = (dx / dist) * self.players[p_idx].facing.cos()
                        + (dy / dist) * self.players[p_idx].facing.sin();
                    if dot_fwd > 0.0 {
                        if !shielded {
                            continue;
                        }
                        shield_hurts = false;
                    }
                }

                // ShieldCollider check during Disc.FixedUpdate (Projectile.cs:249 CircleCastNonAlloc
                // at 1.8620 + 0.50 - 0.01375 = 2.34825 wu). Tick-start 2.5745 wu Box2D overlaps
                // are handled in step_disc_damage_triggers.
                if shielded {
                    let (sbx, sby) = cast_start[b_idx];
                    // Unity Physics2DSettings.queriesStartInColliders = false on every tick.
                    let start_inside = ((sbx - hx).powi(2) + (sby - hy).powi(2)).sqrt() <= shield_cast_r;
                    // Closest distance along the swept move segment [start_pos, (bx, by)]
                    let seg_x = bx - sbx;
                    let seg_y = by - sby;
                    let seg_len_sq = seg_x * seg_x + seg_y * seg_y;
                    let t_closest = if seg_len_sq > 1e-10 {
                        (((hx - sbx) * seg_x + (hy - sby) * seg_y) / seg_len_sq).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let sweep_dist = ((sbx + seg_x * t_closest - hx).powi(2)
                        + (sby + seg_y * t_closest - hy).powi(2))
                    .sqrt();
                    if sweep_dist <= shield_cast_r && !start_inside {
                        // Projectile.cs:266-267, 570: CheckForCollisions passes pre-move pos for
                        // normal and pre-step velocityStored to Player.OnShieldColliderTriggered,
                        // then line 217 stores the bounced velocity into velocityStored.
                        // Player.cs:2406: the same OnShieldColliderTriggered credits the disc's
                        // owner for 1.5 s (lab recording: shield broken by a disc, fall into
                        // water 52 ticks later, kill counted for the thrower).
                        {
                            let o = self.boomerangs[b_idx].owner_id as usize;
                            if o != p_idx && o < NUM_PLAYERS {
                                self.set_killer(p_idx, o, 1.5);
                            }
                        }
                        self.apply_disc_shield_bounce(
                            b_idx, p_idx, sbx, sby, px, py, pre_vs_x, pre_vs_y, !deflected, shield_hurts,
                        );
                        self.disc_cast_shield[b_idx] |= 1u8 << p_idx;
                        self.boomerangs[b_idx].vs_x = self.boomerangs[b_idx].vx;
                        self.boomerangs[b_idx].vs_y = self.boomerangs[b_idx].vy;
                        continue;
                    }
                    continue;
                }

                // DamageCollider kill check during Disc.FixedUpdate (Projectile.cs:249 CircleCastNonAlloc
                // at 0.50 + 0.9975 - 0.01375 = 1.48375 wu). Tick-start 1.71 wu Box2D OnTriggerEnter2D
                // overlaps are handled in step_disc_damage_triggers (step 2b).
                // Unity Physics2DSettings.queriesStartInColliders = false: on ANY tick where the
                // disc starts already overlapping DamageCollider (`start_dist <= disc_lethal_r`,
                // e.g. spawn tick or tick TemporaryInvulnerability ends — Rooms r14 t198),
                // CircleCastNonAlloc ignores the collider; OnTriggerEnter2D/Stay handles it next tick.
                let start_inside = {
                    let (sx, sy) = cast_start[b_idx];
                    ((sx - hx).powi(2) + (sy - hy).powi(2)).sqrt() <= disc_lethal_r
                };
                if ((bx - hx).powi(2) + (by - hy).powi(2)).sqrt() <= disc_lethal_r && !start_inside {
                    self.apply_lethal_hit(p_idx, Some(b_owner), "boomerang", false);
                }
            }
        }
        for b in &mut self.boomerangs {
            b.spawned_this_tick = false;
            b.dp.skip_fixed = false;
        }
    }

    /// Player.OnShieldColliderTriggered(Projectile) (`Player.cs:2386-2434`) +
    /// Projectile.OnTriggerEnter2D(ShieldCollider) (`Projectile.cs:559-630`).
    /// Uses Unity's 3D `(disc.pos - player.pos).normalized` cast to `Vector2` (`dz = 0.5 wu`).
    #[allow(clippy::too_many_arguments)]
    fn apply_disc_shield_bounce(
        &mut self,
        b_idx: usize,
        p_idx: usize,
        bx_for_normal: f32,
        by_for_normal: f32,
        px: f32,
        py: f32,
        b_vs_x: f32,
        b_vs_y: f32,
        disc_bounces: bool,
        shield_hurts: bool,
    ) {
        let d = self.world_scale();
        let b_owner = self.boomerangs[b_idx].owner_id;
        let b_aim = self.boomerangs[b_idx].aim_power;
        let b_ts = self.boomerangs[b_idx].time_scaler;
        let p_vs_x = self.players[p_idx].vs_x;
        let p_vs_y = self.players[p_idx].vs_y;
        let p_ts = self.players[p_idx].time_scaler;
        let num = ((1.0 / p_ts) * b_ts).max((1.0 / b_ts) * p_ts);
        let dz = self.boomerangs[b_idx].dz_wu / d;
        let sdx = bx_for_normal - px;
        let sdy = by_for_normal - py;
        let sdist3 = (sdx * sdx + sdy * sdy + dz * dz).sqrt();
        let (nx, ny) = if sdist3 > 1e-5 {
            (sdx / sdist3, sdy / sdist3)
        } else {
            (1.0, 0.0)
        };
        if !shield_hurts {
        } else if b_aim >= 1.0 {
            let dot_r = p_vs_x * nx + p_vs_y * ny;
            self.break_shield_with_pushback(
                p_idx,
                Some(b_owner),
                "boomerang",
                -(p_vs_x - b_vs_x) * 1.2 * num * d,
                -(p_vs_y - b_vs_y) * 1.2 * num * d,
                0.2,
                0.75,
            );
            // Player.cs:2420: the push adds to the reflected velocity, not to zero.
            self.players[p_idx].vx += p_vs_x - 2.0 * dot_r * nx;
            self.players[p_idx].vy += p_vs_y - 2.0 * dot_r * ny;
        } else {
            let stun_t = if self.stunned_for_push(p_idx) {
                0.0
            } else {
                0.2
            };
            self.break_shield_with_pushback(
                p_idx,
                Some(b_owner),
                "boomerang",
                b_vs_x * num * d,
                b_vs_y * num * d,
                0.4,
                stun_t,
            );
        }
        if !disc_bounces {
            return;
        }
        // Bounce disc off ShieldCollider (Projectile.cs:566-584, 627-630)
        if !self.boomerangs[b_idx].projectile_started_dropped
            && !self.boomerangs[b_idx].explosive
        {
            self.boomerangs[b_idx].can_collide_with_owner = true;
        }
        let cvx = self.boomerangs[b_idx].vx;
        let cvy = self.boomerangs[b_idx].vy;
        let cur_spd = (cvx * cvx + cvy * cvy).sqrt();
        let mut vin_x = cvx;
        let mut vin_y = cvy;
        let vaway_x = -nx * cur_spd;
        let vaway_y = -ny * cur_spd;
        if cur_spd > 1e-5 {
            let dot_vn = (cvx / cur_spd) * nx + (cvy / cur_spd) * ny;
            if dot_vn > 0.0 {
                vin_x = vaway_x;
                vin_y = vaway_y;
            } else if dot_vn > -0.5 {
                vin_x = cvx * 0.25 + vaway_x * 0.75;
                vin_y = cvy * 0.25 + vaway_y * 0.75;
            }
        }
        if cur_spd < 0.1 / d {
            vin_x = -nx / d;
            vin_y = -ny / d;
        }
        self.boomerangs[b_idx].can_home = false;
        self.disc_bounce(b_idx, vin_x, vin_y, nx, ny, false);
    }

    /// Cause-specific shield break with exact Unity `StartPushback` (Player.cs:2386-2473).
    #[allow(clippy::too_many_arguments)]
    fn break_shield_with_pushback(
        &mut self,
        victim_idx: usize,
        killer_id: Option<u8>,
        cause: &'static str,
        push_dir_wu_x: f32,
        push_dir_wu_y: f32,
        push_dur: f32,
        stun_dur: f32,
    ) {
        if !self.players[victim_idx].consume_shield() {
            return;
        }
        let vx = self.players[victim_idx].x;
        let vy = self.players[victim_idx].y;
        self.players[victim_idx].invuln_timer = self.constants.powerups.shield.break_invulnerable_s;
        // StopAiming blocks a held throw until it is let go: no throw comes of it (r118_LevelSpin t391)
        self.stop_aiming(victim_idx, self.players[victim_idx].input_mag, self.players[victim_idx].prev_throw_hold);
        self.players[victim_idx].vx = 0.0;
        self.players[victim_idx].vy = 0.0;
        self.start_pushback(victim_idx, push_dir_wu_x, push_dir_wu_y, push_dur, stun_dur);

        if let Some(kid) = killer_id {
            if kid as usize != victim_idx && (kid as usize) < NUM_PLAYERS {
                self.players[kid as usize].shield_breaks_dealt += 1;
                self.players[kid as usize].tick_shield_breaks_dealt += 1;
                self.tick_stats[kid as usize][STAT_SHIELD_BREAKS] += 1;
            }
        }
        self.events.push(SimEvent {
            event_type: "shield_break",
            tick: self.tick,
            killer_id,
            victim_id: Some(victim_idx as u8),
            cause: Some(cause),
            x: vx,
            y: vy,
        });
    }

    /// Actor.SetKiller (Actor.cs:2097-2102).
    pub(crate) fn set_killer(&mut self, victim_idx: usize, killer_idx: usize, duration: f32) {
        let p = &mut self.players[victim_idx];
        p.killer = killer_idx as u8;
        p.killer_timer = duration;
    }

    /// Who Player.Die credits (Player.cs:3382-3393) for a death with no direct attacker:
    /// the last player who bumped / moved a wall onto the victim while their timer runs.
    /// None = the victim's own fault (scoring treats it as a suicide, or a plain death for falls).
    fn credited_killer(&self, victim_idx: usize) -> Option<u8> {
        let k = self.players[victim_idx].killer;
        if (k as usize) != victim_idx && (k as usize) < NUM_PLAYERS {
            Some(k)
        } else {
            None
        }
    }

    fn apply_lethal_hit(
        &mut self,
        victim_idx: usize,
        killer_id: Option<u8>,
        cause: &'static str,
        bypass_shield_and_invuln: bool,
    ) {
        if !self.players[victim_idx].alive {
            return;
        }
        if self.decoy_turn == Some(victim_idx as u8) {
            self.players[victim_idx].alive = false;
            return;
        }
        if !bypass_shield_and_invuln
            && (self.players[victim_idx].dashing || self.players[victim_idx].invuln_timer > 0.0)
        {
            return;
        }
        let vx = self.players[victim_idx].x;
        let vy = self.players[victim_idx].y;

        if !bypass_shield_and_invuln && self.players[victim_idx].has_powerup(PowerUpKind::Shield) {
            let (px_wu, py_wu) = if let Some(kid) = killer_id {
                if kid as usize != victim_idx && (kid as usize) < NUM_PLAYERS {
                    let dx = vx - self.players[kid as usize].x;
                    let dy = vy - self.players[kid as usize].y;
                    let dl = (dx * dx + dy * dy).sqrt().max(1e-4);
                    ((dx / dl) * 40.0, (dy / dl) * 40.0)
                } else {
                    (0.0, 0.0)
                }
            } else {
                (0.0, 0.0)
            };
            self.break_shield_with_pushback(victim_idx, killer_id, cause, px_wu, py_wu, 0.3, 0.25);
            return;
        }

        let fixed_phase = self.in_fixed_phase;
        let p = &mut self.players[victim_idx];
        p.alive = false;
        p.dead_time = 0.0;
        p.dead_wait = if fixed_phase { 2 } else { 1 };
        p.vx = 0.0;
        p.vy = 0.0;
        p.dashing = false;
        p.slashing = false;
        p.is_disarming = false;
        p.charging = false;
        p.is_aiming = false;
        p.retrieve_charge = 0.0;
        p.tick_died = true;
        self.pw_on_death(victim_idx);
        let killer_id = self.pw_credit_boundary_owner(victim_idx, killer_id);

        self.tick_stats[victim_idx][STAT_DEATHS] += 1;
        match cause {
            "water" | "cliff" | "out_of_bounds" | "squished" => {
                self.tick_stats[victim_idx][STAT_HAZARD_DEATHS] += 1;
            }
            "sudden_death" => {
                self.tick_stats[victim_idx][STAT_SD_DEATHS] += 1;
            }
            "boomerang" => {
                self.tick_stats[victim_idx][STAT_BOOM_DEATHS] += 1;
            }
            "slash" => {
                self.tick_stats[victim_idx][STAT_SLASH_DEATHS] += 1;
            }
            "explosion" => {
                self.tick_stats[victim_idx][STAT_EXPLOSION_DEATHS] += 1;
            }
            _ => {}
        }

        if let Some(kid) = killer_id {
            if kid as usize == victim_idx {
                self.tick_stats[victim_idx][STAT_SELF_KILLS] += 1;
            } else if (kid as usize) < NUM_PLAYERS {
                self.players[kid as usize].kills += 1;
                self.players[kid as usize].tick_kills += 1;
                self.tick_stats[kid as usize][STAT_KILLS] += 1;
            }
        }

        self.events.push(SimEvent {
            event_type: "kill",
            tick: self.tick,
            killer_id,
            victim_id: Some(victim_idx as u8),
            cause: Some(cause),
            x: vx,
            y: vy,
        });
    }

    /// Actor.Update fall timer (Actor.cs:1973-2000): 0.33s affordance save, dies at 0.66s water / 0.74s cliff.
    fn step_falling_players(&mut self, dt: f32, use_interp: bool, alpha: f32) {
        for p_idx in 0..NUM_PLAYERS {
            self.step_falling_player(p_idx, dt, use_interp, alpha);
        }
    }

    fn step_falling_player(&mut self, p_idx: usize, dt: f32, use_interp: bool, alpha: f32) {
        if !self.constants.combat.water_kills_player || dt <= 0.0 || !self.players[p_idx].alive || !self.players[p_idx].is_falling {
            return;
        }
        let shield_blocks = self.constants.powerups.shield.blocks_water;
        let ts = self.players[p_idx].time_scaler;
        let (fx, fy) = if use_interp {
            let p = &self.players[p_idx];
            (p.prev_x + (p.x - p.prev_x) * alpha, p.prev_y + (p.y - p.prev_y) * alpha)
        } else {
            (self.players[p_idx].x, self.players[p_idx].y)
        };
        if self.players[p_idx].fall_timer < self.players[p_idx].fall_duration {
            if ts == 1.0
                && self.players[p_idx].fall_timer < FALL_AFFORDANCE_S
                && self.players[p_idx].falls_saved == 0
                && !self.is_position_over_hazard(fx, fy)
            {
                self.players[p_idx].is_falling = false;
                self.players[p_idx].falls_saved =
                    self.players[p_idx].falls_saved.saturating_add(1);
                self.tick_stats[p_idx][STAT_FALLS_SAVED] += 1;
                return;
            }
            self.players[p_idx].fall_timer += dt * ts;
            self.players[p_idx].fall_step = dt * ts;
        } else {
            let cause = self.hazard_kind_at(fx, fy);
            self.players[p_idx].is_falling = false;
            let k = self.credited_killer(p_idx);
            self.apply_lethal_hit(p_idx, k, cause, !shield_blocks);
        }
    }

    /// Unity LevelManager.shrinkCurve (LevelManager.cs:156): flat 0 for u <= 0.08, then
    /// two-segment cubic easing to 1.0 at u = 1.0 (fit to recorded boundary_size to < 5e-6).
    #[inline]
    fn shrink_curve(u: f32) -> f32 {
        if u <= 0.08 {
            return 0.0;
        }
        if u >= 1.0 {
            return 1.0;
        }
        if u <= 0.90 {
            let s = u - 0.08;
            (((0.06980926 * s + 1.1924000) * s + 0.09332792) * s - 0.00013185).clamp(0.0, 1.0)
        } else {
            let s = u - 0.90;
            (((51.658388 * s - 18.663964) * s + 2.1832017) * s + 0.9166609).clamp(0.0, 1.0)
        }
    }

    /// CellManager.RegisterCell (`CellManager.cs:50, 96-121, 173-198`): snap to 1.2 wu grid.
    fn register_fire_cell(&mut self, x: f32, y: f32, duration: f32, owner_id: Option<u8>) {
        self.cells_register(powerups_disc::CELL_FIRE, x, y, duration, owner_id);
    }

    /// Actor burn trail, extinguish-by-running and burn countdown (`Actor.cs:773-776, 2025-2056`,
    /// `Player.cs:1228-1315`). The cells themselves (CellManager grid, expiry, the fire / ice
    /// touch in Actor.FixedUpdate) are in powerups_disc.rs.
    fn step_fire(&mut self, dt: f32, prev_pos: &[(f32, f32); NUM_PLAYERS]) {
        let _ = dt;
        let d = self.world_scale();
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            let px = self.players[i].x;
            let py = self.players[i].y;
            let moved_wu = ((px - prev_pos[i].0).powi(2) + (py - prev_pos[i].1).powi(2)).sqrt() * d;
            // Actor.MoveActor (Actor.cs:851-853) adds `moveAmount` before this step's value is
            // assigned: the PREVIOUS step's move (full-state recording: a burning player
            // slowing against a wall drops its next cell one step before this step's own move
            // would). The cell itself is dropped at the top of the next Actor.FixedUpdate.
            let prev_move = self.players[i].pw.ice.last_move_wu;
            self.players[i].pw.ice.last_move_wu = moved_wu;
            if self.players[i].is_on_fire {
                self.players[i].fire_distance += prev_move;
                // Player.cs:1315: extinguishAmount += moveDist / dashDistance(11.06) * 0.24
                self.players[i].extinguish_amount += moved_wu / 11.06 * 0.24;
            }
        }
    }

    /// Actor.Update burn countdown (Actor.cs:2024-2051), in the Update phase: a player set
    /// alight in FixedUpdate N has burnTimer 0 in record N and dies in record N + 151
    /// (full-state recording), one record later than counting from the same step.
    pub(crate) fn step_burn_update(&mut self, step_dt: f32) {
        if step_dt <= 0.0 {
            return;
        }
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive || !self.players[i].is_on_fire {
                continue;
            }
            if self.players[i].burn_timer < self.players[i].burn_duration - self.pwd_frame_eps() {
                let ts = self.players[i].time_scaler;
                self.players[i].burn_timer += step_dt * ts;
                if self.players[i].is_on_wet_floor
                    || self.players[i].pw.ice.slime_timing
                    || self.players[i].extinguish_amount >= 1.0
                {
                    self.players[i].is_on_fire = false;
                    self.players[i].burn_timer = 0.0;
                    self.players[i].extinguish_amount = 0.0;
                }
            } else {
                let killer = self.players[i].fire_owner;
                self.apply_lethal_hit(i, killer, "fire", false);
                self.players[i].is_on_fire = false;
                self.players[i].burn_timer = 0.0;
                self.players[i].extinguish_amount = 0.0;
            }
        }
    }

    /// Player.CheckIfPlayerIsInBounds (Player.cs:1528-1584) + LevelManager.IsInBounds (LevelManager.cs:619):
    /// Strict interior is in bounds; while OOB, decrement remaining timer while > 0, and die on the
    /// next tick once <= 0 (181 ticks at 60Hz for 3.0s normal, 226 ticks for 3.75s while shrinking).
    fn step_out_of_bounds(&mut self, use_interp: bool, oob_check_pos: &[(f32, f32); NUM_PLAYERS]) {
        let step_dt = self.frame_dt();
        if self.update_dt >= 0.0 && step_dt <= 0.0 {
            // No Update() frame ran before this FixedUpdate (update_count == 0), so
            // Player.CheckIfPlayerIsInBounds() did not execute on this tick.
            return;
        }
        let b = self.live_bounds.clone();
        let cause = if self.shrink_begun() {
            "sudden_death"
        } else {
            "out_of_bounds"
        };
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            let (mut x, mut y) = if use_interp {
                oob_check_pos[i]
            } else {
                (self.players[i].x, self.players[i].y)
            };
            // A TeleportDisc jump happened earlier in this same Update: the check sees the new place.
            if let Some(tp) = self.players[i].pw.ice.tp_pos.take() {
                x = tp.0;
                y = tp.1;
            }
            // LevelManager.IsInBounds: everywhere is in bounds on allowPlayersOutOfBounds levels until
            // StartShrinkingLevelBoundary turns that off.
            let free = self.arena.allow_oob && !self.shrink_begun();
            if !self.players[i].in_manhole() && !free && (x <= b.min_x || x >= b.max_x || y <= b.min_y || y >= b.max_y) {
                if self.players[i].oob_timer <= 0.0 && self.sd_shrinking && self.shrink_begun() {
                    self.players[i].oob_duration = OOB_SHRINKING_DURATION_S;
                }
                if self.players[i].oob_timer >= self.players[i].oob_duration - 1e-4 {
                    let k = self.credited_killer(i);
                    self.apply_lethal_hit(i, k, cause, true);
                } else if !self.players[i].is_falling {
                    self.players[i].oob_timer += step_dt;
                }
            } else {
                self.players[i].oob_timer = 0.0;
                self.players[i].oob_duration = OOB_DURATION_S;
            }
        }
    }

    /// A replay schedules a recorded shrink ahead of time with a negative timer: until it reaches 0 the
    /// level counts as not shrinking (r136_LevelTeleportals t373: 3.75 s out of bounds instead of 3).
    pub fn shrink_begun(&self) -> bool {
        self.sd_shrink_started && self.sd_shrink_timer > -1e-3
    }

    /// LevelManager.StartShrinkingLevelBoundary / Update (LevelManager.cs:151-174, 746-792) +
    /// GameManager.cs:737-745: shrink rectangular live_bounds toward 10x10 wu over size.x / 7s,
    /// feeding step_out_of_bounds instead of instant-killing outside a circular radius.
    fn step_sudden_death(&mut self, dt: f32) {
        if self.active_players <= 1 {
            return;
        }
        let alive_count = self.players.iter().filter(|p| p.alive).count();
        if self.sd_shrinking && alive_count < 2 {
            self.sd_shrinking = false;
            return;
        }
        let elapsed_s = self.tick as f32 * dt;
        if !self.sd_shrink_started
            && alive_count > 1
            && elapsed_s >= self.constants.competition_rules.sudden_death_start_s
        {
            self.sd_shrink_started = true;
            self.sd_shrinking = true;
            self.sd_shrink_timer = 0.0;
            self.sd_start_bounds = self.live_bounds.clone();
            let d = self.world_scale();
            let start_w_wu = self.sd_start_bounds.width() * d;
            self.sd_shrink_duration = (start_w_wu / LEVEL_BOUNDARY_SHRINK_SPEED_WU).max(0.1);
            let half_target = (LEVEL_BOUNDARY_SHRUNK_WIDTH_WU * 0.5) / d;
            let hx = half_target.min(self.sd_start_bounds.width() * 0.5);
            let hy = half_target.min(self.sd_start_bounds.height() * 0.5);
            // GameManager: StartShrinkingLevelBoundary(GetRandomPointInLevelBounds()) -- up to 8 uniform
            // tries inside the current boundary, keeping the first clear of hazards (3 wu) and
            // obstacles (1 wu); then LevelManager clamps it so the shrunk box stays inside the level.
            let (tx, ty) = self.sudden_death_target(d);
            let cx = tx.clamp(
                self.sd_start_bounds.min_x + hx,
                self.sd_start_bounds.max_x - hx,
            );
            let cy = ty.clamp(
                self.sd_start_bounds.min_y + hy,
                self.sd_start_bounds.max_y - hy,
            );
            self.sd_target_bounds = crate::config::Bounds {
                min_x: cx - hx,
                max_x: cx + hx,
                min_y: cy - hy,
                max_y: cy + hy,
            };
        }
        if self.sd_shrinking {
            let t = if self.sd_shrink_timer < self.sd_shrink_duration {
                // LevelManager.Update: advances by Time.deltaTime (the Update clock)
                self.sd_shrink_timer += self.frame_dt();
                Self::shrink_curve((self.sd_shrink_timer / self.sd_shrink_duration).clamp(0.0, 1.0))
            } else {
                self.sd_shrinking = false;
                1.0
            };
            let s = &self.sd_start_bounds;
            let e = &self.sd_target_bounds;
            self.live_bounds = crate::config::Bounds {
                min_x: s.min_x + (e.min_x - s.min_x) * t,
                max_x: s.max_x + (e.max_x - s.max_x) * t,
                min_y: s.min_y + (e.min_y - s.min_y) * t,
                max_y: s.max_y + (e.max_y - s.max_y) * t,
            };
            let target_r = (0.5 * e.width()).hypot(0.5 * e.height());
            self.zone_radius = self.zone_initial_radius + (target_r - self.zone_initial_radius) * t;
        }
    }

    /// Write all 6 agents' 179-float (v1) observations into a flat slice of length 6 * 179.
    #[allow(dead_code)]
    pub fn write_observations(&self, out: &mut [f32]) {
        self.write_observations_dim(out, OBS_DIM);
    }

    /// Write all 6 agents' observations with per-agent stride `obs_dim`:
    /// OBS_DIM (v1, 179) or OBS_DIM_V2 (v2 human-visible layout, 277).
    pub fn write_observations_dim(&self, out: &mut [f32], obs_dim: usize) {
        self.write_observations_rays(out, obs_dim, ALL_SEATS);
    }

    /// The same, with wall and hazard rays only for the seats whose bit is set in `rays`; the other seats' ray
    /// values are 0. Rays are about half of a tick's work.
    pub fn write_observations_rays(&self, out: &mut [f32], obs_dim: usize, rays: u8) {
        if obs_dim == OBS_DIM_V2 {
            self.write_observations_v2(out, rays);
        } else {
            self.write_observations_v1(out, ALL_SEATS, rays);
        }
    }

    /// v1 rows, rays included, of only the seats whose bit is set in `seats`; the other rows are left as they are.
    pub fn write_observations_seats(&self, out: &mut [f32], seats: u8) {
        self.write_observations_v1(out, seats, seats);
    }

    fn write_observations_v1(&self, out: &mut [f32], seats: u8, rays: u8) {
        let obs_dim = OBS_DIM;
        debug_assert!(out.len() >= NUM_PLAYERS * obs_dim);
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

        let inv_arena_w = 1.0 / arena_w;
        let inv_arena_h = 1.0 / arena_h;
        let inv_half_w = 1.0 / half_w;
        let inv_half_h = 1.0 / half_h;
        let inv_diag = 1.0 / diag;
        let inv_p_vel = 1.0 / p_vel_scale;
        let inv_b_vel = 1.0 / b_vel_scale;
        let inv_dash_cd = 1.0 / dash_cd_max;
        let inv_slash_cd = 1.0 / slash_cd_max;
        let inv_charge_max = 1.0 / charge_max;
        let grid = &self.arena.grid;

        for agent_idx in 0..NUM_PLAYERS {
            if seats >> agent_idx & 1 == 0 {
                continue;
            }
            let base = agent_idx * obs_dim;
            let obs = &mut out[base..base + obs_dim];
            obs.fill(0.0);

            let me = &self.players[agent_idx];
            // Skip obs extraction & raycasting for inactive seats and already-dead players.
            // Live seats (including on truncated timeout) and players on their death tick still receive full obs.
            if agent_idx >= self.active_players || (!me.alive && !me.tick_died) {
                continue;
            }

            // 1. Self state (15 floats: indices 0..15)
            obs[0] = ((me.x - cx) * inv_half_w).clamp(-1.5, 1.5);
            obs[1] = ((me.y - cy) * inv_half_h).clamp(-1.5, 1.5);
            obs[2] = (me.vx * inv_p_vel).clamp(-2.0, 2.0);
            obs[3] = (me.vy * inv_p_vel).clamp(-2.0, 2.0);
            obs[4] = me.facing.cos();
            obs[5] = me.facing.sin();
            obs[6] = if me.boomerangs_held > 0 { 1.0 } else { 0.0 };
            obs[7] = (me.dash_cd * inv_dash_cd).clamp(0.0, 1.0);
            obs[8] = (me.slash_cd * inv_slash_cd).clamp(0.0, 1.0);
            obs[9] = (me.charge_timer * inv_charge_max).clamp(0.0, 1.0);
            for k in 0..5 {
                obs[10 + k] = if me.powerups[k] { 1.0 } else { 0.0 };
            }

            // 2. Other 5 players: living opponents sorted first by dist^2, then dead/inactive zero-padded (indices 15..50)
            let mut others: [(u8, f32, usize); NUM_PLAYERS - 1] = [(1, 0.0, 0); NUM_PLAYERS - 1];
            let mut oi = 0;
            for j in 0..NUM_PLAYERS {
                if j == agent_idx {
                    continue;
                }
                let o = &self.players[j];
                if o.alive {
                    let dx = o.x - me.x;
                    let dy = o.y - me.y;
                    others[oi] = (0, dx * dx + dy * dy, j);
                } else {
                    others[oi] = (1, 0.0, j);
                }
                oi += 1;
            }
            others.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.total_cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });

            for (slot, &(dead_rank, _, other_idx)) in others.iter().enumerate() {
                if dead_rank != 0 {
                    // Dead/inactive slots stay zeroed
                    continue;
                }
                let o = &self.players[other_idx];
                let off = 15 + slot * 7;
                obs[off] = ((o.x - me.x) * inv_arena_w).clamp(-2.0, 2.0);
                obs[off + 1] = ((o.y - me.y) * inv_arena_h).clamp(-2.0, 2.0);
                obs[off + 2] = (o.vx * inv_p_vel).clamp(-2.0, 2.0);
                obs[off + 3] = (o.vy * inv_p_vel).clamp(-2.0, 2.0);
                obs[off + 4] = 1.0;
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
                obs[off] = ((b.x - me.x) * inv_arena_w).clamp(-2.0, 2.0);
                obs[off + 1] = ((b.y - me.y) * inv_arena_h).clamp(-2.0, 2.0);
                obs[off + 2] = (b.vx * inv_b_vel).clamp(-2.0, 2.0);
                obs[off + 3] = (b.vy * inv_b_vel).clamp(-2.0, 2.0);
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
                if !bk.active || self.pm.book_collected[k_idx] {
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
                obs[off] = ((bk.x - me.x) * inv_arena_w).clamp(-2.0, 2.0);
                obs[off + 1] = ((bk.y - me.y) * inv_arena_h).clamp(-2.0, 2.0);
                // A book has no power until it is picked up (Powerup.GetCollected rolls it), which
                // is also what the live bridge reports (kind "none" -> 0.0 in bridge_obs).
                obs[off + 2] = 0.0;
            }

            // 5. Environment: 16 rays x (wall_dist_norm, hazard_dist_norm) + zone_radius_norm (33 floats: 146..179)
            // Accelerated via 2D uniform spatial grid DDA + precomputed ray reciprocals.
            let ox = me.x;
            let oy = me.y;
            let origin_in_polygon = rays >> agent_idx & 1 == 1
                && grid.origin_in_polygon(ox, oy, &self.arena.solid_walls, &self.arena.breakable_props, &self.prop_broken);
            for k in 0..if rays >> agent_idx & 1 == 1 { RAY_COUNT } else { 0 } {
                let (rdx, rdy, inv_dx, inv_dy) = RAY_DIRS_INV[k];
                let init_wall_d =
                    ray_bounds_dist_inv(ox, oy, rdx, rdy, inv_dx, inv_dy, diag, bounds);
                let wall_d = grid.raycast_wall_and_props_from(
                    ox,
                    oy,
                    rdx,
                    rdy,
                    inv_dx,
                    inv_dy,
                    init_wall_d,
                    &self.arena.solid_walls,
                    &self.arena.breakable_props,
                    &self.prop_broken,
                    origin_in_polygon,
                );
                let haz_d = grid.raycast_hazard(ox, oy, rdx, rdy, inv_dx, inv_dy, diag);

                let off = 146 + k * 2;
                obs[off] = (wall_d * inv_diag).clamp(0.0, 1.0);
                obs[off + 1] = (haz_d * inv_diag).clamp(0.0, 1.0);
            }
            obs[178] = zone_norm;
        }
    }

    /// Obs v2: only what a human sees on screen (no cooldowns, timers, power-ups or clock).
    /// Layout documented in training/README.md; Python mirror in training/bridge_obs.py.
    pub fn write_observations_v2(&self, out: &mut [f32], rays: u8) {
        debug_assert!(out.len() >= NUM_PLAYERS * OBS_DIM_V2);
        let bounds = &self.arena.bounds;
        let arena_w = bounds.width();
        let arena_h = bounds.height();
        let cx = bounds.center_x();
        let cy = bounds.center_y();
        let diag = bounds.diag();
        let inv_half_w = 2.0 / arena_w;
        let inv_half_h = 2.0 / arena_h;
        let inv_arena_w = 1.0 / arena_w;
        let inv_arena_h = 1.0 / arena_h;
        let inv_diag = 1.0 / diag;
        let inv_p_vel = 1.0 / self.constants.dash.speed.max(1.0);
        let inv_b_vel = 1.0 / self.constants.boomerang.max_charge_throw_speed.max(1.0);
        let inv_charge_max = 1.0 / self.constants.boomerang.max_charge_time_s.max(1e-4);
        let lb = &self.live_bounds;
        let n_alive = self.players.iter().filter(|p| p.alive).count() as f32;
        let grid = &self.arena.grid;
        let flag = |b: bool| if b { 1.0f32 } else { 0.0 };

        // Shared per-player "visible state" block: (cos, sin, has_boom, is_charging, charge,
        // dashing, slashing, stunned, falling, out_of_bounds)
        let visible = |p: &crate::state::Player, o: &mut [f32]| {
            o[0] = p.facing.cos();
            o[1] = p.facing.sin();
            o[2] = flag(p.boomerangs_held > 0);
            o[3] = flag(p.is_aiming);
            o[4] = (p.charge_timer * inv_charge_max).clamp(0.0, 1.0);
            o[5] = flag(p.dashing);
            o[6] = flag(p.slashing || p.is_lunging);
            o[7] = flag(p.stun_timer > 0.0);
            o[8] = flag(p.is_falling);
            o[9] = flag(p.oob_timer > 0.0);
        };

        for agent_idx in 0..NUM_PLAYERS {
            let base = agent_idx * OBS_DIM_V2;
            let obs = &mut out[base..base + OBS_DIM_V2];
            obs.fill(0.0);
            let me = &self.players[agent_idx];
            if agent_idx >= self.active_players || (!me.alive && !me.tick_died) {
                continue;
            }

            // Self [0:14]: x, y, vx, vy, cos, sin, has_boom, is_charging, charge, dashing,
            // slashing, stunned, falling, id
            obs[0] = ((me.x - cx) * inv_half_w).clamp(-1.5, 1.5);
            obs[1] = ((me.y - cy) * inv_half_h).clamp(-1.5, 1.5);
            obs[2] = (me.vx * inv_p_vel).clamp(-2.0, 2.0);
            obs[3] = (me.vy * inv_p_vel).clamp(-2.0, 2.0);
            visible(me, &mut obs[4..14]);
            obs[14] = me.id as f32;

            // Opponents [14:89]: 5 x 15, alive nearest-first then empty (id = -1)
            let mut others: [(u8, f32, usize); NUM_PLAYERS - 1] = [(1, 0.0, 0); NUM_PLAYERS - 1];
            let mut oi = 0;
            for j in 0..NUM_PLAYERS {
                if j == agent_idx {
                    continue;
                }
                let o = &self.players[j];
                others[oi] = if o.alive {
                    let dx = o.x - me.x;
                    let dy = o.y - me.y;
                    (0, dx * dx + dy * dy, j)
                } else {
                    (1, 0.0, j)
                };
                oi += 1;
            }
            others.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.total_cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            for (slot, &(dead_rank, _, j)) in others.iter().enumerate() {
                let off = V2_OPP_OFF + slot * V2_OPP_FIELDS;
                if dead_rank != 0 {
                    obs[off + 15] = -1.0;
                    continue;
                }
                let o = &self.players[j];
                obs[off] = ((o.x - me.x) * inv_arena_w).clamp(-2.0, 2.0);
                obs[off + 1] = ((o.y - me.y) * inv_arena_h).clamp(-2.0, 2.0);
                obs[off + 2] = (o.vx * inv_p_vel).clamp(-2.0, 2.0);
                obs[off + 3] = (o.vy * inv_p_vel).clamp(-2.0, 2.0);
                obs[off + 4] = 1.0;
                visible(o, &mut obs[off + 5..off + 15]);
                obs[off + 15] = o.id as f32;
            }

            // Discs [89:233]: 12 x 12 nearest-first:
            // dx, dy, vx, vy, ax, ay, present, is_mine, owner_id, returning, dropped, id_tag
            let mut active: [(f32, u32, usize); MAX_BOOMERANGS] = [(0.0, 0, 0); MAX_BOOMERANGS];
            let mut n = 0usize;
            for (bi, b) in self.boomerangs.iter().enumerate() {
                if !b.active {
                    continue;
                }
                let dx = b.x - me.x;
                let dy = b.y - me.y;
                active[n] = (dx * dx + dy * dy, b.id, bi);
                n += 1;
            }
            active[..n].sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for slot in 0..MAX_BOOMERANGS {
                let off = V2_DISC_OFF + slot * V2_DISC_FIELDS;
                if slot >= n {
                    obs[off + 8] = -1.0;
                    continue;
                }
                let bi = active[slot].2;
                let b = &self.boomerangs[bi];
                let (pid, pvx, pvy, pact) = self.boom_prev[bi];
                let (ax, ay) = if pact && pid == b.id { (b.vx - pvx, b.vy - pvy) } else { (0.0, 0.0) };
                obs[off] = ((b.x - me.x) * inv_arena_w).clamp(-2.0, 2.0);
                obs[off + 1] = ((b.y - me.y) * inv_arena_h).clamp(-2.0, 2.0);
                obs[off + 2] = (b.vx * inv_b_vel).clamp(-2.0, 2.0);
                obs[off + 3] = (b.vy * inv_b_vel).clamp(-2.0, 2.0);
                obs[off + 4] = (ax * inv_b_vel).clamp(-2.0, 2.0);
                obs[off + 5] = (ay * inv_b_vel).clamp(-2.0, 2.0);
                obs[off + 6] = 1.0;
                obs[off + 7] = flag(b.owner_id == me.id);
                obs[off + 8] = b.owner_id as f32;
                obs[off + 9] = flag(b.state == BoomerangState::Returning);
                obs[off + 10] = flag(b.state == BoomerangState::Dropped);
                obs[off + 11] = (b.id % 256) as f32 / 256.0;
            }

            // Rays [233:265]
            let ox = me.x;
            let oy = me.y;
            let origin_in_polygon = rays >> agent_idx & 1 == 1
                && grid.origin_in_polygon(ox, oy, &self.arena.solid_walls, &self.arena.breakable_props, &self.prop_broken);
            for k in 0..if rays >> agent_idx & 1 == 1 { RAY_COUNT } else { 0 } {
                let (rdx, rdy, inv_dx, inv_dy) = RAY_DIRS_INV[k];
                let init_wall_d = ray_bounds_dist_inv(ox, oy, rdx, rdy, inv_dx, inv_dy, diag, bounds);
                let wall_d = grid.raycast_wall_and_props_from(
                    ox,
                    oy,
                    rdx,
                    rdy,
                    inv_dx,
                    inv_dy,
                    init_wall_d,
                    &self.arena.solid_walls,
                    &self.arena.breakable_props,
                    &self.prop_broken,
                    origin_in_polygon,
                );
                let haz_d = grid.raycast_hazard(ox, oy, rdx, rdy, inv_dx, inv_dy, diag);
                obs[V2_RAY_OFF + k * 2] = (wall_d * inv_diag).clamp(0.0, 1.0);
                obs[V2_RAY_OFF + k * 2 + 1] = (haz_d * inv_diag).clamp(0.0, 1.0);
            }

            // World [265:269]: zone_radius_norm, zone_center x, y (same norm as self pos), players alive
            // Live (sudden-death) bounds rectangle, normalized like self position; shrinking flag.
            obs[V2_WORLD_OFF] = ((lb.min_x - cx) * inv_half_w).clamp(-1.5, 1.5);
            obs[V2_WORLD_OFF + 1] = ((lb.min_y - cy) * inv_half_h).clamp(-1.5, 1.5);
            obs[V2_WORLD_OFF + 2] = ((lb.max_x - cx) * inv_half_w).clamp(-1.5, 1.5);
            obs[V2_WORLD_OFF + 3] = ((lb.max_y - cy) * inv_half_h).clamp(-1.5, 1.5);
            obs[V2_WORLD_OFF + 4] = flag(self.sd_shrinking);
            obs[V2_WORLD_OFF + 5] = n_alive;
        }
    }

    pub fn player_overlaps_solid_wall(&self, idx: usize) -> bool {
        if idx >= NUM_PLAYERS {
            return false;
        }
        // Box2D contacts rest up to 3 * linearSlop (0.015 wu) inside the polygon skin: the TOI cast
        // stops there (toi_cast_shape) and CheckForSquishing only pushes out past R. Count only
        // penetration deeper than that as overlap.
        let r = self.constants.movement.player_radius - 0.015 / self.world_scale();
        self.overlaps_any_solid_wall(self.players[idx].x, self.players[idx].y, r)
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        let lb = &self.live_bounds;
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
            let outside = p.x <= lb.min_x
                || p.x >= lb.max_x
                || p.y <= lb.min_y
                || p.y >= lb.max_y;
            if p.alive && outside && p.oob_timer > p.oob_duration + self.dt {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Arena, ArenaDef, Bounds, GameConstants};

    fn load_test_constants() -> GameConstants {
        let json = include_str!("../../data/game_constants.json");
        serde_json::from_str(json).expect("parse game_constants.json")
    }

    fn make_arena(
        solid_walls: &str,
        floor_shapes: &str,
        wet_floor_shapes: &str,
        lethal_hazards: &str,
    ) -> Arena {
        let json = format!(
            r#"{{
                "id": "unit_test",
                "name": "Unit Test",
                "source_scene": "UnitTest",
                "bounds": {{"min_x": -20.0, "max_x": 20.0, "min_y": -20.0, "max_y": 20.0}},
                "solid_walls": {solid_walls},
                "breakable_props": [],
                "lethal_hazards": {lethal_hazards},
                "floor_shapes": {floor_shapes},
                "wet_floor_shapes": {wet_floor_shapes},
                "player_spawns": [
                    {{"x": 0.0, "y": 0.0}},
                    {{"x": 4.0, "y": 0.0}},
                    {{"x": 0.0, "y": 4.0}},
                    {{"x": -4.0, "y": 0.0}},
                    {{"x": 0.0, "y": -4.0}},
                    {{"x": 4.0, "y": 4.0}}
                ],
                "powerup_spawns": [{{"x": 8.0, "y": 8.0}}]
            }}"#
        );
        let def: ArenaDef = serde_json::from_str(&json).expect("parse test arena");
        Arena::from_def(def)
    }

    fn make_world(arena: Arena, active_players: usize) -> SimWorld {
        let mut w = SimWorld::new(load_test_constants(), arena, 42, active_players);
        w.merged_dash_slash = false; // Rust unit suite verifies exact 3-button Unity C# parity
        for p in &mut w.players {
            p.edge_assist = 0.0;
        }
        w
    }

    fn place_player(w: &mut SimWorld, idx: usize, x: f32, y: f32, facing: f32) {
        let fx = facing.cos();
        let fy = facing.sin();
        let p = &mut w.players[idx];
        p.x = x;
        p.y = y;
        p.vx = 0.0;
        p.vy = 0.0;
        p.vs_x = 0.0;
        p.vs_y = 0.0;
        p.facing = facing;
        p.last_input_x = fx;
        p.last_input_y = fy;
        p.last_rot_x = fx;
        p.last_rot_y = fy;
        p.alive = true;
    }

    #[test]
    fn concave_polygons_split_into_convex_pieces() {
        let area = |p: &[(f32, f32)]| {
            (0..p.len()).map(|i| p[i].0 * p[(i + 1) % p.len()].1 - p[(i + 1) % p.len()].0 * p[i].1).sum::<f32>().abs() / 2.0
        };
        let star: Vec<(f32, f32)> = (0..20)
            .map(|i| {
                let (a, r) = (i as f32 * std::f32::consts::PI / 10.0, if i % 2 == 0 { 5.0 } else { 2.0 });
                (r * a.cos(), r * a.sin())
            })
            .collect();
        for poly in [star.clone(), star.into_iter().rev().collect()] {
            let pieces = crate::geom::convex_pieces(&poly);
            assert!(pieces.len() > 1 && pieces.iter().all(|p| p.len() <= 8 && crate::geom::convex_pieces(p).len() == 1));
            assert!((pieces.iter().map(|p| area(p)).sum::<f32>() - area(&poly)).abs() < 1e-3);
        }
        assert_eq!(crate::geom::convex_pieces(&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]).len(), 1);
    }

    #[test]
    fn test_circle_cast_primitives_and_queries_start_in_colliders() {
        let bounds = Bounds {
            min_x: -20.0,
            max_x: 20.0,
            min_y: -20.0,
            max_y: 20.0,
        };
        let obb = Shape::from_def(
            &serde_json::from_str(
                r#"{"type": "obb", "cx": 5.0, "cy": 0.0, "half_w": 1.0, "half_h": 2.0, "angle_rad": 0.0}"#,
            )
            .unwrap(),
            &bounds,
        );
        let circle = Shape::from_def(
            &serde_json::from_str(r#"{"type": "circle", "cx": 5.0, "cy": 0.0, "radius": 1.0}"#)
                .unwrap(),
            &bounds,
        );
        let poly = Shape::from_def(
            &serde_json::from_str(
                r#"{"type": "polygon", "vertices": [{"x": 4.0, "y": -2.0}, {"x": 6.0, "y": -2.0}, {"x": 6.0, "y": 2.0}, {"x": 4.0, "y": 2.0}]}"#,
            )
            .unwrap(),
            &bounds,
        );

        // Sweeping r=0.5 from x=0 toward face at x=4 hits at dist = 3.5 with normal (-1, 0)
        for shape in [&obb, &circle, &poly] {
            let h = toi_cast_shape(0.0, 0.0, 0.5, 1.0, 0.0, 10.0, shape, 1.0).expect("expected circle cast hit");
            assert!((h.dist - 3.5).abs() < 0.0155, "dist={}", h.dist); // Box2D stops up to 0.015 inside the radius
            assert!((h.normal_x + 1.0).abs() < 1e-4 && h.normal_y.abs() < 1e-4);
        }

        // A flush start (x=3.5, r=0.5 at the face x=4.0) hits almost at once
        let flush = toi_cast_shape(3.5, 0.0, 0.5, 1.0, 0.0, 1.0, &obb, 1.0).expect("flush wall hit");
        assert!(flush.dist < 0.0155);

        // Starting inside the wall is ignored (queriesStartInColliders is off)
        assert!(toi_cast_shape(4.5, 0.0, 0.5, 1.0, 0.0, 1.0, &obb, 1.0).is_none());
    }

    #[test]
    fn test_check_for_squishing_depenetration_and_corner_slide() {
        let arena = make_arena(
            r#"[
                {"type": "obb", "cx": 0.0, "cy": 2.0, "half_w": 6.0, "half_h": 1.0, "angle_rad": 0.0},
                {"type": "obb", "cx": 2.0, "cy": 0.0, "half_w": 1.0, "half_h": 6.0, "angle_rad": 0.0}
            ]"#,
            "[]",
            "[]",
            "[]",
        );
        let mut w = make_world(arena, 1);
        // Embed player into both top wall (face y=1.0) and right wall (face x=1.0), r=0.5 -> valid center <= (0.5, 0.5)
        place_player(&mut w, 0, 0.72, 0.75, 0.0);
        let actions = [[0.0; 5]; NUM_PLAYERS];
        w.step(&actions);
        let p = &w.players[0];
        assert!(
            p.x <= 0.5 + 1e-3 && p.y <= 0.5 + 1e-3,
            "expected depenetrated out of corner, got ({}, {})",
            p.x,
            p.y
        );
    }

    #[test]
    fn test_13_tick_dash_caffeinated_dtw_and_slash_cancel() {
        let d = 1.7556_f32;
        // 1. Normal dash: exact dt=0.016666 -> 13 active ticks, ~9.45 wu invuln travel, ~11.06 wu total
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        assert!((w.dt - 0.016666_f32).abs() < 1e-9);
        place_player(&mut w, 0, 0.0, 0.0, 0.0);
        let mut active_dash_ticks = 0;
        let mut invuln_x_wu = 0.0_f32;
        for t in 0..45 {
            let mut actions = [[0.0; 5]; NUM_PLAYERS];
            actions[0] = [1.0, 0.0, 0.0, if t == 0 { 1.0 } else { 0.0 }, 0.0];
            w.step(&actions);
            if w.players[0].dashing {
                active_dash_ticks += 1;
                invuln_x_wu = w.players[0].x * d;
            }
        }
        assert_eq!(active_dash_ticks, 13, "expected 13 active dash ticks at dt=0.016666");
        assert!(
            (invuln_x_wu - 9.4546).abs() < 0.05,
            "expected ~9.45 wu dash invuln distance, got {invuln_x_wu}"
        );

        // 2. Caffeinated dash: 1.25x dash force, starts at 0.2*dur, 0.6*cd, and slash CD stays 0.66s (dead-code fix)
        let mut wc = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        wc.players[0].grant_powerup(PowerUpKind::Caffeinated, 3, 2);
        place_player(&mut wc, 0, 0.0, 0.0, 0.0);
        let mut act = [[0.0; 5]; NUM_PLAYERS];
        act[0] = [1.0, 0.0, 0.0, 1.0, 0.0];
        wc.step(&act);
        assert!((wc.players[0].dash_force * d - 660.0 * 1.25).abs() < 1e-2);
        assert!(wc.players[0].dash_cd < 0.35);

        let mut ws = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        ws.players[0].grant_powerup(PowerUpKind::Caffeinated, 3, 2);
        place_player(&mut ws, 0, 0.0, 0.0, 0.0);
        let mut sact = [[0.0; 5]; NUM_PLAYERS];
        sact[0] = [1.0, 0.0, 0.0, 0.0, 1.0];
        ws.step(&sact);
        assert!(
            (ws.players[0].slash_cd - (0.66 - ws.dt)).abs() < 1e-4,
            "caffeinated slash CD must be 0.66s minus 1 Update frame (Player.cs:2115 dead code), got {}",
            ws.players[0].slash_cd
        );

        // 3. Dash-Slash cancel immediately clears dashing (no lingering invulnerability)
        let mut wds = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        place_player(&mut wds, 0, 0.0, 0.0, 0.0);
        let mut a1 = [[0.0; 5]; NUM_PLAYERS];
        a1[0] = [1.0, 0.0, 0.0, 1.0, 0.0];
        wds.step(&a1);
        assert!(wds.players[0].dashing);
        let mut a2 = [[0.0; 5]; NUM_PLAYERS];
        a2[0] = [0.0, 1.0, 0.0, 0.0, 1.0];
        wds.step(&a2);
        assert!(!wds.players[0].dashing, "dash-slash cancel must clear dashing immediately");
        assert!(wds.players[0].slashing);

        // 4. DashThroughWalls: phases through interior wall AND bounces off OOB perimeter via ReverseDash
        let arena_dtw = make_arena(
            r#"[
                {"type": "obb", "cx": 2.0, "cy": 0.0, "half_w": 0.5, "half_h": 4.0, "angle_rad": 0.0, "is_oob": false},
                {"type": "obb", "cx": 5.5, "cy": 0.0, "half_w": 0.5, "half_h": 6.0, "angle_rad": 0.0, "is_oob": true}
            ]"#,
            "[]",
            "[]",
            "[]",
        );
        let mut wd = make_world(arena_dtw, 1);
        wd.players[0].grant_powerup(PowerUpKind::DashThroughWalls, 3, 2);
        place_player(&mut wd, 0, 0.0, 0.0, 0.0);
        let mut reversed = false;
        let mut passed_interior = false;
        for t in 0..25 {
            let mut a = [[0.0; 5]; NUM_PLAYERS];
            a[0] = [1.0, 0.0, 0.0, if t == 0 { 1.0 } else { 0.0 }, 0.0];
            wd.step(&a);
            if wd.players[0].x > 2.6 {
                passed_interior = true;
            }
            if wd.players[0].dash_dir_x < -0.5 {
                reversed = true;
            }
        }
        assert!(passed_interior, "DashThroughWalls must pass through interior wall");
        assert!(reversed, "DashThroughWalls must ReverseDash on OOB perimeter wall");
    }

    #[test]
    fn test_dash_is_unsafe_wall_slide_and_stop_dash_dashing_timing() {
        // Floor only on y >= 0.0 (y < 0.0 is water/hazard); small vertical wall at x=1.2, y=3.0.
        // Player at (0.0, 3.0) dashing diagonally (0.5, -0.866) clips the wall and slides onto y < 0.
        let arena = make_arena(
            r#"[{"type": "obb", "cx": 1.2, "cy": 3.0, "half_w": 0.3, "half_h": 0.6, "angle_rad": 0.0}]"#,
            r#"[{"type": "obb", "cx": 0.0, "cy": 10.0, "half_w": 20.0, "half_h": 10.0, "angle_rad": 0.0}]"#,
            "[]",
            "[]",
        );
        let mut w = make_world(arena, 2);
        place_player(&mut w, 0, 0.0, 3.0, -1.0);
        place_player(&mut w, 1, -10.0, 10.0, 0.0);
        assert!(
            w.dash_is_unsafe(0.0, 3.0, 0.0, -7.0, 0.5, -0.866),
            "dash_is_unsafe must project along wall onto hazard (matching Actor.IsDashSafeFromPosition)"
        );
        // Step a dash from (0.0, 3.5) straight toward the y=0 hazard edge so StopDashOnHazards triggers.
        place_player(&mut w, 0, 0.0, 3.5, -std::f32::consts::FRAC_PI_2);
        let mut a = [[0.0; 5]; NUM_PLAYERS];
        a[0] = [0.0, -1.0, 0.0, 1.0, 0.0];
        w.step(&a);
        assert!(w.players[0].stop_dash_on_hazards);
        a[0] = [0.0; 5];
        let mut saw_stop_tick = false;
        for _ in 0..12 {
            let prev_dt = w.players[0].dash_timer;
            w.step(&a);
            if prev_dt < 0.18 && w.players[0].dash_timer >= 0.199 {
                saw_stop_tick = true;
                // Actor.StopDash leaves IsDashing=true through the end of the StopDashOnHazards tick...
                assert!(
                    w.players[0].dashing,
                    "StopDashOnHazards must keep dashing=true until next tick's CalculateDash"
                );
                assert!(w.players[0].vy > 0.0, "StopDashOnHazards must reverse velocity");
                // ...and next tick's CalculateDash clears dashing=false.
                w.step(&a);
                assert!(!w.players[0].dashing, "next tick's CalculateDash must clear dashing");
                break;
            }
        }
        assert!(saw_stop_tick, "expected StopDashOnHazards to trigger before hazard");
    }

    /// Actor.Dash reads Actor.inputMove, which Player.FixedUpdate sets: a stick turned in the same frame as the
    /// press comes too late (121 of 121 dashes of bridge-driven bots, up to 177 degrees off the new stick).
    #[test]
    fn test_dash_goes_by_the_previous_steps_stick() {
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        place_player(&mut w, 0, 0.0, 0.0, 0.0);
        let mut a = [[0.0; 5]; NUM_PLAYERS];
        a[0] = [1.0, 0.0, 0.0, 0.0, 0.0];
        w.step(&a);
        a[0] = [0.0, 1.0, 0.0, 1.0, 0.0];
        w.step(&a);
        let p = &w.players[0];
        assert!(p.dashing && p.dash_dir_x > 0.999 && p.dash_dir_y.abs() < 1e-3, "{} {}", p.dash_dir_x, p.dash_dir_y);
    }

    #[test]
    fn test_aim_windup_and_aim_move_lag() {
        // 1. First 5 ticks (< 0.10s) keep is_aiming=false and move at full speed; the 6th plants feet
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        place_player(&mut w, 0, 0.0, 0.0, 0.0);
        for t in 0..10 {
            let mut a = [[0.0; 5]; NUM_PLAYERS];
            a[0] = [1.0, 0.0, 1.0, 0.0, 0.0];
            w.step(&a);
            if t < 5 {
                // the hold timer runs on 1/60 s frames: 821 of 1,151 recorded aims start on the 6th held tick
                assert!(!w.players[0].is_aiming, "tick {t}: must not be aiming before 0.10s");
                assert!(w.players[0].vx > 0.5, "tick {t}: must still accelerate during aim windup");
            } else {
                assert!(w.players[0].is_aiming, "tick {t}: must be aiming at >= 0.10s");
            }
        }
        // Release while moving -> sets aim_move_lag (then decremented once inside GetMoveSpeed)
        let mut rel = [[0.0; 5]; NUM_PLAYERS];
        rel[0] = [1.0, 0.0, 0.0, 0.0, 0.0];
        w.step(&rel);
        assert!(
            w.players[0].aim_move_lag > 0.9 && w.players[0].aim_move_lag < 1.0,
            "aim_move_lag={}",
            w.players[0].aim_move_lag
        );
        // Releasing stick immediately zeroes aim_move_lag
        let zero = [[0.0; 5]; NUM_PLAYERS];
        w.step(&zero);
        assert_eq!(w.players[0].aim_move_lag, 0.0, "stick release must immediately clear aim_move_lag");

        // 2. Tap throw (< 0.10s) must never set aim_move_lag
        let mut wt = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        place_player(&mut wt, 0, 0.0, 0.0, 0.0);
        let mut hold = [[0.0; 5]; NUM_PLAYERS];
        hold[0] = [1.0, 0.0, 1.0, 0.0, 0.0];
        wt.step(&hold);
        wt.step(&hold);
        wt.step(&rel);
        assert_eq!(wt.players[0].aim_move_lag, 0.0, "tap throw must have zero aim_move_lag");
    }

    #[test]
    fn test_start_pushback_and_player_player_dash_slam() {
        // 1. Dash-slam: dasher hits stationary target -> victim stunned 0.4s and pushed far; dasher truncated & v=0
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        place_player(&mut w, 0, -1.6, 0.0, 0.0);
        place_player(&mut w, 1, 0.0, 0.0, std::f32::consts::PI);
        let mut slammed = false;
        for t in 0..25 {
            let mut a = [[0.0; 5]; NUM_PLAYERS];
            a[0] = [1.0, 0.0, 0.0, if t == 0 { 1.0 } else { 0.0 }, 0.0];
            w.step(&a);
            if w.players[1].stun_timer > 0.3 {
                slammed = true;
            }
        }
        assert!(slammed, "expected dash-slam to stun victim for ~0.4s");
        assert!(
            w.players[1].x > 4.0,
            "expected large dash-slam displacement (>4 pd), got {}",
            w.players[1].x
        );

        // 2. Dash vs Dash: both stunned ~0.66s
        let mut wd = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        place_player(&mut wd, 0, -1.5, 0.0, 0.0);
        place_player(&mut wd, 1, 1.5, 0.0, std::f32::consts::PI);
        let mut both_stunned = false;
        for t in 0..10 {
            let mut a = [[0.0; 5]; NUM_PLAYERS];
            a[0] = [1.0, 0.0, 0.0, if t == 0 { 1.0 } else { 0.0 }, 0.0];
            a[1] = [-1.0, 0.0, 0.0, if t == 0 { 1.0 } else { 0.0 }, 0.0];
            wd.step(&a);
            if wd.players[0].stun_timer > 0.55 && wd.players[1].stun_timer > 0.55 {
                both_stunned = true;
                break;
            }
        }
        assert!(both_stunned, "dash-vs-dash must stun both players for 0.66s");
    }

    #[test]
    fn test_push_into_water_credits_pusher() {
        // Actor.cs:1171-1174 + Player.Die: a body bump credits the bumper for 2.5 s, so a dash-slam
        // into water is the dasher's kill; walking in alone credits nobody.
        let arena = make_arena(
            "[]",
            r#"[{"type": "obb", "cx": -7.5, "cy": 0.0, "half_w": 7.5, "half_h": 15.0, "angle_rad": 0.0}]"#,
            "[]",
            r#"[{"kind": "water", "shape": {"type": "obb", "cx": 7.5, "cy": 0.0, "half_w": 7.5, "half_h": 15.0, "angle_rad": 0.0}, "kills_player": true, "blocks_boomerang": false}]"#,
        );
        let mut w = make_world(arena.clone(), 2);
        place_player(&mut w, 0, -3.4, 0.0, 0.0);
        place_player(&mut w, 1, -1.8, 0.0, std::f32::consts::PI);
        let mut credited = false;
        let mut kill: Option<SimEvent> = None;
        for t in 0..120 {
            let mut a = [[0.0; 5]; NUM_PLAYERS];
            a[0] = [1.0, 0.0, 0.0, if t == 0 { 1.0 } else { 0.0 }, 0.0];
            if t > 3 {
                a[0] = [-1.0, 0.0, 0.0, 0.0, 0.0]; // dasher backs off, stays dry
            }
            w.step(&a);
            if w.players[1].killer == 0 {
                credited = true;
            }
            if let Some(e) = w.events.iter().find(|e| e.event_type == "kill") {
                kill = Some(e.clone());
                break;
            }
        }
        assert!(credited, "bump must credit player 0 on player 1");
        let k = kill.expect("victim must fall into the water");
        assert_eq!(k.victim_id, Some(1));
        assert_eq!(k.killer_id, Some(0), "push into water is the pusher's kill");
        assert_eq!(w.players[0].kills, 1);

        // credit expires 2.5 s after the bump (Player.RunKillerTimer resets it to self)
        let mut we = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        place_player(&mut we, 0, -1.6, 0.0, 0.0);
        place_player(&mut we, 1, 0.0, 0.0, std::f32::consts::PI);
        let mut bumped_at = None;
        for t in 0..300 {
            let mut a = [[0.0; 5]; NUM_PLAYERS];
            a[0] = [1.0, 0.0, 0.0, if t == 0 { 1.0 } else { 0.0 }, 0.0];
            if t > 3 {
                a[0] = [-1.0, 0.0, 0.0, 0.0, 0.0];
            }
            we.step(&a);
            if bumped_at.is_none() && we.players[1].killer == 0 {
                bumped_at = Some(t);
            }
            if bumped_at.is_some() && we.players[1].killer == 1 {
                let held = t - bumped_at.unwrap();
                assert!((149..=152).contains(&held), "credit held {held} ticks, expected ~150 (2.5 s)");
                return;
            }
        }
        panic!("credit never expired");
    }

    #[test]
    fn test_wet_floor_slide_and_recovery() {
        let arena = make_arena(
            "[]",
            "[]",
            r#"[{"type": "obb", "cx": 0.0, "cy": 0.0, "half_w": 1.0, "half_h": 4.0, "angle_rad": 0.0}]"#,
            "[]",
        );
        let mut w = make_world(arena, 1);
        place_player(&mut w, 0, 0.0, 0.0, 0.0);
        let mut a = [[0.0; 5]; NUM_PLAYERS];
        a[0] = [1.0, 0.0, 0.0, 0.0, 0.0];
        w.step(&a);
        assert!(w.players[0].is_on_wet_floor);
        assert!((w.players[0].slide_factor - 0.25).abs() < 1e-5);
        assert!((w.players[0].drag - 1.0).abs() < 1e-5);

        // Move off wet floor and verify lerp recovery back to dry (slide_factor=1.0, drag=11.0)
        w.players[0].x = 5.0;
        w.step(&a);
        assert!(!w.players[0].is_on_wet_floor);
        assert!(w.players[0].slide_factor > 0.25 && w.players[0].slide_factor < 1.0);
        for _ in 0..30 {
            w.step(&a);
        }
        assert!((w.players[0].slide_factor - 1.0).abs() < 1e-5);
        assert!((w.players[0].drag - 11.0).abs() < 1e-5);
    }

    #[test]
    fn test_9pt_hazard_fall_save_death_and_edge_assist() {
        // Floor x in [-15, 0], water x > 0
        let arena = make_arena(
            "[]",
            r#"[{"type": "obb", "cx": -7.5, "cy": 0.0, "half_w": 7.5, "half_h": 15.0, "angle_rad": 0.0}]"#,
            "[]",
            r#"[{"kind": "water", "shape": {"type": "obb", "cx": 7.5, "cy": 0.0, "half_w": 7.5, "half_h": 15.0, "angle_rad": 0.0}, "kills_player": true, "blocks_boomerang": false}]"#,
        );
        // 1. Walking into water triggers is_falling, then dies after ~0.66s (40 ticks)
        let mut w = make_world(arena.clone(), 1);
        place_player(&mut w, 0, -0.5, 0.0, 0.0);
        let mut fell_tick = None;
        let mut died_tick = None;
        for t in 1..=80 {
            let mut a = [[0.0; 5]; NUM_PLAYERS];
            a[0] = [1.0, 0.0, 0.0, 0.0, 0.0];
            w.step(&a);
            if w.players[0].is_falling && fell_tick.is_none() {
                fell_tick = Some(t);
            }
            if !w.players[0].alive && died_tick.is_none() {
                died_tick = Some(t);
                break;
            }
        }
        let ft = fell_tick.expect("player must enter falling state over water");
        let dt_ticks = died_tick.expect("player must die after water fallDuration (0.66s)") - ft;
        assert!(
            (39..=42).contains(&dt_ticks),
            "expected ~40 ticks (0.66s) fall duration, got {dt_ticks}"
        );

        // 2. Dash save within 0.33s affordance rescues falling player back onto floor
        let mut ws = make_world(arena.clone(), 1);
        place_player(&mut ws, 0, 1.0, 0.0, 0.0);
        let zero = [[0.0; 5]; NUM_PLAYERS];
        ws.step(&zero);
        assert!(ws.players[0].is_falling);
        let mut back = [[0.0; 5]; NUM_PLAYERS];
        back[0] = [-1.0, 0.0, 0.0, 0.0, 0.0];
        ws.step(&back); // the dash goes by the stick of the step before it
        let mut dash_back = [[0.0; 5]; NUM_PLAYERS];
        dash_back[0] = [-1.0, 0.0, 0.0, 1.0, 0.0];
        ws.step(&dash_back);
        assert!(!ws.players[0].is_falling, "dash within 0.33s affordance must save fall");
        assert!(ws.players[0].dashing);
        for _ in 0..15 {
            ws.step(&zero);
        }
        assert!(ws.players[0].alive && ws.players[0].x < 0.0);

        // 3. Edge assist slows motion toward hazard when edge_assist = 0.5 vs 0.0
        let mut w_off = make_world(arena.clone(), 1);
        let mut w_on = make_world(arena, 1);
        w_off.players[0].edge_assist = 0.0;
        w_on.players[0].edge_assist = 0.5;
        place_player(&mut w_off, 0, -0.35, 0.0, 0.0);
        place_player(&mut w_on, 0, -0.35, 0.0, 0.0);
        let mut walk_r = [[0.0; 5]; NUM_PLAYERS];
        walk_r[0] = [1.0, 0.0, 0.0, 0.0, 0.0];
        for _ in 0..5 {
            w_off.step(&walk_r);
            w_on.step(&walk_r);
        }
        assert!(
            w_on.players[0].x < w_off.players[0].x - 0.05,
            "edge_assist=0.5 must resist walking into hazard: on={} off={}",
            w_on.players[0].x,
            w_off.players[0].x
        );
    }

    fn make_arena_with_props(solid_walls: &str, breakable_props: &str) -> Arena {
        let json = format!(
            r#"{{
                "id": "unit_test_props",
                "name": "Unit Test Props",
                "source_scene": "UnitTestProps",
                "bounds": {{"min_x": -20.0, "max_x": 20.0, "min_y": -20.0, "max_y": 20.0}},
                "solid_walls": {solid_walls},
                "breakable_props": {breakable_props},
                "lethal_hazards": [],
                "floor_shapes": [],
                "wet_floor_shapes": [],
                "player_spawns": [
                    {{"x": 0.0, "y": 0.0}},
                    {{"x": 4.0, "y": 0.0}},
                    {{"x": 0.0, "y": 4.0}},
                    {{"x": -4.0, "y": 0.0}},
                    {{"x": 0.0, "y": -4.0}},
                    {{"x": 4.0, "y": 4.0}}
                ],
                "powerup_spawns": [{{"x": 8.0, "y": 8.0}}]
            }}"#
        );
        let def: ArenaDef = serde_json::from_str(&json).expect("parse test arena with props");
        Arena::from_def(def)
    }

    #[test]
    fn test_double_start_throw_speed_limit_and_spawn_offset() {
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        w.homing_enabled = false;
        let d = w.world_scale();
        place_player(&mut w, 0, 0.0, 0.0, 0.0);

        // Hold throw for 62 ticks (aim_power = 1.0), then release
        let mut hold = [[0.0; 5]; NUM_PLAYERS];
        hold[0] = [1.0, 0.0, 1.0, 0.0, 0.0];
        for _ in 0..62 {
            w.step(&hold);
        }
        let px_pre = w.players[0].x;
        let zero = [[0.0; 5]; NUM_PLAYERS];
        w.step(&zero);

        let b = w.boomerangs[0];
        assert!(b.active);
        assert_eq!(b.state, BoomerangState::Throwing);
        // Double StartThrow squared speedLimit: 45 * 1.5^2 = 101.25 wu/s
        assert!(
            ((b.speed_limit * d) - 101.25).abs() < 1e-3,
            "expected full-charge speedLimit=101.25 wu/s, got {}",
            b.speed_limit * d
        );
        // Spawn offset 0.75 wu + 1 Disc.FixedUpdate() step on the release tick (Update -> FixedUpdate)
        assert!(
            (b.throw_timer - w.dt).abs() < 1e-4,
            "expected throw_timer=dt after first Disc.FixedUpdate, got {}",
            b.throw_timer
        );
        let expected_wu = 0.75 + (b.vx * d) * w.dt;
        assert!(
            ((b.x - px_pre) * d - expected_wu).abs() < 0.05,
            "expected spawn+1step offset ~{expected_wu:.3} wu, got {:.3}",
            (b.x - px_pre) * d
        );
    }

    #[test]
    fn test_flick_spin_sign_and_lateral_curve() {
        // CCW flick during charge -> Cross(newest, oldest).z < 0 -> negative spin_angle_deg -> curves +Y
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        w.homing_enabled = false;
        place_player(&mut w, 0, 0.0, 0.0, 0.0);
        for t in 0..14 {
            let ang = if t < 7 { 0.0 } else { (t - 6) as f32 * 0.14 };
            let mut a = [[0.0; 5]; NUM_PLAYERS];
            a[0] = [ang.cos(), ang.sin(), 1.0, 0.0, 0.0];
            w.step(&a);
        }
        let zero = [[0.0; 5]; NUM_PLAYERS];
        w.step(&zero);
        let b0 = w.boomerangs[0];
        assert!(b0.is_spinning, "CCW flick must trigger is_spinning");
        assert!(
            b0.spin_angle_deg < 0.0,
            "CCW flick must have negative spin_angle_deg, got {}",
            b0.spin_angle_deg
        );
        // Cross(throw_dir, spin_dir) should bend CCW (left of throw_dir) after several ticks
        let tdx = b0.throw_dir_x;
        let tdy = b0.throw_dir_y;
        let x0 = b0.x;
        let y0 = b0.y;
        for _ in 0..15 {
            w.step(&zero);
        }
        let b1 = w.boomerangs[0];
        let cross_z = tdx * (b1.y - y0) - tdy * (b1.x - x0);
        assert!(
            cross_z > 0.1,
            "CCW flick must curve left (+cross_z), got {cross_z}"
        );
    }

    #[test]
    fn test_return_ease_in_double_freeform_and_dropped_coasting() {
        // 1. Dropped disc coasts smoothly under drag=2.8 instead of zeroing immediately
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        place_player(&mut w, 0, -10.0, 0.0, 0.0);
        let d = w.world_scale();
        w.boomerangs[0] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 1,
            owner_id: 0,
            x: 0.0,
            y: 0.0,
            vx: 5.0 / d,
            vy: 0.0,
            vs_x: 5.0 / d,
            vs_y: 0.0,
            state: BoomerangState::Dropped,
            speed_limit: 45.0 / d,
            can_collide_with_owner: true,
            can_be_picked_up: true,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        let zero = [[0.0; 5]; NUM_PLAYERS];
        w.step(&zero);
        assert!(
            w.boomerangs[0].vx > 0.0 && (w.boomerangs[0].vx * d - 5.0 * (1.0 - 2.8 * w.dt)).abs() < 1e-3,
            "dropped disc must coast under drag=2.8, got {} wu/s",
            w.boomerangs[0].vx * d
        );

        // 2. Free state applies CalculateFreeform TWICE per tick (Disc + Projectile)
        let mut wf = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        place_player(&mut wf, 0, -10.0, 0.0, 0.0);
        wf.boomerangs[0] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 1,
            owner_id: 0,
            x: 0.0,
            y: 0.0,
            vx: 30.0 / d,
            vy: 0.0,
            vs_x: 30.0 / d,
            vs_y: 0.0,
            state: BoomerangState::Free,
            free_strength: 24.0 / d,
            speed_limit: 45.0 / d,
            can_collide_with_owner: true,
            can_be_picked_up: true,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        wf.step(&zero);
        let expected_fs = (24.0 / d) * (1.0 - 20.0 * wf.dt).powi(2);
        assert!(
            (wf.boomerangs[0].free_strength - expected_fs).abs() < 1e-4,
            "Free must decay free_strength twice per tick: got {}, expected {}",
            wf.boomerangs[0].free_strength,
            expected_fs
        );
    }

    /// A disc launched inside a wall is not pushed out by its first own step, only by the second.
    #[test]
    fn test_disc_launched_in_a_wall_comes_out_a_step_late() {
        let wall = r#"[{"type":"obb","cx":0.0,"cy":0.0,"half_w":2.0,"half_h":2.0,"angle_rad":0.0}]"#;
        let mut w = make_world(make_arena(wall, "[]", "[]", "[]"), 1);
        let d = w.world_scale();
        let x0 = 2.0 + 0.2 / d;
        w.boomerangs[0] = Boomerang { active: true, x: x0, y: 0.0, state: BoomerangState::Throwing, ..Boomerang::empty() };
        w.disc_init_squish(0);
        assert_eq!((w.boomerangs[0].x, w.boomerangs[0].vx), (x0, 0.0));
        w.check_disc_squish(0, 0);
        assert_eq!(w.boomerangs[0].x, x0);
        w.check_disc_squish(0, 0);
        assert!(((w.boomerangs[0].x - 2.0) * d - 0.7225).abs() < 1e-3, "{}", (w.boomerangs[0].x - 2.0) * d);
    }

    #[test]
    fn test_telekinetic_retrieve_deadtime_relift_and_wall_bounce() {
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        let d = w.world_scale();
        place_player(&mut w, 0, -5.0, 0.0, 0.0);
        w.players[0].boomerangs_held = 0;
        w.players[0].disarmed = true;
        w.boomerangs[0] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 1,
            owner_id: 0,
            x: 5.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            vs_x: 0.0,
            vs_y: 0.0,
            state: BoomerangState::Dropped,
            speed_limit: 45.0 / d,
            can_collide_with_owner: true,
            can_be_picked_up: true,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };

        let mut hold = [[0.0; 5]; NUM_PLAYERS];
        hold[0] = [0.0, 0.0, 1.0, 0.0, 0.0];
        let mut relift_tick = None;
        for t in 1..=60 {
            w.step(&hold);
            if t <= 13 {
                assert_eq!(w.boomerangs[0].vx, 0.0, "tick {t}: deadtime (<0.055) must apply zero pull");
            }
            if t == 14 {
                assert!(w.boomerangs[0].vx < 0.0, "tick 14 must start pulling toward owner");
            }
            if w.boomerangs[0].state == BoomerangState::Returning && relift_tick.is_none() {
                relift_tick = Some(t);
                break;
            }
        }
        let rt = relift_tick.expect("dropped disc must relift into Returning");
        assert!((47..=49).contains(&rt), "expected relift at tick ~48, got {rt}");
    }

    #[test]
    fn test_wall_bounce_dt_stall_interactive_and_destructable_prop() {
        // 1. Interactive wall applies double-0.8x (0.64x) + dt-scaled stall on bounce tick
        let wall = r#"[{"type": "obb", "cx": 4.0, "cy": 0.0, "half_w": 0.5, "half_h": 10.0, "angle_rad": 0.0, "is_interactive": true}]"#;
        let mut w = make_world(make_arena(wall, "[]", "[]", "[]"), 1);
        w.homing_enabled = false;
        let d = w.world_scale();
        place_player(&mut w, 0, -10.0, 0.0, 0.0);
        w.boomerangs[0] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 1,
            owner_id: 0,
            x: 2.8,
            y: 0.0,
            vx: 30.0 / d,
            vy: 0.0,
            vs_x: 30.0 / d,
            vs_y: 0.0,
            state: BoomerangState::Free,
            speed_limit: 45.0 / d,
            can_collide_with_owner: true,
            can_be_picked_up: true,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        let zero = [[0.0; 5]; NUM_PLAYERS];
        let mut bounced = false;
        for _ in 0..10 {
            let pre_vx = w.boomerangs[0].vx;
            w.step(&zero);
            if w.boomerangs[0].vx < 0.0 {
                // Speed ratio should be ~0.64 * (1 - 2.8*dt) (interactive double 0.8x!)
                let ratio = w.boomerangs[0].vx.abs() / pre_vx.abs();
                assert!(
                    (ratio - 0.64).abs() < 0.06,
                    "interactive wall bounce must retain ~0.64x speed, got {ratio}"
                );
                bounced = true;
                break;
            }
        }
        assert!(bounced, "disc must bounce off interactive wall");

        // 2. Destructable crate breaks at ANY speed while != Dropped AND still bounces the disc!
        let prop = r#"[{"id": "c1", "kind": "crate", "shape": {"type": "obb", "cx": 3.0, "cy": 0.0, "half_w": 0.5, "half_h": 0.5, "angle_rad": 0.0, "is_interactive": true}, "blocks_movement": true, "blocks_boomerang": true, "breaks_on": ["slash", "boomerang"]}]"#;
        let mut wp = make_world(make_arena_with_props("[]", prop), 1);
        place_player(&mut wp, 0, -10.0, 0.0, 0.0);
        wp.boomerangs[0] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 1,
            owner_id: 0,
            x: 1.9,
            y: 0.0,
            vx: 12.0 / d, // < 15 wu/s (InteractiveObstacle threshold), still > drop speed
            vy: 0.0,
            vs_x: 12.0 / d,
            vs_y: 0.0,
            state: BoomerangState::Free,
            speed_limit: 45.0 / d,
            can_collide_with_owner: true,
            can_be_picked_up: true,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        for _ in 0..10 {
            wp.step(&zero);
            if wp.prop_broken[0] {
                break;
            }
        }
        assert!(wp.prop_broken[0], "non-Dropped disc must break crate even at 12 wu/s (<15 wu/s)");
        assert!(wp.boomerangs[0].vx < 0.0, "breaking crate must STILL bounce the disc");
    }

    #[test]
    fn test_boomerang_vs_boomerang_clash_and_homing() {
        // 1. Two flying boomerangs starting outside Box2D clash radius (1.19875 wu) whose single-tick
        //    sweep enters <= 1.19875 wu clash, bounce apart, and set was_just_deflected.
        //    (x = +/-0.45 pd => dist = 1.580 wu > 1.19875 wu; 30 wu/s sweeps ~0.48 wu -> 1.10 wu <= 1.19875 wu)
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        w.homing_enabled = false;
        let d = w.world_scale();
        place_player(&mut w, 0, -10.0, 0.0, 0.0);
        place_player(&mut w, 1, 10.0, 0.0, std::f32::consts::PI);
        w.boomerangs[0] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 1,
            owner_id: 0,
            x: -0.45,
            y: 0.0,
            vx: 30.0 / d,
            vy: 0.0,
            vs_x: 30.0 / d,
            vs_y: 0.0,
            state: BoomerangState::Free,
            speed_limit: 45.0 / d,
            can_collide_with_owner: true,
            can_be_picked_up: true,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        w.boomerangs[1] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 2,
            owner_id: 1,
            x: 0.45,
            y: 0.0,
            vx: -30.0 / d,
            vy: 0.0,
            vs_x: -30.0 / d,
            vs_y: 0.0,
            state: BoomerangState::Free,
            speed_limit: 45.0 / d,
            can_collide_with_owner: true,
            can_be_picked_up: true,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        let zero = [[0.0; 5]; NUM_PLAYERS];
        let mut clashed = false;
        for _ in 0..10 {
            w.step(&zero);
            if w.boomerangs[0].was_just_deflected && w.boomerangs[1].was_just_deflected {
                clashed = true;
                break;
            }
        }
        assert!(clashed, "two opposing boomerangs must clash and set was_just_deflected");
        assert!(w.boomerangs[0].vx < 0.0 && w.boomerangs[1].vx > 0.0);

        // 1b. Two flying boomerangs starting already overlapped (< 1.19875 wu) pass through each
        //     other without clashing (Unity Physics2DSettings.m_QueriesStartInColliders = false).
        let mut wt = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        wt.homing_enabled = false;
        place_player(&mut wt, 0, -10.0, 0.0, 0.0);
        place_player(&mut wt, 1, 10.0, 0.0, std::f32::consts::PI);
        wt.boomerangs[0] = Boomerang {
            active: true,
            id: 1,
            owner_id: 0,
            x: -0.3,
            y: 0.0,
            vx: 30.0 / d,
            vy: 0.0,
            vs_x: 30.0 / d,
            vs_y: 0.0,
            state: BoomerangState::Free,
            speed_limit: 45.0 / d,
            can_collide_with_owner: true,
            can_be_picked_up: true,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        wt.boomerangs[1] = Boomerang {
            active: true,
            id: 2,
            owner_id: 1,
            x: 0.3,
            y: 0.0,
            vx: -30.0 / d,
            vy: 0.0,
            vs_x: -30.0 / d,
            vs_y: 0.0,
            state: BoomerangState::Free,
            speed_limit: 45.0 / d,
            can_collide_with_owner: true,
            can_be_picked_up: true,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        for _ in 0..5 {
            wt.step(&zero);
            assert!(
                !wt.boomerangs[0].was_just_deflected && !wt.boomerangs[1].was_just_deflected,
                "overlapping boomerangs must pass through each other (queriesStartInColliders=false)"
            );
        }

        // 2. ApplyHoming steers Throwing disc toward enemy slightly off-axis
        let mut wh = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        wh.homing_enabled = true;
        place_player(&mut wh, 0, -5.0, 0.0, 0.0);
        place_player(&mut wh, 1, 2.5, 0.8, std::f32::consts::PI);
        wh.boomerangs[0] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 1,
            owner_id: 0,
            x: 0.0,
            y: 0.0,
            vx: 35.0 / d,
            vy: 0.0,
            vs_x: 35.0 / d,
            vs_y: 0.0,
            throw_dir_x: 1.0,
            throw_dir_y: 0.0,
            throw_duration: 0.45,
            throw_strength: 190.0 / d,
            state: BoomerangState::Throwing,
            speed_limit: 45.0 / d,
            can_home: true,
            homing_radius: 7.0 / d,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        wh.step(&zero);
        assert!(wh.boomerangs[0].vy > 0.0, "ApplyHoming must curve disc toward +Y enemy");
    }

    #[test]
    fn test_melee_polygon_disarm_clash_and_parry() {
        let zero = [[0.0; 5]; NUM_PLAYERS];
        // 1. Unarmed DisarmCollider shoves target, drops disc, applies 0.8s stun, does NOT kill
        // (1-tick melee windup_s = 0.0166s: place at 1.25 pd so lunge closes on tick 1 and hits on tick 2)
        let mut wd = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        let d = wd.world_scale();
        place_player(&mut wd, 0, 0.0, 0.0, 0.0);
        place_player(&mut wd, 1, 1.25, 0.0, std::f32::consts::PI);
        wd.players[0].boomerangs_held = 0;
        wd.players[0].disarmed = true;
        wd.players[0].attacks_left = 0;
        wd.players[0].disarms_left = 1;
        let mut a = [[0.0; 5]; NUM_PLAYERS];
        a[0] = [1.0, 0.0, 0.0, 0.0, 1.0];
        wd.step(&a);
        wd.step(&zero);
        assert!(wd.players[1].alive, "unarmed disarm must be non-lethal");
        assert_eq!(wd.players[1].boomerangs_held, 0, "disarm must knock disc out of target's hand");
        assert!(
            wd.boomerangs[0].active
                && wd.boomerangs[0].state == BoomerangState::Free
                && wd.boomerangs[0].projectile_started_dropped
        );
        assert!(wd.players[1].stun_timer > 0.7, "disarming armed victim must apply 0.8s stun");

        // 2. Melee-vs-Melee clash: both armed players slash facing each other -> both survive & stunned 0.4s
        let mut wc = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        place_player(&mut wc, 0, -0.7, 0.0, 0.0);
        place_player(&mut wc, 1, 0.7, 0.0, std::f32::consts::PI);
        let mut ac = [[0.0; 5]; NUM_PLAYERS];
        ac[0] = [1.0, 0.0, 0.0, 0.0, 1.0];
        ac[1] = [-1.0, 0.0, 0.0, 0.0, 1.0];
        wc.step(&ac);
        wc.step(&zero);
        assert!(wc.players[0].alive && wc.players[1].alive, "melee clash must keep both alive");
        assert!(wc.players[0].stun_timer > 0.3 && wc.players[1].stun_timer > 0.3);

        // 3. Parrying full-charge enemy disc: preserves original owner_id, 0.8s stun, per-collider timer=10, no global invuln
        let mut wp = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        place_player(&mut wp, 0, -10.0, 0.0, 0.0);
        place_player(&mut wp, 1, 0.0, 0.0, std::f32::consts::PI);
        wp.boomerangs[0] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 1,
            owner_id: 0,
            x: -1.6,
            y: 0.0,
            vx: 40.0 / d,
            vy: 0.0,
            vs_x: 40.0 / d,
            vs_y: 0.0,
            state: BoomerangState::Throwing,
            aim_power: 1.0,
            speed_limit: 101.25 / d,
            can_collide_with_owner: true,
            can_be_picked_up: true,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        let mut ap = [[0.0; 5]; NUM_PLAYERS];
        ap[1] = [-1.0, 0.0, 0.0, 0.0, 1.0];
        wp.step(&ap);
        wp.step(&zero);
        assert!(wp.players[1].alive);
        assert_eq!(wp.players[1].parries, 1);
        assert_eq!(wp.boomerangs[0].owner_id, 0, "enemy parry must preserve original owner_id");
        assert_eq!(wp.boomerangs[0].state, BoomerangState::Free);
        assert!(wp.players[1].stun_timer > 0.7, "full-charge parry must stun parrier for 0.8s");
        assert_eq!(wp.players[1].deflected_disc_timers[0], DEFLECT_PHYSICS_FRAMES);
        assert_eq!(wp.players[1].invuln_timer, 0.0, "parry must NOT grant global invuln_timer");
    }

    #[test]
    fn test_hovering_apex_lethality_shield_bounce_and_damage_los() {
        let zero = [[0.0; 5]; NUM_PLAYERS];

        // 1. Hovering/apex Throwing disc at 0.0 wu/s is STILL lethal to enemy
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        let d = w.world_scale();
        place_player(&mut w, 0, -10.0, 0.0, 0.0);
        place_player(&mut w, 1, 0.0, 0.0, 0.0);
        w.boomerangs[0] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 1,
            owner_id: 0,
            x: 0.5,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            vs_x: 0.0,
            vs_y: 0.0,
            state: BoomerangState::Throwing,
            throw_dir_x: 1.0,
            throw_dir_y: 0.0,
            throw_timer: 0.44,
            throw_duration: 0.45,
            throw_strength: 190.0 / d,
            speed_limit: 45.0 / d,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        w.step(&zero);
        assert!(!w.players[1].alive, "hovering/apex disc at 0 wu/s must still be lethal");

        // 2. Solid wall between DamageCollider and disc blocks lethal hit
        let wall = r#"[{"type": "obb", "cx": 0.4, "cy": 0.0, "half_w": 0.1, "half_h": 4.0, "angle_rad": 0.0}]"#;
        let mut wl = make_world(make_arena(wall, "[]", "[]", "[]"), 2);
        place_player(&mut wl, 0, -10.0, 0.0, 0.0);
        place_player(&mut wl, 1, -0.1, 0.0, 0.0);
        wl.boomerangs[0] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 1,
            owner_id: 0,
            x: 0.75,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            state: BoomerangState::Returning,
            speed_limit: 45.0 / d,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        wl.step(&zero);
        assert!(wl.players[1].alive, "solid wall must block disc DamageCollider hit");

        // 3. ShieldCollider breaks on boomerang hit, bounces disc, and pushes victim
        let mut ws = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        place_player(&mut ws, 0, -10.0, 0.0, 0.0);
        place_player(&mut ws, 1, 1.0, 0.0, std::f32::consts::PI);
        ws.players[1].grant_powerup(PowerUpKind::Shield, 3, 2);
        ws.boomerangs[0] = Boomerang {
            teleport_lock: 0,
            active: true,
            id: 1,
            owner_id: 0,
            x: -0.2,
            y: 0.0,
            vx: 30.0 / d,
            vy: 0.0,
            vs_x: 30.0 / d,
            vs_y: 0.0,
            state: BoomerangState::Free,
            speed_limit: 45.0 / d,
            time_scaler: 1.0,
            ..Boomerang::empty()
        };
        ws.step(&zero);
        assert!(ws.players[1].alive && !ws.players[1].has_powerup(PowerUpKind::Shield));
        assert!(ws.boomerangs[0].vx < 0.0, "ShieldCollider must bounce disc back");
        assert!(ws.players[1].push_duration > 0.0, "ShieldCollider break must trigger StartPushback");
    }

    #[test]
    fn test_explosion_bezier_curve_fizzle_books_and_continuous_stay() {
        // 1. Exact Explosion.prefab Bezier curve knot
        assert!((Explosion::evaluate_radius_curve(0.0) - 0.0).abs() < 1e-6);
        assert!((Explosion::evaluate_radius_curve(0.25736424) - 0.6988562).abs() < 1e-4);
        assert!((Explosion::evaluate_radius_curve(1.0) - 1.0).abs() < 1e-6);

        // 2. Explosion fizzles immediately if center is inside a solid wall
        let wall = r#"[{"type": "obb", "cx": 0.0, "cy": 0.0, "half_w": 1.0, "half_h": 1.0, "angle_rad": 0.0}]"#;
        let mut wf = make_world(make_arena(wall, "[]", "[]", "[]"), 2);
        place_player(&mut wf, 0, -10.0, 0.0, 0.0);
        place_player(&mut wf, 1, 2.5, 0.0, 0.0);
        wf.explosions[0] = Explosion {
            active: true,
            x: 0.0,
            y: 0.0,
            owner_id: 0,
            killer_id: Some(0),
            timer: 0.0,
            duration: 0.8,
            lethal_duration: 0.7,
            radius_final: 6.8353,
            ..Explosion::empty()
        };
        let zero = [[0.0; 5]; NUM_PLAYERS];
        wf.step(&zero);
        assert!(!wf.explosions[0].active, "explosion inside obstacle must fizzle");
        assert!(wf.players[1].alive);

        // 3. Explosion destroys powerup books in range AND kills player whose dash expires inside blast
        let mut we = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        place_player(&mut we, 0, -10.0, 0.0, 0.0);
        place_player(&mut we, 1, -2.5, 0.0, 0.0);
        we.books[0] = crate::state::PowerUpBook {
            active: true,
            id: 1,
            x: 2.0,
            y: 0.0,
            kind: PowerUpKind::Shield,
            spawn_slot: 0,
        };
        we.explosions[0] = Explosion {
            active: true,
            x: 0.0,
            y: 2.0,
            owner_id: 0,
            killer_id: Some(0),
            timer: 0.0,
            duration: 0.8,
            lethal_duration: 0.7,
            radius_final: 6.8353,
            ..Explosion::empty()
        };
        let mut dash = [[0.0; 5]; NUM_PLAYERS];
        dash[1] = [1.0, 0.0, 0.0, 1.0, 0.0];
        we.step(&dash);
        assert!(we.players[1].alive, "dashing player survives tick 1 of explosion");
        for _ in 0..25 {
            we.step(&zero);
        }
        assert!(!we.books[0].active, "explosion must destroy powerup books in blast range");
        assert!(!we.players[1].alive, "continuous OnDamageColliderStay must kill player after dash ends");
    }

    #[test]
    fn test_fourth_powerup_fifo_eviction_and_pending_disc_cap() {
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 1);
        let p = &mut w.players[0];
        assert!(p.grant_powerup(PowerUpKind::Shield, 3, 2));
        assert!(p.grant_powerup(PowerUpKind::Caffeinated, 3, 2));
        assert!(p.grant_powerup(PowerUpKind::Explosive, 3, 2));
        assert_eq!(p.powerup_count, 3);
        // 4th distinct powerup evicts the oldest history entry (Shield) and returns true. Only the
        // activePowerup flag goes (Player.cs:2981-2985): IsShielded stays up until the shield is hit.
        assert!(p.grant_powerup(PowerUpKind::DashThroughWalls, 3, 2));
        assert_eq!(p.pw.hist_len, 3);
        assert!(!p.has_pw(powerups::pt::SHIELD));
        assert!(p.has_powerup(PowerUpKind::Shield));
        assert!(p.consume_shield());
        assert!(!p.has_powerup(PowerUpKind::Shield));
        assert!(p.has_powerup(PowerUpKind::Caffeinated));
        assert!(p.has_powerup(PowerUpKind::Explosive));
        assert!(p.has_powerup(PowerUpKind::DashThroughWalls));

        // schedule_disc_respawn caps held + pending_discs at 2
        p.boomerangs_held = 0;
        p.schedule_disc_respawn(1.75);
        p.schedule_disc_respawn(1.75);
        p.schedule_disc_respawn(1.75);
        assert_eq!(p.pending_discs, 2);
    }

    #[test]
    fn test_powerups_enabled_toggle_and_reset_persistence() {
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        let zero = [[0.0; 5]; NUM_PLAYERS];

        // Default: powerups_enabled is true and books spawn past initial delay
        assert!(w.powerups_enabled);
        for _ in 0..300 {
            w.step(&zero);
        }
        assert!(
            w.books.iter().any(|b| b.active),
            "default powerups_enabled=true must spawn powerup books"
        );

        // Disabling clears existing books and freezes book_spawn_timer
        w.set_powerups_enabled(false);
        assert!(!w.powerups_enabled);
        assert_eq!(w.books.iter().filter(|b| b.active).count(), 0);
        let timer_before = w.book_spawn_timer;
        for _ in 0..600 {
            w.step(&zero);
            assert_eq!(w.books.iter().filter(|b| b.active).count(), 0);
        }
        assert!(
            (w.book_spawn_timer - timer_before).abs() < 1e-6,
            "book_spawn_timer must not advance while powerups are disabled"
        );

        // Persists across reset()
        w.reset(99);
        assert!(!w.powerups_enabled);
        assert_eq!(w.books.iter().filter(|b| b.active).count(), 0);
        let timer_after_reset = w.book_spawn_timer;
        for _ in 0..600 {
            w.step(&zero);
            assert_eq!(w.books.iter().filter(|b| b.active).count(), 0);
        }
        assert!((w.book_spawn_timer - timer_after_reset).abs() < 1e-6);

        // Re-enabling resumes spawning
        w.set_powerups_enabled(true);
        assert!(w.powerups_enabled);
        for _ in 0..400 {
            w.step(&zero);
        }
        assert!(
            w.books.iter().any(|b| b.active),
            "re-enabling powerups must resume book spawning"
        );
    }

    #[test]
    fn test_spatial_grid_dda_matches_bruteforce_all_79_arenas() {
        let arenas_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/arenas");
        let mut count = 0usize;
        for entry in std::fs::read_dir(&arenas_dir).expect("read data/arenas") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let raw = std::fs::read_to_string(&path).expect("read arena json");
            let def: ArenaDef = serde_json::from_str(&raw).expect("parse arena json");
            let arena = Arena::from_def(def);
            let diag = arena.bounds.diag();
            let prop_broken = vec![false; arena.breakable_props.len()];

            // Test every player spawn + arena center across all 16 rays
            let mut origins = arena.player_spawns.clone();
            origins.push((arena.bounds.center_x(), arena.bounds.center_y()));

            for (ox, oy) in origins {
                for &(rdx, rdy, inv_dx, inv_dy) in &RAY_DIRS_INV {
                    let init_d = ray_bounds_dist_inv(
                        ox,
                        oy,
                        rdx,
                        rdy,
                        inv_dx,
                        inv_dy,
                        diag,
                        &arena.bounds,
                    );
                    let mut brute_d = init_d;
                    for wall in &arena.solid_walls {
                        if let Some(t) = ray_shape_dist(ox, oy, rdx, rdy, brute_d, wall) {
                            if t < brute_d {
                                brute_d = t;
                            }
                        }
                    }
                    for (pi, prop) in arena.breakable_props.iter().enumerate() {
                        if prop_broken[pi] || !prop.blocks_movement {
                            continue;
                        }
                        if let Some(t) = ray_shape_dist(ox, oy, rdx, rdy, brute_d, &prop.shape) {
                            if t < brute_d {
                                brute_d = t;
                            }
                        }
                    }

                    let dda_d = arena.grid.raycast_wall_and_props(
                        ox,
                        oy,
                        rdx,
                        rdy,
                        inv_dx,
                        inv_dy,
                        init_d,
                        &arena.solid_walls,
                        &arena.breakable_props,
                        &prop_broken,
                    );
                    assert!(
                        (dda_d - brute_d).abs() < 1e-4,
                        "DDA mismatch on arena {} at ({ox},{oy}) dir ({rdx},{rdy}): dda={dda_d} vs brute={brute_d}",
                        arena.id
                    );
                }
            }
            count += 1;
        }
        assert!(count >= 79, "Expected >= 79 arenas checked, got {count}");
    }

    #[test]
    fn test_fire_cell_ignition_shield_break_and_burn_death() {
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 3);
        place_player(&mut w, 0, 0.0, 0.0, 0.0);
        place_player(&mut w, 1, 5.0, 0.0, 0.0);
        place_player(&mut w, 2, -5.0, 0.0, 0.0);
        w.players[1].powerups[PowerUpKind::Shield as usize] = true;
        w.register_fire_cell(0.0, 0.0, 2.0, Some(2));
        w.register_fire_cell(5.0, 0.0, 2.0, Some(2));
        let zero = [[0.0; 5]; NUM_PLAYERS];
        w.step(&zero);
        assert!(w.players[0].is_on_fire, "unshielded player on fire cell must ignite");
        assert!(!w.players[1].is_on_fire, "shielded player breaks shield instead of igniting");
        assert!(!w.players[1].has_powerup(PowerUpKind::Shield), "fire cell must break shield");
        // Burn duration = 2.5s = 150 frames, counted from the Update after the ignition step:
        // dead in the snapshot 151 steps after the one that shows the ignition (recorded).
        for _ in 0..149 {
            w.step(&zero);
        }
        assert!(w.players[0].alive, "player should still be alive right before burn_duration");
        w.step(&zero);
        w.step(&zero);
        assert!(!w.players[0].alive, "burning player must die after burn_duration (2.5s)");
    }

    /// PlayerInput's failed-input buffer (PlayerInput.cs:104-175, 216-247): a throw released
    /// while unarmed is replayed once a disc is in hand and its catch cooldown has re-armed the
    /// player; it expires after 0.35 s; `input_buffer = false` restores the unbuffered sim.
    #[test]
    fn test_failed_input_buffer_replays_throw() {
        let zero = [[0.0; 5]; NUM_PLAYERS];
        let mut hold = zero;
        hold[0][2] = 1.0;
        // (grant delay in ticks, buffer on) -> thrown?
        for (delay, buffer, expect) in [(0usize, true, true), (30, true, false), (0, false, false)] {
            let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
            w.input_buffer = buffer;
            place_player(&mut w, 0, 0.0, 0.0, 0.0);
            place_player(&mut w, 1, 8.0, 0.0, std::f32::consts::PI);
            w.players[0].boomerangs_held = 0;
            w.players[0].attacks_left = 0;
            w.step(&hold);
            w.step(&zero); // release with no disc: fails, buffered (no thrown disc is out)
            assert_eq!(w.players[0].input_buf_len, if buffer { 1 } else { 0 });
            for _ in 0..delay {
                w.step(&zero);
            }
            // disc in hand with the 0.1 s catch cooldown (Player.PickUpDisc)
            w.players[0].boomerangs_held = 1;
            w.players[0].slash_cd = 0.1;
            w.players[0].is_cooling_attack = true;
            let mut fired = None;
            for k in 0..14 {
                w.step(&zero);
                if w.players[0].boomerangs_held == 0 {
                    fired = Some(k + 1);
                    break;
                }
            }
            assert_eq!(fired.is_some(), expect, "delay {delay} buffer {buffer}: fired {fired:?}");
            if let Some(k) = fired {
                // cooldown runs out on the 7th Update, PlayerInput sees it re-armed on the 8th
                assert!((7..=9).contains(&k), "buffered throw after {k} ticks");
                assert_eq!(w.players[0].input_buf_len, 0, "a successful action clears the buffer");
            }
        }
    }

    /// MovingObstacle.cs:371: hitting the switch while a spring wall waits at its end sends it home from
    /// where it stands; the trip's start must stay the pose it left (SlideTraps r204).
    #[test]
    fn test_switch_during_spring_pause_keeps_the_trip() {
        let def: ArenaDef = serde_json::from_str(include_str!("../../data/arenas/slide_traps.json")).expect("slide_traps");
        let mut w = make_world(Arena::from_def(def), 2);
        let mi = (0..w.moving_walls.len()).find(|&i| w.arena.moving_walls[i].is_spring).expect("a spring wall");
        w.toggle_moving_wall(mi, None);
        let (start, target) = (w.moving_walls[mi].start, w.moving_walls[mi].target);
        w.moving_walls[mi].phase = crate::state::WallPhase::SpringPausing;
        w.toggle_moving_wall(mi, Some(1));
        let st = &w.moving_walls[mi];
        assert!(st.phase == crate::state::WallPhase::Moving && !st.springing_back);
        assert_eq!((st.start, st.target, st.owner), (start, target, Some(1)));
    }

    /// 60 fps frames against the 0.016666 s fixed step: 0.1 s is 6 frames, 0.2 s 12, 0.5 s 30 (the most common
    /// count in recorded frame times for every duration from 0.05 to 2 s).
    #[test]
    fn test_free_running_frame_time_counts_60_fps_frames() {
        let w = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
        for (secs, frames) in [(0.05f32, 3), (0.1, 6), (0.15, 9), (0.2, 12), (0.5, 30), (1.0, 60), (2.0, 120)] {
            let (mut sum, mut n) = (0.0f32, 0);
            while sum < secs {
                sum += w.frame_dt();
                n += 1;
            }
            assert_eq!(n, frames, "{secs} s");
        }
    }

    /// FallingFloor.Update: what stands on a warning tile jumps up to 0.2 wu around its place, and is back in place
    /// once the tile drops. Replays (which feed the frame time) leave it still.
    #[test]
    fn test_warning_tile_shakes_what_stands_on_it() {
        let def: ArenaDef = serde_json::from_str(include_str!("../../data/arenas/falling_2.json")).expect("falling_2");
        for replay in [false, true] {
            let mut w = make_world(Arena::from_def(def.clone()), 2);
            let fall = w.arena.falling.clone().expect("falling tiles");
            let t = fall.tiles.iter().position(|t| !t.walls.is_empty()).expect("a tile with a wall");
            let wall = fall.tiles[t].walls[0];
            let home = w.arena.solid_walls[wall].aabb;
            w.falling.active = true;
            w.falling.timer = 1.0e6;
            w.falling.tiles[t] = (crate::movers::TilePhase::Warning, 0.0);
            let (mut moved, mut far) = (0, 0.0f32);
            while w.falling.tiles[t].0 == crate::movers::TilePhase::Warning {
                w.update_dt = if replay { 1.0 / 60.0 } else { -1.0 };
                w.step_falling_floors(1.0 / 60.0);
                let a = w.arena.solid_walls[wall].aabb;
                let off = (a.min_x - home.min_x).abs().max((a.min_y - home.min_y).abs());
                moved += usize::from(off > 1e-6);
                far = far.max(off * w.world_scale());
            }
            assert_eq!(moved > 50, !replay, "moved in {moved} frames");
            assert!(far < 0.2001);
            w.step_falling_floors(1.0 / 60.0);
            let a = w.arena.solid_walls[wall].aabb;
            assert!((a.min_x - home.min_x).abs() < 1e-5 && (a.min_y - home.min_y).abs() < 1e-5);
        }
    }

    /// Player.CheckIfPlayerIsInBounds runs in Update, ahead of Disc.FixedUpdate: a disc being pulled stops being
    /// pulled in the very step its owner dies out of bounds (Onsen r132 t777).
    #[test]
    fn test_out_of_bounds_death_comes_before_the_discs_move() {
        let hold = { let mut a = [[0.0; 5]; NUM_PLAYERS]; a[0][2] = 1.0; a };
        let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 3);
        for i in 1..3 {
            place_player(&mut w, i, 0.0, i as f32 * 2.0, 0.0);
        }
        let out = w.live_bounds.max_x + 1.0;
        place_player(&mut w, 0, out, 0.0, 0.0);
        w.players[0].oob_timer = w.players[0].oob_duration;
        w.players[0].retrieve_charge = 1.0;
        w.step(&hold);
        assert!(!w.players[0].alive);
        assert_eq!(w.players[0].retrieve_charge, 0.0);
    }

    /// The sword is live from the press (Actor.cs:534) and hits at the next physics step, also after a frame a bit
    /// shorter than 1/60 s (Pools r36 t183).
    #[test]
    fn test_swing_hits_on_the_next_step_after_a_short_frame() {
        for frame in [0.0150f32, 0.01657, 0.0167] {
            let mut w = make_world(make_arena("[]", "[]", "[]", "[]"), 2);
            place_player(&mut w, 0, 0.0, 0.0, 0.0);
            place_player(&mut w, 1, 1.25, 0.0, 0.0);
            let mut a = [[0.0; 5]; NUM_PLAYERS];
            a[0] = [1.0, 0.0, 0.0, 0.0, 1.0];
            w.update_dt = frame;
            w.step(&a);
            assert!(w.players[1].alive);
            w.update_dt = frame;
            w.step(&[[0.0; 5]; NUM_PLAYERS]);
            assert!(!w.players[1].alive, "frame of {frame} s");
        }
    }

    /// Hitting a plant pot pushes away from the pot's own position, 0.21 wu from the middle of its outline (Island r82 t93).
    #[test]
    fn test_pots_push_from_their_own_position() {
        let def: ArenaDef = serde_json::from_str(include_str!("../../data/arenas/island.json")).expect("island");
        let a = Arena::from_def(def);
        let pots: Vec<_> = a.solid_walls.iter().filter(|w| w.is_interactive && matches!(w.kind, crate::config::ShapeKind::Polygon { .. })).collect();
        assert_eq!(pots.len(), 2);
        for w in pots {
            let ((x, y), (cx, cy, _)) = (w.position(), w.center_and_radius());
            assert!(((x - cx).hypot(y - cy) * 1.7556 - 0.208).abs() < 1e-3);
        }
    }
}
