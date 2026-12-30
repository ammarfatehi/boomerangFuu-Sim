use std::sync::Arc;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::config::{Arena, Bounds, GameConstants};

pub const NUM_PLAYERS: usize = 6;
pub const MAX_BOOMERANGS: usize = 12;
pub const MAX_BOOKS: usize = 4;
pub const MAX_EXPLOSIONS: usize = 8;
pub const OBS_DIM: usize = 179;
// Obs v2 ("human-visible" layout; see training/README.md). Independent of v1's indices.
pub const V2_SELF: usize = 15;
pub const V2_OPP_FIELDS: usize = 16;
pub const V2_DISC_FIELDS: usize = 12;
pub const V2_OPP_OFF: usize = V2_SELF; // 15
pub const V2_DISC_OFF: usize = V2_OPP_OFF + (NUM_PLAYERS - 1) * V2_OPP_FIELDS; // 95
pub const V2_RAY_OFF: usize = V2_DISC_OFF + MAX_BOOMERANGS * V2_DISC_FIELDS; // 239
pub const V2_WORLD_OFF: usize = V2_RAY_OFF + 32; // 271
pub const OBS_DIM_V2: usize = V2_WORLD_OFF + 6; // 277
pub const ACTION_DIM: usize = 5;
pub const AIM_ROT_QUEUE_LEN: usize = 10;
/// PlayerInput.inputBuffer capacity (PlayerInput.cs:48).
pub const INPUT_BUF_CAP: usize = 8;

pub const TICK_STATS_DIM: usize = 15;
pub const STAT_KILLS: usize = 0;
pub const STAT_SELF_KILLS: usize = 1;
pub const STAT_DEATHS: usize = 2;
pub const STAT_HAZARD_DEATHS: usize = 3;
pub const STAT_SD_DEATHS: usize = 4;
pub const STAT_BOOM_DEATHS: usize = 5;
pub const STAT_SLASH_DEATHS: usize = 6;
pub const STAT_EXPLOSION_DEATHS: usize = 7;
pub const STAT_PARRIES: usize = 8;
pub const STAT_SHIELD_BREAKS: usize = 9;
pub const STAT_PICKUPS: usize = 10;
pub const STAT_FALLS_SAVED: usize = 11;
pub const STAT_THROWS: usize = 12;
pub const STAT_DASHES: usize = 13;
pub const STAT_SLASHES: usize = 14;

pub const TICK_STAT_NAMES: [&str; TICK_STATS_DIM] = [
    "kills",
    "self_kills",
    "deaths",
    "hazard_deaths",
    "sd_deaths",
    "boom_deaths",
    "slash_deaths",
    "explosion_deaths",
    "parries",
    "shield_breaks",
    "pickups",
    "falls_saved",
    "throws",
    "dashes",
    "slashes",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PowerUpKind {
    Shield = 0,
    Caffeinated = 1,
    ExtraBoomerang = 2,
    Explosive = 3,
    DashThroughWalls = 4,
}

impl PowerUpKind {
    pub const ALL: [PowerUpKind; 5] = [
        PowerUpKind::Shield,
        PowerUpKind::Caffeinated,
        PowerUpKind::ExtraBoomerang,
        PowerUpKind::Explosive,
        PowerUpKind::DashThroughWalls,
    ];

    pub fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(PowerUpKind::Shield),
            1 => Some(PowerUpKind::Caffeinated),
            2 => Some(PowerUpKind::ExtraBoomerang),
            3 => Some(PowerUpKind::Explosive),
            4 => Some(PowerUpKind::DashThroughWalls),
            _ => None,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "shield" => Some(PowerUpKind::Shield),
            "caffeinated" => Some(PowerUpKind::Caffeinated),
            "extra_boomerang" => Some(PowerUpKind::ExtraBoomerang),
            "explosive" => Some(PowerUpKind::Explosive),
            "dash_through_walls" => Some(PowerUpKind::DashThroughWalls),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            PowerUpKind::Shield => "shield",
            PowerUpKind::Caffeinated => "caffeinated",
            PowerUpKind::ExtraBoomerang => "extra_boomerang",
            PowerUpKind::Explosive => "explosive",
            PowerUpKind::DashThroughWalls => "dash_through_walls",
        }
    }

    pub fn obs_norm(self) -> f32 {
        (self as u8 + 1) as f32 / 5.0
    }
}

/// One callback that pushed `who`: StartPushback overwrites the push, so the last one stays.
/// Kinds, in the default order: 0 own sword on a shield, 1 own sword parried a disc, 2 swords
/// clashed, 3 own shield hit by a sword.
#[derive(Debug, Clone)]
pub struct ContactPush {
    pub kind: u8,
    pub who: u8,
    pub other: u8,
    pub dir: (f32, f32),
    pub duration: f32,
    pub stun: f32,
    /// Kind 1: the player right after the parry, and whether it was a full-charge disc.
    pub after_parry: Option<(Box<Player>, bool)>,
}

#[derive(Debug, Clone)]
pub struct Player {
    pub id: u8,
    pub x: f32,
    pub y: f32,
    /// Previous FixedUpdate position (pd) for InterpolatedTransform replay when interp_factor < 1.
    pub prev_x: f32,
    /// The same position carried by the moving floor underfoot: InterpolatedTransform interpolates
    /// localPosition, so for a rider ForgetPreviousTransforms gives back only its own movement.
    pub prev_ride: (f32, f32),
    /// Facing at the previous InterpolatedTransform sample (Update-time render pose = slerp).
    pub prev_facing: f32,
    /// Bit j: this player's MeleeCollider already overlaps player j's (OnTriggerEnter2D only fires once).
    pub melee_touch_mask: u8,
    /// Parity input: this tick's release is a tap re-pressed within the same frame, so the
    /// game never runs StopAiming and aimTimer stays nonzero (no telekinetic retrieve while held).
    pub tap_repress: bool,
    /// Parity: this frame had a dash or attack press that the game refused.
    pub refused_press: bool,
    /// Parity: this tick's injected attack came from the input buffer, after Aim().
    pub late_attack: bool,
    /// Parity: this frame's swing started in a physics callback: its collider is not in this tick's casts yet.
    pub callback_swing: bool,
    /// Actor.inputMove: the stick as of the player's last FixedUpdate (Player.cs:1106), and its length. A dash
    /// or a throw release in the next Update goes by this one, not by that frame's stick.
    pub fixed_move: (f32, f32),
    pub input_mag: f32,
    /// Extra factor on the walking force (a decoy of a MoveFaster player).
    pub walk_mult: f32,
    /// Player.IsDisguised and disguiseTimer (decoys.rs).
    pub is_disguised: bool,
    pub disguise_timer: f32,
    pub prev_y: f32,
    pub vx: f32,
    pub vy: f32,
    pub facing: f32,
    pub last_input_x: f32,
    /// Parity/debug only: the game's AI aims a throw with RotateSnapTo (sets lastInputMove and
    /// transform.up) right before throwing in Update. When set, the next throw uses this
    /// direction for both. Cleared after the throw. Never set in training.
    pub snap_aim: Option<(f32, f32)>,
    /// Parity: this tick's snap (aim, dash or slash) came from a physics callback, where the transform
    /// holds the fixed-step pose and forgetting the interpolation costs no movement.
    pub snap_raw: bool,
    pub last_input_y: f32,
    pub last_rot_x: f32,
    pub last_rot_y: f32,
    pub alive: bool,

    // Real Boomerang Fu movement/dash state
    pub can_walk: bool,
    pub can_rotate: bool,
    pub can_dash: bool,
    pub stun_timer: f32,
    /// Actor.CooldownStun: the stun timer reached its duration; IsStunned clears next Update.
    pub stun_over: bool,
    /// The game's own stunTimer (counts up) and pushStunDuration; stun_timer is what is left of them.
    pub stun_elapsed: f32,
    pub stun_total: f32,
    pub stunned_dir_x: f32,
    pub stunned_dir_y: f32,
    pub aim_move_lag: f32,
    pub is_falling: bool,
    /// What the last Update added to `fall_timer`.
    pub fall_step: f32,
    pub fall_timer: f32,
    pub fall_duration: f32,
    pub falls_saved: u8,
    pub slide_factor: f32,
    pub drag: f32,
    pub is_on_wet_floor: bool,
    pub time_scaler: f32,
    pub edge_assist: f32,

    pub dashing: bool,
    pub dash_timer: f32,
    pub dash_total_duration: f32,
    pub dash_force: f32,
    pub current_dash_amt: f32,
    pub dash_dir_x: f32,
    pub dash_dir_y: f32,
    pub dash_cd: f32,
    pub stop_dash_on_hazards: bool,
    pub invuln_timer: f32,
    pub phasing_wall: bool,
    pub phasing_extensions: u8,

    // Real Boomerang Fu slash/lunge/disarm state
    pub slashing: bool,
    pub is_disarming: bool,
    pub is_cooling_attack: bool,
    pub is_lunging: bool,
    pub attacks_left: u8,
    pub disarms_left: u8,
    pub slash_phase_timer: f32,
    pub slash_total_duration: f32,
    pub slash_cd: f32,
    pub lunge_timer: f32,
    pub lunge_lock_timer: f32,
    pub lunge_dir_x: f32,
    pub lunge_dir_y: f32,
    pub stop_lunge_on_hazards: bool,
    pub slash_hit_players_mask: u8,
    /// Targets whose DamageCollider was inside this player's MeleeCollider last check (OnTriggerEnter is enter-only).
    pub slash_touch_mask: u8,
    /// Bit j: this swing already overlaps player j's ShieldCollider (OnTriggerEnter2D fires once).
    pub slash_shield_mask: u8,
    /// Breakable props inside this player's MeleeCollider last check (enter-only, as above).
    pub slash_prop_mask: u128,
    /// Boomerang slots whose trigger was inside this player's MeleeCollider last check (OnTriggerEnter is enter-only).
    pub slash_disc_touch_mask: u16,
    /// Interactive solid walls inside this player's MeleeCollider last check (OnTriggerEnter is enter-only).
    pub slash_interactive_mask: u64,
    /// 2 on the step TemporaryInvulnerability ends, 1 on the next: justBecomeVulernable re-runs the damage check once.
    pub just_vulnerable: u8,
    /// Once dead: frames until Disc.BecomePublic starts its one-second wait, and that wait so far.
    pub dead_wait: u8,
    pub dead_time: f64,
    pub slash_parried_boomerangs_mask: u16,
    #[allow(dead_code)]
    pub dual_slash_used: bool,

    // Real Boomerang Fu aim/charge/flick + telekinetic retrieve state
    pub charging: bool,
    /// Unity Actor.IsAiming: only true once charge_timer >= aimStartTime (0.10s).
    pub is_aiming: bool,
    pub charge_timer: f32,
    pub prev_throw_hold: bool,
    pub input_throw_blocked: bool,
    /// PlayerInput.inputBuffer (PlayerInput.cs:48, CircularBuffer<FailedInput>(8)): dash / attack /
    /// throw presses that failed, replayed on later Updates until one succeeds or they age out.
    /// Kind: 1 dash, 2 attack, 3 throw. Age is the Update-clock time since the failed press.
    pub input_buf_kind: [u8; INPUT_BUF_CAP],
    pub input_buf_age: [f32; INPUT_BUF_CAP],
    pub input_buf_len: u8,
    pub input_buf_pos: u32,
    /// State PlayerInput.Update sees: it runs before Actor.Update's cooldowns in the same frame, so
    /// attacks, disarms, the lunge lock and the stun that this tick's Update restores are not yet
    /// usable (Dec 15/17: 1841/1841 attacks, 777/777 dashes, 1156/1156 throws start only when the
    /// previous record already allowed them).
    pub gate_attacks: bool,
    pub gate_disarms: bool,
    pub gate_lunging: bool,
    pub gate_stunned: bool,
    pub gate_manhole: bool,
    /// 0, 1 going down a manhole, 2 coming up (Actor.isEnteringManhole / isExitingManhole).
    pub manhole: u8,
    pub manhole_id: u8,
    pub manhole_timer: f32,
    pub manhole_touch: u16,
    /// Parity: the manhole the game drew.
    pub manhole_draw: Option<u8>,
    /// One-shot (parity tools): this tick's throw release is one the recording shows accepted,
    /// so it skips the pre-Update gate.
    pub press_accepted: bool,
    pub retrieve_charge: f32,
    pub aim_rot_queue: [(f32, f32); AIM_ROT_QUEUE_LEN],
    pub aim_rot_head: usize,
    pub aim_rot_len: usize,

    pub boomerangs_held: u8,
    pub pending_discs: u8,
    /// Per-boomerang 10 physics-frame deflect immunity (`Actor.deflectedColliders`, Actor.cs:1927-1953).
    pub deflected_disc_timers: [u8; MAX_BOOMERANGS],
    /// Actor.canUseTeleportal is off for a moment after a teleport
    pub teleport_lock: u8,
    /// Moving floor this rides (transform.parent), index into arena.moving_floors.
    pub floor: Option<u8>,
    /// Moving floors touched in the last physics step: OnTriggerStay2D starts one step after the touch.
    pub floor_touch: u16,
    /// The same floors in the order they were first touched (u8::MAX: none).
    pub floor_order: [u8; 8],
    /// Trap floors touched in the last physics step (one bit each): they too go off one step after the touch.
    pub trap_touch: u128,
    /// switches already flipped by the current slash (OnTriggerEnter fires once)
    pub slash_switch_mask: u8,
    /// collider touched a teleportal trigger at the end of the last tick (OnTriggerEnter2D fires
    /// only when the touch begins: staying at an exit portal never sends the player back)
    pub portal_touch: bool,
    /// Set when a teleport this tick called interpolatedTransform.ForgetPreviousTransforms()
    /// (Actor.cs:1384): the next tick interpolates from the portal exit, not the entry.
    pub teleport_forget: Option<(f32, f32)>,
    /// Per-player 10 physics-frame melee/shield deflect immunity (`Actor.deflectedColliders`).
    pub deflected_player_timers: [u8; NUM_PLAYERS],
    /// Player.IsDisarmed: set when own disc goes freeform while holding none (Disc.StartFreeform);
    /// cleared when holding a disc (Player.Update) or on spawn. Gates walkSpeedUnarmed (230).
    pub disarmed: bool,
    /// Seconds spent outside arena bounds (Player.CheckIfPlayerIsInBounds); dies at oob_duration.
    pub oob_timer: f32,
    /// Player.outOfBoundsDuration: 3.0s normal, 3.75s when going OOB while boundary is shrinking.
    pub oob_duration: f32,
    /// Fire powerup & Actor burn state (`Actor.cs:308-314, 740-788, 2025-2056`, `Player.cs:1228-1315`).
    pub has_fire_powerup: bool,
    pub is_on_fire: bool,
    pub burn_timer: f32,
    pub burn_duration: f32,
    pub fire_owner: Option<u8>,
    pub fire_distance: f32,
    pub extinguish_amount: f32,
    /// Actor pushback (StartPushback/CalculatePushback). push_strength in pd/s^2, dir unit.
    pub push_timer: f32,
    pub push_duration: f32,
    pub push_dir_x: f32,
    pub push_dir_y: f32,
    pub push_strength: f32,
    /// Actor.velocityStored: final velocity of the previous physics tick.
    pub vs_x: f32,
    pub vs_y: f32,
    pub max_boomerangs: u8,
    pub disc_respawn_timers: [f32; 2],

    pub powerups: [bool; 5],
    /// Game-exact Player.activePowerup / powerupHistory (powerups.rs); `powerups` mirrors it.
    pub pw: crate::sim::powerups::PlayerPowerups,
    pub powerup_count: u8,
    pub powerup_stack: [u8; 3],

    pub kills: u32,
    /// Actor.killer / killerTimer (Actor.cs:2097-2116, Player.cs:3700-3712): who gets credit if this
    /// player dies now. Equal to own id = self (Player.RunKillerTimer resets to `this`, not null).
    pub killer: u8,
    pub killer_timer: f32,
    pub parries: u32,
    pub shield_breaks_dealt: u32,
    pub powerups_picked: u32,

    // Per-tick reward signal counters
    pub tick_kills: u8,
    pub tick_shield_breaks_dealt: u8,
    pub tick_parries: u8,
    pub tick_pickups: u8,
    pub tick_died: bool,
}

impl Player {
    pub fn new(id: u8, x: f32, y: f32, facing: f32) -> Self {
        let fx = facing.cos();
        let fy = facing.sin();
        Self {
            id,
            x,
            y,
            prev_x: x,
            prev_ride: (x, y),
            prev_facing: 0.0,
            melee_touch_mask: 0,
            tap_repress: false,
            refused_press: false,
            late_attack: false,
            callback_swing: false,
            fixed_move: (0.0, 0.0),
            input_mag: 0.0,
            walk_mult: 1.0,
            is_disguised: false,
            disguise_timer: 0.0,
            prev_y: y,
            vx: 0.0,
            vy: 0.0,
            facing,
            last_input_x: fx,
            snap_aim: None,
            snap_raw: false,
            last_input_y: fy,
            last_rot_x: fx,
            last_rot_y: fy,
            alive: true,
            can_walk: true,
            can_rotate: true,
            can_dash: true,
            stun_timer: 0.0,
            stun_elapsed: 0.0,
            stun_total: 0.0,
            stun_over: false,
            stunned_dir_x: fx,
            stunned_dir_y: fy,
            aim_move_lag: 0.0,
            is_falling: false,
            fall_step: 0.0,
            fall_timer: 0.0,
            fall_duration: 0.66,
            falls_saved: 0,
            slide_factor: 1.0,
            drag: 11.0,
            is_on_wet_floor: false,
            time_scaler: 1.0,
            edge_assist: 0.0,
            dashing: false,
            dash_timer: 0.2,
            dash_total_duration: 0.2,
            dash_force: 0.0,
            current_dash_amt: 0.0,
            dash_dir_x: 1.0,
            dash_dir_y: 0.0,
            dash_cd: 0.0,
            stop_dash_on_hazards: false,
            invuln_timer: 0.0,
            phasing_wall: false,
            phasing_extensions: 0,
            slashing: false,
            is_disarming: false,
            is_cooling_attack: false,
            is_lunging: false,
            attacks_left: 1,
            disarms_left: 1,
            slash_phase_timer: 0.0,
            slash_total_duration: 0.0,
            slash_cd: 0.0,
            lunge_timer: 0.0,
            lunge_lock_timer: 0.0,
            lunge_dir_x: 1.0,
            lunge_dir_y: 0.0,
            stop_lunge_on_hazards: false,
            slash_hit_players_mask: 0,
            slash_touch_mask: 0,
            slash_shield_mask: 0,
            slash_prop_mask: 0,
            slash_disc_touch_mask: 0,
            slash_interactive_mask: 0,
            just_vulnerable: 0,
            dead_wait: 0,
            dead_time: 0.0,
            slash_parried_boomerangs_mask: 0,
            dual_slash_used: false,
            charging: false,
            is_aiming: false,
            charge_timer: 0.0,
            prev_throw_hold: false,
            input_throw_blocked: false,
            input_buf_kind: [0; INPUT_BUF_CAP],
            input_buf_age: [0.0; INPUT_BUF_CAP],
            input_buf_len: 0,
            input_buf_pos: 0,
            gate_attacks: true,
            gate_disarms: true,
            gate_lunging: false,
            gate_stunned: false,
            gate_manhole: false,
            manhole: 0,
            manhole_id: 0,
            manhole_timer: 0.0,
            manhole_touch: 0,
            manhole_draw: None,
            press_accepted: false,
            retrieve_charge: 0.0,
            aim_rot_queue: [(1.0, 0.0); AIM_ROT_QUEUE_LEN],
            aim_rot_head: 0,
            aim_rot_len: 0,
            boomerangs_held: 1,
            pending_discs: 0,
            deflected_disc_timers: [0; MAX_BOOMERANGS],
            teleport_lock: 0,
            floor: None,
            floor_touch: 0,
            floor_order: crate::movers::NO_FLOORS,
            trap_touch: 0,
            slash_switch_mask: 0,
            portal_touch: false,
            teleport_forget: None,
            deflected_player_timers: [0; NUM_PLAYERS],
            disarmed: false,
            oob_timer: 0.0,
            oob_duration: 3.0,
            has_fire_powerup: false,
            is_on_fire: false,
            burn_timer: 0.0,
            burn_duration: 2.5,
            fire_owner: None,
            fire_distance: 0.0,
            extinguish_amount: 0.0,
            push_timer: 0.0,
            push_duration: 0.0,
            push_dir_x: 0.0,
            push_dir_y: 0.0,
            push_strength: 0.0,
            vs_x: 0.0,
            vs_y: 0.0,
            max_boomerangs: 1,
            disc_respawn_timers: [0.0; 2],
            powerups: [false; 5],
            pw: Default::default(),
            powerup_count: 0,
            powerup_stack: [0; 3],
            kills: 0,
            killer: id,
            killer_timer: 0.0,
            parries: 0,
            shield_breaks_dealt: 0,
            powerups_picked: 0,
            tick_kills: 0,
            tick_shield_breaks_dealt: 0,
            tick_parries: 0,
            tick_pickups: 0,
            tick_died: false,
        }
    }

    #[inline]
    pub fn has_powerup(&self, kind: PowerUpKind) -> bool {
        self.powerups[kind as usize]
    }

    pub fn push_aim_dir(&mut self, dx: f32, dy: f32) {
        self.aim_rot_queue[self.aim_rot_head] = (dx, dy);
        self.aim_rot_head = (self.aim_rot_head + 1) % AIM_ROT_QUEUE_LEN;
        if self.aim_rot_len < AIM_ROT_QUEUE_LEN {
            self.aim_rot_len += 1;
        }
    }

    pub fn clear_aim_queue(&mut self) {
        self.aim_rot_head = 0;
        self.aim_rot_len = 0;
    }

    /// Compute pre-release flick spin angle in degrees clamped to [-90, 90] (Player.cs:1679-1688).
    /// Unity computes `Vector2.Angle(lastInputMove.normalized, rotationQueue.Peek())` with sign
    /// from `Vector3.Cross(lastInputMove.normalized, rotationQueue.Peek()).z` (`nx*oy - ny*ox`),
    /// and NO deadzone.
    pub fn compute_flick_spin_deg(&self) -> f32 {
        if self.aim_rot_len == 0 {
            return 0.0;
        }
        let oldest_idx = if self.aim_rot_len == AIM_ROT_QUEUE_LEN {
            self.aim_rot_head
        } else {
            0
        };
        let (ox, oy) = self.aim_rot_queue[oldest_idx];
        let llen = (self.last_input_x * self.last_input_x + self.last_input_y * self.last_input_y).sqrt();
        if llen <= 1e-6 {
            return 0.0;
        }
        let nx = self.last_input_x / llen;
        let ny = self.last_input_y / llen;
        let dot = (nx * ox + ny * oy).clamp(-1.0, 1.0);
        let mut deg = dot.acos().to_degrees();
        let cross_z = nx * oy - ny * ox;
        if cross_z < 0.0 {
            deg = -deg;
        }
        deg.clamp(-90.0, 90.0)
    }

    pub fn schedule_disc_respawn(&mut self, delay_s: f32) {
        if self.boomerangs_held + self.pending_discs >= 2 {
            return;
        }
        self.pending_discs = self.pending_discs.saturating_add(1);
        for slot in &mut self.disc_respawn_timers {
            if *slot <= 0.0 {
                *slot = delay_s;
                return;
            }
        }
        self.disc_respawn_timers[0] = delay_s;
    }

    /// Exact `Player.StartPowerup` FIFO eviction (Player.cs:2894-2986):
    /// Picking up a 4th powerup evicts the oldest powerup (`powerup_stack[0]`).
    pub fn grant_powerup(&mut self, kind: PowerUpKind, _max_stacked: u8, extra_max_booms: u8) -> bool {
        self.pw_start_powerup(crate::sim::powerups::pt_of_legacy(kind), extra_max_booms)
    }

    /// Direct `Player.StartShield()` grant (e.g. Boomerang Orbit Stage 2, Disc.cs:427):
    /// activates Shield without pushing onto or evicting any of the 3 stacked power-ups.
    pub fn grant_free_shield(&mut self) -> bool {
        if self.powerups[PowerUpKind::Shield as usize] {
            return false;
        }
        self.pw_start_shield();
        true
    }

    pub fn consume_shield(&mut self) -> bool {
        self.pw_adopt_legacy();
        self.pw_stop_shield()
    }

    pub fn active_powerup_names(&self) -> Vec<&'static str> {
        let mut out = Vec::with_capacity(self.powerup_count as usize);
        for i in 0..self.powerup_count as usize {
            if let Some(k) = PowerUpKind::from_index(self.powerup_stack[i] as usize) {
                if self.powerups[k as usize] {
                    out.push(k.as_str());
                }
            }
        }
        out
    }

    pub fn clear_tick_counters(&mut self) {
        self.tick_kills = 0;
        self.tick_shield_breaks_dealt = 0;
        self.tick_parries = 0;
        self.tick_pickups = 0;
        self.tick_died = false;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoomerangState {
    Inactive,
    Throwing,
    Returning,
    Free,
    Dropped,
    /// `Movement.Controlled` (ControlledDisc: steered by the owner's stick while they hold retrieve).
    Controlled,
}

impl BoomerangState {
    /// Replay JSON v1 compatible state string ("flying" | "returning" | "dropped").
    pub fn as_str(self) -> &'static str {
        match self {
            BoomerangState::Inactive => "inactive",
            BoomerangState::Throwing | BoomerangState::Free | BoomerangState::Controlled => "flying",
            BoomerangState::Returning => "returning",
            BoomerangState::Dropped => "dropped",
        }
    }
}

pub const DISC_DZ_THROWN_WU: f32 = 0.5;
pub const DISC_DZ_DROPPED_WU: f32 = 0.75;

#[derive(Debug, Clone, Copy)]
pub struct Boomerang {
    pub active: bool,
    pub id: u32,
    pub owner_id: u8,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    /// `Projectile.velocityStored` (velocity at end of previous physics tick).
    pub vs_x: f32,
    pub vs_y: f32,
    pub spin_angle: f32,
    pub state: BoomerangState,

    // Real Boomerang Fu Disc/Projectile fields
    pub throw_dir_x: f32,
    pub throw_dir_y: f32,
    pub throw_timer: f32,
    pub throw_duration: f32,
    pub throw_strength: f32,
    pub return_timer: f32,
    pub return_dir_x: f32,
    pub return_dir_y: f32,
    /// `Projectile.freeStrength` (decayed twice per tick in `Movement.Free`).
    pub free_strength: f32,
    pub speed_limit: f32,
    pub aim_power: f32,
    pub is_spinning: bool,
    pub spin_angle_deg: f32,
    pub spin_timer: f32,
    pub can_home: bool,
    pub homing_radius: f32,
    pub can_collide_with_owner: bool,
    pub can_be_picked_up: bool,
    pub projectile_started_dropped: bool,
    /// `Disc.isMiniDisc` (MultiDisc powerup): mini discs never clash with other projectiles
    /// (`Projectile.cs:264`, `Disc.cs:1181`).
    pub is_mini: bool,
    /// Switches whose trigger this disc overlapped last tick (bit per switch): Switch only
    /// reacts to OnTriggerEnter2D, so a disc already touching it can't flip it again.
    pub switch_touch: u8,
    /// Players whose DamageCollider (0.9975 + 0.7125 = 1.71 wu) this disc overlapped last tick
    /// (bit per slot): Box2D OnTriggerEnter2D fires once on entry (Actor.cs:1624, 1772-1776), so
    /// a player exiting Dash while still overlapping the same disc is not re-triggered.
    pub damage_touch_mask: u8,
    pub was_just_deflected: bool,
    pub was_just_deflected_timer: f32,
    pub teleport_lock: u8,
    /// Moving floor this rides (transform.parent), index into arena.moving_floors.
    pub floor: Option<u8>,
    /// Moving floors touched in the last physics step: OnTriggerStay2D starts one step after the touch.
    pub floor_touch: u16,
    /// The same floors in the order they were first touched (u8::MAX: none).
    pub floor_order: [u8; 8],
    /// SimWorld.tick of the last melee parry (Projectile.DisableColliderForOneFrame, ~0.02 s):
    /// no owner catch on the parry tick, a swept-only catch the tick after, none the next.
    pub parry_tick: Option<u32>,
    /// Height between this disc and a player (wu). A thrown disc lies at z -0.75, a dropped one at -1.0
    /// (DropDisc adds the player's own -0.25): directions normalized in 3D differ (r62_LevelMaze t212).
    pub dz_wu: f32,
    pub spawned_this_tick: bool,
    pub time_scaler: f32,
    pub public_timer: f32,

    pub bounces: u32,
    pub age: f32,
    pub explosive: bool,
    pub fuse_timer: f32,
    pub has_fire: bool,
    pub is_burning: bool,
    pub fire_distance: f32,
    pub deflected_by: Option<u8>,
    pub parry_grace_timer: f32,
    pub orbit_timer: f32,
    pub orbit_is_charged: bool,
    /// Disc-powerup state (discPowerup flags, drilling, controlled, slime trail): powerups_disc.rs.
    pub dp: crate::sim::powerups_disc::DiscPw,
}

impl Boomerang {
    pub fn empty() -> Self {
        Self {
            active: false,
            id: 0,
            owner_id: 0,
            x: 0.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            vs_x: 0.0,
            vs_y: 0.0,
            spin_angle: 0.0,
            state: BoomerangState::Inactive,
            throw_dir_x: 1.0,
            throw_dir_y: 0.0,
            throw_timer: 0.0,
            throw_duration: 0.45,
            throw_strength: 190.0 / 1.7556,
            return_timer: 0.0,
            return_dir_x: 0.0,
            return_dir_y: 0.0,
            free_strength: 0.0,
            speed_limit: 45.0 / 1.7556,
            aim_power: 0.0,
            is_spinning: false,
            spin_angle_deg: 0.0,
            spin_timer: 0.0,
            can_home: false,
            homing_radius: 7.0 / 1.7556,
            can_collide_with_owner: false,
            can_be_picked_up: true,
            projectile_started_dropped: false,
            is_mini: false,
            switch_touch: 0,
            damage_touch_mask: 0,
            was_just_deflected: false,
            was_just_deflected_timer: 0.0,
            teleport_lock: 0,
            floor: None,
            floor_touch: 0,
            floor_order: crate::movers::NO_FLOORS,
            parry_tick: None,
            dz_wu: DISC_DZ_THROWN_WU,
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
            dp: crate::sim::powerups_disc::DiscPw::new(),
        }
    }
}

/// ExplosionFire.prefab radiusCurve at k/18 (k = 0..18), recorded radius / 12.
pub const EXPLOSION_FIRE_CURVE: [f32; 19] = [
    0.0, 0.151375, 0.30275, 0.454117, 0.605492, 0.738492, 0.798825, 0.839042, 0.870142, 0.8956,
    0.917017, 0.935292, 0.950958, 0.964342, 0.97565, 0.984958, 0.992267, 0.997642, 1.0,
];
/// ExplosionFreeze.prefab radiusCurve at k/36 (k = 0..36), recorded radius / 17. Entry 1 is
/// extrapolated (the recorded round had no rendered frame there).
pub const EXPLOSION_FREEZE_CURVE: [f32; 37] = [
    0.0, 0.2052, 0.353235, 0.502312, 0.6503, 0.798276, 0.830618, 0.859276, 0.884465, 0.906418,
    0.925353, 0.941382, 0.954971, 0.9662, 0.975312, 0.982512, 0.988029, 0.991312, 0.991818,
    0.992371, 0.992953, 0.993565, 0.994194, 0.994824, 0.995453, 0.996076, 0.996682, 0.997265,
    0.997812, 0.998312, 0.998765, 0.999165, 0.999494, 0.999747, 0.999918, 0.999994, 1.0,
];

#[derive(Debug, Clone, Copy)]
pub struct Explosion {
    pub active: bool,
    pub x: f32,
    pub y: f32,
    pub owner_id: u8,
    pub killer_id: Option<u8>,
    pub timer: f32,
    pub duration: f32,
    pub lethal_duration: f32,
    pub radius_final: f32,
    /// 0 = Explosion, 1 = ExplosionFire, 2 = ExplosionFreeze (Grenade.Explode by disc powerup).
    pub kind: u8,
    /// Explosion.hasSpawnedFireCells
    pub fire_spawned: bool,
    pub is_mini: bool,
}

impl Explosion {
    pub fn empty() -> Self {
        Self {
            active: false,
            x: 0.0,
            y: 0.0,
            owner_id: 0,
            killer_id: None,
            timer: 0.0,
            duration: 0.8,
            lethal_duration: 0.7,
            radius_final: 6.8353,
            kind: 0,
            fire_spawned: false,
            is_mini: false,
        }
    }

    /// Exact Unity `Explosion.prefab` weighted cubic Bezier `radiusCurve`:
    ///   k0: t=0.0,        v=0.0,        outSlope=2.7154362, weightedMode=0 (w=1/3)
    ///   k1: t=0.25736424, v=0.6988562,  inSlope=2.7154362, outSlope=2.4896462, weightedMode=2 (outWeight=0.10501908)
    ///   k2: t=0.9977722,  v=1.0,        inSlope=0.02862097, weightedMode=0 (w=1/3)
    #[inline]
    pub fn evaluate_radius_curve(t_norm: f32) -> f32 {
        fn eval_weighted_bezier(
            t: f64,
            t0: f64,
            v0: f64,
            out_slope: f64,
            w0: f64,
            t1: f64,
            v1: f64,
            in_slope: f64,
            w1: f64,
        ) -> f32 {
            let dt_seg = t1 - t0;
            if dt_seg <= 1e-12 {
                return v1 as f32;
            }
            let tau = ((t - t0) / dt_seg).clamp(0.0, 1.0);
            let mut lo = 0.0_f64;
            let mut hi = 1.0_f64;
            let mut u = tau;
            for _ in 0..32 {
                let om = 1.0 - u;
                let bx = 3.0 * om * om * u * w0 + 3.0 * om * u * u * (1.0 - w1) + u * u * u;
                let err = bx - tau;
                if err.abs() < 1e-9 {
                    break;
                }
                if err < 0.0 {
                    lo = u;
                } else {
                    hi = u;
                }
                u = 0.5 * (lo + hi);
            }
            let om = 1.0 - u;
            let p1 = v0 + w0 * dt_seg * out_slope;
            let p2 = v1 - w1 * dt_seg * in_slope;
            let val =
                om * om * om * v0 + 3.0 * om * om * u * p1 + 3.0 * om * u * u * p2 + u * u * u * v1;
            val as f32
        }

        let t = (t_norm as f64).clamp(0.0, 1.0);
        const T1: f64 = 0.25736424;
        const V1: f64 = 0.6988562;
        const T2: f64 = 0.9977722;
        const ONE_THIRD: f64 = 1.0 / 3.0;
        if t <= T1 {
            eval_weighted_bezier(t, 0.0, 0.0, 2.7154362, ONE_THIRD, T1, V1, 2.7154362, ONE_THIRD)
        } else if t <= T2 {
            eval_weighted_bezier(t, T1, V1, 2.4896462, 0.10501908, T2, 1.0, 0.02862097, ONE_THIRD)
        } else {
            1.0
        }
    }

    #[inline]
    pub fn current_radius(&self) -> f32 {
        if self.timer <= 0.0 {
            return 0.0;
        }
        let t = (self.timer / self.duration_nominal().max(1e-4)).clamp(0.0, 1.0);
        match self.kind {
            1 => self.radius_final * Self::table_curve(&EXPLOSION_FIRE_CURVE, t),
            2 => self.radius_final * Self::table_curve(&EXPLOSION_FREEZE_CURVE, t),
            _ => self.radius_final * Self::evaluate_radius_curve(t),
        }
    }

    /// Explosion.explosionDuration of the prefab (full-state recordings: Explosion 0.8,
    /// ExplosionFire 0.3, ExplosionFreeze 0.6).
    #[inline]
    pub fn duration_nominal(&self) -> f32 {
        match self.kind {
            1 => 0.3,
            2 => 0.6,
            _ => 0.8,
        }
    }

    /// radiusCurve of the fire / freeze prefabs, sampled once per 60 Hz frame from full-state
    /// recordings (radius / targetRadius at frame k, entry k of the table), linear in between.
    #[inline]
    fn table_curve(tab: &[f32], t_norm: f32) -> f32 {
        let n = (tab.len() - 1) as f32;
        let x = (t_norm * n).clamp(0.0, n);
        let i = (x.floor() as usize).min(tab.len() - 2);
        let f = x - i as f32;
        tab[i] + (tab[i + 1] - tab[i]) * f
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PowerUpBook {
    pub active: bool,
    pub id: u32,
    pub x: f32,
    pub y: f32,
    pub kind: PowerUpKind,
    pub spawn_slot: usize,
}

impl PowerUpBook {
    pub fn empty() -> Self {
        Self {
            active: false,
            id: 0,
            x: 0.0,
            y: 0.0,
            kind: PowerUpKind::Shield,
            spawn_slot: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SimEvent {
    pub event_type: &'static str,
    pub tick: u32,
    pub killer_id: Option<u8>,
    pub victim_id: Option<u8>,
    pub cause: Option<&'static str>,
    pub x: f32,
    pub y: f32,
}

/// MovingObstacle runtime state (MovingObstacle.cs FixedUpdate / ToggleTargetPosition).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WallPhase {
    Static,
    PreMoving,
    Moving,
    SpringPausing,
}

#[derive(Debug, Clone, Copy)]
pub struct MovingWallState {
    pub pos_index: usize,
    pub start: (f32, f32),
    pub target: (f32, f32),
    pub move_percent: f32,
    pub reverse: bool,
    pub phase: WallPhase,
    /// TimeKeeper.CurrentTime at the last toggle (MovingObstacle.toggleTimestamp)
    pub phase_timer: f32,
    pub vel: (f32, f32),
    pub owner: Option<u8>,
    /// isSpringingBack: on the slow return trip.
    pub springing_back: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct FireCell {
    pub x: f32,
    pub y: f32,
    pub remaining: f32,
    pub owner_id: Option<u8>,
}

#[derive(Clone)]
pub struct SimWorld {
    pub constants: Arc<GameConstants>,
    pub arena: Arc<Arena>,
    pub rng: ChaCha8Rng,
    pub seed: u64,
    pub active_players: usize,
    pub tick: u32,
    pub max_ticks: u32,
    pub dt: f32,
    pub homing_enabled: bool,
    pub powerups_enabled: bool,
    pub merged_dash_slash: bool,
    /// PlayerInput's failed-input buffer (replay of failed dash / attack / throw presses). On by
    /// default; parity tools that inject actions on the tick the game fired them can turn it off.
    pub input_buffer: bool,
    /// Limit the stick to length 1. The game's own bots push it to 2-3 and get that much more force;
    /// parity tools replaying them turn this off.
    pub clamp_move: bool,
    /// Fresh dash / attack presses are tested against the state PlayerInput.Update sees (before
    /// this frame's Actor.Update cooldowns). Parity tools that inject a press on the tick the
    /// recording shows it accepted turn this off; buffered replays and throw releases stay gated.
    pub press_gate: bool,
    /// Replay/parity hook: when true, `step()` keeps advancing physics after `done` is set
    /// (`alive_count <= 1`), matching Unity's 1.45s `GameManager.CheckPlayersLeftStanding()`
    /// `GameState.Playing` victory outro (`GameManager.cs:2816-2878`). RL/default keeps `false`.
    pub continue_after_done: bool,
    /// Parity-only per-step Box2D callback / Disc.FixedUpdate order overrides (cleared each step).
    pub debug_trigger_player_order: Option<[u8; NUM_PLAYERS]>,
    pub debug_parry_before_slash_mask: u8,
    /// Recorded this step: the player's sword met the disc before the disc met the player.
    pub debug_parry_before_dmg_mask: u8,
    /// Swordsmen whose shield touched the disc first, which let its owner catch it before the sword got to it.
    pub debug_catch_before_parry_mask: u8,
    /// Owners who caught their disc before a sword killed them in the same step.
    pub debug_catch_before_death_mask: u8,
    /// Swordsmen whose own disc was charged by the touch before their parry looked at it.
    pub debug_charge_before_parry_mask: u8,
    pub debug_slash_before_parry_mask: u8,
    /// Bit per player whose melee Switch trigger callback ran after its clash callback.
    pub debug_switch_after_clash_mask: u8,
    /// Per player for the upcoming step: 1 = a running invulnerability ends in it, -1 = it does
    /// not, 0 = the sim's own timer decides. Cleared by step().
    pub debug_invuln_sync: [i8; NUM_PLAYERS],
    pub debug_disc_fixed_order: Option<Vec<u32>>,
    pub moving_walls: Vec<MovingWallState>,
    pub switch_cd: Vec<f32>,
    /// One-shot switches already flipped.
    pub switch_used: Vec<bool>,
    pub rotators: Vec<crate::movers::RotatorState>,
    pub floors: Vec<crate::movers::FloorState>,
    pub paths: Vec<crate::city::PathState>,
    pub traps: Vec<crate::city::TrapState>,
    /// When somebody last went into and came out of each manhole (TimeKeeper time).
    pub manhole_clock: Vec<(f32, f32)>,
    pub falling: crate::movers::FallingState,
    /// Moving floors moved this step but physics queries still see the old pose (no SyncTransforms yet).
    pub floors_stale: bool,
    /// AutoRotate.angle of each turntable, degrees.
    pub turntables: Vec<f32>,
    /// The arena as loaded, to restore moved and fallen parts from.
    pub home_arena: Option<Arc<Arena>>,
    /// TimeKeeper.timeCounter: f32 sum of Update deltaTime since the game started. Its float32
    /// resolution (6.1e-5 s between 512 and 1024 s) decides when PreMoving walls start: a 1/60 s
    /// frame adds 0.0166626, so 12 frames fall short of preMoveDur 0.2.
    pub keeper_time: f32,
    /// A disc squish pushed this tick: Physics2D.SyncTransforms ran (post-move wall poses).
    pub disc_synced: bool,
    /// Collider position of a disc pushed out of a wall by Projectile.Init, until its first own step (sim.rs disc_init_squish).
    pub disc_col: [Option<(f32, f32)>; MAX_BOOMERANGS],
    /// Inside the phase-1c Box2D callback passes (they land before this tick's Update).
    pub in_callback_phase: bool,
    /// Running the FixedUpdate part of a step, after that frame's Update.
    pub in_fixed_phase: bool,
    /// Per disc slot: its last parry came from a Box2D callback (the previous physics step), not
    /// from the disc's own FixedUpdate cast.
    pub disc_parry_in_callback: [bool; MAX_BOOMERANGS],
    /// Per player: (MeleeCollider, DisarmCollider) state a FixedUpdate-phase disc parry ended this
    /// tick. The collider itself stays enabled until the next Update, i.e. through the physics step.
    pub swing_kept_by_parry: [(bool, bool); NUM_PLAYERS],
    /// Pushes this step's sword and shield contacts gave, in the order the sim ran them.
    pub contact_pushes: Vec<ContactPush>,
    /// Parity: this step's recorded callback order of those contacts, as (kind, who, other).
    pub debug_contact_order: Vec<(u8, u8, u8)>,
    /// Parity: per player, the direction of the recorded prop bounce, to tell which prop came last.
    pub debug_prop_hint: [(f32, f32); NUM_PLAYERS],
    /// Per disc slot: its 0.7125 wu trigger touched a Teleportal at the end of the last step.
    pub disc_portal_touch: [bool; MAX_BOOMERANGS],
    /// Per disc slot: Movement.Squished (Disc.cs:798-812), pinned by a moving wall.
    pub disc_squished: [bool; MAX_BOOMERANGS],
    /// Discs that had no owner when the tick began (pickup triggers of the last physics step).
    pub disc_public_at_start: [bool; MAX_BOOMERANGS],
    /// Per disc slot: players whose ShieldCollider its trigger touched at the end of the last step.
    pub disc_shield_touch: [u8; MAX_BOOMERANGS],
    /// Shields each disc's last swept cast hit (Projectile.collisionsThisFrame).
    pub disc_cast_shield: [u8; MAX_BOOMERANGS],
    /// Parity: returnDirection the next spawned discs still carry from their previous flight.
    pub debug_stale_return_dirs: Vec<(f32, f32)>,

    /// Disc (id, vx, vy, active) at the start of the current tick, per slot: obs v2 acceleration.
    pub boom_prev: [(u32, f32, f32, bool); MAX_BOOMERANGS],
    /// Active playable boundary (LevelManager.levelBoundary): starts at arena.bounds, can shrink.
    pub live_bounds: Bounds,
    /// Optional Unity Update-phase interpolation factor (default 1.0 = disabled in RL/training)
    /// and Update deltaTime sum (default -1.0 = use FixedUpdate dt) for exact replay parity.
    pub interp_factor: f32,
    pub update_dt: f32,
    /// `update_dt` is an estimate from recorded timer deltas (recordings without `update_dt_sum`):
    /// Update-clock timers use it, the stun countdown keeps the legacy path.
    pub update_dt_estimated: bool,
    /// LevelManager sudden-death boundary shrink state (LevelManager.cs:33-65, 151-174, 746-792).
    pub sd_shrinking: bool,
    pub sd_shrink_started: bool,
    pub sd_shrink_timer: f32,
    pub sd_shrink_duration: f32,
    pub sd_start_bounds: Bounds,
    pub sd_target_bounds: Bounds,
    /// TRAINING ONLY (allen-bot D47): with probability `.0` per episode, sudden death starts at
    /// U(.1, .2) seconds instead of the configured time. (0,0,0) = off, bit-identical to the default.
    pub sd_curriculum: (f32, f32, f32),
    /// Effective sudden-death start of this episode when the curriculum fired, else < 0.
    pub sd_start_eff: f32,
    /// Address of the shared arena this world was given. `arena` itself becomes a private copy (new address) as
    /// soon as a gate moves, so lookups keyed by arena must use this (allen-bot D86).
    pub arena_key: usize,
    /// TRAINING ONLY (allen-bot D83): alternative spawn positions per arena (key = `arena_key`),
    /// [spawn point][candidate]. Empty/absent = exact spawn points, bit-identical to the default.
    /// Candidates are precomputed in Python with bfu_sim.spawn_jitter (same rule as the tournament harness).
    pub spawn_alts: Arc<std::collections::HashMap<usize, Vec<Vec<(f32, f32)>>>>,
    /// TRAINING ONLY (allen-bot D83): in a 2-player round, with this probability the two players trade
    /// spawn points. The game gives player 0 points 0/1 and player 1 points 2/3; a learner that always
    /// sits in seat 0 would otherwise never start from the other side. 0 = off.
    pub spawn_swap_prob: f32,
    /// TRAINING ONLY (allen-bot D240): with this probability one of the players starts the round with a shield, as the game gives one to
    /// whoever is 4 or more points behind (bfu_sim/scoring.py). 0 = off.
    pub shield_prob: f32,
    pub zone_center_x: f32,
    pub zone_center_y: f32,
    pub zone_initial_radius: f32,
    pub zone_radius: f32,

    pub players: [Player; NUM_PLAYERS],
    /// Each player's decoy, and whose turn it is in `players` right now (decoys.rs).
    pub decoys: [crate::sim::decoys::Decoy; NUM_PLAYERS],
    pub decoy_turn: Option<u8>,
    pub boomerangs: [Boomerang; MAX_BOOMERANGS],
    pub books: [PowerUpBook; MAX_BOOKS],
    pub explosions: [Explosion; MAX_EXPLOSIONS],
    pub fire_cells: Vec<FireCell>,
    pub prop_broken: Vec<bool>,

    pub book_spawn_timer: f32,
    /// LevelManager's powerup state: match-level counters, pool, this round's spawn bookkeeping.
    pub pm: crate::sim::powerups::PowerupMatch,
    /// CellManager static grid (fire and ice cells), powerups_disc.rs.
    pub cells: crate::sim::powerups_disc::CellGrid,
    pub next_boomerang_id: u32,
    pub next_book_id: u32,

    pub events: Vec<SimEvent>,
    pub tick_stats: [[i32; TICK_STATS_DIM]; NUM_PLAYERS],
    /// Counted only, never read by the simulation (D214): this tick per player [attacks with an empty hand, discs knocked out of the hand, levers hit, discs caught or picked up,
    /// bounces of its disc, melee clashes, kills with a disc that had bounced since the throw].
    pub tick_extra: [[i32; 7]; NUM_PLAYERS],
    pub done: bool,
    pub truncated: bool,
    pub winner_id: Option<u8>,
}

impl SimWorld {
    pub fn new(constants: GameConstants, arena: Arena, seed: u64, active_players: usize) -> Self {
        Self::new_shared(Arc::new(constants), Arc::new(arena), seed, active_players)
    }

    pub fn new_shared(
        constants: Arc<GameConstants>,
        arena: Arc<Arena>,
        seed: u64,
        active_players: usize,
    ) -> Self {
        let dt = if constants.meta.source_fixed_delta_time > 0.0 {
            constants.meta.source_fixed_delta_time
        } else {
            1.0 / (constants.meta.sim_hz.max(1) as f32)
        };
        let max_ticks =
            (constants.competition_rules.max_round_duration_s * constants.meta.sim_hz as f32)
                .round() as u32;
        let arena_key = Arc::as_ptr(&arena) as usize;
        let cx = arena.bounds.center_x();
        let cy = arena.bounds.center_y();
        let hw = arena.bounds.width() * 0.5;
        let hh = arena.bounds.height() * 0.5;
        let zone_initial_radius = (hw * hw + hh * hh).sqrt() + 1.0;

        let prop_broken = vec![false; arena.breakable_props.len()];
        let players = std::array::from_fn(|i| Player::new(i as u8, 0.0, 0.0, 0.0));
        let clamped_active = active_players.clamp(1, NUM_PLAYERS);
        let live_bounds = arena.bounds.clone();
        let mut world = Self {
            constants,
            arena,
            rng: ChaCha8Rng::seed_from_u64(seed),
            seed,
            active_players: clamped_active,
            tick: 0,
            max_ticks,
            dt,
            homing_enabled: true,
            powerups_enabled: true,
            merged_dash_slash: false,
            input_buffer: true,
            clamp_move: true,
            press_gate: true,
            continue_after_done: false,
            debug_trigger_player_order: None,
            debug_parry_before_slash_mask: 0,
            debug_parry_before_dmg_mask: 0,
            debug_catch_before_parry_mask: 0,
            debug_catch_before_death_mask: 0,
            debug_charge_before_parry_mask: 0,
            debug_slash_before_parry_mask: 0,
            debug_switch_after_clash_mask: 0,
            debug_invuln_sync: [0; NUM_PLAYERS],
            debug_disc_fixed_order: None,
            moving_walls: Vec::new(),
            switch_used: Vec::new(),
            rotators: Vec::new(),
            floors: Vec::new(),
            paths: Vec::new(),
            traps: Vec::new(),
            manhole_clock: Vec::new(),
            falling: Default::default(),
            floors_stale: false,
            turntables: Vec::new(),
            home_arena: None,
            switch_cd: Vec::new(),
            keeper_time: 600.0,
            disc_synced: false,
            disc_col: [None; MAX_BOOMERANGS],
            in_callback_phase: false,
            in_fixed_phase: false,
            disc_parry_in_callback: [false; MAX_BOOMERANGS],
            swing_kept_by_parry: [(false, false); NUM_PLAYERS],
            contact_pushes: Vec::new(),
            debug_contact_order: Vec::new(),
            debug_prop_hint: [(0.0, 0.0); NUM_PLAYERS],
            disc_portal_touch: [false; MAX_BOOMERANGS],
            disc_squished: [false; MAX_BOOMERANGS],
            disc_public_at_start: [false; MAX_BOOMERANGS],
            disc_shield_touch: [0; MAX_BOOMERANGS],
            disc_cast_shield: [0; MAX_BOOMERANGS],
            debug_stale_return_dirs: Vec::new(),
            boom_prev: [(0, 0.0, 0.0, false); MAX_BOOMERANGS],
            live_bounds: live_bounds.clone(),
            interp_factor: 1.0,
            update_dt: -1.0,
            update_dt_estimated: false,
            sd_shrinking: false,
            sd_shrink_started: false,
            sd_shrink_timer: 0.0,
            sd_shrink_duration: 0.0,
            sd_start_bounds: live_bounds.clone(),
            sd_target_bounds: live_bounds,
            sd_curriculum: (0.0, 0.0, 0.0),
            sd_start_eff: -1.0,
            arena_key,
            spawn_alts: Arc::new(std::collections::HashMap::new()),
            spawn_swap_prob: 0.0,
            shield_prob: 0.0,
            zone_center_x: cx,
            zone_center_y: cy,
            zone_initial_radius,
            zone_radius: zone_initial_radius,
            players,
            decoys: std::array::from_fn(crate::sim::decoys::Decoy::none),
            decoy_turn: None,
            boomerangs: [Boomerang::empty(); MAX_BOOMERANGS],
            books: [PowerUpBook::empty(); MAX_BOOKS],
            explosions: [Explosion::empty(); MAX_EXPLOSIONS],
            fire_cells: Vec::new(),
            prop_broken,
            book_spawn_timer: 0.0,
            pm: crate::sim::powerups::PowerupMatch::new(),
            cells: crate::sim::powerups_disc::CellGrid::new(),
            next_boomerang_id: 1,
            next_book_id: 1,
            events: Vec::with_capacity(32),
            tick_stats: [[0; TICK_STATS_DIM]; NUM_PLAYERS],
            tick_extra: [[0; 7]; NUM_PLAYERS],
            done: false,
            truncated: false,
            winner_id: None,
        };
        world.reset(seed);
        world
    }

    /// Swap the arena shared reference without reallocating constants or rebuilding spatial grids.
    /// Caller should call `reset(seed)` immediately after swapping.
    pub fn set_arena(&mut self, arena: Arc<Arena>) {
        let cx = arena.bounds.center_x();
        let cy = arena.bounds.center_y();
        let hw = arena.bounds.width() * 0.5;
        let hh = arena.bounds.height() * 0.5;
        self.zone_center_x = cx;
        self.zone_center_y = cy;
        self.zone_initial_radius = (hw * hw + hh * hh).sqrt() + 1.0;
        self.prop_broken.clear();
        self.prop_broken.resize(arena.breakable_props.len(), false);
        self.live_bounds = arena.bounds.clone();
        self.sd_shrinking = false;
        self.sd_shrink_started = false;
        self.sd_shrink_timer = 0.0;
        self.sd_shrink_duration = 0.0;
        self.sd_start_bounds = arena.bounds.clone();
        self.sd_target_bounds = arena.bounds.clone();
        self.arena_key = Arc::as_ptr(&arena) as usize;
        self.arena = arena;
        self.home_arena = None;
        self.reset_dynamic_geometry();
    }

    pub fn is_shrinking(&self) -> bool {
        self.sd_shrinking
            || (self.active_players > 1
                && !self.sd_shrink_started
                && (self.tick as f32 * self.dt) >= self.sd_start_s())
    }

    /// Sudden-death start of this episode: the configured time unless the training curriculum fired.
    pub fn sd_start_s(&self) -> f32 {
        if self.sd_start_eff >= 0.0 {
            self.sd_start_eff
        } else {
            self.constants.competition_rules.sudden_death_start_s
        }
    }

    /// splitmix64 -> [0, 1): training-only randomness derived from the episode seed, so `self.rng`
    /// (and with it every default run) is untouched.
    fn seed_unit(z: u64) -> f32 {
        let mut z = z.wrapping_add(0x9E3779B97F4A7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        (((z ^ (z >> 31)) >> 40) as f32) / ((1u64 << 24) as f32)
    }

    pub fn set_powerups_enabled(&mut self, enabled: bool) {
        self.powerups_enabled = enabled;
        if !enabled {
            for b in &mut self.books {
                *b = PowerUpBook::empty();
            }
        }
    }

    /// Put every moving wall back at positions[0] (copy-on-write of the shared arena only if one
    /// actually moved) and clear switch cooldowns.
    pub fn reset_dynamic_geometry(&mut self) {
        let n = self.arena.moving_walls.len();
        let mut needs_move = false;
        for mw in &self.arena.moving_walls {
            let home = mw.positions[0];
            if self.arena.solid_walls[mw.wall_index].center() != Some(home) {
                needs_move = true;
            }
        }
        if needs_move {
            let arena = Arc::make_mut(&mut self.arena);
            for i in 0..n {
                let (wi, home) = (arena.moving_walls[i].wall_index, arena.moving_walls[i].positions[0]);
                arena.solid_walls[wi].set_center(home.0, home.1);
            }
        }
        self.moving_walls = self
            .arena
            .moving_walls
            .iter()
            .map(|mw| MovingWallState {
                pos_index: 0,
                start: mw.positions[0],
                target: mw.positions[0],
                move_percent: 1.0,
                reverse: false,
                phase: WallPhase::Static,
                phase_timer: 0.0,
                vel: (0.0, 0.0),
                owner: None,
                springing_back: false,
            })
            .collect();
        for i in 0..n {
            if self.arena.moving_walls[i].random_start && self.arena.moving_walls[i].positions.len() > 1 && self.rng.gen_range(0.0f32..1.0) < 0.5 {
                let (wi, at) = (self.arena.moving_walls[i].wall_index, self.arena.moving_walls[i].positions[1]);
                Arc::make_mut(&mut self.arena).solid_walls[wi].set_center(at.0, at.1);
                let st = &mut self.moving_walls[i];
                (st.pos_index, st.start, st.target) = (1, at, at);
            }
        }
        self.switch_cd = vec![0.0; self.arena.switches.len()];
        self.switch_used = vec![false; self.arena.switches.len()];
        self.reset_movers();
    }

    pub fn reset(&mut self, seed: u64) {
        self.seed = seed;
        self.rng = ChaCha8Rng::seed_from_u64(seed);
        self.tick = 0;
        self.boom_prev = [(0, 0.0, 0.0, false); MAX_BOOMERANGS];
        self.live_bounds = self.arena.bounds.clone();
        // a fresh, typical game clock each episode (TimeKeeper's f32 resolution sets wall timing)
        self.keeper_time = 600.0;
        self.interp_factor = 1.0;
        self.update_dt = -1.0;
        self.sd_shrinking = false;
        self.sd_shrink_started = false;
        self.sd_shrink_timer = 0.0;
        self.sd_shrink_duration = 0.0;
        self.sd_start_bounds = self.arena.bounds.clone();
        self.sd_target_bounds = self.arena.bounds.clone();
        self.zone_radius = self.zone_initial_radius;
        self.sd_start_eff = -1.0;
        let (sd_prob, sd_lo, sd_hi) = self.sd_curriculum;
        if sd_prob > 0.0 && Self::seed_unit(seed ^ 0xD47) < sd_prob {
            self.sd_start_eff = sd_lo + Self::seed_unit(seed ^ 0xD47D47) * (sd_hi - sd_lo);
        }
        self.done = false;
        self.truncated = false;
        self.winner_id = None;
        self.events.clear();
        self.reset_dynamic_geometry();
        self.tick_stats = [[0; TICK_STATS_DIM]; NUM_PLAYERS];
        self.tick_extra = [[0; 7]; NUM_PLAYERS];
        self.next_boomerang_id = 1;
        self.next_book_id = 1;
        self.book_spawn_timer = self.constants.powerups.book_initial_spawn_delay_s;

        for b in &mut self.boomerangs {
            *b = Boomerang::empty();
        }
        for b in &mut self.books {
            *b = PowerUpBook::empty();
        }
        for ex in &mut self.explosions {
            *ex = Explosion::empty();
        }
        self.fire_cells.clear();
        self.cells.clear();
        for broken in &mut self.prop_broken {
            *broken = false;
        }

        self.decoys = std::array::from_fn(crate::sim::decoys::Decoy::none);
        let pw_carry = self.pw_stash_players();
        let n_spawns = self.arena.player_spawns.len();
        let mut spawn_indices: Vec<usize> = (0..n_spawns).collect();
        use rand::Rng;
        if self.active_players == 2 {
            // GameManager.SpawnPlayers: Level.Init only shuffles for >2 players; with 2 players and
            // >3 spawn points player k takes spawnPointOffset + 2k (offset = Random.Range(0, 2)),
            // i.e. opposite spawns. With fewer points they take 0 and 1 in order.
            if n_spawns > 3 {
                let off = self.rng.gen_range(0..2usize);
                spawn_indices = vec![off, off + 2];
            }
            if self.spawn_swap_prob > 0.0 && spawn_indices.len() >= 2 && Self::seed_unit(seed ^ 0x5EA7_5A9) < self.spawn_swap_prob {
                spawn_indices.swap(0, 1);
            }
        } else {
            // Level.ShuffleSpawnPoints (Level.cs:376-384): only the first players.Count points are
            // shuffled (j = Random.Range(i, players.Count)), so N players always use points 0..N-1.
            let n = self.active_players.min(n_spawns);
            for i in 0..n {
                let j = self.rng.gen_range(i..n);
                spawn_indices.swap(i, j);
            }
        }

        let cx = self.zone_center_x;
        let cy = self.zone_center_y;
        for i in 0..NUM_PLAYERS {
            let (sx, sy) = if i < spawn_indices.len() {
                let si = spawn_indices[i];
                let alts = self
                    .spawn_alts
                    .get(&self.arena_key)
                    .and_then(|t| t.get(si))
                    .filter(|c| !c.is_empty());
                match alts {
                    Some(c) => {
                        let u = Self::seed_unit(seed ^ (0x5BA7_0000 + i as u64));
                        c[((u * c.len() as f32) as usize).min(c.len() - 1)]
                    }
                    None => self.arena.player_spawns[si],
                }
            } else {
                (cx, cy)
            };
            // Player.SpawnIn: RotateSnapTo(new Vector2(0f, -1f)), so everyone spawns facing world-down,
            // whatever the spawn point (live traces agree). In the arena frame (world rotated by
            // -box_rot_deg) that is -90 deg - box_rot_deg. (It used to face the arena center.)
            let facing = (-90.0f32 - self.arena.box_rot_deg).to_radians();
            let mut p = Player::new(i as u8, sx, sy, facing);
            // Player.SpawnIn: a round starts empty-handed and RespawnDisc(combatDelayAtStart = 1.2 s)
            // hands the disc over (no throw or melee before it). Live ticks agree: discs appear at ~tick 72.
            // Off unless competition_rules.combat_delay_at_start_s > 0.
            let delay = self.constants.competition_rules.combat_delay_at_start_s;
            if delay > 0.0 {
                p.boomerangs_held = 0;
                p.schedule_disc_respawn(delay);
            }
            if i >= self.active_players {
                p.alive = false;
                p.boomerangs_held = 0;
                p.kills = 0;
            }
            self.players[i] = p;
        }
        if !self.paths.is_empty() {
            self.run_paths_before_go(crate::movers::PRE_GO_BASE_S + crate::movers::PRE_GO_PER_PLAYER_S * self.active_players as f32);
        }
        if !self.floors.is_empty() {
            // Spawn-in (one player after another) and the round titles; see run_floors_before_go.
            let n = self.active_players as f32;
            self.run_floors_before_go(crate::movers::PRE_GO_BASE_S + crate::movers::PRE_GO_PER_PLAYER_S * n);
        }
        self.pw_round_reset(pw_carry);
        if self.shield_prob > 0.0 && Self::seed_unit(seed ^ 0x51E1_D000) < self.shield_prob {
            let i = (Self::seed_unit(seed ^ 0x51E1_D001) * self.active_players as f32) as usize;
            self.pw_start_powerup(i.min(self.active_players - 1), crate::sim::powerups::pt::SHIELD);
        }
    }
}
