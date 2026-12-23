//! The game's powerup system: books (spawn rule, pickup roll, pool cycling), the per-player
//! `activePowerup` / `powerupHistory` state, and the match-level state that survives rounds.
//!
//! Child module of `sim` (declared there with `#[path]`) so it can reach the private helpers of
//! `SimWorld` without widening their visibility; sim.rs only carries small `pw_*` hooks.
//!
//! Source of truth: decompiled LevelManager.cs (146-150, 478-516, 601-604, 1080-1310),
//! Powerup.cs, Player.cs (2544-2556, 2881-3046, 3384-3388), GameManager.cs (3629-3655).
//! All lengths in this file are in sim units (pd) unless a name ends in `_wu`.

use std::collections::VecDeque;

use super::*;
use crate::state::{Player, PowerUpBook, SimEvent, MAX_BOOKS, NUM_PLAYERS};

/// `PowerupType` flag values (PowerupType.cs).
pub mod pt {
    pub const NONE: u32 = 0;
    pub const MOVE_FASTER: u32 = 2;
    pub const DASH_THROUGH_WALLS: u32 = 4;
    pub const REVERSE_INPUTS: u32 = 8;
    pub const SHIELD: u32 = 0x10;
    pub const EXPLOSIVE_DISC: u32 = 0x20;
    pub const MULTI_DISC: u32 = 0x40;
    pub const TELEPORT_DISC: u32 = 0x80;
    pub const FIRE_DISC: u32 = 0x100;
    pub const EXTRA_DISC: u32 = 0x200;
    pub const SLIME_DISC: u32 = 0x400;
    pub const DISGUISE: u32 = 0x800;
    pub const TIME_IMMUNE: u32 = 0x1000;
    pub const CONTROLLED_DISC: u32 = 0x2000;
    pub const SHRINKING_BOUNDS: u32 = 0x4000;
    pub const DECOY: u32 = 0x8000;
    pub const DRILL_DISC: u32 = 0x10000;
    /// Powerup.AllPowerups() (Powerup.cs:273-276): everything except TimeImmune.
    pub const ALL: u32 = MOVE_FASTER
        | DASH_THROUGH_WALLS
        | REVERSE_INPUTS
        | SHIELD
        | EXPLOSIVE_DISC
        | MULTI_DISC
        | TELEPORT_DISC
        | FIRE_DISC
        | EXTRA_DISC
        | SLIME_DISC
        | DISGUISE
        | CONTROLLED_DISC
        | SHRINKING_BOUNDS
        | DECOY
        | DRILL_DISC;
}

/// LevelManager.powerupProbabilities (LevelManager.cs:73-89), in list order.
pub const POOL_ORDER: [u32; 14] = [
    pt::EXPLOSIVE_DISC,
    pt::MULTI_DISC,
    pt::TELEPORT_DISC,
    pt::FIRE_DISC,
    pt::SLIME_DISC,
    pt::MOVE_FASTER,
    pt::DASH_THROUGH_WALLS,
    pt::DISGUISE,
    pt::EXTRA_DISC,
    pt::SHIELD,
    pt::CONTROLLED_DISC,
    pt::SHRINKING_BOUNDS,
    pt::DECOY,
    pt::DRILL_DISC,
];

const NAMES: [(u32, &str, &str); 16] = [
    (pt::MOVE_FASTER, "MoveFaster", "caffeinated"),
    (pt::DASH_THROUGH_WALLS, "DashThroughWalls", "dash_through_walls"),
    (pt::REVERSE_INPUTS, "ReverseInputs", "reverse_inputs"),
    (pt::SHIELD, "Shield", "shield"),
    (pt::EXPLOSIVE_DISC, "ExplosiveDisc", "explosive"),
    (pt::MULTI_DISC, "MultiDisc", "multi_disc"),
    (pt::TELEPORT_DISC, "TeleportDisc", "teleport_disc"),
    (pt::FIRE_DISC, "FireDisc", "fire_disc"),
    (pt::EXTRA_DISC, "ExtraDisc", "extra_boomerang"),
    (pt::SLIME_DISC, "SlimeDisc", "slime_disc"),
    (pt::DISGUISE, "Disguise", "disguise"),
    (pt::TIME_IMMUNE, "TimeImmune", "time_immune"),
    (pt::CONTROLLED_DISC, "ControlledDisc", "controlled_disc"),
    (pt::SHRINKING_BOUNDS, "ShrinkingBounds", "shrinking_bounds"),
    (pt::DECOY, "Decoy", "decoy"),
    (pt::DRILL_DISC, "DrillDisc", "drill_disc"),
];

/// Game enum name ("MultiDisc") of a single flag; "None" for 0 / unknown.
pub fn pt_name(bit: u32) -> &'static str {
    NAMES.iter().find(|n| n.0 == bit).map(|n| n.1).unwrap_or("None")
}

/// Accepts the game's enum name (any case) or the sim's older snake_case name.
pub fn pt_from_name(name: &str) -> Option<u32> {
    NAMES
        .iter()
        .find(|n| n.1.eq_ignore_ascii_case(name) || n.2 == name)
        .map(|n| n.0)
}

pub fn pt_names_of_mask(mask: u32) -> Vec<&'static str> {
    NAMES.iter().filter(|n| mask & n.0 != 0).map(|n| n.1).collect()
}

/// The five powerups the sim modelled before this module; their `Player.powerups[k]` bools stay
/// the fields the physics (and obs v1/v2) read.
fn legacy_kind(bit: u32) -> Option<PowerUpKind> {
    match bit {
        pt::SHIELD => Some(PowerUpKind::Shield),
        pt::MOVE_FASTER => Some(PowerUpKind::Caffeinated),
        pt::EXTRA_DISC => Some(PowerUpKind::ExtraBoomerang),
        pt::EXPLOSIVE_DISC => Some(PowerUpKind::Explosive),
        pt::DASH_THROUGH_WALLS => Some(PowerUpKind::DashThroughWalls),
        _ => None,
    }
}

pub fn pt_of_legacy(kind: PowerUpKind) -> u32 {
    match kind {
        PowerUpKind::Shield => pt::SHIELD,
        PowerUpKind::Caffeinated => pt::MOVE_FASTER,
        PowerUpKind::ExtraBoomerang => pt::EXTRA_DISC,
        PowerUpKind::Explosive => pt::EXPLOSIVE_DISC,
        PowerUpKind::DashThroughWalls => pt::DASH_THROUGH_WALLS,
    }
}

/// UnityEngine.Random: xorshift128 (the recorder stores its 4-word state every tick).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnityRng {
    pub s: [u32; 4],
}

impl UnityRng {
    /// Random.InitState(seed).
    pub fn from_seed(seed: u32) -> Self {
        let mut s = [seed, 0, 0, 0];
        for i in 1..4 {
            s[i] = s[i - 1].wrapping_mul(1812433253).wrapping_add(1);
        }
        Self { s }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut t = self.s[0];
        t ^= t << 11;
        t ^= t >> 8;
        self.s[0] = self.s[1];
        self.s[1] = self.s[2];
        self.s[2] = self.s[3];
        self.s[3] = self.s[3] ^ (self.s[3] >> 19) ^ t;
        self.s[3]
    }

    /// Random.value: 23 random bits over 2^23 - 1, so both 0 and 1 are reachable.
    #[inline]
    pub fn value(&mut self) -> f32 {
        (self.next_u32() & 0x007F_FFFF) as f32 * (1.0 / 8_388_607.0)
    }

    /// Random.Range(float, float): note the blend runs max -> min as the raw value rises.
    #[inline]
    pub fn range_f(&mut self, min: f32, max: f32) -> f32 {
        let t = self.value();
        min * t + (1.0 - t) * max
    }

    /// Random.Range(int, int), max exclusive; no draw when min == max.
    #[inline]
    pub fn range_i(&mut self, min: i32, max: i32) -> i32 {
        if min < max {
            min + (self.next_u32() % (max - min) as u32) as i32
        } else if min > max {
            min - (self.next_u32() % (min - max) as u32) as i32
        } else {
            min
        }
    }

    /// Chance.PercentageTrue (Chance.cs:9-16): `Random.Range(0, 100) <= probability`.
    #[inline]
    pub fn percentage_true(&mut self, probability: f32) -> bool {
        self.range_i(0, 100) as f32 <= probability
    }
}

/// Player.activePowerup / powerupHistory / powerupTimer.
#[derive(Debug, Clone, Default)]
pub struct PlayerPowerups {
    /// Player.activePowerup (PowerupType flags).
    pub bits: u32,
    /// Player.powerupHistory, oldest first; holds 4 only inside StartPowerup, before the eviction.
    pub hist: [u32; 4],
    pub hist_len: u8,
    /// Player.powerupTimer / isPowerupTimerOn (the ReverseInputs countdown).
    pub timer: f32,
    pub timer_on: bool,
    /// ReverseInputs as of this player's last FixedUpdate: Actor.inputMove keeps the sign it got
    /// there (Player.cs:1106, 1327-1331), which is what the next Update's dash / aim read.
    pub rev_prev: bool,
    /// Slime / freeze state and mini-disc counters (powerups_disc.rs).
    pub ice: super::powerups_disc::PlayerIce,
    /// Last synced values of the legacy mirror fields (Shield, MoveFaster, ExtraDisc, Explosive,
    /// DashThroughWalls, Fire), so a direct write to them by older code is noticed and adopted.
    seen: [bool; 6],
}

impl PlayerPowerups {
    #[inline]
    pub fn has(&self, bit: u32) -> bool {
        self.bits & bit == bit && bit != 0
    }

    fn hist_push(&mut self, bit: u32) {
        if (self.hist_len as usize) < self.hist.len() {
            self.hist[self.hist_len as usize] = bit;
            self.hist_len += 1;
        }
    }

    /// List.Remove: first occurrence only.
    fn hist_remove(&mut self, bit: u32) {
        let n = self.hist_len as usize;
        if let Some(k) = self.hist[..n].iter().position(|&h| h == bit) {
            for j in k + 1..n {
                self.hist[j - 1] = self.hist[j];
            }
            self.hist_len -= 1;
        }
    }

    pub fn history(&self) -> &[u32] {
        &self.hist[..self.hist_len as usize]
    }
}

const LEGACY_BITS: [u32; 5] = [
    pt::SHIELD,
    pt::MOVE_FASTER,
    pt::EXTRA_DISC,
    pt::EXPLOSIVE_DISC,
    pt::DASH_THROUGH_WALLS,
];

impl Player {
    #[inline]
    pub fn has_pw(&self, bit: u32) -> bool {
        self.pw.has(bit)
    }

    fn pw_legacy_now(&self) -> [bool; 6] {
        let mut v = [false; 6];
        for (k, &bit) in LEGACY_BITS.iter().enumerate() {
            v[k] = self.powerups[legacy_kind(bit).unwrap() as usize];
        }
        v[5] = self.has_fire_powerup;
        v
    }

    /// Write the legacy mirror (`powerups[..]`, `powerup_stack`, `has_fire_powerup`) from
    /// `pw`. `powerups[Shield]` is Player.IsShielded, which outlives the Shield flag when the
    /// history evicts it (Player.cs:2981-2985 clears only activePowerup), so it is not written here.
    pub fn pw_sync_legacy(&mut self) {
        for &bit in &LEGACY_BITS[1..] {
            self.powerups[legacy_kind(bit).unwrap() as usize] = self.pw.bits & bit != 0;
        }
        self.has_fire_powerup = self.pw.bits & pt::FIRE_DISC != 0;
        let mut n = 0usize;
        self.powerup_stack = [0; 3];
        for i in 0..self.pw.hist_len as usize {
            if let Some(k) = legacy_kind(self.pw.hist[i]) {
                if n < 3 {
                    self.powerup_stack[n] = k as u8;
                    n += 1;
                }
            }
        }
        self.powerup_count = n as u8;
        self.pw.seen = self.pw_legacy_now();
    }

    /// Older code (parity loaders, tests) sets `powerups[k]` / `has_fire_powerup` directly;
    /// fold any such change into `pw` so both views agree.
    pub fn pw_adopt_legacy(&mut self) {
        let now = self.pw_legacy_now();
        if now == self.pw.seen {
            return;
        }
        let bits6 = [
            pt::SHIELD,
            pt::MOVE_FASTER,
            pt::EXTRA_DISC,
            pt::EXPLOSIVE_DISC,
            pt::DASH_THROUGH_WALLS,
            pt::FIRE_DISC,
        ];
        for k in 0..6 {
            if now[k] == self.pw.seen[k] {
                continue;
            }
            let bit = bits6[k];
            if now[k] {
                if self.pw.bits & bit == 0 {
                    self.pw.bits |= bit;
                    if self.pw.hist_len < 3 {
                        self.pw.hist_push(bit);
                    }
                }
            } else {
                self.pw.bits &= !bit;
                self.pw.hist_remove(bit);
            }
        }
        self.pw.seen = now;
    }

    /// The player-local part of Player.StartPowerup (Player.cs:2894-2986). ShrinkingBounds acts on
    /// the level and is handled by `SimWorld::pw_start_powerup`. Returns true if the flag was new.
    pub fn pw_start_powerup(&mut self, power: u32, extra_max_booms: u8) -> bool {
        self.pw_adopt_legacy();
        let had = self.pw.has(power);
        match power {
            pt::MOVE_FASTER
            | pt::DASH_THROUGH_WALLS
            | pt::EXPLOSIVE_DISC
            | pt::MULTI_DISC
            | pt::TELEPORT_DISC
            | pt::DISGUISE
            | pt::CONTROLLED_DISC
            | pt::DRILL_DISC
            | pt::DECOY => {
                if !had {
                    self.pw.bits |= power;
                    self.pw.hist_push(power);
                }
            }
            pt::FIRE_DISC => {
                if !had {
                    self.pw.bits |= power;
                    self.pw.hist_push(power);
                    if self.pw.has(pt::SLIME_DISC) {
                        self.pw.hist_remove(pt::SLIME_DISC);
                        self.pw.bits &= !pt::SLIME_DISC;
                    }
                }
            }
            pt::SLIME_DISC => {
                if !had {
                    self.pw.bits |= power;
                    if self.pw.has(pt::FIRE_DISC) {
                        self.pw.hist_remove(pt::FIRE_DISC);
                        self.pw.bits &= !pt::FIRE_DISC;
                    }
                    self.pw.hist_push(power);
                }
            }
            pt::REVERSE_INPUTS => {
                // StartReverseInputsTimer(6f)
                self.pw.bits |= pt::REVERSE_INPUTS;
                self.pw.timer = 6.0;
                self.pw.timer_on = true;
            }
            pt::SHIELD => {
                if !had {
                    self.pw.hist_push(power);
                    self.pw_start_shield();
                }
            }
            pt::EXTRA_DISC => {
                // PickUpDisc(null) when pendingDiscs + HasDiscs < 2
                if self.max_boomerangs < extra_max_booms {
                    self.max_boomerangs = extra_max_booms;
                }
                if self.pending_discs + self.boomerangs_held < 2 {
                    self.boomerangs_held += 1;
                }
                if !had {
                    self.pw.bits |= power;
                    self.pw.hist_push(power);
                }
            }
            _ => {}
        }
        // maxActivePowerups = 3 (Player.cs:231): the oldest entry loses its flag.
        if !had && self.pw.hist_len > 3 {
            let old = self.pw.hist[0];
            self.pw.bits &= !old;
            self.pw.hist_remove(old);
        }
        self.pw_sync_legacy();
        !had
    }

    /// Player.StartShield (Player.cs:3054-3065): no history entry by itself.
    pub fn pw_start_shield(&mut self) {
        self.pw.bits |= pt::SHIELD;
        self.powerups[PowerUpKind::Shield as usize] = true;
        if self.is_on_fire {
            self.is_on_fire = false;
            self.burn_timer = 0.0;
        }
        self.pw.seen = self.pw_legacy_now();
    }

    /// Player.StopShield (Player.cs:3067-3080). Returns whether a shield was up.
    pub fn pw_stop_shield(&mut self) -> bool {
        let was = self.powerups[PowerUpKind::Shield as usize];
        self.pw.bits &= !pt::SHIELD;
        self.pw.hist_remove(pt::SHIELD);
        self.powerups[PowerUpKind::Shield as usize] = false;
        self.pw_sync_legacy();
        was
    }

    /// Player.StopTemporaryPowerups (Player.cs:2988-2999): on Init and on death.
    pub fn pw_stop_temporary(&mut self) {
        self.pw.bits &= !(pt::REVERSE_INPUTS | pt::TIME_IMMUNE);
        self.pw.timer = 0.0;
    }

    /// Player.RunReverseInputsTimer (Player.cs:3025-3046), once per Update.
    pub fn pw_run_reverse_timer(&mut self, update_dt: f32) {
        if self.pw.timer_on {
            if self.pw.timer > 0.0 {
                self.pw.timer -= update_dt * self.time_scaler;
                return;
            }
            self.pw.timer = 0.0;
            self.pw.timer_on = false;
            self.pw.bits &= !pt::REVERSE_INPUTS;
        } else {
            self.pw.timer = 0.0;
        }
    }

    /// Names for the viewer: history first (pickup order), then flags that have no history entry.
    pub fn pw_active_names(&self) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        let mut listed = 0u32;
        for &h in self.pw.history() {
            if self.pw.bits & h != 0 || (h == pt::SHIELD && self.powerups[PowerUpKind::Shield as usize]) {
                out.push(pt_name(h));
                listed |= h;
            }
        }
        for n in NAMES.iter() {
            if self.pw.bits & n.0 != 0 && listed & n.0 == 0 {
                out.push(n.1);
            }
        }
        out
    }
}

/// What a player carries from one round into the next (GameManager.cs:1821 only resets powerups
/// at roundNumber == 0; Player.Init runs StopTemporaryPowerups every round).
#[derive(Debug, Clone, Default)]
pub struct PlayerCarry {
    pub bits: u32,
    pub hist: Vec<u32>,
    pub shielded: bool,
}

/// LevelManager's powerup bookkeeping. The first block lives for a whole match, the second is
/// recomputed when a level loads.
#[derive(Debug, Clone)]
pub struct PowerupMatch {
    /// false (default): every reset() starts from the same typical mid-match state with clean
    /// players, so independent episodes still see books. true: reset() is the next round of one
    /// match (matchIndex++, pickups so far, pool, and each player's powerups carry over).
    pub persist: bool,
    /// MatchSettings.availablePowerups.
    pub available: u32,
    /// MatchSettings.powerupSpawnFrequency: 0 Slow, 1 Normal, 2 Fast.
    pub frequency: u8,
    /// LevelManager.matchIndex after this round's increment (1 in the first round of a match).
    pub match_index: i32,
    pub last_index_before_spawn: i32,
    pub collected_so_far: i32,
    pub possible: Vec<u32>,
    pub removed: VecDeque<u32>,

    pub spawn_delay: f32,
    pub threshold: f32,
    pub spawned_this_round: i32,
    pub attempts_this_round: i32,
    pub time_of_last_attempt: f32,
    pub spawn_point: (f32, f32),
    /// LevelManager.levelBoundaryOwner: set by a ShrinkingBounds pickup, cleared on level load.
    pub boundary_owner: Option<u8>,
    /// Replay harness: the next pickup gives this power instead of a roll (0 = roll).
    pub forced_power: u32,
    /// Powerup.powerupState == Collected, and the 0.2 s DestroyAfterDelay that follows.
    pub book_collected: [bool; MAX_BOOKS],
    pub book_destroy_timer: [f32; MAX_BOOKS],
    /// Bit i: player i's PickupCollider overlapped the book at the previous physics step.
    pub book_touch: [u8; MAX_BOOKS],
    /// Moving walls each book touched last step (bit k: k-th sliding wall, then the spinners), and the
    /// moving floor it rides.
    pub book_wall_touch: [u64; MAX_BOOKS],
    pub book_floor: [Option<u8>; MAX_BOOKS],
    pub rng: UnityRng,
}

/// Default episode: round 10 of a normal match (threshold (10 - 4) * 0.35 * 4 = 8.4 with four
/// or more players), with pickups so far set two short of it (see `pw_round_reset`).
pub const DEFAULT_MATCH_INDEX: i32 = 10;

impl PowerupMatch {
    pub fn new() -> Self {
        let mut m = Self {
            persist: false,
            available: pt::ALL,
            frequency: 1,
            match_index: 0,
            last_index_before_spawn: 4,
            collected_so_far: 0,
            possible: Vec::new(),
            removed: VecDeque::new(),
            spawn_delay: 4.0,
            threshold: 0.0,
            spawned_this_round: 0,
            attempts_this_round: 0,
            time_of_last_attempt: f32::MAX,
            spawn_point: (0.0, 0.0),
            boundary_owner: None,
            forced_power: 0,
            book_collected: [false; MAX_BOOKS],
            book_destroy_timer: [0.0; MAX_BOOKS],
            book_touch: [0; MAX_BOOKS],
            book_wall_touch: [0; MAX_BOOKS],
            book_floor: [None; MAX_BOOKS],
            rng: UnityRng::from_seed(1),
        };
        m.start_match(false);
        m
    }

    /// LevelManager.BuildMatchPlaylist (LevelManager.cs:271-281) + BuildPossiblePowerups.
    pub fn start_match(&mut self, rematch: bool) {
        self.match_index = 0;
        self.collected_so_far = 0;
        self.last_index_before_spawn = if rematch { 1 } else { 4 };
        self.build_possible();
    }

    /// LevelManager.BuildPossiblePowerups for a DeathMatch with one life (LevelManager.cs:1181-1231).
    pub fn build_possible(&mut self) {
        self.possible = POOL_ORDER.iter().copied().filter(|&p| self.available & p == p).collect();
        self.removed.clear();
    }

    fn set_default_mid_match(&mut self) {
        self.start_match(false);
        self.match_index = DEFAULT_MATCH_INDEX - 1;
    }

    /// The level-load block of LevelManager (LevelManager.cs:452-516, 539) for `n` players + bots.
    pub fn load_level(&mut self, n_players: usize) {
        self.match_index += 1;
        let n5 = n_players.min(5) as f32;
        let n4 = n_players.min(4) as f32;
        self.spawn_delay = 8.0 / (n5 * 0.5);
        self.spawned_this_round = 0;
        self.attempts_this_round = 0;
        self.time_of_last_attempt = f32::MAX;
        self.threshold = (self.match_index - self.last_index_before_spawn) as f32 * 0.35 * n4;
        // integer division in the source: (possible.Count + removed.Count) / 10
        let frac = ((self.possible.len() + self.removed.len()) / 10) as f32;
        self.threshold *= frac.clamp(0.38, 1.0);
        match self.frequency {
            0 => {
                self.threshold *= 0.8;
                self.spawn_delay *= 1.5;
            }
            2 => {
                self.threshold *= 1.33;
                self.spawn_delay *= 0.75;
                self.last_index_before_spawn = 1;
            }
            _ => {}
        }
        self.boundary_owner = None;
        self.book_collected = [false; MAX_BOOKS];
        self.book_destroy_timer = [0.0; MAX_BOOKS];
        self.book_touch = [0; MAX_BOOKS];
        self.book_wall_touch = [0; MAX_BOOKS];
        self.book_floor = [None; MAX_BOOKS];
    }

    /// LevelManager.CyclePossiblePowerups (LevelManager.cs:1299-1310). A power that is not in the
    /// pool (the ReverseInputs curse, a duplicate from the fallback roll) is still queued, and
    /// re-enters the pool four pickups later.
    pub fn cycle_possible(&mut self, power: u32) {
        if self.possible.len() > 4 {
            if let Some(k) = self.possible.iter().position(|&p| p == power) {
                self.possible.remove(k);
            }
            self.removed.push_back(power);
            if self.removed.len() > 4 {
                let back = self.removed.pop_front().unwrap();
                self.possible.push(back);
            }
        }
    }
}

/// Powerup.prefab CircleCollider2D radius (world units).
pub const BOOK_RADIUS_WU: f32 = 1.0;
/// Disc collider radius on the Collectables layer (world units).
const DISC_COLLIDER_RADIUS_WU: f32 = 0.7125;

impl SimWorld {
    /// Arena-frame vector of `R^-1 * box_center` in world units: a world position is
    /// box_center + R * (p * d), and the game's rule works on the world position.
    fn pw_box_center_arena_wu(&self) -> (f32, f32) {
        let a = (-self.arena.box_rot_deg).to_radians();
        let (s, c) = a.sin_cos();
        let (bx, by) = (self.arena.box_center_wu[0], self.arena.box_center_wu[1]);
        (bx * c - by * s, bx * s + by * c)
    }

    /// reset() hook, before the players are rebuilt.
    pub fn pw_stash_players(&self) -> Vec<PlayerCarry> {
        self.players
            .iter()
            .map(|p| PlayerCarry {
                bits: p.pw.bits,
                hist: p.pw.history().to_vec(),
                shielded: p.powerups[PowerUpKind::Shield as usize],
            })
            .collect()
    }

    /// reset() hook, after the players are rebuilt: load the level's powerup state.
    pub fn pw_round_reset(&mut self, carry: Vec<PlayerCarry>) {
        if !self.pm.persist {
            self.pm.set_default_mid_match();
        } else if self.pm.match_index > 0 {
            // GameManager.cs:1821: powerups survive unless this is round 0 of the match
            let extra_max = self.constants.powerups.extra_boomerang.max_boomerangs;
            let delay = self.constants.competition_rules.combat_delay_at_start_s;
            for (i, c) in carry.iter().enumerate().take(self.active_players.min(NUM_PLAYERS)) {
                self.pw_apply_carry(i, c, extra_max, delay);
            }
        }
        self.pm.load_level(self.active_players);
        if !self.pm.persist {
            // leave room for the per-round maximum of two books, whatever the player count
            self.pm.collected_so_far = (self.pm.threshold.ceil() as i32 - 2).max(1);
        }
        // Its own generator, seeded from the episode seed without touching `self.rng`, so the
        // rest of the sim draws exactly what it drew before this module existed.
        let s = self.seed;
        self.pm.rng = UnityRng::from_seed((s as u32) ^ ((s >> 32) as u32) ^ 0x9E37_79B9);
        // LevelManager.StartSpawningPowerups (LevelManager.cs:601-604, from GameManager.cs:1971):
        // the whole clock value is scaled by 0.66, so with any realistic TimeKeeper time the first
        // attempt is due on the first Update of the round.
        let now = self.keeper_time;
        self.pm.time_of_last_attempt = (now + self.pm.spawn_delay * self.pm.rng.range_f(0.0, 0.5)) * 0.66;
    }

    pub fn pw_apply_carry(&mut self, i: usize, c: &PlayerCarry, extra_max: u8, combat_delay: f32) {
        let p = &mut self.players[i];
        // Player.Init: StopTemporaryPowerups()
        p.pw.bits = c.bits & !(pt::REVERSE_INPUTS | pt::TIME_IMMUNE);
        p.pw.hist = [0; 4];
        p.pw.hist_len = 0;
        for &h in c.hist.iter().take(4) {
            p.pw.hist_push(h);
        }
        p.powerups[PowerUpKind::Shield as usize] = c.shielded;
        p.pw_sync_legacy();
        // Player.SpawnIn: RespawnDisc(combatDelayAtStart, ExtraDisc ? 2 : 1) (Player.cs:1088)
        if p.pw.has(pt::EXTRA_DISC) {
            p.max_boomerangs = p.max_boomerangs.max(extra_max);
            if combat_delay > 0.0 {
                p.schedule_disc_respawn(combat_delay);
            } else {
                p.boomerangs_held = 2;
            }
        }
    }

    /// Start-of-step hook: the previous physics step's pickup callbacks, then the Update phase
    /// (reverse-input timers, book lifetime, the spawn attempt).
    pub fn pw_update_phase(&mut self, update_dt: f32) {
        self.pw_pickup_callbacks();
        if self.update_dt >= 0.0 && update_dt <= 0.0 {
            return; // no Update() ran before this FixedUpdate
        }
        for i in 0..NUM_PLAYERS {
            self.players[i].pw_adopt_legacy();
            if self.players[i].alive {
                self.players[i].pw_run_reverse_timer(update_dt);
            }
        }
        self.pwd_update_phase(update_dt);
        if !self.powerups_enabled {
            return;
        }
        // Powerup.DestroyAfterDelay (0.2 s) and Powerup.Update (outside the level's initial box)
        let b = self.arena.bounds.clone();
        for k in 0..MAX_BOOKS {
            if !self.books[k].active {
                continue;
            }
            if self.pm.book_collected[k] {
                self.pm.book_destroy_timer[k] -= update_dt;
                if self.pm.book_destroy_timer[k] <= 0.0 {
                    self.pw_destroy_book(k);
                }
                continue;
            }
            let (x, y) = (self.books[k].x, self.books[k].y);
            if !(x < b.max_x && x > b.min_x && y < b.max_y && y > b.min_y) {
                self.pw_destroy_book(k);
            }
        }
        // LevelManager.Update (LevelManager.cs:146-150)
        if self.done || self.pm.available == pt::NONE {
            return;
        }
        let now = self.keeper_time + update_dt;
        if now - self.pm.time_of_last_attempt > self.pm.spawn_delay {
            self.pw_attempt_spawn();
            self.pm.time_of_last_attempt = now + self.pm.spawn_delay * self.pm.rng.range_f(0.0, 0.5);
        }
    }

    pub fn pw_destroy_book(&mut self, k: usize) {
        self.books[k] = PowerUpBook::empty();
        self.pm.book_collected[k] = false;
        self.pm.book_destroy_timer[k] = 0.0;
        self.pm.book_touch[k] = 0;
        self.pm.book_wall_touch[k] = 0;
        self.pm.book_floor[k] = None;
    }

    /// The floor under these books is gone (Powerup.FallInHazard).
    pub fn pw_books_fall(&mut self, floor: &crate::config::Shape) {
        for k in 0..MAX_BOOKS {
            if self.books[k].active && crate::geom::point_in_shape(self.books[k].x, self.books[k].y, floor) {
                self.pw_destroy_book(k);
            }
        }
    }

    /// Powerup.OnTriggerEnter2D / OnTriggerStay2D: a wall sliding towards the book or a spinner that
    /// reaches it breaks it; one lying on a moving floor rides along.
    fn pw_book_movers(&mut self, k: usize) {
        let (x, y) = (self.books[k].x, self.books[k].y);
        self.pm.book_floor[k] = (0..self.floors.len())
            .find(|&i| self.on_floor(i, x, y))
            .map(|i| i as u8);
        let reach = (BOOK_RADIUS_WU + 0.01) / self.world_scale();
        let touches = |w: usize| signed_distance_shape(x, y, &self.arena.solid_walls[w]).0 < reach;
        let (mut now, mut broken) = (0u64, false);
        let before = self.pm.book_wall_touch[k];
        for (m, st) in self.moving_walls.iter().enumerate() {
            let w = self.arena.moving_walls[m].wall_index;
            if touches(w) {
                now |= 1 << m;
                let (cx, cy) = self.arena.solid_walls[w].center().unwrap_or((x, y));
                broken |= before & (1 << m) == 0
                    && st.phase == crate::state::WallPhase::Moving
                    && st.vel.0 * (x - cx) + st.vel.1 * (y - cy) > 0.0;
            }
        }
        for (r, def) in self.arena.rotators.iter().enumerate() {
            if touches(def.wall_index) {
                let bit = 1u64 << (self.moving_walls.len() + r);
                now |= bit;
                broken |= before & bit == 0;
            }
        }
        for (i, def) in self.arena.path_movers.iter().enumerate() {
            if touches(def.wall_index) {
                let bit = 1u64 << (self.moving_walls.len() + self.arena.rotators.len() + i);
                now |= bit;
                let st = &self.paths[i];
                broken |= before & bit == 0 && st.vel.0 * (x - st.x) + st.vel.1 * (y - st.y) > 0.0;
            }
        }
        self.pm.book_wall_touch[k] = now;
        if broken {
            self.pw_destroy_book(k);
        }
    }

    /// LevelManager.AttemptToSpawnPowerup (LevelManager.cs:1080-1112).
    fn pw_attempt_spawn(&mut self) {
        let on_map = self.books.iter().filter(|b| b.active).count();
        let max_on_map = self.constants.powerups.max_books_on_map.min(MAX_BOOKS);
        let standing = self.players.iter().filter(|p| p.alive).count();
        // `powerupsSpawnedThisRound > MatchSettings.playersHaveLives` with one life
        if self.pm.collected_so_far as f32 >= self.pm.threshold
            || on_map >= max_on_map
            || standing <= 1
            || self.pm.spawned_this_round > 1
            || self.pm.attempts_this_round > 6
        {
            return;
        }
        if self.pm.possible.len() < 4 && self.pm.available != pt::REVERSE_INPUTS {
            let n = self.pm.possible.len();
            let all_full = (0..self.active_players.min(NUM_PLAYERS))
                .all(|i| self.players[i].pw.hist_len as usize >= n);
            if all_full {
                return;
            }
        }
        if let Some((x, y)) = self.pw_find_spawn_point() {
            if self.pm.rng.percentage_true(100.0) {
                if let Some(slot) = self.books.iter().position(|b| !b.active) {
                    let id = self.next_book_id;
                    self.next_book_id += 1;
                    self.books[slot] = PowerUpBook {
                        active: true,
                        id,
                        x,
                        y,
                        ..PowerUpBook::empty()
                    };
                    self.pm.book_collected[slot] = false;
                    self.pm.book_destroy_timer[slot] = 0.0;
                    self.pm.book_touch[slot] = 0;
                    self.pm.spawn_point = (x, y);
                    self.pm.spawned_this_round += 1;
                }
            }
        }
        self.pm.attempts_this_round += 1;
    }

    /// GameManager.GetPlayerWithMostPowerups(livingPlayersOnly: true) (GameManager.cs:3629-3655).
    fn pw_player_with_most_powerups(&mut self) -> usize {
        let n = self.active_players.min(NUM_PLAYERS);
        let mut best = 0u32;
        let mut list: Vec<usize> = Vec::with_capacity(n);
        for i in 0..n {
            if !self.players[i].alive {
                continue;
            }
            let c = self.players[i].pw.bits.count_ones();
            if c == best {
                list.push(i);
            } else if c > best {
                list.clear();
                list.push(i);
                best = c;
            }
        }
        if list.is_empty() {
            list.push(self.pm.rng.range_i(0, n as i32) as usize);
        }
        let k = self.pm.rng.range_i(0, list.len() as i32) as usize;
        list[k]
    }

    /// LevelManager.FindSuitablePowerupSpawnPoint (LevelManager.cs:1114-1128): the quadrant
    /// opposite (through the world origin) the living player who holds the most powerups.
    fn pw_find_spawn_point(&mut self) -> Option<(f32, f32)> {
        let d = self.world_scale();
        let who = self.pw_player_with_most_powerups();
        let (cax, cay) = self.pw_box_center_arena_wu();
        // transform.position in an Update is the InterpolatedTransform pose, and `.normalized`
        // is 3-D with the player at z = -0.25 (full-state recordings: 7 round-start books to
        // 3e-6 wu with z, 5e-4..2e-3 without; a mid-round book sits at lerp factor 0.57).
        let p = &self.players[who];
        let (ix, iy) = if self.interp_factor < 1.0 {
            let a = self.interp_factor.clamp(0.0, 1.0);
            (p.prev_x + (p.x - p.prev_x) * a, p.prev_y + (p.y - p.prev_y) * a)
        } else {
            (p.x, p.y)
        };
        let wx = ix * d + cax;
        let wy = iy * d + cay;
        let mag = (wx * wx + wy * wy + 0.25 * 0.25).sqrt();
        let (vx, vy) = if mag > 1e-5 { (-wx / mag, -wy / mag) } else { (0.0, 0.0) };
        let lb = self.live_bounds.clone();
        let (size_x, size_y) = (lb.width() * d, lb.height() * d);
        let (cx, cy) = (0.5 * (lb.min_x + lb.max_x), 0.5 * (lb.min_y + lb.max_y));
        for _ in 0..20 {
            let lx = self.pm.rng.range_f(3.0, size_x * 0.5 - 3.0) * vx;
            let ly = self.pm.rng.range_f(3.0, size_y * 0.5 - 3.0) * vy;
            let (x, y) = (cx + lx / d, cy + ly / d);
            if self.pw_is_spawn_point_clear(x, y) {
                return Some((x, y));
            }
        }
        None
    }

    /// LevelManager.IsSpawnPointClear (LevelManager.cs:1164-1179).
    pub fn pw_is_spawn_point_clear(&self, x: f32, y: f32) -> bool {
        let d = self.world_scale();
        if self.hazard_contact_points(x, y, 3.0 / d, true) > 0 {
            return false;
        }
        // powerupSpawnAvoidLayersClose (Obstacle), radius 3
        if self.overlaps_any_solid_or_prop(x, y, 3.0 / d) {
            return false;
        }
        // powerupSpawnAvoidLayersFar (Player, Collectables = dropped discs), radius 8
        let far = 8.0 / d;
        let pr = self.constants.movement.player_radius;
        for p in self.players.iter() {
            if p.alive {
                let (dx, dy) = (p.x - x, p.y - y);
                if dx * dx + dy * dy < (far + pr) * (far + pr) {
                    return false;
                }
            }
        }
        let dr = DISC_COLLIDER_RADIUS_WU / d;
        for b in self.boomerangs.iter() {
            if b.active && b.state == BoomerangState::Dropped {
                let (dx, dy) = (b.x - x, b.y - y);
                if dx * dx + dy * dy < (far + dr) * (far + dr) {
                    return false;
                }
            }
        }
        true
    }

    /// LevelManager.IsShrinkingBoundsPowerupAllowed (LevelManager.cs:1282-1297), DeathMatch.
    fn pw_shrink_allowed(&self) -> bool {
        !self.sd_shrinking && !self.sd_shrink_started
    }

    /// LevelManager.SelectRandomPower (LevelManager.cs:1233-1280), rolled when a book is picked up.
    pub fn pw_select_random_power(&mut self, p_idx: usize) -> u32 {
        if self.pm.available == pt::REVERSE_INPUTS {
            return pt::REVERSE_INPUTS;
        }
        if self.pm.forced_power != 0 {
            let power = std::mem::take(&mut self.pm.forced_power);
            if power != pt::REVERSE_INPUTS {
                self.pm.collected_so_far += 1;
            }
            return power;
        }
        let shrink_ok = self.pw_shrink_allowed();
        let (bits, discs) = {
            let p = &self.players[p_idx];
            (p.pw.bits, p.boomerangs_held as i32 + p.pending_discs as i32)
        };
        let mut power = pt::NONE;
        let mut useful: Vec<u32> = self.pm.possible.clone();
        while !useful.is_empty() {
            power = useful[self.pm.rng.range_i(0, useful.len() as i32) as usize];
            let useless = bits & power == power
                || (power == pt::EXTRA_DISC && discs > 1)
                || (power == pt::SLIME_DISC && bits & pt::FIRE_DISC != 0);
            if !useless && (power != pt::SHRINKING_BOUNDS || shrink_ok) {
                break;
            }
            let k = useful.iter().position(|&u| u == power).unwrap();
            useful.remove(k);
        }
        if useful.is_empty() {
            let n = self.pm.possible.len() as i32;
            if n == 0 {
                return pt::NONE;
            }
            let mut num = self.pm.rng.range_i(0, n);
            power = self.pm.possible[num as usize];
            if power == pt::SHRINKING_BOUNDS && shrink_ok {
                num = (num + self.pm.rng.range_i(0, n - 2)).rem_euclid(n);
                power = self.pm.possible[num as usize];
            }
        }
        // the ReverseInputs curse: 5 % + 0.25 % per flag the player holds; it does not count as a pickup
        let flags = bits.count_ones() as f32;
        if self.pm.collected_so_far > 0
            && self.pm.available & pt::REVERSE_INPUTS != 0
            && self.pm.rng.percentage_true(5.0 + flags * 0.25)
        {
            power = pt::REVERSE_INPUTS;
        } else {
            self.pm.collected_so_far += 1;
        }
        power
    }

    /// Player.StartPowerup (Player.cs:2894-2986) including the level-wide ShrinkingBounds.
    pub fn pw_start_powerup(&mut self, p_idx: usize, power: u32) {
        let extra_max = self.constants.powerups.extra_boomerang.max_boomerangs;
        if power == pt::SHRINKING_BOUNDS {
            let (x, y) = (self.players[p_idx].x, self.players[p_idx].y);
            self.pw_start_boundary_shrink(x, y, Some(p_idx as u8));
            return;
        }
        self.players[p_idx].pw_start_powerup(power, extra_max);
    }

    /// LevelManager.StartShrinkingLevelBoundary(targetPos, showMarker, boundaryOwner)
    /// (LevelManager.cs:746-786) on the sim's existing sudden-death shrink state.
    pub fn pw_start_boundary_shrink(&mut self, tx: f32, ty: f32, owner: Option<u8>) {
        let d = self.world_scale();
        self.sd_shrinking = true;
        self.sd_shrink_timer = 0.0;
        self.sd_start_bounds = self.live_bounds.clone();
        let start_w_wu = self.sd_start_bounds.width() * d;
        self.sd_shrink_duration = start_w_wu / LEVEL_BOUNDARY_SHRINK_SPEED_WU;
        // ClampPositionInBounds(targetPos, shrunkSize / 2): rotates the WORLD position about the
        // world origin and clamps it against level.box.size alone (LevelManager.cs:726-735).
        let half_wu = LEVEL_BOUNDARY_SHRUNK_WIDTH_WU * 0.5;
        let (cax, cay) = self.pw_box_center_arena_wu();
        let (bw, bh) = (self.arena.bounds.width() * d, self.arena.bounds.height() * d);
        let wx = (tx * d + cax).min(bw * 0.5 - half_wu).max(-bw * 0.5 + half_wu);
        let wy = (ty * d + cay).min(bh * 0.5 - half_wu).max(-bh * 0.5 + half_wu);
        let (cx, cy) = ((wx - cax) / d, (wy - cay) / d);
        let h = half_wu / d;
        self.sd_target_bounds = crate::config::Bounds {
            min_x: cx - h,
            max_x: cx + h,
            min_y: cy - h,
            max_y: cy + h,
        };
        self.pm.boundary_owner = owner;
    }

    /// Player.Die (Player.cs:3382-3388). Actor.killer defaults to the player itself (SetKiller(this),
    /// Player.cs:851, 3709), so a death nobody else is credited with (`None` here, or the victim's
    /// own id) goes to whoever started the shrinking boundary, for the rest of the round and
    /// whatever the cause. The owner's own death stays a self-kill.
    pub fn pw_credit_boundary_owner(&self, victim_idx: usize, killer_id: Option<u8>) -> Option<u8> {
        let own = killer_id.map_or(true, |k| k as usize == victim_idx);
        match self.pm.boundary_owner {
            Some(owner) if own && owner as usize != victim_idx => Some(owner),
            _ => killer_id,
        }
    }

    /// Player.Die: StopTemporaryPowerups (Player.cs:3504).
    pub fn pw_on_death(&mut self, victim_idx: usize) {
        self.players[victim_idx].pw_stop_temporary();
        self.pwd_on_death(victim_idx);
    }

    /// Player.CalculateWalk (Player.cs:1325-1333) flips Actor.inputMove in FixedUpdate.
    pub fn pw_fixed_act(&mut self, idx: usize, mut act: ParsedAction) -> ParsedAction {
        let rev = self.players[idx].pw.has(pt::REVERSE_INPUTS);
        self.players[idx].pw.rev_prev = rev;
        if rev {
            act.move_x = -act.move_x;
            act.move_y = -act.move_y;
        }
        act
    }

    /// Update-phase readers of Actor.inputMove (dash direction, aim) see the value the previous
    /// FixedUpdate left there.
    pub fn pw_update_act(&mut self, idx: usize, mut act: ParsedAction) -> ParsedAction {
        // PlayerInput.inputMove (raw stick): what a controlled disc follows
        self.players[idx].pw.ice.in_x = act.move_x;
        self.players[idx].pw.ice.in_y = act.move_y;
        if self.players[idx].pw.rev_prev {
            act.move_x = -act.move_x;
            act.move_y = -act.move_y;
        }
        act
    }

    /// Player.OnPickupColliderStay -> CollectPowerup (Player.cs:2544-2556, 2881-2892) and
    /// Powerup.GetCollected (Powerup.cs:242-258). Unity sends OnTriggerStay2D from the physics
    /// step AFTER the one that first found the overlap, so a book is taken one step after the
    /// pickup collider reaches it (old recordings: first overlap at tick k, book gone in the
    /// record of tick k+2; 38 of 38 pickups, radius between 2.6257 and 2.6286 wu). A book is
    /// consumed whatever the roll gives, including a power the player already has.
    pub fn pw_pickup_callbacks(&mut self) {
        if !self.powerups_enabled {
            return;
        }
        let pickup_r = self.constants.powerups.book_pickup_radius;
        for k in 0..MAX_BOOKS {
            if !self.books[k].active || self.pm.book_collected[k] {
                self.pm.book_touch[k] = 0;
                continue;
            }
            if !(self.moving_walls.is_empty() && self.rotators.is_empty() && self.floors.is_empty() && self.paths.is_empty() && self.turntables.is_empty()) {
                self.pw_book_movers(k);
                if !self.books[k].active {
                    continue;
                }
            }
            let (bx, by) = (self.books[k].x, self.books[k].y);
            let before = self.pm.book_touch[k];
            let mut now = 0u8;
            for p_idx in 0..NUM_PLAYERS {
                if !self.players[p_idx].alive || self.players[p_idx].no_body() {
                    continue;
                }
                let (dx, dy) = (self.players[p_idx].x - bx, self.players[p_idx].y - by);
                if (dx * dx + dy * dy).sqrt() <= pickup_r {
                    now |= 1 << p_idx;
                }
            }
            self.pm.book_touch[k] = now;
            let staying = now & before;
            if staying == 0 {
                continue;
            }
            let p_idx = staying.trailing_zeros() as usize;
            self.players[p_idx].pw_adopt_legacy();
            let power = self.pw_select_random_power(p_idx);
            self.pm.cycle_possible(power);
            self.pm.book_collected[k] = true;
            self.pm.book_destroy_timer[k] = 0.2;
            self.pw_start_powerup(p_idx, power);
            self.players[p_idx].powerups_picked += 1;
            self.players[p_idx].tick_pickups += 1;
            self.tick_stats[p_idx][STAT_PICKUPS] += 1;
            self.events.push(SimEvent {
                event_type: "powerup_pickup",
                tick: self.tick,
                killer_id: Some(p_idx as u8),
                victim_id: None,
                cause: Some(pt_snake(power)),
                x: bx,
                y: by,
            });
        }
    }

    /// Parity / debugging: LevelManager.IsSpawnPointClear at an arena position.
    pub fn pw_debug_query(&self, what: &str, x: f32, y: f32) -> f32 {
        match what {
            "spawn_clear" => self.pw_is_spawn_point_clear(x, y) as i32 as f32,
            "hazard_points" => self.hazard_contact_points(x, y, 3.0 / self.world_scale(), true) as f32,
            "obstacle_close" => self.overlaps_any_solid_or_prop(x, y, 3.0 / self.world_scale()) as i32 as f32,
            _ => f32::NAN,
        }
    }
}

/// snake_case name (the five older powerups keep the names their events always used).
pub fn pt_snake(bit: u32) -> &'static str {
    NAMES.iter().find(|n| n.0 == bit).map(|n| n.2).unwrap_or("none")
}

fn names_json(list: impl Iterator<Item = u32>) -> serde_json::Value {
    serde_json::Value::Array(list.map(|b| serde_json::Value::from(pt_name(b))).collect())
}

fn bits_from_json(v: &serde_json::Value) -> Result<Vec<u32>, String> {
    let arr = v.as_array().ok_or("expected a list of powerup names")?;
    arr.iter()
        .map(|n| {
            let s = n.as_str().ok_or("powerup names must be strings")?;
            pt_from_name(s).ok_or_else(|| format!("unknown powerup {s:?}"))
        })
        .collect()
}

impl SimWorld {
    /// Everything the powerup system keeps, as JSON (Python: `SimCore.powerup_state_json()`).
    /// The top level is the match state that outlives a round; `round` is this round's
    /// LevelManager bookkeeping (parity harness / debugging).
    pub fn pw_state_json(&self) -> String {
        use serde_json::json;
        let pm = &self.pm;
        let players: Vec<serde_json::Value> = (0..self.active_players.min(NUM_PLAYERS))
            .map(|i| {
                let p = &self.players[i];
                json!({
                    "active": pt_names_of_mask(p.pw.bits),
                    "history": names_json(p.pw.history().iter().copied()),
                    "shielded": p.powerups[PowerUpKind::Shield as usize],
                    "reverse_timer": p.pw.timer,
                })
            })
            .collect();
        let books: Vec<serde_json::Value> = (0..MAX_BOOKS)
            .filter(|&k| self.books[k].active)
            .map(|k| {
                json!({
                    "id": self.books[k].id, "x": self.books[k].x, "y": self.books[k].y,
                    "collected": pm.book_collected[k], "destroy_timer": pm.book_destroy_timer[k],
                })
            })
            .collect();
        let frequency = ["slow", "normal", "fast"][pm.frequency.min(2) as usize];
        json!({
            "persist": pm.persist,
            "available": pt_names_of_mask(pm.available),
            "frequency": frequency,
            "match_index": pm.match_index,
            "last_match_index_before_powerups_spawn": pm.last_index_before_spawn,
            "collected_so_far": pm.collected_so_far,
            "possible": names_json(pm.possible.iter().copied()),
            "removed": names_json(pm.removed.iter().copied()),
            "players": players,
            "round": {
                "spawn_delay": pm.spawn_delay,
                "threshold": pm.threshold,
                "spawned_this_round": pm.spawned_this_round,
                "attempts_this_round": pm.attempts_this_round,
                "time_of_last_attempt": pm.time_of_last_attempt,
                "spawn_point": [pm.spawn_point.0, pm.spawn_point.1],
                "boundary_owner": pm.boundary_owner,
                "rng": pm.rng.s.to_vec(),
                "books": books,
            },
        })
        .to_string()
    }

    /// Apply the keys present in `text` (same layout as `pw_state_json`). An empty string or
    /// `null` returns to the default mode (every reset is a fresh mid-match episode); an object
    /// switches to one persistent match, `{"new_match": true}` starting it from round 0.
    /// Match-level keys are meant to be set before `reset()` (which loads the next round);
    /// `round` keys after it.
    pub fn pw_apply_state_json(&mut self, text: &str) -> Result<(), String> {
        let v: serde_json::Value = if text.trim().is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::from_str(text).map_err(|e| e.to_string())?
        };
        if v.is_null() {
            self.pm.persist = false;
            return Ok(());
        }
        let o = v.as_object().ok_or("powerup state must be a JSON object or null")?;
        self.pm.persist = o.get("persist").and_then(|x| x.as_bool()).unwrap_or(true);
        if let Some(a) = o.get("available") {
            self.pm.available = bits_from_json(a)?.iter().fold(0, |m, b| m | b);
            self.pm.build_possible();
        }
        if let Some(f) = o.get("frequency").and_then(|x| x.as_str()) {
            self.pm.frequency = match f {
                "slow" => 0,
                "fast" => 2,
                _ => 1,
            };
        }
        if o.get("new_match").and_then(|x| x.as_bool()).unwrap_or(false) {
            let rematch = o.get("rematch").and_then(|x| x.as_bool()).unwrap_or(false);
            self.pm.start_match(rematch);
            for p in self.players.iter_mut() {
                p.pw = Default::default();
                p.powerups[PowerUpKind::Shield as usize] = false;
                p.pw_sync_legacy();
            }
        }
        let int = |k: &str| o.get(k).and_then(|x| x.as_i64()).map(|x| x as i32);
        if let Some(x) = int("match_index") {
            self.pm.match_index = x;
        }
        if let Some(x) = int("last_match_index_before_powerups_spawn") {
            self.pm.last_index_before_spawn = x;
        }
        if let Some(x) = int("collected_so_far") {
            self.pm.collected_so_far = x;
        }
        if let Some(x) = o.get("possible") {
            self.pm.possible = bits_from_json(x)?;
        }
        if let Some(x) = o.get("removed") {
            self.pm.removed = bits_from_json(x)?.into();
        }
        if let Some(ps) = o.get("players").and_then(|x| x.as_array()) {
            for (i, pj) in ps.iter().enumerate().take(NUM_PLAYERS) {
                if pj.is_null() {
                    continue;
                }
                let hist = match pj.get("history") {
                    Some(h) => bits_from_json(h)?,
                    None => Vec::new(),
                };
                let bits = match pj.get("active") {
                    Some(a) => bits_from_json(a)?.iter().fold(0, |m, b| m | b),
                    None => hist.iter().fold(0, |m, b| m | b),
                };
                let shielded = pj
                    .get("shielded")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(bits & pt::SHIELD != 0);
                let p = &mut self.players[i];
                p.pw.bits = bits;
                p.pw.hist = [0; 4];
                p.pw.hist_len = 0;
                for &h in hist.iter().take(4) {
                    p.pw.hist_push(h);
                }
                p.powerups[PowerUpKind::Shield as usize] = shielded;
                if let Some(t) = pj.get("reverse_timer").and_then(|x| x.as_f64()) {
                    p.pw.timer = t as f32;
                    p.pw.timer_on = t > 0.0 || bits & pt::REVERSE_INPUTS != 0;
                }
                p.pw.rev_prev = bits & pt::REVERSE_INPUTS != 0;
                if bits & pt::EXTRA_DISC != 0 {
                    p.max_boomerangs = p.max_boomerangs.max(self.constants.powerups.extra_boomerang.max_boomerangs);
                }
                p.pw_sync_legacy();
            }
        }
        if let Some(r) = o.get("round").and_then(|x| x.as_object()) {
            let f = |k: &str| r.get(k).and_then(|x| x.as_f64()).map(|x| x as f32);
            let i = |k: &str| r.get(k).and_then(|x| x.as_i64()).map(|x| x as i32);
            if let Some(x) = f("spawn_delay") {
                self.pm.spawn_delay = x;
            }
            if let Some(x) = f("threshold") {
                self.pm.threshold = x;
            }
            if let Some(x) = i("spawned_this_round") {
                self.pm.spawned_this_round = x;
            }
            if let Some(x) = i("attempts_this_round") {
                self.pm.attempts_this_round = x;
            }
            if let Some(x) = f("time_of_last_attempt") {
                self.pm.time_of_last_attempt = x;
            }
            if let Some(x) = r.get("next_power").and_then(|x| x.as_str()) {
                self.pm.forced_power = pt_from_name(x).ok_or_else(|| format!("unknown powerup {x}"))?;
            }
            if let Some(x) = r.get("boundary_owner") {
                self.pm.boundary_owner = x.as_i64().map(|k| k as u8);
            }
            if let Some(a) = r.get("rng").and_then(|x| x.as_array()) {
                if a.len() == 4 {
                    for k in 0..4 {
                        // the recorder writes the words as signed ints
                        self.pm.rng.s[k] = a[k].as_i64().unwrap_or(0) as u32;
                    }
                }
            }
            if let Some(bs) = r.get("books").and_then(|x| x.as_array()) {
                for k in 0..MAX_BOOKS {
                    self.pw_destroy_book(k);
                }
                for (k, bj) in bs.iter().enumerate().take(MAX_BOOKS) {
                    let g = |n: &str| bj.get(n).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
                    let id = self.next_book_id;
                    self.next_book_id += 1;
                    self.books[k] = PowerUpBook { active: true, id, x: g("x"), y: g("y"), ..PowerUpBook::empty() };
                    self.pm.book_collected[k] = bj.get("collected").and_then(|x| x.as_bool()).unwrap_or(false);
                    self.pm.book_destroy_timer[k] = g("destroy_timer");
                }
            }
        }
        Ok(())
    }
}
