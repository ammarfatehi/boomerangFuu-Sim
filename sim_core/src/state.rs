use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::config::{Arena, GameConstants};

pub const NUM_PLAYERS: usize = 6;
pub const MAX_BOOMERANGS: usize = 12;
pub const MAX_BOOKS: usize = 4;
pub const MAX_EXPLOSIONS: usize = 8;
pub const OBS_DIM: usize = 179;
pub const ACTION_DIM: usize = 5;
pub const AIM_ROT_QUEUE_LEN: usize = 10;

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

#[derive(Debug, Clone)]
pub struct Player {
    pub id: u8,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub facing: f32,
    pub alive: bool,

    // Real Boomerang Fu movement/dash state
    pub can_walk: bool,
    pub can_rotate: bool,
    pub stun_timer: f32,
    pub aim_move_lag: f32,
    pub fall_timer: f32,

    pub dashing: bool,
    pub dash_timer: f32,
    pub dash_total_duration: f32,
    pub dash_force: f32,
    pub dash_dir_x: f32,
    pub dash_dir_y: f32,
    pub dash_cd: f32,
    pub invuln_timer: f32,
    pub phasing_wall: bool,
    pub phasing_extensions: u8,

    // Real Boomerang Fu slash/lunge state
    pub slashing: bool,
    pub slash_phase_timer: f32,
    pub slash_total_duration: f32,
    pub slash_cd: f32,
    pub lunge_timer: f32,
    pub lunge_lock_timer: f32,
    pub lunge_dir_x: f32,
    pub lunge_dir_y: f32,
    pub slash_hit_players_mask: u8,
    pub slash_parried_boomerangs_mask: u16,
    pub dual_slash_used: bool,

    // Real Boomerang Fu aim/charge/flick + telekinetic retrieve state
    pub charging: bool,
    pub charge_timer: f32,
    pub prev_throw_hold: bool,
    pub retrieve_charge: f32,
    pub aim_rot_queue: [(f32, f32); AIM_ROT_QUEUE_LEN],
    pub aim_rot_head: usize,
    pub aim_rot_len: usize,

    pub boomerangs_held: u8,
    /// Player.IsDisarmed: set when own disc goes freeform while holding none (Disc.StartFreeform);
    /// cleared when holding a disc (Player.Update) or on spawn. Gates walkSpeedUnarmed (230).
    pub disarmed: bool,
    /// Seconds spent outside arena bounds (Player.CheckIfPlayerIsInBounds); dies at OOB_DURATION_S.
    pub oob_timer: f32,
    /// Actor pushback (StartPushback/CalculatePushback). push_strength in pd/s^2, dir unit.
    pub push_timer: f32,
    pub push_duration: f32,
    pub push_dir_x: f32,
    pub push_dir_y: f32,
    pub push_strength: f32,
    /// Actor.velocityStored: final velocity of the previous physics tick.
    /// Actor.stopDashOnHazards: set at dash start when the projected dash end is over a hazard.
    pub stop_dash_on_hazards: bool,
    pub vs_x: f32,
    pub vs_y: f32,
    pub max_boomerangs: u8,
    pub disc_respawn_timers: [f32; 2],

    pub powerups: [bool; 5],
    pub powerup_count: u8,
    pub powerup_stack: [u8; 3],

    pub kills: u32,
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
        Self {
            id,
            x,
            y,
            vx: 0.0,
            vy: 0.0,
            facing,
            alive: true,
            can_walk: true,
            can_rotate: true,
            stun_timer: 0.0,
            aim_move_lag: 0.0,
            fall_timer: 0.0,
            dashing: false,
            dash_timer: 0.0,
            dash_total_duration: 0.0,
            dash_force: 0.0,
            dash_dir_x: 1.0,
            dash_dir_y: 0.0,
            dash_cd: 0.0,
            invuln_timer: 0.0,
            phasing_wall: false,
            phasing_extensions: 0,
            slashing: false,
            slash_phase_timer: 0.0,
            slash_total_duration: 0.0,
            slash_cd: 0.0,
            lunge_timer: 0.0,
            lunge_lock_timer: 0.0,
            lunge_dir_x: 1.0,
            lunge_dir_y: 0.0,
            slash_hit_players_mask: 0,
            slash_parried_boomerangs_mask: 0,
            dual_slash_used: false,
            charging: false,
            charge_timer: 0.0,
            prev_throw_hold: false,
            retrieve_charge: 0.0,
            aim_rot_queue: [(1.0, 0.0); AIM_ROT_QUEUE_LEN],
            aim_rot_head: 0,
            aim_rot_len: 0,
            boomerangs_held: 1,
            disarmed: false,
            oob_timer: 0.0,
            push_timer: 0.0,
            push_duration: 0.0,
            push_dir_x: 0.0,
            push_dir_y: 0.0,
            push_strength: 0.0,
            stop_dash_on_hazards: false,
            vs_x: 0.0,
            vs_y: 0.0,
            max_boomerangs: 1,
            disc_respawn_timers: [0.0; 2],
            powerups: [false; 5],
            powerup_count: 0,
            powerup_stack: [0; 3],
            kills: 0,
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
    pub fn compute_flick_spin_deg(&self) -> f32 {
        if self.aim_rot_len < 2 {
            return 0.0;
        }
        let newest_idx = (self.aim_rot_head + AIM_ROT_QUEUE_LEN - 1) % AIM_ROT_QUEUE_LEN;
        let oldest_idx = if self.aim_rot_len == AIM_ROT_QUEUE_LEN {
            self.aim_rot_head
        } else {
            0
        };
        let (nx, ny) = self.aim_rot_queue[newest_idx];
        let (ox, oy) = self.aim_rot_queue[oldest_idx];
        let cross = ox * ny - oy * nx;
        let dot = (ox * nx + oy * ny).clamp(-1.0, 1.0);
        let deg = cross.atan2(dot).to_degrees().clamp(-90.0, 90.0);
        if deg.abs() < 5.0 {
            0.0
        } else {
            deg
        }
    }

    pub fn schedule_disc_respawn(&mut self, delay_s: f32) {
        for slot in &mut self.disc_respawn_timers {
            if *slot <= 0.0 {
                *slot = delay_s;
                return;
            }
        }
        self.disc_respawn_timers[0] = delay_s;
    }

    pub fn grant_powerup(&mut self, kind: PowerUpKind, max_stacked: u8, extra_max_booms: u8) -> bool {
        let idx = kind as usize;
        if self.powerups[idx] || self.powerup_count >= max_stacked {
            return false;
        }
        self.powerups[idx] = true;
        self.powerup_stack[self.powerup_count as usize] = idx as u8;
        self.powerup_count += 1;
        if kind == PowerUpKind::ExtraBoomerang {
            let old_max = self.max_boomerangs;
            self.max_boomerangs = extra_max_booms;
            if self.max_boomerangs > old_max {
                self.boomerangs_held =
                    (self.boomerangs_held + (self.max_boomerangs - old_max)).min(self.max_boomerangs);
            }
        }
        true
    }

    pub fn consume_shield(&mut self) -> bool {
        let idx = PowerUpKind::Shield as usize;
        if !self.powerups[idx] {
            return false;
        }
        self.powerups[idx] = false;
        let mut new_count = 0u8;
        let mut new_stack = [0u8; 3];
        for i in 0..self.powerup_count as usize {
            if self.powerup_stack[i] != idx as u8 {
                new_stack[new_count as usize] = self.powerup_stack[i];
                new_count += 1;
            }
        }
        self.powerup_stack = new_stack;
        self.powerup_count = new_count;
        true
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
}

impl BoomerangState {
    /// Replay JSON v1 compatible state string ("flying" | "returning" | "dropped").
    pub fn as_str(self) -> &'static str {
        match self {
            BoomerangState::Inactive => "inactive",
            BoomerangState::Throwing | BoomerangState::Free => "flying",
            BoomerangState::Returning => "returning",
            BoomerangState::Dropped => "dropped",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Boomerang {
    pub active: bool,
    pub id: u32,
    pub owner_id: u8,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub spin_angle: f32,
    pub state: BoomerangState,

    // Real Boomerang Fu Disc/Projectile fields
    pub throw_dir_x: f32,
    pub throw_dir_y: f32,
    pub throw_timer: f32,
    pub throw_duration: f32,
    pub throw_strength: f32,
    pub return_timer: f32,
    pub speed_limit: f32,
    pub aim_power: f32,
    pub is_spinning: bool,
    pub spin_angle_deg: f32,
    pub spin_timer: f32,
    pub can_collide_with_owner: bool,
    pub public_timer: f32,

    pub bounces: u32,
    pub age: f32,
    pub explosive: bool,
    pub fuse_timer: f32,
    pub deflected_by: Option<u8>,
    pub parry_grace_timer: f32,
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
            spin_angle: 0.0,
            state: BoomerangState::Inactive,
            throw_dir_x: 1.0,
            throw_dir_y: 0.0,
            throw_timer: 0.0,
            throw_duration: 0.45,
            throw_strength: 108.2251,
            return_timer: 0.0,
            speed_limit: 25.6323,
            aim_power: 0.0,
            is_spinning: false,
            spin_angle_deg: 0.0,
            spin_timer: 0.0,
            can_collide_with_owner: false,
            public_timer: 0.0,
            bounces: 0,
            age: 0.0,
            explosive: false,
            fuse_timer: 0.0,
            deflected_by: None,
            parry_grace_timer: 0.0,
        }
    }
}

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
    pub hit_players_mask: u8,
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
            hit_players_mask: 0,
        }
    }

    /// Explosion.prefab radiusCurve: (0.0, 0.0) -> (0.257, 0.699) -> (1.0, 1.0).
    #[inline]
    pub fn current_radius(&self) -> f32 {
        let t = (self.timer / self.duration.max(1e-4)).clamp(0.0, 1.0);
        let frac = if t <= 0.257 {
            (t / 0.257) * 0.699
        } else {
            0.699 + ((t - 0.257) / (1.0 - 0.257)) * (1.0 - 0.699)
        };
        self.radius_final * frac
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
    pub cause: Option<String>,
    pub x: f32,
    pub y: f32,
}

pub struct SimWorld {
    pub constants: GameConstants,
    pub arena: Arena,
    pub rng: ChaCha8Rng,
    pub seed: u64,
    pub active_players: usize,
    pub tick: u32,
    pub max_ticks: u32,
    pub dt: f32,

    pub zone_center_x: f32,
    pub zone_center_y: f32,
    pub zone_initial_radius: f32,
    pub zone_radius: f32,

    pub players: [Player; NUM_PLAYERS],
    pub boomerangs: [Boomerang; MAX_BOOMERANGS],
    pub books: [PowerUpBook; MAX_BOOKS],
    pub explosions: [Explosion; MAX_EXPLOSIONS],
    pub prop_broken: Vec<bool>,

    pub book_spawn_timer: f32,
    pub next_boomerang_id: u32,
    pub next_book_id: u32,

    pub events: Vec<SimEvent>,
    pub done: bool,
    pub truncated: bool,
    pub winner_id: Option<u8>,
}

impl SimWorld {
    pub fn new(constants: GameConstants, arena: Arena, seed: u64, active_players: usize) -> Self {
        let dt = 1.0 / (constants.meta.sim_hz.max(1) as f32);
        let max_ticks =
            (constants.competition_rules.max_round_duration_s * constants.meta.sim_hz as f32)
                .round() as u32;
        let cx = arena.bounds.center_x();
        let cy = arena.bounds.center_y();
        let hw = arena.bounds.width() * 0.5;
        let hh = arena.bounds.height() * 0.5;
        let zone_initial_radius = (hw * hw + hh * hh).sqrt() + 1.0;

        let prop_broken = vec![false; arena.breakable_props.len()];
        let players = std::array::from_fn(|i| Player::new(i as u8, 0.0, 0.0, 0.0));
        let clamped_active = active_players.clamp(1, NUM_PLAYERS);
        let mut world = Self {
            constants,
            arena,
            rng: ChaCha8Rng::seed_from_u64(seed),
            seed,
            active_players: clamped_active,
            tick: 0,
            max_ticks,
            dt,
            zone_center_x: cx,
            zone_center_y: cy,
            zone_initial_radius,
            zone_radius: zone_initial_radius,
            players,
            boomerangs: [Boomerang::empty(); MAX_BOOMERANGS],
            books: [PowerUpBook::empty(); MAX_BOOKS],
            explosions: [Explosion::empty(); MAX_EXPLOSIONS],
            prop_broken,
            book_spawn_timer: 0.0,
            next_boomerang_id: 1,
            next_book_id: 1,
            events: Vec::with_capacity(32),
            done: false,
            truncated: false,
            winner_id: None,
        };
        world.reset(seed);
        world
    }

    pub fn reset(&mut self, seed: u64) {
        self.seed = seed;
        self.rng = ChaCha8Rng::seed_from_u64(seed);
        self.tick = 0;
        self.zone_radius = self.zone_initial_radius;
        self.done = false;
        self.truncated = false;
        self.winner_id = None;
        self.events.clear();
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
        for broken in &mut self.prop_broken {
            *broken = false;
        }

        let n_spawns = self.arena.player_spawns.len();
        let mut spawn_indices: Vec<usize> = (0..n_spawns).collect();
        use rand::Rng;
        for i in (1..n_spawns).rev() {
            let j = self.rng.gen_range(0..=i);
            spawn_indices.swap(i, j);
        }

        let cx = self.zone_center_x;
        let cy = self.zone_center_y;
        for i in 0..NUM_PLAYERS {
            let (sx, sy) = if i < spawn_indices.len() {
                self.arena.player_spawns[spawn_indices[i]]
            } else {
                (cx, cy)
            };
            let facing = (cy - sy).atan2(cx - sx);
            let mut p = Player::new(i as u8, sx, sy, facing);
            if i >= self.active_players {
                p.alive = false;
                p.boomerangs_held = 0;
                p.kills = 0;
            }
            self.players[i] = p;
        }
    }
}
