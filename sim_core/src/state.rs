use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::config::{Arena, GameConstants};

pub const NUM_PLAYERS: usize = 6;
pub const MAX_BOOMERANGS: usize = 12;
pub const MAX_BOOKS: usize = 4;
pub const OBS_DIM: usize = 179;
pub const ACTION_DIM: usize = 5;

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

    pub dashing: bool,
    pub dash_timer: f32,
    pub dash_total_duration: f32,
    pub dash_dir_x: f32,
    pub dash_dir_y: f32,
    pub dash_cd: f32,
    pub invuln_timer: f32,
    pub phasing_wall: bool,

    pub slashing: bool,
    pub slash_phase_timer: f32,
    pub slash_total_duration: f32,
    pub slash_cd: f32,
    pub slash_hit_players_mask: u8,
    pub slash_parried_boomerangs_mask: u16,

    pub charging: bool,
    pub charge_timer: f32,
    pub prev_throw_hold: bool,

    pub boomerangs_held: u8,
    pub max_boomerangs: u8,

    pub powerups: [bool; 5],
    pub powerup_count: u8,
    pub powerup_stack: [u8; 3],

    pub kills: u32,
    pub parries: u32,
    pub shield_breaks_dealt: u32,
    pub powerups_picked: u32,

    // Per-tick reward signal counters (reset at start of each tick)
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
            dashing: false,
            dash_timer: 0.0,
            dash_total_duration: 0.0,
            dash_dir_x: 1.0,
            dash_dir_y: 0.0,
            dash_cd: 0.0,
            invuln_timer: 0.0,
            phasing_wall: false,
            slashing: false,
            slash_phase_timer: 0.0,
            slash_total_duration: 0.0,
            slash_cd: 0.0,
            slash_hit_players_mask: 0,
            slash_parried_boomerangs_mask: 0,
            charging: false,
            charge_timer: 0.0,
            prev_throw_hold: false,
            boomerangs_held: 1,
            max_boomerangs: 1,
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
    Flying,
    Returning,
    Dropped,
}

impl BoomerangState {
    pub fn as_str(self) -> &'static str {
        match self {
            BoomerangState::Inactive => "inactive",
            BoomerangState::Flying => "flying",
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
    pub bounces: u32,
    pub age: f32,
    pub explosive: bool,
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
            bounces: 0,
            age: 0.0,
            explosive: false,
            deflected_by: None,
            parry_grace_timer: 0.0,
        }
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
        let max_ticks = (constants.competition_rules.max_round_duration_s * constants.meta.sim_hz as f32).round() as u32;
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
        for broken in &mut self.prop_broken {
            *broken = false;
        }

        // Deterministic Fisher-Yates shuffle of spawn indices using ChaCha8Rng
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
            // Face toward arena center initially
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
