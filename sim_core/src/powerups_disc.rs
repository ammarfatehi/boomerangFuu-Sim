//! Disc powerups: MultiDisc (mini discs), DrillDisc, ControlledDisc, SlimeDisc (ice cells, slimed
//! and frozen players), FireDisc on the game's world-grid CellManager, TeleportDisc, and the
//! Explosive + Fire / Slime / Multi variants.
//!
//! Child module of `sim` like powerups.rs; sim.rs only carries small `pwd_*` hooks.
//!
//! Source of truth: decompiled Disc.cs, Projectile.cs, Grenade.cs, Explosion.cs, CellManager.cs,
//! Actor.cs (719-834 cells, 2057-2063 and 2700-2734 freeze), Player.cs (1636-1700 ThrowDisc,
//! 1894-1997 Teleport, 2655-2684 PickUpMiniDisc, 3191-3204 Freeze).
//! Lengths are in sim units (pd) unless a name ends in `_wu`.

use super::powerups::pt;
use super::*;
use crate::state::{Boomerang, BoomerangState, Explosion, SimEvent, MAX_BOOMERANGS, MAX_EXPLOSIONS, NUM_PLAYERS};

// ------------------------------------------------------------------------------------------
// constants (decompiled defaults; none of these is a serialized prefab field we could read)
// ------------------------------------------------------------------------------------------
const CONTROLLED_SPEED_WU: f32 = 110.0; // Disc.controlledSpeed
const CONTROLLED_RADIUS_WU: f32 = 30.0; // Disc.controlledRadius
const CONTROLLED_PADDING_WU: f32 = 4.0; // Disc.controlledRadiusPadding
const MIN_DRILL_SPEED_WU: f32 = 15.0; // Disc.minDrillSpeed
pub const DRILL_SPEED_MODIFIER: f32 = 0.25; // Projectile.drillSpeedModifier
const CELL_STEP_WU: f32 = 0.4; // Disc.distanceBetweenFireCells / distanceBetweenSlimeCells
const DISC_FIRE_CELL_S: f32 = 1.25;
const DISC_ICE_CELL_S: f32 = 4.0;
const MINI_THROW_DURATION_S: f32 = 0.3378;
const MINI_FUSE_S: f32 = 0.931;
const MULTI_EXPLOSIVE_RESPAWN_S: f32 = 3.25 + 1.5 / 60.0; // RespawnDisc(3.25) started from Disc.FixedUpdate: the disc is back 197 records after the burst (1 recorded sample), 2 more than 3.25 s; the Update-started 1.75 s case is exact
const SLIME_DURATION_S: f32 = 0.5; // Actor.slimeDuration
const SLIME_BUFFER_S: f32 = 0.1; // Actor.slimeBuffer
pub const SLIMED_FACTOR: f32 = 0.33; // Actor.slimedFactor (recorded 0.33 in the fs dumps)
const FREEZE_DURATION_S: f32 = 7.0; // Actor.freezeDuration
const FROZEN_DRAG: f32 = 2.0;
const EXPLOSION_FIRE_DELAY_S: f32 = 0.25; // Explosion.fireDelay

pub const CELL_NONE: u8 = 0;
pub const CELL_FIRE: u8 = 1;
pub const CELL_ICE: u8 = 2;
const GRID_N: i32 = 100; // CellManager.gridWidth / gridHeight
const CELL_SIZE_WU: f32 = 1.2; // CellManager.cellSize

pub const EXPLOSION_NORMAL: u8 = 0;
pub const EXPLOSION_FIRE: u8 = 1;
pub const EXPLOSION_FREEZE: u8 = 2;

// ------------------------------------------------------------------------------------------
// state
// ------------------------------------------------------------------------------------------

/// Per-disc powerup state (`Disc.discPowerup` and the fields only powerups use).
#[derive(Debug, Clone, Copy)]
pub struct DiscPw {
    /// `Disc.discPowerup`: the owner's activePowerup when the disc was thrown or dropped.
    pub pw: u32,
    pub can_be_controlled: bool,
    pub controlled_factor: f32,
    pub is_drilling: bool,
    /// `Disc.disableDrillingInFreeMovement`
    pub disable_drill_free: bool,
    pub is_sliming: bool,
    pub slime_distance: f32,
    /// Spawned by a burst during this Disc.FixedUpdate pass: its own FixedUpdate starts next step.
    pub skip_fixed: bool,
}

impl DiscPw {
    pub const fn new() -> Self {
        Self {
            pw: 0,
            can_be_controlled: true,
            controlled_factor: 0.0,
            is_drilling: false,
            disable_drill_free: false,
            is_sliming: false,
            slime_distance: 0.0,
            skip_fixed: false,
        }
    }
}

impl Default for DiscPw {
    fn default() -> Self {
        Self::new()
    }
}

/// Slime / freeze state of an actor plus the mini-disc counters (kept in `Player.pw.ice`).
#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerIce {
    pub slime_timing: bool,
    pub slime_timer: f32,
    pub slimed: bool,
    pub frozen: bool,
    pub freeze_timer: f32,
    pub chip_timer: f32,
    /// Player.miniDiscsCollected / miniDiscsRequired
    pub minis_collected: u8,
    pub minis_required: u8,
    /// PlayerInput.inputMove this step (raw stick, what a controlled disc follows).
    pub in_x: f32,
    pub in_y: f32,
    /// Player.retrieveCharge as Disc.Update saw it this frame (before the owner's input).
    pub rc_seen: f32,
    /// Where a TeleportDisc jump put the player in this step's Update phase.
    pub tp_pos: Option<(f32, f32)>,
    /// Actor.moveAmount * dt of the previous FixedUpdate, wu.
    pub last_move_wu: f32,
    /// Parity hook: this step's dash press is a bot's direct Player.Teleport() call.
    pub force_teleport: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Cell {
    pub ty: u8,
    /// duration - (CurrentTime - timeStamp)
    pub remaining: f32,
    pub owner: i8,
}

/// CellManager.cellGridStatic: 100 x 100 cells of 1.2 wu on the WORLD axes, centred on the world
/// origin. Allocated on first use. Moving-floor grids are not modelled (cells always go to the
/// static grid).
#[derive(Debug, Clone)]
pub struct CellGrid {
    pub cells: Vec<Cell>,
    pub n_fire: u32,
    pub n_ice: u32,
}

impl CellGrid {
    pub fn new() -> Self {
        Self { cells: Vec::new(), n_fire: 0, n_ice: 0 }
    }
    pub fn clear(&mut self) {
        self.cells.clear();
        self.n_fire = 0;
        self.n_ice = 0;
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_fire == 0 && self.n_ice == 0
    }
    fn ensure(&mut self) {
        if self.cells.is_empty() {
            self.cells = vec![Cell { ty: CELL_NONE, remaining: 0.0, owner: -1 }; (GRID_N * GRID_N) as usize];
        }
    }
    fn deregister(&mut self, k: usize) {
        match self.cells[k].ty {
            CELL_FIRE => self.n_fire = self.n_fire.saturating_sub(1),
            CELL_ICE => self.n_ice = self.n_ice.saturating_sub(1),
            _ => {}
        }
        self.cells[k] = Cell { ty: CELL_NONE, remaining: 0.0, owner: -1 };
    }
}

#[inline]
fn round_to_int(v: f32) -> i32 {
    // Mathf.RoundToInt rounds halves to even.
    v.round_ties_even() as i32
}

#[inline]
fn ease_out(t: f32) -> f32 {
    (t * FRAC_PI_2).sin()
}

// ------------------------------------------------------------------------------------------
// CellManager
// ------------------------------------------------------------------------------------------
impl SimWorld {
    /// Arena (pd) -> Unity world (wu).
    fn cell_world_wu(&self, x: f32, y: f32) -> (f32, f32) {
        let d = self.world_scale();
        let (s, c) = self.arena.box_rot_deg.to_radians().sin_cos();
        let (lx, ly) = (x * d, y * d);
        (
            self.arena.box_center_wu[0] + lx * c - ly * s,
            self.arena.box_center_wu[1] + lx * s + ly * c,
        )
    }

    /// Unity world (wu) -> arena (pd).
    fn cell_arena_pd(&self, wx: f32, wy: f32) -> (f32, f32) {
        let d = self.world_scale();
        let (s, c) = (-self.arena.box_rot_deg).to_radians().sin_cos();
        let (lx, ly) = (wx - self.arena.box_center_wu[0], wy - self.arena.box_center_wu[1]);
        ((lx * c - ly * s) / d, (lx * s + ly * c) / d)
    }

    /// The middle of a cell, in the arena.
    fn cell_middle(&self, ix: i32, iy: i32) -> (f32, f32) {
        self.cell_arena_pd((ix - GRID_N / 2) as f32 * CELL_SIZE_WU, (iy - GRID_N / 2) as f32 * CELL_SIZE_WU)
    }

    /// CellManager.GetCoordinatesOnGrid
    fn cell_coords(&self, x: f32, y: f32, force_on_grid: bool) -> Option<(i32, i32)> {
        let (wx, wy) = self.cell_world_wu(x, y);
        let mut ix = round_to_int(wx / CELL_SIZE_WU) + GRID_N / 2;
        let mut iy = round_to_int(wy / CELL_SIZE_WU) + GRID_N / 2;
        if force_on_grid {
            ix = ix.clamp(0, GRID_N - 1);
            iy = iy.clamp(0, GRID_N - 1);
        }
        if ix < 0 || iy < 0 || ix >= GRID_N || iy >= GRID_N {
            return None;
        }
        Some((ix, iy))
    }

    #[inline]
    fn cell_k(ix: i32, iy: i32) -> Option<usize> {
        if ix < 0 || iy < 0 || ix >= GRID_N || iy >= GRID_N {
            None
        } else {
            Some((iy * GRID_N + ix) as usize)
        }
    }

    /// CellManager.RegisterCell + SetCellType (CellManager.cs:96-119, 169-239) at the arena
    /// position (x, y). Fire needs LevelManager.CanFireSpawnAt (no hazard, nothing on the
    /// extinguishing layer 26, taken to be the wet floor) and never replaces Ice; Ice needs
    /// CanIceSpawnAt (no hazard) and replaces Fire. timeStamp / duration / owner are written
    /// even when the type did not change (the assignments sit after the switch).
    pub fn cells_register(&mut self, ty: u8, x: f32, y: f32, duration: f32, owner: Option<u8>) {
        let Some((ix, iy)) = self.cell_coords(x, y, false) else { return };
        let k = (iy * GRID_N + ix) as usize;
        let on_hazard = self.is_point_on_hazard(x, y);
        let on_wet = self.is_point_on_wet_floor(x, y);
        self.cells.ensure();
        let cur = self.cells.cells[k].ty;
        match ty {
            CELL_FIRE => {
                if cur != CELL_ICE && !on_hazard && !on_wet {
                    if cur != CELL_FIRE {
                        self.cells.n_fire += 1;
                    }
                    self.cells.cells[k].ty = CELL_FIRE;
                }
            }
            CELL_ICE => {
                if !on_hazard {
                    if cur != CELL_ICE {
                        self.cells.n_ice += 1;
                    }
                    if cur == CELL_FIRE {
                        self.cells.n_fire = self.cells.n_fire.saturating_sub(1);
                    }
                    self.cells.cells[k].ty = CELL_ICE;
                }
            }
            _ => {}
        }
        let c = &mut self.cells.cells[k];
        c.remaining = duration;
        c.owner = owner.map_or(-1, |o| o as i8);
    }

    /// Parity loader: put a cell straight into the grid, no spawn rules.
    pub fn cells_load(&mut self, ty: u8, x: f32, y: f32, remaining: f32, owner: Option<u8>) {
        let Some((ix, iy)) = self.cell_coords(x, y, false) else { return };
        let k = (iy * GRID_N + ix) as usize;
        self.cells.ensure();
        if self.cells.cells[k].ty != CELL_NONE {
            self.cells.deregister(k);
        }
        match ty {
            CELL_FIRE => self.cells.n_fire += 1,
            CELL_ICE => self.cells.n_ice += 1,
            _ => return,
        }
        self.cells.cells[k] = Cell { ty, remaining, owner: owner.map_or(-1, |o| o as i8) };
    }

    /// CellManager.IsPositionTouchingCellType with the owner of GetCellTypeOwnerInGrid: the cell
    /// under the position and its 4 neighbours, in the order centre, y+1, y-1, x+1, x-1.
    /// `Some(owner)` when touching.
    pub fn cells_touching(&self, ty: u8, x: f32, y: f32) -> Option<Option<u8>> {
        let none = match ty {
            CELL_FIRE => self.cells.n_fire == 0,
            _ => self.cells.n_ice == 0,
        };
        if none {
            return None;
        }
        let (ix, iy) = self.cell_coords(x, y, false)?;
        for (dx, dy) in [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)] {
            if let Some(k) = Self::cell_k(ix + dx, iy + dy) {
                let c = self.cells.cells[k];
                if c.ty == ty {
                    return Some(if c.owner >= 0 { Some(c.owner as u8) } else { None });
                }
            }
        }
        None
    }

    /// CellManager.GetCoordsWithinRadius: for dx in -r..=r, |dy| <= RoundToInt(sqrt(r^2 - dx^2)).
    fn cell_coords_within(ix: i32, iy: i32, radius: i32) -> Vec<usize> {
        let mut out = Vec::new();
        for dx in -radius..=radius {
            let h = round_to_int(((radius * radius - dx * dx) as f32).sqrt());
            for dy in -h..=h {
                if let Some(k) = Self::cell_k(ix + dx, iy + dy) {
                    out.push(k);
                }
            }
        }
        out
    }

    /// CellManager.ExtinguishCellsAt (CellManager.cs:281-311): radius <= 1 clears the 5-cell
    /// plus, a larger radius every cell of that type in the disc.
    pub fn cells_extinguish(&mut self, ty: u8, x: f32, y: f32, radius: i32) {
        if self.cells.is_empty() {
            return;
        }
        let Some((ix, iy)) = self.cell_coords(x, y, true) else { return };
        let ks: Vec<usize> = if radius > 1 {
            Self::cell_coords_within(ix, iy, radius)
        } else {
            [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
                .iter()
                .filter_map(|&(dx, dy)| Self::cell_k(ix + dx, iy + dy))
                .collect()
        };
        for k in ks {
            if self.cells.cells[k].ty == ty {
                self.cells.deregister(k);
            }
        }
    }

    /// CellManager.ExtinguishCellsTouchingCollider2D: every cell whose middle is inside the shape.
    pub fn cells_extinguish_under(&mut self, shape: &crate::config::Shape) {
        if self.cells.is_empty() {
            return;
        }
        let a = shape.aabb;
        let d = self.world_scale();
        let step = CELL_SIZE_WU / d * 0.5;
        let (nx, ny) = (((a.max_x - a.min_x) / step) as i32 + 1, ((a.max_y - a.min_y) / step) as i32 + 1);
        for i in 0..=nx {
            for j in 0..=ny {
                let Some((ix, iy)) = self.cell_coords(a.min_x + i as f32 * step, a.min_y + j as f32 * step, false) else { continue };
                let Some(k) = Self::cell_k(ix, iy) else { continue };
                if self.cells.cells[k].ty == CELL_NONE {
                    continue;
                }
                let (x, y) = self.cell_middle(ix, iy);
                if crate::geom::point_in_shape(x, y, shape) {
                    self.cells.deregister(k);
                }
            }
        }
    }

    /// CellManager.Update: a cell goes when CurrentTime - timeStamp > duration.
    pub(crate) fn cells_update(&mut self, update_dt: f32) {
        if self.cells.is_empty() || update_dt <= 0.0 {
            return;
        }
        for k in 0..self.cells.cells.len() {
            if self.cells.cells[k].ty == CELL_NONE {
                continue;
            }
            self.cells.cells[k].remaining -= update_dt;
            if self.cells.cells[k].remaining < 0.0 {
                self.cells.deregister(k);
            }
        }
    }

    /// Active cells as (x_pd, y_pd, type, remaining_s, owner or -1), cell centres in the arena frame.
    pub fn cells_list(&self) -> Vec<(f32, f32, u8, f32, i8)> {
        let mut out = Vec::new();
        if self.cells.is_empty() {
            return out;
        }
        for (k, c) in self.cells.cells.iter().enumerate() {
            if c.ty == CELL_NONE {
                continue;
            }
            let ix = (k as i32) % GRID_N;
            let iy = (k as i32) / GRID_N;
            let wx = (ix - GRID_N / 2) as f32 * CELL_SIZE_WU;
            let wy = (iy - GRID_N / 2) as f32 * CELL_SIZE_WU;
            let (x, y) = self.cell_arena_pd(wx, wy);
            out.push((x, y, c.ty, c.remaining, c.owner));
        }
        out
    }
}

// ------------------------------------------------------------------------------------------
// players: fire / slime / freeze
// ------------------------------------------------------------------------------------------
impl SimWorld {
    /// Update-phase part: CellManager.Update, then Actor.Update's freeze and chip timers
    /// (Actor.cs:2057-2067; plain Time.deltaTime, no timeScaler).
    pub fn pwd_update_phase(&mut self, update_dt: f32) {
        self.step_burn_update(update_dt);
        for i in 0..NUM_PLAYERS {
            if !self.players[i].alive {
                continue;
            }
            self.players[i].pw.ice.rc_seen = self.players[i].retrieve_charge;
            let ice = &mut self.players[i].pw.ice;
            if ice.frozen && ice.chip_timer > 0.0 {
                ice.chip_timer -= update_dt;
            }
        }
    }

    /// Actor.Update freeze timer (Actor.cs RunTimers), after this player's input: a dash or
    /// attack press in the frame the ice runs out still chips (full-state recording: chip and
    /// thaw in the same frame, the dash itself only on the next press).
    /// Frame-clock timers that are whole multiples of 1/60 s (burn 2.5, freeze 7): the game
    /// adds Time.deltaTime (1/60 at 60 fps), a free-running sim adds the fixed step 0.016666,
    /// which would need one frame more. Half a step of slack keeps the frame count; none when
    /// the recorded frame times are fed in.
    pub(crate) fn pwd_frame_eps(&self) -> f32 {
        if self.update_dt >= 0.0 { 0.0 } else { 0.5 * self.dt }
    }

    pub fn pwd_update_late(&mut self, i: usize, update_dt: f32) {
        if !self.players[i].alive {
            return;
        }
        let eps = self.pwd_frame_eps();
        let ice = &mut self.players[i].pw.ice;
        if ice.frozen && ice.freeze_timer < FREEZE_DURATION_S - eps {
            ice.freeze_timer += update_dt;
        } else if ice.frozen {
            self.pwd_unfreeze(i);
        }
    }

    /// Actor.Freeze + Player.Freeze (Actor.cs:2700-2711, Player.cs:3191-3204).
    pub fn pwd_freeze(&mut self, idx: usize) {
        // transform.up . (0,-1) < 0.2 in WORLD axes: turn to face roughly down the screen.
        let facing_w = self.players[idx].facing + self.arena.box_rot_deg.to_radians();
        if -facing_w.sin() < 0.2 {
            let rx = self.pm.rng.range_f(-0.4, 0.4);
            let l = (rx * rx + 1.0).sqrt();
            let (wx, wy) = (rx / l, -1.0 / l);
            let (s, c) = (-self.arena.box_rot_deg).to_radians().sin_cos();
            self.rotate_snap_to(idx, wx * c - wy * s, wx * s + wy * c);
        }
        let p = &mut self.players[idx];
        p.pw.ice.frozen = true;
        p.pw.ice.freeze_timer = 0.0;
        p.pw.ice.chip_timer = 0.0;
        if p.is_on_fire {
            p.is_on_fire = false;
            p.burn_timer = 0.0;
        }
        // Player.Freeze: a shielded player loses the shield (StopShield, no invulnerability).
        p.consume_shield();
    }

    /// Actor.Unfreeze
    pub fn pwd_unfreeze(&mut self, idx: usize) {
        let ice = &mut self.players[idx].pw.ice;
        ice.frozen = false;
        ice.freeze_timer = 0.0;
        ice.slimed = false;
        ice.slime_timing = false;
        ice.slime_timer = 0.0;
    }

    /// Actor.ChipOutOfFrozen (Actor.cs:2722-2733): a 1 wu/s nudge in a random direction and
    /// 7/12 s off the remaining freeze, at most every 0.2 s.
    pub fn pwd_chip(&mut self, idx: usize) {
        if self.players[idx].pw.ice.chip_timer > 0.0 {
            return;
        }
        let rx = self.pm.rng.range_f(-1.0, 1.0);
        let ry = self.pm.rng.range_f(-1.0, 1.0);
        let l = (rx * rx + ry * ry).sqrt();
        let d = self.world_scale();
        let p = &mut self.players[idx];
        if l > 1e-5 {
            // world -> arena rotation does not matter for a uniformly random direction
            p.vx += rx / l * p.slide_factor / d;
            p.vy += ry / l * p.slide_factor / d;
        }
        p.pw.ice.chip_timer = 0.2;
        p.pw.ice.freeze_timer += FREEZE_DURATION_S / 12.0;
    }

    /// Player.Die: a frozen player thaws (Player.cs:3647); the mini-disc counters reset with the
    /// next spawn (Player.cs:849).
    pub fn pwd_on_death(&mut self, idx: usize) {
        if self.players[idx].pw.ice.frozen {
            self.pwd_unfreeze(idx);
        }
    }

    /// Update-phase input rules of a frozen player (Actor.Dash:2124, Player.Attack:2068,
    /// Player.ThrowDisc:1651, Player.Aim:1808): dash and attack presses chip at the ice, a throw
    /// cannot start. Returns the action the rest of the input code should see and whether an
    /// attack press was consumed (Attack() returns true while frozen).
    pub fn pwd_frozen_input(&mut self, idx: usize, mut act: ParsedAction) -> (ParsedAction, bool) {
        let mut attack_consumed = false;
        if !self.players[idx].pw.ice.frozen {
            return (act, false);
        }
        let p = &self.players[idx];
        if act.slash && !p.is_held() && !p.is_aiming {
            self.pwd_chip(idx);
            attack_consumed = true;
        }
        act.slash = false;
        (act, attack_consumed)
    }

    /// Actor.FixedUpdate between the wet-floor block and ApplyForces (Actor.cs:719-834): frozen
    /// drag, fire-cell touch, ice-cell touch with the slime countdown and the freeze.
    pub fn pwd_actor_fixed(&mut self, idx: usize, dt: f32) {
        if self.players[idx].pw.ice.frozen && !self.players[idx].is_falling {
            self.players[idx].drag = FROZEN_DRAG;
        }
        let (px, py) = (self.players[idx].x, self.players[idx].y);

        // --- fire (Actor.cs:739-771)
        if !self.players[idx].is_on_fire && !self.players[idx].pw.ice.slime_timing {
            if let Some(owner) = self.cells_touching(CELL_FIRE, px, py) {
                if self.players[idx].dashing
                    || self.players[idx].invuln_timer > 0.0
                    || self.players[idx].is_on_wet_floor
                {
                    self.cells_extinguish(CELL_FIRE, px, py, 1);
                } else if self.players[idx].has_powerup(PowerUpKind::Shield) {
                    self.stop_aiming(idx, self.players[idx].input_mag, self.players[idx].prev_throw_hold);
                    self.players[idx].vx = 0.0;
                    self.players[idx].vy = 0.0;
                    self.break_shield_with_pushback(idx, owner, "fire", 0.0, 0.0, 0.15, 0.0);
                    self.cells_extinguish(CELL_FIRE, px, py, 1);
                    if let Some(o) = owner {
                        self.set_killer(idx, o as usize, 1.5);
                    }
                } else {
                    let p = &mut self.players[idx];
                    p.is_on_fire = true;
                    p.burn_timer = 0.0;
                    p.extinguish_amount = 0.0;
                    if owner.is_some() {
                        p.fire_owner = owner;
                    }
                }
            }
        }

        // --- a burning actor's own trail (Actor.cs:784-788): checked before this step's move
        // is added, dropped where the actor stands now, owned by the actor itself.
        if self.players[idx].is_on_fire && self.players[idx].fire_distance > 0.5 {
            self.players[idx].fire_distance = 0.0;
            self.cells_register(CELL_FIRE, px, py, 0.66, Some(idx as u8));
        }

        // --- ice (Actor.cs:777-833)
        let can_touch = !self.players[idx].dashing
            && self.players[idx].invuln_timer <= 0.0
            && !self.players[idx].pw.ice.frozen;
        let touch = if can_touch { self.cells_touching(CELL_ICE, px, py) } else { None };
        if let Some(owner) = touch {
            if !self.players[idx].pw.ice.slime_timing {
                let p = &mut self.players[idx];
                p.pw.ice.slime_timing = true;
                p.pw.ice.slime_timer = SLIME_DURATION_S;
                if p.is_on_fire {
                    p.is_on_fire = false;
                    p.burn_timer = 0.0;
                }
            } else if self.players[idx].pw.ice.slime_timer > 0.0 {
                let own = owner == Some(idx as u8);
                self.players[idx].pw.ice.slime_timer -= dt * if own { 0.2 } else { 1.0 };
            } else {
                self.cells_extinguish(CELL_ICE, px, py, 1);
                self.pwd_freeze(idx);
                if let Some(o) = owner {
                    self.set_killer(idx, o as usize, 1.0);
                }
            }
        } else if self.players[idx].pw.ice.slime_timing {
            let ice = &mut self.players[idx].pw.ice;
            if ice.slime_timer < SLIME_DURATION_S {
                ice.slime_timer += dt * 0.5;
            } else {
                ice.slime_timing = false;
                ice.slime_timer = 0.0;
                ice.slimed = false;
            }
        }
        let ice = &mut self.players[idx].pw.ice;
        if ice.slime_timing && !ice.slimed && ice.slime_timer < SLIME_DURATION_S - SLIME_BUFFER_S {
            ice.slimed = true;
        }
    }

    /// Actor.GetMoveSpeed / CalculateLunge factor (Actor.cs:1443, 2460): x0.33 while slimed; a
    /// frozen actor does not walk at all (Actor.cs:1416).
    #[inline]
    pub fn pwd_walk_factor(&self, idx: usize) -> f32 {
        let ice = &self.players[idx].pw.ice;
        if ice.frozen {
            0.0
        } else if ice.slimed {
            SLIMED_FACTOR
        } else {
            1.0
        }
    }

    #[inline]
    pub fn pwd_lunge_factor(&self, idx: usize) -> f32 {
        if self.players[idx].pw.ice.slimed {
            SLIMED_FACTOR
        } else {
            1.0
        }
    }

    #[inline]
    pub fn pwd_is_frozen(&self, idx: usize) -> bool {
        self.players[idx].pw.ice.frozen
    }

    /// Actor.CollisionEnter2D with a Player (Actor.cs:1175-1179): a burning player sets the
    /// other one alight unless that one is being slimed.
    pub fn pwd_on_player_touch(&mut self, me: usize, other: usize) {
        if self.players[other].is_on_fire
            && !self.players[me].is_on_fire
            && !self.players[me].pw.ice.slime_timing
        {
            let p = &mut self.players[me];
            p.is_on_fire = true;
            p.burn_timer = 0.0;
            p.extinguish_amount = 0.0;
            p.fire_owner = Some(other as u8);
        }
    }

    /// Actor.CollisionEnter2D with anything that is not a player (Actor.cs:1219-1223): a frozen
    /// actor moving faster than 0.4 x speedLimit shatters.
    pub fn pwd_on_obstacle_hit(&mut self, idx: usize) {
        if !self.players[idx].pw.ice.frozen || !self.players[idx].alive {
            return;
        }
        let p = &self.players[idx];
        let vs = (p.vs_x * p.vs_x + p.vs_y * p.vs_y).sqrt();
        if vs > self.actor_speed_limit() * 0.4 {
            let killer = self.credited_killer(idx);
            self.apply_lethal_hit(idx, killer, "freeze", true);
        }
    }
}

// ------------------------------------------------------------------------------------------
// discs
// ------------------------------------------------------------------------------------------
impl SimWorld {
    #[inline]
    fn pwd_has(&self, b_idx: usize, bit: u32) -> bool {
        self.boomerangs[b_idx].dp.pw & bit != 0
    }

    /// Player.ThrowDisc (Player.cs:1691-1700): the disc takes the thrower's activePowerup. An
    /// Explosive + Multi disc is not a grenade (Disc.IsAnExplosive): it returns and can be caught
    /// until it bursts.
    pub fn pwd_on_throw(&mut self, slot: usize, idx: usize) {
        self.players[idx].pw_adopt_legacy();
        let bits = self.players[idx].pw.bits;
        let b = &mut self.boomerangs[slot];
        b.dp = DiscPw::new();
        b.dp.pw = bits;
        b.has_fire = b.has_fire || bits & pt::FIRE_DISC != 0;
        if bits & pt::MULTI_DISC != 0 && b.explosive {
            b.explosive = false;
            b.fuse_timer = 0.0;
            b.can_be_picked_up = true;
        }
    }

    /// Player.DropDisc (Player.cs:1740-1746): a dropped disc also carries activePowerup, cannot
    /// be controlled (Disc.StartDropped) and has drilling disabled (StartFreeform(.., true)).
    pub fn pwd_on_drop(&mut self, slot: usize, idx: usize) {
        self.players[idx].pw_adopt_legacy();
        let bits = self.players[idx].pw.bits;
        let b = &mut self.boomerangs[slot];
        b.dp = DiscPw::new();
        b.dp.pw = bits;
        b.dp.can_be_controlled = false;
        b.dp.disable_drill_free = true;
        b.has_fire = b.has_fire || bits & pt::FIRE_DISC != 0;
    }

    /// Projectile.StartFreeform(.., disableDrilling: true) callers: melee parry, owner death,
    /// disc clash (Projectile.cs:602-616, Disc.cs:329).
    pub fn pwd_on_parry(&mut self, b_idx: usize) {
        let b = &mut self.boomerangs[b_idx];
        b.dp.can_be_controlled = false;
        b.dp.controlled_factor = 0.0;
        if b.state == BoomerangState::Controlled {
            b.state = BoomerangState::Free;
        }
        if matches!(b.state, BoomerangState::Free | BoomerangState::Dropped) {
            b.dp.disable_drill_free = true;
        }
    }

    /// Disc.CanDrill (Disc.cs:148-166).
    pub fn pwd_can_drill(&mut self, b_idx: usize) -> bool {
        let b = &mut self.boomerangs[b_idx];
        if matches!(b.state, BoomerangState::Free | BoomerangState::Dropped) {
            if b.dp.disable_drill_free {
                return false;
            }
        } else {
            b.dp.disable_drill_free = false;
        }
        if b.state == BoomerangState::Dropped && !b.dp.is_drilling {
            return false;
        }
        b.dp.pw & pt::DRILL_DISC != 0
    }

    /// Physics2D.OverlapCircle(pos, projectileColliderRadius, obstacleLayer)
    fn pwd_disc_in_obstacle(&self, b_idx: usize) -> bool {
        let d = self.world_scale();
        let b = &self.boomerangs[b_idx];
        // Box2D overlap tests keep a polygon's 0.01 wu skin (Pools r68 t340: 0.508 wu from the wall).
        let r = (DISC_WALL_CAST_WU + 0.01) / d;
        if self.overlaps_any_solid_wall(b.x, b.y, r) {
            return true;
        }
        for (prop_idx, prop) in self.arena.breakable_props.iter().enumerate() {
            if !self.prop_broken[prop_idx]
                && prop.blocks_boomerang
                && circle_shape_mtv(b.x, b.y, r, &prop.shape).is_some()
            {
                return true;
            }
        }
        false
    }

    /// Disc.Update part that matters for powerups, at the top of the disc's step: the mini disc
    /// of a dead owner vanishes, a returning disc of a dead owner can no longer be controlled,
    /// and a Throwing / Returning disc of a ControlledDisc owner who holds retrieve becomes
    /// Controlled (Disc.cs:327-343). Returns true when the disc was removed.
    pub fn pwd_disc_update(&mut self, b_idx: usize) -> bool {
        let b = self.boomerangs[b_idx];
        let o = b.owner_id as usize;
        let owner_alive = o < NUM_PLAYERS && self.players[o].alive;
        if !owner_alive {
            return false; // free_orphan_discs and step_public_discs
        }
        let is_public = b.public_timer >= 1.0;
        let rc = if is_public { 0.0 } else { self.players[o].retrieve_charge };
        // Disc.Update runs before the owner's input in a frame: it sees the retrieve charge
        // one frame late (full-state recording: Controlled one record after the charge starts).
        let rc_seen = if is_public { 0.0 } else { self.players[o].pw.ice.rc_seen };
        if matches!(b.state, BoomerangState::Throwing | BoomerangState::Returning)
            && b.dp.can_be_controlled
            && b.dp.pw & pt::CONTROLLED_DISC != 0
            && rc_seen > 0.0
        {
            let bm = &mut self.boomerangs[b_idx];
            bm.state = BoomerangState::Controlled;
            bm.aim_power = 0.0;
            bm.orbit_is_charged = false;
            bm.orbit_timer = 0.0;
        }
        // Disc.FixedUpdate, Returning (Disc.cs:581-584)
        let bm = &mut self.boomerangs[b_idx];
        if bm.state == BoomerangState::Returning
            && !bm.dp.can_be_controlled
            && !bm.was_just_deflected
            && rc > 0.15
        {
            bm.dp.can_be_controlled = true;
        }
        false
    }

    /// Disc.FixedUpdate case Controlled + CalculateControlled (Disc.cs:665-680, 1042-1071).
    pub fn pwd_controlled_force(&mut self, b_idx: usize, dt: f32) {
        let d = self.world_scale();
        let b = self.boomerangs[b_idx];
        let o = b.owner_id as usize;
        let owner_alive = o < NUM_PLAYERS && self.players[o].alive && b.public_timer < 1.0;
        let rc = if owner_alive { self.players[o].retrieve_charge } else { 0.0 };
        if !owner_alive || rc == 0.0 {
            let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
            let bm = &mut self.boomerangs[b_idx];
            if spd * d > 1.0 {
                bm.state = BoomerangState::Throwing;
                let k = (spd / bm.speed_limit.max(1e-6) * rc * 4.0).clamp(0.0, 1.0);
                bm.throw_timer = ease_out(1.0 - k) * bm.throw_duration;
                bm.throw_dir_x = bm.vx / spd;
                bm.throw_dir_y = bm.vy / spd;
            } else if bm.throw_timer < bm.throw_duration {
                bm.state = BoomerangState::Throwing;
            } else if !bm.explosive {
                // StartReturn
                bm.can_collide_with_owner = true;
                bm.state = BoomerangState::Returning;
                bm.return_timer = 0.0;
            } else {
                self.start_freeform(b_idx, 0.0, false);
            }
            self.boomerangs[b_idx].dp.controlled_factor = 0.0;
            return;
        }
        let (ix, iy) = (self.players[o].pw.ice.in_x, self.players[o].pw.ice.in_y);
        let (ox, oy) = (self.players[o].x, self.players[o].y);
        let bm = &mut self.boomerangs[b_idx];
        if bm.dp.controlled_factor < 1.0 {
            bm.dp.controlled_factor += dt * bm.time_scaler * 4.0;
        } else {
            bm.dp.controlled_factor = 1.0;
        }
        bm.is_spinning = false;
        let dv = (CONTROLLED_SPEED_WU / d) * bm.dp.controlled_factor * (1.0 / DISC_MASS) * dt * bm.time_scaler;
        bm.vx += ix * dv;
        bm.vy += iy * dv;
        let (rx, ry) = (bm.x - ox, bm.y - oy);
        let mag_wu = (rx * rx + ry * ry).sqrt() * d;
        if mag_wu >= CONTROLLED_RADIUS_WU {
            let (nx, ny) = (rx * d / mag_wu, ry * d / mag_wu);
            let k = ((mag_wu - CONTROLLED_RADIUS_WU) / CONTROLLED_PADDING_WU).clamp(0.0, 1.0);
            let out = ((bm.vx * nx + bm.vy * ny) * k).max(0.0);
            bm.vx -= nx * out;
            bm.vy -= ny * out;
        }
    }

    /// Disc.FixedUpdate isBurning / isSliming (Disc.cs:692-717), before Projectile.FixedUpdate.
    pub fn pwd_trail_flags(&mut self, b_idx: usize) {
        let d = self.world_scale();
        let b = self.boomerangs[b_idx];
        let o = b.owner_id as usize;
        if o >= NUM_PLAYERS || b.public_timer >= 1.0 {
            return; // DiscOwner == null
        }
        let fire = (b.has_fire || b.dp.pw & pt::FIRE_DISC != 0) && b.dp.pw & pt::EXPLOSIVE_DISC == 0 && !b.explosive;
        let slime = b.dp.pw & pt::SLIME_DISC != 0;
        let multi_ok = b.dp.pw & pt::MULTI_DISC == 0 || b.is_mini;
        if !(fire || slime) || !multi_ok {
            return;
        }
        let op = &self.players[o];
        let (rx, ry) = ((b.x - op.x) * d, (b.y - op.y) * d);
        let dist_wu = (rx * rx + ry * ry).sqrt();
        let (ovx, ovy) = (op.vx * d, op.vy * d);
        let ov = (ovx * ovx + ovy * ovy).sqrt();
        let dot = if ov > 1e-5 && dist_wu > 1e-5 {
            (ovx / ov) * (rx / dist_wu) + (ovy / ov) * (ry / dist_wu)
        } else {
            0.0
        };
        let limit_wu = self.actor_speed_limit() * d;
        let num = MIN_DIST_FROM_OWNER_WU * 2.0 + dot * (ov / limit_wu.max(1e-4)) * 10.0;
        let spd_wu = (b.vx * b.vx + b.vy * b.vy).sqrt() * d;
        let flying = matches!(
            b.state,
            BoomerangState::Throwing | BoomerangState::Returning | BoomerangState::Controlled
        ) || b.orbit_is_charged;
        let on = flying && dist_wu > num && spd_wu > 9.0;
        let off = b.state == BoomerangState::Dropped || dist_wu <= num;
        let bm = &mut self.boomerangs[b_idx];
        if fire {
            if on {
                bm.is_burning = true;
            } else if off {
                bm.is_burning = false;
            }
        }
        if slime {
            if on {
                bm.dp.is_sliming = true;
            } else if off {
                bm.dp.is_sliming = false;
            }
        }
    }

    /// Disc.MoveProjectile before the base call (Disc.cs:731-751): drilling starts / stops with
    /// the obstacle overlap and a Free / Dropped drilling disc keeps at least minDrillSpeed.
    /// Returns (can_drill, velocity factor for this tick's move).
    pub fn pwd_drill_pre(&mut self, b_idx: usize) -> (bool, f32) {
        if !self.pwd_has(b_idx, pt::DRILL_DISC) {
            self.boomerangs[b_idx].dp.is_drilling = false;
            return (false, 1.0);
        }
        let d = self.world_scale();
        let can = self.pwd_can_drill(b_idx);
        let drilling = can && self.pwd_disc_in_obstacle(b_idx);
        let b = &mut self.boomerangs[b_idx];
        b.dp.is_drilling = drilling;
        if drilling && matches!(b.state, BoomerangState::Free | BoomerangState::Dropped) {
            let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
            if spd < MIN_DRILL_SPEED_WU / d {
                let (ux, uy) = if spd * spd * d * d > 0.0001 {
                    (b.vx / spd, b.vy / spd)
                } else {
                    let tl = (b.throw_dir_x * b.throw_dir_x + b.throw_dir_y * b.throw_dir_y).sqrt().max(1e-6);
                    (b.throw_dir_x / tl, b.throw_dir_y / tl)
                };
                b.vx = ux * MIN_DRILL_SPEED_WU / d;
                b.vy = uy * MIN_DRILL_SPEED_WU / d;
            }
        }
        (can, if drilling { DRILL_SPEED_MODIFIER } else { 1.0 })
    }

    /// Disc.FixedUpdate, Free -> Dropped (Disc.cs:588-613): the disc can no longer be controlled
    /// and a drill disc that stops inside an obstacle starts drilling out.
    pub fn pwd_on_free_drop(&mut self, b_idx: usize) {
        self.boomerangs[b_idx].dp.can_be_controlled = false;
        let b = self.boomerangs[b_idx];
        if !b.dp.is_drilling
            && !b.dp.disable_drill_free
            && b.dp.pw & pt::DRILL_DISC != 0
            && self.pwd_disc_in_obstacle(b_idx)
        {
            self.boomerangs[b_idx].dp.is_drilling = true;
        }
    }

    /// Disc.MoveProjectile after the base call (Disc.cs:753-790): fire and ice cells every
    /// 0.4 wu of travel, with back-fill when one step covers more than 0.8 wu.
    pub fn pwd_trail(&mut self, b_idx: usize, mv_x: f32, mv_y: f32, dt: f32) {
        let b = self.boomerangs[b_idx];
        let fire = b.has_fire || b.dp.pw & pt::FIRE_DISC != 0;
        let slime = b.dp.pw & pt::SLIME_DISC != 0;
        if !fire && !slime {
            return;
        }
        let d = self.world_scale();
        let step_pd = (mv_x * mv_x + mv_y * mv_y).sqrt() * dt;
        let step_wu = step_pd * d;
        let owner = if (b.owner_id as usize) < NUM_PLAYERS && b.public_timer < 1.0 {
            Some(b.owner_id)
        } else {
            None
        };
        // Disc.cs:753-760: the distance counters are exclusive (fire wins).
        if fire {
            self.boomerangs[b_idx].fire_distance += step_wu;
        } else {
            self.boomerangs[b_idx].dp.slime_distance += step_wu;
        }
        let (ux, uy) = if step_pd > 1e-9 { (mv_x * dt / step_pd, mv_y * dt / step_pd) } else { (0.0, 0.0) };
        let b = self.boomerangs[b_idx];
        if b.is_burning && b.fire_distance > CELL_STEP_WU && !b.dp.is_drilling {
            self.cells_register(CELL_FIRE, b.x, b.y, DISC_FIRE_CELL_S, owner);
            self.boomerangs[b_idx].fire_distance = 0.0;
            if step_wu > CELL_STEP_WU * 2.0 {
                let mut num = 0.0f32;
                while num < step_wu {
                    num += CELL_STEP_WU;
                    self.cells_register(CELL_FIRE, b.x - ux * num / d, b.y - uy * num / d, DISC_FIRE_CELL_S, owner);
                }
            }
        }
        let b = self.boomerangs[b_idx];
        if !b.dp.is_sliming || !(b.dp.slime_distance > CELL_STEP_WU) || b.dp.is_drilling {
            return;
        }
        self.cells_register(CELL_ICE, b.x, b.y, DISC_ICE_CELL_S, owner);
        self.boomerangs[b_idx].dp.slime_distance = 0.0;
        if step_wu > CELL_STEP_WU * 2.0 {
            let mut num = 0.0f32;
            while num < step_wu {
                num += CELL_STEP_WU;
                self.cells_register(CELL_ICE, b.x - ux * num / d, b.y - uy * num / d, DISC_ICE_CELL_S, owner);
            }
        }
    }

    /// Disc.EndThrow with MultiDisc -> MultiDiscBurst + SpawnMiniDisc (Disc.cs:916-927,
    /// 1284-1322). Returns true when the disc burst (and is gone).
    pub fn pwd_end_throw_multi(&mut self, b_idx: usize) -> bool {
        if !self.pwd_has(b_idx, pt::MULTI_DISC) {
            return false;
        }
        let parent = self.boomerangs[b_idx];
        let o = parent.owner_id as usize;
        if o >= NUM_PLAYERS {
            return false;
        }
        let d = self.world_scale();
        let explosive = parent.dp.pw & pt::EXPLOSIVE_DISC != 0;
        let n: usize = if explosive || parent.dp.pw & pt::FIRE_DISC != 0 { 4 } else { 5 };
        self.players[o].pw.ice.minis_required = n as u8;
        let spd = (parent.vx * parent.vx + parent.vy * parent.vy).sqrt();
        // velocity.normalized is zero below 1e-5: Atan2(0, 0) = 0
        let base = if spd * d > 1e-5 { parent.vy.atan2(parent.vx) } else { 0.0 };
        let base_limit = self.disc_base_speed_limit();
        let throw_force = self.disc_throw_force();
        let child_pw = parent.dp.pw & !pt::MULTI_DISC;
        // parent leaves first (isMiniDisc = true; GetPickedUp())
        self.boomerangs[b_idx].active = false;
        self.boomerangs[b_idx].state = BoomerangState::Inactive;
        for i in 0..n {
            let Some(slot) = self.boomerangs.iter().position(|b| !b.active && b.state == BoomerangState::Inactive) else {
                break;
            };
            let ang = base + ((i as f32) / (n as f32 - 1.0) * 180.0 - 90.0).to_radians();
            let (dx, dy) = (ang.cos(), ang.sin());
            let mut throw_duration = MINI_THROW_DURATION_S;
            if explosive {
                throw_duration *= 0.2;
            }
            let v0 = throw_force * (1.0 / DISC_MASS) * self.dt * 9.0 * parent.time_scaler;
            let id = self.next_boomerang_id;
            self.next_boomerang_id += 1;
            self.disc_squished[slot] = false;
            self.disc_portal_touch[slot] = false;
            let mut dp = DiscPw::new();
            dp.pw = child_pw;
            dp.skip_fixed = true;
            self.boomerangs[slot] = Boomerang {
                active: true,
                id,
                owner_id: parent.owner_id,
                x: parent.x,
                y: parent.y,
                vx: dx * v0,
                vy: dy * v0,
                vs_x: dx * v0,
                vs_y: dy * v0,
                state: BoomerangState::Throwing,
                throw_dir_x: dx,
                throw_dir_y: dy,
                throw_timer: 0.0,
                throw_duration,
                throw_strength: throw_force,
                speed_limit: base_limit,
                aim_power: 0.0,
                is_spinning: true,
                spin_angle_deg: 0.0,
                spin_timer: 0.0,
                can_home: self.homing_enabled,
                homing_radius: 7.0 / d,
                can_collide_with_owner: false,
                can_be_picked_up: !explosive,
                is_mini: true,
                spawned_this_tick: true,
                time_scaler: parent.time_scaler,
                explosive,
                fuse_timer: if explosive { MINI_FUSE_S + 0.1 * i as f32 } else { 0.0 },
                has_fire: child_pw & pt::FIRE_DISC != 0,
                floor: None,
                dp,
                dz_wu: parent.dz_wu,
                ..Boomerang::empty()
            };
        }
        if explosive && self.players[o].alive {
            self.players[o].schedule_disc_respawn(MULTI_EXPLOSIVE_RESPAWN_S);
        }
        true
    }

    /// Player.PickUpMiniDisc (Player.cs:2655-2684). Returns true when this is the last mini disc
    /// and the normal PickUpDisc should run; otherwise the disc is counted and removed here (or
    /// left alone when nothing is owed).
    pub fn pwd_pick_mini(&mut self, b_idx: usize, p_idx: usize) -> bool {
        if !self.boomerangs[b_idx].can_be_picked_up {
            return false;
        }
        let ice = &mut self.players[p_idx].pw.ice;
        if ice.minis_collected >= ice.minis_required {
            false
        } else if ice.minis_collected + 1 == ice.minis_required {
            ice.minis_collected = 0;
            true
        } else {
            ice.minis_collected += 1;
            self.boomerangs[b_idx].active = false;
            self.boomerangs[b_idx].state = BoomerangState::Inactive;
            false
        }
    }

    /// Grenade.Explode (Grenade.cs:112-136): the explosion prefab follows the disc powerup
    /// (Slime first, then Fire) and a mini disc makes a half-size one (Explosion.Init).
    pub fn pwd_on_detonate(&mut self, ex_slot: usize, b: &Boomerang) {
        let ex = &mut self.explosions[ex_slot];
        ex.kind = if b.dp.pw & pt::SLIME_DISC != 0 {
            EXPLOSION_FREEZE
        } else if b.dp.pw & pt::FIRE_DISC != 0 || b.has_fire {
            EXPLOSION_FIRE
        } else {
            EXPLOSION_NORMAL
        };
        ex.is_mini = b.is_mini;
        ex.fire_spawned = false;
        // Prefab values (full-state recordings): radiusFinal 12 / 12 / 17 wu, explosionDuration
        // 0.8 / 0.3 / 0.6 s, fadeDuration 0.1 / 0.1 / 0.3 s. The game compares the time since
        // the blast with `<`, and frame k is k/60 s: half a step of margin keeps k exact.
        let h = 0.5 * (1.0_f32 / 60.0);
        let (dur, fade) = match ex.kind {
            EXPLOSION_FIRE => (0.3, 0.1),
            EXPLOSION_FREEZE => {
                ex.radius_final *= 17.0 / 12.0;
                (0.6, 0.3)
            }
            _ => (0.8, 0.1),
        };
        ex.duration = dur - h;
        ex.lethal_duration = dur - fade - h;
        // Grenade.Update spawns the blast; its own first RunTimers is one frame later (the
        // Update phase of the next step).
        ex.timer = 0.0;
        if b.is_mini {
            ex.radius_final *= 0.5;
        }
    }

    /// Explosion.RunTimers tail (Explosion.cs:341-353): a fire explosion drops a ring of fire
    /// cells 0.25 s in: 80 points (40 for a mini) at targetRadius - 1 wu, pulled back 1 wu
    /// from an obstacle in the way, each lasting Random.Range(1.6, 1.9) s.
    pub fn pwd_explosion_tick(&mut self, ex_idx: usize) {
        let ex: Explosion = self.explosions[ex_idx];
        if !ex.active || ex.kind != EXPLOSION_FIRE || ex.fire_spawned || ex.timer < EXPLOSION_FIRE_DELAY_S - 0.5 * (1.0_f32 / 60.0) {
            return;
        }
        self.explosions[ex_idx].fire_spawned = true;
        let d = self.world_scale();
        let n = if ex.is_mini { 40 } else { 80 };
        let reach = ex.radius_final - 1.0 / d;
        if reach <= 0.0 {
            return;
        }
        let rot = self.arena.box_rot_deg.to_radians();
        let owner = if (ex.owner_id as usize) < NUM_PLAYERS { Some(ex.owner_id) } else { None };
        for i in 0..n {
            // VectorExt.VectorFromAngle in world axes
            let a = (360.0 / n as f32 * i as f32).to_radians() - rot;
            let (dx, dy) = (a.cos(), a.sin());
            let (px, py) = match self.toi_cast_obstacles_only(ex.x, ex.y, 0.0, dx, dy, reach) {
                Some(h) => (h.point_x - dx / d, h.point_y - dy / d),
                None => (ex.x + dx * reach, ex.y + dy * reach),
            };
            let dur = self.pm.rng.range_f(1.6, 1.9);
            self.cells_register(CELL_FIRE, px, py, dur, owner);
        }
    }

    /// Actor.OnDamageColliderStay, "ExplosionFreeze" (Actor.cs:1767-1771): freeze instead of
    /// killing, credit the owner for freezeDuration + 0.01 s. Returns true when handled.
    pub fn pwd_explosion_hit(&mut self, ex_idx: usize, p_idx: usize) -> bool {
        let ex = self.explosions[ex_idx];
        if ex.kind != EXPLOSION_FREEZE {
            return false;
        }
        self.pwd_freeze(p_idx);
        if (ex.owner_id as usize) < NUM_PLAYERS {
            self.set_killer(p_idx, ex.owner_id as usize, FREEZE_DURATION_S + 0.01);
        }
        true
    }

    /// A disc's InterpolatedTransform render position in the Update phase of this step.
    pub fn pwd_render_pos(&self, b: &Boomerang) -> (f32, f32) {
        let alpha = if self.interp_factor < 1.0 { self.interp_factor.clamp(0.0, 1.0) } else { 1.0 };
        let dtf = 1.0 / 60.0;
        (b.x - b.vs_x * dtf * (1.0 - alpha), b.y - b.vs_y * dtf * (1.0 - alpha))
    }

    /// The discs in Player.thrownDiscs order (spawn order; a public disc has left the list).
    fn pwd_thrown_discs(&self, idx: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..MAX_BOOMERANGS)
            .filter(|&k| {
                let b = &self.boomerangs[k];
                b.active && b.state != BoomerangState::Inactive && b.owner_id as usize == idx && b.public_timer < 1.0
            })
            .collect();
        v.sort_by_key(|&k| self.boomerangs[k].id);
        v
    }

    /// Player.Teleport (Player.cs:1894-1997), called for a dash press before Actor.Dash. Returns
    /// true when the press was used up (a teleport, or a disc within 3 radii in line of sight,
    /// which makes Teleport() return true without doing anything).
    pub fn pwd_try_teleport(&mut self, idx: usize) -> bool {
        // Parity: the game's bots call Player.Teleport() directly (PlayerAI.cs:536, 1374, 1572),
        // with none of Player.Dash's stun / lunge / fall gates.
        if self.players[idx].pw.ice.force_teleport {
            self.players[idx].pw.ice.force_teleport = false;
            return self.pwd_teleport(idx);
        }
        {
            let p = &self.players[idx];
            if (p.is_falling && p.fall_timer > FALL_AFFORDANCE_S) || p.is_held() || p.is_lunging {
                return false;
            }
        }
        self.pwd_teleport(idx)
    }

    /// Player.Teleport itself.
    pub fn pwd_teleport(&mut self, idx: usize) -> bool {
        self.players[idx].pw_adopt_legacy();
        if !self.players[idx].pw.has(pt::TELEPORT_DISC) {
            return false;
        }
        let discs = self.pwd_thrown_discs(idx);
        if discs.is_empty() {
            return false;
        }
        let d = self.world_scale();
        let phys_r = self.constants.movement.player_radius;
        let n = discs.len();
        let num = self.pm.rng.range_i(0, n as i32) as usize;
        let (px, py) = (self.players[idx].x, self.players[idx].y);
        // Update-phase poses: the discs' InterpolatedTransform render position.
        let alpha = if self.interp_factor < 1.0 { self.interp_factor.clamp(0.0, 1.0) } else { 1.0 };
        let dtf = self.dt;
        let render = |b: &Boomerang| (b.x - b.vs_x * dtf * (1.0 - alpha), b.y - b.vs_y * dtf * (1.0 - alpha));
        let mut target: Option<usize> = None;
        for i in 0..n {
            let k = discs[(i + num) % n];
            let b = self.boomerangs[k];
            let (bx, by) = render(&b);
            let dist = ((px - bx).powi(2) + (py - by).powi(2)).sqrt();
            if dist < phys_r * 3.0 && !self.segment_blocked_by_wall(px, py, bx, by) {
                return true;
            }
            // CanTeleportToDisc
            if b.dp.is_drilling || self.disc_squished[k] || self.is_position_over_hazard(bx, by) {
                continue;
            }
            target = Some(k);
            break;
        }
        let Some(k) = target else { return false };
        let b = self.boomerangs[k];
        let (bx, by) = render(&b);

        // telefrag: OverlapCircle(disc, r + 0.01 wu) against the players' physics circles
        for v in 0..NUM_PLAYERS {
            if v == idx || !self.players[v].alive || self.players[v].no_body() {
                continue;
            }
            let dist = ((self.players[v].x - bx).powi(2) + (self.players[v].y - by).powi(2)).sqrt();
            if dist <= phys_r * 2.0 + 0.01 / d {
                self.set_killer(v, idx, 0.0);
                self.apply_lethal_hit(v, Some(idx as u8), "telefrag", true);
            }
        }
        if b.dp.pw & pt::EXPLOSIVE_DISC == 0 {
            self.boomerangs[k].can_collide_with_owner = true;
            self.boomerangs[k].can_be_picked_up = true;
        } else {
            // disc.Explode(0.25): the disc is taken away without a blast, a new one in 0.25 s
            if !b.is_mini {
                self.players[idx].schedule_disc_respawn(0.25);
            }
            self.boomerangs[k].active = false;
            self.boomerangs[k].state = BoomerangState::Inactive;
            if b.is_mini && self.players[idx].pending_discs > 0 {
                // StopCoroutine(respawnDiscRoutine); pendingDiscs--; RespawnDisc(1.5)
                let p = &mut self.players[idx];
                p.pending_discs -= 1;
                if let Some(t) = p
                    .disc_respawn_timers
                    .iter_mut()
                    .filter(|t| **t > 0.0)
                    .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                {
                    *t = 0.0;
                }
                p.schedule_disc_respawn(1.5);
            }
        }
        {
            let p = &mut self.players[idx];
            p.pw.ice.tp_pos = Some((bx, by));
            p.x = bx;
            p.y = by;
            p.prev_x = bx;
            p.prev_y = by;
            p.floor = None;
        }
        if self.players[idx].pw.has(pt::FIRE_DISC) {
            self.cells_extinguish(CELL_FIRE, bx, by, 10);
        }
        if self.players[idx].pw.has(pt::SLIME_DISC) {
            self.cells_extinguish(CELL_ICE, bx, by, 10);
        }
        if self.boomerangs[k].active && self.boomerangs[k].can_be_picked_up {
            let (vsx, vsy) = (b.vs_x, b.vs_y);
            self.apply_disc_catch(k, idx, true, vsx, vsy);
        }
        self.players[idx].retrieve_charge = 0.0;
        if self.players[idx].is_falling {
            // FallSaved()
            self.players[idx].is_falling = false;
            self.players[idx].falls_saved = self.players[idx].falls_saved.saturating_add(1);
        }
        if self.players[idx].dashing {
            self.stop_dash(idx, true, false);
        }
        self.players[idx].slash_cd = 0.0;
        self.events.push(SimEvent {
            event_type: "dash",
            tick: self.tick,
            killer_id: Some(idx as u8),
            victim_id: None,
            cause: Some("teleport"),
            x: bx,
            y: by,
        });
        true
    }

    /// Snapshot name of a disc's movement, with the powerup-only values.
    pub fn pwd_movement_name(b: &Boomerang) -> &'static str {
        match b.state {
            BoomerangState::Inactive => "inactive",
            BoomerangState::Throwing => "throwing",
            BoomerangState::Returning => "returning",
            BoomerangState::Free => "free",
            BoomerangState::Dropped => "dropped",
            BoomerangState::Controlled => "controlled",
        }
    }
}

#[allow(dead_code)]
const _: usize = MAX_EXPLOSIONS;
