mod allen_ahead;
mod allen_feat;
mod allen_arrow;
mod allen_goals;
mod allen_look;
mod allen_clip;
mod allen_edge;
mod allen_exam;
mod allen_inputs;
mod allen_mick;
mod allen_net;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod sme;
mod allen_path;
mod allen_shots;
mod allen_tick;
mod allen_walls;
mod allen_ways;
mod bots;
mod city;
mod config;
mod geom;
mod movers;
mod sim;
mod state;

use std::sync::Arc;

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::bots::{RustBotState, BOT_CHASER, BOT_NONE, BOT_RANDOM, BOT_SPAMMER};
use crate::config::{Arena, ArenaDef, Bounds, GameConstants};
use crate::state::{
    Boomerang, BoomerangState, PowerUpKind, SimWorld, ACTION_DIM, MAX_BOOKS, MAX_BOOMERANGS,
    NUM_PLAYERS, OBS_DIM, OBS_DIM_V2, TICK_STATS_DIM, V2_DISC_FIELDS, V2_DISC_OFF, V2_OPP_FIELDS, V2_OPP_OFF, V2_RAY_OFF, V2_WORLD_OFF, TICK_STAT_NAMES,
};

#[pyclass]
pub struct SimCore {
    world: SimWorld,
    obs_buf: Vec<f32>,
    obs_dim: usize,
}

/// Map a public obs version (1 = 179 floats, 2 = 199 floats) to its per-agent dim.
fn obs_dim_for_version(v: u32) -> PyResult<usize> {
    match v {
        1 => Ok(OBS_DIM),
        2 => Ok(OBS_DIM_V2),
        _ => Err(PyValueError::new_err(format!("obs_version must be 1 or 2, got {v}"))),
    }
}

#[pymethods]
impl SimCore {
    #[new]
    #[pyo3(signature = (constants_json, arena_json, seed=0, active_players=6, powerups_enabled=true, merged_dash_slash=false, obs_version=1))]
    fn new(
        constants_json: &str,
        arena_json: &str,
        seed: u64,
        active_players: usize,
        powerups_enabled: bool,
        merged_dash_slash: bool,
        obs_version: u32,
    ) -> PyResult<Self> {
        let obs_dim = obs_dim_for_version(obs_version)?;
        let constants: GameConstants = serde_json::from_str(constants_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid constants JSON: {e}")))?;
        let arena_def: ArenaDef = serde_json::from_str(arena_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid arena JSON: {e}")))?;
        let arena = Arena::from_def(arena_def);
        let mut world = SimWorld::new(constants, arena, seed, active_players);
        world.set_powerups_enabled(powerups_enabled);
        world.merged_dash_slash = merged_dash_slash;
        Ok(Self {
            world,
            obs_buf: vec![0.0f32; NUM_PLAYERS * obs_dim],
            obs_dim,
        })
    }

    #[pyo3(signature = (seed, active_players=None, powerups_enabled=None, merged_dash_slash=None))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seed: u64,
        active_players: Option<usize>,
        powerups_enabled: Option<bool>,
        merged_dash_slash: Option<bool>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if let Some(n) = active_players {
            self.world.active_players = n.clamp(1, NUM_PLAYERS);
        }
        if let Some(enabled) = powerups_enabled {
            self.world.set_powerups_enabled(enabled);
        }
        if let Some(merged) = merged_dash_slash {
            self.world.merged_dash_slash = merged;
        }
        self.world.reset(seed);
        self.world.write_observations_dim(&mut self.obs_buf, self.obs_dim);
        let arr = PyArray1::from_slice(py, &self.obs_buf).reshape([NUM_PLAYERS, self.obs_dim])?;
        Ok(arr)
    }

    /// Fast step accepting a (6, 5) float32 numpy array and returning:
    /// (obs_6x179, rewards_6, alive_6, done, truncated, winner_id)
    #[allow(clippy::type_complexity)]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        bool,
        bool,
        Option<u8>,
    )> {
        let shape = actions.shape();
        if shape != [NUM_PLAYERS, ACTION_DIM] {
            return Err(PyValueError::new_err(format!(
                "Expected actions of shape ({NUM_PLAYERS}, {ACTION_DIM}), got {:?}",
                shape
            )));
        }

        let mut act_arr = [[0.0f32; ACTION_DIM]; NUM_PLAYERS];
        // as_slice() also accepts column-major arrays. Flat offsets require C order.
        if actions.is_c_contiguous() {
            let slice = actions.as_slice()?;
            for i in 0..NUM_PLAYERS {
                let off = i * ACTION_DIM;
                act_arr[i].copy_from_slice(&slice[off..off + ACTION_DIM]);
            }
        } else {
            let view = actions.as_array();
            for i in 0..NUM_PLAYERS {
                for j in 0..ACTION_DIM {
                    act_arr[i][j] = view[[i, j]];
                }
            }
        }

        self.world.step(&act_arr);
        self.world.write_observations_dim(&mut self.obs_buf, self.obs_dim);

        let mut rewards = [0.0f32; NUM_PLAYERS];
        let mut alive = [false; NUM_PLAYERS];
        let winner = self.world.winner_id;

        for i in 0..NUM_PLAYERS {
            let p = &self.world.players[i];
            alive[i] = p.alive;
            let mut r = 0.0f32;
            r += p.tick_kills as f32 * 1.0;
            r += p.tick_shield_breaks_dealt as f32 * 0.35;
            r += p.tick_parries as f32 * 0.25;
            r += p.tick_pickups as f32 * 0.15;
            if p.tick_died {
                r -= 1.0;
            } else if p.alive {
                r += 0.001; // small survival shaping per tick
            }
            if self.world.done && winner == Some(i as u8) {
                r += 2.0;
            }
            rewards[i] = r;
        }

        let obs_py = PyArray1::from_slice(py, &self.obs_buf).reshape([NUM_PLAYERS, self.obs_dim])?;
        let rew_py = PyArray1::from_slice(py, &rewards);
        let alive_py = PyArray1::from_slice(py, &alive);

        Ok((
            obs_py,
            rew_py,
            alive_py,
            self.world.done,
            self.world.truncated,
            winner,
        ))
    }

    /// Return the compact (6, 15) int32 per-tick event counter table for the most recent step.
    fn get_tick_extra<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        PyArray1::from_iter(py, self.world.tick_extra.iter().flatten().copied()).reshape([NUM_PLAYERS, 8])
    }

    fn get_tick_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let mut flat = [0i32; NUM_PLAYERS * TICK_STATS_DIM];
        for i in 0..NUM_PLAYERS {
            let off = i * TICK_STATS_DIM;
            flat[off..off + TICK_STATS_DIM].copy_from_slice(&self.world.tick_stats[i]);
        }
        let arr = PyArray1::from_slice(py, &flat).reshape([NUM_PLAYERS, TICK_STATS_DIM])?;
        Ok(arr)
    }

    /// Ultra-fast pure headless step (no Python numpy allocation and no obs computation) for tight soak/bench loops.
    fn step_fast(&mut self, actions: PyReadonlyArray2<'_, f32>) -> PyResult<(bool, bool, Option<u8>)> {
        let shape = actions.shape();
        if shape != [NUM_PLAYERS, ACTION_DIM] {
            return Err(PyValueError::new_err(format!(
                "Expected actions of shape ({NUM_PLAYERS}, {ACTION_DIM}), got {:?}",
                shape
            )));
        }
        let mut act_arr = [[0.0f32; ACTION_DIM]; NUM_PLAYERS];
        if actions.is_c_contiguous() {
            let slice = actions.as_slice()?;
            for i in 0..NUM_PLAYERS {
                let off = i * ACTION_DIM;
                act_arr[i].copy_from_slice(&slice[off..off + ACTION_DIM]);
            }
        } else {
            let view = actions.as_array();
            for i in 0..NUM_PLAYERS {
                for j in 0..ACTION_DIM {
                    act_arr[i][j] = view[[i, j]];
                }
            }
        }
        self.world.step(&act_arr);
        Ok((self.world.done, self.world.truncated, self.world.winner_id))
    }

    /// Observations of either version (1 or 2) for the current tick, independent of `obs_version`.
    fn get_observations_version<'py>(&self, py: Python<'py>, version: u32) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let dim = obs_dim_for_version(version)?;
        let mut buf = vec![0.0f32; NUM_PLAYERS * dim];
        self.world.write_observations_dim(&mut buf, dim);
        let arr = PyArray1::from_slice(py, &buf).reshape([NUM_PLAYERS, dim])?;
        Ok(arr)
    }

    fn get_observations<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        self.world.write_observations_dim(&mut self.obs_buf, self.obs_dim);
        let arr = PyArray1::from_slice(py, &self.obs_buf).reshape([NUM_PLAYERS, self.obs_dim])?;
        Ok(arr)
    }

    /// Export Replay JSON v1 frame dictionary.
    fn get_snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let frame = PyDict::new(py);
        frame.set_item("tick", self.world.tick)?;
        frame.set_item("zone_radius", self.world.zone_radius)?;
        frame.set_item("is_shrinking", self.world.is_shrinking())?;
        frame.set_item("boundary_shrinking", self.world.sd_shrinking)?;
        let lb = &self.world.live_bounds;
        frame.set_item("live_bounds", vec![lb.min_x, lb.min_y, lb.max_x, lb.max_y])?;

        let charge_max = self.world.constants.boomerang.max_charge_time_s.max(1e-4);
        let players_list = PyList::empty(py);
        for p in &self.world.players {
            let pd = PyDict::new(py);
            pd.set_item("id", p.id)?;
            pd.set_item("x", p.x)?;
            pd.set_item("y", p.y)?;
            pd.set_item("vx", p.vx)?;
            pd.set_item("vy", p.vy)?;
            pd.set_item("facing", p.facing)?;
            pd.set_item("alive", p.alive)?;
            pd.set_item("dashing", p.dashing)?;
            pd.set_item("dash_cd", p.dash_cd)?;
            pd.set_item("slashing", p.slashing)?;
            pd.set_item("is_lunging", p.is_lunging)?;
            pd.set_item("is_stunned", p.stun_timer > 0.0)?;
            pd.set_item("is_falling", p.is_falling)?;
            pd.set_item("out_of_bounds", p.oob_timer > 0.0)?;
            pd.set_item("slash_cd", p.slash_cd)?;
            let slash_rem = if p.slashing {
                (p.slash_total_duration - p.slash_phase_timer).max(0.0)
            } else {
                0.0
            };
            pd.set_item("slash_timer", slash_rem)?;
            // Actor.StartFall: IsFalling anim for fall_duration (0.74 s off a cliff, else 0.66 s)
            pd.set_item("falling", p.is_falling)?;
            pd.set_item("fall_timer", p.fall_timer)?;
            pd.set_item("fall_duration", p.fall_duration)?;
            pd.set_item("lunging", p.is_lunging)?;
            pd.set_item("stunned", p.stun_timer > 0.0)?;
            pd.set_item("charging", p.charging)?;
            pd.set_item("aim_timer", p.charge_timer)?;
            pd.set_item("charge_level", (p.charge_timer / charge_max).clamp(0.0, 1.0))?;
            // Presentation-only flags for the viewer's combat animations (read-only, no sim effect).
            pd.set_item("is_aiming", p.is_aiming)?;
            pd.set_item("is_disarming", p.is_disarming)?;
            pd.set_item("retrieving", p.retrieve_charge > 0.0)?;
            // The sim has no spawn/appear phase (players start active), so this is always false.
            pd.set_item("spawning", false)?;
            pd.set_item("boomerangs_held", p.boomerangs_held)?;
            pd.set_item("shield", p.has_powerup(PowerUpKind::Shield))?;
            pd.set_item("powerups", p.active_powerup_names())?;
            // Every active PowerupType by its game name, pickup order first (powerups.rs).
            pd.set_item("active_powerups", p.pw_active_names())?;
            pd.set_item("reverse_inputs_s", if p.pw.has(crate::sim::powerups::pt::REVERSE_INPUTS) { p.pw.timer.max(0.0) } else { 0.0 })?;
            pd.set_item("kills", p.kills)?;
            // Slime / freeze (SlimeDisc), powerups_disc.rs
            pd.set_item("slimed", p.pw.ice.slimed)?;
            pd.set_item("frozen", p.pw.ice.frozen)?;
            pd.set_item("frozen_s", if p.pw.ice.frozen { (7.0 - p.pw.ice.freeze_timer).max(0.0) } else { 0.0 })?;
            pd.set_item("on_fire", p.is_on_fire)?;
            pd.set_item("disguised", p.is_disguised)?;
            if p.in_manhole() {
                // [1 going down / 2 coming up, seconds, which one]
                pd.set_item("manhole", (p.manhole, p.manhole_timer, p.manhole_id))?;
            }
            players_list.append(pd)?;
        }
        frame.set_item("players", players_list)?;
        if self.world.any_decoy() {
            let l = PyList::empty(py);
            for (o, q) in self.world.decoys.iter().enumerate().filter(|(_, q)| q.body.alive) {
                let d = PyDict::new(py);
                d.set_item("owner_id", o)?;
                d.set_item("x", q.body.x)?;
                d.set_item("y", q.body.y)?;
                d.set_item("vx", q.body.vx)?;
                d.set_item("vy", q.body.vy)?;
                d.set_item("facing", q.body.facing)?;
                d.set_item("dashing", q.body.dashing)?;
                d.set_item("is_falling", q.body.is_falling)?;
                d.set_item("fall_timer", q.body.fall_timer)?;
                d.set_item("boomerangs_held", q.discs)?;
                l.append(d)?;
            }
            frame.set_item("decoys", l)?;
        }
        if !self.world.moving_walls.is_empty() {
            let mw = PyList::empty(py);
            for (i, st) in self.world.moving_walls.iter().enumerate() {
                let wi = self.world.arena.moving_walls[i].wall_index;
                let (cx, cy) = self.world.arena.solid_walls[wi].center().unwrap_or((0.0, 0.0));
                let d = PyDict::new(py);
                d.set_item("wall_index", wi)?;
                d.set_item("x", cx)?;
                d.set_item("y", cy)?;
                d.set_item("pos_index", st.pos_index)?;
                d.set_item("state", format!("{:?}", st.phase))?;
                d.set_item("move_percent", st.move_percent)?;
                mw.append(d)?;
            }
            frame.set_item("moving_walls", mw)?;
        }
        if !self.world.switch_cd.is_empty() {
            frame.set_item("switch_cooldowns", self.world.switch_cd.clone())?;
        }
        if !self.world.rotators.is_empty() {
            let l = PyList::empty(py);
            for (r, st) in self.world.arena.rotators.iter().zip(&self.world.rotators) {
                let d = PyDict::new(py);
                d.set_item("wall_index", r.wall_index)?;
                d.set_item("x", r.cx)?;
                d.set_item("y", r.cy)?;
                d.set_item("angle", 2.0 * st.q.0.atan2(st.q.1))?;
                d.set_item("dur", st.dur)?;
                d.set_item("clockwise", st.clockwise)?;
                l.append(d)?;
            }
            frame.set_item("rotators", l)?;
        }
        if !self.world.floors.is_empty() {
            let l = PyList::empty(py);
            for (f, st) in self.world.arena.moving_floors.iter().zip(&self.world.floors) {
                let d = PyDict::new(py);
                d.set_item("x", st.x)?;
                d.set_item("y", st.y)?;
                d.set_item("angle", (st.rot - f.rot_deg).to_radians())?;
                d.set_item("move_percent", st.move_percent)?;
                d.set_item("vx", st.vel.0)?;
                d.set_item("vy", st.vel.1)?;
                if f.reactive.is_some() {
                    d.set_item("state", format!("{:?}", st.phase))?;
                }
                l.append(d)?;
            }
            frame.set_item("moving_floors", l)?;
        }
        if !self.world.paths.is_empty() {
            let l = PyList::empty(py);
            for (p, st) in self.world.arena.path_movers.iter().zip(&self.world.paths) {
                let d = PyDict::new(py);
                d.set_item("wall_index", p.wall_index)?;
                d.set_item("x", st.x)?;
                d.set_item("y", st.y)?;
                d.set_item("angle", (st.rot - p.rot_deg).to_radians())?;
                d.set_item("vx", st.vel.0)?;
                d.set_item("vy", st.vel.1)?;
                l.append(d)?;
            }
            frame.set_item("path_movers", l)?;
        }
        if !self.world.turntables.is_empty() {
            // AutoRotate.angle in degrees: 0 is the pose the scene is drawn in
            frame.set_item("turntables", self.world.turntables.clone())?;
        }
        if !self.world.traps.is_empty() {
            let l: Vec<(u8, f32)> = self.world.traps.iter().map(|t| (t.phase as u8, t.timer)).collect();
            frame.set_item("trap_floors", l)?;
        }
        if !self.world.falling.tiles.is_empty() {
            let l: Vec<(u8, f32)> = self.world.falling.tiles.iter().map(|&(p, t)| (p as u8, t)).collect();
            frame.set_item("falling_tiles", l)?;
        }

        let orbit_shield_dur = self.world.constants.boomerang.orbit_shield_duration_s.max(1e-4);
        let booms_list = PyList::empty(py);
        for (slot, b) in self.world.boomerangs.iter().enumerate() {
            if !b.active {
                continue;
            }
            let bd = PyDict::new(py);
            bd.set_item("slot", slot)?;
            bd.set_item("id", b.id)?;
            bd.set_item("owner_id", b.owner_id)?;
            bd.set_item("x", b.x)?;
            bd.set_item("y", b.y)?;
            bd.set_item("vx", b.vx)?;
            bd.set_item("vy", b.vy)?;
            bd.set_item("spin_angle", b.spin_angle)?;
            bd.set_item("state", b.state.as_str())?;
            bd.set_item("explosive", b.explosive)?;
            bd.set_item("returning", b.state == BoomerangState::Returning)?;
            bd.set_item("just_deflected", b.was_just_deflected)?;
            bd.set_item("orbit_charged", b.orbit_is_charged)?;
            let orbit_progress = if b.state == BoomerangState::Returning && b.orbit_timer > 0.0 {
                (b.orbit_timer / orbit_shield_dur).clamp(0.0, 1.0)
            } else {
                0.0
            };
            bd.set_item("orbit_progress", orbit_progress)?;
            // Disc powerups (powerups_disc.rs): Disc.movement by name, mini disc, discPowerup
            bd.set_item("movement", SimWorld::pwd_movement_name(b))?;
            bd.set_item("is_mini", b.is_mini)?;
            bd.set_item("disc_powerups", crate::sim::powerups::pt_names_of_mask(b.dp.pw))?;
            bd.set_item("drilling", b.dp.is_drilling)?;
            bd.set_item("burning", b.is_burning)?;
            bd.set_item("sliming", b.dp.is_sliming)?;
            // for the viewer's sounds: walls and discs hit so far, Disc.aimPower, and the speed it can reach
            bd.set_item("bounces", b.bounces)?;
            bd.set_item("aim_power", b.aim_power)?;
            bd.set_item("speed_limit", b.speed_limit)?;
            booms_list.append(bd)?;
        }
        frame.set_item("boomerangs", booms_list)?;

        let powerups_list = PyList::empty(py);
        for (bi, bk) in self.world.books.iter().enumerate() {
            if !bk.active {
                continue;
            }
            let kd = PyDict::new(py);
            kd.set_item("id", bk.id)?;
            kd.set_item("x", bk.x)?;
            kd.set_item("y", bk.y)?;
            // A book's power is rolled when it is picked up (Powerup.GetCollected), not before.
            kd.set_item("kind", "random")?;
            kd.set_item("collected", self.world.pm.book_collected[bi])?;
            powerups_list.append(kd)?;
        }
        frame.set_item("powerups", powerups_list)?;
        // LevelManager.levelBoundaryOwner: who started a ShrinkingBounds shrink this round (kill credit).
        frame.set_item("boundary_owner", self.world.pm.boundary_owner)?;
        // CellManager fire / ice cells: (x, y, type 1 fire 2 ice, remaining_s, owner or -1)
        frame.set_item("cells", self.world.cells_list())?;
        let ex_list = PyList::empty(py);
        for ex in self.world.explosions.iter().filter(|e| e.active) {
            let ed = PyDict::new(py);
            ed.set_item("x", ex.x)?;
            ed.set_item("y", ex.y)?;
            ed.set_item("radius", ex.current_radius())?;
            ed.set_item("kind", ["normal", "fire", "freeze"][ex.kind.min(2) as usize])?;
            ed.set_item("owner_id", ex.owner_id)?;
            ex_list.append(ed)?;
        }
        frame.set_item("explosions", ex_list)?;

        let broken_list = PyList::empty(py);
        for (i, &is_broken) in self.world.prop_broken.iter().enumerate() {
            if is_broken {
                broken_list.append(&self.world.arena.breakable_props[i].id)?;
            }
        }
        frame.set_item("broken_prop_ids", broken_list)?;

        let events_list = PyList::empty(py);
        for ev in &self.world.events {
            let ed = PyDict::new(py);
            ed.set_item("type", ev.event_type)?;
            ed.set_item("tick", ev.tick)?;
            ed.set_item("killer_id", ev.killer_id)?;
            ed.set_item("victim_id", ev.victim_id)?;
            ed.set_item("cause", ev.cause)?;
            ed.set_item("x", ev.x)?;
            ed.set_item("y", ev.y)?;
            events_list.append(ed)?;
        }
        frame.set_item("events", events_list)?;

        Ok(frame)
    }

    #[getter]
    fn tick(&self) -> u32 {
        self.world.tick
    }

    #[getter]
    fn done(&self) -> bool {
        self.world.done
    }

    #[getter]
    fn truncated(&self) -> bool {
        self.world.truncated
    }

    #[getter]
    fn winner_id(&self) -> Option<u8> {
        self.world.winner_id
    }

    #[getter]
    fn zone_radius(&self) -> f32 {
        self.world.zone_radius
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.world.seed
    }

    #[getter]
    fn active_players(&self) -> usize {
        self.world.active_players
    }

    #[getter]
    fn powerups_enabled(&self) -> bool {
        self.world.powerups_enabled
    }

    #[setter(powerups_enabled)]
    fn set_powerups_enabled_prop(&mut self, enabled: bool) {
        self.world.set_powerups_enabled(enabled);
    }

    #[getter]
    fn merged_dash_slash(&self) -> bool {
        self.world.merged_dash_slash
    }

    #[setter(merged_dash_slash)]
    fn set_merged_dash_slash_prop(&mut self, enabled: bool) {
        self.world.merged_dash_slash = enabled;
    }

    /// PlayerInput's failed-input buffer (PlayerInput.cs:104-175, 216-247). Default on.
    #[getter]
    fn input_buffer(&self) -> bool {
        self.world.input_buffer
    }

    #[setter(input_buffer)]
    fn set_input_buffer_prop(&mut self, enabled: bool) {
        self.world.input_buffer = enabled;
    }

    /// Limit the stick to length 1 (default). The game's own bots exceed it; replays of them turn it off.
    #[getter]
    fn clamp_move(&self) -> bool {
        self.world.clamp_move
    }

    #[setter(clamp_move)]
    fn set_clamp_move_prop(&mut self, enabled: bool) {
        self.world.clamp_move = enabled;
    }

    /// Fresh dash / attack presses see the pre-Update state (PlayerInput.Update runs before
    /// Actor.Update). Default on; parity tools replaying recorded accepted presses turn it off.
    #[getter]
    fn press_gate(&self) -> bool {
        self.world.press_gate
    }

    #[setter(press_gate)]
    fn set_press_gate_prop(&mut self, enabled: bool) {
        self.world.press_gate = enabled;
    }

    fn set_merged_dash_slash(&mut self, enabled: bool) {
        self.world.merged_dash_slash = enabled;
    }

    fn get_player_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for p in &self.world.players {
            let d = PyDict::new(py);
            d.set_item("id", p.id)?;
            d.set_item("alive", p.alive)?;
            d.set_item("kills", p.kills)?;
            d.set_item("parries", p.parries)?;
            d.set_item("shield_breaks_dealt", p.shield_breaks_dealt)?;
            d.set_item("powerups_picked", p.powerups_picked)?;
            out.append(d)?;
        }
        Ok(out)
    }

    fn check_invariants(&self) -> PyResult<()> {
        self.world
            .check_invariants()
            .map_err(PyValueError::new_err)
    }

    fn player_overlaps_solid_wall(&self, player_id: usize) -> bool {
        self.world.player_overlaps_solid_wall(player_id)
    }

    // ---- Deterministic test-setup helpers (used in tests/test_physics.py) ----

    fn debug_set_player_pose(&mut self, player_id: usize, x: f32, y: f32, facing: f32) -> PyResult<()> {
        if player_id >= NUM_PLAYERS {
            return Err(PyValueError::new_err("Invalid player_id"));
        }
        let fx = facing.cos();
        let fy = facing.sin();
        let p = &mut self.world.players[player_id];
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
        p.can_walk = true;
        p.can_rotate = true;
        p.can_dash = true;
        p.stun_timer = 0.0;
        p.stun_over = false;
        p.stunned_dir_x = fx;
        p.stunned_dir_y = fy;
        p.aim_move_lag = 0.0;
        p.is_falling = false;
        p.fall_timer = 0.0;
        p.fall_duration = 0.66;
        p.falls_saved = 0;
        p.slide_factor = 1.0;
        p.drag = self.world.constants.movement.drag;
        p.is_on_wet_floor = false;
        p.time_scaler = 1.0;
        p.dashing = false;
        p.dash_timer = self.world.constants.dash.duration_s;
        p.dash_total_duration = self.world.constants.dash.duration_s;
        p.dash_force = 0.0;
        p.current_dash_amt = 0.0;
        p.dash_cd = 0.0;
        p.stop_dash_on_hazards = false;
        p.slashing = false;
        p.is_disarming = false;
        p.is_cooling_attack = false;
        p.is_lunging = false;
        p.attacks_left = p.boomerangs_held;
        p.disarms_left = 1;
        p.slash_cd = 0.0;
        p.lunge_timer = 0.0;
        p.lunge_lock_timer = 0.0;
        p.stop_lunge_on_hazards = false;
        p.invuln_timer = 0.0;
        p.charging = false;
        p.is_aiming = false;
        p.charge_timer = 0.0;
        p.prev_throw_hold = false;
        p.input_throw_blocked = false;
        p.input_buf_len = 0;
        p.input_buf_pos = 0;
        p.retrieve_charge = 0.0;
        p.push_timer = 0.0;
        p.push_duration = 0.0;
        p.push_strength = 0.0;
        p.oob_timer = 0.0;
        p.oob_duration = 3.0;
        p.has_fire_powerup = false;
        p.is_on_fire = false;
        p.burn_timer = 0.0;
        p.burn_duration = 2.5;
        p.fire_owner = None;
        p.fire_distance = 0.0;
        p.extinguish_amount = 0.0;
        p.pending_discs = 0;
        p.deflected_disc_timers = [0; MAX_BOOMERANGS];
        p.deflected_player_timers = [0; NUM_PLAYERS];
        p.clear_aim_queue();
        Ok(())
    }

    /// Parity harness: load a recorded real-game player state (player-diameter units).
    #[pyo3(signature = (player_id, x, y, vx, vy, facing, boomerangs_held, alive=true, disarmed=false))]
    fn debug_set_player_kinematics(
        &mut self,
        player_id: usize,
        x: f32,
        y: f32,
        vx: f32,
        vy: f32,
        facing: f32,
        boomerangs_held: u8,
        alive: bool,
        disarmed: bool,
    ) -> PyResult<()> {
        self.debug_set_player_pose(player_id, x, y, facing)?;
        let p = &mut self.world.players[player_id];
        p.prev_x = x;
        p.prev_y = y;
        p.prev_ride = (x, y);
        p.prev_facing = facing;
        p.vx = vx;
        p.vy = vy;
        p.vs_x = vx;
        p.vs_y = vy;
        p.boomerangs_held = boomerangs_held.min(p.max_boomerangs.max(2));
        p.attacks_left = p.boomerangs_held;
        p.alive = alive;
        p.disarmed = disarmed;
        Ok(())
    }

    /// Parity harness: set extra per-player state by field name (player-diameter units).
    /// Unknown keys raise, so the harness can't silently load nothing.
    fn debug_set_player_fields(&mut self, player_id: usize, fields: &Bound<'_, PyDict>) -> PyResult<()> {
        self.set_player_state(player_id, fields)
    }

    /// Parity: player `owner`'s decoy as recorded (`fields` as in set_player_state), or none, and
    /// whether this round's one has been made.
    #[pyo3(signature = (owner, created, fast=false, fields=None))]
    fn debug_set_decoy(&mut self, owner: usize, created: bool, fast: bool, fields: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        if owner >= NUM_PLAYERS {
            return Err(PyValueError::new_err("Invalid owner"));
        }
        let mut d = crate::sim::decoys::Decoy::none(owner);
        (d.created, d.fast, d.age, d.discs) = (created, fast, 1, 1);
        self.world.decoys[owner] = d;
        if let Some(f) = fields {
            self.world.decoys[owner].body.alive = true;
            let mut res = Ok(());
            std::mem::swap(&mut self.world.players[owner], &mut self.world.decoys[owner].body);
            if let Err(e) = self.set_player_state(owner, f) {
                res = Err(e);
            }
            std::mem::swap(&mut self.world.players[owner], &mut self.world.decoys[owner].body);
            return res;
        }
        Ok(())
    }

    /// Parity: the stick (and dash direction) the game's decoy AI gave for the next step.
    /// `dead_s`: how long its owner has been gone, for the wall-clock wait that ends in 0.333 s.
    #[pyo3(signature = (owner, mx, my, dash=None, dead_s=None))]
    fn debug_feed_decoy(&mut self, owner: usize, mx: f32, my: f32, dash: Option<(f32, f32)>, dead_s: Option<f32>) {
        if owner < NUM_PLAYERS {
            self.world.decoys[owner].feed = Some(crate::sim::decoys::DecoyFeed { mv: (mx, my), dash });
            if let Some(s) = dead_s {
                (self.world.decoys[owner].owner_dead_s, self.world.decoys[owner].owner_was_dead) = (s, true);
            }
        }
    }

    /// Parity hook: set arbitrary player state fields from a Python dict (pd units).
    fn set_player_state(&mut self, player_id: usize, fields: &Bound<'_, PyDict>) -> PyResult<()> {
        if player_id >= NUM_PLAYERS {
            return Err(PyValueError::new_err("Invalid player_id"));
        }
        let mut hazard_from: Option<(f32, f32, f32, f32)> = None;
        for (k, v) in fields.iter() {
            let key: String = k.extract()?;
            if key == "dash_hazard_from" {
                hazard_from = Some(v.extract()?);
            }
        }
        let p = &mut self.world.players[player_id];
        let mut saw_can_dash = false;
        let mut saw_is_lunging = false;
        let mut saw_is_aiming = false;
        let mut saw_is_cooling = false;
        let mut saw_is_disarming = false;
        let mut saw_attacks_left = false;
        let mut saw_held = false;
        let mut saw_disarms_left = false;
        let mut saw_dash_cd = false;
        let mut saw_lunge_lock = false;
        let mut saw_slash_cd = false;
        let mut saw_charging = false;

        for (k, v) in fields.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "x" => p.x = v.extract()?,
                "y" => p.y = v.extract()?,
                "vx" => p.vx = v.extract()?,
                "vy" => p.vy = v.extract()?,
                "vs_x" | "vx_stored" => p.vs_x = v.extract()?,
                "vs_y" | "vy_stored" => p.vs_y = v.extract()?,
                "facing" => p.facing = v.extract()?,
                "alive" => p.alive = v.extract()?,
                "boomerangs_held" => {
                    let h: u8 = v.extract()?;
                    p.boomerangs_held = h.min(p.max_boomerangs.max(2));
                    saw_held = true;
                }
                "dashing" => p.dashing = v.extract()?,
                "dash_timer" => p.dash_timer = v.extract()?,
                "dash_total_duration" => p.dash_total_duration = v.extract()?,
                "dash_force" => p.dash_force = v.extract()?,
                "current_dash_amt" => p.current_dash_amt = v.extract()?,
                "dash_dir_x" => p.dash_dir_x = v.extract()?,
                "dash_dir_y" => p.dash_dir_y = v.extract()?,
                "dash_cd" => {
                    p.dash_cd = v.extract()?;
                    saw_dash_cd = true;
                }
                "stop_dash_on_hazards" => p.stop_dash_on_hazards = v.extract()?,
                "can_walk" => p.can_walk = v.extract()?,
                "can_rotate" => p.can_rotate = v.extract()?,
                "can_dash" => {
                    p.can_dash = v.extract()?;
                    saw_can_dash = true;
                }
                "lunge_timer" => p.lunge_timer = v.extract()?,
                "lunge_lock_timer" => {
                    p.lunge_lock_timer = v.extract()?;
                    saw_lunge_lock = true;
                }
                "is_lunging" => {
                    p.is_lunging = v.extract()?;
                    saw_is_lunging = true;
                }
                "lunge_dir_x" => p.lunge_dir_x = v.extract()?,
                "lunge_dir_y" => p.lunge_dir_y = v.extract()?,
                "stop_lunge_on_hazards" => p.stop_lunge_on_hazards = v.extract()?,
                "stun_timer" => {
                    p.stun_timer = v.extract()?;
                    (p.stun_elapsed, p.stun_total) = (0.0, p.stun_timer);
                }
                "stun_clock" => {
                    // (stunTimer, pushStunDuration) as the game holds them
                    (p.stun_elapsed, p.stun_total) = v.extract()?;
                    p.stun_timer = (p.stun_total - p.stun_elapsed).max(1e-7);
                    p.stun_over = p.stun_elapsed >= p.stun_total;
                }
                "stun_over" => p.stun_over = v.extract()?,
                "stunned_dir_x" => p.stunned_dir_x = v.extract()?,
                "stunned_dir_y" => p.stunned_dir_y = v.extract()?,
                "aim_move_lag" => p.aim_move_lag = v.extract()?,
                "charging" => {
                    p.charging = v.extract()?;
                    saw_charging = true;
                }
                "is_aiming" => {
                    p.is_aiming = v.extract()?;
                    saw_is_aiming = true;
                }
                "charge_timer" => p.charge_timer = v.extract()?,
                "retrieve_charge" => p.retrieve_charge = v.extract()?,
                "slashing" => p.slashing = v.extract()?,
                // Shield powerup active (recordings: is_shielded)
                "shield" => {
                    let on: bool = v.extract()?;
                    p.powerups[crate::state::PowerUpKind::Shield as usize] = on;
                }
                "caffeinated" => {
                    let on: bool = v.extract()?;
                    p.powerups[crate::state::PowerUpKind::Caffeinated as usize] = on;
                }
                "extra_boomerang" => {
                    let on: bool = v.extract()?;
                    p.powerups[crate::state::PowerUpKind::ExtraBoomerang as usize] = on;
                    if on {
                        p.max_boomerangs = 2;
                    }
                }
                "explosive" => {
                    let on: bool = v.extract()?;
                    p.powerups[crate::state::PowerUpKind::Explosive as usize] = on;
                }
                "dash_through_walls" => {
                    let on: bool = v.extract()?;
                    p.powerups[crate::state::PowerUpKind::DashThroughWalls as usize] = on;
                }
                "has_fire" => p.has_fire_powerup = v.extract()?,
                "is_on_fire" => p.is_on_fire = v.extract()?,
                "burn_timer" => p.burn_timer = v.extract()?,
                "burn_duration" => p.burn_duration = v.extract()?,
                "slime_timing" => p.pw.ice.slime_timing = v.extract()?,
                "slime_timer" => p.pw.ice.slime_timer = v.extract()?,
                "slimed" => p.pw.ice.slimed = v.extract()?,
                "frozen" => p.pw.ice.frozen = v.extract()?,
                "freeze_timer" => p.pw.ice.freeze_timer = v.extract()?,
                "chip_timer" => p.pw.ice.chip_timer = v.extract()?,
                "minis_collected" => p.pw.ice.minis_collected = v.extract()?,
                "minis_required" => p.pw.ice.minis_required = v.extract()?,
                "force_teleport" => p.pw.ice.force_teleport = v.extract()?,
                "fire_owner" => {
                    let ow: i32 = v.extract()?;
                    p.fire_owner = if ow >= 0 && (ow as usize) < NUM_PLAYERS {
                        Some(ow as u8)
                    } else {
                        None
                    };
                }
                // [(boomerang slot, physics frames left)]: Actor.deflectedColliders for this player
                "deflected_disc_frames" => {
                    let lst: Vec<(usize, u8)> = v.extract()?;
                    p.deflected_disc_timers = [0; MAX_BOOMERANGS];
                    for (slot, frames) in lst {
                        if slot < MAX_BOOMERANGS {
                            p.deflected_disc_timers[slot] = frames;
                        }
                    }
                }
                // [(other player slot, physics frames left)]: Actor.deflectedColliders for MeleeCollider/ShieldCollider
                "deflected_player_frames" => {
                    let lst: Vec<(usize, u8)> = v.extract()?;
                    p.deflected_player_timers = [0; NUM_PLAYERS];
                    for (slot, frames) in lst {
                        if slot < NUM_PLAYERS {
                            p.deflected_player_timers[slot] = frames;
                        }
                    }
                }
                "is_disarming" => {
                    p.is_disarming = v.extract()?;
                    saw_is_disarming = true;
                }
                "is_cooling_attack" => {
                    p.is_cooling_attack = v.extract()?;
                    saw_is_cooling = true;
                }
                "attacks_left" => {
                    p.attacks_left = v.extract()?;
                    saw_attacks_left = true;
                }
                "disarms_left" => {
                    p.disarms_left = v.extract()?;
                    saw_disarms_left = true;
                }
                "slash_phase_timer" => p.slash_phase_timer = v.extract()?,
                "slash_total_duration" => p.slash_total_duration = v.extract()?,
                "slash_touch_mask" => p.slash_touch_mask = v.extract()?,
                "slash_shield_mask" => p.slash_shield_mask = v.extract()?,
                "slash_disc_touch_mask" => p.slash_disc_touch_mask = v.extract()?,
                "slash_switch_mask" => p.slash_switch_mask = v.extract()?,
                "just_vulnerable" => p.just_vulnerable = v.extract()?,
                "dead_wait" => p.dead_wait = v.extract()?,
                "dead_time" => p.dead_time = v.extract()?,
                "slash_hit_players_mask" => p.slash_hit_players_mask = v.extract()?,
                "slash_cd" => {
                    p.slash_cd = v.extract()?;
                    saw_slash_cd = true;
                }
                "invuln_timer" => p.invuln_timer = v.extract()?,
                "prev_throw_hold" => p.prev_throw_hold = v.extract()?,
                "refused_press" => p.refused_press = v.extract()?,
                "tap_repress" => {
                    // Only the parity tools' tap-throw latch sends this key: the release it forces
                    // is one the recording shows accepted, so it skips the pre-Update gate (a tick
                    // with two Updates re-arms in its second one: 17_r4_LevelMaze(002647) t769-770).
                    p.tap_repress = v.extract()?;
                    p.press_accepted = true;
                }
                "press_accepted" => p.press_accepted = v.extract()?,
                "input_throw_blocked" => p.input_throw_blocked = v.extract()?,
                "disarmed" => p.disarmed = v.extract()?,
                "dash_hazard_from" => {}
                "push_timer" => p.push_timer = v.extract()?,
                "push_duration" => p.push_duration = v.extract()?,
                "push_dir_x" => p.push_dir_x = v.extract()?,
                "push_dir_y" => p.push_dir_y = v.extract()?,
                "push_strength" => p.push_strength = v.extract()?,
                "slide_factor" => p.slide_factor = v.extract()?,
                "drag" => p.drag = v.extract()?,
                "is_on_wet_floor" => p.is_on_wet_floor = v.extract()?,
                "time_scaler" => p.time_scaler = v.extract()?,
                "edge_assist" => p.edge_assist = v.extract()?,
                "is_falling" => p.is_falling = v.extract()?,
                "fall_timer" => p.fall_timer = v.extract()?,
                "fall_duration" => p.fall_duration = v.extract()?,
                "falls_saved" => p.falls_saved = v.extract()?,
                "killer" => p.killer = v.extract()?,
                "manhole" => (p.manhole, p.manhole_id, p.manhole_timer) = v.extract()?,
                "manhole_draw" => p.manhole_draw = v.extract()?,
                "floor" => p.floor = u8::try_from(v.extract::<i32>()?).ok(),
                "killer_timer" => p.killer_timer = v.extract()?,
                "phasing_wall" => p.phasing_wall = v.extract()?,
                "oob_timer" => p.oob_timer = v.extract()?,
                "oob_duration" => p.oob_duration = v.extract()?,
                "prev_x" => {
                    p.prev_x = v.extract()?;
                    p.prev_ride.0 = p.prev_x;
                }
                "prev_facing" => p.prev_facing = v.extract()?,
                "prev_y" => {
                    p.prev_y = v.extract()?;
                    p.prev_ride.1 = p.prev_y;
                }
                "prev_ride" => p.prev_ride = v.extract()?,
                "last_input_x" | "last_input_move_x" => p.last_input_x = v.extract()?,
                "snap_raw" => p.snap_raw = v.extract()?,
                "snap_aim_x" => {
                    let y = p.snap_aim.map(|a| a.1).unwrap_or(0.0);
                    p.snap_aim = Some((v.extract()?, y));
                }
                "snap_aim_y" => {
                    let x = p.snap_aim.map(|a| a.0).unwrap_or(0.0);
                    p.snap_aim = Some((x, v.extract()?));
                }
                "last_input_y" | "last_input_move_y" => p.last_input_y = v.extract()?,
                "last_rot_x" | "last_rotation_x" => p.last_rot_x = v.extract()?,
                "last_rot_y" | "last_rotation_y" => p.last_rot_y = v.extract()?,
                "portal_touch" => p.portal_touch = v.extract()?,
                "teleport_lock" => p.teleport_lock = v.extract()?,
                "late_attack" => p.late_attack = v.extract()?,
                "input_mag" => p.input_mag = v.extract()?,
                "fixed_move" => {
                    p.fixed_move = v.extract()?;
                    p.input_mag = p.fixed_move.0.hypot(p.fixed_move.1);
                }
                "is_disguised" => p.is_disguised = v.extract()?,
                "disguise_timer" => p.disguise_timer = v.extract()?,
                "aim_rot_queue" => {
                    let dirs: Vec<(f32, f32)> = v.extract()?;
                    p.clear_aim_queue();
                    for (ax, ay) in dirs {
                        p.push_aim_dir(ax, ay);
                    }
                }
                other => return Err(PyValueError::new_err(format!("unknown field {other}"))),
            }
        }
        if p.slashing && !saw_is_disarming && p.boomerangs_held == 0 {
            p.is_disarming = true;
            p.slashing = false;
        }
        if saw_dash_cd && !saw_can_dash {
            p.can_dash = p.dash_cd <= 0.0 && !p.dashing;
        }
        if saw_lunge_lock && !saw_is_lunging {
            p.is_lunging = p.lunge_lock_timer > 0.0 || (!p.can_walk && !p.dashing && p.dash_cd <= 0.0);
        }
        if saw_charging && !saw_is_aiming {
            p.is_aiming = p.charging;
        }
        if saw_slash_cd && !saw_is_cooling {
            p.is_cooling_attack = p.slash_cd > 0.0;
        }
        // Derived only when the call changes what they derive from: a call that just latches an
        // input flag (tap throw) must not re-arm or disarm the player (multi-disc: a catch leaves
        // attacksLeft 1 during its cooldown, 12_r3_LevelRooms(211644) t324).
        let derive = saw_held || saw_slash_cd || saw_is_cooling;
        if !saw_attacks_left && derive {
            p.attacks_left = if p.is_cooling_attack { 0 } else { p.boomerangs_held };
        }
        if !saw_disarms_left && derive {
            p.disarms_left = if p.is_cooling_attack || p.boomerangs_held > 0 { 0 } else { 1 };
        }
        if let Some((x, y, vx, vy)) = hazard_from {
            let (dx, dy) = (self.world.players[player_id].dash_dir_x, self.world.players[player_id].dash_dir_y);
            let flag = self.world.dash_is_unsafe(x, y, vx, vy, dx, dy);
            self.world.players[player_id].stop_dash_on_hazards = flag;
        }
        Ok(())
    }

    /// Parity harness: override active playable bounds (e.g. shrunk LevelManager.levelBoundary, pd units).
    fn debug_set_bounds(&mut self, min_x: f32, max_x: f32, min_y: f32, max_y: f32) {
        self.world.live_bounds = Bounds {
            min_x,
            max_x,
            min_y,
            max_y,
        };
    }

    /// Parity harness: LevelManager boundary shrink state (pd). `started` stops the sim from
    /// picking its own sudden-death target; with `shrinking` the live bounds keep easing from
    /// `start` to `target` (timer/duration seconds), else they stay as set by debug_set_bounds.
    #[allow(clippy::too_many_arguments)]
    fn debug_set_shrink(&mut self, started: bool, shrinking: bool, start: (f32, f32, f32, f32),
                        target: (f32, f32, f32, f32), timer: f32, duration: f32) {
        let w = &mut self.world;
        w.sd_shrink_started = started;
        w.sd_shrinking = shrinking;
        w.sd_start_bounds = Bounds { min_x: start.0, max_x: start.1, min_y: start.2, max_y: start.3 };
        w.sd_target_bounds = Bounds { min_x: target.0, max_x: target.1, min_y: target.2, max_y: target.3 };
        w.sd_shrink_timer = timer;
        w.sd_shrink_duration = duration;
    }

    /// Parity harness: set Unity Update-phase interpolation factor and elapsed Update deltaTime
    /// for the upcoming step (reset to deterministic defaults after step()).
    /// Parity harness: TimeKeeper.timeCounter (~ recorded Time.time), whose f32 resolution
    /// decides MovingObstacle pre-move timing. Set before debug_set_moving_wall.
    fn debug_set_keeper_time(&mut self, t: f32) {
        self.world.keeper_time = t;
    }

    #[pyo3(signature = (interp_factor, update_dt=-1.0, estimated=false))]
    fn debug_set_step_timing(&mut self, interp_factor: f32, update_dt: f32, estimated: bool) {
        self.world.interp_factor = interp_factor;
        self.world.update_dt = update_dt;
        self.world.update_dt_estimated = estimated;
    }

    /// Parity harness: for the upcoming step, bit per player whose running invulnerability
    /// (Player.TemporaryInvulnerability) ends in it (`ends`) or keeps running through it (`holds`),
    /// read from the recorded is_invulnerable flags. No effect on a player the sim does not hold
    /// invulnerable.
    fn debug_set_invuln_sync(&mut self, ends: u8, holds: u8) {
        for i in 0..NUM_PLAYERS {
            let bit = 1u8 << i;
            self.world.debug_invuln_sync[i] = if ends & bit != 0 {
                1
            } else if holds & bit != 0 {
                -1
            } else {
                0
            };
        }
    }

    /// Parity harness: bit per switch overlapped by a Melee (disarm=false) or Disarm polygon posed at
    /// (x, y, facing) in arena pd / radians. Pure query.
    fn debug_attack_switch_mask(&self, x: f32, y: f32, facing: f32, disarm: bool) -> u8 {
        self.world.attack_switch_overlap_mask_at(x, y, facing, disarm)
    }

    /// Parity harness: a loaded disc only counts as already touching a teleportal (no new
    /// OnTriggerEnter2D) when it also touched one at its previous recorded pose (arena pd); a touch
    /// that began on the loaded record itself still teleports on the next step.
    fn debug_seed_disc_portal_touch(&mut self, slot: usize, prev_x: f32, prev_y: f32) {
        self.world.seed_disc_portal_touch_from(slot, prev_x, prev_y);
    }

    /// Parity harness: does a player circle at (x, y) arena pd touch a teleportal trigger? Used to
    /// seed Player.portal_touch (OnTriggerEnter2D is enter-only) when loading a recorded tick.
    fn debug_player_touches_portal(&self, x: f32, y: f32) -> bool {
        self.world.player_touches_portal(x, y)
    }

    /// Parity harness: load active CellManager fire cells `[(x_pd, y_pd, remaining_s, owner_slot)]`.
    fn debug_set_fire_cells(&mut self, cells: Vec<(f32, f32, f32, i32)>) {
        self.debug_set_cells(cells, 1);
    }

    /// Load CellManager cells of one type (1 = fire, 2 = ice), replacing the ones of that type:
    /// `[(x_pd, y_pd, remaining_s, owner_slot)]`.
    fn debug_set_cells(&mut self, cells: Vec<(f32, f32, f32, i32)>, cell_type: u8) {
        let old: Vec<(f32, f32, u8, f32, i8)> = self.world.cells_list();
        self.world.cells.clear();
        for (x, y, ty, rem, ow) in old {
            if ty != cell_type {
                self.world.cells_load(ty, x, y, rem, if ow >= 0 { Some(ow as u8) } else { None });
            }
        }
        for (x, y, remaining, owner_slot) in cells {
            if remaining > 0.0 {
                let ow = if owner_slot >= 0 && (owner_slot as usize) < NUM_PLAYERS { Some(owner_slot as u8) } else { None };
                self.world.cells_load(cell_type, x, y, remaining, ow);
            }
        }
    }

    /// CellManager cells: `[(x_pd, y_pd, type (1 fire, 2 ice), remaining_s, owner_slot or -1)]`.
    fn get_cells(&self) -> Vec<(f32, f32, u8, f32, i8)> {
        self.world.cells_list()
    }

    /// Parity hook: read full player state dictionary (pd units).
    fn get_player_state<'py>(&self, py: Python<'py>, player_id: usize) -> PyResult<Bound<'py, PyDict>> {
        if player_id >= NUM_PLAYERS {
            return Err(PyValueError::new_err("Invalid player_id"));
        }
        let p = &self.world.players[player_id];
        let d = PyDict::new(py);
        d.set_item("id", p.id)?;
        d.set_item("x", p.x)?;
        d.set_item("y", p.y)?;
        d.set_item("vx", p.vx)?;
        d.set_item("vy", p.vy)?;
        d.set_item("vs_x", p.vs_x)?;
        d.set_item("vs_y", p.vs_y)?;
        d.set_item("vx_stored", p.vs_x)?;
        d.set_item("vy_stored", p.vs_y)?;
        d.set_item("facing", p.facing)?;
        d.set_item("last_input_move_x", p.last_input_x)?;
        d.set_item("last_input_move_y", p.last_input_y)?;
        d.set_item("last_rotation_x", p.last_rot_x)?;
        d.set_item("last_rotation_y", p.last_rot_y)?;
        d.set_item("alive", p.alive)?;
        d.set_item("boomerangs_held", p.boomerangs_held)?;
        d.set_item("disarmed", p.disarmed)?;
        d.set_item("can_walk", p.can_walk)?;
        d.set_item("can_rotate", p.can_rotate)?;
        d.set_item("can_dash", p.can_dash)?;
        d.set_item("dashing", p.dashing)?;
        d.set_item("dash_timer", p.dash_timer)?;
        d.set_item("dash_total_duration", p.dash_total_duration)?;
        d.set_item("dash_force", p.dash_force)?;
        d.set_item("dash_dir_x", p.dash_dir_x)?;
        d.set_item("dash_dir_y", p.dash_dir_y)?;
        d.set_item("dash_cd", p.dash_cd)?;
        d.set_item("slashing", p.slashing)?;
        d.set_item("is_disarming", p.is_disarming)?;
        d.set_item("is_lunging", p.is_lunging)?;
        d.set_item("lunge_timer", p.lunge_timer)?;
        d.set_item("lunge_lock_timer", p.lunge_lock_timer)?;
        d.set_item("lunge_dir_x", p.lunge_dir_x)?;
        d.set_item("lunge_dir_y", p.lunge_dir_y)?;
        d.set_item("slash_cd", p.slash_cd)?;
        d.set_item("attacks_left", p.attacks_left)?;
        d.set_item("disarms_left", p.disarms_left)?;
        d.set_item("charging", p.charging)?;
        d.set_item("is_aiming", p.is_aiming)?;
        d.set_item("charge_timer", p.charge_timer)?;
        d.set_item("aim_move_lag", p.aim_move_lag)?;
        d.set_item("retrieve_charge", p.retrieve_charge)?;
        d.set_item("stun_timer", p.stun_timer)?;
        d.set_item("push_timer", p.push_timer)?;
        d.set_item("push_duration", p.push_duration)?;
        d.set_item("push_dir_x", p.push_dir_x)?;
        d.set_item("push_dir_y", p.push_dir_y)?;
        d.set_item("push_strength", p.push_strength)?;
        d.set_item("slide_factor", p.slide_factor)?;
        d.set_item("drag", p.drag)?;
        d.set_item("is_on_wet_floor", p.is_on_wet_floor)?;
        d.set_item("edge_assist", p.edge_assist)?;
        d.set_item("is_falling", p.is_falling)?;
        d.set_item("fall_timer", p.fall_timer)?;
        d.set_item("fall_duration", p.fall_duration)?;
        d.set_item("falls_saved", p.falls_saved)?;
        d.set_item("killer", p.killer)?;
        d.set_item("killer_timer", p.killer_timer)?;
        d.set_item("invuln_timer", p.invuln_timer)?;
        d.set_item("oob_timer", p.oob_timer)?;
        Ok(d)
    }

    /// Parity hook: configure per-player edge assist (`0.0` bots, `0.5` default human, `1.0` full).
    fn set_edge_assist(&mut self, player_id: usize, value: f32) -> PyResult<()> {
        if player_id >= NUM_PLAYERS {
            return Err(PyValueError::new_err("Invalid player_id"));
        }
        self.world.players[player_id].edge_assist = value.clamp(0.0, 1.0);
        Ok(())
    }

    /// Parity hook: toggle boomerang homing (`MatchSettings.homingEnabled`).
    fn set_homing_enabled(&mut self, enabled: bool) {
        self.world.homing_enabled = enabled;
    }

    /// Parity/replay hook: keep simulating physics after `done` (`alive_count <= 1`) through
    /// Unity's 1.45s `GameState.Playing` victory outro (`GameManager.cs:2816-2878`).
    /// Preserved across `reset()`; RL training leaves this `false`.
    fn debug_set_continue_after_done(&mut self, enabled: bool) {
        self.world.continue_after_done = enabled;
    }

    /// Parity harness: replay recorded Box2D trigger callback order and Disc.FixedUpdate order
    /// for the upcoming step (consumed and cleared inside step()).
    #[pyo3(signature = (player_order=None, parry_before_slash_mask=0, slash_before_parry_mask=0, disc_order=None, switch_after_clash_mask=0, parry_before_dmg_mask=0, catch_before_parry_mask=0, catch_before_death_mask=0, charge_before_parry_mask=0))]
    fn debug_set_callback_order(
        &mut self,
        player_order: Option<Vec<u8>>,
        parry_before_slash_mask: u8,
        slash_before_parry_mask: u8,
        disc_order: Option<Vec<u32>>,
        switch_after_clash_mask: u8,
        parry_before_dmg_mask: u8,
        catch_before_parry_mask: u8,
        catch_before_death_mask: u8,
        charge_before_parry_mask: u8,
    ) {
        self.world.debug_switch_after_clash_mask = switch_after_clash_mask;
        self.world.debug_parry_before_dmg_mask = parry_before_dmg_mask;
        self.world.debug_catch_before_parry_mask = catch_before_parry_mask;
        self.world.debug_catch_before_death_mask = catch_before_death_mask;
        self.world.debug_charge_before_parry_mask = charge_before_parry_mask;
        self.world.debug_trigger_player_order = player_order.and_then(|v| {
            if v.len() == NUM_PLAYERS {
                let mut arr = [0u8; NUM_PLAYERS];
                arr.copy_from_slice(&v);
                Some(arr)
            } else {
                None
            }
        });
        self.world.debug_parry_before_slash_mask = parry_before_slash_mask;
        self.world.debug_slash_before_parry_mask = slash_before_parry_mask;
        self.world.debug_disc_fixed_order = disc_order;
    }

    /// Parity: seed the enter-only contacts of a player loaded in the middle of a swing.
    fn debug_seed_swing_contacts(&mut self, player_id: usize, x: f32, y: f32, facing: f32, others: Vec<(usize, f32, f32)>) {
        if player_id < NUM_PLAYERS {
            self.world.seed_swing_contacts(player_id, x, y, facing, &others);
        }
    }

    /// Parity: the recorded order of this step's sword and shield callbacks, (kind, who, other) as in ContactPush.
    fn debug_set_contact_order(&mut self, order: Vec<(u8, u8, u8)>) {
        self.world.debug_contact_order = order;
    }

    /// Parity: direction of the recorded prop bounce, used only to pick which touched prop came last.
    fn debug_set_prop_hint(&mut self, player_id: usize, x: f32, y: f32) {
        if player_id < NUM_PLAYERS {
            self.world.debug_prop_hint[player_id] = (x, y);
        }
    }

    /// Toggle powerup book spawning on/off (clears uncollected books when disabled).
    fn set_powerups_enabled(&mut self, enabled: bool) {
        self.world.set_powerups_enabled(enabled);
    }

    /// Parity hook: set boomerang slot state from a Python dict (pd units).
    fn set_boomerang_state(&mut self, slot: usize, fields: &Bound<'_, PyDict>) -> PyResult<()> {
        if slot >= MAX_BOOMERANGS {
            return Err(PyValueError::new_err("Invalid boomerang slot"));
        }
        let b = &mut self.world.boomerangs[slot];
        for (k, v) in fields.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "active" => b.active = v.extract()?,
                "id" => b.id = v.extract()?,
                "owner_id" => b.owner_id = v.extract()?,
                "x" => b.x = v.extract()?,
                "y" => b.y = v.extract()?,
                "vx" => b.vx = v.extract()?,
                "vy" => b.vy = v.extract()?,
                "vs_x" | "vx_stored" => b.vs_x = v.extract()?,
                "vs_y" | "vy_stored" => b.vs_y = v.extract()?,
                "spin_angle" => b.spin_angle = v.extract()?,
                "state" => {
                    let s: String = v.extract()?;
                    b.state = match s.as_str() {
                        "inactive" => BoomerangState::Inactive,
                        "throwing" | "flying" => BoomerangState::Throwing,
                        "returning" => BoomerangState::Returning,
                        "free" => BoomerangState::Free,
                        "dropped" => BoomerangState::Dropped,
                        "controlled" => BoomerangState::Controlled,
                        other => {
                            return Err(PyValueError::new_err(format!(
                                "unknown boomerang state {other}"
                            )))
                        }
                    };
                }
                "throw_dir_x" => b.throw_dir_x = v.extract()?,
                "throw_dir_y" => b.throw_dir_y = v.extract()?,
                "throw_timer" => b.throw_timer = v.extract()?,
                "throw_duration" => b.throw_duration = v.extract()?,
                "throw_strength" => b.throw_strength = v.extract()?,
                "return_timer" => b.return_timer = v.extract()?,
                "return_dir_x" => b.return_dir_x = v.extract()?,
                "return_dir_y" => b.return_dir_y = v.extract()?,
                "free_strength" => b.free_strength = v.extract()?,
                "speed_limit" => b.speed_limit = v.extract()?,
                "aim_power" => b.aim_power = v.extract()?,
                "is_spinning" => b.is_spinning = v.extract()?,
                "spin_angle_deg" => b.spin_angle_deg = v.extract()?,
                "spin_timer" => b.spin_timer = v.extract()?,
                "can_home" => b.can_home = v.extract()?,
                "homing_radius" => b.homing_radius = v.extract()?,
                "can_collide_with_owner" => b.can_collide_with_owner = v.extract()?,
                "can_be_picked_up" => b.can_be_picked_up = v.extract()?,
                "projectile_started_dropped" => b.projectile_started_dropped = v.extract()?,
                "is_mini" => b.is_mini = v.extract()?,
                "switch_touch" => b.switch_touch = v.extract()?,
                "damage_touch_mask" => b.damage_touch_mask = v.extract()?,
                "was_just_deflected" => b.was_just_deflected = v.extract()?,
                "was_just_deflected_timer" => b.was_just_deflected_timer = v.extract()?,
                "spawned_this_tick" => b.spawned_this_tick = v.extract()?,
                "time_scaler" => b.time_scaler = v.extract()?,
                "public_timer" => b.public_timer = v.extract()?,
                "bounces" => b.bounces = v.extract()?,
                "age" => b.age = v.extract()?,
                "explosive" => b.explosive = v.extract()?,
                "fuse_timer" => b.fuse_timer = v.extract()?,
                "has_fire" => b.has_fire = v.extract()?,
                "disc_powerup" => b.dp.pw = v.extract()?,
                "can_be_controlled" => b.dp.can_be_controlled = v.extract()?,
                "controlled_factor" => b.dp.controlled_factor = v.extract()?,
                "is_drilling" => b.dp.is_drilling = v.extract()?,
                "disable_drill_free" => b.dp.disable_drill_free = v.extract()?,
                "is_burning" => b.is_burning = v.extract()?,
                "is_sliming" => b.dp.is_sliming = v.extract()?,
                "fire_distance" => b.fire_distance = v.extract()?,
                "slime_distance" => b.dp.slime_distance = v.extract()?,
                "parry_grace_timer" => b.parry_grace_timer = v.extract()?,
                "orbit_timer" => b.orbit_timer = v.extract()?,
                "orbit_is_charged" | "orbit_charged" => b.orbit_is_charged = v.extract()?,
                other => return Err(PyValueError::new_err(format!("unknown boomerang field {other}"))),
            }
        }
        Ok(())
    }

    /// Parity hook: read full boomerang slot state dictionary (pd units).
    fn get_boomerang_state<'py>(&self, py: Python<'py>, slot: usize) -> PyResult<Bound<'py, PyDict>> {
        if slot >= MAX_BOOMERANGS {
            return Err(PyValueError::new_err("Invalid boomerang slot"));
        }
        let b = &self.world.boomerangs[slot];
        let d = PyDict::new(py);
        d.set_item("active", b.active)?;
        d.set_item("id", b.id)?;
        d.set_item("owner_id", b.owner_id)?;
        d.set_item("x", b.x)?;
        d.set_item("y", b.y)?;
        d.set_item("vx", b.vx)?;
        d.set_item("vy", b.vy)?;
        d.set_item("vs_x", b.vs_x)?;
        d.set_item("vs_y", b.vs_y)?;
        d.set_item("spin_angle", b.spin_angle)?;
        d.set_item("state", b.state.as_str())?;
        d.set_item("throw_dir_x", b.throw_dir_x)?;
        d.set_item("throw_dir_y", b.throw_dir_y)?;
        d.set_item("throw_timer", b.throw_timer)?;
        d.set_item("throw_duration", b.throw_duration)?;
        d.set_item("throw_strength", b.throw_strength)?;
        d.set_item("return_timer", b.return_timer)?;
        d.set_item("return_dir_x", b.return_dir_x)?;
        d.set_item("return_dir_y", b.return_dir_y)?;
        d.set_item("free_strength", b.free_strength)?;
        d.set_item("speed_limit", b.speed_limit)?;
        d.set_item("aim_power", b.aim_power)?;
        d.set_item("is_spinning", b.is_spinning)?;
        d.set_item("spin_angle_deg", b.spin_angle_deg)?;
        d.set_item("spin_timer", b.spin_timer)?;
        d.set_item("can_home", b.can_home)?;
        d.set_item("homing_radius", b.homing_radius)?;
        d.set_item("can_collide_with_owner", b.can_collide_with_owner)?;
        d.set_item("can_be_picked_up", b.can_be_picked_up)?;
        d.set_item("projectile_started_dropped", b.projectile_started_dropped)?;
        d.set_item("is_mini", b.is_mini)?;
        d.set_item("switch_touch", b.switch_touch)?;
        d.set_item("damage_touch_mask", b.damage_touch_mask)?;
        d.set_item("was_just_deflected", b.was_just_deflected)?;
        d.set_item("was_just_deflected_timer", b.was_just_deflected_timer)?;
        d.set_item("public_timer", b.public_timer)?;
        d.set_item("bounces", b.bounces)?;
        d.set_item("age", b.age)?;
        d.set_item("explosive", b.explosive)?;
        d.set_item("fuse_timer", b.fuse_timer)?;
        d.set_item("deflected_by", b.deflected_by)?;
        d.set_item("parry_grace_timer", b.parry_grace_timer)?;
        d.set_item("orbit_timer", b.orbit_timer)?;
        d.set_item("orbit_is_charged", b.orbit_is_charged)?;
        Ok(d)
    }

    /// D240: who has a shield now.
    /// Row 228: seconds until every wall a switch set off stands still, 0 when nothing moves
    fn get_map_moving(&self) -> f32 {
        allen_walls::left(&self.world)
    }

    fn get_shields(&self) -> [bool; NUM_PLAYERS] {
        std::array::from_fn(|i| self.world.players[i].has_powerup(PowerUpKind::Shield))
    }

    fn debug_grant_powerup(&mut self, player_id: usize, kind: &str) -> PyResult<bool> {
        if player_id >= NUM_PLAYERS {
            return Err(PyValueError::new_err("Invalid player_id"));
        }
        // Player.StartPowerup with any PowerupType (game name or the older snake_case name).
        let bit = crate::sim::powerups::pt_from_name(kind)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown powerup kind: {kind}")))?;
        let had = self.world.players[player_id].pw.has(bit);
        self.world.pw_start_powerup(player_id, bit);
        Ok(!had)
    }

    /// Powerup system state as JSON: match-level (matchIndex, pickups so far, pool, each player's
    /// powerups) plus this round's LevelManager bookkeeping under "round". See powerups.rs.
    fn powerup_state_json(&self) -> String {
        self.world.pw_state_json()
    }

    /// Apply the keys present in `text`; "" or "null" restores the default (each reset is a
    /// typical mid-match round), an object makes following resets the next rounds of one match.
    fn set_powerup_state_json(&mut self, text: &str) -> PyResult<()> {
        self.world.pw_apply_state_json(text).map_err(PyValueError::new_err)
    }

    /// Parity / debugging probes of the powerup module ("spawn_clear", "hazard_points", "obstacle_close").
    fn debug_powerup_query(&self, what: &str, x: f32, y: f32) -> f32 {
        self.world.pw_debug_query(what, x, y)
    }

    /// DisableColliderForOneFrame waits 0.02 s of wall-clock time: a recording that shows the parried
    /// disc touching something again says when it was over.
    fn debug_disc_collider_back(&mut self, disc_id: u32) {
        for b in self.world.boomerangs.iter_mut().filter(|b| b.active && b.id as u32 == disc_id) {
            b.parry_tick = None;
        }
    }

    /// returnDirection of the discs the next step spawns, left over from their previous flight.
    fn debug_set_stale_return_dirs(&mut self, dirs: Vec<(f32, f32)>) {
        self.world.debug_stale_return_dirs = dirs;
    }

    /// Players whose ShieldCollider this disc's trigger already touched one step before the loaded state.
    fn debug_set_disc_shield_touch(&mut self, slot: usize, mask: u8) {
        self.world.disc_shield_touch[slot] = mask;
    }

    /// Overwrite some fields of a disc loaded by debug_set_boomerang, leaving the rest alone.
    fn debug_patch_boomerang(&mut self, slot: usize, fields: &Bound<'_, PyDict>) -> PyResult<()> {
        if slot >= self.world.boomerangs.len() {
            return Err(PyValueError::new_err("bad slot"));
        }
        let b = &mut self.world.boomerangs[slot];
        for (k, v) in fields.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "vs_x" => b.vs_x = v.extract()?,
                "vs_y" => b.vs_y = v.extract()?,
                "free_strength" => b.free_strength = v.extract()?,
                "throw_strength" => b.throw_strength = v.extract()?,
                "throw_timer" => b.throw_timer = v.extract()?,
                "return_timer" => b.return_timer = v.extract()?,
                "return_dir_x" => b.return_dir_x = v.extract()?,
                "return_dir_y" => b.return_dir_y = v.extract()?,
                "homing_radius" => b.homing_radius = v.extract()?,
                "can_home" => b.can_home = v.extract()?,
                "can_be_picked_up" => b.can_be_picked_up = v.extract()?,
                "can_collide_with_owner" => b.can_collide_with_owner = v.extract()?,
                "projectile_started_dropped" => b.projectile_started_dropped = v.extract()?,
                "was_just_deflected" => b.was_just_deflected = v.extract()?,
                "was_just_deflected_timer" => b.was_just_deflected_timer = v.extract()?,
                "orbit_timer" => b.orbit_timer = v.extract()?,
                "orbit_is_charged" => b.orbit_is_charged = v.extract()?,
                "teleport_lock" => b.teleport_lock = v.extract()?,
                other => return Err(PyValueError::new_err(format!("unknown field {other}"))),
            }
        }
        Ok(())
    }

    /// Parity harness: overwrite boomerang slot `slot` with a recorded disc state
    /// (player-diameter units). `state` is the game's Projectile.Movement name.
    #[pyo3(signature = (slot, owner_id, state, fields))]
    fn debug_set_boomerang(&mut self, slot: usize, owner_id: usize, state: &str, fields: &Bound<'_, PyDict>) -> PyResult<()> {
        if slot >= self.world.boomerangs.len() || owner_id >= NUM_PLAYERS {
            return Err(PyValueError::new_err("bad slot/owner"));
        }
        let st = match state {
            "Throwing" => BoomerangState::Throwing,
            "Returning" => BoomerangState::Returning,
            "Free" => BoomerangState::Free,
            "Controlled" => BoomerangState::Controlled,
            "Dropped" => BoomerangState::Dropped,
            other => return Err(PyValueError::new_err(format!("unknown state {other}"))),
        };
        let id = self.world.next_boomerang_id;
        self.world.next_boomerang_id += 1;
        let d_scale = self.world.constants.meta.player_diameter_world_units.max(1e-3);
        let mut b = Boomerang::empty();
        let old = &self.world.boomerangs[slot];
        if old.active && old.owner_id as usize == owner_id {
            // replacing a disc the owner just threw keeps the powers it left with
            b.dp = old.dp;
            b.explosive = old.explosive;
            b.fuse_timer = old.fuse_timer;
            b.has_fire = old.has_fire;
        }
        b.active = true;
        b.id = id;
        b.owner_id = owner_id as u8;
        b.state = st;
        b.throw_strength = 190.0 / d_scale;
        b.homing_radius = 7.0 / d_scale;
        b.can_be_picked_up = true;
        b.spawned_this_tick = false;
        b.time_scaler = 1.0;
        let mut saw_vs_x = false;
        let mut saw_vs_y = false;
        let mut saw_throw_strength = false;
        let mut saw_homing_radius = false;
        for (k, v) in fields.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "x" => b.x = v.extract()?,
                "y" => b.y = v.extract()?,
                "vx" => b.vx = v.extract()?,
                "vy" => b.vy = v.extract()?,
                "vs_x" => {
                    b.vs_x = v.extract()?;
                    saw_vs_x = true;
                }
                "vs_y" => {
                    b.vs_y = v.extract()?;
                    saw_vs_y = true;
                }
                "throw_dir_x" => b.throw_dir_x = v.extract()?,
                "throw_dir_y" => b.throw_dir_y = v.extract()?,
                "throw_timer" => b.throw_timer = v.extract()?,
                "throw_duration" => b.throw_duration = v.extract()?,
                "throw_strength" => {
                    b.throw_strength = v.extract()?;
                    saw_throw_strength = true;
                }
                "dz_wu" => b.dz_wu = v.extract()?,
                "homing_radius" => {
                    b.homing_radius = v.extract()?;
                    saw_homing_radius = true;
                }
                "return_timer" => b.return_timer = v.extract()?,
                "return_dir_x" => b.return_dir_x = v.extract()?,
                "return_dir_y" => b.return_dir_y = v.extract()?,
                "free_strength" => b.free_strength = v.extract()?,
                "speed_limit" => b.speed_limit = v.extract()?,
                "aim_power" => b.aim_power = v.extract()?,
                "is_spinning" => b.is_spinning = v.extract()?,
                "spin_angle_deg" => b.spin_angle_deg = v.extract()?,
                "spin_timer" => b.spin_timer = v.extract()?,
                "can_home" => b.can_home = v.extract()?,
                "can_collide_with_owner" => b.can_collide_with_owner = v.extract()?,
                "can_be_picked_up" => b.can_be_picked_up = v.extract()?,
                "projectile_started_dropped" => b.projectile_started_dropped = v.extract()?,
                "is_mini" => b.is_mini = v.extract()?,
                "switch_touch" => b.switch_touch = v.extract()?,
                "damage_touch_mask" => b.damage_touch_mask = v.extract()?,
                "was_just_deflected" => b.was_just_deflected = v.extract()?,
                "was_just_deflected_timer" => b.was_just_deflected_timer = v.extract()?,
                "time_scaler" => b.time_scaler = v.extract()?,
                "public_timer" => b.public_timer = v.extract()?,
                "orbit_timer" => b.orbit_timer = v.extract()?,
                "orbit_is_charged" | "orbit_charged" => b.orbit_is_charged = v.extract()?,
                other => return Err(PyValueError::new_err(format!("unknown field {other}"))),
            }
        }
        if !saw_throw_strength {
            // Disc.cs:875: throwStrength = throwSpeed * (1f + aimPower)
            b.throw_strength = (190.0 / d_scale) * (1.0 + b.aim_power);
        }
        if !saw_homing_radius {
            // Disc.cs:876,887: homingRadius = 7f * (1f + aimPower)
            b.homing_radius = (7.0 / d_scale) * (1.0 + b.aim_power);
        }
        if !saw_vs_x {
            b.vs_x = b.vx;
        }
        if !saw_vs_y {
            b.vs_y = b.vy;
        }
        self.world.boomerangs[slot] = b;
        self.world.seed_disc_portal_touch(slot);
        self.world.disc_squished[slot] = false;
        Ok(())
    }

    fn debug_spawn_boomerang(
        &mut self,
        owner_id: usize,
        x: f32,
        y: f32,
        vx: f32,
        vy: f32,
        explosive: bool,
    ) -> PyResult<u32> {
        if owner_id >= NUM_PLAYERS {
            return Err(PyValueError::new_err("Invalid player_id"));
        }
        let slot = self
            .world
            .boomerangs
            .iter()
            .position(|b| !b.active)
            .ok_or_else(|| PyValueError::new_err("No free boomerang slots"))?;
        let id = self.world.next_boomerang_id;
        self.world.next_boomerang_id += 1;
        let d_scale = self.world.constants.meta.player_diameter_world_units.max(1e-3);
        let spd = (vx * vx + vy * vy).sqrt().max(1e-4);
        let speed_limit = spd.max(45.0 / d_scale);
        let fuse_s = self.world.constants.powerups.explosive.fuse_after_impact_s;
        self.world.boomerangs[slot] = Boomerang {
            floor: None,
            floor_touch: 0,
            floor_order: crate::movers::NO_FLOORS,
            parry_tick: None,
            dz_wu: crate::state::DISC_DZ_THROWN_WU,
            teleport_lock: 0,
            active: true,
            id,
            owner_id: owner_id as u8,
            x,
            y,
            vx,
            vy,
            vs_x: vx,
            vs_y: vy,
            spin_angle: 0.0,
            state: BoomerangState::Free,
            throw_dir_x: vx / spd,
            throw_dir_y: vy / spd,
            throw_timer: 0.0,
            throw_duration: 0.45,
            throw_strength: 190.0 / d_scale,
            return_timer: 0.0,
            return_dir_x: 0.0,
            return_dir_y: 0.0,
            free_strength: 0.0,
            speed_limit,
            aim_power: 0.0,
            is_spinning: false,
            spin_angle_deg: 0.0,
            spin_timer: 0.0,
            can_home: false,
            homing_radius: 7.0 / d_scale,
            can_collide_with_owner: true,
            can_be_picked_up: !explosive,
            projectile_started_dropped: false,
            is_mini: false,
            switch_touch: 0,
            damage_touch_mask: 0,
            was_just_deflected: false,
            was_just_deflected_timer: 0.0,
            spawned_this_tick: false,
            time_scaler: 1.0,
            public_timer: 0.0,
            bounces: 0,
            age: 0.1,
            explosive,
            fuse_timer: if explosive { fuse_s } else { 0.0 },
            has_fire: false,
            is_burning: false,
            fire_distance: 0.0,
            deflected_by: None,
            parry_grace_timer: 0.0,
            orbit_timer: 0.0,
            orbit_is_charged: false,
            dp: Default::default(),
        };
        if self.world.players[owner_id].boomerangs_held > 0 {
            self.world.players[owner_id].boomerangs_held -= 1;
        }
        if self.world.players[owner_id].boomerangs_held == 0 {
            self.world.players[owner_id].disarmed = true; // Disc.StartFreeform (Disc.cs:1117)
        }
        Ok(id)
    }

    fn debug_set_tick(&mut self, tick: u32) {
        self.world.tick = tick;
    }

    fn debug_clear_boomerangs(&mut self) {
        for b in &mut self.world.boomerangs {
            *b = Boomerang::empty();
        }
        for p in &mut self.world.players {
            p.boomerangs_held = p.max_boomerangs;
        }
    }

    /// Load one moving wall's state (debug/parity). `phase`: "Static" | "PreMoving" | "Moving".
    /// Positions are arena units; the wall's collider is moved to (x, y).
    #[allow(clippy::too_many_arguments)]
    fn debug_set_moving_wall(
        &mut self,
        i: usize,
        x: f32,
        y: f32,
        phase: &str,
        move_percent: f32,
        start: (f32, f32),
        target: (f32, f32),
        pos_index: usize,
        reverse: bool,
        phase_timer: f32,
        vel: (f32, f32),
    ) {
        use crate::state::WallPhase;
        if i >= self.world.moving_walls.len() {
            return;
        }
        let wi = self.world.arena.moving_walls[i].wall_index;
        {
            let st = &mut self.world.moving_walls[i];
            st.phase = match phase {
                "Moving" => WallPhase::Moving,
                "PreMoving" => WallPhase::PreMoving,
                "SpringPausing" => WallPhase::SpringPausing,
                _ => WallPhase::Static,
            };
            st.move_percent = move_percent;
            st.start = start;
            st.target = target;
            st.pos_index = pos_index;
            st.reverse = reverse;
            st.phase_timer = self.world.keeper_time - phase_timer; // arg = elapsed since the toggle
            st.vel = vel;
        }
        let arena = std::sync::Arc::make_mut(&mut self.world.arena);
        arena.solid_walls[wi].set_center(x, y);
    }

    /// Load one spinning obstacle: `q` = (z, w) turn since the arena's stored pose.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (i, q, dur, dur_vel, pos_index, clockwise, owner=None))]
    fn debug_set_rotator(&mut self, i: usize, q: (f32, f32), dur: f32, dur_vel: f32, pos_index: usize, clockwise: bool, owner: Option<u8>) {
        if i < self.world.rotators.len() {
            self.world.set_rotator_pose(i, q);
            let st = &mut self.world.rotators[i];
            (st.dur, st.dur_vel, st.pos_index, st.clockwise, st.owner, st.moving) = (dur, dur_vel, pos_index, clockwise, owner, true);
        }
    }

    /// Load the turntables: AutoRotate.angle of each, degrees.
    fn debug_set_turntables(&mut self, angles: Vec<f32>) {
        if angles.len() == self.world.turntables.len() {
            self.world.turntables = angles;
            self.world.floors_stale = true;
            self.world.sync_floors();
        }
    }

    /// Load one moving floor. `pose`, `start`, `target` = [x, y, degrees].
    #[allow(clippy::too_many_arguments)]
    fn debug_set_floor(&mut self, i: usize, pose: [f32; 3], pos_index: usize, start: [f32; 3], target: [f32; 3], move_percent: f32, move_dur: f32, new_move_dur: f32, vel: (f32, f32)) {
        if i < self.world.floors.len() {
            let st = &mut self.world.floors[i];
            (st.x, st.y, st.rot) = (pose[0], pose[1], pose[2]);
            (st.pos_index, st.start, st.target) = (pos_index, start, target);
            (st.move_percent, st.move_dur, st.new_move_dur, st.vel, st.moving) = (move_percent, move_dur, new_move_dur, vel, true);
            self.world.floors_stale = true;
            self.world.sync_floors();
        }
    }

    /// The waiting state of a floor that a switch moves, after debug_set_floor. `since`: seconds since its toggle.
    #[pyo3(signature = (i, state, reverse, springing_back, since, owner=None))]
    fn debug_set_floor_switch(&mut self, i: usize, state: usize, reverse: bool, springing_back: bool, since: f32, owner: Option<u8>) {
        use crate::state::WallPhase;
        if i < self.world.floors.len() {
            let st = &mut self.world.floors[i];
            st.phase = [WallPhase::Static, WallPhase::Moving, WallPhase::PreMoving, WallPhase::SpringPausing][state.min(3)];
            (st.reverse, st.springing_back, st.phase_timer, st.owner) = (reverse, springing_back, self.world.keeper_time - since, owner);
        }
    }

    /// A tram, cart or bull: pose, how far along, velocity, and for the bull (speedSlowdown, targetTurn, desiredTurn, turnVelocity, directionTimer).
    #[pyo3(signature = (i, pose, t, vel, bull=None))]
    fn debug_set_path_mover(&mut self, i: usize, pose: [f32; 3], t: f32, vel: (f32, f32), bull: Option<[f32; 5]>) {
        if i < self.world.paths.len() {
            let st = &mut self.world.paths[i];
            ([st.x, st.y, st.rot], st.t, st.vel) = (pose, t, vel);
            if let Some(b) = bull {
                [st.slow, st.turn, st.want, st.turn_vel, st.dir_timer] = b;
            }
            self.world.place_paths(false);
        }
    }

    /// The turn the bull draws at its next change of direction.
    fn debug_set_bull_draw(&mut self, i: usize, want: f32) {
        if i < self.world.paths.len() {
            self.world.paths[i].draw = Some(want);
        }
    }

    /// Trap floors as (phase 0 Idle / 1 Warning / 2 Falling / 3 Respawning / 4 Rising, timer, solid).
    fn debug_set_trap_floors(&mut self, tiles: Vec<(u8, f32, bool)>) {
        use crate::city::{TrapPhase, TrapState};
        for (t, (ph, timer, solid)) in tiles.into_iter().enumerate().take(self.world.traps.len()) {
            let phase = [TrapPhase::Idle, TrapPhase::Warning, TrapPhase::Falling, TrapPhase::Respawning, TrapPhase::Rising][ph.min(4) as usize];
            self.world.set_trap(t, TrapState { phase, timer, solid });
        }
    }

    /// Seconds since each manhole was last gone into and come out of.
    fn debug_set_manholes(&mut self, since: Vec<(f32, f32)>) {
        for (c, (a, b)) in self.world.manhole_clock.iter_mut().zip(since) {
            *c = (self.world.keeper_time - a, self.world.keeper_time - b);
        }
    }

    /// The travel time a floor drew at random for its current leg.
    fn debug_set_floor_dur(&mut self, i: usize, new_move_dur: f32) {
        if i < self.world.floors.len() {
            self.world.floors[i].new_move_dur = new_move_dur;
        }
    }

    /// Load the falling floors: `tiles` = (phase 0 Idle / 1 Warning / 2 Falling / 3 Fallen, timer),
    /// `playlist` = tiles still to drop, next one last. Empty `tiles` keeps their state.
    fn debug_set_falling(&mut self, active: bool, timer: f32, playlist: Vec<usize>, tiles: Vec<(u8, f32)>) {
        use crate::movers::TilePhase;
        let f = &mut self.world.falling;
        (f.active, f.timer, f.playlist) = (active, timer, playlist);
        for (t, (ph, tm)) in tiles.into_iter().enumerate().take(self.world.falling.tiles.len()) {
            let phase = [TilePhase::Idle, TilePhase::Warning, TilePhase::Falling, TilePhase::Fallen][ph.min(3) as usize];
            self.world.falling.tiles[t] = (phase, tm);
            self.world.apply_tile_phase(t);
        }
    }

    /// Which moving floor (-1 none) the disc in `slot` rides.
    /// Which moving floors each player touched one step before the loaded state: `prev` = where they were.
    fn debug_seed_floor_touch(&mut self, prev: Vec<Option<(f32, f32)>>) {
        self.world.seed_floor_touch(&prev);
        self.world.seed_trap_touch(&prev);
    }

    fn debug_set_boomerang_floor(&mut self, slot: usize, floor: i32) {
        if slot < MAX_BOOMERANGS {
            self.world.boomerangs[slot].floor = u8::try_from(floor).ok();
        }
    }

    /// (is it springing back, who owns the move) for a sliding wall loaded by debug_set_moving_wall.
    #[pyo3(signature = (i, springing_back, owner=None))]
    fn debug_set_wall_spring(&mut self, i: usize, springing_back: bool, owner: Option<u8>) {
        if i < self.world.moving_walls.len() {
            self.world.moving_walls[i].springing_back = springing_back;
            self.world.moving_walls[i].owner = owner;
        }
    }

    /// Arena positions of each moving wall's stops (for matching recorded walls).
    fn debug_moving_wall_positions(&self) -> Vec<Vec<(f32, f32)>> {
        self.world.arena.moving_walls.iter().map(|m| m.positions.clone()).collect()
    }

    fn debug_set_switch_cooldown(&mut self, i: usize, cd: f32) {
        if i < self.world.switch_cd.len() {
            self.world.switch_cd[i] = cd;
        }
    }

    /// Mark breakable props broken (by id; the recorder logs the prop's scene name), all others intact.
    fn debug_set_broken_props(&mut self, ids: Vec<String>) {
        for (i, prop) in self.world.arena.breakable_props.iter().enumerate() {
            self.world.prop_broken[i] = ids.iter().any(|n| *n == prop.id);
        }
    }

    /// Tests: put a powerup book at (x, y).
    fn debug_place_book(&mut self, x: f32, y: f32) {
        self.world.pw_destroy_book(0);
        self.world.books[0] = crate::state::PowerUpBook { active: true, id: 999, x, y, ..crate::state::PowerUpBook::empty() };
    }

    fn debug_count_books(&self) -> usize {
        self.world.books.iter().filter(|b| b.active).count()
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn compute_default_rewards(world: &SimWorld, out: &mut [f32; NUM_PLAYERS]) {
    let winner = world.winner_id;
    for i in 0..NUM_PLAYERS {
        let p = &world.players[i];
        let mut r = 0.0f32;
        r += p.tick_kills as f32 * 1.0;
        r += p.tick_shield_breaks_dealt as f32 * 0.35;
        r += p.tick_parries as f32 * 0.25;
        r += p.tick_pickups as f32 * 0.15;
        if p.tick_died {
            r -= 1.0;
        } else if p.alive {
            r += 0.001;
        }
        if world.done && winner == Some(i as u8) {
            r += 2.0;
        }
        out[i] = r;
    }
}

#[derive(Clone)]
struct EnvSlot {
    world: SimWorld,
    arena_idx: usize,
    bot_types: [i32; NUM_PLAYERS],
    bots: [RustBotState; NUM_PLAYERS],
    last_obs: [f32; NUM_PLAYERS * OBS_DIM_V2],
    /// Per-agent obs stride: OBS_DIM (v1) or OBS_DIM_V2.
    obs_dim: usize,
    /// v1 obs for built-in Rust bots when the env emits v2 (bots read v1 indices).
    bot_obs: [f32; NUM_PLAYERS * OBS_DIM],
    meta_rng: ChaCha8Rng,
    ep_counter: u64,
    base_seed: u64,
    env_idx: usize,
    last_episode_ticks: i32,
    /// TRAINING HOOK (allen-bot D86): ticks a round goes on after the last death once <= 1 player stands
    /// (match drivers: 1.45 s = 87, `round_end_delay_s` in bfu_sim/env.py). 0 = off: ends on that death.
    end_delay: u32,
    /// With `end_delay`: end the window as soon as no other player's disc is still in the air.
    end_early: bool,
    last_death_tick: u32,
    n_standing: usize,
    /// TRAINING HOOK (allen-bot D86): the next `step` leaves this world untouched (see `VecSimCore::hold_next`).
    hold: bool,
    /// `SimWorld::tick_extra` of the last step, before a finished round was replaced by a new one (D214).
    extra: [[i32; 8]; NUM_PLAYERS],
}

impl EnvSlot {
    /// (done, truncated, winner) of the tick just stepped; same rule as `BoomerangFuEnv.step` when `end_delay` > 0.
    fn round_state(&mut self) -> (bool, bool, Option<u8>) {
        let w = &self.world;
        if self.end_delay == 0 || w.active_players < 2 {
            return (w.done, w.truncated, w.winner_id);
        }
        let n = w.players.iter().filter(|p| p.alive).count();
        if n < self.n_standing {
            self.last_death_tick = w.tick;
        }
        self.n_standing = n;
        let truncated = w.truncated && n > 1;
        let survivor = if n == 1 { w.players.iter().find(|p| p.alive).map(|p| p.id) } else { None };
        // nobody left: the match drivers' loop stops at once (no agents), and nothing can change any more
        let mut over = n == 0 || (n == 1 && w.tick - self.last_death_tick >= self.end_delay);
        if n == 1 && self.end_early && !over {
            over = !w.boomerangs.iter().any(|b| {
                b.active
                    && !matches!(b.state, BoomerangState::Inactive | BoomerangState::Dropped)
                    && Some(b.owner_id) != survivor
            });
        }
        let done = truncated || over;
        (done, truncated, if done { survivor } else { None })
    }

    fn refresh_bot_obs(&mut self) {
        if self.obs_dim != OBS_DIM && self.bot_types.iter().any(|&b| b != BOT_NONE) {
            self.world.write_observations(&mut self.bot_obs);
        }
    }

    /// One tick of this match, its bots' buttons included. If the round is over: its last look goes to `final_obs` (else left alone) and the next round
    /// begins. rays: the players whose rays are wanted, by bit; a round that ends gets them all. -> (done, truncated, winner or -1)
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &mut self,
        acts: &[f32],
        arenas: &[Arc<Arena>],
        arena_pool: &[usize],
        auto_reset: bool,
        rays: u8,
        rew: Option<&mut [f32]>,
        alive: &mut [bool],
        stats: &mut [i32],
        final_obs: &mut [f32],
    ) -> (bool, bool, i32) {
        let mut act_arr = [[0.0f32; ACTION_DIM]; NUM_PLAYERS];
        let merged = self.world.merged_dash_slash;
        for s in 0..NUM_PLAYERS {
            let bt = self.bot_types[s];
            if bt == BOT_NONE {
                let off = s * ACTION_DIM;
                act_arr[s].copy_from_slice(&acts[off..off + ACTION_DIM]);
            } else if self.world.players[s].alive {
                let obs_s = if self.obs_dim == OBS_DIM {
                    &self.last_obs[s * OBS_DIM..(s + 1) * OBS_DIM]
                } else {
                    &self.bot_obs[s * OBS_DIM..(s + 1) * OBS_DIM]
                };
                act_arr[s] = self.bots[s].act(bt, obs_s, merged);
            }
        }

        self.world.step(&act_arr);
        self.extra = self.world.tick_extra;

        if let Some(out) = rew {
            let mut rew_arr = [0.0f32; NUM_PLAYERS];
            compute_default_rewards(&self.world, &mut rew_arr);
            out.copy_from_slice(&rew_arr);
        }
        for s in 0..NUM_PLAYERS {
            alive[s] = self.world.players[s].alive;
            let off = s * TICK_STATS_DIM;
            stats[off..off + TICK_STATS_DIM].copy_from_slice(&self.world.tick_stats[s]);
        }

        let (is_done, is_trunc, winner) = self.round_state();
        self.last_episode_ticks = self.world.tick as i32;

        let od = self.obs_dim;
        if od == OBS_DIM_V2 && !is_done {
            self.world.write_observations_v2_for(&mut self.last_obs, rays);
        } else {
            self.world.write_observations_dim(&mut self.last_obs[..NUM_PLAYERS * od], od);
        }
        self.refresh_bot_obs();

        if is_done {
            final_obs.copy_from_slice(&self.last_obs[..NUM_PLAYERS * od]);
            if auto_reset {
                self.ep_counter = self.ep_counter.wrapping_add(1);
                let next_arena = if arena_pool.is_empty() {
                    self.arena_idx
                } else {
                    arena_pool[self.meta_rng.gen_range(0..arena_pool.len())]
                };
                let new_seed = splitmix64(
                    self.base_seed
                        ^ ((self.env_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ self.ep_counter.wrapping_mul(0xBF58_476D_1CE4_E5B9),
                );
                self.reset_with(arenas, next_arena, new_seed, None, None, None);
            }
        }
        (is_done, is_trunc, winner.map(|w| w as i32).unwrap_or(-1))
    }

    fn reset_bots(&mut self, seed: u64) {
        for s in 0..NUM_PLAYERS {
            let bseed = splitmix64(seed ^ ((s as u64 + 1) * 0x517C_C1B7_2722_0A95));
            self.bots[s].reset(bseed);
        }
    }

    fn reset_with(
        &mut self,
        arenas: &[Arc<Arena>],
        arena_idx: usize,
        seed: u64,
        active_players: Option<usize>,
        powerups_enabled: Option<bool>,
        merged_dash_slash: Option<bool>,
    ) {
        if let Some(n) = active_players {
            self.world.active_players = n.clamp(1, NUM_PLAYERS);
        }
        if let Some(enabled) = powerups_enabled {
            self.world.set_powerups_enabled(enabled);
        }
        if let Some(merged) = merged_dash_slash {
            self.world.merged_dash_slash = merged;
        }
        if arena_idx != self.arena_idx {
            self.arena_idx = arena_idx;
            self.world.set_arena(Arc::clone(&arenas[arena_idx]));
        }
        self.world.reset(seed);
        self.last_death_tick = 0;
        self.n_standing = self.world.players.iter().filter(|p| p.alive).count();
        self.reset_bots(seed);
        let od = self.obs_dim;
        self.world.write_observations_dim(&mut self.last_obs[..NUM_PLAYERS * od], od);
        self.refresh_bot_obs();
    }
}

/// Complete copies of some worlds of a `VecSimCore` (allen-bot D87: rounds that start from a saved moment).
#[pyclass]
pub struct SavedStates {
    slots: Vec<EnvSlot>,
}

#[pymethods]
impl SavedStates {
    fn __len__(&self) -> usize {
        self.slots.len()
    }

    /// A new `SavedStates` holding only entry `i`, so the rest can be freed.
    fn pick(&self, i: usize) -> PyResult<SavedStates> {
        let s = self.slots.get(i).ok_or_else(|| PyValueError::new_err("SavedStates.pick: index out of range"))?;
        Ok(SavedStates { slots: vec![s.clone()] })
    }

    /// D137: what if? Try-out `j` goes on from entry `idx[j]`, seat 0 pressing `mine[j]` and seat 1 `his[j]` (tick, 5) blindly,
    /// the others nothing. The saved entries stay as they are. -> (jobs, 2) bool: did seat 0 / seat 1 die before the round was over.
    fn try_out<'py>(&self, py: Python<'py>, idx: Vec<usize>, mine: PyReadonlyArray3<'py, f32>, his: PyReadonlyArray3<'py, f32>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let (m, h) = (mine.as_array(), his.as_array());
        let (n, ticks) = (idx.len(), m.shape()[1]);
        if m.shape() != [n, ticks, ACTION_DIM] || h.shape() != [n, ticks, ACTION_DIM] {
            return Err(PyValueError::new_err("try_out: mine and his must both be (jobs, ticks, 5)"));
        }
        if idx.iter().any(|&i| i >= self.slots.len()) {
            return Err(PyValueError::new_err("try_out: no such saved state"));
        }
        let mut out = vec![[false; 2]; n];
        py.allow_threads(|| {
            out.par_iter_mut().enumerate().for_each(|(j, dead)| {
                let mut slot = self.slots[idx[j]].clone();
                for t in 0..ticks {
                    let mut act = [[0.0f32; ACTION_DIM]; NUM_PLAYERS];
                    for k in 0..ACTION_DIM {
                        act[0][k] = m[[j, t, k]];
                        act[1][k] = h[[j, t, k]];
                    }
                    slot.world.step(&act);
                    for s in 0..2 {
                        dead[s] |= slot.world.tick_stats[s][state::STAT_DEATHS] > 0;
                    }
                    if (dead[0] && dead[1]) || slot.round_state().0 {
                        break;
                    }
                }
            });
        });
        let flat: Vec<bool> = out.into_iter().flatten().collect();
        Ok(PyArray1::from_vec(py, flat).reshape([n, 2])?)
    }
}

/// Rust-native Rayon-parallel batched simulator with shared `Arc<Arena>` pool,
/// zero-GIL stepping, pre-allocated flat buffers, auto-reset with `final_obs` capture,
/// and built-in Rust bot seats.
#[pyclass]
pub struct VecSimCore {
    arenas: Vec<Arc<Arena>>,
    arena_ids: Vec<String>,
    arena_pool: Vec<usize>,
    slots: Vec<EnvSlot>,
    auto_reset: bool,

    // Pre-allocated staging buffers for zero-alloc per-step writes
    act_staging: Vec<f32>,
    obs_buf: Vec<f32>,
    final_obs_buf: Vec<f32>,
    rew_buf: Vec<f32>,
    alive_buf: Vec<bool>,
    term_buf: Vec<bool>,
    trunc_buf: Vec<bool>,
    winner_buf: Vec<i32>,
    tick_stats_buf: Vec<i32>,
    obs_dim: usize,
}

#[pymethods]
impl VecSimCore {
    #[new]
    #[pyo3(signature = (constants_json, arena_jsons, num_envs, seed=0, active_players=6, powerups_enabled=true, merged_dash_slash=false, auto_reset=true, obs_version=1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        constants_json: &str,
        arena_jsons: Vec<String>,
        num_envs: usize,
        seed: u64,
        active_players: usize,
        powerups_enabled: bool,
        merged_dash_slash: bool,
        auto_reset: bool,
        obs_version: u32,
    ) -> PyResult<Self> {
        let obs_dim = obs_dim_for_version(obs_version)?;
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        if arena_jsons.is_empty() {
            return Err(PyValueError::new_err("arena_jsons must be non-empty"));
        }
        let constants = Arc::new(
            serde_json::from_str::<GameConstants>(constants_json)
                .map_err(|e| PyValueError::new_err(format!("Invalid constants JSON: {e}")))?,
        );
        let mut arenas = Vec::with_capacity(arena_jsons.len());
        let mut arena_ids = Vec::with_capacity(arena_jsons.len());
        for (i, raw) in arena_jsons.iter().enumerate() {
            let def: ArenaDef = serde_json::from_str(raw)
                .map_err(|e| PyValueError::new_err(format!("Invalid arena JSON #{i}: {e}")))?;
            arena_ids.push(def.id.clone());
            arenas.push(Arc::new(Arena::from_def(def)));
        }

        let arena_pool: Vec<usize> = (0..arenas.len()).collect();
        let mut slots = Vec::with_capacity(num_envs);
        for env_idx in 0..num_envs {
            let arena_idx = env_idx % arenas.len();
            let env_seed = splitmix64(seed.wrapping_add((env_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let mut world = SimWorld::new_shared(
                Arc::clone(&constants),
                Arc::clone(&arenas[arena_idx]),
                env_seed,
                active_players,
            );
            world.set_powerups_enabled(powerups_enabled);
            world.merged_dash_slash = merged_dash_slash;

            let bots = std::array::from_fn(|s| {
                RustBotState::new(splitmix64(
                    env_seed ^ ((s as u64 + 1) * 0x517C_C1B7_2722_0A95),
                ))
            });
            let mut last_obs = [0.0f32; NUM_PLAYERS * OBS_DIM_V2];
            world.write_observations_dim(&mut last_obs[..NUM_PLAYERS * obs_dim], obs_dim);

            slots.push(EnvSlot {
                world,
                arena_idx,
                bot_types: [BOT_NONE; NUM_PLAYERS],
                bots,
                last_obs,
                obs_dim,
                bot_obs: [0.0f32; NUM_PLAYERS * OBS_DIM],
                meta_rng: ChaCha8Rng::seed_from_u64(splitmix64(env_seed ^ 0xA076_1D64_78BD_642F)),
                ep_counter: 0,
                base_seed: seed,
                env_idx,
                last_episode_ticks: 0,
                extra: [[0; 8]; NUM_PLAYERS],
                end_delay: 0,
                end_early: false,
                last_death_tick: 0,
                n_standing: active_players,
                hold: false,
            });
        }

        Ok(Self {
            arenas,
            arena_ids,
            arena_pool,
            slots,
            auto_reset,
            act_staging: vec![0.0f32; num_envs * NUM_PLAYERS * ACTION_DIM],
            obs_buf: vec![0.0f32; num_envs * NUM_PLAYERS * obs_dim],
            final_obs_buf: vec![0.0f32; num_envs * NUM_PLAYERS * obs_dim],
            rew_buf: vec![0.0f32; num_envs * NUM_PLAYERS],
            alive_buf: vec![false; num_envs * NUM_PLAYERS],
            term_buf: vec![false; num_envs],
            trunc_buf: vec![false; num_envs],
            winner_buf: vec![-1; num_envs],
            tick_stats_buf: vec![0; num_envs * NUM_PLAYERS * TICK_STATS_DIM],
            obs_dim,
        })
    }

    /// Parallel step across all `N` environments with GIL released via Rayon.
    ///
    /// Returns `(obs, rewards, alive, terminated, truncated, winner_ids, tick_stats, final_obs)`:
    /// - `obs`: `(N, 6, 179)` float32 (post-auto-reset for finished envs when `auto_reset=True`)
    /// - `rewards`: `(N, 6)` float32
    /// - `alive`: `(N, 6)` bool (pre-reset alive status for the step just executed)
    /// - `terminated`: `(N,)` bool
    /// - `truncated`: `(N,)` bool
    /// - `winner_ids`: `(N,)` int32 (`-1` if none, else `0..5`)
    /// - `tick_stats`: `(N, 6, 15)` int32 (pre-reset per-tick event counters)
    /// - `final_obs`: `(N, 6, 179)` float32 (pre-reset obs on finished/truncated envs, zeros elsewhere)
    #[pyo3(signature = (actions, bot_types=None))]
    #[allow(clippy::type_complexity)]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray3<'py, f32>,
        bot_types: Option<PyReadonlyArray2<'py, i32>>,
    ) -> PyResult<(
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray3<i32>>,
        Bound<'py, PyArray3<f32>>,
    )> {
        let n = self.slots.len();
        let ashape = actions.shape();
        if ashape != [n, NUM_PLAYERS, ACTION_DIM] {
            return Err(PyValueError::new_err(format!(
                "Expected actions shape ({n}, {NUM_PLAYERS}, {ACTION_DIM}), got {:?}",
                ashape
            )));
        }

        if let Some(bt) = bot_types {
            let bshape = bt.shape();
            if bshape != [n, NUM_PLAYERS] {
                return Err(PyValueError::new_err(format!(
                    "Expected bot_types shape ({n}, {NUM_PLAYERS}), got {:?}",
                    bshape
                )));
            }
            if bt.is_c_contiguous() {
                let slice = bt.as_slice()?;
                for (e, slot) in self.slots.iter_mut().enumerate() {
                    let off = e * NUM_PLAYERS;
                    slot.bot_types.copy_from_slice(&slice[off..off + NUM_PLAYERS]);
                }
            } else {
                let view = bt.as_array();
                for (e, slot) in self.slots.iter_mut().enumerate() {
                    for s in 0..NUM_PLAYERS {
                        slot.bot_types[s] = view[[e, s]];
                    }
                }
            }
        }

        if actions.is_c_contiguous() {
            let slice = actions.as_slice()?;
            self.act_staging.copy_from_slice(slice);
        } else {
            let view = actions.as_array();
            for e in 0..n {
                for s in 0..NUM_PLAYERS {
                    let off = (e * NUM_PLAYERS + s) * ACTION_DIM;
                    for j in 0..ACTION_DIM {
                        self.act_staging[off + j] = view[[e, s, j]];
                    }
                }
            }
        }

        let arenas = &self.arenas;
        let arena_pool = &self.arena_pool;
        let auto_reset = self.auto_reset;
        let act_staging = &self.act_staging;
        let obs_stride = NUM_PLAYERS * self.obs_dim;
        let act_stride = NUM_PLAYERS * ACTION_DIM;
        let stats_stride = NUM_PLAYERS * TICK_STATS_DIM;

        let slots = &mut self.slots;
        let obs_buf = &mut self.obs_buf;
        let final_obs_buf = &mut self.final_obs_buf;
        let rew_buf = &mut self.rew_buf;
        let alive_buf = &mut self.alive_buf;
        let term_buf = &mut self.term_buf;
        let trunc_buf = &mut self.trunc_buf;
        let winner_buf = &mut self.winner_buf;
        let tick_stats_buf = &mut self.tick_stats_buf;

        py.allow_threads(|| {
            let step_one = |(
                slot,
                act_slice,
                obs_out,
                final_obs_out,
                rew_out,
                alive_out,
                term_out,
                trunc_out,
                winner_out,
                stats_out,
            ): (
                &mut EnvSlot,
                &[f32],
                &mut [f32],
                &mut [f32],
                &mut [f32],
                &mut [bool],
                &mut bool,
                &mut bool,
                &mut i32,
                &mut [i32],
            )| {
                if std::mem::take(&mut slot.hold) {
                    rew_out.fill(0.0);
                    stats_out.fill(0);
                    slot.extra = [[0; 8]; NUM_PLAYERS];
                    for s in 0..NUM_PLAYERS {
                        alive_out[s] = slot.world.players[s].alive;
                    }
                    *term_out = false;
                    *trunc_out = false;
                    *winner_out = -1;
                    final_obs_out.fill(0.0);
                    obs_out.copy_from_slice(&slot.last_obs[..obs_stride]);
                    return;
                }
                let (is_done, is_trunc, winner) =
                    slot.advance(act_slice, arenas, arena_pool, auto_reset, !0, Some(rew_out), alive_out, stats_out, final_obs_out);
                *term_out = is_done && !is_trunc;
                *trunc_out = is_trunc;
                *winner_out = winner;
                if !is_done {
                    final_obs_out.fill(0.0);
                }

                obs_out.copy_from_slice(&slot.last_obs[..obs_stride]);
            };

            if n >= 2 {
                slots
                    .par_iter_mut()
                    .zip(act_staging.par_chunks_exact(act_stride))
                    .zip(obs_buf.par_chunks_exact_mut(obs_stride))
                    .zip(final_obs_buf.par_chunks_exact_mut(obs_stride))
                    .zip(rew_buf.par_chunks_exact_mut(NUM_PLAYERS))
                    .zip(alive_buf.par_chunks_exact_mut(NUM_PLAYERS))
                    .zip(term_buf.par_iter_mut())
                    .zip(trunc_buf.par_iter_mut())
                    .zip(winner_buf.par_iter_mut())
                    .zip(tick_stats_buf.par_chunks_exact_mut(stats_stride))
                    .for_each(
                        |(
                            ((((((((slot, act_s), obs_o), fobs_o), rew_o), alive_o), term_o), trunc_o), win_o),
                            stats_o,
                        )| {
                            step_one((
                                slot, act_s, obs_o, fobs_o, rew_o, alive_o, term_o, trunc_o, win_o,
                                stats_o,
                            ));
                        },
                    );
            } else {
                step_one((
                    &mut slots[0],
                    &act_staging[..act_stride],
                    &mut obs_buf[..obs_stride],
                    &mut final_obs_buf[..obs_stride],
                    &mut rew_buf[..NUM_PLAYERS],
                    &mut alive_buf[..NUM_PLAYERS],
                    &mut term_buf[0],
                    &mut trunc_buf[0],
                    &mut winner_buf[0],
                    &mut tick_stats_buf[..stats_stride],
                ));
            }
        });

        let obs_py = PyArray1::from_slice(py, &self.obs_buf).reshape([n, NUM_PLAYERS, self.obs_dim])?;
        let rew_py = PyArray1::from_slice(py, &self.rew_buf).reshape([n, NUM_PLAYERS])?;
        let alive_py = PyArray1::from_slice(py, &self.alive_buf).reshape([n, NUM_PLAYERS])?;
        let term_py = PyArray1::from_slice(py, &self.term_buf);
        let trunc_py = PyArray1::from_slice(py, &self.trunc_buf);
        let win_py = PyArray1::from_slice(py, &self.winner_buf);
        let stats_py = PyArray1::from_slice(py, &self.tick_stats_buf)
            .reshape([n, NUM_PLAYERS, TICK_STATS_DIM])?;
        let final_obs_py =
            PyArray1::from_slice(py, &self.final_obs_buf).reshape([n, NUM_PLAYERS, self.obs_dim])?;

        Ok((
            obs_py,
            rew_py,
            alive_py,
            term_py,
            trunc_py,
            win_py,
            stats_py,
            final_obs_py,
        ))
    }

    #[pyo3(signature = (seeds=None, arena_indices=None, active_players=None, powerups_enabled=None, merged_dash_slash=None))]
    fn reset_all<'py>(
        &mut self,
        py: Python<'py>,
        seeds: Option<Vec<u64>>,
        arena_indices: Option<Vec<usize>>,
        active_players: Option<usize>,
        powerups_enabled: Option<bool>,
        merged_dash_slash: Option<bool>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let n = self.slots.len();
        if let Some(ref s) = seeds {
            if s.len() != n {
                return Err(PyValueError::new_err(format!(
                    "Expected seeds len {n}, got {}",
                    s.len()
                )));
            }
        }
        if let Some(ref a) = arena_indices {
            if a.len() != n {
                return Err(PyValueError::new_err(format!(
                    "Expected arena_indices len {n}, got {}",
                    a.len()
                )));
            }
            for &idx in a {
                if idx >= self.arenas.len() {
                    return Err(PyValueError::new_err(format!(
                        "arena_idx {idx} out of range 0..{}",
                        self.arenas.len()
                    )));
                }
            }
        }

        let obs_stride = NUM_PLAYERS * self.obs_dim;
        for (e, slot) in self.slots.iter_mut().enumerate() {
            let aid = if let Some(ref a) = arena_indices {
                a[e]
            } else if !self.arena_pool.is_empty() {
                self.arena_pool[slot.meta_rng.gen_range(0..self.arena_pool.len())]
            } else {
                slot.arena_idx
            };
            let sd = if let Some(ref s) = seeds {
                s[e]
            } else {
                slot.ep_counter = slot.ep_counter.wrapping_add(1);
                splitmix64(
                    slot.base_seed
                        ^ ((e as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ slot.ep_counter.wrapping_mul(0xBF58_476D_1CE4_E5B9),
                )
            };
            slot.reset_with(
                &self.arenas,
                aid,
                sd,
                active_players,
                powerups_enabled,
                merged_dash_slash,
            );
            self.obs_buf[e * obs_stride..(e + 1) * obs_stride].copy_from_slice(&slot.last_obs[..obs_stride]);
        }

        let obs_py = PyArray1::from_slice(py, &self.obs_buf).reshape([n, NUM_PLAYERS, self.obs_dim])?;
        Ok(obs_py)
    }

    #[pyo3(signature = (env_idx, arena_idx=None, seed=None, active_players=None, powerups_enabled=None, merged_dash_slash=None))]
    fn reset_env<'py>(
        &mut self,
        py: Python<'py>,
        env_idx: usize,
        arena_idx: Option<usize>,
        seed: Option<u64>,
        active_players: Option<usize>,
        powerups_enabled: Option<bool>,
        merged_dash_slash: Option<bool>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if env_idx >= self.slots.len() {
            return Err(PyValueError::new_err(format!(
                "env_idx {env_idx} out of range 0..{}",
                self.slots.len()
            )));
        }
        if let Some(aid) = arena_idx {
            if aid >= self.arenas.len() {
                return Err(PyValueError::new_err(format!(
                    "arena_idx {aid} out of range 0..{}",
                    self.arenas.len()
                )));
            }
        }
        let slot = &mut self.slots[env_idx];
        let aid = arena_idx.unwrap_or_else(|| {
            if !self.arena_pool.is_empty() {
                self.arena_pool[slot.meta_rng.gen_range(0..self.arena_pool.len())]
            } else {
                slot.arena_idx
            }
        });
        let sd = seed.unwrap_or_else(|| {
            slot.ep_counter = slot.ep_counter.wrapping_add(1);
            splitmix64(
                slot.base_seed
                    ^ ((env_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ slot.ep_counter.wrapping_mul(0xBF58_476D_1CE4_E5B9),
            )
        });
        slot.reset_with(
            &self.arenas,
            aid,
            sd,
            active_players,
            powerups_enabled,
            merged_dash_slash,
        );
        let obs_stride = NUM_PLAYERS * self.obs_dim;
        self.obs_buf[env_idx * obs_stride..(env_idx + 1) * obs_stride]
            .copy_from_slice(&slot.last_obs[..obs_stride]);
        let arr = PyArray1::from_slice(py, &slot.last_obs[..obs_stride]).reshape([NUM_PLAYERS, self.obs_dim])?;
        Ok(arr)
    }

    fn set_bot_types(&mut self, bot_types: PyReadonlyArray2<'_, i32>) -> PyResult<()> {
        let n = self.slots.len();
        let shape = bot_types.shape();
        if shape != [n, NUM_PLAYERS] {
            return Err(PyValueError::new_err(format!(
                "Expected bot_types shape ({n}, {NUM_PLAYERS}), got {:?}",
                shape
            )));
        }
        if bot_types.is_c_contiguous() {
            let slice = bot_types.as_slice()?;
            for (e, slot) in self.slots.iter_mut().enumerate() {
                let off = e * NUM_PLAYERS;
                slot.bot_types.copy_from_slice(&slice[off..off + NUM_PLAYERS]);
            }
        } else {
            let view = bot_types.as_array();
            for (e, slot) in self.slots.iter_mut().enumerate() {
                for s in 0..NUM_PLAYERS {
                    slot.bot_types[s] = view[[e, s]];
                }
            }
        }
        for slot in &mut self.slots {
            slot.refresh_bot_obs();
        }
        Ok(())
    }

    fn set_arena_pool(&mut self, arena_indices: Vec<usize>) -> PyResult<()> {
        if arena_indices.is_empty() {
            return Err(PyValueError::new_err("arena_indices must be non-empty"));
        }
        for &idx in &arena_indices {
            if idx >= self.arenas.len() {
                return Err(PyValueError::new_err(format!(
                    "arena_idx {idx} out of range 0..{}",
                    self.arenas.len()
                )));
            }
        }
        self.arena_pool = arena_indices;
        Ok(())
    }

    #[pyo3(signature = (active_players=None, powerups_enabled=None, merged_dash_slash=None))]
    fn set_env_config(
        &mut self,
        active_players: Option<usize>,
        powerups_enabled: Option<bool>,
        merged_dash_slash: Option<bool>,
    ) {
        for slot in &mut self.slots {
            if let Some(ap) = active_players {
                slot.world.active_players = ap.clamp(1, NUM_PLAYERS);
            }
            if let Some(pu) = powerups_enabled {
                slot.world.set_powerups_enabled(pu);
            }
            if let Some(m) = merged_dash_slash {
                slot.world.merged_dash_slash = m;
            }
        }
    }

    fn get_observations<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let n = self.slots.len();
        let obs_stride = NUM_PLAYERS * self.obs_dim;
        for (e, slot) in self.slots.iter().enumerate() {
            self.obs_buf[e * obs_stride..(e + 1) * obs_stride].copy_from_slice(&slot.last_obs[..obs_stride]);
        }
        let arr = PyArray1::from_slice(py, &self.obs_buf).reshape([n, NUM_PLAYERS, self.obs_dim])?;
        Ok(arr)
    }

    fn get_alive<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let n = self.slots.len();
        let mut out = vec![false; n * NUM_PLAYERS];
        for (e, slot) in self.slots.iter().enumerate() {
            for s in 0..NUM_PLAYERS {
                out[e * NUM_PLAYERS + s] = slot.world.players[s].alive;
            }
        }
        let arr = PyArray1::from_slice(py, &out).reshape([n, NUM_PLAYERS])?;
        Ok(arr)
    }

    fn get_arena_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        let out: Vec<i32> = self.slots.iter().map(|s| s.arena_idx as i32).collect();
        PyArray1::from_slice(py, &out)
    }

    fn get_episode_ticks<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        let out: Vec<i32> = self.slots.iter().map(|s| s.last_episode_ticks).collect();
        PyArray1::from_slice(py, &out)
    }

    fn get_active_players<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        let out: Vec<i32> = self
            .slots
            .iter()
            .map(|s| s.world.active_players as i32)
            .collect();
        PyArray1::from_slice(py, &out)
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.slots.len()
    }

    #[getter]
    fn num_arenas(&self) -> usize {
        self.arenas.len()
    }

    #[getter]
    fn arena_ids(&self) -> Vec<String> {
        self.arena_ids.clone()
    }

    #[getter]
    fn auto_reset(&self) -> bool {
        self.auto_reset
    }

    #[setter(auto_reset)]
    fn set_auto_reset(&mut self, enabled: bool) {
        self.auto_reset = enabled;
    }

    // ---- TRAINING-ONLY hooks (allen-bot). All default to off; none changes a default run. ----

    /// D47: with probability `prob` per episode, sudden death starts at U(lo_s, hi_s) seconds.
    fn set_sd_curriculum(&mut self, prob: f32, lo_s: f32, hi_s: f32) {
        for slot in &mut self.slots {
            slot.world.sd_curriculum = (prob, lo_s, hi_s);
        }
    }

    /// D86: rounds last `ticks` more after the last death once <= 1 player stands (tournament: 87); deaths in that window
    /// count and can make it a draw. `early` ends the window once no other player's disc is in the air. 0 = off.
    #[pyo3(signature = (ticks, early=false))]
    fn set_round_end_delay(&mut self, ticks: u32, early: bool) {
        for slot in &mut self.slots {
            slot.end_delay = ticks;
            slot.end_early = early;
            slot.world.continue_after_done = ticks > 0;
        }
    }

    /// D87: copy every world exactly as it is now.
    fn save_states(&self) -> SavedStates {
        SavedStates { slots: self.slots.clone() }
    }

    /// D87: env `e` continues from entry `i` of `saved` (same arena list). Its episode seeds stay its own, so the round
    /// after this one is a normal new round. Returns the round tick it continues from.
    fn load_state(&mut self, e: usize, saved: &SavedStates, i: usize) -> PyResult<u32> {
        let src = saved.slots.get(i).ok_or_else(|| PyValueError::new_err("load_state: no such saved state"))?;
        let n = self.slots.len();
        let slot = self.slots.get_mut(e).ok_or_else(|| PyValueError::new_err(format!("load_state: env {e} out of range 0..{n}")))?;
        if src.obs_dim != slot.obs_dim || src.arena_idx >= self.arenas.len() || src.world.arena_key != Arc::as_ptr(&self.arenas[src.arena_idx]) as usize {
            return Err(PyValueError::new_err("load_state: the state was saved by a different VecSimCore"));
        }
        let (meta_rng, ep_counter, base_seed, env_idx) = (slot.meta_rng.clone(), slot.ep_counter, slot.base_seed, slot.env_idx);
        *slot = src.clone();
        slot.meta_rng = meta_rng;
        slot.ep_counter = ep_counter;
        slot.base_seed = base_seed;
        slot.env_idx = env_idx;
        slot.hold = false;
        Ok(slot.world.tick)
    }

    /// D86: the next `step` call skips these envs (nothing moves, nothing is counted). An env that decides every 2 ticks
    /// uses it when a round ends on the first of them, so the next round starts on a decision, as in the match drivers.
    fn hold_next(&mut self, envs: Vec<usize>) -> PyResult<()> {
        for e in envs {
            let n = self.slots.len();
            self.slots.get_mut(e).ok_or_else(|| PyValueError::new_err(format!("hold_next: env {e} out of range 0..{n}")))?.hold = true;
        }
        Ok(())
    }

    /// D83: 2-player rounds trade spawn points with probability `prob` (see SimWorld::spawn_swap_prob).
    fn set_spawn_swap(&mut self, prob: f32) {
        for slot in &mut self.slots {
            slot.world.spawn_swap_prob = prob;
        }
    }

    /// D240: from the next reset on, one of the players starts a round with a shield with this probability (see SimWorld::shield_prob).
    fn set_shield_prob(&mut self, prob: f32) {
        for slot in &mut self.slots {
            slot.world.shield_prob = prob;
        }
    }

    /// D240: (N, 6), who has a shield now.
    /// Row 228: (N,) seconds until every wall a switch set off stands still, 0 when nothing moves
    fn get_map_moving<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_iter(py, self.slots.iter().map(|s| allen_walls::left(&s.world)))
    }

    fn get_shields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        PyArray1::from_iter(py, self.slots.iter().flat_map(|s| s.world.players.iter().map(|p| p.has_powerup(PowerUpKind::Shield)))).reshape([self.slots.len(), NUM_PLAYERS])
    }

    /// D243: (N, 6, 6) for the critic in training: how long until a dash and a slash are back, what is left of the stun (all in s), how long this player has been
    /// recalling (retrieve_charge, 0 to 1.4), what is left of a dash and of a swing (s).
    fn get_clocks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let all = self.slots.iter().flat_map(|s| s.world.players.iter().map(move |p| (p, s.world.constants.slash.active_s, s.world.dt))).flat_map(|(p, active, dt)| {
            let dash = if p.dashing { p.dash_total_duration - p.dash_timer } else { 0.0 };
            // a blade is gone in the tick after its time is up, an empty hand's swing in the tick in which it is
            let swing = if p.is_disarming { active - p.slash_phase_timer } else if p.slashing { active + dt - p.slash_phase_timer } else { 0.0 };
            [p.dash_cd, p.slash_cd, p.stun_timer, p.retrieve_charge, dash, swing].map(|x| x.max(0.0))
        });
        PyArray1::from_iter(py, all).reshape([self.slots.len(), NUM_PLAYERS, 6])
    }

    /// D243: (N,) second of the round at which sudden death starts, drawn anew each round with `set_sd_curriculum`
    fn get_sd_start<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_iter(py, self.slots.iter().map(|s| s.world.sd_start_s()))
    }

    /// D83: alternative spawn positions, `alts[arena][spawn point] = [(x, y), ...]` (arena order = the
    /// arena list passed to `new`). Each reset picks one candidate per player from the episode seed.
    /// An empty list for a spawn point keeps the exact point. Pass `[]` to turn the feature off.
    fn set_spawn_alts(&mut self, alts: Vec<Vec<Vec<(f32, f32)>>>) -> PyResult<()> {
        if !alts.is_empty() && alts.len() != self.arenas.len() {
            return Err(PyValueError::new_err(format!(
                "set_spawn_alts: got {} arenas, the env has {}",
                alts.len(),
                self.arenas.len()
            )));
        }
        let mut map = std::collections::HashMap::new();
        for (a, t) in alts.into_iter().enumerate() {
            map.insert(Arc::as_ptr(&self.arenas[a]) as usize, t);
        }
        let map = Arc::new(map);
        for slot in &mut self.slots {
            slot.world.spawn_alts = Arc::clone(&map);
        }
        Ok(())
    }

    /// D214: (N, 6, 8) of the last tick: attacks with an empty hand, discs knocked out of the hand, levers hit, discs caught or picked up, bounces of the own disc, clashes, kills with a bounced disc, own deaths by a wall that squished him; like the tick stats of `step`, also in the tick that ended a round.
    fn get_tick_extra<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<i32>>> {
        PyArray1::from_iter(py, self.slots.iter().flat_map(|s| s.extra.iter().flatten().copied())).reshape([self.slots.len(), NUM_PLAYERS, 8])
    }

    /// D51: per-env dynamic map state, padded to the max count over loaded arenas.
    /// Returns (moving-wall centers (N, W, 2), switch cooldowns (N, S), prop broken 0/1 (N, P)).
    #[allow(clippy::type_complexity)]
    fn get_map_dynamic<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
        let n = self.slots.len();
        let wm = self.arenas.iter().map(|a| a.moving_walls.len()).max().unwrap_or(0).max(1);
        let sm = self.arenas.iter().map(|a| a.switches.len()).max().unwrap_or(0).max(1);
        let pm = self.arenas.iter().map(|a| a.breakable_props.len()).max().unwrap_or(0).max(1);
        let mut mw = vec![0f32; n * wm * 2];
        let mut sw = vec![0f32; n * sm];
        let mut pb = vec![0f32; n * pm];
        for (e, slot) in self.slots.iter().enumerate() {
            let w = &slot.world;
            for (i, m) in w.arena.moving_walls.iter().enumerate().take(wm) {
                let (cx, cy) = w.arena.solid_walls[m.wall_index].center().unwrap_or((0.0, 0.0));
                mw[(e * wm + i) * 2] = cx;
                mw[(e * wm + i) * 2 + 1] = cy;
            }
            for (i, cd) in w.switch_cd.iter().enumerate().take(sm) {
                sw[e * sm + i] = *cd;
            }
            for (i, b) in w.prop_broken.iter().enumerate().take(pm) {
                pb[e * pm + i] = if *b { 1.0 } else { 0.0 };
            }
        }
        Ok((
            PyArray1::from_slice(py, &mw).reshape([n, wm, 2])?,
            PyArray1::from_slice(py, &sw).reshape([n, sm])?,
            PyArray1::from_slice(py, &pb).reshape([n, pm])?,
        ))
    }
}

#[pymodule]
fn _sim_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    if std::env::var("BFU_SERIAL").map_or(false, |v| v == "1") {
        // D163: no helper threads, so that os.fork() makes a working copy of a running simulator. Same results, one core.
        let _ = rayon::ThreadPoolBuilder::new().num_threads(1).use_current_thread().build_global();
    }
    m.add_class::<SimCore>()?;
    m.add_class::<VecSimCore>()?;
    m.add_class::<allen_feat::AllenFeat>()?;
    m.add_class::<allen_ahead::AllenAhead>()?;
    m.add_class::<allen_ahead::AllenLook>()?;
    m.add_class::<allen_path::AllenPath>()?;
    m.add_class::<allen_inputs::AllenInputs>()?;
    m.add_class::<allen_inputs::AllenRecall>()?;
    m.add_class::<allen_net::AllenNet>()?;
    m.add_class::<allen_shots::AllenShots>()?;
    m.add_class::<allen_tick::AllenTick>()?;
    m.add_class::<allen_clip::AllenClip>()?;
    m.add_class::<allen_mick::AllenMick>()?;
    m.add_class::<allen_mick::AllenMickSeat>()?;
    m.add_class::<SavedStates>()?;
    m.add_class::<allen_edge::AllenEdge>()?;
    m.add_class::<allen_ways::AllenWays>()?;
    m.add_class::<allen_ways::AllenSteps>()?;
    m.add_class::<allen_goals::AllenGoals>()?;
    m.add_class::<allen_arrow::AllenArrow>()?;
    m.add_class::<allen_look::AllenSync>()?;
    m.add_class::<allen_look::AllenTruth>()?;
    m.add_class::<allen_look::AllenClocks>()?;
    m.add_function(wrap_pyfunction!(allen_ways::allen_reach, m)?)?;
    m.add_function(wrap_pyfunction!(allen_edge::allen_flights, m)?)?;
    m.add_function(wrap_pyfunction!(allen_net::allen_draw, m)?)?;
    m.add_function(wrap_pyfunction!(allen_exam::exam_look, m)?)?;
    m.add_function(wrap_pyfunction!(allen_exam::exam_step, m)?)?;
    m.add("NUM_PLAYERS", NUM_PLAYERS)?;
    m.add("MAX_BOOMERANGS", MAX_BOOMERANGS)?;
    m.add("MAX_BOOKS", MAX_BOOKS)?;
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("OBS_DIM_V2", OBS_DIM_V2)?;
    m.add("V2_OPP_OFF", V2_OPP_OFF)?;
    m.add("V2_OPP_FIELDS", V2_OPP_FIELDS)?;
    m.add("V2_DISC_OFF", V2_DISC_OFF)?;
    m.add("V2_DISC_FIELDS", V2_DISC_FIELDS)?;
    m.add("V2_RAY_OFF", V2_RAY_OFF)?;
    m.add("V2_WORLD_OFF", V2_WORLD_OFF)?;
    m.add("ACTION_DIM", ACTION_DIM)?;
    m.add("TICK_STATS_DIM", TICK_STATS_DIM)?;
    m.add("TICK_STAT_NAMES", PyTuple::new(m.py(), TICK_STAT_NAMES)?)?;
    m.add("BOT_NONE", BOT_NONE)?;
    m.add("BOT_RANDOM", BOT_RANDOM)?;
    m.add("BOT_CHASER", BOT_CHASER)?;
    m.add("BOT_SPAMMER", BOT_SPAMMER)?;
    Ok(())
}
