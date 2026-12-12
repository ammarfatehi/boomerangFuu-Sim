mod config;
mod geom;
mod sim;
mod state;

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::config::{Arena, ArenaDef, GameConstants};
use crate::state::{
    Boomerang, BoomerangState, PowerUpKind, SimWorld, ACTION_DIM, MAX_BOOKS, MAX_BOOMERANGS,
    NUM_PLAYERS, OBS_DIM,
};

#[pyclass]
pub struct SimCore {
    world: SimWorld,
    obs_buf: Vec<f32>,
}

#[pymethods]
impl SimCore {
    #[new]
    #[pyo3(signature = (constants_json, arena_json, seed=0, active_players=6))]
    fn new(
        constants_json: &str,
        arena_json: &str,
        seed: u64,
        active_players: usize,
    ) -> PyResult<Self> {
        let constants: GameConstants = serde_json::from_str(constants_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid constants JSON: {e}")))?;
        let arena_def: ArenaDef = serde_json::from_str(arena_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid arena JSON: {e}")))?;
        let arena = Arena::from_def(arena_def);
        let world = SimWorld::new(constants, arena, seed, active_players);
        Ok(Self {
            world,
            obs_buf: vec![0.0f32; NUM_PLAYERS * OBS_DIM],
        })
    }

    #[pyo3(signature = (seed, active_players=None))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seed: u64,
        active_players: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if let Some(n) = active_players {
            self.world.active_players = n.clamp(1, NUM_PLAYERS);
        }
        self.world.reset(seed);
        self.world.write_observations(&mut self.obs_buf);
        let arr = PyArray1::from_slice(py, &self.obs_buf).reshape([NUM_PLAYERS, OBS_DIM])?;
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
        if let Ok(slice) = actions.as_slice() {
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
        self.world.write_observations(&mut self.obs_buf);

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

        let obs_py = PyArray1::from_slice(py, &self.obs_buf).reshape([NUM_PLAYERS, OBS_DIM])?;
        let rew_py = rewards.to_vec().into_pyarray(py);
        let alive_py = alive.to_vec().into_pyarray(py);

        Ok((
            obs_py,
            rew_py,
            alive_py,
            self.world.done,
            self.world.truncated,
            winner,
        ))
    }

    /// Ultra-fast pure headless step (no Python numpy allocation) for tight soak/bench loops if needed.
    fn step_fast(&mut self, actions: PyReadonlyArray2<'_, f32>) -> PyResult<(bool, bool, Option<u8>)> {
        let shape = actions.shape();
        if shape != [NUM_PLAYERS, ACTION_DIM] {
            return Err(PyValueError::new_err(format!(
                "Expected actions of shape ({NUM_PLAYERS}, {ACTION_DIM}), got {:?}",
                shape
            )));
        }
        let mut act_arr = [[0.0f32; ACTION_DIM]; NUM_PLAYERS];
        if let Ok(slice) = actions.as_slice() {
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
        self.world.write_observations(&mut self.obs_buf);
        Ok((self.world.done, self.world.truncated, self.world.winner_id))
    }

    fn get_observations<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        self.world.write_observations(&mut self.obs_buf);
        let arr = PyArray1::from_slice(py, &self.obs_buf).reshape([NUM_PLAYERS, OBS_DIM])?;
        Ok(arr)
    }

    /// Export Replay JSON v1 frame dictionary.
    fn get_snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let frame = PyDict::new(py);
        frame.set_item("tick", self.world.tick)?;
        frame.set_item("zone_radius", self.world.zone_radius)?;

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
            pd.set_item("slashing", p.slashing)?;
            let slash_rem = if p.slashing {
                (p.slash_total_duration - p.slash_phase_timer).max(0.0)
            } else {
                0.0
            };
            pd.set_item("slash_timer", slash_rem)?;
            pd.set_item("charging", p.charging)?;
            pd.set_item("charge_level", (p.charge_timer / charge_max).clamp(0.0, 1.0))?;
            pd.set_item("boomerangs_held", p.boomerangs_held)?;
            pd.set_item("shield", p.has_powerup(PowerUpKind::Shield))?;
            pd.set_item("powerups", p.active_powerup_names())?;
            pd.set_item("kills", p.kills)?;
            players_list.append(pd)?;
        }
        frame.set_item("players", players_list)?;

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
            booms_list.append(bd)?;
        }
        frame.set_item("boomerangs", booms_list)?;

        let powerups_list = PyList::empty(py);
        for bk in &self.world.books {
            if !bk.active {
                continue;
            }
            let kd = PyDict::new(py);
            kd.set_item("id", bk.id)?;
            kd.set_item("x", bk.x)?;
            kd.set_item("y", bk.y)?;
            kd.set_item("kind", bk.kind.as_str())?;
            powerups_list.append(kd)?;
        }
        frame.set_item("powerups", powerups_list)?;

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
            ed.set_item("cause", ev.cause.as_deref())?;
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
        let p = &mut self.world.players[player_id];
        p.x = x;
        p.y = y;
        p.vx = 0.0;
        p.vy = 0.0;
        p.facing = facing;
        p.can_walk = true;
        p.can_rotate = true;
        p.stun_timer = 0.0;
        p.aim_move_lag = 0.0;
        p.fall_timer = 0.0;
        p.dashing = false;
        p.dash_cd = 0.0;
        p.slashing = false;
        p.slash_cd = 0.0;
        p.lunge_timer = 0.0;
        p.lunge_lock_timer = 0.0;
        p.invuln_timer = 0.0;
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
        p.vx = vx;
        p.vy = vy;
        p.boomerangs_held = boomerangs_held.min(p.max_boomerangs);
        p.alive = alive;
        p.disarmed = disarmed;
        Ok(())
    }

    /// Parity harness: set extra per-player state by field name (player-diameter units).
    /// Unknown keys raise, so the harness can't silently load nothing.
    fn debug_set_player_fields(&mut self, player_id: usize, fields: &Bound<'_, PyDict>) -> PyResult<()> {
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
        for (k, v) in fields.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "dashing" => p.dashing = v.extract()?,
                "dash_timer" => p.dash_timer = v.extract()?,
                "dash_total_duration" => p.dash_total_duration = v.extract()?,
                "dash_force" => p.dash_force = v.extract()?,
                "dash_dir_x" => p.dash_dir_x = v.extract()?,
                "dash_dir_y" => p.dash_dir_y = v.extract()?,
                "dash_cd" => p.dash_cd = v.extract()?,
                "can_walk" => p.can_walk = v.extract()?,
                "can_rotate" => p.can_rotate = v.extract()?,
                "lunge_timer" => p.lunge_timer = v.extract()?,
                "lunge_lock_timer" => p.lunge_lock_timer = v.extract()?,
                "lunge_dir_x" => p.lunge_dir_x = v.extract()?,
                "lunge_dir_y" => p.lunge_dir_y = v.extract()?,
                "stun_timer" => p.stun_timer = v.extract()?,
                "aim_move_lag" => p.aim_move_lag = v.extract()?,
                "charging" => p.charging = v.extract()?,
                "charge_timer" => p.charge_timer = v.extract()?,
                "retrieve_charge" => p.retrieve_charge = v.extract()?,
                "slashing" => p.slashing = v.extract()?,
                "slash_phase_timer" => p.slash_phase_timer = v.extract()?,
                "slash_total_duration" => p.slash_total_duration = v.extract()?,
                "slash_hit_players_mask" => p.slash_hit_players_mask = v.extract()?,
                "slash_cd" => p.slash_cd = v.extract()?,
                "invuln_timer" => p.invuln_timer = v.extract()?,
                "prev_throw_hold" => p.prev_throw_hold = v.extract()?,
                "disarmed" => p.disarmed = v.extract()?,
                "dash_hazard_from" => {}
                "vs_x" => p.vs_x = v.extract()?,
                "vs_y" => p.vs_y = v.extract()?,
                "push_timer" => p.push_timer = v.extract()?,
                "push_duration" => p.push_duration = v.extract()?,
                "push_dir_x" => p.push_dir_x = v.extract()?,
                "push_dir_y" => p.push_dir_y = v.extract()?,
                "push_strength" => p.push_strength = v.extract()?,
                other => return Err(PyValueError::new_err(format!("unknown field {other}"))),
            }
        }
        if let Some((x, y, vx, vy)) = hazard_from {
            let (dx, dy) = (self.world.players[player_id].dash_dir_x, self.world.players[player_id].dash_dir_y);
            let flag = self.world.dash_is_unsafe(x, y, vx, vy, dx, dy);
            self.world.players[player_id].stop_dash_on_hazards = flag;
        }
        Ok(())
    }

    fn debug_grant_powerup(&mut self, player_id: usize, kind: &str) -> PyResult<bool> {
        if player_id >= NUM_PLAYERS {
            return Err(PyValueError::new_err("Invalid player_id"));
        }
        let k = PowerUpKind::from_name(kind)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown powerup kind: {kind}")))?;
        let max_stacked = self.world.constants.powerups.max_stacked;
        let extra_max = self.world.constants.powerups.extra_boomerang.max_boomerangs;
        Ok(self.world.players[player_id].grant_powerup(k, max_stacked, extra_max))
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
            "Dropped" => BoomerangState::Dropped,
            other => return Err(PyValueError::new_err(format!("unknown state {other}"))),
        };
        let id = self.world.next_boomerang_id;
        self.world.next_boomerang_id += 1;
        let mut b = Boomerang::empty();
        b.active = true;
        b.id = id;
        b.owner_id = owner_id as u8;
        b.state = st;
        b.throw_strength = self.world.constants.boomerang.recall_acceleration * 0.6;
        for (k, v) in fields.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "x" => b.x = v.extract()?,
                "y" => b.y = v.extract()?,
                "vx" => b.vx = v.extract()?,
                "vy" => b.vy = v.extract()?,
                "throw_dir_x" => b.throw_dir_x = v.extract()?,
                "throw_dir_y" => b.throw_dir_y = v.extract()?,
                "throw_timer" => b.throw_timer = v.extract()?,
                "throw_duration" => b.throw_duration = v.extract()?,
                "throw_strength" => b.throw_strength = v.extract()?,
                "return_timer" => b.return_timer = v.extract()?,
                "speed_limit" => b.speed_limit = v.extract()?,
                "aim_power" => b.aim_power = v.extract()?,
                "is_spinning" => b.is_spinning = v.extract()?,
                "spin_angle_deg" => b.spin_angle_deg = v.extract()?,
                "spin_timer" => b.spin_timer = v.extract()?,
                "can_collide_with_owner" => b.can_collide_with_owner = v.extract()?,
                other => return Err(PyValueError::new_err(format!("unknown field {other}"))),
            }
        }
        self.world.boomerangs[slot] = b;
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
        let spd = (vx * vx + vy * vy).sqrt().max(1e-4);
        let speed_limit = spd.max(self.world.constants.boomerang.tap_throw_speed);
        let fuse_s = self.world.constants.powerups.explosive.fuse_after_impact_s;
        self.world.boomerangs[slot] = Boomerang {
            active: true,
            id,
            owner_id: owner_id as u8,
            x,
            y,
            vx,
            vy,
            spin_angle: 0.0,
            state: BoomerangState::Free,
            throw_dir_x: vx / spd,
            throw_dir_y: vy / spd,
            throw_timer: 0.0,
            throw_duration: 0.45,
            throw_strength: self.world.constants.boomerang.recall_acceleration * 0.6,
            return_timer: 0.0,
            speed_limit,
            aim_power: 0.0,
            is_spinning: false,
            spin_angle_deg: 0.0,
            spin_timer: 0.0,
            can_collide_with_owner: true,
            public_timer: 0.0,
            bounces: 0,
            age: 0.1,
            explosive,
            fuse_timer: if explosive { fuse_s } else { 0.0 },
            deflected_by: None,
            parry_grace_timer: 0.0,
        };
        if self.world.players[owner_id].boomerangs_held > 0 {
            self.world.players[owner_id].boomerangs_held -= 1;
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

    fn debug_count_books(&self) -> usize {
        self.world.books.iter().filter(|b| b.active).count()
    }
}

#[pymodule]
fn _sim_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SimCore>()?;
    m.add("NUM_PLAYERS", NUM_PLAYERS)?;
    m.add("MAX_BOOMERANGS", MAX_BOOMERANGS)?;
    m.add("MAX_BOOKS", MAX_BOOKS)?;
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("ACTION_DIM", ACTION_DIM)?;
    Ok(())
}
