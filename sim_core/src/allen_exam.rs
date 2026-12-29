//! Many single matches a tick at a time, for the lock-step exam (`allen_bot/quickexam.py`): what the submitted bots are told about the map
//! (`training.map_info.map_state_from_sim_snapshot(get_snapshot())`), what our inputs read of it (`MapGrid.dyn_from_map_state`), and the tick itself, without a
//! snapshot of the whole game per match. The rules stay `SimCore`'s: this only reads and calls `world.step`.
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray3, PyReadwriteArray2, PyReadwriteArray3};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::sim::powerups::{pt, pt_names_of_mask};
use crate::state::SimWorld;
use crate::{SimCore, ACTION_DIM, NUM_PLAYERS, OBS_DIM_V2};

/// `map_state_from_sim_snapshot`, key for key; None: this map has parts that are not written here (floors that move, traps, fire), take the long way.
fn state<'py>(py: Python<'py>, w: &SimWorld, zone0: f64, schema: i64) -> PyResult<Option<Bound<'py, PyDict>>> {
    let odd = !w.rotators.is_empty() || !w.floors.is_empty() || !w.paths.is_empty() || !w.traps.is_empty() || !w.falling.tiles.is_empty();
    if odd || w.books.iter().any(|b| b.active) || !w.cells_list().is_empty() {
        return Ok(None);
    }
    let d = PyDict::new(py);
    let zr = w.zone_radius as f64;
    d.set_item(intern!(py, "schema_version"), schema)?;
    d.set_item(intern!(py, "tick"), w.tick)?;
    d.set_item(intern!(py, "zone_radius"), zr)?;
    d.set_item(intern!(py, "zone_radius_norm"), (zr / zone0.max(1e-4)).max(0.0).min(1.0))?;
    d.set_item(intern!(py, "is_shrinking"), w.is_shrinking())?;
    let broken = PyList::empty(py);
    for (i, b) in w.prop_broken.iter().enumerate() {
        if *b {
            broken.append(&w.arena.breakable_props[i].id)?;
        }
    }
    d.set_item(intern!(py, "broken_prop_ids"), broken)?;
    let walls = PyList::empty(py);
    for (i, st) in w.moving_walls.iter().enumerate() {
        let wi = w.arena.moving_walls[i].wall_index;
        let (x, y) = w.arena.solid_walls[wi].center().unwrap_or((0.0, 0.0));
        let m = PyDict::new(py);
        m.set_item(intern!(py, "wall_index"), wi)?;
        m.set_item(intern!(py, "x"), x)?;
        m.set_item(intern!(py, "y"), y)?;
        m.set_item(intern!(py, "state"), format!("{:?}", st.phase))?;
        m.set_item(intern!(py, "move_percent"), st.move_percent)?;
        walls.append(m)?;
    }
    d.set_item(intern!(py, "moving_walls"), walls)?;
    d.set_item(intern!(py, "switch_cooldowns"), PyList::new(py, w.switch_cd.iter())?)?;
    for k in [intern!(py, "rotators"), intern!(py, "moving_floors"), intern!(py, "falling_tiles")] {
        d.set_item(k, PyList::empty(py))?;
    }
    let players = PyList::empty(py);
    for p in &w.players {
        let q = PyDict::new(py);
        q.set_item(intern!(py, "id"), p.id)?;
        q.set_item(intern!(py, "active"), PyList::new(py, p.pw_active_names())?)?;
        q.set_item(intern!(py, "reverse_inputs_s"), if p.pw.has(pt::REVERSE_INPUTS) { p.pw.timer.max(0.0) } else { 0.0 })?;
        q.set_item(intern!(py, "frozen_s"), if p.pw.ice.frozen { (7.0f32 - p.pw.ice.freeze_timer).max(0.0) } else { 0.0 })?;
        q.set_item(intern!(py, "slimed"), p.pw.ice.slimed)?;
        q.set_item(intern!(py, "on_fire"), p.is_on_fire)?;
        players.append(q)?;
    }
    let u = PyDict::new(py);
    u.set_item(intern!(py, "books"), PyList::empty(py))?;
    u.set_item(intern!(py, "players"), players)?;
    u.set_item(intern!(py, "boundary_owner"), w.pm.boundary_owner)?;
    u.set_item(intern!(py, "cells"), PyList::empty(py))?;
    let discs = PyList::empty(py);
    for b in w.boomerangs.iter().filter(|b| b.active) {
        let q = PyDict::new(py);
        q.set_item(intern!(py, "owner"), b.owner_id)?;
        q.set_item(intern!(py, "is_mini"), b.is_mini)?;
        q.set_item(intern!(py, "movement"), SimWorld::pwd_movement_name(b))?;
        q.set_item(intern!(py, "powerups"), pt_names_of_mask(b.dp.pw))?;
        q.set_item(intern!(py, "drilling"), b.dp.is_drilling)?;
        discs.append(q)?;
    }
    u.set_item(intern!(py, "discs"), discs)?;
    d.set_item(intern!(py, "powerups"), u)?;
    Ok(Some(d))
}

/// sims[j] is the match in row rows[j]. Fills that row of mw (gate centres; what a map has no gate for stays as it is), sw (switch cooldowns) and pb (broken
/// pots), and returns the map state for the matches in `want`, else None.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn exam_look<'py>(py: Python<'py>, sims: Vec<PyRef<'py, SimCore>>, rows: Vec<usize>, want: Vec<bool>, zone0: Vec<f64>, schema: i64, mut mw: PyReadwriteArray3<'py, f32>,
                      mut sw: PyReadwriteArray2<'py, f32>, mut pb: PyReadwriteArray2<'py, f32>) -> PyResult<Vec<Option<Bound<'py, PyDict>>>> {
    let (mut mw, mut sw, mut pb) = (mw.as_array_mut(), sw.as_array_mut(), pb.as_array_mut());
    let (n, k) = (mw.dim().0, sims.len());
    if [rows.len(), want.len(), zone0.len()] != [k; 3] || sw.nrows() != n || pb.nrows() != n || rows.iter().any(|r| *r >= n) {
        return Err(PyValueError::new_err("exam_look: sizes do not fit"));
    }
    let mut out = Vec::with_capacity(k);
    for (j, s) in sims.iter().enumerate() {
        let (w, r) = (&s.world, rows[j]);
        for (i, m) in w.arena.moving_walls.iter().enumerate().take(mw.dim().1) {
            let (x, y) = w.arena.solid_walls[m.wall_index].center().unwrap_or((0.0, 0.0));
            mw[[r, i, 0]] = x;
            mw[[r, i, 1]] = y;
        }
        for i in 0..sw.ncols() {
            sw[[r, i]] = w.switch_cd.get(i).copied().unwrap_or(0.0);
        }
        for i in 0..pb.ncols() {
            pb[[r, i]] = if w.prop_broken.get(i).copied().unwrap_or(false) { 1.0 } else { 0.0 };
        }
        out.push(if want[j] { state(py, w, zone0[j], schema)? } else { None });
    }
    Ok(out)
}

/// One tick of every match. act (n, 6, 5) as the bots gave it, cleaned here like `tournament.backends._clean_action`.
/// -> what everybody sees next (n, 6, 277), who of the two is alive (n, 2), is time up (n), deaths [(row, victim, cause)]
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn exam_step<'py>(py: Python<'py>, mut sims: Vec<PyRefMut<'py, SimCore>>, rows: Vec<usize>, act: PyReadonlyArray3<'py, f32>)
                      -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<bool>>, Bound<'py, PyArray1<bool>>, Vec<(usize, u8, &'static str)>)> {
    let act = act.as_array();
    let n = act.dim().0;
    if act.dim() != (n, NUM_PLAYERS, ACTION_DIM) || rows.len() != sims.len() || rows.iter().any(|r| *r >= n) {
        return Err(PyValueError::new_err("exam_step: sizes do not fit"));
    }
    let mut obs = Array3::<f32>::zeros((n, NUM_PLAYERS, OBS_DIM_V2));
    let mut alive = Array2::<bool>::default((n, 2));
    let mut cut = Array1::<bool>::default(n);
    let mut deaths = Vec::new();
    let flat = obs.as_slice_mut().unwrap();
    for (s, &r) in sims.iter_mut().zip(&rows) {
        let mut a = [[0.0f32; ACTION_DIM]; NUM_PLAYERS];
        for (p, row) in a.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                let x = act[[r, p, c]];
                *v = if x.is_nan() { 0.0 } else { x.max(if c < 2 { -1.0 } else { 0.0 }).min(1.0) };
            }
        }
        let w = &mut s.world;
        w.step(&a);
        let size = NUM_PLAYERS * OBS_DIM_V2;
        w.write_observations_dim(&mut flat[r * size..(r + 1) * size], OBS_DIM_V2);
        alive[[r, 0]] = w.players[0].alive;
        alive[[r, 1]] = w.players[1].alive;
        cut[r] = w.truncated;
        for e in w.events.iter().filter(|e| e.event_type == "kill") {
            if let Some(v) = e.victim_id.filter(|v| *v < 2) {
                deaths.push((r, v, e.cause.unwrap_or("None")));
            }
        }
    }
    Ok((obs.into_pyarray(py), alive.into_pyarray(py), cut.into_pyarray(py), deaths))
}
