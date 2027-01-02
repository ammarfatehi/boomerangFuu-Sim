//! D85: Rust port of the per-decision parts of `allen_bot/mapgrid.py` (`MapGrid.build`) and
//! `allen_bot/zonenav.py` (`feats` / `enemy_feats` / `biased_feats`). Training only: the submission keeps the
//! numpy code, and `allen_bot/test_fastfeat.py` holds the two to the same outputs.
//!
//! The one-time map setup (rasters, point clouds, walkable grids, crate masks) stays in Python and is handed over
//! as arrays. Gate masks for a gate position not seen before come from a Python callback (rare, cached).
//! Arithmetic follows numpy 2 scalar rules (float32 with Python floats cast to float32) so results match the
//! reference to rounding.

use numpy::ndarray::{ArrayView1, ArrayView2};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const N_CH: usize = 5;
const NEAR_N: usize = 15;
const FAR_N: usize = 11;
const NEAR_K: usize = NEAR_N * NEAR_N;
const FAR_K: usize = FAR_N * FAR_N;
pub const GRID_DIM: usize = N_CH * (NEAR_K + FAR_K);
const PATH_DIM: usize = 5;
const FINAL_HALF: f64 = 5.0 / 1.7556;
const DIST_CAP: f64 = 40.0;
const CRATE_COST: f32 = 1.5;
const HINT_AHEAD: [f64; 2] = [0.7, 1.3];
const SWITCH_REACH: f64 = 1.4;
const ENEMY_K: usize = 2;
const BLOCK: usize = 3;
const BOX_MARGIN: f32 = 0.9;
const WIN: i64 = 2;
const FIELD_CAP: usize = 6000;
const WPC_CAP: usize = 200_000;

struct GridData {
    static_flat: Vec<f32>,
    hm: usize,
    wm: usize,
    hw: Vec<[i64; 2]>,
    origin: Vec<[f32; 2]>,
    bounds: Vec<[f32; 4]>,
    centers: Vec<[f32; 2]>,
    half: Vec<[f32; 2]>,
    q_off: Vec<usize>,
    r_xy: Vec<[f32; 2]>,
    r_kind: Vec<i64>,
    r_obj: Vec<usize>,
    off_n: Vec<[f32; 2]>,
    off_f: Vec<[f32; 2]>,
    /// mapgrid.windows (D318) of each map: middle of the mouth, which way it looks, half its width, how far one is moved
    win: Vec<Vec<[f32; 7]>>,
}

/// mapgrid.through: does the line from p to (x, y) go into this mouth?
#[inline]
fn through(w: &[f32; 7], p: [f32; 2], x: f32, y: f32) -> bool {
    let a = (p[0] - w[0]) * w[2] + (p[1] - w[1]) * w[3];
    let b = (x - w[0]) * w[2] + (y - w[1]) * w[3];
    if !(a > 0.0 && b < 0.0) {
        return false;
    }
    let t = a / (a - b);
    ((p[1] + (y - p[1]) * t - w[1]) * w[2] - (p[0] + (x - p[0]) * t - w[0]) * w[3]).abs() <= w[4]
}

struct NavArena {
    nx: usize,
    ny: usize,
    x0: f32,
    y0: f32,
    ok: Vec<bool>,
    xs: Vec<f32>,
    ys: Vec<f32>,
    pen: Vec<f32>,
    crate_cells: Vec<u64>,
    crate_valid: u64,
    crate_nonempty: u64,
    gate_home: Vec<(f64, f64)>,
    gate_pos: Vec<Vec<(f64, f64)>>,
    sw_pt: Vec<(f64, f64)>,
    sw_tgt: Vec<Vec<usize>>,
    /// D243: by half-cell of the player, bit k = no wall between it and window cell k (empty: not looked at)
    side: Vec<i64>,
    /// D318: (the cell in front of a mouth of a portal, the one in front of the mouth he comes out of), and what the step counts
    doors: (Vec<(usize, usize)>, f32),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TKey {
    Box(i32, i32, i32, i32, i32, i32),
    Blk(i32, i32),
    Sw(u32),
}

struct Cfg {
    a: usize,
    ok: Vec<bool>,
}

struct Win {
    wi: [usize; 25],
    wj: [usize; 25],
    fw: [f32; 25],
    d0: f64,
}

#[derive(Default)]
struct Nav {
    arenas: Vec<NavArena>,
    gate_cb: Option<PyObject>,
    gmask: HashMap<(usize, usize, i64, i64), Vec<bool>>,
    cfg_ix: HashMap<(usize, Vec<i64>), usize>,
    cfgs: Vec<Cfg>,
    field_ix: HashMap<(usize, TKey, bool), usize>,
    through: bool, // set by every call: does the way lead through the portals (D318). MickBot has rules of its own for them and says no
    fields: Vec<Vec<f32>>,
    wpc: HashMap<(usize, i64, i64), (i32, i32)>,
    ts: [f64; 6],
    n_fields_built: u64,
}

fn clampi(v: f32, n: usize) -> usize {
    let f = v.floor();
    if !(f > 0.0) {
        0
    } else if f >= n as f32 {
        n - 1
    } else {
        f as usize
    }
}

fn round4(c: f64) -> i64 {
    (c * 4.0).round_ties_even() as i64
}

impl Nav {
    fn cellij(&self, a: usize, px: f32, py: f32) -> (usize, usize) {
        let ar = &self.arenas[a];
        (clampi(px - ar.x0, ar.nx), clampi(py - ar.y0, ar.ny))
    }

    fn gate_mask(&mut self, a: usize, g: usize, qx: i64, qy: i64) -> PyResult<()> {
        if self.gmask.contains_key(&(a, g, qx, qy)) {
            return Ok(());
        }
        let cb = self.gate_cb.as_ref().ok_or_else(|| PyValueError::new_err("AllenFeat: gate callback not set"))?;
        let v = Python::with_gil(|py| -> PyResult<Vec<bool>> {
            let res = cb.call1(py, (a, g, qx as f64 / 4.0, qy as f64 / 4.0))?;
            let arr: PyReadonlyArray2<bool> = res.extract(py)?;
            let v = arr.as_array().iter().cloned().collect();
            Ok(v)
        })?;
        let ar = &self.arenas[a];
        if v.len() != ar.nx * ar.ny {
            return Err(PyValueError::new_err("AllenFeat: gate mask has the wrong shape"));
        }
        self.gmask.insert((a, g, qx, qy), v);
        Ok(())
    }

    fn cfg(&mut self, a: usize, gq: &[i64]) -> PyResult<usize> {
        let key = (a, gq.to_vec());
        if let Some(&i) = self.cfg_ix.get(&key) {
            return Ok(i);
        }
        let mut ok = self.arenas[a].ok.clone();
        for g in 0..gq.len() / 2 {
            self.gate_mask(a, g, gq[2 * g], gq[2 * g + 1])?;
            let m = &self.gmask[&(a, g, gq[2 * g], gq[2 * g + 1])];
            for (o, b) in ok.iter_mut().zip(m.iter()) {
                *o &= !*b;
            }
        }
        self.cfgs.push(Cfg { a, ok });
        self.cfg_ix.insert(key, self.cfgs.len() - 1);
        Ok(self.cfgs.len() - 1)
    }

    fn target_cells(&self, ci: usize, key: TKey) -> Vec<usize> {
        let cfg = &self.cfgs[ci];
        let ar = &self.arenas[cfg.a];
        let (nx, ny) = (ar.nx, ar.ny);
        let mut cells = Vec::new();
        match key {
            TKey::Box(i0, i1, j0, j1, ci_, cj_) => {
                if i1 >= i0 && j1 >= j0 {
                    for i in i0..=i1 {
                        for j in j0..=j1 {
                            cells.push(i as usize * ny + j as usize);
                        }
                    }
                } else {
                    cells.push(ci_ as usize * ny + cj_ as usize);
                }
            }
            TKey::Blk(bi, bj) => {
                let (bi, bj) = (bi as usize, bj as usize);
                for i in bi * BLOCK..((bi + 1) * BLOCK).min(nx) {
                    for j in bj * BLOCK..((bj + 1) * BLOCK).min(ny) {
                        cells.push(i * ny + j);
                    }
                }
            }
            TKey::Sw(s) => {
                let (px, py) = ar.sw_pt[s as usize];
                let (px, py) = (px as f32, py as f32);
                for i in 0..nx {
                    for j in 0..ny {
                        if (ar.xs[i] - px).hypot(ar.ys[j] - py) <= SWITCH_REACH as f32 && cfg.ok[i * ny + j] {
                            cells.push(i * ny + j);
                        }
                    }
                }
                if cells.is_empty() {
                    for i in 0..nx {
                        for j in 0..ny {
                            if (ar.xs[i] - px).hypot(ar.ys[j] - py) <= (SWITCH_REACH + 1.0) as f32 {
                                cells.push(i * ny + j);
                            }
                        }
                    }
                }
            }
        }
        cells
    }

    /// Walking-distance field to the target (same least fixed point as zonenav._field, by Dijkstra in float32).
    fn field(&mut self, ci: usize, key: TKey) -> usize {
        let through = self.through && !self.arenas[self.cfgs[ci].a].doors.0.is_empty();
        if let Some(&i) = self.field_ix.get(&(ci, key, through)) {
            return i;
        }
        let tcells = self.target_cells(ci, key);
        let cfg = &self.cfgs[ci];
        let ar = &self.arenas[cfg.a];
        let (nx, ny) = (ar.nx, ar.ny);
        let ok = &cfg.ok;
        let mut tgt: Vec<usize> = tcells.iter().cloned().filter(|&c| ok[c]).collect();
        if tgt.is_empty() && !tcells.is_empty() {
            let n = tcells.len() as f64;
            let c0 = tcells.iter().map(|&c| (c / ny) as f64).sum::<f64>() / n;
            let c1 = tcells.iter().map(|&c| (c % ny) as f64).sum::<f64>() / n;
            let mut best = f64::INFINITY;
            let mut bk = usize::MAX;
            for c in 0..nx * ny {
                if ok[c] {
                    let d = ((c / ny) as f64 - c0).powi(2) + ((c % ny) as f64 - c1).powi(2);
                    if d < best {
                        best = d;
                        bk = c;
                    }
                }
            }
            if bk != usize::MAX {
                tgt.push(bk);
            }
        }
        let mut d = vec![f32::INFINITY; nx * ny];
        let mut heap: BinaryHeap<(Reverse<u32>, usize)> = BinaryHeap::new();
        for &c in &tgt {
            d[c] = 0.0;
            heap.push((Reverse(0), c));
        }
        let diag = std::f64::consts::SQRT_2 as f32;
        loop {
            while let Some((Reverse(bits), u)) = heap.pop() {
                let du = f32::from_bits(bits);
                if du > d[u] {
                    continue;
                }
                let (ui, uj) = ((u / ny) as i64, (u % ny) as i64);
                for dx in -1i64..=1 {
                    for dy in -1i64..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let (vi, vj) = (ui + dx, uj + dy);
                        if vi < 0 || vj < 0 || vi >= nx as i64 || vj >= ny as i64 {
                            continue;
                        }
                        let v = vi as usize * ny + vj as usize;
                        if !ok[v] {
                            continue;
                        }
                        let w = if dx != 0 && dy != 0 { diag } else { 1.0 };
                        let nd = (du + w) + ar.pen[v];
                        if nd < d[v] {
                            d[v] = nd;
                            heap.push((Reverse(nd.to_bits()), v));
                        }
                    }
                }
            }
            if !through {
                break;
            }
            // once more, from the mouths: there it is as far as from the other one, and a step; until no portal makes a way shorter
            let less: Vec<(usize, f32)> = ar.doors.0.iter().map(|x| (x.0, d[x.1] + ar.doors.1)).collect();
            for (c, v) in less {
                if ok[c] && v < d[c] {
                    d[c] = v;
                    heap.push((Reverse(v.to_bits()), c));
                }
            }
            if heap.is_empty() {
                break;
            }
        }
        self.fields.push(d);
        self.n_fields_built += 1;
        self.field_ix.insert((ci, key, through), self.fields.len() - 1);
        self.fields.len() - 1
    }

    fn d_at(&self, a: usize, fi: usize, px: f32, py: f32) -> Win {
        let ar = &self.arenas[a];
        let f = &self.fields[fi];
        let (pi, pj) = self.cellij(a, px, py);
        let mut w = Win { wi: [0; 25], wj: [0; 25], fw: [0.0; 25], d0: 0.0 };
        let mut k = 0;
        for di in -WIN..=WIN {
            for dj in -WIN..=WIN {
                let i = (pi as i64 + di).clamp(0, ar.nx as i64 - 1) as usize;
                let j = (pj as i64 + dj).clamp(0, ar.ny as i64 - 1) as usize;
                w.wi[k] = i;
                w.wj[k] = j;
                w.fw[k] = f[i * ar.ny + j];
                k += 1;
            }
        }
        if !ar.side.is_empty() {
            let hx = (((px - ar.x0) / 0.5).floor() as i64).clamp(0, 2 * ar.nx as i64 - 1) as usize;
            let hy = (((py - ar.y0) / 0.5).floor() as i64).clamp(0, 2 * ar.ny as i64 - 1) as usize;
            let see = ar.side[hx * 2 * ar.ny + hy];
            if (0..25).any(|k| see >> k & 1 == 1 && w.fw[k].is_finite()) {
                for k in 0..25 {
                    if see >> k & 1 == 0 {
                        w.fw[k] = f32::INFINITY;
                    }
                }
            }
        }
        let mut d0 = f[pi * ar.ny + pj] as f64;
        if !d0.is_finite() {
            d0 = f64::INFINITY;
            for k in 0..25 {
                if w.fw[k].is_finite() {
                    let h = (w.wi[k] as f64 - pi as f64).hypot(w.wj[k] as f64 - pj as f64);
                    d0 = d0.min(w.fw[k] as f64 + h);
                }
            }
        }
        w.d0 = d0;
        w
    }

    fn dir_to(&self, a: usize, px: f32, py: f32, t: (i32, i32)) -> (f64, f64) {
        if t.0 < 0 {
            return (0.0, 0.0);
        }
        let ar = &self.arenas[a];
        let (v0, v1) = (ar.xs[t.0 as usize] - px, ar.ys[t.1 as usize] - py);
        let n = v0.hypot(v1);
        if n as f64 > 1e-6 {
            ((v0 / n) as f64, (v1 / n) as f64)
        } else {
            (0.0, 0.0)
        }
    }

    fn waypoint(&mut self, a: usize, ci: usize, fi: usize, px: f32, py: f32, w: &Win) -> (f64, f64) {
        if !(w.d0 > 0.0) {
            return (0.0, 0.0);
        }
        let (x0, y0, nx, ny) = {
            let ar = &self.arenas[a];
            (ar.x0, ar.y0, ar.nx, ar.ny)
        };
        let hx = ((px - x0) / 0.5).floor() as i64;
        let hy = ((py - y0) / 0.5).floor() as i64;
        if let Some(&t) = self.wpc.get(&(fi, hx, hy)) {
            return self.dir_to(a, px, py, t);
        }
        let qx = x0 + ((hx as f64 + 0.5) * 0.5) as f32;
        let qy = y0 + ((hy as f64 + 0.5) * 0.5) as f32;
        let (pi0, pj0) = self.cellij(a, qx, qy);
        let mut order: [usize; 25] = [0; 25];
        for (k, o) in order.iter_mut().enumerate() {
            *o = k;
        }
        order.sort_by(|&x, &y| w.fw[x].partial_cmp(&w.fw[y]).unwrap_or(std::cmp::Ordering::Equal));
        let d0f = w.d0 as f32;
        let mut t = (-1i32, -1i32);
        {
            let ar = &self.arenas[a];
            let ok = &self.cfgs[ci].ok;
            for &k in order.iter() {
                if !(w.fw[k] < d0f) {
                    break;
                }
                let (tx, ty) = (ar.xs[w.wi[k]], ar.ys[w.wj[k]]);
                let (ddx, ddy) = ((tx - qx) as f64, (ty - qy) as f64);
                let mut clear = true;
                for &ts in self.ts.iter() {
                    let sx = ((qx as f64 + ddx * ts - x0 as f64).floor() as i64).clamp(0, nx as i64 - 1) as usize;
                    let sy = ((qy as f64 + ddy * ts - y0 as f64).floor() as i64).clamp(0, ny as i64 - 1) as usize;
                    if !(ok[sx * ny + sy] || (sx == pi0 && sy == pj0)) {
                        clear = false;
                        break;
                    }
                }
                if clear {
                    t = (w.wi[k] as i32, w.wj[k] as i32);
                    break;
                }
            }
        }
        if t.0 < 0 {
            let mut bk = 0;
            for k in 1..25 {
                if w.fw[k] < w.fw[bk] {
                    bk = k;
                }
            }
            if w.fw[bk].is_finite() {
                t = (w.wi[bk] as i32, w.wj[bk] as i32);
            }
        }
        if self.wpc.len() > WPC_CAP {
            self.wpc.clear();
        }
        self.wpc.insert((fi, hx, hy), t);
        self.dir_to(a, px, py, t)
    }

    fn crate_ahead(&self, a: usize, bits: u64, px: f32, py: f32, dx: f64, dy: f64) -> bool {
        let ar = &self.arenas[a];
        if bits & ar.crate_nonempty == 0 || (dx == 0.0 && dy == 0.0) {
            return false;
        }
        for r in HINT_AHEAD {
            let (i, j) = self.cellij(a, px + (dx * r) as f32, py + (dy * r) as f32);
            if ar.crate_cells[i * ar.ny + j] & bits != 0 {
                return true;
            }
        }
        false
    }

    fn toggled(&self, a: usize, gq: &[i64], s: usize) -> Vec<i64> {
        let ar = &self.arenas[a];
        let mut out = gq.to_vec();
        for &t in &ar.sw_tgt[s] {
            if t >= gq.len() / 2 {
                continue;
            }
            let (cx, cy) = (out[2 * t] as f64 / 4.0, out[2 * t + 1] as f64 / 4.0);
            let mut best = f64::NEG_INFINITY;
            let mut far = (cx, cy);
            for &p in &ar.gate_pos[t] {
                let d = (p.0 - cx).powi(2) + (p.1 - cy).powi(2);
                if d > best {
                    best = d;
                    far = p;
                }
            }
            let ps = &ar.gate_pos[t];
            if ps.len() > 2 {
                // D320: the one that comes after the nearest
                let d = |p: &(f64, f64)| (p.0 - cx).powi(2) + (p.1 - cy).powi(2);
                let near = (1..ps.len()).fold(0, |b, i| if d(&ps[i]) < d(&ps[b]) { i } else { b });
                far = ps[(near + 1) % ps.len()];
            }
            out[2 * t] = round4(far.0);
            out[2 * t + 1] = round4(far.1);
        }
        out
    }

    /// -> (dx, dy, dist, hint); None when the target is on another floor island.
    fn route(&mut self, a: usize, px: f32, pyy: f32, gq: &[i64], bits: u64, key: TKey) -> PyResult<Option<[f64; 4]>> {
        let ci = self.cfg(a, gq)?;
        let fi = self.field(ci, key);
        let w = self.d_at(a, fi, px, pyy);
        if w.d0.is_finite() {
            let (dx, dy) = self.waypoint(a, ci, fi, px, pyy, &w);
            let hint = self.crate_ahead(a, bits, px, pyy, dx, dy);
            return Ok(Some([dx, dy, w.d0, hint as u8 as f64]));
        }
        let n_sw = self.arenas[a].sw_pt.len();
        let mut best: Option<(f64, usize, usize, Win)> = None;
        for s in 0..n_sw {
            let fs = self.field(ci, TKey::Sw(s as u32));
            let ws = self.d_at(a, fs, px, pyy);
            if !ws.d0.is_finite() {
                continue;
            }
            let gt = self.toggled(a, gq, s);
            let ct = self.cfg(a, &gt)?;
            let ft = self.field(ct, key);
            let sp = self.arenas[a].sw_pt[s];
            let dt = self.d_at(a, ft, sp.0 as f32, sp.1 as f32).d0;
            if !dt.is_finite() {
                continue;
            }
            let tot = ws.d0 + dt;
            if best.as_ref().map_or(true, |b| tot < b.0) {
                best = Some((tot, s, fs, ws));
            }
        }
        if let Some((tot, s, fs, ws)) = best {
            let sp = self.arenas[a].sw_pt[s];
            let (v0, v1) = (sp.0 as f32 - px, sp.1 as f32 - pyy);
            let n = (v0 as f64).hypot(v1 as f64);
            if n <= SWITCH_REACH {
                let nf = n as f32;
                let (dx, dy) = if n > 1e-6 { ((v0 / nf) as f64, (v1 / nf) as f64) } else { (0.0, 0.0) };
                return Ok(Some([dx, dy, tot, 1.0]));
            }
            let (dx, dy) = self.waypoint(a, ci, fs, px, pyy, &ws);
            let hint = self.crate_ahead(a, bits, px, pyy, dx, dy);
            return Ok(Some([dx, dy, tot, hint as u8 as f64]));
        }
        Ok(None)
    }

    fn state(&self, a: usize, pb: Option<ArrayView1<f32>>, mw: Option<ArrayView2<f32>>) -> (Vec<i64>, u64) {
        let ar = &self.arenas[a];
        let mut bits = 0u64;
        for k in 0..64usize {
            if ar.crate_valid >> k & 1 == 1 {
                let intact = match &pb {
                    None => true,
                    Some(p) => k >= p.len() || p[k] < 0.5,
                };
                if intact {
                    bits |= 1 << k;
                }
            }
        }
        let mut gq = Vec::with_capacity(ar.gate_home.len() * 2);
        for (g, home) in ar.gate_home.iter().enumerate() {
            let mut c = *home;
            if let Some(m) = &mw {
                if g < m.nrows() {
                    let (x, y) = (m[[g, 0]], m[[g, 1]]);
                    if x.is_finite() && y.is_finite() && x.abs() + y.abs() > 0.0 {
                        c = (x as f64, y as f64);
                    }
                }
            }
            gq.push(round4(c.0));
            gq.push(round4(c.1));
        }
        (gq, bits)
    }

    fn straight(px: f32, py: f32, qx: f32, qy: f32) -> (f32, f32, f64) {
        let (v0, v1) = (qx - px, qy - py);
        let n = (v0 as f64).hypot(v1 as f64);
        let nf = n as f32;
        if n > 1e-6 {
            (v0 / nf, v1 / nf, n)
        } else {
            (0.0, 0.0, n)
        }
    }

    fn final_box(b: [f32; 4], r: [f32; 4]) -> Option<[f32; 4]> {
        let fwc = (2.0 * FINAL_HALF) as f32;
        let mut best: Option<(f32, f32)> = None;
        for (lo, hi, s0, s1) in [(r[0], r[2], b[0], b[2]), (r[1], r[3], b[1], b[3])] {
            let sw = s1 - s0;
            let fw = if sw < fwc { sw } else { fwc };
            if sw - fw > 1.0 {
                let t = (sw - (hi - lo)) / (sw - fw);
                if best.map_or(true, |x| sw - fw > x.1) {
                    best = Some((t, sw - fw));
                }
            }
        }
        let t = match best {
            None => return Some(r),
            Some((t, _)) => if 1.0 < t { 1.0 } else { t },
        };
        if t < 0.02 {
            return None;
        }
        Some([b[0] + (r[0] - b[0]) / t, b[1] + (r[1] - b[1]) / t, b[2] + (r[2] - b[2]) / t, b[3] + (r[3] - b[3]) / t])
    }

    /// Zone route for one row -> (feats, dist); None = inactive (feats stay 0).
    #[allow(clippy::too_many_arguments)]
    fn zone_row(&mut self, a: usize, g: &GridData, o: ArrayView1<f32>, pb: Option<ArrayView1<f32>>,
                mw: Option<ArrayView2<f32>>) -> PyResult<Option<([f32; PATH_DIM], f32)>> {
        let (c, h) = (g.centers[a], g.half[a]);
        let (px, pyy) = (o[0] * h[0] + c[0], o[1] * h[1] + c[1]);
        let r = [o[271] * h[0] + c[0], o[272] * h[1] + c[1], o[273] * h[0] + c[0], o[274] * h[1] + c[1]];
        let t = match Self::final_box(g.bounds[a], r) {
            None => return Ok(None),
            Some(t) => t,
        };
        let (tx0, ty0, tx1, ty1) = (t[0], t[1], t[2], t[3]);
        let (x0, y0, nx, ny) = {
            let ar = &self.arenas[a];
            (ar.x0, ar.y0, ar.nx as i64, ar.ny as i64)
        };
        let wmin = if ty1 - ty0 < tx1 - tx0 { ty1 - ty0 } else { tx1 - tx0 };
        let m_ = if wmin > 2.0 * BOX_MARGIN + 1.0 { BOX_MARGIN } else { 0.0 };
        let lim = |v: f32| -> i64 { if v.is_nan() { 0 } else { v.clamp(-1.0e6, 1.0e6) as i64 } };
        let i0 = lim(((tx0 + m_ - x0) - 0.5).ceil()).max(0);
        let i1 = lim(((tx1 - m_ - x0) - 0.5).floor()).min(nx - 1);
        let j0 = lim(((ty0 + m_ - y0) - 0.5).ceil()).max(0);
        let j1 = lim(((ty1 - m_ - y0) - 0.5).floor()).min(ny - 1);
        let key = if i1 >= i0 && j1 >= j0 {
            TKey::Box(i0 as i32, i1 as i32, j0 as i32, j1 as i32, -1, -1)
        } else {
            let (ci, cj) = self.cellij(a, 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1));
            TKey::Box(i0 as i32, i1 as i32, j0 as i32, j1 as i32, ci as i32, cj as i32)
        };
        let (gq, bits) = self.state(a, pb, mw);
        match self.route(a, px, pyy, &gq, bits, key)? {
            None => {
                let qx = { let m = if tx0 > px { tx0 } else { px }; if tx1 < m { tx1 } else { m } };
                let qy = { let m = if ty0 > pyy { ty0 } else { pyy }; if ty1 < m { ty1 } else { m } };
                let (dx, dy, n) = Self::straight(px, pyy, qx, qy);
                Ok(Some(([1.0, dx, dy, (n.min(DIST_CAP) / DIST_CAP) as f32, 0.0], f32::INFINITY)))
            }
            Some(rt) => Ok(Some(([1.0, rt[0] as f32, rt[1] as f32, (rt[2].min(DIST_CAP) / DIST_CAP) as f32, rt[3] as f32], rt[2] as f32))),
        }
    }

    fn enemy_row(&mut self, a: usize, g: &GridData, o: ArrayView1<f32>, pb: Option<ArrayView1<f32>>,
                 mw: Option<ArrayView2<f32>>) -> PyResult<Option<([f32; PATH_DIM], f32)>> {
        let (c, h) = (g.centers[a], g.half[a]);
        let (px, pyy) = (o[0] * h[0] + c[0], o[1] * h[1] + c[1]);
        let mut cands: Vec<(f64, f32, f32)> = Vec::with_capacity(5);
        for s in 0..5 {
            let b = 15 + 16 * s;
            if o[b + 4] <= 0.5 {
                continue;
            }
            let (qx, qy) = (px + o[b] * 2.0 * h[0], pyy + o[b + 1] * 2.0 * h[1]);
            cands.push(((qx - px).hypot(qy - pyy) as f64, qx, qy));
        }
        if cands.is_empty() {
            return Ok(None);
        }
        cands.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
        let (gq, bits) = self.state(a, pb, mw);
        let mut best: Option<[f64; 4]> = None;
        for &(_, qx, qy) in cands.iter().take(ENEMY_K) {
            let (qi, qj) = self.cellij(a, qx, qy);
            let key = TKey::Blk((qi / BLOCK) as i32, (qj / BLOCK) as i32);
            if let Some(rt) = self.route(a, px, pyy, &gq, bits, key)? {
                if best.map_or(true, |b| rt[2] < b[2]) {
                    best = Some(rt);
                }
            }
        }
        match best {
            None => {
                let (dx, dy, n) = Self::straight(px, pyy, cands[0].1, cands[0].2);
                Ok(Some(([1.0, dx, dy, (n.min(DIST_CAP) / DIST_CAP) as f32, 0.0], f32::INFINITY)))
            }
            Some(rt) => Ok(Some(([1.0, rt[0] as f32, rt[1] as f32, (rt[2].min(DIST_CAP) / DIST_CAP) as f32, rt[3] as f32], rt[2] as f32))),
        }
    }

    fn trim(&mut self) {
        if self.fields.len() > FIELD_CAP {
            self.fields.clear();
            self.field_ix.clear();
            self.wpc.clear();
        }
        if self.cfgs.len() > 2048 {
            self.cfgs.clear();
            self.cfg_ix.clear();
            self.fields.clear();
            self.field_ix.clear();
            self.wpc.clear();
        }
        if self.gmask.len() > 4096 {
            self.gmask.clear();
        }
    }
}

#[pyclass]
pub struct AllenFeat {
    g: GridData,
    nav: Nav,
}

fn offsets(n: usize, cell: f64) -> Vec<[f32; 2]> {
    let off: Vec<f32> = (0..n).map(|i| ((i as f64 - (n as f64 - 1.0) / 2.0) * cell) as f32).collect();
    let mut v = Vec::with_capacity(n * n);
    for r in 0..n {
        for c in 0..n {
            v.push([off[c], off[r]]);
        }
    }
    v
}

impl AllenFeat {
    /// `route(biased=True)` for one living player: the feats row only (allen_mick.rs).
    pub(crate) fn biased_row(&mut self, a: usize, o: ArrayView1<f32>, pb: ArrayView1<f32>, mw: ArrayView2<f32>) -> PyResult<[f32; PATH_DIM]> {
        let (g, nav) = (&self.g, &mut self.nav);
        nav.through = false;
        nav.trim();
        if a >= nav.arenas.len() {
            return Err(PyValueError::new_err("AllenFeat.biased_row: arena index out of range"));
        }
        let (hw, hh) = (0.5 * (o[273] - o[271]), 0.5 * (o[274] - o[272]));
        if hw < 0.995 || hh < 0.995 || o[275] > 0.5 {
            if let Some((f, _)) = nav.zone_row(a, g, o, Some(pb), Some(mw))? {
                return Ok(f);
            }
        }
        Ok(nav.enemy_row(a, g, o, Some(pb), Some(mw))?.map_or([0.0; PATH_DIM], |x| x.0))
    }
}

#[pymethods]
impl AllenFeat {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(static_flat: PyReadonlyArray1<f32>, hm: usize, wm: usize, hw: PyReadonlyArray2<i64>, origin: PyReadonlyArray2<f32>,
           bounds: PyReadonlyArray2<f32>, centers: PyReadonlyArray2<f32>, half: PyReadonlyArray2<f32>,
           q_off: PyReadonlyArray1<i64>, r_xy: PyReadonlyArray2<f32>, r_kind: PyReadonlyArray1<i64>,
           r_obj: PyReadonlyArray1<i64>) -> PyResult<Self> {
        let a2 = |x: &PyReadonlyArray2<f32>| -> Vec<[f32; 2]> { x.as_array().rows().into_iter().map(|r| [r[0], r[1]]).collect() };
        let n_a = hw.as_array().nrows();
        let sf: Vec<f32> = static_flat.as_array().iter().cloned().collect();
        if sf.len() != n_a * 4 * hm * wm {
            return Err(PyValueError::new_err("AllenFeat: static raster size mismatch"));
        }
        let mut ts = [0.0f64; 6];
        let step = (1.0 - 0.15) / 5.0;
        for (i, t) in ts.iter_mut().enumerate() {
            *t = i as f64 * step + 0.15;
        }
        ts[5] = 1.0;
        Ok(Self {
            g: GridData {
                static_flat: sf,
                hm,
                wm,
                hw: hw.as_array().rows().into_iter().map(|r| [r[0], r[1]]).collect(),
                origin: a2(&origin),
                bounds: bounds.as_array().rows().into_iter().map(|r| [r[0], r[1], r[2], r[3]]).collect(),
                centers: a2(&centers),
                half: a2(&half),
                q_off: q_off.as_array().iter().map(|&x| x as usize).collect(),
                r_xy: a2(&r_xy),
                r_kind: r_kind.as_array().iter().cloned().collect(),
                r_obj: r_obj.as_array().iter().map(|&x| x.max(0) as usize).collect(),
                off_n: offsets(NEAR_N, 1.0),
                off_f: offsets(FAR_N, 4.0),
                win: vec![vec![]; n_a],
            },
            nav: Nav { ts, ..Default::default() },
        })
    }

    fn set_windows(&mut self, a: usize, win: Vec<[f32; 7]>) -> PyResult<()> {
        *self.g.win.get_mut(a).ok_or_else(|| PyValueError::new_err("AllenFeat.set_windows: no such map"))? = win;
        Ok(())
    }

    /// One call per arena, in arena order. `crates[k]` = cells blocked by crate k (None: does not block).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ok, x0, y0, xs, ys, crates, gate_home, gate_pos, sw_pt, sw_tgt, side=None))]
    fn add_nav_arena(&mut self, ok: PyReadonlyArray2<bool>, x0: f32, y0: f32, xs: Vec<f32>, ys: Vec<f32>,
                     crates: Vec<Option<PyReadonlyArray2<bool>>>, gate_home: Vec<(f64, f64)>,
                     gate_pos: Vec<Vec<(f64, f64)>>, sw_pt: Vec<(f64, f64)>, sw_tgt: Vec<Vec<usize>>,
                     side: Option<PyReadonlyArray1<i64>>) -> PyResult<()> {
        let okv = ok.as_array();
        let (nx, ny) = (okv.nrows(), okv.ncols());
        let side: Vec<i64> = side.map_or(vec![], |s| s.as_array().iter().cloned().collect());
        if !(side.is_empty() || side.len() == 4 * nx * ny) || xs.len() != nx || ys.len() != ny || crates.len() > 64 {
            return Err(PyValueError::new_err("AllenFeat: bad nav arena (shape, or more than 64 crates)"));
        }
        let mut crate_cells = vec![0u64; nx * ny];
        let (mut valid, mut nonempty) = (0u64, 0u64);
        for (k, c) in crates.iter().enumerate() {
            if let Some(m) = c {
                valid |= 1 << k;
                for (i, &b) in m.as_array().iter().enumerate() {
                    if b {
                        crate_cells[i] |= 1 << k;
                        nonempty |= 1 << k;
                    }
                }
            }
        }
        let pen = crate_cells.iter().map(|&b| if b != 0 { CRATE_COST } else { 0.0 }).collect();
        self.nav.arenas.push(NavArena {
            nx, ny, x0, y0,
            ok: okv.iter().cloned().collect(),
            xs, ys, pen, crate_cells,
            crate_valid: valid,
            crate_nonempty: nonempty,
            gate_home, gate_pos, sw_pt, sw_tgt, side,
            doors: (vec![], 0.0),
        });
        Ok(())
    }

    /// The mouths of the portals of arena a (D318): (cell in front of one, cell in front of the one he comes out of), what the step counts
    fn add_nav_doors(&mut self, a: usize, doors: Vec<(usize, usize)>, step: f32) -> PyResult<()> {
        let ar = self.nav.arenas.get_mut(a).ok_or_else(|| PyValueError::new_err("AllenFeat.add_nav_doors: no such arena"))?;
        if doors.iter().any(|x| x.0.max(x.1) >= ar.nx * ar.ny) {
            return Err(PyValueError::new_err("AllenFeat.add_nav_doors: no such cell"));
        }
        ar.doors = (doors, step);
        Ok(())
    }

    fn set_gate_cb(&mut self, cb: PyObject) {
        self.nav.gate_cb = Some(cb);
    }

    /// (cfgs, cached fields, cached waypoints, fields built so far)
    fn cache_sizes(&self) -> (usize, usize, usize, u64) {
        (self.nav.cfgs.len(), self.nav.fields.len(), self.nav.wpc.len(), self.nav.n_fields_built)
    }

    /// MapGrid.build. Row m reads dynamic state row m / rep. -> (M, GRID_DIM)
    #[pyo3(signature = (ai, obs, mw, sw, pb, alive=None, rep=1))]
    #[allow(clippy::too_many_arguments)]
    fn grid<'py>(&self, py: Python<'py>, ai: PyReadonlyArray1<'py, i64>, obs: PyReadonlyArray2<'py, f32>,
                 mw: PyReadonlyArray3<'py, f32>, sw: PyReadonlyArray2<'py, f32>, pb: PyReadonlyArray2<'py, f32>,
                 alive: Option<PyReadonlyArray1<'py, bool>>, rep: usize) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (ai, o, mw, sw, pb) = (ai.as_array(), obs.as_array(), mw.as_array(), sw.as_array(), pb.as_array());
        let alive = alive.as_ref().map(|a| a.as_array());
        let m = ai.len();
        let rep = rep.max(1);
        if o.nrows() != m || o.ncols() < 275 || mw.shape()[0] * rep < m || sw.nrows() * rep < m || pb.nrows() * rep < m {
            return Err(PyValueError::new_err("AllenFeat.grid: shape mismatch"));
        }
        let g = &self.g;
        let (wn, sn, pn) = (mw.shape()[1], sw.ncols(), pb.ncols());
        let plane = g.hm * g.wm;
        let mut out = vec![0f32; m * GRID_DIM];
        for row in 0..m {
            if let Some(al) = &alive {
                if !al[row] {
                    continue;
                }
            }
            let a = ai[row] as usize;
            let e = row / rep;
            let (c, h, b, org) = (g.centers[a], g.half[a], g.bounds[a], g.origin[a]);
            let (px, pyy) = (o[[row, 0]] * h[0] + c[0], o[[row, 1]] * h[1] + c[1]);
            let rect = [o[[row, 271]] * h[0] + c[0], o[[row, 272]] * h[1] + c[1], o[[row, 273]] * h[0] + c[0], o[[row, 274]] * h[1] + c[1]];
            let r = [rect[0].max(b[0]), rect[1].max(b[1]), rect[2].min(b[2]), rect[3].min(b[3])];
            let dst = &mut out[row * GRID_DIM..(row + 1) * GRID_DIM];
            let front = g.win[a].iter().any(|w| (px - w[0]) * w[2] + (pyy - w[1]) * w[3] > 0.0); // does he stand before a mouth at all
            for (base_o, offs, k_n, ch0) in [(0usize, &g.off_n, NEAR_K, 0usize), (N_CH * NEAR_K, &g.off_f, FAR_K, 2usize)] {
                // `offsets`: k = line * n + column, so where a column and a line lie is worked out once each (Speed 47)
                let n = if k_n == NEAR_K { NEAR_N } else { FAR_N };
                let (mut col, mut off_x) = ([usize::MAX; NEAR_N], [false; NEAR_N]);
                for k in 0..n {
                    let x = px + offs[k][0];
                    let ix = ((x - org[0]) * 2.0).floor() as i64;
                    if ix >= 0 && ix < g.hw[a][1] {
                        col[k] = ix as usize;
                    }
                    off_x[k] = x < r[0] || x > r[2];
                }
                let [solid, _, _, second, beyond] = [0, 1, 2, 3, 4].map(|c| base_o + c * k_n);
                for l in 0..n {
                    let y = pyy + offs[l * n][1];
                    let iy = ((y - org[1]) * 2.0).floor() as i64;
                    if iy >= 0 && iy < g.hw[a][0] {
                        let at = ((a * 4 + ch0) * g.hm + iy as usize) * g.wm;
                        let (one, two) = (&g.static_flat[at..at + g.wm], &g.static_flat[at + plane..at + plane + g.wm]);
                        for (k, &c) in col[..n].iter().enumerate() {
                            if c < g.wm {
                                dst[solid + l * n + k] = one[c];
                                dst[second + l * n + k] = two[c];
                            }
                        }
                    }
                    let off_y = y < r[1] || y > r[3];
                    for (d, &o) in dst[beyond + l * n..beyond + (l + 1) * n].iter_mut().zip(&off_x) {
                        if o | off_y {
                            *d = 1.0;
                        }
                    }
                }
                // the cells he sees through a mouth show what lies behind it
                for (k, off) in offs.iter().enumerate().take(if front { k_n } else { 0 }) {
                    let (x, y) = (px + off[0], pyy + off[1]);
                    let Some(w) = g.win[a].iter().find(|w| through(w, [px, pyy], x, y)) else { continue };
                    let (x, y) = (x + w[5], y + w[6]);
                    let ix = ((x - org[0]) * 2.0).floor() as i64;
                    let iy = ((y - org[1]) * 2.0).floor() as i64;
                    let (one, two) = if ix >= 0 && iy >= 0 && ix < g.hw[a][1] && iy < g.hw[a][0] {
                        let at = ((a * 4 + ch0) * g.hm + iy as usize) * g.wm + ix as usize;
                        (g.static_flat[at], g.static_flat[at + plane])
                    } else {
                        (0.0, 0.0)
                    };
                    (dst[solid + k], dst[second + k]) = (one, two);
                    dst[beyond + k] = (x < r[0] || x > r[2] || y < r[1] || y > r[3]) as u8 as f32;
                }
            }
            for qi in g.q_off[a]..g.q_off[a + 1] {
                let (kind, obj) = (g.r_kind[qi], g.r_obj[qi]);
                let (mut x, mut y) = (g.r_xy[qi][0], g.r_xy[qi][1]);
                let mut val = 1.0f32;
                match kind {
                    0 => {
                        let w = obj.min(wn.saturating_sub(1));
                        x += mw[[e, w, 0]];
                        y += mw[[e, w, 1]];
                    }
                    1 => val = 1.0 - pb[[e, obj.min(pn.saturating_sub(1))]],
                    2 => val = if sw[[e, obj.min(sn.saturating_sub(1))]] <= 1e-4 { 1.0 } else { 0.5 },
                    _ => continue,
                }
                if !(val > 0.0) {
                    continue;
                }
                let ch = kind.min(2) as usize;
                // where it is, unless a mouth shows something else there, and behind every mouth that shows it
                let win = &g.win[a];
                let here = std::iter::once((x, y)).filter(|&(x, y)| !win.iter().any(|w| through(w, [px, pyy], x, y)));
                let there = win.iter().enumerate().map(|(i, w)| (i, x - w[5], y - w[6]))
                    .filter(|&(i, x, y)| through(&win[i], [px, pyy], x, y) && !win[..i].iter().any(|v| through(v, [px, pyy], x, y))).map(|(_, x, y)| (x, y));
                for (x, y) in here.chain(there) {
                let (rx, ry) = (x - px, y - pyy);
                for (base_o, n, inv, hn) in [(0usize, NEAR_N, 1.0f32, 7.5f32), (N_CH * NEAR_K, FAR_N, 0.25f32, 5.5f32)] {
                    let cx = (rx * inv + hn).floor();
                    let cy = (ry * inv + hn).floor();
                    if cx >= 0.0 && cy >= 0.0 && cx < n as f32 && cy < n as f32 {
                        let i = base_o + ch * n * n + cy as usize * n + cx as usize;
                        if val < 1.0 {
                            if dst[i] < 0.5 {
                                dst[i] = 0.5;
                            }
                        } else {
                            dst[i] = 1.0;
                        }
                    }
                }
                }
            }
        }
        PyArray1::from_vec(py, out).reshape([m, GRID_DIM])
    }

    /// ways._field (D270): edges (nx, ny), bit k = from here one can step ways.STEPS[k]; cells: flat indices of the goal,
    /// rest: how far it still is from each of them -> how far it is from each cell.
    #[staticmethod]
    fn walk_field<'py>(py: Python<'py>, edges: PyReadonlyArray2<'py, u8>, cells: Vec<usize>, rest: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let e = edges.as_array();
        let (nx, ny) = e.dim();
        let e: Vec<u8> = e.iter().cloned().collect();
        let mut d = vec![f64::INFINITY; nx * ny];
        let mut heap: BinaryHeap<(Reverse<u64>, usize)> = BinaryHeap::new();
        for (c, r) in cells.into_iter().zip(rest) {
            if c >= d.len() || !(r >= 0.0) {
                return Err(PyValueError::new_err("AllenFeat.walk_field: no such cell, or less than no way left"));
            }
            d[c] = r;
            heap.push((Reverse(r.to_bits()), c));
        }
        let (n, r2) = (ny as i64, std::f64::consts::SQRT_2);
        let jump = [(n, 1.0), (1, 1.0), (n + 1, r2), (n - 1, r2), (-n, 1.0), (-1, 1.0), (-n - 1, r2), (1 - n, r2)];
        while let Some((Reverse(bits), c)) = heap.pop() {
            let dc = f64::from_bits(bits);
            if dc > d[c] {
                continue;
            }
            for (k, &(j, w)) in jump.iter().enumerate() {
                let v = c as i64 + j;
                if e[c] >> k & 1 == 1 && v >= 0 && (v as usize) < d.len() && dc + w < d[v as usize] {
                    d[v as usize] = dc + w;
                    heap.push((Reverse((dc + w).to_bits()), v as usize));
                }
            }
        }
        Ok(PyArray1::from_vec(py, d.into_iter().map(|x| x as f32).collect()).reshape([nx, ny])?)
    }

    /// ZoneNav.feats (biased=False) or ZoneNav.biased_feats (biased=True).
    /// -> (feats (M, 5), zone dist (M,), enemy dist (M,)). pb/mw row for row m is m / rep.
    #[pyo3(signature = (ai, obs, alive=None, pb=None, mw=None, rep=1, biased=true, through=false))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn route<'py>(&mut self, py: Python<'py>, ai: PyReadonlyArray1<'py, i64>, obs: PyReadonlyArray2<'py, f32>,
                  alive: Option<PyReadonlyArray1<'py, bool>>, pb: Option<PyReadonlyArray2<'py, f32>>,
                  mw: Option<PyReadonlyArray3<'py, f32>>, rep: usize, biased: bool, through: bool)
                  -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>)> {
        let (ai, o) = (ai.as_array(), obs.as_array());
        let alive = alive.as_ref().map(|a| a.as_array());
        let pb = pb.as_ref().map(|a| a.as_array());
        let mw = mw.as_ref().map(|a| a.as_array());
        let m = ai.len();
        let rep = rep.max(1);
        if o.nrows() != m || o.ncols() < 276 {
            return Err(PyValueError::new_err("AllenFeat.route: shape mismatch"));
        }
        let mut out = vec![0f32; m * PATH_DIM];
        let mut zd = vec![0f32; m];
        let mut ed = vec![0f32; m];
        let (g, nav) = (&self.g, &mut self.nav);
        nav.through = through;
        for row in 0..m {
            nav.trim();
            let a = ai[row] as usize;
            if a >= nav.arenas.len() {
                return Err(PyValueError::new_err("AllenFeat.route: arena index out of range"));
            }
            let e = row / rep;
            let orow = o.row(row);
            let live = alive.as_ref().map_or(true, |al| al[row]);
            let pbr = pb.as_ref().map(|p| p.row(e));
            let mwr = mw.as_ref().map(|w| w.index_axis(numpy::ndarray::Axis(0), e));
            let hw = 0.5 * (orow[273] - orow[271]);
            let hh = 0.5 * (orow[274] - orow[272]);
            let mut zone = false;
            if (hw < 0.995 || hh < 0.995 || orow[275] > 0.5) && live {
                if let Some((f, d)) = nav.zone_row(a, g, orow, pbr, mwr)? {
                    out[row * PATH_DIM..(row + 1) * PATH_DIM].copy_from_slice(&f);
                    zd[row] = d;
                    zone = true;
                }
            }
            if biased && !zone && live {
                if let Some((f, d)) = nav.enemy_row(a, g, orow, pbr, mwr)? {
                    out[row * PATH_DIM..(row + 1) * PATH_DIM].copy_from_slice(&f);
                    ed[row] = d;
                }
            }
        }
        Ok((PyArray1::from_vec(py, out).reshape([m, PATH_DIM])?, PyArray1::from_vec(py, zd), PyArray1::from_vec(py, ed)))
    }
}
