//! Speed 33, three numpy pieces of a worker in Rust, a row at a time and to the same bits: `AllenSync` = LiveMap.sync (livemap.py), `AllenTruth` = MapTruth.rays (maptruth.py),
//! `AllenClocks` = clocks.before and clocks.settle (clocks.py). The numpy code stays the reference: allen_bot/test_fastlook.py. Where numpy goes over to f64 on the way, so does this.

use crate::allen_path::{AllenPath, V2};
use crate::allen_ways::{at2, length};
use numpy::{PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn wrong(what: &str) -> PyErr {
    PyValueError::new_err(format!("{what}: the sizes do not fit"))
}

// ---- LiveMap.sync

/// The arrays of a _WallStack (physics.py), by name
#[derive(FromPyObject)]
struct Stack {
    seg_a: Py<PyArray3<f32>>,
    seg_dir: Py<PyArray3<f32>>,
    seg_n: Py<PyArray3<f32>>,
    seg_aabb: Py<PyArray3<f32>>,
    cir_c: Py<PyArray3<f32>>,
    seg_len: Py<PyArray2<f32>>,
    cir_r: Py<PyArray2<f32>>,
    seg_inter: Py<PyArray2<bool>>,
    cir_inter: Py<PyArray2<bool>>,
}

/// A LiveMap: its arrays are changed in place
#[derive(FromPyObject)]
struct Live {
    st: Stack,
    tmpl: Stack,
    home: Py<PyArray3<f32>>,
    sobj: Py<PyArray2<i64>>,
    cobj: Py<PyArray2<i64>>,
    ai: Py<PyArray1<i64>>,
    mw: Py<PyArray3<f32>>,
    pb: Py<PyArray2<bool>>,
}

const GONE: f32 = 1e9; // livemap.py

#[pyclass]
pub struct AllenSync {
    l: Live,
}

#[pymethods]
impl AllenSync {
    #[new]
    fn new(live: Live) -> Self {
        Self { l: live }
    }

    /// ai (M,), gate centres (M, W, 2), broken pots (M, P); W and P may be wider than what the maps have
    fn sync(&self, py: Python, ai: PyReadonlyArray1<i64>, mw: PyReadonlyArray3<f32>, pb: PyReadonlyArray2<f32>) -> PyResult<()> {
        let l = &self.l;
        let (mut old_ai, mut old_mw, mut old_pb) = (l.ai.bind(py).readwrite(), l.mw.bind(py).readwrite(), l.pb.bind(py).readwrite());
        let (w, p, m) = (old_mw.shape()[1], old_pb.shape()[1], old_ai.len());
        let (ww, pp) = (mw.shape()[1], pb.shape()[1]);
        if ai.len() != m || mw.shape() != [m, ww, 2] || pb.shape()[0] != m || ww < w || pp < p {
            return Err(wrong("AllenSync.sync"));
        }
        let (ai, mw, pb) = (ai.as_slice()?, mw.as_slice()?, pb.as_slice()?);
        let (old_ai, old_mw, old_pb) = (old_ai.as_slice_mut()?, old_mw.as_slice_mut()?, old_pb.as_slice_mut()?);
        let stale: Vec<usize> = (0..m)
            .filter(|&r| {
                ai[r] != old_ai[r] || mw[2 * r * ww..][..2 * w] != old_mw[2 * r * w..][..2 * w] || pb[r * pp..][..p].iter().zip(&old_pb[r * p..][..p]).any(|(a, b)| (*a > 0.5) != *b)
            })
            .collect();
        if stale.is_empty() {
            return Ok(());
        }
        let home = l.home.bind(py).readonly();
        let (sobj, cobj) = (l.sobj.bind(py).readonly(), l.cobj.bind(py).readonly());
        let (maps, s, c) = (home.shape()[0], sobj.shape()[1], cobj.shape()[1]);
        if stale.iter().any(|&r| ai[r] < 0 || ai[r] as usize >= maps) {
            return Err(wrong("AllenSync.sync"));
        }
        let (home, sobj, cobj) = (home.as_slice()?, sobj.as_slice()?, cobj.as_slice()?);
        macro_rules! rows {
            ($($f:ident $n:expr),*) => {$({
                let (from, mut to) = (l.tmpl.$f.bind(py).readonly(), l.st.$f.bind(py).readwrite());
                let (from, to, n) = (from.as_slice()?, to.as_slice_mut()?, $n);
                for &r in &stale {
                    to[r * n..(r + 1) * n].copy_from_slice(&from[ai[r] as usize * n..][..n]);
                }
            })*};
        }
        rows!(seg_a 2 * s, seg_dir 2 * s, seg_n 2 * s, seg_aabb 4 * s, cir_c 2 * c, seg_len s, cir_r c, seg_inter s, cir_inter c);
        let (mut a, mut b, mut q) = (l.st.seg_a.bind(py).readwrite(), l.st.seg_aabb.bind(py).readwrite(), l.st.cir_c.bind(py).readwrite());
        let (a, b, q) = (a.as_slice_mut()?, b.as_slice_mut()?, q.as_slice_mut()?);
        let mut off = vec![[0f32; 2]; 1 + w + p];
        for &r in &stale {
            let g = ai[r] as usize;
            old_ai[r] = ai[r];
            old_mw[2 * r * w..][..2 * w].copy_from_slice(&mw[2 * r * ww..][..2 * w]);
            for k in 0..w {
                off[1 + k] = [mw[2 * (r * ww + k)] - home[2 * (g * w + k)], mw[2 * (r * ww + k) + 1] - home[2 * (g * w + k) + 1]];
            }
            for k in 0..p {
                old_pb[r * p + k] = pb[r * pp + k] > 0.5;
                off[1 + w + k] = [if old_pb[r * p + k] { GONE } else { 0.0 }; 2];
            }
            for k in 0..s {
                let (o, at) = (off[sobj[g * s + k] as usize], r * s + k);
                for x in 0..2 {
                    a[2 * at + x] += o[x];
                    b[4 * at + 2 * x] += o[x];
                    b[4 * at + 2 * x + 1] += o[x];
                }
            }
            for k in 0..c {
                let (o, at) = (off[cobj[g * c + k] as usize], r * c + k);
                q[2 * at] += o[0];
                q[2 * at + 1] += o[1];
            }
        }
        Ok(())
    }
}

// ---- MapTruth.rays

/// A piece of floor (mapgrid._pts_in_shape): a circle counts in f32, the other two in f64
enum Piece {
    Circle([f32; 3]),                // middle, radius squared
    Box([f32; 2], [f64; 4]),         // middle; cosine, sine, half sizes
    Corners(Vec<([f64; 2], [f64; 2])>), // each corner with the one before it
}

impl Piece {
    fn has(&self, x: f32, y: f32) -> bool {
        match self {
            Piece::Circle([cx, cy, r2]) => (x - cx) * (x - cx) + (y - cy) * (y - cy) <= *r2,
            Piece::Box(c, [co, si, w, h]) => {
                let (dx, dy) = ((x - c[0]) as f64, (y - c[1]) as f64);
                (dx * co + dy * si).abs() <= *w && (-dx * si + dy * co).abs() <= *h
            }
            Piece::Corners(v) => {
                let (x, y) = (x as f64, y as f64);
                v.iter().fold(false, |odd, (i, j)| odd ^ (((i[1] > y) != (j[1] > y)) && x < (j[0] - i[0]) * (y - i[1]) / (j[1] - i[1] + 1e-12) + i[0]))
            }
        }
    }
}

/// mapgrid.on_floor: in a crack that narrow there is floor too
fn on_floor(floor: &[Piece], x: f32, y: f32, crack: f32) -> bool {
    let at = |x: f32, y: f32| floor.iter().any(|s| s.has(x, y));
    at(x, y) || (at(x - crack, y) && at(x + crack, y)) || (at(x, y - crack) && at(x, y + crack))
}

#[pyclass]
pub struct AllenTruth {
    maps: [(Py<AllenPath>, Py<AllenSync>); 3], // outer, walls, edge
    mid: Vec<f32>,
    half: Vec<f32>,
    diag: Vec<f32>,
    floors: Vec<Option<Vec<Piece>>>, // None: nothing to fall off, or the floor moves
    dirs: Vec<V2>,
    crack: f32,
    still: (Py<PyArray3<f32>>, Py<PyArray2<f32>>),
}

#[pymethods]
impl AllenTruth {
    /// maps: outer, walls, edge. floors: a map's pieces (kind, its numbers), None where the game's water rays stay
    #[new]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn new(
        maps: [(Py<AllenPath>, Py<AllenSync>); 3], mid: PyReadonlyArray2<f32>, half: PyReadonlyArray2<f32>, diag: PyReadonlyArray1<f32>, floors: Vec<Option<Vec<(String, Vec<f64>)>>>, dirs: PyReadonlyArray2<f32>, crack: f64,
        still: (Py<PyArray3<f32>>, Py<PyArray2<f32>>),
    ) -> PyResult<Self> {
        let n = floors.len();
        if mid.shape() != [n, 2] || half.shape() != [n, 2] || diag.len() != n || dirs.shape() != [16, 2] {
            return Err(wrong("AllenTruth.new"));
        }
        let piece = |(kind, v): (String, Vec<f64>)| match (kind.as_str(), v.as_slice()) {
            ("circle", [x, y, r]) => Ok(Piece::Circle([*x as f32, *y as f32, (r * r) as f32])),
            ("obb", [x, y, c, s, w, h]) => Ok(Piece::Box([*x as f32, *y as f32], [*c, *s, *w, *h])),
            ("polygon", v) if v.len() >= 2 && v.len() % 2 == 0 => {
                let p: Vec<[f64; 2]> = v.chunks_exact(2).map(|q| [q[0], q[1]]).collect();
                Ok(Piece::Corners((0..p.len()).map(|i| (p[i], p[(i + p.len() - 1) % p.len()])).collect()))
            }
            _ => Err(wrong("AllenTruth.new, a piece of floor")),
        };
        let floors = floors.into_iter().map(|f| f.map(|f| f.into_iter().map(piece).collect::<PyResult<Vec<_>>>()).transpose()).collect::<PyResult<Vec<_>>>()?;
        Ok(Self { maps, mid: mid.as_slice()?.to_vec(), half: half.as_slice()?.to_vec(), diag: diag.as_slice()?.to_vec(), floors, dirs: dirs.as_slice()?.chunks_exact(2).map(|d| [d[0], d[1]]).collect(), crack: crack as f32, still })
    }

    /// raw (M, ..): the observations, whose rays begin at `at`
    #[pyo3(signature = (ai, raw, at, mw, pb, on))]
    #[allow(clippy::too_many_arguments)]
    fn rays<'py>(
        &self, py: Python<'py>, ai: PyReadonlyArray1<i64>, raw: PyReadonlyArray2<f32>, at: usize, mw: PyReadonlyArray3<f32>, pb: PyReadonlyArray2<f32>, on: Option<PyReadonlyArray1<bool>>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (m, wide) = (ai.len(), raw.shape()[1]);
        if raw.shape()[0] != m || at + 32 > wide || on.as_ref().is_some_and(|o| o.len() != m) || ai.as_array().iter().any(|a| *a < 0 || *a as usize >= self.floors.len()) {
            return Err(wrong("AllenTruth.rays"));
        }
        let (raw, maps) = (raw.as_slice()?, ai.as_slice()?);
        let on = match &on {
            Some(o) => Some(o.as_slice()?),
            None => None,
        };
        let mut out = Vec::with_capacity(32 * m);
        for r in raw.chunks_exact(wide) {
            out.extend_from_slice(&r[at..at + 32]);
        }
        let mut ask: [Vec<(usize, usize, V2)>; 3] = Default::default(); // of each of the three: row, direction, from where
        for r in 0..m {
            let o = &out[32 * r..32 * (r + 1)];
            if on.is_some_and(|on| !on[r]) || o.iter().all(|x| *x == 0.0) {
                continue; // a dead player's row is all zeros
            }
            let (a, p) = (maps[r] as usize, at2(&raw[r * wide..], 0));
            let (half, mid, reach) = (at2(&self.half, a), at2(&self.mid, a), self.diag[a]);
            let x = [p[0] * half[0] + mid[0], p[1] * half[1] + mid[1]];
            let outside = !(p[0].abs() <= 1.0 && p[1].abs() <= 1.0);
            for (k, d) in self.dirs.iter().enumerate() {
                // the way to the border as the game measures it: the nearest of its sides that lies ahead
                let side = |i: usize| {
                    let t = if d[i].abs() > 1e-6 { ((if d[i] > 0.0 { 1.0 } else { -1.0 }) * half[i] - p[i] * half[i]) / d[i] } else { f32::INFINITY };
                    if t >= 0.0 { t } else { f32::INFINITY }
                };
                if o[2 * k] * reach > side(0).min(side(1)) - 0.01 {
                    ask[outside as usize].push((r, k, x));
                }
            }
            if self.floors[a].is_some() {
                ask[2].extend((0..16).map(|k| (r, k, x)));
            }
        }
        for (which, ask) in ask.iter().enumerate() {
            if ask.is_empty() {
                continue;
            }
            let (path, sync) = &self.maps[which];
            if which < 2 {
                sync.borrow(py).sync(py, ai.clone(), mw.clone(), pb.clone())?;
            } else {
                sync.borrow(py).sync(py, ai.clone(), self.still.0.bind(py).readonly(), self.still.1.bind(py).readonly())?;
            }
            let path = path.borrow(py);
            crate::allen_walls!(path, py, w);
            let mut dry = (usize::MAX, false);
            for &(r, k, x) in ask {
                let a = maps[r] as usize;
                if which == 2 && dry.0 != r {
                    dry = (r, self.floors[a].as_ref().is_some_and(|f| on_floor(f, x[0], x[1], self.crack)));
                }
                out[32 * r + 2 * k + which / 2] = if which == 2 && !dry.1 {
                    0.0
                } else {
                    let (reach, h) = (self.diag[a], w.cast(r, x, self.dirs[k], self.diag[a], 0.0));
                    ((if h.hit { h.t } else { reach }) / reach).max(0.0).min(1.0)
                };
            }
        }
        PyArray1::from_vec(py, out).reshape([m, 32])
    }
}

// ---- clocks.py

/// What `settle` needs of a FeatureExtractor (vars)
#[derive(FromPyObject)]
struct Extractor {
    #[pyo3(item)]
    initialized: Py<PyArray1<bool>>,
    #[pyo3(item)]
    self_dash_cd: Py<PyArray1<f32>>,
    #[pyo3(item)]
    self_slash_cd: Py<PyArray1<f32>>,
    #[pyo3(item)]
    self_dash_elap: Py<PyArray1<f32>>,
    #[pyo3(item)]
    self_slash_elap: Py<PyArray1<f32>>,
    #[pyo3(item)]
    opp_dash_cd: Py<PyArray2<f32>>,
    #[pyo3(item)]
    opp_slash_cd: Py<PyArray2<f32>>,
    #[pyo3(item)]
    opp_dash_elap: Py<PyArray2<f32>>,
    #[pyo3(item)]
    opp_slash_elap: Py<PyArray2<f32>>,
    #[pyo3(item)]
    prev_self_dash: Py<PyArray1<bool>>,
    #[pyo3(item)]
    prev_self_slash: Py<PyArray1<bool>>,
    #[pyo3(item)]
    opp_hist_valid: Py<PyArray2<bool>>,
    #[pyo3(item)]
    opp_prev_dash: Py<PyArray2<bool>>,
    #[pyo3(item)]
    opp_prev_slash: Py<PyArray2<bool>>,
    #[pyo3(item)]
    opp_armed: Py<PyArray2<bool>>,
    #[pyo3(item)]
    self_hist: Py<PyArray3<f32>>,
    #[pyo3(item)]
    opp_hist: Py<PyArray4<f32>>,
    #[pyo3(item)]
    disc_prev_present: Py<PyArray2<bool>>,
    #[pyo3(item)]
    disc_prev_tag: Py<PyArray2<f32>>,
    #[pyo3(item)]
    disc_prev_owner: Py<PyArray2<i32>>,
    #[pyo3(item)]
    disc_hist: Py<PyArray4<f32>>,
    #[pyo3(item)]
    rammed: Py<PyArray2<f32>>,
    #[pyo3(item)]
    aimed: Py<PyArray2<f32>>,
}

/// .. and of its ObsFix
#[derive(FromPyObject)]
struct Fix {
    #[pyo3(item)]
    stun: Py<PyArray2<bool>>,
    #[pyo3(item)]
    phase: Py<PyArray2<i8>>,
    #[pyo3(item)]
    vel: Py<PyArray3<f32>>,
    #[pyo3(item)]
    tag: Py<PyArray2<f32>>,
    #[pyo3(item)]
    own: Py<PyArray2<i64>>,
    #[pyo3(item)]
    parried: Py<PyArray2<bool>>,
    #[pyo3(item)]
    since: Py<PyArray2<f32>>,
}

/// The numbers of clocks.py (clocks.NUMBERS)
#[derive(FromPyObject)]
struct Numbers {
    #[pyo3(item)]
    p_vel: f64,
    #[pyo3(item)]
    b_vel: f64,
    #[pyo3(item)]
    cut: f64,
    #[pyo3(item)]
    blade_v: f64,
    #[pyo3(item)]
    flash: (f64, f64),
    #[pyo3(item)]
    jump: f64,
    #[pyo3(item)]
    ram: f64,
    #[pyo3(item)]
    ram_v: f64,
    #[pyo3(item)]
    gone_reach: f64,
    #[pyo3(item)]
    clash_reach: f64,
    #[pyo3(item)]
    parry_reach: f64,
    #[pyo3(item)]
    turn: f64,
    #[pyo3(item)]
    keeps: f64,
    #[pyo3(item)]
    limit: f64,
    #[pyo3(item)]
    dash_cd: f64,
    #[pyo3(item)]
    dash_dur: f64,
    #[pyo3(item)]
    slash_cd: f64,
    #[pyo3(item)]
    slash_dur: f64,
    #[pyo3(item)]
    back: i8,
}

const ENEMY_AT: usize = 14; // V2_ENEMY_OFF, V2_ENEMY_W, N_ENEMY, V2_DISC_OFF, V2_DISC_W, N_DISC: test_fastlook.py compares
const ENEMY_W: usize = 15;
const DISC_AT: usize = 89;
const DISC_W: usize = 12;
const DISCS: usize = 12;
const MINE: [usize; 12] = [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 7, 8]; // x y vx vy fx fy armed dash slash stun aim charge
const HIS: [usize; 12] = [0, 1, 2, 3, 5, 6, 7, 10, 11, 12, 8, 9];

/// How things stood at the last look (clocks.before): made before the transform, `settle` comes after it
#[pyclass]
pub struct AllenClocks {
    k: Numbers,
    fe: Extractor,
    fix: Fix,
    flags: [Vec<bool>; 8], // initialized, prev_self_dash, prev_self_slash, opp_hist_valid, opp_prev_dash, opp_prev_slash, opp_armed, disc_prev_present
    nums: [Vec<f32>; 7],   // self_dash_cd, self_slash_cd, self_dash_elap, opp_dash_cd, opp_slash_cd, opp_dash_elap, disc_prev_tag
    me0: Vec<[f32; 7]>,
    disc0: Vec<[f32; 4]>,
    owner0: Vec<i32>,
    stun0: Vec<bool>,
    phase0: Vec<i8>,
    vel0: Vec<f32>,
    tag0: Vec<f32>,
    own0: Vec<i64>,
}

fn dot(a: V2, b: V2) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}
fn less(a: V2, b: V2) -> V2 {
    [a[0] - b[0], a[1] - b[1]]
}
fn times(a: V2, b: V2) -> V2 {
    [a[0] * b[0], a[1] * b[1]]
}
/// Who is nearest of those that count, if nearer than `reach`; the first of equally near ones
fn nearest(far: [f32; 6], reach: f32) -> Option<usize> {
    let mut q = 0;
    for k in 1..6 {
        if far[k] < far[q] {
            q = k;
        }
    }
    (far[q] < reach).then_some(q)
}
fn player(x: f32) -> usize {
    (x.round_ties_even() as i64).clamp(0, 5) as usize
}

#[pymethods]
impl AllenClocks {
    #[new]
    fn new(py: Python, k: Numbers, fe: Extractor, fix: Fix) -> PyResult<Self> {
        macro_rules! copy {
            ($x:expr) => {
                $x.bind(py).readonly().as_slice()?.to_vec()
            };
        }
        let m = fe.initialized.bind(py).len();
        let (h, d) = (fe.self_hist.bind(py).readonly(), fe.disc_hist.bind(py).readonly());
        if h.shape()[0] != m || h.shape()[2] < 7 || d.shape()[..2] != [m, DISCS] || d.shape()[3] != 4 || fe.opp_hist.bind(py).shape()[..2] != [m, 6] || fe.opp_hist.bind(py).shape()[2] < 2 || fe.opp_hist.bind(py).shape()[3] != 4 {
            return Err(wrong("AllenClocks.new"));
        }
        let (one, all) = (h.shape()[1] * h.shape()[2], d.shape()[2] * 4);
        Ok(Self {
            flags: [copy!(fe.initialized), copy!(fe.prev_self_dash), copy!(fe.prev_self_slash), copy!(fe.opp_hist_valid), copy!(fe.opp_prev_dash), copy!(fe.opp_prev_slash), copy!(fe.opp_armed), copy!(fe.disc_prev_present)],
            nums: [copy!(fe.self_dash_cd), copy!(fe.self_slash_cd), copy!(fe.self_dash_elap), copy!(fe.opp_dash_cd), copy!(fe.opp_slash_cd), copy!(fe.opp_dash_elap), copy!(fe.disc_prev_tag)],
            me0: h.as_slice()?.chunks_exact(one).map(|x| x[..7].try_into().unwrap()).collect(),
            disc0: d.as_slice()?.chunks_exact(all).map(|x| x[..4].try_into().unwrap()).collect(),
            owner0: copy!(fe.disc_prev_owner), stun0: copy!(fix.stun), phase0: copy!(fix.phase), vel0: copy!(fix.vel), tag0: copy!(fix.tag), own0: copy!(fix.own), k, fe, fix,
        })
    }

    /// out (M, ..): the inputs; obs (M, 269) they were made from; on (M,): the rows to put right; at: where my dash clock is, where the enemies' four clocks start, how wide an enemy is;
    /// dt: seconds between two looks; worth: what a parry and a catch leave on the slash clock
    #[allow(clippy::too_many_arguments)]
    fn settle(&self, py: Python, mut out: PyReadwriteArray2<f32>, obs: PyReadonlyArray2<f32>, wh: PyReadonlyArray2<f32>, on: PyReadonlyArray1<bool>, at: (usize, usize, usize), dt: f64, worth: (f64, f64)) -> PyResult<()> {
        let (k, m, wide, width) = (&self.k, self.me0.len(), obs.shape()[1], out.shape()[1]);
        if obs.shape()[0] != m || wide < DISC_AT + DISCS * DISC_W || wh.shape() != [m, 2] || on.len() != m || out.shape()[0] != m || at.0 + 4 > width || at.1 + 4 * at.2 + 4 > width {
            return Err(wrong("AllenClocks.settle"));
        }
        let (out, obs, wh, on) = (out.as_slice_mut()?, obs.as_slice()?, wh.as_slice()?, on.as_slice()?);
        macro_rules! open {
            ($($x:ident $f:expr),*) => {
                $(let mut $x = $f.bind(py).readwrite(); let $x = $x.as_slice_mut()?;)*
            };
        }
        open!(dash_cd self.fe.self_dash_cd, slash_cd self.fe.self_slash_cd, dash_el self.fe.self_dash_elap, slash_el self.fe.self_slash_elap, his_dash_cd self.fe.opp_dash_cd, his_slash_cd self.fe.opp_slash_cd,
              his_dash_el self.fe.opp_dash_elap, his_slash_el self.fe.opp_slash_elap, rammed self.fe.rammed, aimed self.fe.aimed, since self.fix.since);
        let (hist, parried) = (self.fe.opp_hist.bind(py).readonly(), self.fix.parried.bind(py).readonly());
        let (looks, hist, parried) = (hist.shape()[2], hist.as_slice()?, parried.as_slice()?);
        let [known, dash_me, slash_me, valid, dash_his, slash_his, armed_his, was_there] = &self.flags;
        let [cdd_me, cds_me, el_me, cdd_his, cds_his, el_his, tags] = &self.nums;
        let (ticks, pv, bv) = (dt * 60.0, k.p_vel as f32, k.b_vel as f32);
        let every: [usize; 6] = std::array::from_fn(|q| q);
        for r in (0..m).filter(|&r| on[r] && known[r]) {
            let (raw, w, me0) = (&obs[r * wide..(r + 1) * wide], at2(wh, r), &self.me0[r]);
            let me = player(raw[13]);
            // everybody by player id
            let (mut x, mut here, mut seen, mut slot) = ([[0f32; 12]; 6], [false; 6], [false; 6], [0usize; 6]);
            x[me] = MINE.map(|j| raw[j]);
            (here[me], seen[me]) = (true, true);
            for s in 0..5 {
                let e = &raw[ENEMY_AT + s * ENEMY_W..][..ENEMY_W];
                if e[4] > 0.5 {
                    let p = player(e[14]);
                    x[p] = HIS.map(|j| e[j]);
                    (here[p], seen[p], slot[p]) = (true, valid[6 * r + p], s);
                }
            }
            (x[me][0], x[me][1]) = (0.0, 0.0);
            let (pos, v, face) = (x.map(|x| times([x[0], x[1]], w)), x.map(|x| [x[2] * pv, x[3] * pv]), x.map(|x| [x[4], x[5]]));
            let (armed, dash, slash, stun) = (x.map(|x| x[6] > 0.5), x.map(|x| x[7] > 0.5), x.map(|x| x[8] > 0.5), x.map(|x| x[9] > 0.5));
            let flag = |mine: &[bool], his: &[bool]| every.map(|q| if q == me { mine[r] } else { his[6 * r + q] });
            let num = |mine: &[f32], his: &[f32]| every.map(|q| if q == me { mine[r] } else { his[6 * r + q] });
            let (dash0, slash0, elap0, cd0, cdd0) = (flag(dash_me, dash_his), flag(slash_me, slash_his), num(el_me, el_his), num(cds_me, cds_his), num(cdd_me, cdd_his));
            let armed0 = every.map(|q| if q == me { me0[6] > 0.5 } else { armed_his[6 * r + q] });
            let last = |q: usize| &hist[((6 * r + q) * looks + 1) * 4..][..4];
            let v0 = every.map(|q| if q == me { [me0[2] * pv, me0[3] * pv] } else { [last(q)[2] * pv, last(q)[3] * pv] });
            let pos0 = every.map(|q| if q == me { [0.0, 0.0] } else { times([last(q)[0], last(q)[1]], w) });
            let (stun0, told) = (every.map(|q| self.stun0[6 * r + q]), every.map(|q| parried[6 * r + q]));
            let old_enough = every.map(|q| here[q] && seen[q]);

            let near = every.map(|i| every.map(|j| i != j && here[j] && length(less(pos[i], pos[j])) < k.clash_reach as f32));
            let (n, n0) = (v.map(length), v0.map(length));
            let by = |q: usize, who: &dyn Fn(usize) -> bool| (0..6).any(|j| near[q][j] && who(j));
            let swing = every.map(|q| old_enough[q] && slash[q] && armed[q] && armed0[q] && stun[q]); // an empty hand that is armed now has caught a hot disc, and that stuns
            let other = every.map(|q| slash[q] && armed[q] && (stun[q] || !dash0[q])); // whose blade it can have been
            let first = every.map(|q| swing[q] && !stun0[q] && n[q] < k.blade_v as f32 && by(q, &|j| other[j]) && !by(q, &|j| dash[j]));
            let blade = every.map(|q| first[q] || (swing[q] && stun0[q] && n[q] < k.blade_v as f32 && by(q, &|j| first[j]))); // and the other one, who may have been stunned already

            let mut disc = [false; 6];
            let cuts = every.map(|q| slash[q] && armed[q] && here[q]);
            if cuts.contains(&true) && was_there[DISCS * r..][..DISCS].contains(&true) {
                let now: [&[f32]; DISCS] = std::array::from_fn(|j| &raw[DISC_AT + j * DISC_W..][..DISC_W]);
                for d in now {
                    let Some(j) = (0..DISCS).map(|j| DISCS * r + j).find(|&j| d[6] > 0.5 && (d[11] - self.tag0[j]).abs() < 1e-4 && d[8].round_ties_even() as i64 == self.own0[j]) else { continue };
                    let (vd, vd0) = ([d[2] * bv, d[3] * bv], at2(&self.vel0, j));
                    let (nd, nd0) = (length(vd), length(vd0));
                    let fast = if self.phase0[j] == k.back { nd > 1.2 * nd0 && nd > 15.0 } else { nd > k.keeps as f32 * nd0 && nd > (0.94 * k.limit) as f32 };
                    if d[9] <= 0.5 && d[10] <= 0.5 && dot(vd, vd0) < k.turn as f32 * nd * nd0 && fast {
                        let at = times([d[0], d[1]], w);
                        if let Some(q) = nearest(every.map(|q| if cuts[q] { length(less(pos[q], at)) } else { 1e9 }), k.parry_reach as f32) {
                            disc[q] = true;
                        }
                    }
                }
                for j in 0..DISCS {
                    let (i, d0) = (DISCS * r + j, self.disc0[DISCS * r + j]);
                    let o = self.owner0[i].clamp(0, 5) as usize;
                    // only a disc that was just parried stuns who catches it
                    if was_there[i] && self.owner0[i] >= 0 && armed[o] && !armed0[o] && stun[o] && !stun0[o] && !now.iter().any(|d| d[6] > 0.5 && (d[11] - tags[i]).abs() < 1e-4) {
                        let (at, vd0) = (times([d0[0], d0[1]], w), [d0[2] * bv, d0[3] * bv]);
                        let far = every.map(|q| {
                            let to = less(pos0[q], at);
                            if cuts[q] && q != o && dot(to, vd0) > 0.0 { length(to) } else { 1e9 }
                        });
                        if let Some(q) = nearest(far, k.gone_reach as f32) {
                            disc[q] = true;
                        }
                    }
                }
            }
            let shift: V2 = std::array::from_fn(|x| (raw[x] - me0[x]) * w[x] / 2.0);
            // all that the clocks need is taken from before any of them is written
            let now = every.map(|q| if q == me { dash_cd[r] } else { his_dash_cd[6 * r + q] });
            for q in 0..6 {
                let p = 6 * r + q;
                let parry = (blade[q] || disc[q]) && !told[q];
                if parry {
                    since[p] = 0.0; // `_clash` waits for the next swing from here
                }
                let hidden = old_enough[q] && slash[q] && slash0[q] && armed[q] && armed0[q] && !stun[q] && !parry && !told[q] && cd0[q] * k.slash_cd as f32 <= (1.5 * ticks / 60.0 + 1e-4) as f32 && dot(less(v[q], v0[q]), face[q]) > k.jump as f32;
                let water = !stun[q] && elap0[q] >= 0.45 && dot(v[q], v0[q]) < -0.7 * n[q] * n0[q] && n[q] < 4.9 && n0[q] > 8.0;
                let gone = less(pos[q], pos0[q]);
                let came = length([gone[0] + shift[0], gone[1] + shift[1]]);
                let both = old_enough[q] && slash[q] && !slash0[q] && !dash[q] && !dash0[q] && !stun[q] && !stun0[q] && n[q] > 20.0 && came > (k.flash.0 * ticks / 2.0) as f32 && came < (k.flash.1 * ticks / 2.0) as f32
                    && cdd0[q] * k.dash_cd as f32 <= (1.5 * ticks / 60.0) as f32;
                let cut = old_enough[q] && dash0[q] && ((slash[q] && !dash[q]) || (water && !slash[q]));
                let run = dash[q] && !stun[q] && here[q];
                let ram = run && n[q] < k.ram_v as f32 && by(q, &|j| stun[j] && !stun0[j] && !dash0[j] && seen[j]);
                let moves = (n[q] > 0.01) as u8 as f64;
                let into = (k.dash_cd as f32 * (1.0 - now[q])) as f64 + (1.0 - moves) / 60.0; // how long it had run by then; pushed on for a tick already if it moves
                let room = if ram { (k.ram - into).max(0.0) } else if run && !dash0[q] { 0.0 } else { rammed[p] as f64 };
                rammed[p] = room as f32;
                let left = (k.cut + room - if dash[q] { 0.0 } else { (ticks - 1.0) / 60.0 }) / k.dash_cd;

                let aim = if here[q] && x[q][10] > 0.5 { 1.0 + x[q][11] } else { 0.0 };
                let aim0 = std::mem::replace(&mut aimed[p], aim);
                let tap = old_enough[q] && armed[q] && armed0[q] && aim0 > 0.0 && aim < aim0 - 1e-3 && !(dash[q] || dash0[q] || stun[q] || stun0[q] || slash[q] || slash0[q]);

                let col = r * width + if q == me { at.0 } else { at.1 + slot[q] * at.2 };
                let mut put = |new: f64, mine: &mut [f32], his: &mut [f32], c: usize| {
                    *(if q == me { &mut mine[r] } else { &mut his[p] }) = new as f32;
                    out[col + c] = new as f32;
                };
                if both || (cut && now[q] as f64 > left) {
                    put(if both { left - room / k.dash_cd } else { left }, dash_cd, his_dash_cd, 0);
                }
                if parry || hidden || tap {
                    put(if parry { worth.0 } else if hidden { 1.0 } else { worth.1 }, slash_cd, his_slash_cd, 1);
                }
                if ram && into < k.ram {
                    put((k.ram + moves / 60.0) / k.dash_dur, dash_el, his_dash_el, 2);
                }
                if hidden {
                    put(dt / k.slash_dur, slash_el, his_slash_el, 3);
                }
            }
        }
        Ok(())
    }
}
