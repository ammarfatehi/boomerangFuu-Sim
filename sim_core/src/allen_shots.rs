//! D108: Rust port of `allen_bot/shots.py` (`preview`): how close my disc would get to the enemy, per throw direction and
//! per recall choice, in time slices. Training only: the submission runs the numpy code, and `allen_bot/test_shots.py`
//! holds the two to the same outputs. Walls come from Python as flat arrays (one set per arena).

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const WS: f64 = 1.7556;
const DT: f64 = 0.0166660007;
const DM: f64 = 1.0 - 2.8 * DT;
const CAST_R: f64 = 0.5 / WS;
const REST: f64 = 0.8;
const INTER_SPD: f64 = 15.0 / WS;
const DROP_SPD: f64 = 10.0 / WS;
const FORCE: f64 = 190.0 / WS;
const LIMIT: f64 = 45.0 / WS;
const ACC: f64 = FORCE / 0.6 * DT;
const HOMING_R: f64 = 7.0 / WS;
const DZ: f64 = 0.5 / WS;
const SPAWN: f64 = 0.75 / WS;
const RECALL_RAMP_S: f64 = 4.0;
const P_VEL: f64 = 33.0277;
const B_VEL: f64 = 38.4484;
const ENDS: [usize; 5] = [6, 12, 21, 33, 60];
const N_THROW: usize = 16;
const N_OPT: usize = 18;
const NS: usize = ENDS.len();
pub const PREVIEW_DIM: usize = N_OPT * NS;
const T: usize = 60;
const LEAD: usize = 2;
const NEAR: f64 = 1.5;
const CATCH_R: f64 = 1.0;
const HALF_PI: f64 = std::f64::consts::FRAC_PI_2;
type V2 = [f64; 2];

struct Seg {
    a: V2,
    dir: V2,
    len: f64,
    n: V2,
    inter: bool,
    bb: [f64; 4],
}

struct Cir {
    c: V2,
    r: f64,
    inter: bool,
}

/// Cells of a coarse grid list the walls near them, so a short cast looks at a handful instead of all of them.
struct Arena {
    segs: Vec<Seg>,
    cirs: Vec<Cir>,
    org: V2,
    nx: usize,
    ny: usize,
    cells: Vec<(Vec<u32>, Vec<u32>)>,
}

const CELL: f64 = 2.0;
const REACH: f64 = 1.1; // a tick moves a disc < 0.65, plus the cast radius

struct Hit {
    t: f64,
    n: V2,
    inter: bool,
}

fn hyp(v: V2) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

impl Arena {
    fn try_seg(s: &Seg, o: V2, d: V2, maxd: f64, r: f64, best: &mut Option<Hit>) {
        let base = (o[0] - s.a[0]) * s.n[0] + (o[1] - s.a[1]) * s.n[1];
        let sg = if base >= 0.0 { 1.0 } else { -1.0 };
        let (sd, den) = (base * sg, (d[0] * s.n[0] + d[1] * s.n[1]) * sg);
        if sd < r - 1e-4 || den >= -1e-6 {
            return;
        }
        let t = ((r - sd) / den).max(0.0);
        if t > maxd || best.as_ref().is_some_and(|b| t >= b.t) {
            return;
        }
        let proj = (o[0] + d[0] * t - s.a[0]) * s.dir[0] + (o[1] + d[1] * t - s.a[1]) * s.dir[1];
        if proj >= 0.0 && proj <= s.len {
            *best = Some(Hit { t, n: [s.n[0] * sg, s.n[1] * sg], inter: s.inter });
        }
    }

    fn try_cir(c: &Cir, o: V2, d: V2, maxd: f64, r: f64, best: &mut Option<Hit>) {
        let rs = r + c.r;
        let oc = [o[0] - c.c[0], o[1] - c.c[1]];
        let q = oc[0] * oc[0] + oc[1] * oc[1];
        let b = oc[0] * d[0] + oc[1] * d[1];
        let inner = (rs - 1e-4).max(0.0);
        if q < inner * inner || b >= 0.0 {
            return;
        }
        let t = if q <= rs * rs {
            0.0
        } else {
            let disc = b * b - (q - rs * rs);
            if disc < 0.0 {
                return;
            }
            -b - disc.sqrt()
        };
        if t < 0.0 || t > maxd || best.as_ref().is_some_and(|h| t >= h.t) {
            return;
        }
        let nd = [o[0] + d[0] * t - c.c[0], o[1] + d[1] * t - c.c[1]];
        let l = hyp(nd);
        let n = if l > 1e-6 { [nd[0] / l, nd[1] / l] } else { [-d[0], -d[1]] };
        *best = Some(Hit { t, n, inter: c.inter });
    }

    /// Cast of at most one tick of disc travel.
    fn short(&self, o: V2, d: V2, maxd: f64) -> Option<Hit> {
        let (cx, cy) = ((o[0] - self.org[0]) / CELL, (o[1] - self.org[1]) / CELL);
        if cx < 0.0 || cy < 0.0 || cx >= self.nx as f64 || cy >= self.ny as f64 {
            return None;
        }
        let (s, c) = &self.cells[cy as usize * self.nx + cx as usize];
        let mut best = None;
        for &i in s {
            Self::try_seg(&self.segs[i as usize], o, d, maxd, CAST_R, &mut best);
        }
        for &i in c {
            Self::try_cir(&self.cirs[i as usize], o, d, maxd, CAST_R, &mut best);
        }
        best
    }

    fn sight(&self, o: V2, d: V2, dist: f64) -> bool {
        let e = [o[0] + d[0] * dist, o[1] + d[1] * dist];
        let (lx, hx, ly, hy) = (o[0].min(e[0]) - 0.01, o[0].max(e[0]) + 0.01, o[1].min(e[1]) - 0.01, o[1].max(e[1]) + 0.01);
        let mut best = None;
        for s in &self.segs {
            if s.bb[1] >= lx && s.bb[0] <= hx && s.bb[3] >= ly && s.bb[2] <= hy {
                Self::try_seg(s, o, d, dist, 1e-3, &mut best);
                if best.is_some() {
                    return false;
                }
            }
        }
        for c in &self.cirs {
            Self::try_cir(c, o, d, dist, 1e-3, &mut best);
            if best.is_some() {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Copy, PartialEq)]
enum St {
    Thrown,
    Returning,
    Free,
}

struct Disc {
    p: V2,
    v: V2,
    st: St,
    t: f64,
    ret_t: f64,
    ap: f64,
    dur: f64,
    tdir: V2,
    lim: f64,
    spin: f64,
}

fn drift(v: V2, ticks: usize) -> V2 {
    let s = hyp(v);
    let w = s.min(8.0);
    let t = ticks as f64 * DT;
    let d = w * t.min(0.25) + (s - w) * (1.0 - (-11.0 * t).exp()) / 11.0;
    let k = d / s.max(1e-6);
    [v[0] * k, v[1] * k]
}

fn cap(w: V2, s: f64) -> V2 {
    let k = (s / hyp(w).max(1e-9)).min(1.0);
    [w[0] * k, w[1] * k]
}

/// `closest` of shots.py for one disc: smallest distance to the enemy per slice while the disc can kill.
fn closest(ar: &Arena, d: &Disc, own: &[V2; T], foe: &[V2; T], dash: bool, recall: bool) -> [f64; NS] {
    let mut out = [f64::INFINITY; NS];
    let (mut p, mut v, mut st, mut t, mut rt, mut tdir, mut spin) = (d.p, d.v, d.st, d.t, d.ret_t, d.tdir, d.spin);
    let (mut home, mut fs, mut rch, mut rdir) = (true, 0.0f64, 0.0f64, [0.0f64; 2]);
    let sgn = if d.spin >= 0.0 { 1.0 } else { -1.0 };
    let mut prev = [p[0] - foe[0][0], p[1] - foe[0][1]];
    let mut slice = 0;
    for k in 0..T {
        while k >= ENDS[slice] {
            slice += 1;
        }
        let sp0 = hyp(v);
        let u = [v[0] / sp0.max(1e-9), v[1] / sp0.max(1e-9)];
        let st0 = st;
        if st0 == St::Thrown && home && !(dash && k < 6) {
            let e = [foe[k][0] - p[0], foe[k][1] - p[1]];
            let ed = hyp(e);
            let eu = [e[0] / ed.max(1e-9), e[1] / ed.max(1e-9)];
            if ed < HOMING_R * (1.0 + d.ap) && eu[0] * u[0] + eu[1] * u[1] > 0.75 && ar.sight(p, eu, ed) {
                let a = ACC * (1.25 + 3.0 * d.ap);
                v = cap([v[0] + eu[0] * a, v[1] + eu[1] * a], sp0);
            }
        }
        let o = [own[k][0] - p[0], own[k][1] - p[1]];
        let ol = (o[0] * o[0] + o[1] * o[1] + DZ * DZ).sqrt();
        let ou = [o[0] / ol, o[1] / ol];
        if st0 == St::Returning {
            let f = if rt < d.dur { 1.0 - (HALF_PI * rt / d.dur).cos() } else { 1.0 };
            v = [v[0] + ou[0] * ACC * f, v[1] + ou[1] * ACC * f];
            rt += DT;
            rdir = ou;
        }
        if st0 == St::Free {
            fs *= 1.0 - (DT * 20.0).clamp(0.0, 1.0);
            v = [v[0] + u[0] * fs / 0.6 * DT, v[1] + u[1] * fs / 0.6 * DT];
        }
        if spin != 0.0 {
            let (s_t, sw) = ((k + 1) as f64 * DT, d.dur * 1.2);
            let side = if s_t <= sw { [tdir[1] * sgn, -tdir[0] * sgn] } else { [-rdir[1] * sgn, rdir[0] * sgn] };
            let ramp = if s_t < sw { 1.0 + (s_t / sw - 1.0).powi(3) } else { 1.0 };
            let a = ACC * spin.abs() / 90.0 * ramp;
            v = cap([v[0] + side[0] * a, v[1] + side[1] * a], hyp(v));
        }
        if recall {
            if rch < 1.4 {
                rch += DT / RECALL_RAMP_S;
            }
            let a = ACC * (1.0 - (rch - 1.0).powi(4) - 0.2).clamp(0.0, 1.0);
            v = [v[0] + ou[0] * a, v[1] + ou[1] * a];
        }
        if st0 == St::Thrown {
            if t < d.dur {
                t += DT;
                let a = ACC * (1.0 + d.ap) * (HALF_PI * t / d.dur).cos().clamp(0.0, 1.0);
                v = [v[0] + tdir[0] * a, v[1] + tdir[1] * a];
            } else {
                st = St::Returning;
            }
        }
        if st0 == St::Free {
            fs *= 1.0 - (DT * 20.0).clamp(0.0, 1.0);
            v = [v[0] + u[0] * fs / 0.6 * DT, v[1] + u[1] * fs / 0.6 * DT];
        }
        v = cap([v[0] * DM, v[1] * DM], d.lim);
        let sp = hyp(v);
        let u = [v[0] / sp.max(1e-9), v[1] / sp.max(1e-9)];
        let hit = ar.short(p, u, sp * DT);
        let step = hit.as_ref().map_or(sp * DT, |h| (h.t - 1e-3).max(0.0) * DT);
        p = [p[0] + u[0] * step, p[1] + u[1] * step];
        if let Some(h) = hit {
            let q = if h.inter && sp > INTER_SPD { 0.8 } else { 1.0 };
            let w = [v[0] * q, v[1] * q];
            let dn = 2.0 * (w[0] * h.n[0] + w[1] * h.n[1]);
            v = [(w[0] - dn * h.n[0]) * REST, (w[1] - dn * h.n[1]) * REST];
            home = false;
            spin = 0.0;
            let l = hyp(v);
            if st == St::Thrown {
                if t > 0.1 * d.dur {
                    t -= 0.01;
                }
                tdir = [v[0] / l.max(1e-9), v[1] / l.max(1e-9)];
            } else if st == St::Returning && ou[0] * u[0] + ou[1] * u[1] > 0.01 {
                st = St::Free;
                fs = l * REST;
            }
        }
        let c = [p[0] - own[k][0], p[1] - own[k][1]];
        if st != St::Thrown && c[0] * c[0] + c[1] * c[1] < CATCH_R * CATCH_R {
            break; // caught
        }
        let rel = [p[0] - foe[k][0], p[1] - foe[k][1]];
        if hyp(v) > DROP_SPD {
            let s = [rel[0] - prev[0], rel[1] - prev[1]];
            let a = (-(prev[0] * s[0] + prev[1] * s[1]) / (s[0] * s[0] + s[1] * s[1]).max(1e-9)).clamp(0.0, 1.0);
            let m = hyp([prev[0] + a * s[0], prev[1] + a * s[1]]);
            if m < out[slice] {
                out[slice] = m;
            }
        }
        prev = rel;
    }
    out
}

#[pyclass]
pub struct AllenShots {
    arenas: Vec<Arena>,
}

#[pymethods]
impl AllenShots {
    #[new]
    fn new() -> Self {
        Self { arenas: Vec::new() }
    }

    /// segs: (S, 6) ax, ay, dir x, dir y, length, interactive. cirs: (C, 4) cx, cy, r, interactive. bounds: x0, x1, y0, y1.
    fn add_arena(&mut self, segs: PyReadonlyArray2<f64>, cirs: PyReadonlyArray2<f64>, bounds: [f64; 4]) {
        let segs: Vec<Seg> = segs.as_array().rows().into_iter().map(|s| {
            let (bx, by) = (s[0] + s[2] * s[4], s[1] + s[3] * s[4]);
            Seg { a: [s[0], s[1]], dir: [s[2], s[3]], len: s[4], n: [-s[3], s[2]], inter: s[5] > 0.5,
                  bb: [s[0].min(bx), s[0].max(bx), s[1].min(by), s[1].max(by)] }
        }).collect();
        let cirs: Vec<Cir> = cirs.as_array().rows().into_iter().map(|c| Cir { c: [c[0], c[1]], r: c[2], inter: c[3] > 0.5 }).collect();
        let org = [bounds[0] - 4.0, bounds[2] - 4.0];
        let nx = ((bounds[1] + 4.0 - org[0]) / CELL).ceil() as usize;
        let ny = ((bounds[3] + 4.0 - org[1]) / CELL).ceil() as usize;
        let mut cells = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                let (lx, ly) = (org[0] + ix as f64 * CELL - REACH, org[1] + iy as f64 * CELL - REACH);
                let (hx, hy) = (lx + CELL + 2.0 * REACH, ly + CELL + 2.0 * REACH);
                let s = (0..segs.len()).filter(|&i| {
                    let b = &segs[i].bb;
                    b[1] >= lx && b[0] <= hx && b[3] >= ly && b[2] <= hy
                }).map(|i| i as u32).collect();
                let c = (0..cirs.len()).filter(|&i| {
                    let c = &cirs[i];
                    c.c[0] + c.r >= lx && c.c[0] - c.r <= hx && c.c[1] + c.r >= ly && c.c[1] - c.r <= hy
                }).map(|i| i as u32).collect();
                cells.push((s, c));
            }
        }
        self.arenas.push(Arena { segs, cirs, org, nx, ny, cells });
    }

    /// raw (M, 269) obs, wh and center (M, 2), arena index (M,) -> (M, PREVIEW_DIM) closeness in 0..1.
    #[pyo3(signature = (raw, wh, center, aid, aim=None))]
    fn preview<'py>(&self, py: Python<'py>, raw: PyReadonlyArray2<'py, f32>, wh: PyReadonlyArray2<'py, f64>,
                    center: PyReadonlyArray2<'py, f64>, aid: PyReadonlyArray1<'py, i64>,
                    aim: Option<PyReadonlyArray2<'py, f64>>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let aim = aim.as_ref().map(|a| a.as_array());
        let (raw, wh, ce, aid) = (raw.as_array(), wh.as_array(), center.as_array(), aid.as_array());
        let m = raw.nrows();
        if raw.ncols() < 233 || wh.dim() != (m, 2) || ce.dim() != (m, 2) || aid.len() != m || aim.is_some_and(|a| a.dim() != (m, 2)) {
            return Err(PyValueError::new_err("AllenShots.preview: shape mismatch"));
        }
        if aid.iter().any(|&a| a < 0 || a as usize >= self.arenas.len()) {
            return Err(PyValueError::new_err("AllenShots.preview: arena index out of range"));
        }
        let mut out = vec![0f32; m * PREVIEW_DIM];
        for row in 0..m {
            let g = |i: usize| raw[[row, i]] as f64;
            if g(18) <= 0.5 {
                continue;
            }
            let ar = &self.arenas[aid[row] as usize];
            let w = [wh[[row, 0]], wh[[row, 1]]];
            let me = [ce[[row, 0]] + g(0) * w[0] / 2.0, ce[[row, 1]] + g(1) * w[1] / 2.0];
            let mv = [g(2) * P_VEL, g(3) * P_VEL];
            let en = [me[0] + g(14) * w[0], me[1] + g(15) * w[1]];
            let ev = [g(16) * P_VEL, g(17) * P_VEL];
            let dash = g(24) > 0.5;
            let path = |o: V2, v: V2, off: usize| -> [V2; T] {
                std::array::from_fn(|k| {
                    let d = drift(v, k + 1 + off);
                    [o[0] + d[0], o[1] + d[1]]
                })
            };
            let mut put = |opt: usize, c: [f64; NS]| {
                for (j, x) in c.iter().enumerate() {
                    out[row * PREVIEW_DIM + opt * NS + j] = (-x / NEAR).exp() as f32;
                }
            };
            if g(6) > 0.5 {
                let (own, foe) = (path(me, mv, LEAD), path(en, ev, LEAD));
                let (f, ch) = ([g(4), g(5)], g(8));
                let c = (ch + LEAD as f64 * DT).clamp(0.1, 1.0);
                let ap = 1.0 - (HALF_PI * (c - 0.1) / 0.9).cos();
                let d0 = drift(mv, LEAD);
                let from = match &aim {
                    Some(a) => Some([a[[row, 0]], a[[row, 1]]]).filter(|a| a[0].abs() + a[1].abs() > 1e-6),
                    None => (ch > 0.05).then_some(f),
                };
                for i in 0..N_THROW {
                    let a = i as f64 * (2.0 * std::f64::consts::PI / N_THROW as f64);
                    let d = [a.cos(), a.sin()];
                    let spin = if let Some(q) = from {
                        let s = (d[0] * q[0] + d[1] * q[1]).clamp(-1.0, 1.0).acos().to_degrees();
                        (if d[0] * q[1] - d[1] * q[0] < 0.0 { -s } else { s }).clamp(-90.0, 90.0)
                    } else {
                        0.0
                    };
                    let k = ACC * 9.0 * (1.0 + ap);
                    let disc = Disc { p: [me[0] + d0[0] + f[0] * SPAWN, me[1] + d0[1] + f[1] * SPAWN],
                                      v: [d[0] * k + mv[0], d[1] * k + mv[1]], st: St::Thrown, t: 0.0, ret_t: 0.0, ap,
                                      dur: 0.45 - 0.15 * ap, tdir: d, lim: LIMIT * (1.0 + 0.5 * ap) * (1.0 + 0.5 * ap), spin };
                    put(i, closest(ar, &disc, &own, &foe, dash, false));
                }
            }
            if let Some(s) = (0..12).map(|s| 89 + s * 12).find(|&s| g(s + 6) > 0.5 && g(s + 7) > 0.5) {
                let (own, foe) = (path(me, mv, 0), path(en, ev, 0));
                let v = [g(s + 2) * B_VEL, g(s + 3) * B_VEL];
                let l = hyp(v).max(1e-9);
                let st = if g(s + 9) > 0.5 { St::Returning } else if g(s + 10) > 0.5 { St::Free } else { St::Thrown };
                let disc = Disc { p: [me[0] + g(s) * w[0], me[1] + g(s + 1) * w[1]], v, st, t: 0.2, ret_t: 0.2, ap: 0.0, dur: 0.45,
                                  tdir: [v[0] / l, v[1] / l], lim: LIMIT * 1.5, spin: 0.0 };
                for r in 0..2 {
                    put(N_THROW + r, closest(ar, &disc, &own, &foe, dash, r == 1));
                }
            }
        }
        PyArray1::from_vec(py, out).reshape([m, PREVIEW_DIM])
    }
}
