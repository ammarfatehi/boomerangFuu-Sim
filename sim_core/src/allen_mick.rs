//! D136: Rust copy of the scripted opponents Mick (`allen_bot/mickbot.py`) and Juker (`allen_bot/juker.py`) for the
//! training driver (`allen_bot/mick_pool.py`). Ported from both files as they are at commit cba5073 (mickbot.py) in
//! the tree of cd545ac. The Python code stays the reference: `mick_pool.py` compares SOURCE_SHA256 with the files and
//! falls back to Python when they have changed since, and `allen_bot/test_rust_bots.py` compares the two tick by tick.
//!
//! Only what the training driver runs is here: the default constructor arguments (PARAMS), training mode (`bind_env`).
//! Neither bot draws random numbers (`seed` is stored and never read). Not ported because the defaults never reach it:
//! throwing, the emergency dash, `combo_until`, `meet`, the 'hold'/'away' dodges, zone_slam, the `stats` counters.
//!
//! Rounding is numpy 2's: float32 arrays and scalars stay float32 against Python floats, `float(x)` makes a float64.
//! Two results depend on the machine's numpy build and come in as flags (`mick_pool._rounding`): whether np.interp fuses
//! its multiply-add, and whether a float64 matrix @ vector does. Keep the order of every operation when editing.

use crate::allen_feat::AllenFeat;
use numpy::ndarray::{ArrayView1, ArrayView2, Axis};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// sha256 of mickbot.py + juker.py with LF line ends, as ported (the `shared` parts of mickbot.py, off by default, are not).
const SOURCE_SHA256: [&str; 2] = [
    "a67304d212ed50b3a24d94f0b865dac1493dfa7fc6c816a02876ee68af192f34",
    "4cbfe658a14e22525bfb861f783490d65a6ee8bdbc747da398cac945bcaf10f4",
];

type V2 = [f32; 2];
const RAW: usize = 277;
const SEATS: usize = 6;
const PIDS: usize = 8;

const DT: f64 = 1.0 / 60.0;
const SLASH_CD: f64 = 0.66;
const SLASH_FULL: f64 = 0.47;
const WALL_DASH: f64 = 4.5;
const SLAM_RANGE: f64 = 6.5;
const SLAM_STUN: f64 = 0.42;
const DASH_SPEED: f64 = 33.0;
const NEAR_READY: f64 = 0.06;
const KEEP_OUT: f64 = 6.5;
const DASH_RANGE: f64 = 8.5;
const HOLD_WIN: f64 = 0.25;
const DASH_CUM: [f64; 14] = [0.0, 0.55, 1.08, 1.6, 2.11, 2.59, 3.05, 3.49, 3.9, 4.28, 4.62, 4.92, 5.18, 5.39];
const SLAM_R: f64 = 1.4;
const AIM_COS: f64 = 0.94;
const DASH_LOCK_TICKS: i64 = 35;
const DASH_LOCK: f64 = 0.55;
const SLASH_LOS_R: f64 = 0.1;
const STANDOFF: f64 = 4.0;
const CLASH_CD: f64 = 0.792;
const DASH_CD: f64 = 0.55 + 0.2;
const PLAYER_R: f64 = 0.5;
const DISC_R: f64 = 0.4058;
const LETHAL: f64 = 5.6961;
const B_VEL: f64 = 38.4484;
const P_VEL: f64 = 33.0277;
const CATCH_CD: f64 = 0.1 + 2.0 * DT;
const N_PT: usize = 36;

// MickBot.__init__ defaults (checked against the Python signature by test_rust_bots.py)
const REACH: f64 = 3.6;
const CLOSE_REACH: f64 = 2.6;
const PARRY_T: f64 = 0.13;
const MEET_DASH: f64 = 4.0;
const EDGE: f64 = 3.0;
const EDGE_D: f64 = 8.0;
const ZONE_M: f64 = 2.0;
const EVADE_D: f64 = 4.2;
const EVADE_DASH: f64 = 1.5;
const SWING_REACH: f64 = 0.5;
const BOUND_M: f64 = 1.0;
// Juker
const BAND: f64 = 8.4;
const BAND_W: f64 = 0.6;
const DASH_CD_FULL: f64 = 0.55;
const DASH_T: f64 = 0.2;
const DASH_V: f64 = 33.0;
const WALK_V: f64 = 8.46;
const CONTACT: f64 = 1.0 + 0.12;
const SLASH_HIT: f64 = 1.916 + 0.5 + 0.45;
const ACCEL: f64 = 93.0;
const LUNGE_LOCK: f64 = 0.5;
const DASH_CURVE: [f32; 7] = [1.0, 0.942, 0.8794, 0.7964, 0.6857, 0.5458, 0.3806];

// ---- numpy / Python arithmetic -------------------------------------------------------------------------------------
#[inline]
fn dot(a: V2, b: V2) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}
#[inline]
fn fdot(a: V2, b: V2) -> f64 {
    dot(a, b) as f64
}
#[inline]
fn norm32(v: V2) -> f32 {
    dot(v, v).sqrt()
}
#[inline]
fn norm(v: V2) -> f64 {
    norm32(v) as f64
}
#[inline]
fn add(a: V2, b: V2) -> V2 {
    [a[0] + b[0], a[1] + b[1]]
}
#[inline]
fn sub(a: V2, b: V2) -> V2 {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline]
fn neg(a: V2) -> V2 {
    [-a[0], -a[1]]
}
/// float32 array * Python float
#[inline]
fn mul(a: V2, k: f64) -> V2 {
    let k = k as f32;
    [a[0] * k, a[1] * k]
}
#[inline]
fn mulv(a: V2, b: V2) -> V2 {
    [a[0] * b[0], a[1] * b[1]]
}
#[inline]
fn unit(v: V2) -> V2 {
    let n = norm32(v);
    if n as f64 > 1e-6 {
        [v[0] / n, v[1] / n]
    } else {
        [0.0, 0.0]
    }
}
/// [-y, x]
#[inline]
fn left(v: V2) -> V2 {
    [-v[1], v[0]]
}
/// Python's max(a, b) / min(a, b): the first one wins a tie.
#[inline]
fn pmax(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}
#[inline]
fn pmin(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}
#[inline]
fn min32(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}
#[inline]
fn max32(a: f32, b: f32) -> f32 {
    if b > a { b } else { a }
}
/// int(round(x)) of a Python float
#[inline]
fn pround(x: f64) -> i64 {
    x.round_ties_even() as i64
}
#[inline]
fn clip1(x: f32) -> f32 {
    min32(max32(x, -1.0), 1.0)
}

// ---- map data ------------------------------------------------------------------------------------------------------
struct Walls {
    seg_a: Vec<V2>,
    seg_dir: Vec<V2>,
    seg_len: Vec<f32>,
    seg_n: Vec<V2>,
    seg_aabb: Vec<[f32; 4]>,
    cir_c: Vec<V2>,
    cir_r: Vec<f32>,
}

#[derive(Clone, Copy)]
struct Portal {
    c: V2,
    n: V2,
    ax: V2,
    hw: f64,
    hh: f64,
    x: V2,
}

struct Arena {
    size: V2,
    center: V2,
    diag: f64, // float(np.hypot(*size))
    walls: Walls,
    portals: Vec<Portal>,
}

impl Walls {
    /// ArenaWalls.circle_cast for one ray; None = no hit.
    fn cast(&self, o: V2, d: V2, max_dist: f32, radius: f64) -> Option<f32> {
        let r = radius as f32;
        let grow = (radius + 1e-3) as f32;
        let e = [o[0] + d[0] * max_dist, o[1] + d[1] * max_dist];
        let (x0, x1) = (min32(o[0], e[0]) - grow, max32(o[0], e[0]) + grow);
        let (y0, y1) = (min32(o[1], e[1]) - grow, max32(o[1], e[1]) + grow);
        let r_eps = (radius - 1e-4) as f32;
        let mut best = f32::INFINITY;
        for i in 0..self.seg_a.len() {
            let b = self.seg_aabb[i];
            if !(b[1] >= x0 && b[0] <= x1 && b[3] >= y0 && b[2] <= y1) {
                continue;
            }
            let (a, n) = (self.seg_a[i], self.seg_n[i]);
            let base_sd = (o[0] - a[0]) * n[0] + (o[1] - a[1]) * n[1];
            let base_den = d[0] * n[0] + d[1] * n[1];
            let sign = if base_sd >= 0.0 { 1.0f32 } else { -1.0 };
            let (sd, den) = (base_sd * sign, base_den * sign);
            if !(sd >= r_eps && den < -1e-6f32) {
                continue;
            }
            let t = max32((r - sd) / den, 0.0);
            if !(t <= max_dist) {
                continue;
            }
            let (cx, cy) = (o[0] + d[0] * t, o[1] + d[1] * t);
            let s = self.seg_dir[i];
            let proj = (cx - a[0]) * s[0] + (cy - a[1]) * s[1];
            if proj >= 0.0 && proj <= self.seg_len[i] && t < best {
                best = t;
            }
        }
        let lim = min32(max_dist, best);
        let eps = 1e-4f32;
        for i in 0..self.cir_c.len() {
            let (c, cr) = (self.cir_c[i], self.cir_r[i]);
            if !(c[0] + cr >= x0 && c[0] - cr <= x1 && c[1] + cr >= y0 && c[1] - cr <= y1) {
                continue;
            }
            let rs = r + cr;
            let rs2 = rs * rs;
            let inner = max32(rs - eps, 0.0);
            let (ox, oy) = (o[0] - c[0], o[1] - c[1]);
            let oc2 = ox * ox + oy * oy;
            let b = ox * d[0] + oy * d[1];
            if !(oc2 >= inner * inner && b < 0.0) {
                continue;
            }
            let flush = oc2 <= rs2;
            let disc = b * b - (oc2 - rs2);
            if !(flush || disc >= 0.0) {
                continue;
            }
            let t = if flush { 0.0 } else { -b - max32(disc, 0.0).sqrt() };
            if t >= 0.0 && t <= lim && t < best {
                best = t;
            }
        }
        if best.is_finite() { Some(best) } else { None }
    }
}

// ---- one bot ---------------------------------------------------------------------------------------------------------
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Mick,
    Juker,
}

/// Everything a bot remembers between ticks (MickBot.reset + Juker.reset).
#[derive(Clone)]
struct Mem {
    t: f64,
    my_slash_t: f64,
    my_ready: f64,
    my_dash_t: f64,
    near_armed: bool,
    slam_until: f64,
    slam_pid: i64,
    last_stick: V2,
    prev_slashing: bool,
    prev_dashing: bool,
    prev_armed: bool,
    e_ready: [Option<f64>; PIDS],
    e_slash_t: [Option<f64>; PIDS],
    e_slash_d: [Option<f64>; PIDS],
    e_dash_t: [Option<f64>; PIDS],
    e_prev: [(bool, bool); PIDS],
    recall_toggle: bool,
    strafe_sign: f64,
    strafe_t: f64,
    /// Juker only: the distance it keeps (D225, 'juker:<band>'). Set once a round, BAND unless asked otherwise.
    band: f64,
    why: &'static str,
}

impl Mem {
    fn new() -> Self {
        Self {
            t: 0.0,
            my_slash_t: -9.0,
            my_ready: -9.0,
            my_dash_t: -9.0,
            near_armed: false,
            slam_until: 0.0,
            slam_pid: -1,
            last_stick: [0.0; 2],
            prev_slashing: false,
            prev_dashing: false,
            prev_armed: true,
            e_ready: [None; PIDS],
            e_slash_t: [None; PIDS],
            e_slash_d: [None; PIDS],
            e_dash_t: [None; PIDS],
            e_prev: [(false, false); PIDS],
            recall_toggle: false,
            strafe_sign: 1.0,
            strafe_t: 0.0,
            band: BAND,
            why: "",
        }
    }
    fn dash_t(&self, pid: i64, or: f64) -> f64 {
        self.e_dash_t[pid as usize].unwrap_or(or)
    }
    fn slash_t(&self, pid: i64, or: f64) -> f64 {
        self.e_slash_t[pid as usize].unwrap_or(or)
    }
}

#[derive(Clone, Copy, Default)]
struct Enemy {
    face: V2,
    rel: V2,
    vel: V2,
    d: f64,
    armed: bool,
    slashing: bool,
    dashing: bool,
    stunned: bool,
    sl_left: f64,
    da_left: f64,
    pid: i64,
    vuln: bool,
    locked_blind: bool,
}

/// Juker._enemies
#[derive(Clone, Copy, Default)]
struct JEnemy {
    rel: V2,
    d: f64,
    vel: V2,
    face: V2,
    armed: bool,
    dashing: bool,
    slashing: bool,
    stunned: bool,
    dash_since: f64,
    da_left: f64,
    locked: bool,
    sl_left: f64,
    sl_since: f64,
}

struct Tables {
    rays: [V2; 16],
    pt: [f32; N_PT],
    fma_interp: bool,
    fma_matvec64: bool,
}

/// One tick of one bot: its memory plus everything it can see.
struct Tick<'a> {
    m: &'a mut Mem,
    o: &'a [f32; RAW],
    ar: &'a Arena,
    tb: &'a Tables,
    feat: &'a mut AllenFeat,
    ai: usize,
    pb: ArrayView1<'a, f32>,
    mw: ArrayView2<'a, f32>,
    ghosts: [(V2, V2); 5],
    n_ghosts: usize,
    route: Option<[f32; 5]>,
    t: f64,
}

type Act = [f32; 5];

impl Tick<'_> {
    fn o2(&self, i: usize) -> V2 {
        [self.o[i], self.o[i + 1]]
    }

    /// RAY_DIRS @ d
    fn cos(&self, d: V2) -> [f32; 16] {
        let mut c = [0f32; 16];
        for (x, r) in c.iter_mut().zip(self.tb.rays.iter()) {
            *x = dot(*r, d);
        }
        c
    }

    fn ray(&self, d: V2) -> usize {
        let c = self.cos(d);
        let mut k = 0;
        for i in 1..16 {
            if c[i] > c[k] {
                k = i;
            }
        }
        k
    }

    fn route(&mut self) -> PyResult<[f32; 5]> {
        if let Some(r) = self.route {
            return Ok(r);
        }
        let r = self.feat.biased_row(self.ai, ArrayView1::from(&self.o[..]), self.pb, self.mw)?;
        self.route = Some(r);
        Ok(r)
    }

    fn portal_hit(&self, q: V2, u: V2, r: f64, reach: f64) -> Option<(f64, usize)> {
        let mut best: Option<(f64, usize)> = None;
        for (i, tp) in self.ar.portals.iter().enumerate() {
            let un = fdot(u, tp.n);
            if un < 0.2 {
                continue;
            }
            let e0 = sub(tp.c, mul(tp.n, tp.hh + r));
            let s = fdot(sub(e0, q), tp.n) / un;
            if s < -0.05 || s > reach {
                continue;
            }
            if fdot(sub(add(q, mul(u, s)), e0), tp.ax).abs() > tp.hw + 0.5 * r {
                continue;
            }
            if best.map_or(true, |b| s < b.0) {
                best = Some((pmax(s, 0.0), i));
            }
        }
        best
    }

    fn portal_route(&self, me: V2, q: V2, d: f64) -> Option<V2> {
        let (mut best, mut best_len) = (None, d - 3.0);
        for tp in &self.ar.portals {
            let e0 = sub(tp.c, mul(tp.n, tp.hh + PLAYER_R));
            if fdot(sub(e0, me), tp.n) < 0.0 {
                continue;
            }
            let off = fdot(sub(me, e0), tp.ax);
            let front = sub(e0, mul(tp.n, 1.2));
            let lined = off.abs() < 0.35;
            let total = (norm32(sub(e0, me)) + norm32(sub(q, tp.x))) as f64;
            if total < best_len && (lined || self.clear(me, front, PLAYER_R)) && self.clear(tp.x, q, PLAYER_R) {
                best = Some(if lined { sub(tp.n, mul(tp.ax, off)) } else { unit(sub(front, me)) });
                best_len = total;
            }
        }
        best
    }

    fn clear(&self, a: V2, b: V2, radius: f64) -> bool {
        let (mut a, mut b) = (a, b);
        for (g, x) in &self.ghosts[..self.n_ghosts] {
            if norm(sub(b, *g)) < 1.0 {
                b = a;
                a = *x;
                break;
            }
        }
        let d = sub(b, a);
        let l = norm(d);
        if l < 1e-4 {
            return true;
        }
        let u = [d[0] / l as f32, d[1] / l as f32];
        let reach = pmax(l - PLAYER_R - radius - 0.05, 0.0);
        if reach <= 0.0 {
            return true;
        }
        match self.ar.walls.cast(a, u, reach as f32, radius) {
            None => true,
            Some(t) => t as f64 >= reach - 0.02,
        }
    }

    fn in_zone(&mut self, stick: V2) -> PyResult<V2> {
        let half = mul(self.ar.size, 0.5);
        let (lo, hi) = (mulv(self.o2(271), half), mulv(self.o2(273), half));
        let w = sub(hi, lo);
        let shrunk = self.o[275] > 0.5 || (min32(w[0] / self.ar.size[0], w[1] / self.ar.size[1]) as f64) < 0.97;
        if shrunk {
            let r = self.route()?;
            if r[0] > 0.5 && r[3] > 1e-4f32 && norm([r[1], r[2]]) > 1e-6 {
                return Ok(unit([r[1], r[2]]));
            }
        }
        let pos = mulv(self.o2(0), half);
        let lim = if shrunk { if self.o[275] > 0.5 { ZONE_M } else { 0.6 * ZONE_M } } else { BOUND_M } as f32;
        let mut s = stick;
        let mut hit = false;
        for k in 0..2 {
            let m = min32(lim, 0.3f64 as f32 * w[k]);
            if pos[k] < lo[k] + m {
                s[k] = 1.0;
                hit = true;
            } else if pos[k] > hi[k] - m {
                s[k] = -1.0;
                hit = true;
            }
        }
        Ok(if hit { unit(s) } else { stick })
    }

    fn out_full(&mut self, why: &'static str, stick: V2, throw: bool, dash: bool, slash: bool, d: Option<f64>) -> PyResult<Act> {
        self.m.why = why;
        let (mut stick, intent, mut slash) = (stick, slash, slash);
        if slash && norm(stick) > 1e-6 {
            let tol = match d {
                None => AIM_COS,
                Some(d) => if d <= 2.0 { 0.50 } else if d <= 2.5 { 0.82 } else if d <= 3.0 { 0.906 } else { AIM_COS },
            };
            let since_dash = pround((self.t - self.m.my_dash_t) / DT) + 1;
            if since_dash < DASH_LOCK_TICKS {
                if fdot(self.o2(4), unit(stick)) < tol {
                    slash = false;
                }
            } else if fdot(unit(self.m.last_stick), unit(stick)) < tol {
                slash = false;
            }
        }
        if !intent {
            stick = self.in_zone(stick)?;
        }
        if norm(stick) > 1e-6 {
            self.m.last_stick = stick;
        }
        Ok([clip1(stick[0]), clip1(stick[1]), throw as u8 as f32, dash as u8 as f32, slash as u8 as f32])
    }
    fn walk(&mut self, why: &'static str, stick: V2) -> PyResult<Act> {
        self.out_full(why, stick, false, false, false, None)
    }
    fn dash(&mut self, why: &'static str, stick: V2) -> PyResult<Act> {
        self.out_full(why, stick, false, true, false, None)
    }
    fn slash(&mut self, why: &'static str, stick: V2, d: Option<f64>) -> PyResult<Act> {
        self.out_full(why, stick, false, false, true, d)
    }

    fn route_dir(&mut self, tgt: Option<&Enemy>) -> PyResult<V2> {
        let r = self.route()?;
        if norm([r[1], r[2]]) > 1e-6 {
            return Ok(unit([r[1], r[2]]));
        }
        Ok(tgt.map_or([0.0; 2], |e| unit(e.rel)))
    }

    fn dodge_clears(&self, side: V2, e: &Enemy, their_end: V2) -> bool {
        let k = self.ray(side);
        let nb = [(k + 15) % 16, k, (k + 1) % 16];
        let mn = |c: usize| min32(min32(self.o[c + 2 * nb[0]], self.o[c + 2 * nb[1]]), self.o[c + 2 * nb[2]]) as f64;
        let (wall, haz) = (mn(239) * self.ar.diag, mn(240) * self.ar.diag);
        let travel = pmax(0.0, pmin(6.6, wall - PLAYER_R - 0.05));
        if haz <= travel + 0.3 {
            return false;
        }
        let start = e.rel;
        let span = sub(their_end, start);
        let sl = norm(span);
        let steps = (sl / (DASH_SPEED * DT)).ceil() as i64 + 2;
        for i in 1..=steps {
            let them = if sl > 1e-6 { add(start, mul(span, pmin(1.0, i as f64 * DASH_SPEED * DT / sl))) } else { start };
            let me = mul(side, pmin(travel, (i - 1).max(0) as f64 * DASH_SPEED * DT));
            if norm(sub(them, me)) < 2.0 * PLAYER_R + 0.15 {
                return false;
            }
        }
        true
    }

    fn dash_reaches(&self, e: &Enemy, margin: f64) -> bool {
        let t = self.t;
        let n = pround((t - self.m.dash_t(e.pid, t)) / DT) + 1;
        let rem = DASH_CUM[13] - DASH_CUM[(n as usize).min(13)];
        let u = unit(e.vel);
        let s = min32(max32(dot(neg(e.rel), u), 0.0), rem as f32) as f64;
        norm(add(e.rel, mul(u, s))) < SLAM_R + margin
    }

    fn off_edge(&self, back: V2) -> Option<V2> {
        let diag = self.ar.diag as f32;
        let haz = |k: usize| self.o[240 + 2 * k] * diag;
        let near = |k: usize| min32(min32(haz((k + 15) % 16), haz(k)), haz((k + 1) % 16));
        if near(self.ray(back)) > EDGE as f32 {
            return None;
        }
        let (mut best, mut best_c) = (None, -1.0f64);
        for sgn in [1.0f64, -1.0] {
            let d = unit(sub(mul(left(back), sgn), mul(back, 0.5)));
            let c = near(self.ray(d)) as f64;
            if c > best_c {
                best = Some(d);
                best_c = c;
            }
        }
        if best_c > 1.5 { best } else { None }
    }

    fn safe_dash(&self, d: V2, length: f64, wall_min: f64) -> bool {
        let diag = self.ar.diag as f32;
        let k = self.ray(d);
        self.o[240 + 2 * k] * diag > length as f32 && self.o[239 + 2 * k] * diag > wall_min as f32
    }

    fn repel(&self, want: V2, soft: bool) -> V2 {
        let want = unit(want);
        if norm(want) < 1e-6 {
            return want;
        }
        let diag = self.ar.diag as f32;
        let cos = self.cos(want);
        let (haz_lim, wall_lim) = (1.6f64, if soft { 0.45f64 } else { 0.6 });
        let (mut hm, mut wm) = (99.0f32, 99.0f32);
        let (mut haz, mut wall) = ([0f32; 16], [0f32; 16]);
        for k in 0..16 {
            wall[k] = self.o[239 + 2 * k] * diag;
            haz[k] = self.o[240 + 2 * k] * diag;
            if cos[k] > 0.85f64 as f32 {
                hm = min32(hm, haz[k]);
                wm = min32(wm, wall[k]);
            }
        }
        if hm as f64 > haz_lim && wm as f64 > wall_lim {
            return want;
        }
        // 3.0 * (bool array) is a float64 array in numpy, so the score is one too
        let score = |k: usize| {
            cos[k] as f64 - 3.0 * (haz[k] < haz_lim as f32) as u8 as f64 - 1.0 * (wall[k] < wall_lim as f32) as u8 as f64
        };
        let (mut k, mut s) = (0, score(0));
        for i in 1..16 {
            let x = score(i);
            if x > s {
                k = i;
                s = x;
            }
        }
        if s > -1.0 { self.tb.rays[k] } else { want }
    }

    // ------------------------------------------------------------------------------------------------ MickBot.act
    fn mick(&mut self) -> PyResult<Act> {
        let o = self.o;
        self.m.t += DT;
        self.t = self.m.t;
        let t = self.t;
        let size = self.ar.size;
        let half = mul(size, 0.5);
        let me = add(self.ar.center, mulv(self.o2(0), half));
        let armed = o[6] > 0.5;
        let charging = o[7] > 0.5 || o[8] > 0.0;
        let (dashing, slashing) = (o[9] > 0.5, o[10] > 0.5);
        if slashing && !self.m.prev_slashing {
            self.m.my_slash_t = t;
            self.m.my_ready = t + if self.m.near_armed { CLASH_CD + 2.0 * DT } else { SLASH_CD };
        }
        if self.m.prev_slashing && !slashing && t - self.m.my_slash_t < SLASH_FULL {
            self.m.my_ready = t + CLASH_CD;
        }
        if dashing && !self.m.prev_dashing {
            self.m.my_dash_t = t;
        }
        self.m.prev_slashing = slashing;
        self.m.prev_dashing = dashing;
        if armed && !self.m.prev_armed {
            self.m.my_ready = pmax(self.m.my_ready, t + CATCH_CD);
        }
        self.m.prev_armed = armed;
        let slash_left = pmax(0.0, self.m.my_ready - t);
        let dash_left = pmax(0.0, DASH_CD - (t - self.m.my_dash_t));
        let free = o[11] < 0.5;
        let slash_ok = armed && slash_left <= 0.0 && !slashing && !charging && free;
        let dash_ok = dash_left <= 0.0 && !dashing;

        // enemies
        let mut ens_ = [Enemy::default(); 5];
        let mut n = 0;
        for k in 0..5 {
            let e = &o[15 + 16 * k..31 + 16 * k];
            if e[4] < 0.5 {
                continue;
            }
            let pid = e[15].round_ties_even() as i64;
            if pid < 0 || pid >= PIDS as i64 {
                return Err(PyValueError::new_err(format!("AllenMick: player id {pid} in the observation")));
            }
            let p = pid as usize;
            let (sl, da) = (e[11] > 0.5, e[10] > 0.5);
            let (ps, pd) = self.m.e_prev[p];
            let mut rel = mulv([e[0], e[1]], size);
            if sl && !ps {
                self.m.e_slash_t[p] = Some(t);
                self.m.e_slash_d[p] = Some(norm(rel));
                let near_me = norm(rel) < REACH + 2.5 && armed;
                self.m.e_ready[p] = Some(t + if near_me { CLASH_CD } else { SLASH_CD });
            }
            if ps && !sl && t - self.m.slash_t(pid, -9.0) < SLASH_FULL {
                self.m.e_ready[p] = Some(t + CLASH_CD);
            }
            if da && !pd {
                self.m.e_dash_t[p] = Some(t);
            }
            self.m.e_prev[p] = (sl, da);
            let vel = mul([e[2], e[3]], P_VEL);
            let sl_left = pmax(0.0, self.m.e_ready[p].unwrap_or(-9.0) - t);
            let da_left = pmax(0.0, DASH_CD - (t - self.m.dash_t(pid, -9.0)));
            let e_armed = e[7] > 0.5;
            if da && !self.ar.portals.is_empty() && norm(vel) > 8.0 {
                let n_ = pround((t - self.m.dash_t(pid, t)) / DT) + 1;
                let rem = DASH_CUM[13] - DASH_CUM[(n_ as usize).min(13)];
                let u = unit(vel);
                if let Some((s, i)) = self.portal_hit(add(me, rel), u, PLAYER_R, rem) {
                    let x = self.ar.portals[i].x;
                    let g = sub(x, mul(u, s));
                    self.ghosts[self.n_ghosts] = (g, x);
                    self.n_ghosts += 1;
                    rel = sub(g, me);
                }
            }
            let stunned = e[12] > 0.5;
            ens_[n] = Enemy {
                face: [e[5], e[6]],
                rel,
                vel,
                d: norm(rel),
                armed: e_armed,
                slashing: sl,
                dashing: da,
                stunned,
                sl_left,
                da_left,
                pid,
                vuln: !e_armed || (sl_left > 0.25 && da_left > 0.25) || stunned,
                locked_blind: false,
            };
            n += 1;
        }
        for e in &mut ens_[..n] {
            let locked = t - self.m.dash_t(e.pid, -9.0) < DASH_LOCK;
            e.locked_blind = locked && fdot(e.face, neg(unit(e.rel))) < -0.15;
        }
        self.m.near_armed = ens_[..n].iter().any(|e| e.armed && e.d < REACH + 2.5);

        // incoming discs
        let (mut t_hit, mut t_soon) = (f64::INFINITY, f64::INFINITY);
        let mut hit: Option<(V2, V2, V2)> = None; // hit_dir, hit_p, hit_v
        let mut recall: Option<(V2, V2)> = None;
        for k in 0..12 {
            let b = 95 + 12 * k;
            if o[b + 6] < 0.5 || o[b + 7] > 0.5 {
                continue;
            }
            let p = mulv([o[b], o[b + 1]], size);
            let v = mul([o[b + 2], o[b + 3]], B_VEL);
            if o[b + 10] > 0.5 {
                let id = o[b + 8].round_ties_even() as i64;
                if let Some(own) = ens_[..n].iter().rev().find(|e| e.pid == id).map(|e| e.rel) {
                    let seg = sub(own, p);
                    if norm(v) > 1.0 && fdot(v, seg) > 0.0 {
                        let l = norm(seg);
                        let q = pmax(l, 1e-6) as f32;
                        let u = [seg[0] / q, seg[1] / q];
                        let s = min32(max32(dot(neg(p), u), 0.0), l as f32) as f64;
                        if s > 0.0 && norm(add(p, mul(u, s))) < PLAYER_R + DISC_R + 0.8
                            && recall.map_or(true, |r| norm32(p) < norm32(r.0))
                        {
                            recall = Some((p, u));
                        }
                    }
                }
                continue;
            }
            if norm(v) < LETHAL {
                continue;
            }
            let a = mul(mul([o[b + 4], o[b + 5]], B_VEL), 60.0);
            let ha = mul(a, 0.5);
            let mut traj = [[0f32; 2]; N_PT];
            for (i, q) in traj.iter_mut().enumerate() {
                let (pt, pt2) = (self.tb.pt[i], self.tb.pt[i] * self.tb.pt[i]);
                *q = [p[0] + v[0] * pt + ha[0] * pt2, p[1] + v[1] * pt + ha[1] * pt2];
            }
            if !self.ar.portals.is_empty() {
                let sp = norm(v);
                let u = [v[0] / sp as f32, v[1] / sp as f32];
                if let Some((s, i)) = self.portal_hit(add(me, p), u, DISC_R, sp * self.tb.pt[N_PT - 1] as f64) {
                    let cut = (s / sp) as f32;
                    let shift = sub(self.ar.portals[i].x, add(add(me, p), mul(u, s)));
                    for (i, q) in traj.iter_mut().enumerate() {
                        if self.tb.pt[i] > cut {
                            *q = add(*q, shift);
                        }
                    }
                }
            }
            let lim = (PLAYER_R + DISC_R + 0.45) as f32;
            let (mut first, mut am, mut dm) = (None, 0, f32::INFINITY);
            for (i, q) in traj.iter().enumerate() {
                let d = (q[0] * q[0] + q[1] * q[1]).sqrt();
                if first.is_none() && d < lim {
                    first = Some(i);
                }
                if d < dm {
                    dm = d;
                    am = i;
                }
            }
            if let Some(i) = first {
                let tt = self.tb.pt[i] as f64;
                if tt < t_hit {
                    t_hit = tt;
                    hit = Some((traj[i.saturating_sub(3)], p, v));
                }
            }
            if (dm as f64) < 6.0 {
                t_soon = pmin(t_soon, self.tb.pt[am] as f64);
            }
        }

        // 1. PARRY / DODGE
        let can_press = armed && !charging && free;
        if let Some((hit_dir, hit_p, hit_v)) = hit {
            if t_hit < 0.6 && !slashing && (!armed || slash_left > t_hit - DT) {
                let perp = left(unit(hit_v));
                let side = if fdot(neg(hit_p), perp) >= 0.0 { perp } else { neg(perp) };
                if dash_ok && !dashing && free && t_hit < 0.2 {
                    for sd in [side, neg(side)] {
                        if self.safe_dash(sd, 6.8, WALL_DASH) {
                            return self.dash("1. DISC DASH", sd);
                        }
                    }
                }
                let s = self.repel(side, false);
                return self.walk("1. DISC SIDESTEP", s);
            }
            if t_hit < 0.45 && (slash_ok || (can_press && t_hit <= PARRY_T)) {
                if t_hit <= PARRY_T {
                    return self.slash("1. PARRY / DODGE", unit(hit_dir), None);
                }
                return self.walk("1. PARRY / DODGE", mul(unit(hit_dir), 0.15));
            }
        }

        // 1a. RECALL LINE
        if let Some((p, u)) = recall {
            if slash_ok && can_press && norm(p) < 1.6 {
                return self.slash("1a. RECALL PARRY", unit(p), None);
            }
            let perp = left(u);
            let side = if fdot(neg(p), perp) >= 0.0 { perp } else { neg(perp) };
            return self.walk("1a. RECALL DODGE", side);
        }

        // 0z. DASH INTO THE BOX
        if dash_ok && !dashing && free && !slashing {
            let (lo, hi) = (mulv(self.o2(271), half), mulv(self.o2(273), half));
            let pos = mulv(self.o2(0), half);
            let w = sub(hi, lo);
            let shrunk = o[275] > 0.5 || (min32(w[0] / size[0], w[1] / size[1]) as f64) < 0.97;
            let outside = pos[0] < lo[0] || pos[1] < lo[1] || pos[0] > hi[0] || pos[1] > hi[1];
            if shrunk && outside && ens_[..n].iter().any(|e| e.armed && e.d < 8.0) {
                let diag = self.ar.diag;
                let (mut best, mut best_s) = (None, -1e9f64);
                for k in 0..16 {
                    let dr = self.tb.rays[k];
                    let travel = pmin(DASH_CUM[13], o[239 + 2 * k] as f64 * diag - PLAYER_R - 0.05);
                    if (o[240 + 2 * k] as f64) * diag < travel + 1.0 {
                        continue;
                    }
                    let go = mul(dr, travel);
                    let land = add(pos, go);
                    let (a, b) = (sub(land, lo), sub(hi, land));
                    let inm = min32(min32(a[0], b[0]), min32(a[1], b[1])) as f64;
                    if inm < 0.4 {
                        continue;
                    }
                    let mut sep = f64::INFINITY;
                    for e in &ens_[..n] {
                        sep = pmin(sep, norm(sub(e.rel, go)));
                    }
                    let sc = pmin(inm, 1.5) + 0.3 * pmin(sep, 4.0) + 0.0;
                    if sc > best_s {
                        best = Some(dr);
                        best_s = sc;
                    }
                }
                if let Some(b) = best {
                    return self.dash("0z. DASH INTO THE BOX", b);
                }
            }
        }

        // 1b0. EVADE
        for e in &ens_[..n] {
            let age = t - self.m.slash_t(e.pid, -9.0);
            if e.slashing && !e.dashing && age < 0.24 && e.d < 5.5
                && self.m.e_slash_d[e.pid as usize].unwrap_or(0.0) > EVADE_D
                && self.m.slash_t(e.pid, 0.0) - self.m.dash_t(e.pid, -9.0) > EVADE_DASH
                && fdot(e.face, neg(unit(e.rel))) > 0.5
            {
                let s = self.repel(neg(unit(e.rel)), false);
                return self.walk("1b0. EVADE", s);
            }
        }

        let closing_of = |e: &Enemy| -fdot(e.vel, unit(e.rel));
        let lead = |e: &Enemy| unit(add(e.rel, mul(e.vel, 0.03)));
        // 1b. COUNTER
        if can_press {
            for e in &ens_[..n] {
                if !e.slashing || e.dashing {
                    continue;
                }
                let closing = closing_of(e);
                if closing > 4.0 && e.d - closing * 0.1 < REACH && self.clear(me, add(me, e.rel), SLASH_LOS_R) {
                    return self.slash("1b. COUNTER", lead(e), Some(e.d));
                }
            }
        }

        // 1c0. DASH BEATS OUR SLASH
        if dash_ok && !dashing && free {
            for e in &ens_[..n] {
                if !e.dashing {
                    continue;
                }
                let closing = closing_of(e);
                let t_contact = (e.d - 1.0) / pmax(closing, 1e-3);
                if closing > 8.0 && t_contact < 0.3 {
                    if !self.dash_reaches(e, 0.5) {
                        continue;
                    }
                    let perp = unit(left(e.vel));
                    let away = neg(unit(e.rel));
                    if slash_ok || slash_left < NEAR_READY {
                        continue;
                    }
                    if self.safe_dash(unit(e.rel), 6.8, 0.0) {
                        return self.dash("1c0. DASH THROUGH", unit(e.rel));
                    }
                    let their_end = add(e.rel, mul(unit(e.vel), pmax(0.0, (0.2 - (t - self.m.dash_t(e.pid, t))) * DASH_SPEED)));
                    let (mut best, mut best_sep) = (None, -1.0f64);
                    let (np, aa) = (neg(perp), mul(away, 2.0));
                    for side in [perp, np, unit(add(perp, away)), unit(add(np, away)), unit(add(perp, aa)), unit(add(np, aa))] {
                        let sep = norm(sub(mul(side, 6.6), their_end));
                        if sep > best_sep && self.dodge_clears(side, e, their_end) {
                            best = Some(side);
                            best_sep = sep;
                        }
                    }
                    if let Some(b) = best {
                        return self.dash("1c0. DASH DODGE", b);
                    }
                }
            }
        }

        // 1c1. SWING BACK
        let near_ready = armed && !slashing && !charging && free && slash_left < NEAR_READY;
        for e in &ens_[..n] {
            if !e.dashing || !(slash_ok || near_ready) {
                continue;
            }
            let closing = closing_of(e);
            let live = [(o[273] - o[271]) * 0.5, (o[274] - o[272]) * 0.5];
            if (o[275] > 0.5 || (min32(live[0], live[1]) as f64) < 0.97) && !self.dash_reaches(e, SWING_REACH) {
                continue;
            }
            if closing > 8.0 && self.clear(me, add(me, e.rel), SLASH_LOS_R) {
                let aim = lead(e);
                if e.d - closing * 0.02 < MEET_DASH {
                    return self.slash("1c1. SWING BACK", aim, Some(e.d));
                }
                if e.d < MEET_DASH + 3.0 {
                    return self.walk("1c1. PRE-AIM", aim);
                }
            }
        }

        // 1d. HOLD SLASH
        if armed && !slashing && !charging && free && slash_left < HOLD_WIN {
            for e in &ens_[..n] {
                if !e.dashing && e.d < REACH && self.clear(me, add(me, e.rel), SLASH_LOS_R) {
                    return self.slash("1d. HOLD SLASH", lead(e), Some(e.d));
                }
            }
        }

        // 1c. DASH DODGE (on foot)
        for e in &ens_[..n] {
            if !e.dashing {
                continue;
            }
            let closing = closing_of(e);
            let t_contact = (e.d - 1.0) / pmax(closing, 1e-3);
            if closing > 8.0 && t_contact < 0.3 {
                if !self.dash_reaches(e, 0.5) {
                    continue;
                }
                let mut perp = unit(left(e.vel));
                if fdot(perp, neg(e.rel)) < 0.0 {
                    perp = neg(perp);
                }
                let s = self.repel(perp, false);
                return self.walk("1c. SIDESTEP", s);
            }
        }

        // target
        let key = |e: &Enemy| e.d - if e.vuln { 1.5 } else { 0.0 };
        ens_[..n].sort_by(|a, b| key(a).partial_cmp(&key(b)).unwrap_or(std::cmp::Ordering::Equal));
        let ens = &ens_[..n];
        let tgt = ens.first();
        let keep_parry = t_soon < SLASH_CD;

        // 2s. SLAM FOLLOW-UP
        if self.m.slam_until > t && armed && !slashing && !charging {
            for e in ens {
                if e.pid == self.m.slam_pid && (e.stunned || e.d < CLOSE_REACH) && !e.dashing {
                    let face = if t - self.m.my_dash_t < DASH_LOCK + 2.0 * DT { self.o2(4) } else { unit(e.rel) };
                    return self.slash("2s. SLAM SLASH", face, None);
                }
            }
        }

        // 2. KILL SLASH
        if slash_ok {
            for e in ens {
                let pred = add(e.rel, mul(e.vel, 0.06));
                let dp = norm(pred);
                let cant_escape = e.stunned || e.da_left > 0.2;
                let recovering = e.sl_left > 0.12 && t - self.m.slash_t(e.pid, -9.0) > 0.24;
                let punishable = !e.armed || e.stunned || recovering || e.locked_blind;
                let sure = dp < CLOSE_REACH || (dp < REACH && (cant_escape || punishable));
                if sure && !e.dashing && (!keep_parry || e.d < 2.5) && self.clear(me, add(me, pred), SLASH_LOS_R) {
                    return self.slash("2. KILL SLASH", unit(pred), None);
                }
            }
        }

        // 3. SLAM
        if let Some(e) = tgt {
            if dash_ok && armed && !keep_parry && !charging {
                let t_contact = pmax(e.d - 1.0, 0.0) / DASH_SPEED;
                let their_dash_left = DASH_LOCK - (t - self.m.dash_t(e.pid, -9.0));
                let committed = e.stunned || their_dash_left > t_contact + 0.05;
                if 1.2 <= e.d && e.d < SLAM_RANGE && !e.dashing && committed && slash_left < t_contact + SLAM_STUN - 0.12
                    && self.clear(me, add(me, e.rel), PLAYER_R)
                    && self.safe_dash(unit(e.rel), pmin(6.8, e.d + 1.5), 0.0)
                {
                    self.m.slam_until = t + t_contact + SLAM_STUN;
                    self.m.slam_pid = e.pid;
                    return self.dash("3. SLAM", unit(add(e.rel, mul(e.vel, t_contact))));
                }
            }
        }

        // unarmed
        if !armed {
            let (mut best, mut bd) = (None, 1e9f64);
            let mut disc_out = false;
            for k in 0..12 {
                let b = 95 + 12 * k;
                if o[b + 6] > 0.5 && o[b + 7] > 0.5 {
                    disc_out = true;
                    if o[b + 10] > 0.5 {
                        let p = mulv([o[b], o[b + 1]], size);
                        let dd = norm(p);
                        if dd < bd {
                            best = Some(p);
                            bd = dd;
                        }
                    }
                }
            }
            if let Some(b) = best {
                if tgt.is_none() || bd < 12.0 {
                    let s = self.repel(unit(b), false);
                    return self.walk("unarmed", s);
                }
            }
            self.m.recall_toggle = !self.m.recall_toggle && disc_out;
            let pull = self.m.recall_toggle;
            let s = match tgt {
                Some(e) if e.d < 6.0 => self.repel(neg(unit(e.rel)), false),
                _ => {
                    let d = self.route_dir(tgt)?;
                    self.repel(d, false)
                }
            };
            return self.out_full("unarmed", s, pull, false, false, None);
        }

        // 5. MOVE
        let live_slash = |e: &&Enemy| {
            e.slashing && t - self.m.slash_t(e.pid, -9.0) < 0.24 && e.d < 3.0 && fdot(e.face, neg(unit(e.rel))) > 0.2
        };
        let mut near: Option<&Enemy> = None;
        let mut away = [0f32; 2];
        for e in ens.iter().filter(live_slash) {
            if near.map_or(true, |b| e.d < b.d) {
                near = Some(e);
            }
            away = add(away, neg(unit(e.rel)));
        }
        if let Some(e) = near {
            if slash_ok && self.clear(me, add(me, e.rel), SLASH_LOS_R) {
                return self.slash("5. MEET SWING", unit(e.rel), Some(e.d));
            }
            let s = self.repel(unit(away), false);
            return self.walk("5. DODGE SWING", s);
        }
        if slash_ok && !keep_parry {
            let mut prey: Option<&Enemy> = None;
            for e in ens {
                if e.d < 7.0 && !e.dashing && self.clear(me, add(me, e.rel), PLAYER_R)
                    && (!e.armed || e.stunned || e.locked_blind || (e.sl_left > 0.2 && t - self.m.slash_t(e.pid, -9.0) > 0.22))
                    && prey.map_or(true, |b| e.d < b.d)
                {
                    prey = Some(e);
                }
            }
            if let Some(e) = prey {
                let s = self.repel(unit(add(e.rel, mul(e.vel, 0.1))), false);
                return self.walk("5. PUNISH", s);
            }
        }
        if !slash_ok || keep_parry {
            let mut away = [0f32; 2];
            let mut any = false;
            for e in ens {
                if e.armed && e.d < if e.da_left <= 0.15 { 9.0 } else { REACH + 2.0 } {
                    away = add(away, neg(unit(e.rel)));
                    any = true;
                }
            }
            if any {
                let s = self.repel(unit(away), false);
                return self.walk("5. MOVE", s);
            }
        }
        let r = self.route()?;
        let rd = [r[1], r[2]];
        if r[4] > 0.5 && slash_ok && tgt.map_or(true, |e| e.d > 12.0) && !keep_parry {
            return self.slash("5. MOVE", unit(rd), None);
        }
        let zone_run = o[275] > 0.5 && r[0] > 0.5 && o[13] > 0.5;
        if let Some(e) = tgt {
            if e.d < DASH_RANGE + 1.0 && !zone_run {
                let mut want = unit(add(e.rel, mul(e.vel, 0.1)));
                if !self.clear(me, add(me, e.rel), PLAYER_R) && norm(rd) > 0.0 {
                    want = unit(rd);
                }
                if e.d < EDGE_D {
                    if let Some(side) = self.off_edge(neg(unit(e.rel))) {
                        return self.walk("5. OFF THE EDGE", side);
                    }
                }
                let ready = DASH_LOCK - (t - self.m.dash_t(e.pid, -9.0)) <= 0.05;
                if ready && !e.stunned && e.d < KEEP_OUT && slash_left > 0.15 {
                    let s = self.repel(neg(want), false);
                    return self.walk("5. OUT OF DASH RANGE", s);
                }
                if (!slash_ok || keep_parry) && e.armed && e.d < STANDOFF {
                    let s = self.repel(neg(want), false);
                    return self.walk("5. STANDOFF", s);
                }
                let s = self.repel(want, true);
                return self.walk("5. ENGAGE", s);
            }
            if !self.ar.portals.is_empty() && !zone_run {
                if let Some(via) = self.portal_route(me, add(me, e.rel), e.d) {
                    let s = self.repel(via, true);
                    return self.walk("5. PORTAL", s);
                }
            }
        }
        let d = if norm(rd) > 1e-6 { unit(rd) } else { self.route_dir(tgt)? };
        let s = self.repel(d, true);
        self.walk("5. MOVE", s)
    }

    // -------------------------------------------------------------------------------------------------- Juker.act
    fn set(&mut self, a: Act, stick: V2, dash: bool, keep_throw: bool) -> Act {
        if norm(stick) > 1e-6 {
            self.m.last_stick = stick;
        }
        [clip1(stick[0]), clip1(stick[1]), if keep_throw { a[2] } else { 0.0 }, dash as u8 as f32, 0.0]
    }

    fn juker(&mut self) -> PyResult<Act> {
        let a = self.mick()?;
        let why = self.m.why;
        if why == "1. PARRY / DODGE" {
            return Ok(a);
        }
        let (o, t, size) = (self.o, self.t, self.ar.size);
        let mut ens_ = [JEnemy::default(); 5];
        let mut n = 0;
        for k in 0..5 {
            let e = &o[15 + 16 * k..31 + 16 * k];
            if e[4] < 0.5 {
                continue;
            }
            let pid = e[15].round_ties_even() as i64;
            let rel = mulv([e[0], e[1]], size);
            let dash_since = t - self.m.dash_t(pid, -9.0);
            ens_[n] = JEnemy {
                rel,
                d: norm(rel),
                vel: mul([e[2], e[3]], P_VEL),
                face: [e[5], e[6]],
                armed: e[7] > 0.5,
                dashing: e[10] > 0.5,
                slashing: e[11] > 0.5,
                stunned: e[12] > 0.5,
                dash_since,
                da_left: pmax(0.0, DASH_CD_FULL - dash_since),
                locked: dash_since < DASH_LOCK,
                sl_left: pmax(0.0, self.m.e_ready[pid as usize].unwrap_or(-9.0) - t),
                sl_since: t - self.m.slash_t(pid, -9.0),
            };
            n += 1;
        }
        let ens = &ens_[..n];
        if n == 0 {
            return Ok(a);
        }
        let me = add(self.ar.center, mul(mulv(self.o2(0), size), 0.5));
        let dash_ok = o[9] < 0.5 && o[11] < 0.5 && (t - self.m.my_dash_t) >= DASH_CD_FULL - DT
            && (t - self.m.my_slash_t) >= LUNGE_LOCK - DT;

        // J1. EVADE an incoming dash
        let mut dasher: Option<&JEnemy> = None;
        for e in ens {
            if e.dashing && -fdot(e.vel, unit(e.rel)) > 6.0 && e.d < 10.0 && dasher.map_or(true, |b| e.d < b.d) {
                dasher = Some(e);
            }
        }
        if let Some(e) = dasher {
            if let Some((stick, dash)) = self.evade(e, dash_ok) {
                return Ok(self.set(a, stick, dash, false));
            }
        }
        if why == "unarmed" {
            let fetch = (0..12).any(|k| o[95 + 12 * k + 6] > 0.5 && o[95 + 12 * k + 7] > 0.5 && o[95 + 12 * k + 10] > 0.5);
            let stick = if fetch { None } else { self.juke(me, ens) };
            return Ok(stick.map_or(a, |s| self.set(a, s, false, true)));
        }
        if matches!(why, "2s. SLAM SLASH" | "2. KILL SLASH" | "3. SLAM") {
            return Ok(a);
        }
        if why == "1d. HOLD SLASH" && ens.iter().any(|e| e.d < 2.8) {
            return Ok(a);
        }
        // J2. RETREAT from a live slash
        let mut swinger: Option<&JEnemy> = None;
        for e in ens {
            if e.slashing && e.sl_since < 0.3 && e.d < 4.0 && swinger.map_or(true, |b| e.d < b.d) {
                swinger = Some(e);
            }
        }
        if let Some(e) = swinger {
            if a[4] > 0.5 && e.d < 1.7 {
                return Ok(a);
            }
            let s = self.repel(neg(unit(e.rel)), false);
            return Ok(self.set(a, s, false, false));
        }
        let stick = self.juke(me, ens);
        Ok(stick.map_or(a, |s| self.set(a, s, false, false)))
    }

    fn bounds(&self) -> (V2, V2) {
        let half = mul(self.ar.size, 0.5);
        (add(self.ar.center, mulv(self.o2(271), half)), add(self.ar.center, mulv(self.o2(273), half)))
    }

    fn evade(&mut self, e: &JEnemy, dash_ok: bool) -> Option<(V2, bool)> {
        let n_t = (pround((DASH_T - e.dash_since) / DT) + 1).max(1) as usize;
        let k0 = pround(e.dash_since / DT) + 1;
        let u = unit(e.vel);
        let diag = self.ar.diag as f32;
        let v0 = mul(self.o2(2), P_VEL);
        let mut them = Vec::with_capacity(n_t);
        let mut cum = 0.0f64;
        for i in 0..n_t {
            let frac = (k0 as f32 + i as f32) * DT as f32 / DASH_T as f32;
            cum += DASH_V * 1.04 * self.interp(min32(max32(frac, 0.0), 1.0) as f64);
            let c = cum * DT;
            them.push([e.rel[0] as f64 + u[0] as f64 * c, e.rel[1] as f64 + u[1] as f64 * c]);
        }
        let me = add(self.ar.center, mul(mulv(self.o2(0), self.ar.size), 0.5));
        let (lo, hi) = self.bounds();
        let nrm = left(u);
        let mut dirs = [[0f32; 2]; 22];
        dirs[..16].copy_from_slice(&self.tb.rays);
        let nn = neg(nrm);
        dirs[16..].copy_from_slice(&[nrm, nn, unit(sub(nrm, u)), unit(sub(nn, u)), unit(add(nrm, u)), unit(add(nn, u))]);
        let mut best: Option<(V2, bool)> = None;
        let mut best_s = -1e9f64;
        let mut mine: Vec<V2> = Vec::with_capacity(n_t);
        for is_dash in [false, true] {
            if is_dash && !dash_ok {
                break;
            }
            for d in dirs {
                let k = self.ray(d);
                let mn = |c: usize| {
                    let q = |k: usize| self.o[c + 2 * k] * diag;
                    min32(min32(q((k + 15) % 16), q(k)), q((k + 1) % 16)) as f64
                };
                let (wall, haz) = (mn(239) - 0.55, mn(240));
                mine.clear();
                if is_dash {
                    if haz < 6.0 {
                        continue;
                    }
                    let cap = pmin(pmax(wall, 0.0), 5.2) as f32;
                    for i in 0..n_t {
                        let tr = min32(i as f32 * DASH_V as f32 * DT as f32, cap);
                        mine.push([d[0] * tr, d[1] * tr]);
                    }
                } else {
                    let lim = pmax(0.0, pmin(wall, haz - 0.9));
                    let (mut p, mut v) = ([0f32; 2], v0);
                    for _ in 0..n_t {
                        let mut dv = sub(mul(d, WALK_V), v);
                        let nv = norm(dv);
                        if nv > ACCEL * DT {
                            dv = mul(dv, ACCEL * DT / nv);
                        }
                        v = add(v, dv);
                        p = add(p, mul(v, DT));
                        if fdot(p, d) > lim {
                            p = sub(p, mul(d, fdot(p, d) - lim));
                        }
                        mine.push(p);
                    }
                }
                let (mut dmin, mut dangermin) = (f64::INFINITY, f64::INFINITY);
                let (mut last_d, mut last_front) = (0.0, false);
                for (m, th) in mine.iter().zip(&them) {
                    let rel = [m[0] as f64 - th[0], m[1] as f64 - th[1]];
                    let dist = (rel[0] * rel[0] + rel[1] * rel[1]).sqrt();
                    let along = if self.tb.fma_matvec64 && n_t > 1 {
                        rel[0].mul_add(u[0] as f64, rel[1] * u[1] as f64)
                    } else {
                        rel[0] * u[0] as f64 + rel[1] * u[1] as f64
                    };
                    let front = along > -0.15 * dist;
                    dmin = pmin(dmin, dist);
                    if front && dist < SLASH_HIT {
                        dangermin = pmin(dangermin, dist);
                    }
                    last_d = dist;
                    last_front = front;
                }
                let mut s = 0.0f64;
                if dmin < CONTACT {
                    s -= 100.0 - 20.0 * dmin;
                }
                if !is_dash {
                    if dangermin.is_finite() {
                        s -= 40.0 - 8.0 * dangermin;
                    }
                } else {
                    s -= 12.0;
                    if last_front && last_d < SLASH_HIT + 0.5 {
                        s -= 30.0;
                    }
                    s -= 4.0 * pmax(0.0, 7.0 - last_d);
                }
                let end = add(me, mine[n_t - 1]);
                let m6 = 0.6f64 as f32;
                let out = max32(max32(lo[0] + m6 - end[0], lo[1] + m6 - end[1]), max32(end[0] - hi[0] + m6, end[1] - hi[1] + m6)) as f64;
                if out > 0.0 {
                    s -= 60.0 + 10.0 * out;
                }
                s += pmin(last_d, 6.0);
                if !last_front {
                    s += 3.0;
                }
                if s > best_s {
                    best = Some((d, is_dash));
                    best_s = s;
                }
            }
        }
        best
    }

    /// np.interp(x, np.linspace(0, 1, 7), DASH_CURVE) for x in [0, 1]
    fn interp(&self, x: f64) -> f64 {
        let xp = |i: usize| if i == 6 { 1.0 } else { i as f64 * (1.0 / 6.0) };
        let mut j = 6;
        while j > 0 && xp(j) > x {
            j -= 1;
        }
        if j == 6 || xp(j) == x {
            return DASH_CURVE[j] as f64;
        }
        let (f0, f1) = (DASH_CURVE[j] as f64, DASH_CURVE[j + 1] as f64);
        let slope = (f1 - f0) / (xp(j + 1) - xp(j));
        if self.tb.fma_interp { slope.mul_add(x - xp(j), f0) } else { slope * (x - xp(j)) + f0 }
    }

    fn side_ok(&self, d: V2) -> bool {
        let diag = self.ar.diag as f32;
        let k = self.ray(d);
        self.o[239 + 2 * k] * diag > 2.0 && self.o[240 + 2 * k] * diag > 2.5
    }

    fn juke(&mut self, me: V2, ens: &[JEnemy]) -> Option<V2> {
        let (t, o) = (self.t, self.o);
        // sorted(armed, key=d): stable, so the first two in that order
        let (mut e, mut f): (Option<&JEnemy>, Option<&JEnemy>) = (None, None);
        for x in ens.iter().filter(|x| x.armed || t < 1.5) {
            if e.map_or(true, |b| x.d < b.d) {
                f = e;
                e = Some(x);
            } else if f.map_or(true, |b| x.d < b.d) {
                f = Some(x);
            }
        }
        let e = e?;
        let u = unit(e.rel);
        let perp = left(u);
        let los = self.clear(me, add(me, e.rel), 0.5);
        let (lo_r, hi_r) = self.bounds();
        let margin = min32(min32(min32(me[0] - lo_r[0], me[1] - lo_r[1]), hi_r[0] - me[0]), hi_r[1] - me[1]) as f64;
        let mut inner = [0f32; 2];
        for k in 0..2 {
            inner[k] = min32(max32(me[k], lo_r[k] + 3.0), hi_r[k] - 3.0) - me[k];
        }
        let inner = unit(inner);
        let lim = 1.9f64 as f32;
        let shrinking = o[275] > 0.5 || (o[273] - o[271]) < lim || (o[274] - o[272]) < lim;
        let want = if shrinking { 4.0f64 } else { 1.5 };
        if o[13] > 0.5 || margin < 0.6 {
            return if norm(inner) > 0.0 { Some(inner) } else { None };
        }
        let center_pull = if margin < want { mul(mul(inner, want - margin), 0.6) } else { [0.0; 2] };

        // PUNISH
        let slash_open = e.sl_left > 0.2 && e.sl_since > 0.22;
        let dash_open = e.da_left > 0.25 && !e.dashing;
        let blind = e.locked && fdot(e.face, neg(unit(e.rel))) < -0.15;
        let open = e.stunned || slash_open || (dash_open && blind);
        let my_slash_left = pmax(0.0, self.m.my_ready - t);
        if open && e.d < 7.0 && los && my_slash_left <= pmax(0.0, (e.d - 2.6) / WALK_V) {
            return Some(self.repel(unit(add(e.rel, mul(e.vel, 0.1))), true));
        }
        // MULTI
        if let Some(f) = f {
            if f.d < 12.0 && fdot(unit(f.rel), u) < -0.3 {
                let side = if fdot(perp, f.rel) < 0.0 { perp } else { neg(perp) };
                return Some(self.repel(unit(add(sub(side, mul(u, 0.3)), center_pull)), false));
            }
        }
        if !los && e.d > 4.0 {
            if e.d > self.m.band + BAND_W || e.da_left > 0.3 {
                return None;
            }
            return Some(if e.d < self.m.band - BAND_W { self.repel(unit(add(neg(u), center_pull)), false) } else { center_pull });
        }
        // BAIT
        let (lo, hi) = (self.m.band - BAND_W, self.m.band + BAND_W);
        if t - self.m.strafe_t > 1.2 || !self.side_ok(mul(perp, self.m.strafe_sign)) {
            self.m.strafe_sign = -self.m.strafe_sign;
            self.m.strafe_t = t;
        }
        let side = mul(perp, self.m.strafe_sign);
        let radial = if e.d < lo { -1.0 } else if e.d > hi { 1.0 } else { 0.0 };
        Some(self.repel(unit(add(add(mul(u, radial), mul(side, 0.8)), center_pull)), false))
    }
}

// ---- the Python side ---------------------------------------------------------------------------------------------------
#[derive(Clone)]
struct Seat {
    kind: Kind,
    arena: usize,
    m: Mem,
}

/// A copy of one bot's memory (midstart.py keeps them with its saved moments).
#[pyclass(frozen)]
pub struct AllenMickSeat(Seat);

#[pymethods]
impl AllenMickSeat {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0.kind {
            Kind::Mick => "mick",
            Kind::Juker => "juker",
        }
    }
}

#[pyclass]
pub struct AllenMick {
    arenas: Vec<Arena>,
    seats: Vec<Option<Seat>>,
    n: usize,
    tb: Tables,
}

fn pairs(x: &PyReadonlyArray2<f32>) -> Vec<V2> {
    x.as_array().rows().into_iter().map(|r| [r[0], r[1]]).collect()
}

impl AllenMick {
    fn ix(&self, e: usize, s: usize) -> PyResult<usize> {
        if e >= self.n || s >= SEATS {
            return Err(PyValueError::new_err(format!("AllenMick: no seat ({e}, {s})")));
        }
        Ok(e * SEATS + s)
    }

    fn seat_act(&mut self, i: usize, raw: &[f32], feat: &mut AllenFeat, pb: ArrayView1<f32>, mw: ArrayView2<f32>) -> PyResult<Act> {
        let seat = self.seats[i].as_mut().ok_or_else(|| PyValueError::new_err("AllenMick: act on a seat without a bot"))?;
        let mut o = [0f32; RAW];
        for (x, &r) in o.iter_mut().zip(raw) {
            *x = if r.is_nan() { 0.0 } else { r.clamp(f32::MIN, f32::MAX) }; // np.nan_to_num
        }
        let mut tick = Tick {
            m: &mut seat.m,
            o: &o,
            ar: &self.arenas[seat.arena],
            tb: &self.tb,
            feat: &mut *feat,
            ai: seat.arena,
            pb: pb.reborrow(),
            mw: mw.reborrow(),
            ghosts: [([0.0; 2], [0.0; 2]); 5],
            n_ghosts: 0,
            route: None,
            t: 0.0,
        };
        match seat.kind {
            Kind::Mick => tick.mick(),
            Kind::Juker => tick.juker(),
        }
    }
}

#[pymethods]
impl AllenMick {
    /// ray_dirs = mickbot.RAY_DIRS; the two flags are this machine's numpy rounding (see the file header).
    #[new]
    fn new(n: usize, ray_dirs: PyReadonlyArray2<f32>, fma_interp: bool, fma_matvec64: bool) -> PyResult<Self> {
        let rays: [V2; 16] = pairs(&ray_dirs).try_into().map_err(|_| PyValueError::new_err("AllenMick: need 16 ray directions"))?;
        let mut pt = [0f32; N_PT];
        for (i, p) in pt.iter_mut().enumerate() {
            *p = (i + 1) as f32 * DT as f32;
        }
        Ok(Self { arenas: Vec::new(), seats: vec![None; n * SEATS], n, tb: Tables { rays, pt, fma_interp, fma_matvec64 } })
    }

    #[staticmethod]
    fn source_sha256() -> Vec<&'static str> {
        SOURCE_SHA256.to_vec()
    }

    /// One call per arena, in the env's order. Walls as in physics.ArenaWalls; portals: (c, n, ax, hw, hh, X) as in MickBot.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn add_arena(&mut self, size: (f32, f32), center: (f32, f32), diag: f64, seg_a: PyReadonlyArray2<f32>, seg_dir: PyReadonlyArray2<f32>,
                 seg_len: PyReadonlyArray1<f32>, seg_n: PyReadonlyArray2<f32>, seg_aabb: PyReadonlyArray2<f32>, cir_c: PyReadonlyArray2<f32>,
                 cir_r: PyReadonlyArray1<f32>, portals: Vec<((f32, f32), (f32, f32), (f32, f32), f64, f64, (f32, f32))>) -> PyResult<()> {
        let v = |p: (f32, f32)| [p.0, p.1];
        let w = Walls {
            seg_a: pairs(&seg_a),
            seg_dir: pairs(&seg_dir),
            seg_len: seg_len.as_array().to_vec(),
            seg_n: pairs(&seg_n),
            seg_aabb: seg_aabb.as_array().rows().into_iter().map(|r| [r[0], r[1], r[2], r[3]]).collect(),
            cir_c: pairs(&cir_c),
            cir_r: cir_r.as_array().to_vec(),
        };
        let k = w.seg_a.len();
        if w.seg_dir.len() != k || w.seg_len.len() != k || w.seg_n.len() != k || w.seg_aabb.len() != k || w.cir_c.len() != w.cir_r.len() {
            return Err(PyValueError::new_err("AllenMick.add_arena: wall arrays of different length"));
        }
        self.arenas.push(Arena {
            size: v(size),
            center: v(center),
            diag,
            walls: w,
            portals: portals.into_iter().map(|p| Portal { c: v(p.0), n: v(p.1), ax: v(p.2), hw: p.3, hh: p.4, x: v(p.5) }).collect(),
        });
        Ok(())
    }

    fn new_round(&mut self, e: usize, s: usize, kind: &str, arena: usize) -> PyResult<()> {
        let (name, band) = kind.split_once(':').unwrap_or((kind, ""));
        let band = if band.is_empty() { BAND } else { band.parse().map_err(|_| PyValueError::new_err(format!("AllenMick: no distance in '{kind}'")))? };
        let kind = match name {
            "mick" => Kind::Mick,
            "juker" => Kind::Juker,
            _ => return Err(PyValueError::new_err(format!("AllenMick: no Rust copy of '{kind}'"))),
        };
        if arena >= self.arenas.len() {
            return Err(PyValueError::new_err("AllenMick.new_round: arena index out of range"));
        }
        let i = self.ix(e, s)?;
        self.seats[i] = Some(Seat { kind, arena, m: Mem { band, ..Mem::new() } });
        Ok(())
    }

    fn save(&self, e: usize, s: usize) -> PyResult<AllenMickSeat> {
        self.seats[self.ix(e, s)?].clone().map(AllenMickSeat).ok_or_else(|| PyValueError::new_err("AllenMick.save: empty seat"))
    }

    fn load(&mut self, e: usize, s: usize, m: &AllenMickSeat) -> PyResult<()> {
        let i = self.ix(e, s)?;
        self.seats[i] = Some(m.0.clone());
        Ok(())
    }

    /// The rule that chose Mick's last move ('' before the first tick).
    fn why(&self, e: usize, s: usize) -> PyResult<&'static str> {
        Ok(self.seats[self.ix(e, s)?].as_ref().map_or("", |x| x.m.why))
    }

    /// Part of a bot's memory, for test_rust_bots.py: (t, my_ready, my_dash_t, my_slash_t, slam_until, strafe_t, strafe_sign), last_stick, recall_toggle.
    #[allow(clippy::type_complexity)]
    fn state(&self, e: usize, s: usize) -> PyResult<((f64, f64, f64, f64, f64, f64, f64), (f32, f32), bool)> {
        let m = &self.seats[self.ix(e, s)?].as_ref().ok_or_else(|| PyValueError::new_err("AllenMick.state: empty seat"))?.m;
        Ok(((m.t, m.my_ready, m.my_dash_t, m.my_slash_t, m.slam_until, m.strafe_t, m.strafe_sign), (m.last_stick[0], m.last_stick[1]), m.recall_toggle))
    }

    /// One 60 Hz tick: fill acts[e, s] for every seat with on[e, s]. raw (N, 6, 277), mw (N, W, 2), pb (N, P), acts (N, 6, 5).
    #[allow(clippy::too_many_arguments)]
    fn act_into(&mut self, py: Python<'_>, feat: &Bound<'_, AllenFeat>, raw: PyReadonlyArray3<f32>, on: PyReadonlyArray2<bool>,
                mw: PyReadonlyArray3<f32>, pb: PyReadonlyArray2<f32>, mut acts: PyReadwriteArray3<f32>) -> PyResult<()> {
        let mut feat = feat.try_borrow_mut()?;
        let feat: &mut AllenFeat = &mut feat;
        let (raw, on, mw, pb) = (raw.as_array(), on.as_array(), mw.as_array(), pb.as_array());
        let mut acts = acts.as_array_mut();
        let n = self.n;
        if raw.shape() != [n, SEATS, RAW] || on.shape() != [n, SEATS] || acts.shape() != [n, SEATS, 5] || mw.shape()[0] != n || mw.shape()[2] != 2 || pb.nrows() != n {
            return Err(PyValueError::new_err("AllenMick.act_into: shape mismatch"));
        }
        let raw = raw.to_slice().ok_or_else(|| PyValueError::new_err("AllenMick.act_into: raw must be contiguous"))?;
        py.allow_threads(|| {
            for e in 0..n {
                for s in 0..SEATS {
                    if !on[[e, s]] {
                        continue;
                    }
                    let i = e * SEATS + s;
                    let a = self.seat_act(i, &raw[i * RAW..(i + 1) * RAW], feat, pb.index_axis(Axis(0), e), mw.index_axis(Axis(0), e))?;
                    for (k, v) in a.into_iter().enumerate() {
                        acts[[e, s, k]] = v;
                    }
                }
            }
            Ok(())
        })
    }
}
