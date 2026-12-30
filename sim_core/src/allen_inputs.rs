//! Rust port of what the net sees of a decision: `allen_bot/features.py` (`FeatureExtractor.transform`), `inputfix.py` (`ObsFix`), `dashpath.py`
//! (`Dashes`), `recall.py` (`RecallTracker`) and `physics.py` (`rollout_discs`, `rollout_dash`). Training only: the match bot keeps the numpy
//! code, `allen_bot/test_fastinputs.py` holds the two to the same bits, the sign of a zero included.
//!
//! The state stays in the numpy arrays of those Python objects (`Arr`): whoever saves, restores or resets them there does it for both.
//! Rounding is numpy's: float32 throughout, float64 exactly where numpy goes there; a sum starts at +0.0; no fused multiply-adds.

use crate::allen_path::*;
use numpy::ndarray::Array2;
use numpy::{Element, IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub(crate) const N_E: usize = 5;
pub(crate) const N_D: usize = 12;
pub(crate) const E_OFF: usize = 14;
pub(crate) const E_W: usize = 15;
pub(crate) const D_OFF: usize = 89;
pub(crate) const D_W: usize = 12;
pub(crate) const RAY: usize = 233;
pub(crate) const WORLD: usize = 265;
pub(crate) const OBS: usize = 269;
pub(crate) const P_VEL: f32 = 33.0277;
pub(crate) const B_VEL: f32 = 38.4484;
pub(crate) const LETHAL: f32 = 5.6961;
const SELF_W: usize = 13;
const OPP_AT: usize = 106;
const OPP_W: usize = 44;
const DISC_AT: usize = OPP_AT + N_E * OPP_W;
const DISC_W: usize = 37;
const FEATS: usize = DISC_AT + N_D * DISC_W;
const TAIL: usize = 17;
const SIDE: usize = 11;
const REC_W: usize = 39;
const H: usize = 30; // ticks a disc is followed
const DASH_TICKS: usize = 13;
const UNKNOWN: f32 = 90.0;
const LIMIT: f32 = BASE_LIMIT;

// ---- numpy's own small things

/// np.maximum, np.minimum, np.clip: of two equal ones the second (so the bound decides the sign of a zero)
#[inline]
pub(crate) fn mx(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}
#[inline]
pub(crate) fn mn(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}
#[inline]
pub(crate) fn clamp(x: f32, a: f32, b: f32) -> f32 {
    mn(mx(x, a), b)
}
/// (a * b).sum(-1): starts at +0.0
#[inline]
pub(crate) fn dot0(a: V2, b: V2) -> f32 {
    0.0 + (a[0] * b[0] + a[1] * b[1])
}
#[inline]
pub(crate) fn hyp(a: V2) -> f32 {
    unsafe { hypotf(a[0], a[1]) }
}
#[inline]
pub(crate) fn yes(x: bool) -> f32 {
    x as u8 as f32
}
#[inline]
pub(crate) fn xy(x: &[f32], i: usize) -> V2 {
    [x[i], x[i + 1]]
}
/// np.clip(np.rint(x).astype(int), 0, 5)
#[inline]
pub(crate) fn pid(x: f32) -> usize {
    (x.round_ties_even() as i64).clamp(0, 5) as usize
}
#[inline]
fn scale(a: V2, b: V2) -> V2 {
    [a[0] * b[0], a[1] * b[1]]
}

extern "C" {
    fn acosf(x: f32) -> f32;
}

/// An array of a Python object, one row per seat (or match), used in place.
pub(crate) struct Arr<T> {
    _keep: PyObject,
    p: *mut T,
    n: usize,
    w: usize,
}
unsafe impl<T> Send for Arr<T> {}
unsafe impl<T> Sync for Arr<T> {}

impl<T: Element> Arr<T> {
    pub(crate) fn new(d: &Bound<'_, PyDict>, name: &str, n: usize, w: usize) -> PyResult<Self> {
        let x = d.get_item(name)?.ok_or_else(|| PyValueError::new_err(format!("no array {name}")))?;
        let a = x.downcast::<PyArrayDyn<T>>().map_err(|_| PyValueError::new_err(format!("{name}: not an array of the expected type")))?;
        if !a.is_c_contiguous() || a.len() != n * w || a.shape()[0] != n {
            return Err(PyValueError::new_err(format!("{name}: shape {:?}, expected {n} rows of {w}", a.shape())));
        }
        Ok(Self { p: a.data(), n, w, _keep: x.clone().unbind() })
    }
    /// Row i. The rows are only touched here, one call at a time (the GIL is held).
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(crate) fn r(&self, i: usize) -> &mut [T] {
        assert!(i < self.n);
        unsafe { std::slice::from_raw_parts_mut(self.p.add(i * self.w), self.w) }
    }
}
impl Arr<f32> {
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(crate) fn v(&self, i: usize) -> &mut [V2] {
        assert!(i < self.n);
        unsafe { std::slice::from_raw_parts_mut(self.p.add(i * self.w) as *mut V2, self.w / 2) }
    }
}

#[macro_export]
macro_rules! allen_state {
    ($name:ident { $($f:ident: $t:ty, $w:expr;)* }) => {
        pub(crate) struct $name { $(pub(crate) $f: $crate::allen_inputs::Arr<$t>,)* }
        impl $name {
            pub(crate) fn new(d: &pyo3::Bound<'_, pyo3::types::PyDict>, n: usize) -> pyo3::PyResult<Self> {
                Ok(Self { $($f: $crate::allen_inputs::Arr::new(d, stringify!($f), n, $w)?,)* })
            }
        }
    };
}

allen_state!(Fix {
    tag: f32, 12; own: i64, 12; loose: bool, 12; phase: i8, 12; age: f32, 12; top: f32, 12; vel: f32, 24; hit: f32, 12; aim: f32, 12; was_dropped: bool, 12;
    stun: bool, 6; stun_left: f32, 6; was_dash: bool, 6; was_armed: bool, 6; recall: f32, 6; pull: f32, 6; pull_ok: bool, 6; parried: bool, 6; since: f32, 6; strict: bool, 1;
});
allen_state!(DashSt {
    timer: f32, 6; push: f32, 6; push_t: f32, 6; push_dur: f32, 6; push_dir: f32, 12; vel: f32, 12; stun_n: f32, 6; dash: bool, 6; seen: bool, 6; pos: f32, 12;
    path: f32, 6 * (PATH + 1) * 2;
});
allen_state!(Rec {
    t_held: f32, 1; t_rec: f32, 1; dead: bool, 1; was: bool, 2; aimed: bool, 1; opp_t: f32, 6; no: bool, 6; opp_v: f32, 12;
});
allen_state!(Fe {
    initialized: bool, 1; self_hist: f32, 4 * SELF_W; self_dash_cd: f32, 1; self_slash_cd: f32, 1; self_dash_elap: f32, 1; self_slash_elap: f32, 1;
    self_unarmed_t: f32, 1; round_t: f32, 1; prev_zone_r: f32, 1; prev_self_dash: bool, 1; prev_self_slash: bool, 1;
    opp_hist: f32, 6 * 16; opp_hist_valid: bool, 6; opp_dash_cd: f32, 6; opp_slash_cd: f32, 6; opp_dash_elap: f32, 6; opp_slash_elap: f32, 6;
    opp_prev_dash: bool, 6; opp_prev_slash: bool, 6; opp_armed: bool, 6;
    disc_prev_present: bool, 12; disc_prev_tag: f32, 12; disc_prev_owner: i32, 12; disc_hist: f32, 12 * 16;
    self_oob_t: f32, 1; self_oob_dur: f32, 1; opp_oob_t: f32, 6; opp_oob_dur: f32, 6;
});

// ---- recall.py

/// RecallTracker.update for one seat; fix: pull and pull_ok of ObsFix.
fn recall_row(s: &Rec, i: usize, raw: &[f32], held: bool, wh: V2, live: bool, dt: f64, fix: Option<(&[f32], &[bool])>, out: &mut [f32]) {
    let held = held && live;
    let d = |k: usize| &raw[D_OFF + k * D_W..D_OFF + (k + 1) * D_W];
    let (mut here, mut mine, mut owner) = ([false; N_D], [false; N_D], [-1i64; N_D]);
    let mut out_mine = false;
    for k in 0..N_D {
        let d = d(k);
        here[k] = d[6] > 0.5;
        mine[k] = d[7] > 0.5;
        if here[k] {
            owner[k] = d[8].round_ties_even() as i64;
        }
        out_mine |= here[k] && mine[k];
    }
    let (hand, fall) = (raw[6] > 0.5, raw[12] > 0.5);
    let busy = raw[9] > 0.5 || raw[10] > 0.5;
    let now = [raw[9] > 0.5, raw[11] > 0.5];
    let was = s.was.r(i);
    let stop = (now[0] && !was[0]) || (now[1] && !was[1]);
    was.copy_from_slice(&now);
    let (t_rec, t_held) = (&mut s.t_rec.r(i)[0], &mut s.t_held.r(i)[0]);
    let dead = held && (s.dead.r(i)[0] || stop || (hand && *t_rec > 0.0) || (!hand && s.aimed.r(i)[0]));
    s.dead.r(i)[0] = dead;
    let rec = held && !dead && !hand && !fall && out_mine && (!busy || *t_rec > 0.0);
    s.aimed.r(i)[0] = held && !dead && hand;
    *t_held = if held { *t_held + dt as f32 } else { 0.0 };
    *t_rec = if rec { (*t_rec as f64 + if busy { 0.0 } else { dt }) as f32 } else { 0.0 };
    let l = yes(live);
    for (o, x) in out.iter_mut().zip([yes(held), mn(*t_held, 1.0), pull(*t_rec), yes(rec), yes(dead)]) {
        *o = x * l;
    }
    let keep = (1.0 - 11.0 / 60.0f64).powi((dt * 60.0).round_ties_even() as i32) as f32;
    let (opp_t, opp_v, no) = (s.opp_t.r(i), s.opp_v.v(i), s.no.r(i));
    let (mut new_t, mut new_v) = ([0f32; 6], [[0f32; 2]; 6]);
    let (mut opos, mut orec, mut ook) = ([[0f32; 2]; 7], [false; 7], [false; 7]);
    let old_no: [bool; 6] = (&*no).try_into().unwrap();
    if fix.is_some() {
        no.fill(false);
    }
    for k in 0..N_E {
        let e = &raw[E_OFF + k * E_W..E_OFF + (k + 1) * E_W];
        let ok = e[4] > 0.5 && live;
        let q = pid(e[14]);
        let has_out = owner.iter().any(|o| *o == q as i64);
        let v = [e[2] * P_VEL, e[3] * P_VEL];
        let mut still = norm(sub(v, mul(opp_v[q], keep))) < 0.2;
        if e[11] > 0.5 {
            still = opp_t[q] > 0.0;
        }
        let mut r = ok && has_out && still && e[7] < 0.5 && e[10] < 0.5 && e[12] < 0.5 && e[13] < 0.5;
        let mut t = if r { opp_t[q] + dt as f32 } else { 0.0 };
        if let Some((pulls, pull_ok)) = fix {
            let (can, p) = (pull_ok[q] && ok && has_out, pulls[q]);
            let sure = can && p > 0.03;
            let not = r && (old_no[q] || (can && p < (0.5 * 0.03f64) as f32 && t > 0.36));
            r = (r && !not) || sure;
            t = if sure { mx(4.0 * (1.0 - unsafe { powf(clamp(0.8 - p, 0.0, 1.0), 0.25) }), dt as f32) } else if r { t } else { 0.0 };
            if ok {
                no[q] = not && !sure; // an empty slot has id 0 too: it wiped the note about player 0
            }
        }
        if ok {
            new_t[q] = t;
            new_v[q] = v;
            opos[q] = [e[0], e[1]];
            orec[q] = r;
            ook[q] = true;
        }
        out[5 + 2 * k] = yes(r);
        out[6 + 2 * k] = mn(t, 1.0);
    }
    opp_t.copy_from_slice(&new_t);
    opp_v.copy_from_slice(&new_v);
    for k in 0..N_D {
        let d = d(k);
        let o = if (0..6).contains(&owner[k]) { owner[k] as usize } else { 6 };
        let to = scale(sub(if mine[k] { [0.0, 0.0] } else { opos[o] }, [d[0], d[1]]), wh);
        let to = div(to, mx(norm(to), 1e-5));
        let known = here[k] && (mine[k] || ook[o]) && live;
        let acc = clamp(dot0([d[4], d[5]], to) * B_VEL / 2.0, -2.0, 2.0) * yes(known);
        out[15 + 2 * k] = yes(if mine[k] { rec } else { orec[o] } && known);
        out[16 + 2 * k] = acc;
    }
}

// ---- inputfix.py

fn turn_tick(top: f32) -> f32 {
    (throw_s(top) / DT).round_ties_even() + 1.0
}

/// ObsFix.update for one seat: puts the discs of `raw` right. -> my player id
fn fix_row(s: &Fix, i: usize, raw: &mut [f32], wh: V2, alive: bool, ticks: f64) -> usize {
    let t32 = ticks as f32;
    let (mut pos, mut stun, mut slash) = ([[1e6f32; 2]; 6], [false; 6], [false; 6]);
    let (mut vel, mut armed, mut dash) = ([[0f32; 2]; 6], [false; 6], [false; 6]);
    let me = pid(raw[13]);
    pos[me] = [0.0, 0.0];
    (stun[me], slash[me], armed[me], dash[me]) = (raw[11] > 0.5, raw[10] > 0.5, raw[6] > 0.5, raw[9] > 0.5);
    vel[me] = [raw[2] * P_VEL, raw[3] * P_VEL];
    for k in 0..N_E {
        let e = &raw[E_OFF + k * E_W..E_OFF + (k + 1) * E_W];
        if e[4] > 0.5 {
            let q = pid(e[14]);
            pos[q] = scale([e[0], e[1]], wh);
            (stun[q], slash[q], armed[q], dash[q]) = (e[12] > 0.5, e[11] > 0.5, e[7] > 0.5, e[10] > 0.5);
            vel[q] = [e[2] * P_VEL, e[3] * P_VEL];
        }
    }
    let d = &mut raw[D_OFF..D_OFF + N_D * D_W];
    let (mut here, mut tag, mut own, mut v, mut spd) = ([false; N_D], [0f32; N_D], [0i64; N_D], [[0f32; 2]; N_D], [0f32; N_D]);
    let (mut dropped, mut back, mut loose, mut steady) = ([false; N_D], [false; N_D], [false; N_D], [false; N_D]);
    let (mut phase, mut age, mut top, mut hit, mut aim) = ([0i8; N_D], [0f32; N_D], [0f32; N_D], [0f32; N_D], [0f32; N_D]);
    let turn_cos = 20f64.to_radians().cos() as f32;
    let parried = s.parried.r(i);
    parried.fill(false);
    let strict = s.strict.r(i)[0];
    for k in 0..N_D {
        let q = &d[k * D_W..(k + 1) * D_W];
        here[k] = q[6] > 0.5;
        tag[k] = q[11];
        own[k] = q[8].round_ties_even() as i64;
        v[k] = [q[2] * B_VEL, q[3] * B_VEL];
        spd[k] = norm(v[k]);
        (dropped[k], back[k]) = (q[10] > 0.5, q[9] > 0.5);
        let o = own[k].clamp(0, 5) as usize;
        let j = if here[k] { (0..N_D).find(|&j| (tag[k] - s.tag.r(i)[j]).abs() < 1e-4 && own[k] == s.own.r(i)[j]) } else { None };
        let (known, j) = (j.is_some(), j.unwrap_or(0));
        loose[k] = if known { s.loose.r(i)[j] } else { here[k] && stun[o] && !dropped[k] && !back[k] } && !back[k];
        loose[k] &= !(known && s.was_dropped.r(i)[j] && !dropped[k]);
        phase[k] = if known { s.phase.r(i)[j] } else { THROWN };
        age[k] = if known { s.age.r(i)[j] + t32 } else { (0.5 + 0.5 * ticks) as f32 };
        top[k] = mx(if known { s.top.r(i)[j] } else { 0.0 }, mn(spd[k], (2.25 * LIMIT64) as f32));
        let v0 = s.vel.v(i)[j];
        let s0 = norm(v0);
        let turned = dot0(v[k], v0) < turn_cos * spd[k] * s0;
        let again = known && loose[k] && age[k] > 3.5 && age[k] < 12.0 && spd[k] > (0.985 * LIMIT64) as f32;
        loose[k] &= !again;
        if again {
            phase[k] = THROWN;
        }
        let parry = known && !loose[k] && !dropped[k] && !back[k] && turned && spd[k] > (0.96 * LIMIT64) as f32 && s0 > 1.0 && (!strict || spd[k] > 0.93 * s0);
        if parry {
            let at = scale([q[0], q[1]], wh);
            let (mut who, mut near) = (0, f32::INFINITY);
            for p in 0..6 {
                let x = if slash[p] && (armed[p] || !strict) { norm(sub(pos[p], at)) } else { 1e9 };
                if x < near {
                    (who, near) = (p, x);
                }
            }
            let ok = near < 5.0;
            if ok {
                parried[who] = true;
            }
            phase[k] = if ok && who as i64 == own[k] { THROWN } else { FREE };
            age[k] = 1.0;
            top[k] = LIMIT;
        }
        hit[k] = if parry { 1.0 } else if known { s.hit.r(i)[j] + t32 } else { 99.0 };
        aim[k] = if parry || (known && s.aim.r(i)[j] == 1.0) { 1.0 } else { clamp(2.0 * (mx(top[k] / LIMIT, 1.0).sqrt() - 1.0), 0.0, 0.999) };
        if dropped[k] {
            aim[k] = 0.0;
        }
        steady[k] = known && !parry && !turned;
    }

    // two swings that meet (_clash)
    let since = s.since.r(i);
    since.iter_mut().for_each(|x| *x += t32);
    let mut clash = [false; 6];
    for x in 0..6 {
        for y in x + 1..6 {
            if !(slash[x] && stun[x] && armed[x] && slash[y] && stun[y] && armed[y]) {
                continue;
            }
            let u = sub(pos[x], pos[y]);
            let n = norm(u) as f64;
            if n > 5.0 || since[x] < 30.0 || since[y] < 30.0 {
                continue;
            }
            let (vi, vj) = (vel[x], vel[y]);
            let c = (vi[0] * u[0] + vi[1] * u[1]) as f64 / n.max(1e-6);
            let met = c > 1.0 && norm(add(vi, vj)) < (0.15 * c + 0.1) as f32 && c as f32 > 0.97 * norm(vi);
            clash[x] |= met;
            clash[y] |= met;
        }
    }
    for p in 0..6 {
        if clash[p] || parried[p] {
            since[p] = 0.0;
        }
        if !alive {
            since[p] = 99.0;
        }
        parried[p] |= clash[p];
    }
    // the clock of a stun, by its cause (_stuns)
    if alive {
        let (was_stun, was_dash, was_armed, left) = (s.stun.r(i), s.was_dash.r(i), s.was_armed.r(i), s.stun_left.r(i));
        let new = |p: usize, w: &[bool]| stun[p] && !w[p];
        let many = (0..6).filter(|&p| new(p, was_stun)).count() > 1;
        let swing = (0..6).any(|p| slash[p] && !dash[p] && !was_dash[p]);
        for p in 0..6 {
            let n = if clash[p] {
                25.0
            } else if new(p, was_stun) && many {
                41.0
            } else if was_armed[p] && !armed[p] {
                48.0
            } else if armed[p] && !was_armed[p] && was_dash[p] {
                9.0
            } else if swing && !slash[p] {
                30.0
            } else {
                25.0f64
            };
            let x = if new(p, was_stun) { n - 0.5 * ticks } else { mx(left[p] - t32, 1.0) as f64 };
            left[p] = if stun[p] { x as f32 } else { 0.0 };
        }
        was_dash.copy_from_slice(&dash);
        was_armed.copy_from_slice(&armed);
        was_stun.copy_from_slice(&stun);
    }

    let recall = s.recall.r(i);
    let kick = KICK64 as f32;
    let (pulls, pull_ok) = (s.pull.r(i), s.pull_ok.r(i));
    pulls.fill(0.0);
    pull_ok.fill(false);
    let (mut ok, mut weight, mut got) = ([false; N_D], [0f32; N_D], [0f32; N_D]);
    for k in 0..N_D {
        if back[k] && phase[k] != BACK {
            age[k] = if phase[k] == THROWN { clamp(age[k] - turn_tick(top[k]), 0.0, t32) } else { 99.0 };
        }
        let met = !back[k] && phase[k] == BACK;
        phase[k] = if back[k] { BACK } else if met { FREE } else { phase[k] };
        if met {
            age[k] = 1.0;
        }
        if loose[k] || dropped[k] || own[k] < 0 {
            phase[k] = FREE;
        }
        let q = &d[k * D_W..(k + 1) * D_W];
        let o = own[k].clamp(0, 5) as usize;
        let to = sub(pos[o], scale([q[0], q[1]], wh));
        let n = norm(to);
        let a = sub(div(v[k], DISC_DM), sub(v[k], [q[4] * B_VEL, q[5] * B_VEL])); // what pushed it in the last tick
        let sees = here[k] && !loose[k] && steady[k];
        let slow = spd[k] < 0.97 * mx(top[k], LIMIT);
        // _see_age
        if sees && phase[k] == BACK && age[k] >= UNKNOWN && own[k] >= 0 && slow {
            let r = recall[o];
            let share = dot0(a, to) / mx(n, 1e-5) / kick - if r > 0.0 { pull(r + (ticks / 60.0) as f32) } else { 0.0 };
            if n > 1.5 && n < 1e3 && share < 0.95 && (r <= 0.0 || o == me) {
                age[k] = throw_s(top[k]) / DT * 2.0 / std::f64::consts::PI as f32 * unsafe { acosf(clamp(1.0 - share, 0.0, 1.0)) } + 1.0;
            }
        }
        // _see_pull
        let to = div(to, (n * n + (DZ * DZ) as f32).sqrt());
        let u = div(v[k], mx(spd[k], 1e-5));
        let dur = throw_s(top[k]) / DT;
        let home = if phase[k] == BACK { kick * (1.0 - cos32(PI_2 * clamp((age[k] - 1.0) / dur, 0.0, 1.0))) } else { 0.0 };
        let along = dot0(to, u);
        let side = sub(to, mul(u, along));
        let sn = norm(side);
        let whole = dropped[k] || (phase[k] == BACK && slow) || (phase[k] == FREE && age[k] > 10.0 && slow);
        ok[k] = sees && own[k] >= 0 && n < 1e3 && n > 1.5 && (phase[k] != BACK || age[k] < UNKNOWN) && (whole || sn > 0.35);
        if ok[k] {
            got[k] = if whole {
                if dropped[k] { dot0(a, to) } else { dot0(a, to) - home }
            } else {
                clamp(dot0(a, side) / mx(sn * sn, 1e-3) - home, -5.0, 5.0)
            } / kick;
            weight[k] = if whole { 2.0 } else { sn };
        }
    }
    for k in 0..N_D {
        if ok[k] {
            let mut best = f32::NEG_INFINITY;
            for j in 0..N_D {
                best = best.max(weight[j] * yes(own[j] == own[k]));
            }
            if weight[k] >= best {
                pulls[own[k] as usize] = got[k];
                pull_ok[own[k] as usize] = true;
            }
        }
    }
    if alive {
        for k in 0..N_D {
            s.tag.r(i)[k] = if here[k] { tag[k] } else { -9.0 };
            s.own.r(i)[k] = if here[k] { own[k] } else { -9 };
            s.loose.r(i)[k] = loose[k] && here[k];
            s.phase.r(i)[k] = phase[k];
            s.age.r(i)[k] = age[k];
            s.top.r(i)[k] = top[k];
            s.vel.v(i)[k] = v[k];
            s.was_dropped.r(i)[k] = dropped[k];
            s.hit.r(i)[k] = hit[k];
            s.aim.r(i)[k] = aim[k];
        }
    }
    for k in 0..N_D {
        if loose[k] && here[k] {
            let q = &mut d[k * D_W..(k + 1) * D_W];
            (q[7], q[8], q[9], q[10]) = (0.5, -1.0, 0.0, 1.0);
        }
    }
    me
}

const LIMIT64: f64 = 45.0 / WS;

// ---- dashpath.py

const DM64: f64 = 1.0 - 11.0 * DT64;

/// What the last prediction expects now: by row and player.
struct Guess {
    has: Vec<bool>,
    p: Vec<V2>,
    timer: Vec<f32>,
    push: Vec<f32>,
    push_dir: Vec<V2>,
    push_t: Vec<f32>,
    push_dur: Vec<f32>,
    stun: Vec<bool>,
}

/// The players of the rows with a dash, as `play` wants them.
#[derive(Default)]
struct Ask {
    rr: usize,
    pp: usize,
    pos: Vec<V2>,
    vel: Vec<V2>,
    face: Vec<V2>,
    dashing: Vec<bool>,
    timer: Vec<f32>,
    here: Vec<bool>,
    stunned: Vec<bool>,
    push: Vec<f32>,
    push_dir: Vec<V2>,
    push_t: Vec<f32>,
    push_dur: Vec<f32>,
    me: Vec<V2>,
    rows: Vec<i64>,
    d_at: Vec<V2>,
    d_v: Vec<V2>,
    d_hot: Vec<f32>,
    d_aim: Vec<f32>,
    d_on: Vec<bool>,
    nt: usize,
}

fn pick<T: Copy>(x: &[T], r: &[usize], w: usize) -> Vec<T> {
    let mut o = Vec::with_capacity(r.len() * w);
    if !x.is_empty() {
        r.iter().for_each(|&i| o.extend_from_slice(&x[i * w..(i + 1) * w]));
    }
    o
}

impl Ask {
    fn q(&self) -> Players<'_> {
        Players {
            rr: self.rr, pp: self.pp, pos: &self.pos, vel: &self.vel, face: &self.face, dashing: &self.dashing, timer: &self.timer, here: &self.here,
            stunned: &self.stunned, push: &self.push, push_dir: &self.push_dir, push_t: &self.push_t, push_dur: &self.push_dur, me: &self.me, rows: &self.rows,
            discs: if self.d_on.is_empty() { None } else { Some(Thrown { at: &self.d_at, v: &self.d_v, hot: &self.d_hot, aim: &self.d_aim, on: &self.d_on, nt: self.nt }) },
        }
    }
    /// Some of its rows.
    fn part(&self, r: &[usize]) -> Ask {
        let p = self.pp;
        Ask {
            rr: r.len(), pp: p, pos: pick(&self.pos, r, p), vel: pick(&self.vel, r, p), face: pick(&self.face, r, p), dashing: pick(&self.dashing, r, p),
            timer: pick(&self.timer, r, p), here: pick(&self.here, r, p), stunned: pick(&self.stunned, r, p), push: pick(&self.push, r, p),
            push_dir: pick(&self.push_dir, r, p), push_t: pick(&self.push_t, r, p), push_dur: pick(&self.push_dur, r, p), me: pick(&self.me, r, 1),
            rows: pick(&self.rows, r, 1), d_at: pick(&self.d_at, r, p * self.nt), d_v: pick(&self.d_v, r, p * self.nt), d_hot: pick(&self.d_hot, r, p),
            d_aim: pick(&self.d_aim, r, p), d_on: pick(&self.d_on, r, p), nt: self.nt,
        }
    }
}

fn put<T: Copy>(x: &mut [T], y: &[T], r: &[usize], w: usize) {
    for (k, &i) in r.iter().enumerate() {
        x[i * w..(i + 1) * w].copy_from_slice(&y[k * w..(k + 1) * w]);
    }
}

/// dashpath.predict
fn predict(w: &Walls, a: &Ask, keep: usize, slid: &[f64]) -> Played {
    let mut o = play(w, &a.q(), None, keep, DASH_TICKS, slid);
    let (mut brake, mut again) = (vec![false; a.rr * a.pp], vec![]);
    for r in 0..a.rr {
        let row = a.rows[r] as usize;
        if w.map.floors[w.ai[row] as usize].is_none() {
            continue;
        }
        for i in r * a.pp..(r + 1) * a.pp {
            if a.dashing[i] {
                let (e, p) = (o.end[i], a.pos[i]);
                if w.over_hazard(row, e) || w.over_hazard(row, add(p, mul(sub(e, p), 0.85))) {
                    brake[i] = true;
                    if again.last() != Some(&r) {
                        again.push(r);
                    }
                }
            }
        }
    }
    if !again.is_empty() {
        let (p, r) = (a.pp, &again);
        let n = play(w, &a.part(r).q(), Some(&pick(&brake, r, p)), keep, DASH_TICKS, slid);
        put(&mut o.end, &n.end, r, p);
        put(&mut o.left, &n.left, r, p);
        put(&mut o.when, &n.when, r, p);
        put(&mut o.best, &n.best, r, p);
        put(&mut o.met, &n.met, r, p);
        if let (Some(k), Some(m)) = (o.kept.as_mut(), n.kept.as_ref()) {
            put_kept(k, m, r, p);
        }
    }
    o
}

fn put_kept(k: &mut Kept, m: &Kept, r: &[usize], p: usize) {
    put(&mut k.p, &m.p, r, p);
    put(&mut k.timer, &m.timer, r, p);
    put(&mut k.push, &m.push, r, p);
    put(&mut k.push_dir, &m.push_dir, r, p);
    put(&mut k.push_t, &m.push_t, r, p);
    put(&mut k.push_dur, &m.push_dur, r, p);
    put(&mut k.stun, &m.stun, r, p);
    put(&mut k.v, &m.v, r, p);
    put(&mut k.path, &m.path, r, p * (PATH + 1));
}

/// Everybody as the observation shows them, by row and player id (6 a row).
struct Seen {
    pos: Vec<V2>,
    vel: Vec<V2>,
    face: Vec<V2>,
    dash: Vec<bool>,
    here: Vec<bool>,
    stun: Vec<bool>,
}

struct Dash {
    s: DashSt,
    guess: Guess,
    ticks: usize,
    slid: Vec<f64>,
}

/// The last question asked: which rows, which players, and the question.
struct Call {
    at: Vec<usize>,
    cols: Vec<usize>,
    ask: Ask,
}

impl Dash {
    fn new(s: DashSt, m: usize, ticks: usize) -> Self {
        let n = m * 6;
        let mut slid = vec![0f64; PATH + 1];
        let mut c = 0.0;
        for (k, x) in slid.iter_mut().enumerate().skip(1) {
            c += DM64.powf(k as f64);
            *x = DT64 * c;
        }
        let guess = Guess {
            has: vec![false; n], p: vec![[0.0; 2]; n], timer: vec![0.0; n], push: vec![0.0; n], push_dir: vec![[0.0; 2]; n], push_t: vec![0.0; n],
            push_dur: vec![0.0; n], stun: vec![false; n],
        };
        Self { s, guess, ticks, slid }
    }

    fn keep(&mut self, at: &[usize], cols: &[usize], k: &Kept) {
        let g = &mut self.guess;
        for (r, &i) in at.iter().enumerate() {
            for (c, &j) in cols.iter().enumerate() {
                let (a, b) = (i * 6 + j, r * cols.len() + c);
                g.has[a] = true;
                (g.p[a], g.timer[a], g.push[a], g.push_dir[a]) = (k.p[b], k.timer[b], k.push[b], k.push_dir[b]);
                (g.push_t[a], g.push_dur[a], g.stun[a]) = (k.push_t[b], k.push_dur[b], k.stun[b]);
                self.s.path.v(i)[j * (PATH + 1)..(j + 1) * (PATH + 1)].copy_from_slice(&k.path[b * (PATH + 1)..(b + 1) * (PATH + 1)]);
            }
        }
    }

    /// Dashes._began: a dash that met something at once; both beginnings are played from the last look, the better one is written into start.
    #[allow(clippy::too_many_arguments)]
    fn began(&self, w: &Walls, start: &mut [f32], unsure: &[bool], first: &[bool], x: &Seen, face: &[V2]) {
        let m = start.len() / 6;
        let a: Vec<usize> = (0..m).filter(|&i| unsure[i * 6..(i + 1) * 6].iter().any(|u| *u)).collect();
        if a.is_empty() {
            return;
        }
        let n = a.len() * 6;
        let mut off = [vec![0f64; n], vec![0f64; n]];
        for ticks in 1..=2usize {
            let mut q = Ask { rr: a.len(), pp: 6, rows: a.iter().map(|i| *i as i64).collect(), face: pick(face, &a, 6), ..Default::default() };
            let mut begun = Vec::with_capacity(n);
            for &i in &a {
                q.pos.extend_from_slice(self.s.pos.v(i));
                q.vel.extend_from_slice(self.s.vel.v(i));
                q.dashing.extend_from_slice(self.s.dash.r(i));
                q.timer.extend_from_slice(self.s.timer.r(i));
                q.push.extend_from_slice(self.s.push.r(i));
                q.push_dir.extend_from_slice(self.s.push_dir.v(i));
                q.push_t.extend_from_slice(self.s.push_t.r(i));
                q.push_dur.extend_from_slice(self.s.push_dur.r(i));
                q.stunned.extend(self.s.stun_n.r(i).iter().map(|s| *s > 0.0));
                for j in 0..6 {
                    let k = i * 6 + j;
                    q.here.push(x.here[k] && self.s.seen.r(i)[j]);
                    begun.push(if unsure[k] { ticks as f32 } else { (start[k] / DT).round_ties_even() });
                }
            }
            for k in [2f32, 1.0] {
                for (r, &i) in a.iter().enumerate() {
                    for j in 0..6 {
                        if first[i * 6 + j] && begun[r * 6 + j] == k {
                            q.dashing[r * 6 + j] = true;
                            q.timer[r * 6 + j] = 0.0;
                        }
                    }
                }
                q.me = (0..a.len()).map(|r| q.pos[r * 6]).collect();
                let k = play(w, &q.q(), None, 1, 0, &self.slid).kept.unwrap();
                (q.pos, q.timer, q.push, q.push_dir, q.push_t, q.push_dur, q.stunned, q.vel) = (k.p, k.timer, k.push, k.push_dir, k.push_t, k.push_dur, k.stun, k.v);
            }
            for (r, &i) in a.iter().enumerate() {
                for j in 0..6 {
                    let (b, k) = (r * 6 + j, i * 6 + j);
                    let y = norm(sub(q.pos[b], x.pos[k])) + 0.01 * norm(sub(q.vel[b], x.vel[k]));
                    off[ticks - 1][b] = y as f64 + if q.stunned[b] != x.stun[k] { 0.5 } else { 0.0 };
                }
            }
        }
        for (r, &i) in a.iter().enumerate() {
            for j in 0..6 {
                if unsure[i * 6 + j] {
                    let b = r * 6 + j;
                    start[i * 6 + j] = (if off[1][b] < off[0][b] { 2.0 } else { 1.0 } * DT64) as f32;
                }
            }
        }
    }

    /// Dashes.update -> the question asked and its answer, if anybody dashes
    fn update(&mut self, w: &Walls, x: &Seen, me: &[usize]) -> Option<(Call, Played)> {
        let (m, t) = (me.len(), self.ticks);
        let n = m * 6;
        let tf = t as f32;
        let face: Vec<V2> = x.face.iter().map(|f| div(*f, mx(norm(*f), 1e-6))).collect();
        let dashing: Vec<bool> = (0..n).map(|k| x.dash[k] && x.here[k]).collect();
        let mut first = vec![false; n];
        let mut start = vec![((t as f64 - if t > 1 { 0.5 } else { 0.0 }) * DT64) as f32; n];
        for i in 0..m {
            for j in 0..6 {
                first[i * 6 + j] = dashing[i * 6 + j] && !self.s.dash.r(i)[j];
            }
        }
        if t == 2 {
            let mut unsure = vec![false; n];
            for i in 0..m {
                let (pos0, vel0, seen) = (self.s.pos.v(i), self.s.vel.v(i), self.s.seen.r(i));
                for j in 0..6 {
                    let k = i * 6 + j;
                    let (gone, was) = (dot0(sub(x.pos[k], pos0[j]), face[k]), dot0(vel0[j], face[k]));
                    let walked = was * 1.6 * DT;
                    if seen[j] {
                        start[k] = if gone > 0.82 + walked { (2.0 * DT64) as f32 } else { DT };
                    }
                    let want = if start[k] > (1.5 * DT64) as f32 { 1.07f64 } else { 0.585 };
                    let clear = (want - (gone - walked) as f64).abs() < 0.04;
                    unsure[k] = first[k] && seen[j] && !clear;
                }
            }
            self.began(w, &mut start, &unsure, &first, x, &face);
        }
        let dm_t = DM64.powi(t as i32) as f32;
        let dm_sum = (1..=t).map(|k| DM64.powi(k as i32)).sum::<f64>() as f32;
        let force = (660.0 / WS * DT64) as f32;
        let ws = WS as f32;
        for i in 0..m {
            let s = &self.s;
            let (timer0, push, push_t, push_dur, push_dir) = (s.timer.r(i), s.push.r(i), s.push_t.r(i), s.push_dur.r(i), s.push_dir.v(i));
            let (vel0, stun_n, dash0) = (s.vel.v(i), s.stun_n.r(i), s.dash.r(i));
            let b = i * 6;
            let row = b..b + 6;
            let (pos, vel, here, stunned) = (&x.pos[row.clone()], &x.vel[row.clone()], &x.here[row.clone()], &x.stun[row]);
            for j in 0..6 {
                let k = b + j;
                let old_timer = timer0[j];
                let mut timer = if first[k] { start[k] } else if dashing[k] { timer0[j] + (t as f64 * DT64) as f32 } else { 0.0 };
                stun_n[j] = if stunned[j] && here[j] { if stun_n[j] > 0.0 { stun_n[j] + tf } else { 0.5 * tf } } else { 0.0 };
                push_t[j] = mx(push_t[j] - (t as f64 * DT64) as f32, 0.0);
                // what the last prediction expected, where it came true
                let g = &self.guess;
                let sure = g.has[k] && here[j] && norm(sub(g.p[k], pos[j])) < 0.25 && g.stun[k] == stunned[j] && !first[k];
                if sure {
                    timer = if dashing[k] { g.timer[k] } else { 0.0 };
                    (push[j], push_dir[j], push_t[j], push_dur[j]) = (g.push[k], g.push_dir[k], g.push_t[k], g.push_dur[k]);
                }
                // where it did not
                let a = div(sub(vel[j], mul(vel0[j], dm_t)), dm_sum);
                let mid = clamp((old_timer + (0.5 * (t as f64 - 1.0) * DT64) as f32) / 0.2, 0.0, 1.0);
                let a = sub(a, mul(face[k], force * cos32(PI_2 * mid) * yes(dash0[j] && dashing[k])));
                let size = norm(a);
                let odd = stunned[j] && here[j] && !sure;
                let late = stun_n[j] >= 1.5 * tf;
                let gap = |q: usize| norm(sub(pos[j], pos[q])) as f64 + if !here[q] || q == j { 1e3 } else { 0.0 };
                let (mut foe, mut near) = (0, f64::INFINITY);
                for q in 0..6 {
                    let y = gap(q);
                    if y < near {
                        (foe, near) = (q, y);
                    }
                }
                if odd && late && size < 9.0 {
                    let y = clamp(0.2 - stun_n[j] * DT, 0.0, 0.2);
                    let mid = clamp(y + (0.5 * (t as f64 + 1.0) * DT64) as f32, DT, 0.2);
                    (push[j], push_dir[j], push_t[j], push_dur[j]) = (size / (mid / 0.2 * DT * DT), div(a, mx(size, 1e-6)), y, 0.2);
                } else if odd && !late {
                    push[j] = 0.0;
                }
                if odd && !late {
                    let apart = mul(sub(vel[j], vel[foe]), 1.1);
                    let l = norm(apart);
                    if stunned[foe] && near < 5.0 {
                        push[j] = (500.0 / WS * WS * 0.75) as f32 * l;
                        (push_dir[j], push_t[j], push_dur[j]) = (div(apart, mx(l, 1e-6)), (0.2 - 1.0 * DT64) as f32, 0.2);
                    } else if size > 1.0 {
                        push[j] = size / 0.24 * (500.0 / WS) as f32 * ws;
                        (push_dir[j], push_t[j], push_dur[j]) = (div(a, mx(size, 1e-6)), (0.1 - (0.5 + 0.5 * t as f64) * DT64) as f32, 0.1);
                    }
                }
                let ram = dashing[k] && !sure && !stunned[j] && near < 2.8 && norm(vel[j]) < (0.5 * SPEED) as f32;
                if ram {
                    timer = mx(timer, (0.66 * DUR + 0.5 * t as f64 * DT64) as f32);
                }
                timer0[j] = timer;
            }
            s.pos.v(i).copy_from_slice(pos);
            s.seen.r(i).copy_from_slice(here);
            for j in 0..6 {
                vel0[j] = if here[j] { vel[j] } else { [0.0, 0.0] };
                dash0[j] = dashing[b + j];
            }
        }

        let at: Vec<usize> = (0..m).filter(|&i| dashing[i * 6..(i + 1) * 6].iter().any(|d| *d)).collect();
        self.guess.has.fill(false);
        if at.is_empty() {
            return None;
        }
        let cols: Vec<usize> = (0..6).filter(|&j| at.iter().any(|&i| x.here[i * 6 + j])).collect();
        let mut q = Ask { rr: at.len(), pp: cols.len(), ..Default::default() };
        for &i in &at {
            q.rows.push(i as i64);
            q.me.push(x.pos[i * 6 + me[i]]);
            for &j in &cols {
                let k = i * 6 + j;
                q.pos.push(x.pos[k]);
                q.vel.push(x.vel[k]);
                q.face.push(face[k]);
                q.dashing.push(dashing[k]);
                q.timer.push(self.s.timer.r(i)[j]);
                q.here.push(x.here[k]);
                q.stunned.push(x.stun[k] && x.here[k]);
                q.push.push(self.s.push.r(i)[j]);
                q.push_dir.push(self.s.push_dir.v(i)[j]);
                q.push_t.push(self.s.push_t.r(i)[j]);
                q.push_dur.push(self.s.push_dur.r(i)[j]);
            }
        }
        let o = predict(w, &q, t, &self.slid);
        self.keep(&at, &cols, o.kept.as_ref().unwrap());
        Some((Call { at, cols, ask: q }, o))
    }

    /// Dashes.catch: the rows in which somebody dashes into their own disc again -> (which of the rows asked about, the answer)
    fn catch(&mut self, w: &Walls, call: &Call, thrown: &[Own]) -> Option<(Vec<usize>, Played)> {
        let mut near: Vec<(f32, usize)> = vec![];
        for (n, o) in thrown.iter().enumerate() {
            let path = &self.s.path.v(o.row)[o.pid * (PATH + 1)..(o.pid + 1) * (PATH + 1)];
            let d = o.at.iter().zip(path).map(|(a, b)| norm(sub(*a, *b))).fold(f32::INFINITY, f32::min);
            if d < (CATCH_R + 0.6) as f32 && self.s.dash.r(o.row)[o.pid] {
                near.push((d, n));
            }
        }
        if near.is_empty() {
            return None;
        }
        near.sort_by(|a, b| b.0.total_cmp(&a.0)); // of two the nearer one is written last
        let (r, p, nt) = (call.at.len(), call.cols.len(), PATH + 1);
        let mut q = call.ask.part(&(0..r).collect::<Vec<_>>());
        q.nt = nt;
        (q.d_at, q.d_v) = (vec![[1e6; 2]; r * p * nt], vec![[0.0; 2]; r * p * nt]);
        (q.d_hot, q.d_aim, q.d_on) = (vec![0.0; r * p], vec![0.0; r * p], vec![false; r * p]);
        let mut which = vec![];
        for (_, n) in near {
            let o = &thrown[n];
            let (a, c) = (call.at.binary_search(&o.row).unwrap(), call.cols.binary_search(&o.pid).unwrap());
            let k = a * p + c;
            q.d_at[k * nt..(k + 1) * nt].copy_from_slice(&o.at);
            q.d_v[k * nt..(k + 1) * nt].copy_from_slice(&o.v);
            (q.d_hot[k], q.d_aim[k], q.d_on[k]) = (o.hot, o.aim, true);
            which.push(a);
        }
        which.sort_unstable();
        which.dedup();
        let o = predict(w, &q.part(&which), self.ticks, &self.slid);
        let rows: Vec<usize> = which.iter().map(|a| call.at[*a]).collect();
        self.keep(&rows, &call.cols, o.kept.as_ref().unwrap());
        Some((rows, o))
    }
}

/// A disc on its way to its owner, who dashes.
struct Own {
    row: usize,
    pid: usize,
    at: Vec<V2>,
    v: Vec<V2>,
    hot: f32,
    aim: f32,
}

// ---- physics.py: the older predictions, for opponents that were trained with them

struct Lut {
    free_v: Vec<f32>,
    free_s: Vec<f32>,
    post_free_v: Vec<f32>,
    post_free_s: Vec<f32>,
    throw_v: Vec<f32>,
    throw_s: Vec<f32>,
    post_throw_v: Vec<f32>,
    post_throw_s: Vec<f32>,
    dash_t: Vec<f64>,
    dash_v: Vec<f64>,   // negated: it goes down
    dash_s: Vec<f64>,   // without the first
    dash_end: f32,
}

/// numpy's binary_search_with_guess (np.interp starts from where the last one was; its table is not sorted here, so that shows)
fn seek(key: f64, a: &[f64], guess: isize) -> isize {
    let n = a.len() as isize;
    let at = |i: isize| a[i as usize];
    if key > at(n - 1) {
        return n;
    }
    if key < at(0) {
        return -1;
    }
    let g = guess.min(n - 3).max(1);
    let (mut lo, mut hi) = (0, n);
    if key < at(g) {
        if key >= at(g - 1) {
            return g - 1;
        }
        hi = g - 1;
        if g > 8 && key >= at(g - 8) {
            lo = g - 8;
        }
    } else if key < at(g + 1) {
        return g;
    } else if key < at(g + 2) {
        return g + 1;
    } else {
        lo = g + 2;
        if g < n - 9 && key < at(g + 8) {
            hi = g + 8;
        }
    }
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if key >= at(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo - 1
}

fn interp(x: f32, xp: &[f64], fp: &[f64], guess: &mut isize) -> f32 {
    let (x, n) = (x as f64, xp.len());
    let j = seek(x, xp, *guess);
    *guess = j;
    (if j < 0 {
        fp[0]
    } else if j as usize >= n - 1 {
        fp[n - 1]
    } else {
        let j = j as usize;
        if xp[j] == x {
            fp[j]
        } else {
            let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
            if cfg!(target_arch = "aarch64") { slope.mul_add(x - xp[j], fp[j]) } else { slope * (x - xp[j]) + fp[j] }
        }
    }) as f32
}

/// physics._segment_closest_approach -> (when, how near, where)
fn closest(p0: V2, p1: V2, t0: f32, t1: f32, target: V2) -> (f32, f32, V2) {
    let seg = sub(p1, p0);
    let sq = dot0(seg, seg);
    let al = if sq > 1e-10 { clamp(dot0(sub(target, p0), seg) / mx(sq, 1e-10), 0.0, 1.0) } else { 0.0 };
    let at = add(p0, mul(seg, al));
    (t0 + (t1 - t0) * al, norm(sub(at, target)), at)
}

const SPAN: f64 = H as f64 * DT64;

/// physics.rollout_discs for one disc (training only: no trajectory)
fn roll_disc(w: &Walls, a: usize, l: &Lut, p: V2, v: V2, acc: V2, home: Option<V2>, tgt: V2) -> [f32; 8] {
    let span = SPAN as f32;
    let margin = (0.5 + 0.4058 + 0.15f64) as f32;
    let dv_ret = 190.0 / WS * (1.0 / DISC_MASS) * DT64;
    let Some(op) = home else {
        // thrown or free: straight on, one bounce
        let spd0 = hyp(v);
        let u = div(v, mx(spd0, 1e-6));
        let throwing = dot0(acc, u) >= -0.25 && spd0 > 15.0;
        let (vl, sl) = if throwing { (&l.throw_v, &l.throw_s) } else { (&l.free_v, &l.free_s) };
        let max_dist = spd0 * sl[H];
        let h = w.cast(a, p, u, max_dist, DISC_R);
        let pre = if h.hit { mx(h.t - STALL_EPS, 0.0) } else { max_dist };
        let end = add(p, mul(u, pre));
        let (mut hit_k, mut t_wall, mut v_hit) = (H, span, spd0 * vl[H]);
        if h.hit {
            let k = ((0..=H).position(|k| spd0 * sl[k] > h.t).unwrap_or(H + 1) as i64 - 1).clamp(0, H as i64 - 1) as usize;
            let (s0, s1) = (spd0 * sl[k], spd0 * sl[k + 1]);
            let ds = ((s1 - s0) as f64).max(1e-6);
            let frac = ((h.t as f64 - s0 as f64) / ds).max(0.0).min(1.0);
            hit_k = k + 1;
            t_wall = ((k as f64 + frac) * DT64) as f32;
            let (v0, v1) = (spd0 * vl[k], spd0 * vl[k + 1]);
            v_hit = v0 + frac as f32 * (v1 - v0);
        }
        let (mut t_ca, miss, mut at) = closest(p, end, 0.0, t_wall, tgt);
        let k = ((t_ca / DT).round_ties_even() as i64).clamp(0, H as i64) as usize;
        let mut lethal = spd0 * vl[k] > DROP_SPD;
        let mut best = if lethal { miss } else { 10.0 };
        let mut post = false;
        if h.hit {
            let mut vi = mul(u, v_hit);
            if h.inter && v_hit > DAMP_SPD {
                vi = mul(vi, 0.8);
            }
            let vr = bounce(vi, h.n);
            let sr = norm(vr);
            let ub = div(vr, mx(sr, 1e-6));
            let (scale, vl, sl) = if throwing { (v_hit, &l.post_throw_v, &l.post_throw_s) } else { (sr, &l.post_free_v, &l.post_free_s) };
            let far = scale * sl[H - hit_k];
            let h2 = w.cast(a, end, ub, far, DISC_R);
            let end2 = add(end, mul(ub, if h2.hit { mx(h2.t - STALL_EPS, 0.0) } else { far }));
            let (t2, m2, at2) = closest(end, end2, t_wall, span, tgt);
            let k = (((t2 - t_wall) / DT).round_ties_even() as i64).clamp(0, H as i64) as usize;
            let alive = scale * vl[k] > DROP_SPD;
            post = alive && m2 < 2.0;
            if alive && m2 < best {
                (best, t_ca, at) = (m2, t2, at2);
            }
            lethal |= alive;
        }
        return [
            clamp(t_ca / span, 0.0, 1.0), clamp(best / 5.0, 0.0, 2.0), yes(lethal && best < margin), yes(h.hit), clamp(t_wall / span, 0.0, 1.0), yes(post),
            at[0] - tgt[0], at[1] - tgt[1],
        ];
    };
    // on its way back
    const S: usize = 3;
    let dt_s = (DT64 * S as f64) as f32;
    let dm = 1.0 - 2.8 * DT64;
    let (dm_s, dv_s, fade) = (dm.powi(S as i32) as f32, (dv_ret * S as f64) as f32, (1.0 - DT64 * 20.0).powi(2 * S as i32) as f32);
    let (mut p, mut v) = (p, v);
    let cap = mx(norm(v), LIMIT);
    let to = sub(op, p);
    let u = div(to, mx(norm(to), 1e-5));
    let ease = clamp(dot0(sub(acc, mul(v, (dm - 1.0) as f32)), u) / dv_ret.max(1e-6) as f32, 0.0, 1.0);
    let mut timer = (0.35 * (2.0 / std::f64::consts::PI)) as f32 * unsafe { acosf(1.0 - ease) };
    let (mut best, mut t_ca, mut at) = (norm(sub(p, tgt)), 0f32, p);
    let mut lethal = norm(v) > DROP_SPD;
    let (mut hit, mut t_wall, mut post, mut fs) = (false, span, false, 0f32);
    let mut from = p;
    for k in (S..=H).step_by(S) {
        let to = sub(op, p);
        let inv = 1.0 / mx(hyp(to), 1e-5);
        let ease = 1.0 - cos32(PI_2 * mn(timer / 0.35, 1.0));
        timer = mn(timer + dt_s, 0.35);
        let dv = dv_s * ease * inv;
        if hit {
            fs *= fade;
            let inv = 1.0 / mx(hyp(v), 1e-5);
            let df = fs * (1.0 / DISC_MASS) as f32 * dt_s * inv;
            v = add(v, mul(v, df));
        } else {
            v = add(v, mul(to, dv));
        }
        v = mul(v, dm_s);
        let vm = hyp(v);
        if vm > cap {
            v = mul(v, cap / vm);
        }
        p = add(p, mul(v, dt_s));
        if k % 15 == 0 || k >= H {
            let c = sub(p, from);
            let len = hyp(c);
            let dir = mul(c, 1.0 / mx(len, 1e-6));
            let h = w.cast(a, from, dir, len, DISC_R);
            if h.hit {
                let mut vi = v;
                if h.inter && hyp(vi) > DAMP_SPD {
                    vi = mul(vi, 0.8);
                }
                v = bounce(vi, h.n);
                p = add(from, mul(dir, mx(h.t - STALL_EPS, 0.0)));
                if !hit {
                    t_wall = (k as f64 * DT64) as f32;
                }
                hit = true;
                fs = hyp(v) * RESTITUTION;
            }
            from = p;
        }
        let d = hyp(sub(p, tgt));
        let fast = vm > DROP_SPD;
        if fast && d < best {
            (best, t_ca, at) = (d, (k as f64 * DT64) as f32, p);
            lethal = true;
        }
        post |= hit && fast && d < 2.0;
    }
    [
        clamp(t_ca / span, 0.0, 1.0), clamp(best / 5.0, 0.0, 2.0), yes(lethal && best < margin), yes(hit), clamp(t_wall / span, 0.0, 1.0), yes(post),
        at[0] - tgt[0], at[1] - tgt[1],
    ]
}

/// (v - 2 (v.n) n) * restitution
fn bounce(v: V2, n: V2) -> V2 {
    let d = 2.0 * dot0(v, n);
    [(v[0] - d * n[0]) * RESTITUTION, (v[1] - d * n[1]) * RESTITUTION]
}

/// physics.rollout_dash for one player -> (where it ends, seconds left, when and how near it comes, does it meet a wall)
fn roll_dash(w: &Walls, a: usize, l: &Lut, p: V2, v: V2, elapsed: f32, tgt: V2, g: &mut [isize; 2]) -> (V2, f32, f32, f32, bool) {
    let spd = hyp(v);
    let dir = div(v, mx(spd, 1e-6));
    let inferred = interp(-spd, &l.dash_v, &l.dash_t, &mut g[0]);
    let t = if elapsed > 1e-4 { clamp(elapsed, 0.0, 0.2) } else { inferred };
    let rem = mx(0.2 - t, 0.0);
    let far = mx(l.dash_end - interp(t, &l.dash_t, &l.dash_s, &mut g[1]), 0.0);
    let h = w.cast(a, p, dir, far, PLAYER_R);
    let touch = add(p, mul(dir, if h.hit { mx(h.t - COLLIDE_EPS, 0.0) } else { far }));
    let t1 = if h.hit { rem * clamp(h.t / mx(far, 1e-6), 0.0, 1.0) } else { rem };
    let (mut t_ca, mut miss, _) = closest(p, touch, 0.0, t1, tgt);
    let mut end = touch;
    if h.hit {
        let left = mx(far - h.t, 0.0);
        let slide = sub(dir, mul(h.n, dot0(dir, h.n)));
        let mag = hyp(slide);
        let sd = left * mag;
        if sd > 1e-4 {
            let su = div(slide, mag);
            let h2 = w.cast(a, touch, su, sd, PLAYER_R);
            end = add(touch, mul(su, if h2.hit { mx(h2.t - COLLIDE_EPS, 0.0) } else { sd }));
            let (t2, m2, _) = closest(touch, end, t1, rem, tgt);
            if m2 < miss {
                (miss, t_ca) = (m2, t2);
            }
        }
    }
    (end, rem, t_ca, miss, h.hit)
}

/// The walls of all maps as they are at the start of a round (physics._WallStack), by map.
struct Still {
    s: usize,
    c: usize,
    f: [Vec<f32>; 7],
    b: [Vec<bool>; 2],
    ai: Vec<i64>,
    map: Fixed,
}

impl Still {
    fn walls(&self) -> Walls<'_> {
        Walls {
            s: self.s, c: self.c, seg_a: &self.f[0], seg_dir: &self.f[1], seg_n: &self.f[2], aabb: &self.f[3], cir_c: &self.f[4], seg_len: &self.f[5],
            cir_r: &self.f[6], seg_inter: &self.b[0], cir_inter: &self.b[1], ai: &self.ai, exact: &[], map: &self.map,
        }
    }
}

// ---- features.py

/// What the later steps need of a row.
#[derive(Clone, Default)]
struct Row {
    alive: bool,
    me: usize,
    at: V2,
    wh: V2,
    pid: [usize; N_E],
    opp: [bool; N_E],
    opp_at: [V2; N_E], // from me
    lethal: [bool; N_D],
    disc_at: [V2; N_D], // from me
    owner: [i32; N_D],
}

#[pyclass]
pub struct AllenInputs {
    m: usize,
    dt: f64,
    fe: Fe,
    oob: bool,
    fix: Option<(Fix, Dash)>,
    rec: Option<Rec>,
    path: Option<Py<AllenPath>>,
    still: Option<Still>,
    lut: Lut,
    slow: Vec<f64>,
    rows: Vec<Row>,
}

impl AllenInputs {
    /// Everything of row i but the predictions, into o.
    fn row(&mut self, i: usize, raw: &[f32], wh: V2, center: V2, alive: bool, side: &[f32], o: &mut [f32]) {
        let (s, dt) = (&self.fe, self.dt);
        let r = &mut self.rows[i];
        let fix = self.fix.as_ref().map(|f| &f.0);
        let me = pid(raw[13]);
        r.alive = alive;
        r.me = me;
        r.wh = wh;
        r.at = add(center, scale([raw[0], raw[1]], mul(wh, 0.5)));
        for k in 0..N_E {
            let e = E_OFF + k * E_W;
            r.opp[k] = raw[e + 4] > 0.5 && alive;
            r.pid[k] = pid(raw[e + 14]);
        }
        r.lethal = [false; N_D];
        if self.oob {
            oob_tail(s, i, side, r, dt, &mut o[FEATS..]);
        }
        if !alive {
            return;
        }
        // 1. me
        let zone_r = raw[WORLD];
        let hist = s.self_hist.r(i);
        let (dash_cd, slash_cd) = (&mut s.self_dash_cd.r(i)[0], &mut s.self_slash_cd.r(i)[0]);
        let (dash_el, slash_el) = (&mut s.self_dash_elap.r(i)[0], &mut s.self_slash_elap.r(i)[0]);
        let (unarmed, round_t, prev_zone) = (&mut s.self_unarmed_t.r(i)[0], &mut s.round_t.r(i)[0], &mut s.prev_zone_r.r(i)[0]);
        let (prev_dash, prev_slash) = (&mut s.prev_self_dash.r(i)[0], &mut s.prev_self_slash.r(i)[0]);
        let (dashing, slashing, armed) = (raw[9] > 0.5, raw[10] > 0.5, raw[6] > 0.5);
        let cont = s.initialized.r(i)[0];
        let step = |x: f64| (dt / x) as f32;
        if !cont {
            hist.chunks_exact_mut(SELF_W).for_each(|h| h.copy_from_slice(&raw[..SELF_W]));
            *prev_zone = zone_r;
            s.initialized.r(i)[0] = true;
        } else {
            let had = hist[6] > 0.5;
            hist.copy_within(0..3 * SELF_W, SELF_W);
            hist[..SELF_W].copy_from_slice(&raw[..SELF_W]);
            *round_t = mn(*round_t + step(75.0), 1.5);
            *dash_cd = mx(*dash_cd - step(0.55), 0.0);
            *slash_cd = mx(*slash_cd - step(0.66), 0.0);
            if dashing && !*prev_dash {
                *dash_cd = 1.0;
            }
            if slashing && !*prev_slash {
                *slash_cd = 1.0;
            }
            if let Some(f) = fix {
                if f.parried.r(i)[me] {
                    *slash_cd = (0.77 / 0.66f64) as f32;
                } else if armed && !had {
                    *slash_cd = (0.09 / 0.66f64) as f32;
                }
            }
            *dash_el = if dashing { mn(*dash_el + step(0.2), 1.5) } else { 0.0 };
            *slash_el = if slashing { mn(*slash_el + step(0.2), 1.5) } else { 0.0 };
            *unarmed = if !armed { mn(*unarmed + step(3.0), 1.0) } else { 0.0 };
        }
        *prev_dash = dashing;
        *prev_slash = slashing;
        let zone_dr = clamp((*prev_zone - zone_r) * 100.0, -1.0, 1.0);
        *prev_zone = zone_r;
        o[..52].copy_from_slice(hist);
        o[52..84].copy_from_slice(&raw[RAY..RAY + 32]);
        o[84..87].copy_from_slice(&raw[WORLD..WORLD + 3]);
        o[87] = raw[WORLD + 3] * (1.0 / 6.0f64) as f32;
        let diag = norm(wh);
        let (mut wall, mut haz) = (f32::INFINITY, f32::INFINITY);
        for q in raw[RAY..RAY + 32].chunks_exact(2) {
            wall = wall.min(q[0]);
            haz = haz.min(q[1]);
        }
        let init_r = hyp([wh[0] * 0.5, wh[1] * 0.5]) + 1.0;
        let dist_z = norm(scale([raw[0] - raw[WORLD + 1], raw[1] - raw[WORLD + 2]], mul(wh, 0.5)));
        o[88..102].copy_from_slice(&[
            norm([raw[2], raw[3]]), clamp(wall * diag * 0.1, 0.0, 2.0), clamp(haz * diag * 0.1, 0.0, 2.0), clamp(dist_z * 0.05, 0.0, 2.0),
            clamp((zone_r * init_r - dist_z) * 0.05, -1.0, 2.0), yes(zone_r < 0.999), zone_dr, *dash_cd, *slash_cd, *dash_el, *slash_el, *unarmed, *round_t,
            clamp((*round_t * 75.0 - 35.0) / 10.0, 0.0, 1.0),
        ]);

        // 2. the others
        let (cd, scd, el, sel) = (s.opp_dash_cd.r(i), s.opp_slash_cd.r(i), s.opp_dash_elap.r(i), s.opp_slash_elap.r(i));
        let (pd, ps, parm, valid, oh) = (s.opp_prev_dash.r(i), s.opp_prev_slash.r(i), s.opp_armed.r(i), s.opp_hist_valid.r(i), s.opp_hist.r(i));
        if cont {
            for q in 0..6 {
                cd[q] = mx(cd[q] - step(0.55), 0.0);
                scd[q] = mx(scd[q] - step(0.66), 0.0);
            }
        }
        for k in 0..N_E {
            if !r.opp[k] {
                continue;
            }
            let (e, q) = (&raw[E_OFF + k * E_W..E_OFF + (k + 1) * E_W], r.pid[k]);
            let h = &mut oh[q * 16..(q + 1) * 16];
            let (od, os) = (e[10] > 0.5, e[11] > 0.5);
            if !valid[q] {
                h.chunks_exact_mut(4).for_each(|x| x.copy_from_slice(&e[..4]));
                valid[q] = true;
            } else {
                h.copy_within(0..12, 4);
                h[..4].copy_from_slice(&e[..4]);
                if od && !pd[q] {
                    cd[q] = 1.0;
                }
                if os && !ps[q] {
                    scd[q] = 1.0;
                }
                if let Some(f) = fix {
                    if f.parried.r(i)[q] {
                        scd[q] = (0.77 / 0.66f64) as f32;
                    } else if e[7] > 0.5 && !parm[q] {
                        scd[q] = (0.09 / 0.66f64) as f32;
                    }
                }
                el[q] = if od { mn(el[q] + step(0.2), 1.5) } else { 0.0 };
                sel[q] = if os { mn(sel[q] + step(0.2), 1.5) } else { 0.0 };
            }
            (pd[q], ps[q], parm[q]) = (od, os, e[7] > 0.5);
        }
        let (my_v, my_f) = (xy(raw, 2), xy(raw, 4));
        for k in 0..N_E {
            let (e, q) = (&raw[E_OFF + k * E_W..E_OFF + (k + 1) * E_W], r.pid[k]);
            let on = yes(r.opp[k]);
            let f = &mut o[OPP_AT + k * OPP_W..OPP_AT + (k + 1) * OPP_W];
            let at = scale([e[0], e[1]], wh);
            r.opp_at[k] = at;
            let dist = norm(at);
            let dir = mul(at, 1.0 / mx(dist, 1e-5));
            f[..14].copy_from_slice(&e[..14]);
            f[14..22].copy_from_slice(&[
                clamp(dist * 0.05, 0.0, 2.0), dir[0], dir[1], clamp(-dot0(sub([e[2], e[3]], my_v), dir), -2.0, 2.0), dot0(my_f, dir), -dot0([e[5], e[6]], dir),
                yes(dist < (1.916 + 0.3f64) as f32), yes(dist < 4.5),
            ]);
            f[22..26].copy_from_slice(&[cd[q], scd[q], el[q], sel[q]]);
            f[26..38].copy_from_slice(&oh[q * 16 + 4..(q + 1) * 16]);
            f[..38].iter_mut().for_each(|x| *x *= on);
        }

        // 3. the discs
        let (pp, pt, po, dh) = (s.disc_prev_present.r(i), s.disc_prev_tag.r(i), s.disc_prev_owner.r(i), s.disc_hist.r(i));
        let old: [f32; 192] = (&*dh).try_into().unwrap();
        let (was_here, was_tag, was_own): ([bool; 12], [f32; 12], [i32; 12]) = ((&*pp).try_into().unwrap(), (&*pt).try_into().unwrap(), (&*po).try_into().unwrap());
        for k in 0..N_D {
            let d = &raw[D_OFF + k * D_W..D_OFF + (k + 1) * D_W];
            let here = d[6] > 0.5;
            let on = yes(here);
            let own = d[8].round_ties_even() as i32;
            let j = if here { (0..N_D).find(|&j| was_here[j] && (d[11] - was_tag[j]).abs() < 1e-4 && own == was_own[j]) } else { None };
            let h = &mut dh[k * 16..(k + 1) * 16];
            h[..4].copy_from_slice(&d[..4]);
            match j {
                Some(j) => h[4..].copy_from_slice(&old[j * 16..j * 16 + 12]),
                None => (1..4).for_each(|x| h[4 * x..4 * x + 4].copy_from_slice(&d[..4])),
            }
            h.iter_mut().for_each(|x| *x *= on);
            (pp[k], pt[k], po[k]) = (here, if here { d[11] } else { -1.0 }, if here { own } else { -1 });
            let at = scale([d[0], d[1]], wh);
            let dist = norm(at);
            let dir = mul(at, 1.0 / mx(dist, 1e-5));
            let spd = norm([d[2], d[3]]);
            let lethal = here && d[10] <= 0.5 && (fix.is_some() || spd * B_VEL > LETHAL);
            (r.lethal[k], r.disc_at[k], r.owner[k]) = (lethal, at, own);
            let f = &mut o[DISC_AT + k * DISC_W..DISC_AT + (k + 1) * DISC_W];
            f[..8].copy_from_slice(&d[..8]);
            f[8..10].copy_from_slice(&d[9..11]);
            f[10..17].copy_from_slice(&[clamp(dist * 0.05, 0.0, 2.0), dir[0], dir[1], spd, yes(lethal), yes(lethal && d[7] <= 0.5), dot0(my_f, dir)]);
            f[17..29].copy_from_slice(&h[4..]);
            f[..29].iter_mut().for_each(|x| *x *= on);
        }
    }

    /// The predictions of the corrected inputs (fix): dashes, discs, and dashes into one's own disc.
    fn ahead(&mut self, w: &Walls, raw: &[f32], out: &mut [f32], fw: usize) {
        let m = self.m;
        let (fix, dashes) = self.fix.as_mut().unwrap();
        let n = m * 6;
        let mut x = Seen { pos: vec![[0.0; 2]; n], vel: vec![[0.0; 2]; n], face: vec![[0.0; 2]; n], dash: vec![false; n], here: vec![false; n], stun: vec![false; n] };
        for i in 0..m {
            let (r, raw) = (&self.rows[i], &raw[i * OBS..(i + 1) * OBS]);
            let k = i * 6 + r.me;
            (x.pos[k], x.vel[k], x.face[k]) = (r.at, mul(xy(raw, 2), P_VEL), xy(raw, 4));
            (x.dash[k], x.here[k], x.stun[k]) = (raw[9] > 0.5, r.alive && raw[12] < 0.5, raw[11] > 0.5);
            for s in 0..N_E {
                if r.opp[s] {
                    let (e, k) = (&raw[E_OFF + s * E_W..E_OFF + (s + 1) * E_W], i * 6 + r.pid[s]);
                    (x.pos[k], x.vel[k], x.face[k]) = (add(r.at, r.opp_at[s]), mul([e[2], e[3]], P_VEL), [e[5], e[6]]);
                    (x.dash[k], x.here[k], x.stun[k]) = (e[10] > 0.5, e[13] < 0.5, e[12] > 0.5);
                }
            }
        }
        let me: Vec<usize> = self.rows.iter().map(|r| r.me).collect();
        let asked = dashes.update(w, &x, &me);
        let mut left = vec![0f32; n];
        let rows = &self.rows;
        let write = |at: &[usize], cols: &[usize], o: &Played, left: &mut [f32], out: &mut [f32]| {
            for (a, &i) in at.iter().enumerate() {
                let (r, f) = (&rows[i], &mut out[i * fw..(i + 1) * fw]);
                let size = [mx(r.wh[0], 1e-4), mx(r.wh[1], 1e-4)];
                left[i * 6..(i + 1) * 6].fill(0.0);
                let part = |j: usize| cols.binary_search(&j).ok().map(|c| a * cols.len() + c).filter(|_| x.dash[i * 6 + j] && x.here[i * 6 + j]);
                for j in 0..6 {
                    if let Some(k) = part(j) {
                        left[i * 6 + j] = o.left[k];
                    }
                }
                let to = |k: usize| {
                    let e = sub(o.end[k], r.at);
                    [clamp(e[0] / size[0], -2.0, 2.0), clamp(e[1] / size[1], -2.0, 2.0)]
                };
                if let Some(k) = part(r.me) {
                    f[102..104].copy_from_slice(&to(k));
                    f[104] = clamp(o.left[k] / 0.2, 0.0, 1.0);
                    f[105] = yes(o.met[k]);
                }
                for s in 0..N_E {
                    if let (true, Some(k)) = (r.opp[s], part(r.pid[s])) {
                        let f = &mut f[OPP_AT + s * OPP_W + 38..OPP_AT + (s + 1) * OPP_W];
                        f[..2].copy_from_slice(&to(k));
                        f[2] = clamp(o.left[k] / 0.2, 0.0, 1.0);
                        f[3] = clamp(o.when[k] / 0.2, 0.0, 1.0);
                        f[4] = clamp(o.best[k] / 5.0, 0.0, 2.0);
                        f[5] = yes(o.met[k]);
                    }
                }
            }
        };
        if let Some((c, o)) = &asked {
            write(&c.at, &c.cols, o, &mut left, out);
        }
        let mut own: Vec<Own> = vec![];
        let mut traj = [[0f32; 2]; H + 1];
        for i in 0..m {
            let (r, raw) = (&rows[i], &raw[i * OBS..(i + 1) * OBS]);
            for k in 0..N_D {
                if !r.lethal[k] {
                    continue;
                }
                let d = &raw[D_OFF + k * D_W..D_OFF + (k + 1) * D_W];
                let q = r.owner[k].clamp(0, 5) as usize;
                let seen = q == r.me || (0..N_E).any(|s| r.opp[s] && r.pid[s] == q);
                let has = r.owner[k] >= 0 && seen;
                let o_pos = if seen { x.pos[i * 6 + q] } else { [0.0, 0.0] };
                let v = mul([d[2], d[3]], B_VEL);
                let f = steer(
                    w, i,
                    &Flying {
                        pos: add(r.at, r.disc_at[k]), vel: v, acc: mul([d[4], d[5]], B_VEL), phase: fix.phase.r(i)[k], age: fix.age.r(i)[k], top: fix.top.r(i)[k],
                        has, o_pos, o_vel: x.vel[i * 6 + q], o_path: &dashes.s.path.v(i)[q * (PATH + 1)..(q + 1) * (PATH + 1)], o_left: left[i * 6 + q],
                        target: r.at, recall: fix.recall.r(i)[q],
                    },
                    H, &self.slow, &mut traj,
                );
                put_disc(&mut out[i * fw..], k, &f, r.wh);
                if has && left[i * 6 + q] > 0.0 && fix.phase.r(i)[k] != THROWN && fix.aim.r(i)[k] > 0.15 {
                    let mut dv = vec![[0f32; 2]; H + 1];
                    let mut was = sub(traj[0], div(v, 60.0));
                    for (y, p) in dv.iter_mut().zip(&traj) {
                        *y = mul(sub(*p, was), 60.0);
                        was = *p;
                    }
                    for t in 1..=H {
                        if dv[t][0].abs() + dv[t][1].abs() < 1e-3 {
                            dv[t] = dv[t - 1];
                        }
                    }
                    own.push(Own { row: i, pid: q, at: traj.to_vec(), v: dv, hot: 9.0 - fix.hit.r(i)[k], aim: fix.aim.r(i)[k] });
                }
            }
        }
        if let (Some((c, _)), false) = (&asked, own.is_empty()) {
            if let Some((at, o)) = dashes.catch(w, c, &own) {
                write(&at, &c.cols, &o, &mut left, out);
            }
        }
    }

    /// The older predictions.
    fn ahead_plain(&self, w: &Walls, ai: &[i64], raw: &[f32], out: &mut [f32], fw: usize) {
        let mut g = [0isize; 2];
        for (i, r) in self.rows.iter().enumerate() {
            let raw = &raw[i * OBS..(i + 1) * OBS];
            for k in 0..N_D {
                if !r.lethal[k] {
                    continue;
                }
                let d = &raw[D_OFF + k * D_W..D_OFF + (k + 1) * D_W];
                let q = r.owner[k].clamp(0, 5) as usize;
                let slot = (0..N_E).rev().find(|&s| r.opp[s] && r.pid[s] == q);
                let o_pos = match slot {
                    Some(s) => Some(add(r.at, r.opp_at[s])),
                    None if q == r.me => Some(r.at),
                    None => None,
                };
                let home = o_pos.filter(|_| r.owner[k] >= 0 && d[9] > 0.5);
                let f = roll_disc(w, ai[i] as usize, &self.lut, add(r.at, r.disc_at[k]), mul([d[2], d[3]], B_VEL), mul([d[4], d[5]], B_VEL), home, r.at);
                put_disc(&mut out[i * fw..], k, &f, r.wh);
            }
        }
        let size = |r: &Row| [mx(r.wh[0], 1e-4), mx(r.wh[1], 1e-4)];
        for (i, r) in self.rows.iter().enumerate() {
            let raw = &raw[i * OBS..(i + 1) * OBS];
            if r.alive && raw[9] > 0.5 {
                let (e, rem, _, _, wall) = roll_dash(w, ai[i] as usize, &self.lut, r.at, mul(xy(raw, 2), P_VEL), self.fe.self_dash_elap.r(i)[0] * 0.2, r.at, &mut g);
                let (e, z) = (sub(e, r.at), size(r));
                out[i * fw + 102..i * fw + 106].copy_from_slice(&[clamp(e[0] / z[0], -2.0, 2.0), clamp(e[1] / z[1], -2.0, 2.0), clamp(rem / 0.2, 0.0, 1.0), yes(wall)]);
            }
        }
        for (i, r) in self.rows.iter().enumerate() {
            for s in 0..N_E {
                let e = &raw[i * OBS + E_OFF + s * E_W..i * OBS + E_OFF + (s + 1) * E_W];
                if r.opp[s] && e[10] > 0.5 {
                    let el = self.fe.opp_dash_elap.r(i)[r.pid[s]] * 0.2;
                    let (e, rem, when, near, wall) = roll_dash(w, ai[i] as usize, &self.lut, add(r.at, r.opp_at[s]), mul([e[2], e[3]], P_VEL), el, r.at, &mut g);
                    let (e, z, f) = (sub(e, r.at), size(r), i * fw + OPP_AT + s * OPP_W + 38);
                    out[f..f + 6].copy_from_slice(&[
                        clamp(e[0] / z[0], -2.0, 2.0), clamp(e[1] / z[1], -2.0, 2.0), clamp(rem / 0.2, 0.0, 1.0), clamp(when / 0.2, 0.0, 1.0), clamp(near / 5.0, 0.0, 2.0),
                        yes(wall),
                    ]);
                }
            }
        }
    }
}

fn put_disc(o: &mut [f32], k: usize, f: &[f32; 8], wh: V2) {
    let o = &mut o[DISC_AT + k * DISC_W + 29..DISC_AT + (k + 1) * DISC_W];
    o[..6].copy_from_slice(&f[..6]);
    o[6] = clamp(f[6] / mx(wh[0], 1e-4), -2.0, 2.0);
    o[7] = clamp(f[7] / mx(wh[1], 1e-4), -2.0, 2.0);
}

/// FeatureExtractor._oob_tail: runs for dead rows too.
fn oob_tail(s: &Fe, i: usize, side: &[f32], r: &Row, dt: f64, o: &mut [f32]) {
    let dt = dt as f32;
    let dur_new = if side[4] > 0.5 { 3.75 } else { 3.0 };
    let (t, dur) = (&mut s.self_oob_t.r(i)[0], &mut s.self_oob_dur.r(i)[0]);
    let out = side[5] > 0.5;
    if out && *t <= 0.0 {
        *dur = dur_new;
    }
    *t = if out { *t + dt } else { 0.0 };
    let left = |t: f32, d: f32| clamp(1.0 - (t - dt) / d, 0.0, 1.0);
    let mine = if out { left(*t, *dur) } else { 1.0 };
    let (ot, od) = (s.opp_oob_t.r(i), s.opp_oob_dur.r(i));
    for k in 0..N_E {
        let gone = side[6 + k] > 0.5 && r.opp[k];
        let q = r.pid[k];
        let mut l = 1.0;
        if r.opp[k] {
            if gone && ot[q] <= 0.0 {
                od[q] = dur_new;
            }
            ot[q] = if gone { ot[q] + dt } else { 0.0 };
            if gone {
                l = left(ot[q], od[q]);
            }
        }
        o[7 + 2 * k] = yes(gone);
        o[8 + 2 * k] = l * yes(r.opp[k]);
    }
    o[0] = side[4];
    o[1..5].copy_from_slice(&side[..4]);
    o[5] = yes(out);
    o[6] = mine;
}

fn list<T: Element + Copy>(d: &Bound<'_, PyDict>, name: &str) -> PyResult<Vec<T>> {
    let x = d.get_item(name)?.ok_or_else(|| PyValueError::new_err(format!("no array {name}")))?;
    let a = x.downcast::<PyArrayDyn<T>>().map_err(|_| PyValueError::new_err(format!("{name}: not an array of the expected type")))?;
    Ok(a.readonly().as_slice()?.to_vec())
}

#[pymethods]
impl AllenInputs {
    /// fe, fix, dashes, rec: vars() of the Python objects whose arrays are used in place. path: the AllenPath of the LiveMap (with fix);
    /// stack: vars() of physics._WallStack (without). lut: the tables of physics.py by name.
    #[new]
    #[pyo3(signature = (m, dt, oob, fe, lut, fix=None, dashes=None, rec=None, path=None, stack=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        m: usize, dt: f64, oob: bool, fe: &Bound<'_, PyDict>, lut: &Bound<'_, PyDict>, fix: Option<&Bound<'_, PyDict>>, dashes: Option<&Bound<'_, PyDict>>,
        rec: Option<&Bound<'_, PyDict>>, path: Option<Py<AllenPath>>, stack: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let t = |n: &str| list::<f32>(lut, n);
        let wide = |x: Vec<f32>| x.into_iter().map(|v| v as f64).collect::<Vec<f64>>();
        let s = t("dash_s")?;
        let lut = Lut {
            free_v: t("free_v")?, free_s: t("free_s")?, post_free_v: t("post_free_v")?, post_free_s: t("post_free_s")?, throw_v: t("throw_v")?, throw_s: t("throw_s")?,
            post_throw_v: t("post_throw_v")?, post_throw_s: t("post_throw_s")?, dash_t: wide(t("dash_t")?), dash_v: t("dash_v")?.into_iter().map(|v| -(v as f64)).collect(),
            dash_end: s[s.len() - 1], dash_s: wide(s[1..].to_vec()),
        };
        let fix = match (fix, dashes) {
            (Some(f), Some(d)) => {
                let ticks = (dt * 60.0).round_ties_even() as usize;
                if ticks != 2 {
                    return Err(PyValueError::new_err("AllenInputs: two ticks a decision"));
                }
                Some((Fix::new(f, m)?, Dash::new(DashSt::new(d, m)?, m, ticks)))
            }
            _ => None,
        };
        let still = match stack {
            None => None,
            Some(d) => {
                let f = ["seg_a", "seg_dir", "seg_n", "seg_aabb", "cir_c", "seg_len", "cir_r"];
                let mut v = vec![];
                for n in f {
                    v.push(list::<f32>(d, n)?);
                }
                let shape = |n: &str| -> PyResult<(usize, usize)> { d.get_item(n)?.unwrap().getattr("shape")?.extract() };
                let ((maps, s), (_, c)) = (shape("seg_len")?, shape("cir_r")?);
                Some(Still {
                    s, c, f: v.try_into().unwrap(), b: [list::<bool>(d, "seg_inter")?, list::<bool>(d, "cir_inter")?], ai: (0..maps as i64).collect(),
                    map: Fixed { portal: vec![], n_portal: 0, has_portal: vec![false; maps], thick: 0.0, floors: (0..maps).map(|_| None).collect(), real: vec![] },
                })
            }
        };
        if fix.is_some() != path.is_some() || fix.is_some() == still.is_some() {
            return Err(PyValueError::new_err("AllenInputs: the corrected inputs want the live map, the others the walls"));
        }
        Ok(Self {
            m, dt, oob, fe: Fe::new(fe, m)?, fix, rec: rec.map(|r| Rec::new(r, m)).transpose()?, path, still, lut,
            slow: (0..=H).map(|n| 4.5 * (1.0 - 0.817f64.powf(n as f64))).collect(), rows: vec![Row::default(); m],
        })
    }

    /// Rows that start anew: only what is not in the Python arrays.
    fn reset(&mut self, mask: PyReadonlyArray1<bool>) {
        if let Some((_, d)) = self.fix.as_mut() {
            for (i, m) in mask.as_array().iter().enumerate() {
                if *m {
                    d.guess.has[i * 6..(i + 1) * 6].fill(false);
                }
            }
        }
    }

    /// FeatureExtractor.transform -> (inputs, the corrected obs, the recall inputs, can_slash, can_throw), the last four only with fix
    #[pyo3(signature = (obs, wh, alive, ai, centers, side, held=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn transform<'py>(
        &mut self, py: Python<'py>, obs: PyReadonlyArray2<f32>, wh: PyReadonlyArray2<f32>, alive: PyReadonlyArray1<bool>, ai: PyReadonlyArray1<i64>,
        centers: PyReadonlyArray2<f32>, side: PyReadonlyArray2<f32>, held: Option<PyReadonlyArray1<bool>>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Option<(Bound<'py, PyArray2<f32>>, Option<Bound<'py, PyArray2<f32>>>, Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<bool>>)>)> {
        let m = self.m;
        let fw = if self.oob { FEATS + TAIL } else { FEATS };
        let (obs, wh, alive, ai, centers, side) = (obs.as_slice()?, v2(wh.as_slice()?), alive.as_slice()?, ai.as_slice()?, v2(centers.as_slice()?), side.as_slice()?);
        if obs.len() != m * OBS || wh.len() != m || alive.len() != m || ai.len() != m || centers.len() != m || side.len() != m * SIDE {
            return Err(PyValueError::new_err("AllenInputs: rows"));
        }
        let mut out = vec![0f32; m * fw];
        if self.fix.is_none() {
            for i in 0..m {
                self.row(i, &obs[i * OBS..(i + 1) * OBS], wh[i], centers[i], alive[i], &side[i * SIDE..(i + 1) * SIDE], &mut out[i * fw..(i + 1) * fw]);
            }
            let still = self.still.take().unwrap();
            self.ahead_plain(&still.walls(), ai, obs, &mut out, fw);
            self.still = Some(still);
            self.dead_rows(alive, &mut out, fw);
            return Ok((Array2::from_shape_vec((m, fw), out).unwrap().into_pyarray(py), None));
        }
        let mut raw = obs.to_vec();
        let mut rec = vec![0f32; if self.rec.is_some() { m * REC_W } else { 0 }];
        let held = held.as_ref().map(|h| h.as_slice()).transpose()?;
        let ticks = self.dt * 60.0;
        for i in 0..m {
            let x = &mut raw[i * OBS..(i + 1) * OBS];
            let f = &self.fix.as_ref().unwrap().0;
            let me = fix_row(f, i, x, wh[i], alive[i], ticks);
            if let Some(r) = &self.rec {
                let held = held.is_some_and(|h| h[i]);
                recall_row(r, i, x, held, wh[i], alive[i], self.dt, Some((f.pull.r(i), f.pull_ok.r(i))), &mut rec[i * REC_W..(i + 1) * REC_W]);
                let t = f.recall.r(i);
                t.copy_from_slice(r.opp_t.r(i));
                t[me] = r.t_rec.r(i)[0];
            }
            self.row(i, &raw[i * OBS..(i + 1) * OBS], wh[i], centers[i], alive[i], &side[i * SIDE..(i + 1) * SIDE], &mut out[i * fw..(i + 1) * fw]);
        }
        let path = self.path.as_ref().unwrap().clone_ref(py);
        let path = path.borrow(py);
        crate::allen_walls!(path, py, w);
        self.ahead(&w, &raw, &mut out, fw);
        self.dead_rows(alive, &mut out, fw);
        let (mut slash, mut throw) = (vec![false; m], vec![false; m]);
        for i in 0..m {
            let x = &raw[i * OBS..];
            let free = alive[i] && self.fe.self_slash_cd.r(i)[0] * 0.66 <= 0.001 && x[11] < 0.5 && x[12] < 0.5;
            slash[i] = free && x[7] < 0.5;
            throw[i] = free && x[6] > 0.5 && !self.rec.as_ref().is_some_and(|r| r.dead.r(i)[0]);
        }
        let rec = if self.rec.is_some() { Some(Array2::from_shape_vec((m, REC_W), rec).unwrap().into_pyarray(py)) } else { None };
        Ok((
            Array2::from_shape_vec((m, fw), out).unwrap().into_pyarray(py),
            Some((Array2::from_shape_vec((m, OBS), raw).unwrap().into_pyarray(py), rec, slash.into_pyarray(py), throw.into_pyarray(py))),
        ))
    }
}

impl AllenInputs {
    fn dead_rows(&self, alive: &[bool], out: &mut [f32], fw: usize) {
        for (i, a) in alive.iter().enumerate() {
            if !a {
                out[i * fw..(i + 1) * fw].fill(0.0);
            }
        }
    }
}

/// A RecallTracker on its own (opponents with the older inputs).
#[pyclass]
pub struct AllenRecall {
    s: Rec,
    m: usize,
    dt: f64,
}

#[pymethods]
impl AllenRecall {
    #[new]
    fn new(m: usize, dt: f64, rec: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(Self { s: Rec::new(rec, m)?, m, dt })
    }

    /// RecallTracker.update without fix
    fn update<'py>(
        &self, py: Python<'py>, raw: PyReadonlyArray2<f32>, held: PyReadonlyArray1<bool>, wh: PyReadonlyArray2<f32>, alive: PyReadonlyArray1<bool>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (raw, held, wh, alive) = (raw.as_slice()?, held.as_slice()?, v2(wh.as_slice()?), alive.as_slice()?);
        if raw.len() != self.m * OBS || held.len() != self.m || wh.len() != self.m || alive.len() != self.m {
            return Err(PyValueError::new_err("AllenRecall: rows"));
        }
        let mut out = vec![0f32; self.m * REC_W];
        for (i, o) in out.chunks_exact_mut(REC_W).enumerate() {
            recall_row(&self.s, i, &raw[i * OBS..(i + 1) * OBS], held[i], wh[i], alive[i], self.dt, None, o);
        }
        Ok(Array2::from_shape_vec((self.m, REC_W), out).unwrap().into_pyarray(py))
    }
}
