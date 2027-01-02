//! Rust port of the predictions behind `--true-inputs`: `allen_bot/dashpath.py` (`_run`), `allen_bot/inputfix.py`
//! (`rollout_steered`) and what they ask of `allen_bot/livemap.py` (`cast`, `through_portal`, `over_hazard`, `about_to_fall`).
//! Training only: the match bot keeps the numpy code, `allen_bot/test_fastpath.py` holds the two to the same bits.
//!
//! Every line follows numpy's own rounding: float32 throughout, and float64 exactly where numpy goes there (a Python float times a
//! bool array, or an int/float choice by `np.where`), rounded back where numpy stores it. No fused multiply-adds except in `cos32`.
//! The loops run in numpy's order (tick, player, row), because a few conditions look at the whole batch.

use numpy::ndarray::{Array2, Array3, Array4};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArray4,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

extern "C" {
    pub(crate) fn powf(x: f32, y: f32) -> f32;
    #[cfg_attr(windows, link_name = "_hypotf")] // the Windows C library exports it under this name only
    pub(crate) fn hypotf(x: f32, y: f32) -> f32;
}

pub(crate) const WS: f64 = 1.7556;
pub(crate) const DT64: f64 = 0.0166660007;
pub(crate) const DT: f32 = DT64 as f32;
pub(crate) const PLAYER_R: f64 = 0.5;
pub(crate) const SPEED: f64 = 40.0 / WS;
pub(crate) const DASH_FORCE: f32 = (660.0 / WS) as f32;
pub(crate) const DUR: f64 = 0.20;
pub(crate) const COLLIDE_EPS: f32 = (0.01 / WS) as f32;
pub(crate) const DM: f32 = (1.0 - 11.0 * DT64) as f32;
const PUSH_WS: f32 = (500.0 / WS * WS) as f32;
const KICK_D: f32 = (2.5 / WS) as f32;
const TOUCH: f64 = 2.0 * PLAYER_R - 0.01375 / WS;
pub(crate) const CATCH_R: f64 = 2.1755 / WS;
const CAST_CATCH_R: f32 = (1.95 / WS) as f32;
const SLIDE: f32 = 9.0;
pub(crate) const PATH: usize = 30;
pub(crate) const PI_2: f32 = (0.5 * std::f64::consts::PI) as f32;
const RES: f32 = 0.1;

pub(crate) const DISC_MASS: f64 = 0.6;
pub(crate) const DISC_DM: f32 = (1.0 - 2.8 * DT64) as f32;
pub(crate) const DISC_R: f64 = 0.5 / WS;
pub(crate) const RESTITUTION: f32 = 0.8;
pub(crate) const DAMP_SPD: f32 = (15.0 / WS) as f32;
pub(crate) const DROP_SPD: f32 = (10.0 / WS) as f32;
pub(crate) const BASE_LIMIT: f32 = (45.0 / WS) as f32;
pub(crate) const STALL_EPS: f32 = (0.001 / WS) as f32;
const LETHAL_R: f32 = (1.46 / WS) as f32;
pub(crate) const KICK64: f64 = 190.0 / WS / DISC_MASS * DT64;
pub(crate) const DZ: f64 = 0.5 / WS;
const PORTAL_R: f64 = 0.7125 / WS;
const RELIFT: f32 = (22.5 / WS) as f32;
const FREE_K: f64 = 1.0 - DT64 * 20.0;
const STEP: usize = 2;
pub(crate) const FREE: i8 = 0;
pub(crate) const THROWN: i8 = 1;
pub(crate) const BACK: i8 = 2;
const DROPPED: i8 = 3;

pub(crate) type V2 = [f32; 2];

/// numpy's float32 cosine (SIMD `loops_trigonometric`): Cody-Waite reduction and two short polynomials, all fused.
#[inline]
pub(crate) fn cos32(x: f32) -> f32 {
    let magic = f32::from_bits(0x4B40_0000); // 1.5 * 2^23
    let q = (x * f32::from_bits(0x3F22_F983) + magic) - magic;
    let mut r = q.mul_add(f32::from_bits(0xBFC9_0FD8), x); // -0x1.921fb0p+00
    r = q.mul_add(f32::from_bits(0xB4A8_885A), r); // -0x1.5110b4p-22
    r = q.mul_add(f32::from_bits(0xA7C2_34C4), r); // -0x1.846988p-48
    let r2 = r * r;
    let i = (q as i32) + 1; // cosine: one quadrant on
    let v = if i & 1 != 0 {
        let mut c = f32::from_bits(0x37CC_730B).mul_add(r2, f32::from_bits(0xBAB6_036E));
        c = c.mul_add(r2, f32::from_bits(0x3D2A_AA9E));
        c = c.mul_add(r2, -0.5);
        c.mul_add(r2, 1.0)
    } else {
        let mut s = f32::from_bits(0x363E_9DDE).mul_add(r2, f32::from_bits(0xB950_35DD));
        s = s.mul_add(r2, f32::from_bits(0x3C08_88CD));
        s = s.mul_add(r2, f32::from_bits(0xBE2A_AAAB));
        s = s.mul_add(r2, 0.0);
        s.mul_add(r, r)
    };
    if i & 2 != 0 {
        -v
    } else {
        v
    }
}

#[inline]
pub(crate) fn add(a: V2, b: V2) -> V2 {
    [a[0] + b[0], a[1] + b[1]]
}
#[inline]
pub(crate) fn sub(a: V2, b: V2) -> V2 {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline]
pub(crate) fn mul(a: V2, k: f32) -> V2 {
    [a[0] * k, a[1] * k]
}
#[inline]
pub(crate) fn div(a: V2, k: f32) -> V2 {
    [a[0] / k, a[1] / k]
}
#[inline]
fn dot(a: V2, b: V2) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}
#[inline]
pub(crate) fn norm(a: V2) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
pub(crate) fn unit(a: V2) -> V2 {
    div(a, norm(a).max(1e-6))
}
#[inline]
fn mirror(v: V2, n: V2) -> V2 {
    let d = 2.0 * dot(v, n);
    [v[0] - d * n[0], v[1] - d * n[1]]
}
#[inline]
fn clip(x: f32, a: f32, b: f32) -> f32 {
    x.max(a).min(b)
}
/// recall.pull
#[inline]
pub(crate) fn pull(t: f32) -> f32 {
    clip(0.8 - unsafe { powf(1.0 - (t / 4.0).min(1.0), 4.0) }, 0.0, 1.0)
}
/// ObsFix.throw_s
#[inline]
pub(crate) fn throw_s(top: f32) -> f32 {
    0.45 - 0.15 * clip(2.0 * ((top / BASE_LIMIT).max(1.0).sqrt() - 1.0), 0.0, 1.0)
}

pub(crate) struct Floor {
    ox: f32,
    oy: f32,
    w: i64,
    h: i64,
    floor: Vec<bool>,
    wall: Vec<bool>,
}

/// The walls of one row (padded, as `_WallStack` keeps them).
pub(crate) struct Walls<'a> {
    pub(crate) s: usize,
    pub(crate) c: usize,
    pub(crate) seg_a: &'a [f32],
    pub(crate) seg_dir: &'a [f32],
    pub(crate) seg_len: &'a [f32],
    pub(crate) seg_n: &'a [f32],
    pub(crate) seg_inter: &'a [bool],
    pub(crate) aabb: &'a [f32],
    pub(crate) cir_c: &'a [f32],
    pub(crate) cir_r: &'a [f32],
    pub(crate) cir_inter: &'a [bool],
    pub(crate) ai: &'a [i64],
    pub(crate) exact: &'a [bool], // LiveMap.exact; empty = nobody
    pub(crate) map: &'a Fixed,
    pub(crate) cut: bool, // a `Nearby`: aabb and cir_box are those of the walls nearby only, `pick` says which lines and circles they belong to
    pub(crate) cir_box: &'a [f32],
    pub(crate) pick: [&'a [u32]; 2],
}

/// The walls of one row that a body can meet which stays inside a box, in their order: a cast looks at every wall it is given. Only their boxes are copied and where they
/// stand in the lists of the row (Speed 47): a cast reads the rest of the few whose box it touches.
#[derive(Default)]
pub(crate) struct Nearby {
    boxes: [Vec<f32>; 2], // lines, circles: x from, x to, y from, y to
    pick: [Vec<u32>; 2],
    ai: [i64; 1],
    exact: [bool; 1],
}

impl Nearby {
    /// Everything within `far` of p to each side. `far` has to cover the way, the body and the padding of a cast.
    pub(crate) fn take(&mut self, w: &Walls, row: usize, p: V2, far: f32) {
        let me = [p[0] - far, p[0] + far, p[1] - far, p[1] + far];
        self.boxes.iter_mut().for_each(|v| v.clear());
        self.pick.iter_mut().for_each(|v| v.clear());
        let ([lines, circles], [which, whose]) = (&mut self.boxes, &mut self.pick);
        w.lines(row, me, |i| {
            lines.extend_from_slice(&w.aabb[4 * i..4 * i + 4]);
            which.push(i as u32);
        });
        w.circles(row, me, |i| {
            let (x, y, r) = (w.cir_c[2 * i], w.cir_c[2 * i + 1], w.cir_r[i]);
            circles.extend_from_slice(&[x - r, x + r, y - r, y + r]);
            whose.push(i as u32);
        });
        self.ai[0] = w.ai[row];
        self.exact[0] = w.exact(row);
    }

    /// One row, number 0. w: the walls they were taken from
    pub(crate) fn walls<'a>(&'a self, w: &Walls<'a>) -> Walls<'a> {
        Walls { aabb: &self.boxes[0], cir_box: &self.boxes[1], pick: [&self.pick[0], &self.pick[1]], ai: &self.ai, exact: &self.exact, cut: true, ..*w }
    }
}

pub(crate) struct Fixed {
    pub(crate) portal: Vec<[f32; 10]>,
    pub(crate) n_portal: usize,
    pub(crate) has_portal: Vec<bool>,
    pub(crate) thick: f64,
    pub(crate) floors: Vec<Option<Floor>>,
    pub(crate) real: Vec<(usize, usize)>, // per map: how many lines and circles come before the filling; empty = not known
    pub(crate) index: Vec<Index>, // per map: where to look for them; empty = not built
}

/// Which lines and circles of a map can touch a box, without asking each (up to 636 and 626 on our maps; Speed 45). Width and height are cut into `BINS` places. Four tables say
/// for every place who ends there or later, who begins there or sooner (x), and the same for y, a bit for each: who is in all four may touch the box, nobody else does. The place
/// of a number never falls when the number grows, so nobody is missed by rounding. What moves (gates) is in every table.
pub(crate) struct Index {
    from: V2,
    per: V2, // places per unit
    lines: usize, // words of 64 lines; those of the circles follow
    words: usize,
    bits: Vec<u64>, // table, place, word
}
const BINS: usize = 128;
const FAR: f32 = 1e8; // broken pots stand at 1e9 (livemap.GONE): who looks that far asks everybody

impl Index {
    /// boxes: x from, x to, y from, y to of every line and every circle; None = it moves
    fn new(lines: &[Option<[f32; 4]>], circles: &[Option<[f32; 4]>]) -> Self {
        let all = || lines.iter().chain(circles).flatten();
        let end = |k: usize, f: fn(f32, f32) -> f32, z: f32| all().map(|q| q[k]).fold(z, f);
        let from = [end(0, f32::min, 1e6), end(2, f32::min, 1e6)];
        let per = [(1, 0), (3, 1)].map(|(k, a)| BINS as f32 / (end(k, f32::max, -1e6) - from[a]).max(1.0));
        let (wl, wc) = (lines.len().div_ceil(64), circles.len().div_ceil(64));
        let mut x = Index { from, per, lines: wl, words: wl + wc, bits: vec![0; 4 * BINS * (wl + wc)] };
        for (i, q) in lines.iter().enumerate().chain(circles.iter().enumerate().map(|(i, q)| (64 * wl + i, q))) {
            let on = match q {
                None => [(0, BINS); 4],
                Some(q) => [(0, x.place(0, q[1]) + 1), (x.place(0, q[0]), BINS), (0, x.place(1, q[3]) + 1), (x.place(1, q[2]), BINS)],
            };
            for (t, (a, b)) in on.into_iter().enumerate() {
                for p in a..b {
                    x.bits[(t * BINS + p) * x.words + i / 64] |= 1 << (i % 64);
                }
            }
        }
        x
    }

    #[inline(always)]
    fn place(&self, axis: usize, v: f32) -> usize {
        (((v - self.from[axis]) * self.per[axis]) as usize).min(BINS - 1) // below zero and what is not a number: 0
    }

    /// The four rows of words for this box
    #[inline(always)]
    fn rows(&self, [x0, x1, y0, y1]: [f32; 4]) -> [&[u64]; 4] {
        let row = |t: usize, p: usize| &self.bits[(t * BINS + p) * self.words..][..self.words];
        [row(0, self.place(0, x0)), row(1, self.place(0, x1)), row(2, self.place(1, y0)), row(3, self.place(1, y1))]
    }
}

/// Which boxes (x from, x to, y from, y to) touch the box `me`: bit k for box k of at most 64. Four at a time: most walls are nowhere near a ray, and asking one by one took
/// longer than all the rest of a cast (Speed 45).
#[inline(always)]
fn touching(boxes: &[f32], me: [f32; 4]) -> u64 {
    let mut m = 0u64;
    let fours = boxes.chunks_exact(16);
    let (rest, from) = (fours.remainder(), boxes.len() / 16 * 4);
    for (j, q) in fours.enumerate() {
        m |= (unsafe { four(q.as_ptr(), me) } as u64) << (4 * j);
    }
    for (j, q) in rest.chunks_exact(4).enumerate() {
        m |= (((q[1] >= me[0]) & (q[0] <= me[1]) & (q[3] >= me[2]) & (q[2] <= me[3])) as u64) << (from + j);
    }
    m
}

/// `touching` for the four boxes (16 numbers) at q
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn four(q: *const f32, me: [f32; 4]) -> u32 {
    use std::arch::aarch64::*;
    let v = vld4q_f32(q);
    let x = vandq_u32(vcgeq_f32(v.1, vdupq_n_f32(me[0])), vcleq_f32(v.0, vdupq_n_f32(me[1])));
    let y = vandq_u32(vcgeq_f32(v.3, vdupq_n_f32(me[2])), vcleq_f32(v.2, vdupq_n_f32(me[3])));
    vaddvq_u32(vandq_u32(vandq_u32(x, y), vld1q_u32([1u32, 2, 4, 8].as_ptr())))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn four(q: *const f32, me: [f32; 4]) -> u32 {
    use std::arch::x86_64::*;
    // x from <= x1, -(x to) <= -x0, ...: one comparison for a whole box; turning the sign of both sides changes no answer, and what is not a number touches nothing
    let (turn, lim) = (_mm_setr_ps(0.0, -0.0, 0.0, -0.0), _mm_setr_ps(me[1], -me[0], me[3], -me[2]));
    let one = |k: usize| _mm_castps_si128(_mm_cmple_ps(_mm_xor_ps(_mm_loadu_ps(q.add(4 * k)), turn), lim));
    let all = _mm_packs_epi16(_mm_packs_epi32(one(0), one(1)), _mm_packs_epi32(one(2), one(3)));
    _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(all, _mm_set1_epi32(-1)))) as u32
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
unsafe fn four(q: *const f32, me: [f32; 4]) -> u32 {
    let q = std::slice::from_raw_parts(q, 16);
    (0..4).map(|k| (((q[4 * k + 1] >= me[0]) & (q[4 * k] <= me[1]) & (q[4 * k + 3] >= me[2]) & (q[4 * k + 2] <= me[3])) as u32) << k).sum()
}

/// The places of the bits that are set, in order.
struct Bits(u64);

impl Iterator for Bits {
    type Item = usize;
    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        let k = self.0.trailing_zeros();
        self.0 &= self.0.wrapping_sub(1);
        (k < 64).then_some(k as usize)
    }
}

pub(crate) struct Hit {
    pub(crate) hit: bool,
    pub(crate) t: f32,
    pub(crate) n: V2,
    pub(crate) inter: bool,
}

impl Walls<'_> {
    /// How many lines and circles this row has, and the index of its map
    #[inline(always)]
    fn stock(&self, row: usize, me: [f32; 4]) -> ((usize, usize), Option<&Index>) {
        let map = self.ai[row] as usize;
        let near = (me[0] > -FAR) & (me[1] < FAR) & (me[2] > -FAR) & (me[3] < FAR);
        (self.map.real.get(map).copied().unwrap_or((self.s, self.c)), self.map.index.get(map).filter(|_| near))
    }

    /// Of a `Nearby`: the lines (0) or circles (1) whose box touches `me`, as they are counted in the whole lists
    #[inline(always)]
    fn nearby(&self, what: usize, boxes: &[f32], me: [f32; 4], mut each: impl FnMut(usize)) {
        for (q, p) in boxes.chunks(4 * 64).zip(self.pick[what].chunks(64)) {
            Bits(touching(q, me)).for_each(|j| each(p[j] as usize));
        }
    }

    /// Every line of this row whose box touches `me` (x from, x to, y from, y to), in their order
    #[inline(always)]
    fn lines(&self, row: usize, me: [f32; 4], mut each: impl FnMut(usize)) {
        if self.cut {
            return self.nearby(0, self.aabb, me, each);
        }
        let (real, index) = self.stock(row, me);
        let b = row * self.s;
        if let Some(x) = index {
            let [p, q, r, s] = x.rows(me).map(|w| &w[..x.lines]);
            for k in 0..x.lines {
                for i in Bits(p[k] & q[k] & r[k] & s[k]).map(|j| b + 64 * k + j) {
                    let q = &self.aabb[4 * i..4 * i + 4];
                    if (q[1] >= me[0]) & (q[0] <= me[1]) & (q[3] >= me[2]) & (q[2] <= me[3]) {
                        each(i);
                    }
                }
            }
            return;
        }
        for (k, q) in self.aabb[4 * b..4 * (b + real.0)].chunks(4 * 64).enumerate() {
            Bits(touching(q, me)).for_each(|j| each(b + 64 * k + j));
        }
    }

    /// And every circle
    #[inline(always)]
    fn circles(&self, row: usize, me: [f32; 4], mut each: impl FnMut(usize)) {
        if self.cut {
            return self.nearby(1, self.cir_box, me, each);
        }
        let (real, index) = self.stock(row, me);
        let b = row * self.c;
        let mut ask = |i: usize| {
            let (q, r) = (&self.cir_c[2 * i..2 * i + 2], self.cir_r[i]);
            if (q[0] + r >= me[0]) & (q[0] - r <= me[1]) & (q[1] + r >= me[2]) & (q[1] - r <= me[3]) {
                each(i);
            }
        };
        if let Some(x) = index {
            let [p, q, r, s] = x.rows(me).map(|w| &w[x.lines..]);
            for k in 0..x.words - x.lines {
                Bits(p[k] & q[k] & r[k] & s[k]).for_each(|j| ask(b + 64 * k + j));
            }
            return;
        }
        (b..b + real.1).for_each(ask);
    }

    /// physics._stack_circle_cast for one query. Of equally near ones the last counts, as after numpy's stable sort.
    pub(crate) fn cast(&self, row: usize, o: V2, d: V2, max_dist: f32, radius: f64) -> Hit {
        let (r, pad) = (radius as f32, (radius + 1e-3) as f32);
        let r_eps = (radius - 1e-4) as f32;
        let e = [o[0] + d[0] * max_dist, o[1] + d[1] * max_dist];
        let (x0, x1) = (o[0].min(e[0]) - pad, o[0].max(e[0]) + pad);
        let (y0, y1) = (o[1].min(e[1]) - pad, o[1].max(e[1]) + pad);
        let mut best = Hit { hit: false, t: f32::INFINITY, n: [0.0, 0.0], inter: false };
        let me = [x0, x1, y0, y1];
        self.lines(row, me, |i| {
            let sa = [self.seg_a[2 * i], self.seg_a[2 * i + 1]];
            let sn = [self.seg_n[2 * i], self.seg_n[2 * i + 1]];
            let base_sd = (o[0] - sa[0]) * sn[0] + (o[1] - sa[1]) * sn[1];
            let base_den = d[0] * sn[0] + d[1] * sn[1];
            let sign = if base_sd >= 0.0 { 1.0f32 } else { -1.0 };
            let (sd, den) = (base_sd * sign, base_den * sign);
            if !((sd >= r_eps) & (den < -1e-6)) {
                return;
            }
            let t = ((r - sd) / den).max(0.0);
            if !(t <= max_dist) {
                return;
            }
            let (cx, cy) = (o[0] + d[0] * t, o[1] + d[1] * t);
            let proj = (cx - sa[0]) * self.seg_dir[2 * i] + (cy - sa[1]) * self.seg_dir[2 * i + 1];
            if (proj >= 0.0) & (proj <= self.seg_len[i]) & (t <= best.t) {
                best = Hit { hit: true, t, n: [sn[0] * sign, sn[1] * sign], inter: self.seg_inter[i] };
            }
        });
        let lim = max_dist.min(best.t);
        let mut round: Option<(f32, usize)> = None;
        self.circles(row, me, |i| {
            let (q, cr) = (&self.cir_c[2 * i..2 * i + 2], self.cir_r[i]);
            let rs = r + cr;
            let rs2 = rs * rs;
            let inner = (rs - 1e-4).max(0.0);
            let oc = [o[0] - q[0], o[1] - q[1]];
            let oc2 = oc[0] * oc[0] + oc[1] * oc[1];
            let bb = oc[0] * d[0] + oc[1] * d[1];
            if !((oc2 >= inner * inner) & (bb < 0.0)) {
                return;
            }
            let flush = oc2 <= rs2;
            let disc = bb * bb - (oc2 - rs2);
            if !(flush | (disc >= 0.0)) {
                return;
            }
            let t = if flush { 0.0 } else { -bb - disc.max(0.0).sqrt() };
            if (t >= 0.0) & (t <= lim) & round.map_or(true, |x| t <= x.0) {
                round = Some((t, i));
            }
        });
        if let Some((t, i)) = round {
            let nd = [o[0] + d[0] * t - self.cir_c[2 * i], o[1] + d[1] * t - self.cir_c[2 * i + 1]];
            let l = unsafe { hypotf(nd[0], nd[1]) };
            let n = if l > 1e-6 { div(nd, l.max(1e-6)) } else { [-d[0], -d[1]] };
            best = Hit { hit: true, t, n, inter: self.cir_inter[i] };
        }
        best
    }

    pub(crate) fn exact(&self, row: usize) -> bool {
        self.exact.get(row).copied().unwrap_or(false)
    }

    /// LiveMap._round for one body.
    fn round(a: V2, b: V2, h: V2, r: f64) -> bool {
        let gap = |p: V2| [(p[0].abs() - h[0]).max(0.0), (p[1].abs() - h[1]).max(0.0)];
        let far2 = |p: V2| p[0] * p[0] + p[1] * p[1];
        let mut d = sub(b, a);
        let (mut near, mut far) = (f32::NEG_INFINITY, f32::INFINITY);
        for x in 0..2 {
            if d[x].abs() < 1e-7 {
                d[x] = 1e-7;
            }
            let (t0, t1) = ((-h[x] - a[x]) / d[x], (h[x] - a[x]) / d[x]);
            near = near.max(t0.min(t1));
            far = far.min(t0.max(t1));
        }
        let r2 = r as f32 * r as f32;
        let mut hit = (near <= far && far >= 0.0 && near <= 1.0) || far2(gap(b)) <= r2;
        for (sx, sy) in [(1.0f32, 1.0f32), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let c = [h[0] * sx - a[0], h[1] * sy - a[1]];
            let t = clip((c[0] * d[0] + c[1] * d[1]) / far2(d), 0.0, 1.0);
            hit |= far2([c[0] - d[0] * t, c[1] - d[1] * t]) <= r2;
        }
        hit && far2(gap(a)) > r2
    }

    /// LiveMap.through_portal for one body.
    fn portal(&self, row: usize, p0: V2, p1: V2, r: f64, r_out: f64) -> Option<V2> {
        let a = self.ai[row] as usize;
        if !self.map.has_portal[a] {
            return None;
        }
        let np = self.map.n_portal;
        for g in &self.map.portal[a * np..(a + 1) * np] {
            let (c, s) = (g[4], g[5]);
            let (a, b) = (sub(p0, [g[0], g[1]]), sub(p1, [g[0], g[1]]));
            let a = [a[0] * c + a[1] * s, a[1] * c - a[0] * s];
            let b = [b[0] * c + b[1] * s, b[1] * c - b[0] * s];
            let (mut near, mut far) = (f32::NEG_INFINITY, f32::INFINITY);
            for x in 0..2 {
                let h = g[2 + x] + r as f32;
                let mut d = b[x] - a[x];
                if d.abs() < 1e-7 {
                    d = 1e-7;
                }
                let (t0, t1) = ((-h - a[x]) / d, (h - a[x]) / d);
                near = near.max(t0.min(t1));
                far = far.min(t0.max(t1));
            }
            let meets = if self.exact(row) { Self::round(a, b, [g[2], g[3]], r) } else { (near <= far) & (near >= 0.0) & (near <= 1.0) };
            if meets {
                let k = (r_out + self.map.thick) as f32;
                return Some([g[6] + g[8] * k, g[7] + g[9] * k]);
            }
        }
        None
    }

    /// LiveMap._around for one body: bits of the 9 points that are off the floor, and in a wall.
    fn around(&self, row: usize, p: V2, r: f64) -> ([bool; 9], [bool; 9]) {
        let (mut off, mut wall) = ([false; 9], [false; 9]);
        if let Some(f) = &self.map.floors[self.ai[row] as usize] {
            let k = (r * 0.5f64.sqrt()) as f32;
            let (up, r) = ((1.25 * r) as f32, r as f32);
            let dx = [0.0, 0.0, k, r, k, 0.0, -k, -r, -k];
            let dy = [0.0, up, k, 0.0, -k, -r, -k, 0.0, k];
            for i in 0..9 {
                let cx = ((p[0] + dx[i] - f.ox) / RES) as i64;
                let cy = ((p[1] + dy[i] - f.oy) / RES) as i64;
                if cx >= 0 && cy >= 0 && cx < f.w && cy < f.h {
                    let q = (cy * f.w + cx) as usize;
                    off[i] = !f.floor[q];
                    wall[i] = f.wall[q];
                }
            }
        }
        (off, wall)
    }

    fn count(off: &[bool; 9], wall: &[bool; 9]) -> usize {
        off.iter().filter(|x| **x).count() + if off[0] { wall[1..].iter().filter(|x| **x).count() } else { 0 }
    }

    pub(crate) fn over_hazard(&self, row: usize, p: V2) -> bool {
        if let Some(f) = &self.map.floors[self.ai[row] as usize] {
            // more than 8 of 9 points, or walls that only count when the middle one is off the floor: with floor under the middle it is never true
            let (cx, cy) = (((p[0] + 0.0 - f.ox) / RES) as i64, ((p[1] + 0.0 - f.oy) / RES) as i64);
            if !(cx >= 0 && cy >= 0 && cx < f.w && cy < f.h) || f.floor[(cy * f.w + cx) as usize] {
                return false;
            }
        }
        let (off, wall) = self.around(row, p, PLAYER_R * 1.15);
        Self::count(&off, &wall) > 8
    }

    pub(crate) fn about_to_fall(&self, row: usize, p: V2, v: V2) -> bool {
        let r = PLAYER_R * 0.95;
        let (off, _) = self.around(row, add(p, mul(v, DT)), r);
        if !off.iter().any(|x| *x) {
            return false;
        }
        let (here, wall) = self.around(row, p, r);
        Self::count(&here, &wall) < 8 && self.over_hazard(row, add(p, mul(mul(unit(v), 2.0), PLAYER_R as f32)))
    }
}

/// The hidden state of the players, R rows by P players.
struct State {
    v: Vec<V2>,
    timer: Vec<f32>,
    push: Vec<f32>,
    push_t: Vec<f32>,
    push_dur: Vec<f32>,
    push_dir: Vec<V2>,
    stun: Vec<f32>,
}

impl State {
    fn shove(&mut self, i: usize, d: V2, dur: f32) {
        for x in 0..2 {
            self.v[i][x] += d[x] * WS as f32 * KICK_D * DT;
        }
        let n = norm(d);
        self.push_dir[i] = div(d, n.max(1e-6));
        self.push[i] = PUSH_WS * n;
        self.push_t[i] = dur;
        self.push_dur[i] = dur;
    }

    fn touched(&mut self, i: usize, n: V2, own: V2, other: V2, dash: bool, odash: bool) {
        self.v[i] = mirror(own, n);
        let rel = mirror(sub(own, other), n);
        match (dash, odash) {
            (true, true) => {
                self.shove(i, mul(rel, 0.75), 0.2);
                self.stun[i] = 0.66;
            }
            (false, true) => {
                self.shove(i, mul(unit(other), (330.0 / WS) as f32), 0.19);
                self.stun[i] = 0.4;
            }
            (false, false) => {
                self.v[i] = add(self.v[i], other);
                self.shove(i, rel, 0.2);
            }
            (true, false) => {
                self.timer[i] = self.timer[i].max((DUR * 0.66) as f32);
                self.v[i] = [0.0, 0.0];
            }
        }
    }
}

/// What `play` is asked: rr rows of pp players.
pub(crate) struct Players<'a> {
    pub(crate) rr: usize,
    pub(crate) pp: usize,
    pub(crate) pos: &'a [V2],
    pub(crate) vel: &'a [V2],
    pub(crate) face: &'a [V2],
    pub(crate) dashing: &'a [bool],
    pub(crate) timer: &'a [f32],
    pub(crate) here: &'a [bool],
    pub(crate) stunned: &'a [bool],
    pub(crate) push: &'a [f32],
    pub(crate) push_dir: &'a [V2],
    pub(crate) push_t: &'a [f32],
    pub(crate) push_dur: &'a [f32],
    pub(crate) me: &'a [V2],
    pub(crate) rows: &'a [i64],
    pub(crate) discs: Option<Thrown<'a>>,
}

/// One disc per player that may fly into their dash: where after each of nt ticks, how fast, ...
pub(crate) struct Thrown<'a> {
    pub(crate) at: &'a [V2],
    pub(crate) v: &'a [V2],
    pub(crate) hot: &'a [f32],
    pub(crate) aim: &'a [f32],
    pub(crate) on: &'a [bool],
    pub(crate) nt: usize,
}

/// The hidden state `keep` ticks from now, and where everybody is after each tick (PATH + 1 per player).
pub(crate) struct Kept {
    pub(crate) p: Vec<V2>,
    pub(crate) timer: Vec<f32>,
    pub(crate) push: Vec<f32>,
    pub(crate) push_dir: Vec<V2>,
    pub(crate) push_t: Vec<f32>,
    pub(crate) push_dur: Vec<f32>,
    pub(crate) stun: Vec<bool>,
    pub(crate) v: Vec<V2>,
    pub(crate) path: Vec<V2>,
}

pub(crate) struct Played {
    pub(crate) end: Vec<V2>,
    pub(crate) left: Vec<f32>,
    pub(crate) when: Vec<f32>,
    pub(crate) best: Vec<f32>,
    pub(crate) met: Vec<bool>,
    pub(crate) kept: Option<Kept>,
}

/// A flat (.., 2) array as points.
pub(crate) fn v2(x: &[f32]) -> &[V2] {
    x.as_chunks::<2>().0
}

/// dashpath._run
pub(crate) fn play(w: &Walls, q: &Players, brake: Option<&[bool]>, keep: usize, last_tick: usize, slid: &[f64]) -> Played {
    let (rr, pp) = (q.rr, q.pp);
    let n = rr * pp;
    let (rows, here, dashing, face, me, vel) = (q.rows, q.here, q.dashing, q.face, q.me, q.vel);
    let mut s = State {
        v: vel.to_vec(),
        timer: q.timer.to_vec(),
        push: q.push.to_vec(),
        push_t: q.push_t.to_vec(),
        push_dur: q.push_dur.to_vec(),
        push_dir: q.push_dir.to_vec(),
        stun: q.stunned.iter().map(|x| if *x { 0.3 } else { 0.0 }).collect(),
    };
    let mut p = q.pos.to_vec();
    let (mut dash, mut last) = (dashing.to_vec(), vel.to_vec());
    let (mut left, mut met, mut lock) = (vec![0f32; n], vec![false; n], vec![0i64; n]);
    let mut end = p.clone();
    let mut done: Vec<bool> = dashing.iter().map(|x| !x).collect();
    let mut best: Vec<f32> = (0..n).map(|i| norm(sub(p[i], me[i / pp]))).collect();
    let mut when = vec![0f32; n];
    let mut path = vec![[0f32; 2]; n * (PATH + 1)];
    let mut free_from = vec![-1i64; rr];
    let (mut p_free, mut v_free) = (p.clone(), s.v.clone());
    for i in 0..n {
        path[i * (PATH + 1)] = p[i];
    }
    let mut was = p.clone();
    let disc = q.discs.as_ref();
    let mut d_on = disc.map_or(vec![], |d| d.on.to_vec());
    let mut near = vec![false; n * pp];
    for r in 0..rr {
        for i in 0..pp {
            for j in 0..pp {
                near[(r * pp + i) * pp + j] = i != j && here[r * pp + i] && here[r * pp + j] && norm(sub(p[r * pp + i], p[r * pp + j])) < 30.0;
            }
        }
    }
    let slide: Vec<bool> = vel.iter().map(|v| norm(*v) > SLIDE).collect();
    let half = (0.5 * DUR) as f32;
    let (dur, dur_end) = (DUR as f32, (DUR - 1e-6) as f32);
    let (speed, speed_half) = (SPEED, (0.5 * SPEED) as f32);
    let touch2 = (TOUCH * TOUCH) as f32;
    let mut kept: Option<Kept> = None;
    let (mut ws, mut at, mut mv, mut going) = (vec![[0f32; 2]; rr], vec![[0f32; 2]; rr], vec![[0f32; 2]; rr], vec![false; rr]);
    let (mut on, mut fresh) = (vec![false; rr], vec![false; rr]);
    let mut k_end = 0;
    for k in 0..=last_tick {
        k_end = k;
        if k >= keep && done.iter().all(|x| *x) {
            break;
        }
        if let Some(&Thrown { at: d_at, v: d_v, hot: d_hot, aim: d_aim, nt, .. }) = disc {
            if d_on.iter().any(|x| *x) {
                let kk = k.min(nt - 1);
                let g = |a: &[V2], i: usize, t: usize| a[i * nt + t];
                for i in 0..n {
                    if !d_on[i] {
                        continue;
                    }
                    let mut hit = norm(sub(p[i], g(d_at, i, kk))) <= CATCH_R as f32;
                    if kk > 0 {
                        let a = g(d_at, i, kk - 1);
                        let seg = sub(g(d_at, i, kk), a);
                        let al = clip(dot(sub(was[i], a), seg) / dot(seg, seg).max(1e-10), 0.0, 1.0);
                        hit |= norm(sub(add(a, mul(seg, al)), was[i])) <= CAST_CATCH_R;
                    }
                    if hit {
                        d_on[i] = false;
                        let rel = sub(g(d_v, i, kk), last[i]);
                        if d_hot[i] > kk as f32 {
                            s.shove(i, mul(rel, 1.2), 0.1);
                            s.stun[i] = 0.15;
                        } else if d_aim[i] > 0.15 {
                            s.shove(i, rel, 0.02);
                        }
                    }
                }
                was.copy_from_slice(&p);
            }
        }
        for j in 0..pp {
            let mut any = false;
            for r in 0..rr {
                let i = r * pp + j;
                on[r] = dash[i] & (s.timer[i] < dur_end);
                fresh[r] = dash[i] & !on[r] & !done[i];
                dash[i] = on[r];
                let mut w_ = s.v[i];
                let psh = s.push_t[i] > 0.0;
                let pf = if psh { 1.0f32 } else { 0.0 };
                let g = s.push[i] * (s.push_t[i] / s.push_dur[i]) * DT * DT * pf;
                w_ = add(w_, mul(s.push_dir[i], g));
                s.push_t[i] = (s.push_t[i] as f64 - DT64 * pf as f64) as f32;
                let of = if on[r] { 1.0f32 } else { 0.0 };
                let f = if on[r] { DASH_FORCE * cos32(PI_2 * clip(s.timer[i] / dur, 0.0, 1.0)) * of } else { 0.0 };
                w_ = add(w_, mul(face[i], f * DT));
                s.timer[i] = (s.timer[i] as f64 + DT64 * of as f64) as f32;
                if let Some(b) = brake {
                    if on[r] && b[i] && s.stun[i] <= 0.0 && s.timer[i] > half && w.about_to_fall(rows[r] as usize, p[i], w_) {
                        let m = norm(w_);
                        w_ = mul(w_, -0.5 * (speed_half / m.max(1e-6)).min(1.0));
                        s.timer[i] = dur;
                    }
                }
                let free = !on[r] && s.stun[i] <= 0.0 && !psh && !dashing[i];
                w_ = if free && !slide[i] { vel[i] } else { mul(w_, DM) };
                let m = norm(w_);
                let cap = (speed * (1.0 + of as f64) / m.max(1e-6) as f64).min(1.0);
                w_ = [(w_[0] as f64 * cap) as f32, (w_[1] as f64 * cap) as f32];
                s.stun[i] -= DT;
                ws[r] = w_;
                at[r] = p[i];
                mv[r] = mul(w_, DT);
                going[r] = here[i] && norm(mv[r]) > 1e-6;
                any |= going[r];
            }
            for r in 0..rr {
                let (i, row) = (r * pp + j, rows[r] as usize);
                let mut through = false;
                if any {
                    if going[r] && lock[i] == 0 {
                        if let Some(o) = w.portal(row, at[r], add(at[r], mv[r]), PLAYER_R, PLAYER_R) {
                            at[r] = o;
                            through = true;
                        }
                    }
                    lock[i] = if through { 3 } else { (lock[i] - 1).max(0) };
                }
                if going[r] {
                    for again in 0..2 {
                        let m = norm(mv[r]);
                        let u = div(mv[r], m.max(1e-6));
                        let h = w.cast(row, at[r], u, m, PLAYER_R);
                        if !h.hit {
                            break;
                        }
                        let m = mv[r];
                        if again == 1 {
                            mv[r] = [0.0, 0.0];
                        } else {
                            let d = dot(m, h.n);
                            for x in 0..2 {
                                mv[r][x] = m[x] - h.n[x] * d - u[x] * COLLIDE_EPS * DT;
                            }
                        }
                        met[i] |= on[r];
                        ws[r] = div(mv[r], DT);
                    }
                }
                s.v[i] = ws[r];
                // whom they meet
                let mut go = 1.0f32;
                for o in 0..pp {
                    if !near[i * pp + o] {
                        continue;
                    }
                    let q = r * pp + o;
                    let (rel, m) = (sub(at[r], p[q]), mv[r]);
                    let (a, b, c) = (dot(m, m), dot(rel, m), dot(rel, rel) - touch2);
                    let disc = b * b - a * c;
                    let t = ((-b - disc.max(0.0).sqrt()) / a.max(1e-9)).max(0.0);
                    if (b < 0.0) & (disc >= 0.0) & (t <= 1.0) & (a > 1e-9) & (c > -2e-4) {
                        let nrm = unit(sub(add(at[r], mul(m, t)), p[q]));
                        let (vj, vo, dj, d_o) = (last[i], last[q], dash[i], dash[q]);
                        s.touched(i, nrm, vj, vo, dj, d_o);
                        s.touched(q, unit(rel), vo, vj, d_o, dj);
                        go = go.min((t - 1e-3).max(0.0));
                    }
                }
                let seg = mul(mv[r], go);
                let al = clip(dot(sub(me[r], at[r]), seg) / dot(seg, seg).max(1e-10), 0.0, 1.0);
                let m = norm(sub(add(at[r], mul(seg, al)), me[r]));
                if !done[i] && m < best[i] {
                    best[i] = m;
                    when[i] = (k as f32 + al) * DT;
                }
                p[i] = add(at[r], seg);
                last[i] = s.v[i];
                if fresh[r] {
                    end[i] = p[i];
                    left[i] = (k as f64 * DT64) as f32;
                    done[i] = true;
                }
            }
        }
        if k < PATH {
            for i in 0..n {
                path[i * (PATH + 1) + k + 1] = p[i];
            }
        }
        if k + 1 >= keep {
            for r in 0..rr {
                let q = r * pp..(r + 1) * pp;
                if free_from[r] < 0 && done[q.clone()].iter().all(|x| *x) {
                    free_from[r] = (k + 1).min(PATH) as i64;
                    p_free[q.clone()].copy_from_slice(&p[q.clone()]);
                    v_free[q.clone()].copy_from_slice(&s.v[q]);
                }
            }
        }
        if k + 1 == keep {
            kept = Some(Kept { p: p.clone(), timer: s.timer.clone(), push: s.push.clone(), push_dir: s.push_dir.clone(), push_t: s.push_t.clone(), push_dur: s.push_dur.clone(), stun: s.stun.iter().map(|x| *x > 0.0).collect(), v: s.v.clone(), path: vec![] });
            if last_tick < keep {
                break;
            }
        }
    }
    for r in 0..rr {
        let q = r * pp..(r + 1) * pp;
        if free_from[r] < 0 {
            free_from[r] = (k_end + 1).min(PATH) as i64;
            p_free[q.clone()].copy_from_slice(&p[q.clone()]);
            v_free[q.clone()].copy_from_slice(&s.v[q.clone()]);
        }
        for i in q {
            for t in (free_from[r] as usize + 1)..=PATH {
                let sl = slid[t - free_from[r] as usize];
                for x in 0..2 {
                    path[i * (PATH + 1) + t][x] = (p_free[i][x] as f64 + v_free[i][x] as f64 * sl) as f32;
                }
            }
        }
    }
    for i in 0..n {
        if !done[i] {
            end[i] = p[i];
            left[i] = dur;
        }
    }
    if let Some(k) = kept.as_mut() {
        k.path = path;
    }
    Played { end, left, when, best, met, kept }
}

/// A disc in the air, as `rollout_steered` takes it: its owner's path are the places after each tick of a dash (o_left > 0).
pub(crate) struct Flying<'a> {
    pub(crate) pos: V2,
    pub(crate) vel: V2,
    pub(crate) acc: V2,
    pub(crate) phase: i8,
    pub(crate) age: f32,
    pub(crate) top: f32,
    pub(crate) has: bool,
    pub(crate) o_pos: V2,
    pub(crate) o_vel: V2,
    pub(crate) o_path: &'a [V2],
    pub(crate) o_left: f32,
    pub(crate) target: V2,
    pub(crate) recall: f32,
}

/// inputfix.rollout_steered for one disc; traj: where it is after each of h ticks (h + 1).
pub(crate) fn steer(w: &Walls, row: usize, d: &Flying, h: usize, slow: &[f64], traj: &mut [V2]) -> [f32; 8] {
    let kick = KICK64 as f32;
    let span = (h as f64 * DT64) as f32;
    let (has, tgt, age, top) = (d.has, d.target, d.age, d.top);
    let (mut p, mut v) = (d.pos, d.vel);
    let mut st = if d.phase != FREE && !has { FREE } else { d.phase };
    let mut pull_t = d.recall;
    let pulls = pull_t > 0.0 && has;
    let pl = if pulls { 1.0f32 } else { 0.0 };
    let dur = throw_s(top) / DT;
    let mut left = if st == THROWN { ((throw_s(top) / DT).round_ties_even() + 1.0 - age).max(0.0) } else { 0.0 };
    let mut t_back = if st == BACK { age } else { 0.0 };
    let charge = (0.45 - dur * DT) / 0.15;
    let cap = top.max(BASE_LIMIT);
    let sp = norm(v);
    let mut head = div(v, sp.max(1e-5));
    let q = sub(div(v, DISC_DM), sub(v, d.acc));
    let mut push = clip(dot(q, head), 0.0, 2.0) * if st == FREE { 1.0 } else { 0.0 };
    let mut miss = norm(sub(p, tgt));
    let (mut t_ca, mut at) = (0f32, p);
    let (mut met, mut t_wall, mut post, mut caught, mut lock) = (false, span, false, false, 0i64);
    let dash = d.o_left > 0.0;
    traj[0] = p;
    let (mut to, mut o_now) = ([0f64; 2], [0f64; 2]);
    let mut k = STEP;
    while k <= h {
        let (before, mut first) = (p, p);
        for q in 0..STEP {
            let n = k - STEP + q + 1;
            let nf = n as f32;
            if dash {
                o_now = [d.o_path[n][0] as f64, d.o_path[n][1] as f64];
            } else {
                let g = if pulls { slow[n] } else { n as f64 } * DT64;
                o_now = [d.o_pos[0] as f64 + d.o_vel[0] as f64 * g, d.o_pos[1] as f64 + d.o_vel[1] as f64 * g];
            }
            to = [o_now[0] - p[0] as f64, o_now[1] - p[1] as f64];
            let l = (to[0] * to[0] + to[1] * to[1] + DZ * DZ).sqrt();
            to = [to[0] / l, to[1] / l];
            let u = div(v, norm(v).max(1e-5));
            let going = st == THROWN && nf <= left;
            let (back, turns) = (st == BACK, st == THROWN && !going);
            push = if st == FREE { push * (FREE_K * FREE_K) as f32 } else { 0.0 };
            let g = kick * (1.0 + charge) * cos32(PI_2 * ((age + nf) / dur).min(1.0)) * if going { 1.0 } else { 0.0 };
            let mut a = mul(head, g);
            let g = kick * (1.0 - cos32(PI_2 * (t_back / dur).min(1.0))) * if back | turns { 1.0 } else { 0.0 };
            for x in 0..2 {
                a[x] = (a[x] as f64 + (to[x] * g as f64 + (u[x] * push) as f64)) as f32;
            }
            if pulls {
                let g = kick * pull(pull_t) * pl;
                for x in 0..2 {
                    a[x] = (a[x] as f64 + to[x] * g as f64) as f32;
                }
                pull_t += DT;
            }
            if turns {
                st = BACK;
            }
            if st == BACK {
                t_back += 1.0;
            }
            v = add(v, a);
            if st == FREE && norm(v) < DROP_SPD {
                st = DROPPED;
            }
            v = mul(v, DISC_DM);
            let sp = norm(v);
            if st == DROPPED && pulls && pull_t > 0.1 && sp > RELIFT {
                st = BACK;
            }
            v = mul(v, sp.min(cap) / sp.max(1e-5));
            if !caught {
                p = add(p, mul(v, DT));
            }
            if q == 0 {
                first = p;
            }
        }
        let mut start = before;
        let mut t = if lock == 0 && !caught && st != DROPPED { w.portal(row, before, p, PORTAL_R, DISC_R) } else { None };
        if t.is_some() && w.exact(row) {
            // D243: a wall on the way: see inputfix.rollout_steered
            let c = sub(p, before);
            let n = norm(c);
            let hit = w.cast(row, before, div(c, n.max(1e-6)), n, DISC_R);
            let go = |x: V2, y: V2, r: f64| w.portal(row, x, y, r, DISC_R).is_some();
            let through = if norm(sub(first, before)) < hit.t {
                go(before, first, PORTAL_R) || go(first, p, DISC_R)
            } else {
                go(before, first, DISC_R)
            };
            if hit.hit && !through {
                t = None;
            }
        }
        lock = if t.is_some() { 2 } else { (lock - 1).max(0) };
        if let Some(o) = t {
            start = o;
            p = add(o, mul(v, DT));
        }
        let c = sub(p, start);
        let n = norm(c);
        let c = div(c, n.max(1e-6));
        let hit = w.cast(row, start, c, n, DISC_R);
        if hit.hit {
            let mut vi = v;
            let si = norm(vi);
            let hits_back = st == BACK && to[0] * vi[0] as f64 + to[1] * vi[1] as f64 > (0.01 * si) as f64;
            if hit.inter && si > DAMP_SPD {
                vi = mul(vi, 0.8);
            }
            let vr = mul(mirror(vi, hit.n), RESTITUTION);
            let sr = norm(vr);
            let rest = (n - hit.t).max(0.0) * sr / si.max(1e-5);
            p = add(add(start, mul(c, (hit.t - STALL_EPS).max(0.0))), mul(vr, rest / sr.max(1e-5)));
            if w.exact(row) {
                p = if t.is_some() {
                    start
                } else if norm(sub(first, start)) < hit.t {
                    first
                } else {
                    add(start, mul(vr, DT))
                };
            }
            head = div(vr, sr.max(1e-5));
            let g = (KICK64 * 0.66) as f32 * (pull(pull_t) + 0.2) * pl;
            v = [(vr[0] as f64 - to[0] * g as f64) as f32, (vr[1] as f64 - to[1] * g as f64) as f32];
            if !met {
                t_wall = (k as f64 * DT64) as f32;
            }
            met = true;
            left += (0.01 / DT64) as f32;
            if hits_back {
                st = FREE;
                push = sr * RESTITUTION / DISC_MASS as f32 * DT / FREE_K as f32 * (1.0 + FREE_K) as f32;
            }
        }
        let kills = st != DROPPED && !caught;
        let (t0, t1) = (((k - STEP) as f64 * DT64) as f32, (k as f64 * DT64) as f32);
        let seg = sub(p, start);
        let ss = dot(seg, seg);
        let al = if ss > 1e-10 { clip(dot(sub(tgt, start), seg) / ss.max(1e-10), 0.0, 1.0) } else { 0.0 };
        let ca = add(start, mul(seg, al));
        let m = norm(sub(ca, tgt));
        if kills && m < miss {
            miss = m;
            t_ca = t0 + (t1 - t0) * al;
            at = ca;
        }
        post |= met && kills && m < 2.0;
        let g = [p[0] as f64 - o_now[0], p[1] as f64 - o_now[1]];
        caught |= has && (met || st == BACK || st == FREE) && (g[0] * g[0] + g[1] * g[1]).sqrt() < CATCH_R;
        traj[k - 1] = [0.5 * (before[0] + p[0]), 0.5 * (before[1] + p[1])];
        traj[k] = p;
        k += STEP;
    }
    [
        clip(t_ca / span, 0.0, 1.0), clip(miss / 5.0, 0.0, 2.0), (miss < LETHAL_R) as u8 as f32, met as u8 as f32,
        clip(t_wall / span, 0.0, 1.0), post as u8 as f32, at[0] - tgt[0], at[1] - tgt[1],
    ]
}

#[pyclass]
pub struct AllenPath {
    pub(crate) f32s: [Py<PyArray3<f32>>; 5],  // seg_a, seg_dir, seg_n, seg_aabb, cir_c
    pub(crate) f32s2: [Py<PyArray2<f32>>; 2], // seg_len, cir_r
    pub(crate) bools: [Py<PyArray2<bool>>; 2], // seg_inter, cir_inter
    pub(crate) ai: Py<PyArray1<i64>>,
    pub(crate) exact: Py<PyArray1<bool>>,
    pub(crate) map: Fixed,
}

#[macro_export]
macro_rules! allen_walls {
    ($me:ident, $py:ident, $w:ident) => {
        let a: Vec<_> = $me.f32s.iter().map(|x| x.bind($py).readonly()).collect();
        let b: Vec<_> = $me.f32s2.iter().map(|x| x.bind($py).readonly()).collect();
        let c: Vec<_> = $me.bools.iter().map(|x| x.bind($py).readonly()).collect();
        let ai = $me.ai.bind($py).readonly();
        let exact = $me.exact.bind($py).readonly();
        let $w = $crate::allen_path::Walls {
            s: b[0].as_array().shape()[1],
            c: b[1].as_array().shape()[1],
            seg_a: a[0].as_slice()?,
            seg_dir: a[1].as_slice()?,
            seg_n: a[2].as_slice()?,
            aabb: a[3].as_slice()?,
            cir_c: a[4].as_slice()?,
            seg_len: b[0].as_slice()?,
            cir_r: b[1].as_slice()?,
            seg_inter: c[0].as_slice()?,
            cir_inter: c[1].as_slice()?,
            ai: ai.as_slice()?,
            exact: exact.as_slice()?,
            map: &$me.map,
            cut: false,
            cir_box: &[],
            pick: [&[]; 2],
        };
    };
}

fn v2s(x: &[f32]) -> Vec<V2> {
    x.chunks_exact(2).map(|q| [q[0], q[1]]).collect()
}
fn flat(x: &[V2]) -> Vec<f32> {
    x.iter().flatten().copied().collect()
}
fn a2<T>(r: usize, p: usize, x: Vec<T>) -> Array2<T> {
    Array2::from_shape_vec((r, p), x).unwrap()
}
fn a3(r: usize, p: usize, x: &[V2]) -> Array3<f32> {
    Array3::from_shape_vec((r, p, 2), flat(x)).unwrap()
}

#[pymethods]
impl AllenPath {
    /// The arrays of LiveMap.st and LiveMap.ai, which it changes in place: they are looked at anew at every call. floors: per map None or
    /// (ox, oy, floor, wall).
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        seg_a: Py<PyArray3<f32>>, seg_dir: Py<PyArray3<f32>>, seg_n: Py<PyArray3<f32>>, seg_aabb: Py<PyArray3<f32>>, cir_c: Py<PyArray3<f32>>,
        seg_len: Py<PyArray2<f32>>, cir_r: Py<PyArray2<f32>>, seg_inter: Py<PyArray2<bool>>, cir_inter: Py<PyArray2<bool>>, ai: Py<PyArray1<i64>>,
        exact: Py<PyArray1<bool>>, portal: PyReadonlyArray3<f32>, has_portal: Vec<bool>, thick: f64,
        floors: Vec<Option<(f64, f64, PyReadonlyArray2<bool>, PyReadonlyArray2<bool>)>>,
    ) -> PyResult<Self> {
        let n_portal = portal.as_array().shape()[1];
        let portal = portal.as_slice()?.chunks_exact(10).map(|q| q.try_into().unwrap()).collect();
        let mut fl = Vec::new();
        for f in floors {
            fl.push(match f {
                None => None,
                Some((ox, oy, a, b)) => {
                    let s = a.as_array().shape().to_vec();
                    Some(Floor { ox: ox as f32, oy: oy as f32, h: s[0] as i64, w: s[1] as i64, floor: a.as_slice()?.to_vec(), wall: b.as_slice()?.to_vec() })
                }
            });
        }
        Ok(Self {
            f32s: [seg_a, seg_dir, seg_n, seg_aabb, cir_c],
            f32s2: [seg_len, cir_r],
            bools: [seg_inter, cir_inter],
            ai,
            exact,
            map: Fixed { portal, n_portal, has_portal, thick, floors: fl, real: vec![], index: vec![] },
        })
    }

    /// LiveMap.real: how many lines and circles each map really has. The rest is filling that nothing ever meets.
    fn real(&mut self, n: Vec<(usize, usize)>) {
        self.map.real = n;
        self.map.index = vec![];
    }

    /// Speed 45, after `real`: looks up who is near instead of asking everybody. seg_aabb (maps, S, 4), cir_c (maps, C, 2) and cir_r of `LiveMap.tmpl`, and what moves (gates)
    /// as the map goes on: `LiveMap.sync` may put only that somewhere else, and broken pots far away.
    fn index(&mut self, seg_aabb: PyReadonlyArray3<f32>, cir_c: PyReadonlyArray3<f32>, cir_r: PyReadonlyArray2<f32>, seg_moves: PyReadonlyArray2<bool>, cir_moves: PyReadonlyArray2<bool>) -> PyResult<()> {
        let (b, c, r, sm, cm) = (seg_aabb.as_array(), cir_c.as_array(), cir_r.as_array(), seg_moves.as_array(), cir_moves.as_array());
        let (maps, s, k) = (b.shape()[0], b.shape()[1], c.shape()[1]);
        if self.map.real.len() != maps || b.shape()[2] != 4 || c.shape() != [maps, k, 2] || r.shape() != [maps, k] || sm.shape() != [maps, s] || cm.shape() != [maps, k] || self.map.real.iter().any(|n| n.0 > s || n.1 > k) {
            return Err(PyValueError::new_err("AllenPath.index: these are not the walls of its maps"));
        }
        self.map.index = (0..maps)
            .map(|m| {
                let lines: Vec<_> = (0..self.map.real[m].0).map(|i| (!sm[[m, i]]).then(|| [b[[m, i, 0]], b[[m, i, 1]], b[[m, i, 2]], b[[m, i, 3]]])).collect();
                let circles: Vec<_> = (0..self.map.real[m].1)
                    .map(|i| {
                        let (x, y, r) = (c[[m, i, 0]], c[[m, i, 1]], r[[m, i]]);
                        (!cm[[m, i]]).then(|| [x - r, x + r, y - r, y + r])
                    })
                    .collect();
                Index::new(&lines, &circles)
            })
            .collect();
        Ok(())
    }

    #[staticmethod]
    fn cos<'py>(py: Python<'py>, x: PyReadonlyArray1<f32>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        Ok(x.as_slice()?.iter().map(|v| cos32(*v)).collect::<Vec<_>>().into_pyarray(py))
    }

    #[allow(clippy::type_complexity)]
    fn cast<'py>(
        &self, py: Python<'py>, rows: PyReadonlyArray1<i64>, ox: PyReadonlyArray1<f32>, oy: PyReadonlyArray1<f32>, dx: PyReadonlyArray1<f32>,
        dy: PyReadonlyArray1<f32>, max_dist: PyReadonlyArray1<f32>, radius: f64,
    ) -> PyResult<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<bool>>)> {
        crate::allen_walls!(self, py, w);
        let (ox, oy, dx, dy, md) = (ox.as_array(), oy.as_array(), dx.as_array(), dy.as_array(), max_dist.as_array());
        let rows = rows.as_array();
        let one = |k: usize| w.cast(rows[k] as usize, [ox[k], oy[k]], [dx[k], dy[k]], md[k], radius);
        let h: Vec<Hit> = if rows.len() < 1024 { (0..rows.len()).map(one).collect() } else { (0..rows.len()).into_par_iter().with_min_len(256).map(one).collect() };
        Ok((
            h.iter().map(|x| x.hit).collect::<Vec<_>>().into_pyarray(py),
            h.iter().map(|x| x.t).collect::<Vec<_>>().into_pyarray(py),
            h.iter().map(|x| x.n[0]).collect::<Vec<_>>().into_pyarray(py),
            h.iter().map(|x| x.n[1]).collect::<Vec<_>>().into_pyarray(py),
            h.iter().map(|x| x.inter).collect::<Vec<_>>().into_pyarray(py),
        ))
    }

    fn over_hazard<'py>(&self, py: Python<'py>, rows: PyReadonlyArray1<i64>, p: PyReadonlyArray2<f32>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        crate::allen_walls!(self, py, w);
        let p = p.as_array();
        Ok(rows.as_array().iter().enumerate().map(|(k, r)| w.over_hazard(*r as usize, [p[[k, 0]], p[[k, 1]]])).collect::<Vec<_>>().into_pyarray(py))
    }

    /// dashpath._run. slid: DT * the way a sliding player has gone after n ticks (from Python: numpy's power). -> (out, kept or None)
    #[pyo3(signature = (pos, vel, face, dashing, timer, here, stunned, push, push_dir, push_t, push_dur, me, brake, rows, keep, last_tick, slid, discs))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run<'py>(
        &self, py: Python<'py>, pos: PyReadonlyArray3<f32>, vel: PyReadonlyArray3<f32>, face: PyReadonlyArray3<f32>, dashing: PyReadonlyArray2<bool>,
        timer: PyReadonlyArray2<f32>, here: PyReadonlyArray2<bool>, stunned: PyReadonlyArray2<bool>, push: PyReadonlyArray2<f32>,
        push_dir: PyReadonlyArray3<f32>, push_t: PyReadonlyArray2<f32>, push_dur: PyReadonlyArray2<f32>, me: PyReadonlyArray2<f32>,
        brake: Option<PyReadonlyArray2<bool>>, rows: PyReadonlyArray1<i64>, keep: usize, last_tick: usize, slid: PyReadonlyArray1<f64>,
        discs: Option<(PyReadonlyArray4<f32>, PyReadonlyArray4<f32>, PyReadonlyArray2<f32>, PyReadonlyArray2<f32>, PyReadonlyArray2<bool>)>,
    ) -> PyResult<(PyObject, PyObject)> {
        crate::allen_walls!(self, py, w);
        let shape = here.as_array().shape().to_vec();
        let (rr, pp) = (shape[0], shape[1]);
        let discs = match &discs {
            Some(d) => Some(Thrown { at: v2(d.0.as_slice()?), v: v2(d.1.as_slice()?), hot: d.2.as_slice()?, aim: d.3.as_slice()?, on: d.4.as_slice()?, nt: d.0.as_array().shape()[2] }),
            None => None,
        };
        let brake = match &brake {
            Some(b) => Some(b.as_slice()?),
            None => None,
        };
        let q = Players {
            rr, pp, pos: v2(pos.as_slice()?), vel: v2(vel.as_slice()?), face: v2(face.as_slice()?), dashing: dashing.as_slice()?, timer: timer.as_slice()?,
            here: here.as_slice()?, stunned: stunned.as_slice()?, push: push.as_slice()?, push_dir: v2(push_dir.as_slice()?), push_t: push_t.as_slice()?,
            push_dur: push_dur.as_slice()?, me: v2(me.as_slice()?), rows: rows.as_slice()?, discs,
        };
        let o = play(&w, &q, brake, keep, last_tick, slid.as_slice()?);
        let out = (a3(rr, pp, &o.end).into_pyarray(py), a2(rr, pp, o.left).into_pyarray(py), a2(rr, pp, o.when).into_pyarray(py), a2(rr, pp, o.best).into_pyarray(py), a2(rr, pp, o.met).into_pyarray(py));
        let kept = match o.kept {
            None => py.None(),
            Some(q) => {
                let path: Bound<PyArray4<f32>> = Array4::from_shape_vec((rr, pp, PATH + 1, 2), flat(&q.path)).unwrap().into_pyarray(py);
                (
                    a3(rr, pp, &q.p).into_pyarray(py), a2(rr, pp, q.timer).into_pyarray(py), a2(rr, pp, q.push).into_pyarray(py), a3(rr, pp, &q.push_dir).into_pyarray(py),
                    a2(rr, pp, q.push_t).into_pyarray(py), a2(rr, pp, q.push_dur).into_pyarray(py), a2(rr, pp, q.stun).into_pyarray(py), a3(rr, pp, &q.v).into_pyarray(py), path,
                )
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()
            }
        };
        Ok((out.into_pyobject(py)?.into_any().unbind(), kept))
    }

    /// inputfix.rollout_steered with a LiveMap: K discs. -> (the 8 inputs of each (K, 8), where it is after each tick (K, h + 1, 2))
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn steered<'py>(
        &self, py: Python<'py>, pos: PyReadonlyArray2<f32>, vel: PyReadonlyArray2<f32>, acc: PyReadonlyArray2<f32>, phase: PyReadonlyArray1<i8>,
        age: PyReadonlyArray1<f32>, top: PyReadonlyArray1<f32>, has: PyReadonlyArray1<bool>, o_pos: PyReadonlyArray2<f32>, o_vel: PyReadonlyArray2<f32>,
        o_path: PyReadonlyArray3<f32>, o_left: PyReadonlyArray1<f32>, target: PyReadonlyArray2<f32>, rows: PyReadonlyArray1<i64>, recall: PyReadonlyArray1<f32>,
        h: usize, slow: PyReadonlyArray1<f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray3<f32>>)> {
        crate::allen_walls!(self, py, w);
        let nk = rows.as_array().len();
        let nt = o_path.as_array().shape()[1];
        if nt <= h {
            return Err(PyValueError::new_err("AllenPath.steered: the owner's path is shorter than the prediction"));
        }
        let (pos, vel, acc, target) = (v2(pos.as_slice()?), v2(vel.as_slice()?), v2(acc.as_slice()?), v2(target.as_slice()?));
        let (o_pos, o_vel, o_path) = (v2(o_pos.as_slice()?), v2(o_vel.as_slice()?), v2(o_path.as_slice()?));
        let (phase, age, top, has, o_left, rows, recall) = (phase.as_slice()?, age.as_slice()?, top.as_slice()?, has.as_slice()?, o_left.as_slice()?, rows.as_slice()?, recall.as_slice()?);
        let slow = slow.as_slice()?;
        let (mut f, mut traj) = (Vec::with_capacity(nk * 8), vec![[0f32; 2]; nk * (h + 1)]);
        for i in 0..nk {
            let d = Flying {
                pos: pos[i], vel: vel[i], acc: acc[i], phase: phase[i], age: age[i], top: top[i], has: has[i], o_pos: o_pos[i], o_vel: o_vel[i],
                o_path: &o_path[i * nt..(i + 1) * nt], o_left: o_left[i], target: target[i], recall: recall[i],
            };
            f.extend(steer(&w, rows[i] as usize, &d, h, slow, &mut traj[i * (h + 1)..(i + 1) * (h + 1)]));
        }
        let traj = Array3::from_shape_vec((nk, h + 1, 2), flat(&traj)).unwrap();
        Ok((a2(nk, 8, f).into_pyarray(py), traj.into_pyarray(py)))
    }
}
