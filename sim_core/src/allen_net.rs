//! The actor net of allen_bot (`policy.py`: ObsV2Encoder, the LSTM of `lstm.py`, the heads) for small batches on one CPU core.
//! Training only: rollout workers and their opponents. torch spends most of a small batch on starting each layer; here the weights are packed once.
//! Same function as torch to float32 rounding (`test_fastnet.py`), not the same last bits: a sum of a thousand products depends on its order.
//! What a move may be (`menu.py`) stays in Python. Rows are independent: the answer for one does not depend on who shares its batch.

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const NR: usize = 16; // outputs side by side in one packed strip
const MR: usize = 6; // rows at a time
const KC: usize = 512; // inputs per pass, so that a strip stays in the first cache

/// Apple's matrix unit, through Accelerate (vecLib/cblas_new.h). It wins from a few rows on; its last bits depend on how many rows there are.
#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    #[link_name = "cblas_sgemm$NEWLAPACK"]
    fn cblas_sgemm(order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32);
}

/// y = x W^T + b, W packed in strips of NR outputs: strip s holds for every input its NR weights.
struct Linear {
    i: usize,
    o: usize,
    #[cfg(target_os = "macos")]
    plain: Vec<f32>, // W as torch keeps it; empty: not asked for
    #[cfg(target_os = "macos")]
    from: usize, // rows from which on Accelerate multiplies
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Linear {
    fn new(w: &[f32], b: &[f32], i: usize) -> Self {
        let o = b.len();
        let strips = o.div_ceil(NR);
        let mut p = vec![0.0; strips * NR * i];
        for r in 0..o {
            for c in 0..i {
                p[(r / NR) * NR * i + c * NR + r % NR] = w[r * i + c];
            }
        }
        let mut bb = b.to_vec();
        bb.resize(strips * NR, 0.0);
        Linear {
            i,
            o,
            #[cfg(target_os = "macos")]
            plain: vec![],
            #[cfg(target_os = "macos")]
            from: usize::MAX,
            w: p,
            b: bb,
        }
    }

    #[cfg(target_os = "macos")]
    fn blas(&mut self, from: usize) {
        let (i, o) = (self.i, self.o);
        self.from = from;
        self.plain = (0..o * i).map(|k| self.w[(k / i / NR) * NR * i + k % i * NR + k / i % NR]).collect();
    }

    /// x: n rows of `i`, row by row -> out: n rows of `o`.
    #[inline(always)]
    fn run(&self, x: &[f32], n: usize, out: &mut Vec<f32>) {
        assert!(x.len() >= n * self.i);
        out.clear();
        #[cfg(target_os = "macos")]
        if n >= self.from {
            for _ in 0..n {
                out.extend_from_slice(&self.b[..self.o]);
            }
            let (m, o, i) = (n as i32, self.o as i32, self.i as i32);
            // row major (101), x as it is (111), W turned round (112); x is n x i (checked above), W o x i, out n x o
            unsafe { cblas_sgemm(101, 111, 112, m, o, i, 1.0, x.as_ptr(), i, self.plain.as_ptr(), i, 1.0, out.as_mut_ptr(), o) };
            return;
        }
        out.resize(n * self.o, 0.0);
        for (s, bias) in self.b.chunks_exact(NR).enumerate() {
            let strip = &self.w[s * NR * self.i..(s + 1) * NR * self.i];
            let bias: &[f32; NR] = bias.try_into().unwrap();
            let wide = NR.min(self.o - s * NR);
            let mut r = 0;
            while r < n {
                let m = MR.min(n - r);
                let rows = &x[r * self.i..(r + m) * self.i];
                let mut acc = [[0.0f32; NR]; MR];
                for a in acc[..m].iter_mut() {
                    *a = *bias;
                }
                let mut k = 0;
                while k < self.i {
                    let kc = KC.min(self.i - k);
                    let part = &strip[k * NR..(k + kc) * NR];
                    match m {
                        6 => kernel::<6>(part, rows, self.i, k, &mut acc),
                        5 => kernel::<5>(part, rows, self.i, k, &mut acc),
                        4 => kernel::<4>(part, rows, self.i, k, &mut acc),
                        3 => kernel::<3>(part, rows, self.i, k, &mut acc),
                        2 => kernel::<2>(part, rows, self.i, k, &mut acc),
                        _ => kernel::<1>(part, rows, self.i, k, &mut acc),
                    }
                    k += kc;
                }
                for (q, a) in acc[..m].iter().enumerate() {
                    let at = (r + q) * self.o + s * NR;
                    out[at..at + wide].copy_from_slice(&a[..wide]);
                }
                r += m;
            }
        }
    }
}

/// y = x W^T + b for inputs that are mostly zero: the map pictures (8% filled) and what a ReLU leaves of them (5 to 9%). Only what is not zero is multiplied. It is
/// added in the order of the inputs, so the bits are those of a plain sum in that order.
struct Few {
    i: usize,
    o: usize,
    wide: usize, // o, filled up to whole strips
    w: Vec<f32>, // for every input its `wide` weights side by side
    b: Vec<f32>,
}

impl Few {
    fn new(w: &[f32], b: &[f32], i: usize) -> Self {
        let o = b.len();
        let wide = o.div_ceil(NR) * NR;
        let mut p = vec![0.0; i * wide];
        for r in 0..o {
            for c in 0..i {
                p[c * wide + r] = w[r * i + c];
            }
        }
        let mut bb = b.to_vec();
        bb.resize(wide, 0.0);
        Few { i, o, wide, w: p, b: bb }
    }

    /// The numbers `at` of x stand at the inputs from + at: add their share to `to` (`wide` long).
    #[inline(always)]
    fn add(&self, from: usize, x: &[f32], at: &[u32], to: &mut [f32]) {
        let n = self.wide / NR;
        let mut s = 0;
        while s < n {
            let g = 4.min(n - s);
            match g {
                4 => self.strips::<4>(from, s, x, at, to),
                3 => self.strips::<3>(from, s, x, at, to),
                2 => self.strips::<2>(from, s, x, at, to),
                _ => self.strips::<1>(from, s, x, at, to),
            }
            s += g;
        }
    }

    #[inline(always)]
    fn strips<const G: usize>(&self, from: usize, s: usize, x: &[f32], at: &[u32], to: &mut [f32]) {
        let to = &mut to[s * NR..(s + G) * NR];
        let mut t = [[0.0f32; NR]; G]; // stays in registers
        for (t, to) in t.iter_mut().zip(to.chunks_exact(NR)) {
            t.copy_from_slice(to);
        }
        for &k in at {
            let v = x[k as usize];
            let w = &self.w[(from + k as usize) * self.wide + s * NR..][..G * NR];
            // G x NR numbers, as the line above checked
            let w = unsafe { &*(w.as_ptr() as *const [[f32; NR]; G]) };
            for g in 0..G {
                for j in 0..NR {
                    t[g][j] = w[g][j].mul_add(v, t[g][j]);
                }
            }
        }
        for (t, to) in t.iter().zip(to.chunks_exact_mut(NR)) {
            to.copy_from_slice(t);
        }
    }

    /// x: n rows of `i` -> out: n rows of `o`.
    #[inline(always)]
    fn run(&self, x: &[f32], n: usize, at: &mut Vec<u32>, row: &mut Vec<f32>, out: &mut Vec<f32>) {
        out.clear();
        for x in x[..n * self.i].chunks_exact(self.i) {
            let at = filled(x, at);
            row.clear();
            row.extend_from_slice(&self.b);
            self.add(0, x, at, row);
            out.extend_from_slice(&row[..self.o]);
        }
    }
}

/// The places in `x` that are not zero, in order.
#[inline(always)]
fn filled<'a>(x: &[f32], at: &'a mut Vec<u32>) -> &'a [u32] {
    if at.len() < x.len() {
        at.resize(x.len(), 0);
    }
    let mut n = 0;
    for (i, v) in x.chunks(NR).enumerate() {
        let mut any = 0u32;
        for a in v {
            any |= a.to_bits() << 1; // -0 counts as zero
        }
        if any != 0 {
            for (j, a) in v.iter().enumerate() {
                at[n] = (i * NR + j) as u32;
                n += (*a != 0.0) as usize;
            }
        }
    }
    &at[..n]
}

#[inline(always)]
fn kernel<const M: usize>(strip: &[f32], rows: &[f32], stride: usize, k0: usize, acc: &mut [[f32; NR]; MR]) {
    let kc = strip.len() / NR;
    assert!(rows.len() >= (M - 1) * stride + k0 + kc);
    let mut a = [[0.0f32; NR]; M];
    a.copy_from_slice(&acc[..M]);
    for (k, w) in strip.chunks_exact(NR).enumerate() {
        let w: &[f32; NR] = w.try_into().unwrap();
        for m in 0..M {
            // in range: checked once above
            let x = unsafe { *rows.get_unchecked(m * stride + k0 + k) };
            for j in 0..NR {
                a[m][j] = w[j].mul_add(x, a[m][j]);
            }
        }
    }
    acc[..M].copy_from_slice(&a);
}

#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = n.mul_add(-1.428_606_8e-6, n.mul_add(-0.693_145_75, x));
    let mut p = 1.0 / 5040.0f32;
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = p.mul_add(r, c);
    }
    // n is a whole number in [-126, 127]
    p * f32::from_bits(((unsafe { n.to_int_unchecked::<i32>() } + 127) as u32) << 23)
}

#[inline(always)]
fn erf(a: f32) -> f32 {
    let (t, s) = (a.abs(), a * a);
    let u = (-3.883_964_4e-3f32).mul_add(t, 2.425_462_2e-2);
    let mut r = (-1.728_534_7e-5f32).mul_add(t, 3.831_971_3e-4).mul_add(s, u);
    for c in [-1.067_778_8e-1, -6.348_467e-1, -1.287_175_1e-1] {
        r = r.mul_add(t, c);
    }
    let far = (1.0 - exp(r.mul_add(t, -t))).copysign(a);
    let mut q = -5.967_617e-4f32;
    for c in [4.991_194_3e-3, -2.676_813_4e-2, 1.128_199_25e-1, -3.761_253_4e-1, 1.283_791_7e-1] {
        q = q.mul_add(s, c);
    }
    let near = q.mul_add(a, a);
    if t > 0.927_734_4 {
        far
    } else {
        near
    }
}

#[inline(always)]
fn gelu(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = 0.5 * *x * (1.0 + erf(*x * std::f32::consts::FRAC_1_SQRT_2));
    }
}

#[inline(always)]
fn relu(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = x.max(0.0);
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

#[inline(always)]
fn tanh(x: f32) -> f32 {
    1.0 - 2.0 / (1.0 + exp(2.0 * x))
}

/// A 3x3 convolution with a border of one zero, for pictures that are mostly zero. Pictures lie channel last inside.
struct Conv {
    ch: usize,
    side: usize,
    new: usize,
    few: Few, // from the 9 x ch numbers of a window
    /// for every pixel the places of the new picture that see it, and where it stands in their window; those of pixel p: see[first[p]..first[p + 1]]
    see: Vec<(u32, u32)>,
    first: Vec<u32>,
}

impl Conv {
    /// w: (out, in, 3, 3) as torch keeps it.
    fn new(w: &[f32], b: &[f32], ch: usize, stride: usize, side: usize) -> Self {
        let o = b.len();
        let mut m = vec![0.0; o * 9 * ch];
        for r in 0..o {
            for c in 0..ch {
                for k in 0..9 {
                    m[r * 9 * ch + k * ch + c] = w[(r * ch + c) * 9 + k];
                }
            }
        }
        let new = side.div_ceil(stride);
        let (mut see, mut first) = (vec![], vec![0]);
        for p in 0..side * side {
            for q in 0..new * new {
                let (dy, dx) = ((p / side + 1).wrapping_sub(q / new * stride), (p % side + 1).wrapping_sub(q % new * stride));
                if dy < 3 && dx < 3 {
                    see.push((q as u32, (dy * 3 + dx) as u32));
                }
            }
            first.push(see.len() as u32);
        }
        Conv { ch, side, new, few: Few::new(&m, b, 9 * ch), see, first }
    }

    /// img: side x side x ch -> new x new x out. Pixel after pixel, so every place adds up its window in the window's own order.
    #[inline(always)]
    fn run(&self, img: &[f32], at: &mut Vec<u32>, out: &mut Vec<f32>) {
        let f = &self.few;
        out.clear();
        for _ in 0..self.new * self.new {
            out.extend_from_slice(&f.b);
        }
        for (px, x) in img[..self.side * self.side * self.ch].chunks_exact(self.ch).enumerate() {
            if x.iter().fold(0u32, |a, v| a | v.to_bits() << 1) == 0 {
                continue;
            }
            let at = filled(x, at);
            for &(q, k) in &self.see[self.first[px] as usize..self.first[px + 1] as usize] {
                f.add(k as usize * self.ch, x, at, &mut out[q as usize * f.wide..][..f.wide]);
            }
        }
        if f.wide != f.o {
            for q in 0..self.new * self.new {
                out.copy_within(q * f.wide..q * f.wide + f.o, q * f.o);
            }
            out.truncate(self.new * self.new * f.o);
        }
    }
}

struct Picture {
    c1: Conv,
    c2: Conv,
    fc: Few,
}

struct Lstm {
    w: usize,
    ih: Linear,
    hh: Linear,
    out: Linear,
}

/// D235, a residual block behind the trunk: x + b(relu(a(norm(x)))), norm = torch's LayerNorm.
struct Res {
    gain: Vec<f32>,
    shift: Vec<f32>,
    a: Linear,
    b: Linear,
}

impl Res {
    #[inline(always)]
    fn run(&self, x: &mut [f32], n: usize, s: &mut Vec<f32>, t: &mut Vec<f32>) {
        let h = self.gain.len();
        s.clear();
        for row in x[..n * h].chunks_exact(h) {
            let mean = row.iter().sum::<f32>() / h as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / h as f32;
            let by = 1.0 / (var + 1e-5).sqrt();
            s.extend(row.iter().zip(&self.gain).zip(&self.shift).map(|((v, g), b)| (v - mean) * by * g + b));
        }
        self.a.run(s, n, t);
        relu(t);
        self.b.run(t, n, s);
        for (x, v) in x.iter_mut().zip(s.iter()) {
            *x += v;
        }
    }
}

#[derive(Clone, Copy)]
struct At {
    me: usize,
    opp: usize,
    opp_w: usize,
    disc: usize,
    disc_w: usize,
    oob_me: usize,
    oob_me_w: usize,
    oob_opp: usize,
    oob_opp_w: usize,
    grid: usize,
    path: usize,
    path_w: usize,
    rec: usize,
    rec_me: usize,
    rec_opp: usize,
    rec_disc: usize,
}

const N_OPP: usize = 5;
const N_DISC: usize = 12;
const NEAR_OPP: usize = 2;
const NEAR_DISC: usize = 3;

#[derive(Default)]
struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    pic: Vec<f32>,
    trunk: Vec<f32>,
    at: Vec<u32>,
}

#[pyclass]
pub struct AllenNet {
    at: At,
    me: Linear,
    opp: [Linear; 2],
    disc: [Linear; 2],
    pics: [Picture; 2],
    trunk: Vec<Linear>,
    res: Vec<Res>,
    lstm: Option<Lstm>,
    heads: Vec<Linear>,
    extra: usize,
    s: Scratch,
}

type Mat<'py> = (PyReadonlyArray2<'py, f32>, PyReadonlyArray1<'py, f32>);
type Ker<'py> = (PyReadonlyArray4<'py, f32>, PyReadonlyArray1<'py, f32>);
type Block<'py> = (PyReadonlyArray1<'py, f32>, PyReadonlyArray1<'py, f32>, Mat<'py>, Mat<'py>);

fn fits(m: &Mat) -> PyResult<usize> {
    let (o, i) = m.0.as_array().dim();
    if m.1.as_array().len() != o {
        return Err(PyValueError::new_err("weights and bias do not fit"));
    }
    Ok(i)
}

fn lin(m: &Mat) -> PyResult<Linear> {
    let i = fits(m)?;
    Ok(Linear::new(m.0.as_slice()?, m.1.as_slice()?, i))
}

fn few(m: &Mat) -> PyResult<Few> {
    let i = fits(m)?;
    Ok(Few::new(m.0.as_slice()?, m.1.as_slice()?, i))
}

fn conv(m: &Ker, stride: usize, side: usize) -> PyResult<Conv> {
    let (o, c, h, w) = m.0.as_array().dim();
    if (h, w) != (3, 3) || m.1.as_array().len() != o {
        return Err(PyValueError::new_err("a 3x3 convolution is expected"));
    }
    Ok(Conv::new(m.0.as_slice()?, m.1.as_slice()?, c, stride, side))
}

impl AllenNet {
    /// One kind of entity: `slots` of them in every row; only those that exist go through the net. -> per row: mean, max, the `near` first ones
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn entities(net: &[Linear; 2], s: &mut Scratch, obs: &[f32], n: usize, d: usize, slots: usize, flag: usize, near: usize, parts: [(usize, usize); 3], to: usize, tw: usize) {
        let emb = net[1].o;
        s.a.clear();
        let mut who = Vec::with_capacity(n * 2);
        for r in 0..n {
            let row = &obs[r * d..(r + 1) * d];
            for k in 0..slots {
                if row[parts[0].0 + k * parts[0].1 + flag] > 0.5 {
                    for (at, w) in parts {
                        s.a.extend_from_slice(&row[at + k * w..at + (k + 1) * w]);
                    }
                    who.push((r, k));
                }
            }
        }
        net[0].run(&s.a, who.len(), &mut s.b);
        gelu(&mut s.b);
        net[1].run(&s.b, who.len(), &mut s.c);
        gelu(&mut s.c);
        let mut i = 0;
        for r in 0..n {
            let out = &mut s.trunk[r * tw + to..][..(2 + near) * emb];
            let (pool, first) = out.split_at_mut(2 * emb);
            let (mean, max) = pool.split_at_mut(emb);
            let from = i;
            while i < who.len() && who[i].0 == r {
                let h = &s.c[i * emb..(i + 1) * emb];
                for j in 0..emb {
                    mean[j] += h[j];
                    max[j] = if i == from { h[j] } else { max[j].max(h[j]) };
                }
                if who[i].1 < near {
                    first[who[i].1 * emb..][..emb].copy_from_slice(h);
                }
                i += 1;
            }
            let cnt = (i - from).max(1) as f32;
            for m in mean.iter_mut() {
                *m /= cnt;
            }
        }
    }

    #[inline(always)]
    fn answer(&mut self, obs: &[f32], extra: &[f32], n: usize, d: usize, state: Option<&[f32]>, out: &mut [f32], new_state: &mut [f32]) {
        let (at, s) = (self.at, &mut self.s);
        let emb = self.opp[1].o;
        let tw = self.trunk[0].i;
        s.trunk.clear();
        s.trunk.resize(n * tw, 0.0);
        // me
        s.a.clear();
        for r in 0..n {
            let row = &obs[r * d..(r + 1) * d];
            s.a.extend_from_slice(&row[..at.me]);
            s.a.extend_from_slice(&row[at.oob_me..at.oob_me + at.oob_me_w]);
            s.a.extend_from_slice(&row[at.rec..at.rec + at.rec_me]);
        }
        self.me.run(&s.a, n, &mut s.b);
        gelu(&mut s.b);
        let mw = self.me.o;
        for r in 0..n {
            s.trunk[r * tw..r * tw + mw].copy_from_slice(&s.b[r * mw..(r + 1) * mw]);
        }
        // the trunk's order: me, enemies (mean, max), discs (mean, max), nearest enemies, nearest discs, pictures, route, extra
        let (p_opp, p_disc) = (mw, mw + 2 * emb);
        let (n_opp, n_disc) = (mw + 4 * emb, mw + (4 + NEAR_OPP) * emb);
        let pic = n_disc + NEAR_DISC * emb;
        // each kind writes [mean, max, near...] in one piece behind the row's end, then the parts go to their places
        for (kind, net) in [&self.opp, &self.disc].into_iter().enumerate() {
            let (slots, flag, near, parts) = if kind == 0 {
                (N_OPP, 4, NEAR_OPP, [(at.opp, at.opp_w), (at.oob_opp, at.oob_opp_w), (at.rec + at.rec_me, at.rec_opp)])
            } else {
                (N_DISC, 6, NEAR_DISC, [(at.disc, at.disc_w), (0, 0), (at.rec + at.rec_me + N_OPP * at.rec_opp, at.rec_disc)])
            };
            let keep = std::mem::take(&mut s.trunk);
            let w = (2 + near) * emb;
            s.trunk = std::mem::take(&mut s.pic);
            s.trunk.clear();
            s.trunk.resize(n * w, 0.0);
            Self::entities(net, s, obs, n, d, slots, flag, near, parts, 0, w);
            let got = std::mem::replace(&mut s.trunk, keep);
            let (p, q) = if kind == 0 { (p_opp, n_opp) } else { (p_disc, n_disc) };
            for r in 0..n {
                let (g, t) = (&got[r * w..(r + 1) * w], &mut s.trunk[r * tw..(r + 1) * tw]);
                t[p..p + 2 * emb].copy_from_slice(&g[..2 * emb]);
                t[q..q + near * emb].copy_from_slice(&g[2 * emb..]);
            }
            s.pic = got;
        }
        // the map pictures
        let (mut from, mut to) = (at.grid, pic);
        for p in &self.pics {
            let (ch, side) = (p.c1.ch, p.c1.side);
            let flat = p.fc.i;
            s.pic.clear();
            s.pic.resize(n * flat, 0.0);
            for r in 0..n {
                let g = &obs[r * d + from..][..ch * side * side];
                s.a.clear();
                s.a.resize(ch * side * side, 0.0);
                for c in 0..ch {
                    for (i, v) in g[c * side * side..(c + 1) * side * side].iter().enumerate() {
                        s.a[i * ch + c] = *v;
                    }
                }
                p.c1.run(&s.a, &mut s.at, &mut s.b);
                relu(&mut s.b);
                p.c2.run(&s.b, &mut s.at, &mut s.c);
                relu(&mut s.c);
                let (o, cells) = (p.c2.few.o, p.c2.new * p.c2.new);
                let f = &mut s.pic[r * flat..(r + 1) * flat];
                for i in 0..cells {
                    for c in 0..o {
                        f[c * cells + i] = s.c[i * o + c];
                    }
                }
            }
            p.fc.run(&s.pic, n, &mut s.at, &mut s.c, &mut s.b);
            relu(&mut s.b);
            let o = p.fc.o;
            for r in 0..n {
                s.trunk[r * tw + to..][..o].copy_from_slice(&s.b[r * o..(r + 1) * o]);
            }
            from += ch * side * side;
            to += o;
        }
        for r in 0..n {
            let t = &mut s.trunk[r * tw + to..(r + 1) * tw];
            t[..at.path_w].copy_from_slice(&obs[r * d + at.path..][..at.path_w]);
            t[at.path_w..].copy_from_slice(&extra[r * self.extra..(r + 1) * self.extra]);
        }
        for l in &self.trunk {
            l.run(&s.trunk, n, &mut s.a);
            gelu(&mut s.a);
            std::mem::swap(&mut s.a, &mut s.trunk);
        }
        for q in &self.res {
            q.run(&mut s.trunk, n, &mut s.a, &mut s.b);
        }
        if let (Some(m), Some(old)) = (&self.lstm, state) {
            let w = m.w;
            let (h, c) = old.split_at(n * w);
            m.ih.run(&s.trunk, n, &mut s.a);
            m.hh.run(h, n, &mut s.b);
            let (nh, nc) = new_state.split_at_mut(n * w);
            for r in 0..n {
                let mut g = [0.0f32; 4];
                let (x, y) = (&s.a[r * 4 * w..(r + 1) * 4 * w], &s.b[r * 4 * w..(r + 1) * 4 * w]);
                for j in 0..w {
                    for (k, v) in g.iter_mut().enumerate() {
                        *v = x[k * w + j] + y[k * w + j];
                    }
                    let cell = sigmoid(g[1]).mul_add(c[r * w + j], sigmoid(g[0]) * tanh(g[2]));
                    nc[r * w + j] = cell;
                    nh[r * w + j] = sigmoid(g[3]) * tanh(cell);
                }
            }
            m.out.run(nh, n, &mut s.b);
            for (t, v) in s.trunk.iter_mut().zip(&s.b) {
                *t += v;
            }
        }
        let wide: usize = self.heads.iter().map(|h| h.o).sum();
        let mut to = 0;
        for h in &self.heads {
            h.run(&s.trunk, n, &mut s.a);
            for r in 0..n {
                out[r * wide + to..][..h.o].copy_from_slice(&s.a[r * h.o..(r + 1) * h.o]);
            }
            to += h.o;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn answer_avx(&mut self, obs: &[f32], extra: &[f32], n: usize, d: usize, state: Option<&[f32]>, out: &mut [f32], new_state: &mut [f32]) {
        self.answer(obs, extra, n, d, state, out, new_state)
    }
}

#[pymethods]
impl AllenNet {
    /// This build knows residual blocks.
    #[classattr]
    const RES: bool = true;

    /// On a Mac: from `rows` rows on the dense layers go to Apple's matrix unit (training; an exam must not depend on the size of a batch). -> does it?
    #[allow(unused_variables)]
    fn blas(&mut self, rows: usize) -> bool {
        #[cfg(target_os = "macos")]
        {
            let one = [&mut self.me].into_iter().chain(&mut self.opp).chain(&mut self.disc).chain(&mut self.trunk).chain(&mut self.heads);
            let core = self.lstm.iter_mut().flat_map(|m| [&mut m.ih, &mut m.hh, &mut m.out]);
            for l in one.chain(core).chain(self.res.iter_mut().flat_map(|r| [&mut r.a, &mut r.b])) {
                l.blas(rows);
            }
        }
        cfg!(target_os = "macos")
    }

    /// at: 16 places and widths in the inputs (`fastnet.py`); lstm: (ih, hh, out); res: (norm's weight, its bias, a, b) of every block.
    #[new]
    #[pyo3(signature = (at, me, opp, disc, near, far, trunk, lstm, heads, extra, res=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        at: [usize; 16], me: Mat, opp: (Mat, Mat), disc: (Mat, Mat), near: (Ker, Ker, Mat, usize), far: (Ker, Ker, Mat, usize), trunk: Vec<Mat>,
        lstm: Option<(Mat, Mat, Mat)>, heads: Vec<Mat>, extra: usize, res: Vec<Block>,
    ) -> PyResult<Self> {
        #[cfg(target_arch = "x86_64")]
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return Err(PyValueError::new_err("this CPU has no AVX2"));
        }
        let picture = |p: &(Ker, Ker, Mat, usize)| -> PyResult<Picture> { Ok(Picture { c1: conv(&p.0, 1, p.3)?, c2: conv(&p.1, 2, p.3)?, fc: few(&p.2)? }) };
        let [m, o, ow, di, dw, om, omw, oo, oow, g, p, pw, r, rm, ro, rd] = at;
        let net = AllenNet {
            at: At { me: m, opp: o, opp_w: ow, disc: di, disc_w: dw, oob_me: om, oob_me_w: omw, oob_opp: oo, oob_opp_w: oow, grid: g, path: p, path_w: pw, rec: r, rec_me: rm, rec_opp: ro, rec_disc: rd },
            me: lin(&me)?,
            opp: [lin(&opp.0)?, lin(&opp.1)?],
            disc: [lin(&disc.0)?, lin(&disc.1)?],
            pics: [picture(&near)?, picture(&far)?],
            trunk: trunk.iter().map(lin).collect::<PyResult<_>>()?,
            res: res.iter().map(|(g, s, a, b)| Ok(Res { gain: g.as_slice()?.to_vec(), shift: s.as_slice()?.to_vec(), a: lin(a)?, b: lin(b)? })).collect::<PyResult<_>>()?,
            lstm: match &lstm {
                None => None,
                Some((a, b, c)) => Some(Lstm { w: b.0.as_array().dim().1, ih: lin(a)?, hh: lin(b)?, out: lin(c)? }),
            },
            heads: heads.iter().map(lin).collect::<PyResult<_>>()?,
            extra,
            s: Scratch::default(),
        };
        let a = net.at;
        let emb = net.opp[1].o;
        let ok = net.me.i == a.me + a.oob_me_w + a.rec_me
            && net.opp[0].i == a.opp_w + a.oob_opp_w + a.rec_opp
            && net.disc[0].i == a.disc_w + a.rec_disc
            && net.opp[1].i == net.opp[0].o && net.disc[1].i == net.disc[0].o && net.disc[1].o == emb
            && net.pics.iter().all(|p| p.c2.ch == p.c1.few.o && p.fc.i == p.c2.new * p.c2.new * p.c2.few.o)
            && !net.trunk.is_empty()
            && net.trunk[0].i == net.me.o + emb * (4 + NEAR_OPP + NEAR_DISC) + net.pics[0].fc.o + net.pics[1].fc.o + a.path_w + extra
            && net.trunk.windows(2).all(|w| w[1].i == w[0].o)
            && net.heads.iter().all(|h| h.i == net.trunk[net.trunk.len() - 1].o)
            && net.res.iter().all(|r| {
                let h = net.trunk[net.trunk.len() - 1].o;
                r.gain.len() == h && r.shift.len() == h && r.a.i == h && r.b.i == r.a.o && r.b.o == h
            })
            && net.lstm.as_ref().is_none_or(|l| {
                let h = net.trunk[net.trunk.len() - 1].o;
                l.ih.i == h && l.ih.o == 4 * l.w && l.hh.o == 4 * l.w && l.out.i == l.w && l.out.o == h
            });
        if !ok {
            return Err(PyValueError::new_err("the parts of this net do not fit together"));
        }
        Ok(net)
    }

    #[pyo3(signature = (obs, extra, state))]
    /// obs (n, inputs), extra (n, more trunk inputs), state (2, n, w) -> all heads side by side (n, ...), new state
    fn run<'py>(
        &mut self, py: Python<'py>, obs: PyReadonlyArray2<'py, f32>, extra: PyReadonlyArray2<'py, f32>, state: Option<PyReadonlyArray3<'py, f32>>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Option<Bound<'py, PyArray3<f32>>>)> {
        let (n, d) = obs.as_array().dim();
        let a = self.at;
        let pics: usize = self.pics.iter().map(|p| p.c1.ch * p.c1.side * p.c1.side).sum();
        let need = [a.opp + N_OPP * a.opp_w, a.disc + N_DISC * a.disc_w, a.oob_opp + N_OPP * a.oob_opp_w, a.grid + pics, a.path + a.path_w, a.rec + a.rec_me + N_OPP * a.rec_opp + N_DISC * a.rec_disc];
        if need.iter().any(|x| *x > d) || extra.as_array().dim() != (n, self.extra) {
            return Err(PyValueError::new_err(format!("inputs {n} x {d}, extra {:?}: not what this net reads", extra.as_array().dim())));
        }
        let w = self.lstm.as_ref().map_or(0, |l| l.w);
        match &state {
            Some(s) if w == 0 || s.as_array().dim() != (2, n, w) => return Err(PyValueError::new_err("state of another size")),
            None if w > 0 => return Err(PyValueError::new_err("this net has a memory")),
            _ => {}
        }
        let mut out = Array2::<f32>::zeros((n, self.heads.iter().map(|h| h.o).sum()));
        let mut new = Array3::<f32>::zeros((2, n, w));
        let (o, e) = (obs.as_slice()?, extra.as_slice()?);
        let s = state.as_ref().map(|s| s.as_slice()).transpose()?;
        let (to, ns) = (out.as_slice_mut().unwrap(), new.as_slice_mut().unwrap());
        #[cfg(target_arch = "x86_64")]
        unsafe {
            self.answer_avx(o, e, n, d, s, to, ns)
        }
        #[cfg(not(target_arch = "x86_64"))]
        self.answer(o, e, n, d, s, to, ns);
        Ok((out.into_pyarray(py), (w > 0).then(|| new.into_pyarray(py))))
    }
}
