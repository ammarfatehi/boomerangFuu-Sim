//! The actor net of allen_bot (`policy.py`: ObsV2Encoder, the LSTM of `lstm.py`, the heads) for small batches on one CPU core.
//! Training only: rollout workers and their opponents. torch spends most of a small batch on starting each layer; here the weights are packed once.
//! Same function as torch to float32 rounding (`test_fastnet.py`), not the same last bits: a sum of a thousand products depends on its order.
//! What a move may be (`menu.py`) stays in Python. Rows are independent: the answer for one does not depend on who shares its batch.

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4};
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
    from: usize, // rows from which on Accelerate multiplies, or the unit itself
    #[cfg(target_os = "macos")]
    unit: Vec<f32>, // W as `sme` reads it, instead of `plain`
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
            #[cfg(target_os = "macos")]
            unit: vec![],
            w: p,
            b: bb,
        }
    }

    /// same: only where the bits are those of `run`'s own loop. Where the unit can be used directly they always are, and `from` is not asked either: it pays sooner there.
    #[cfg(target_os = "macos")]
    fn blas(&mut self, from: usize, same: bool) {
        let (i, o) = (self.i, self.o);
        #[cfg(target_arch = "aarch64")]
        if crate::sme::there() {
            if self.unit.is_empty() {
                self.unit = crate::sme::pack(i, o, |r, c| self.w[r / NR * NR * i + c * NR + r % NR]);
                self.from = crate::sme::from(i, o);
                if self.from == 1 {
                    self.w = vec![]; // nobody reads it then
                }
            }
            return;
        }
        let from = if same { from.max(Self::same_from(i, o)) } else { from };
        self.from = from;
        self.plain = (0..o * i).map(|k| self.w[(k / i / NR) * NR * i + k % i * NR + k / i % NR]).collect();
    }

    /// Apple's library gives a product to the matrix unit only when it is big enough, and there it adds up in the order of the inputs, as `run` does: the same bits, whoever
    /// shares the batch. Below that it goes another way. -> the rows from which on a layer of this size has our bits; never (MAX) if this Mac does not do it so.
    /// Tried out once per size and process, with numbers of which a third is zero.
    #[cfg(target_os = "macos")]
    fn same_from(i: usize, o: usize) -> usize {
        static KNOWN: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());
        if let Some(k) = KNOWN.lock().unwrap().iter().find(|k| (k.0, k.1) == (i, o)) {
            return k.2;
        }
        let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (i as u64) << 32 ^ o as u64;
        let mut draw = |n: usize, gaps: bool| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    if gaps && seed >> 8 & 3 == 0 { 0.0 } else { (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0 }
                })
                .collect()
        };
        let (w, b, x) = (draw(i * o, false), draw(o, false), draw(i * 67, true));
        let (own, mut unit) = (Linear::new(&w, &b, i), Linear::new(&w, &b, i));
        unit.blas(1, false);
        let (mut p, mut q) = (vec![], vec![]);
        let mut same = |n: usize| {
            own.run(&x, n, &mut p);
            unit.run(&x, n, &mut q);
            p.iter().zip(&q).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        let least = 40_960usize.div_ceil(i * o).clamp(2, 16);
        let from = if [least, least + 1, least + 2, 2 * least + 1, 16, 17, 31, 48, 67].into_iter().filter(|n| *n >= least).all(&mut same) { least } else { usize::MAX };
        KNOWN.lock().unwrap().push((i, o, from));
        from
    }

    /// x: n rows of `i`, row by row -> out: n rows of `o`.
    #[inline(always)]
    fn run(&self, x: &[f32], n: usize, out: &mut Vec<f32>) {
        assert!(x.len() >= n * self.i);
        out.clear();
        #[cfg(target_os = "macos")]
        if n >= self.from {
            #[cfg(target_arch = "aarch64")]
            if !self.unit.is_empty() {
                out.resize(n * self.o, 0.0);
                return crate::sme::run(&self.unit, &self.b, self.i, self.o, x, n, out);
            }
            for _ in 0..n {
                out.extend_from_slice(&self.b[..self.o]);
            }
            let (m, o, i) = (n as i32, self.o as i32, self.i as i32);
            // row major (101), x as it is (111), W turned round (112); x is n x i (checked above), W o x i, out n x o
            unsafe { cblas_sgemm(101, 111, 112, m, o, i, 1.0, x.as_ptr(), i, self.plain.as_ptr(), i, 1.0, out.as_mut_ptr(), o) };
            return;
        }
        out.resize(n * self.o, 0.0);
        if n == 1 {
            return self.row(&x[..self.i], out);
        }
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

    /// One row. A sum takes its next number only when it has the last one; six strips at once fill the time between. The same sums in the same order as above.
    #[inline(always)]
    fn row(&self, x: &[f32], out: &mut [f32]) {
        let (i, strips) = (self.i, self.b.len() / NR);
        assert!(x.len() == i && out.len() == self.o && self.w.len() == strips * NR * i);
        macro_rules! together {
            ($s:expr, $($a:ident $g:literal)*) => {{
                // in range: s + g < strips, k < i
                let (w, b, mut t) = (unsafe { self.w.as_ptr().add($s * NR * i) }, unsafe { self.b.as_ptr().add($s * NR) }, [0.0f32; NR]);
                $(let mut $a = unsafe { wide::V::load(b.add($g * NR)) };)*
                for (k, v) in x.iter().enumerate() {
                    unsafe {
                        let v = wide::all(*v);
                        $($a.add(&wide::V::load(w.add(($g * i + k) * NR)), v);)*
                    }
                }
                $(
                    unsafe { $a.store(t.as_mut_ptr()) };
                    let at = ($s + $g) * NR;
                    let to = NR.min(self.o - at);
                    out[at..at + to].copy_from_slice(&t[..to]);
                )*
            }};
        }
        let mut s = 0;
        while s < strips {
            match strips - s {
                1 => together!(s, a 0),
                2 => together!(s, a 0 b 1),
                3 => together!(s, a 0 b 1 c 2),
                4 => together!(s, a 0 b 1 c 2 d 3),
                5 => together!(s, a 0 b 1 c 2 d 3 e 4),
                _ => together!(s, a 0 b 1 c 2 d 3 e 4 f 5),
            }
            s += 6;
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
        assert!(to.len() >= self.wide);
        macro_rules! strips {
            ($s:expr, $($a:ident $g:literal)*) => {{
                let to = unsafe { to.as_mut_ptr().add($s * NR) };
                $(let mut $a = unsafe { wide::V::load(to.add($g * NR)) };)*
                for &k in at {
                    let v = unsafe { wide::all(x[k as usize]) };
                    let w = self.w[(from + k as usize) * self.wide..][..self.wide].as_ptr();
                    unsafe { $($a.add(&wide::V::load(w.add(($s + $g) * NR)), v);)* }
                }
                $(unsafe { $a.store(to.add($g * NR)) };)*
            }};
        }
        let mut s = 0;
        while s < n {
            match n - s {
                1 => strips!(s, a 0),
                2 => strips!(s, a 0 b 1),
                3 => strips!(s, a 0 b 1 c 2),
                _ => strips!(s, a 0 b 1 c 2 d 3),
            }
            s += 4;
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
    let whole = x.chunks_exact(NR);
    let (rest, from) = (whole.remainder(), x.len() - x.len() % NR);
    for (i, v) in whole.enumerate() {
        let mut m = unsafe { wide::V::load(v.as_ptr()).filled() };
        while m != 0 {
            at[n] = (i * NR) as u32 + m.trailing_zeros();
            n += 1;
            m &= m - 1;
        }
    }
    for (j, v) in rest.iter().enumerate() {
        if *v != 0.0 {
            at[n] = (from + j) as u32;
            n += 1;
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

/// Sixteen numbers in registers. Left to itself the compiler put the sums of a window back into memory after every step, which took five times as long.
#[cfg(target_arch = "x86_64")]
mod wide {
    use std::arch::x86_64::*;
    pub type X = __m256;
    #[derive(Clone, Copy)]
    pub struct V([__m256; 2]);
    /// All of these only where there is AVX2 and FMA (AllenNet::new), and inlined into AllenNet::answer_avx. p: 16 numbers.
    impl V {
        #[inline(always)]
        pub unsafe fn load(p: *const f32) -> V {
            V([_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))])
        }
        #[inline(always)]
        pub unsafe fn add(&mut self, w: &V, x: X) {
            self.0[0] = _mm256_fmadd_ps(w.0[0], x, self.0[0]);
            self.0[1] = _mm256_fmadd_ps(w.0[1], x, self.0[1]);
        }
        #[inline(always)]
        pub unsafe fn store(&self, p: *mut f32) {
            _mm256_storeu_ps(p, self.0[0]);
            _mm256_storeu_ps(p.add(8), self.0[1]);
        }
        /// which of them are not zero: bit j for number j
        #[inline(always)]
        pub unsafe fn filled(&self) -> u16 {
            let z = _mm256_setzero_ps();
            (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(self.0[0], z)) | _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(self.0[1], z)) << 8) as u16
        }
        /// max(0, this) -> p; which of them are more than zero
        #[inline(always)]
        pub unsafe fn relu(&self, p: *mut f32) -> u16 {
            let z = _mm256_setzero_ps();
            let (a, b) = (_mm256_max_ps(self.0[0], z), _mm256_max_ps(self.0[1], z));
            _mm256_storeu_ps(p, a);
            _mm256_storeu_ps(p.add(8), b);
            (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(a, z)) | _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(b, z)) << 8) as u16
        }
    }
    #[inline(always)]
    pub unsafe fn all(x: f32) -> X {
        _mm256_set1_ps(x)
    }
}
#[cfg(target_arch = "aarch64")]
mod wide {
    use std::arch::aarch64::*;
    pub type X = float32x4_t;
    #[derive(Clone, Copy)]
    pub struct V([float32x4_t; 4]);
    /// p: 16 numbers.
    impl V {
        #[inline(always)]
        pub unsafe fn load(p: *const f32) -> V {
            V([vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))])
        }
        #[inline(always)]
        pub unsafe fn add(&mut self, w: &V, x: X) {
            self.0[0] = vfmaq_f32(self.0[0], w.0[0], x);
            self.0[1] = vfmaq_f32(self.0[1], w.0[1], x);
            self.0[2] = vfmaq_f32(self.0[2], w.0[2], x);
            self.0[3] = vfmaq_f32(self.0[3], w.0[3], x);
        }
        #[inline(always)]
        pub unsafe fn store(&self, p: *mut f32) {
            for (k, v) in self.0.iter().enumerate() {
                vst1q_f32(p.add(4 * k), *v);
            }
        }
        /// four answers, all bits or none each -> bit j for number j
        #[inline(always)]
        unsafe fn bits(a: [uint32x4_t; 4]) -> u16 {
            let bit = vld1q_u16([1u16, 2, 4, 8, 16, 32, 64, 128].as_ptr());
            let two = |a, b| vaddvq_u16(vandq_u16(bit, vcombine_u16(vmovn_u32(a), vmovn_u32(b))));
            two(a[0], a[1]) | two(a[2], a[3]) << 8
        }
        /// which of them are not zero: bit j for number j
        #[inline(always)]
        pub unsafe fn filled(&self) -> u16 {
            let on = |k: usize| vmvnq_u32(vceqzq_f32(self.0[k]));
            V::bits([on(0), on(1), on(2), on(3)])
        }
        /// max(0, this) -> p; which of them are more than zero
        #[inline(always)]
        pub unsafe fn relu(&self, p: *mut f32) -> u16 {
            let z = vdupq_n_f32(0.0);
            let up = |k: usize| {
                let v = vmaxq_f32(self.0[k], z);
                vst1q_f32(p.add(4 * k), v);
                vcgtq_f32(v, z)
            };
            V::bits([up(0), up(1), up(2), up(3)])
        }
    }
    #[inline(always)]
    pub unsafe fn all(x: f32) -> X {
        vdupq_n_f32(x)
    }
}
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod wide {
    pub type X = f32;
    #[derive(Clone, Copy)]
    pub struct V([f32; 16]);
    /// p: 16 numbers.
    impl V {
        #[inline(always)]
        pub unsafe fn load(p: *const f32) -> V {
            V(*(p as *const [f32; 16]))
        }
        #[inline(always)]
        pub unsafe fn add(&mut self, w: &V, x: X) {
            for (a, w) in self.0.iter_mut().zip(&w.0) {
                *a = w.mul_add(x, *a);
            }
        }
        #[inline(always)]
        pub unsafe fn store(&self, p: *mut f32) {
            *(p as *mut [f32; 16]) = self.0;
        }
        /// which of them are not zero: bit j for number j
        #[inline(always)]
        pub unsafe fn filled(&self) -> u16 {
            self.0.iter().enumerate().fold(0, |m, (j, a)| m | ((*a != 0.0) as u16) << j)
        }
        /// max(0, this) -> p; which of them are more than zero
        #[inline(always)]
        pub unsafe fn relu(&self, p: *mut f32) -> u16 {
            let mut m = 0;
            for (j, a) in self.0.iter().enumerate() {
                *p.add(j) = a.max(0.0);
                m |= ((*a > 0.0) as u16) << j;
            }
            m
        }
    }
    #[inline(always)]
    pub unsafe fn all(x: f32) -> X {
        x
    }
}

/// What a picture needs on its way through the net.
#[derive(Default)]
struct Canvas {
    planes: Vec<f32>,         // the picture with a border of zeros, channel after channel
    steps: Vec<(u32, u32)>,   // the numbers of a window in their order: where they stand seen from its corner, and their place in the window
    mid: Vec<f32>,            // after the first layer: 16 numbers a pixel, with a border of zeros
    full: Vec<u16>,           // which of these 16 are not zero
}

struct Picture {
    c1: Conv,
    c2: Conv,
    fc: Few,
    dense: Option<Linear>, // fc once more for Apple's matrix unit, if asked for (AllenNet::blas)
}

impl Picture {
    /// Sixteen channels after the first layer, as all our nets have: then `run` can be asked.
    fn usual(&self) -> bool {
        self.c1.few.o == NR && self.c2.ch == NR && self.c2.few.o == 2 * NR && self.c1.new == self.c1.side && self.c2.side == self.c1.side
    }

    /// Both layers at once. The same sums in the same order as Conv::run, so the same bits; but a place stays in the registers until all of its window is added up, and
    /// whole channels that are empty are left out (first layer), or single numbers that are zero (second layer). A zero more or less in a sum changes nothing.
    /// img: channel after channel, side x side -> new x new x 32
    #[inline(always)]
    fn run(&self, img: &[f32], v: &mut Canvas, out: &mut Vec<f32>) {
        let (ch, side, s2) = (self.c1.ch, self.c1.side, self.c1.side + 2);
        let Canvas { planes, steps, mid, full } = v;
        planes.clear();
        planes.resize(ch * s2 * s2, 0.0);
        steps.clear();
        let mut used = 0u32;
        for c in 0..ch {
            let plane = &img[c * side * side..(c + 1) * side * side];
            if plane.iter().fold(0u32, |a, v| a | v.to_bits() << 1) != 0 {
                used |= 1 << c;
                for (y, row) in plane.chunks_exact(side).enumerate() {
                    planes[(c * s2 + y + 1) * s2 + 1..][..side].copy_from_slice(row);
                }
            }
        }
        for k in 0..9 {
            for c in (0..ch).filter(|c| used >> c & 1 == 1) {
                steps.push((((c * s2 + k / 3) * s2 + k % 3) as u32, (k * ch + c) as u32));
            }
        }
        mid.clear();
        mid.resize(s2 * s2 * NR, 0.0);
        full.clear();
        full.resize(s2 * s2, 0);
        for y in 0..side {
            let mut x = 0;
            while x < side {
                let m = MR.min(side - x);
                let (to, on) = (&mut mid[((y + 1) * s2 + x + 1) * NR..][..m * NR], &mut full[(y + 1) * s2 + x + 1..][..m]);
                self.first(m, planes, steps, y * s2 + x, to, on);
                x += m;
            }
        }
        let new = self.c2.new;
        out.clear();
        out.resize(new * new * 2 * NR, 0.0);
        for y in 0..new {
            let mut x = 0;
            while x < new {
                let m = 2.min(new - x);
                let to = &mut out[(y * new + x) * 2 * NR..][..m * 2 * NR];
                self.second(m, mid, full, 2 * y * s2 + 2 * x, to);
                x += m;
            }
        }
    }

    /// `m` places side by side, the first layer and its ReLU. at: the corner of the first window; on: what is not zero of each place
    #[inline(always)]
    fn first(&self, m: usize, planes: &[f32], steps: &[(u32, u32)], at: usize, out: &mut [f32], on: &mut [u16]) {
        let f = &self.c1.few;
        assert!(f.b.len() >= NR && out.len() >= m * NR && on.len() >= m);
        // every sum is a variable of its own: in an array the compiler writes them to memory after every step
        macro_rules! places {
            ($n:literal, $($a:ident $m:literal)*) => {{
                $(let mut $a = unsafe { wide::V::load(f.b.as_ptr()) };)*
                for &(p, k) in steps {
                    let (w, x) = (f.w[k as usize * NR..][..NR].as_ptr(), planes[at + p as usize..][..$n].as_ptr());
                    unsafe {
                        let w = wide::V::load(w);
                        $($a.add(&w, wide::all(*x.add($m)));)*
                    }
                }
                $(on[$m] = unsafe { $a.relu(out.as_mut_ptr().add($m * NR)) };)*
            }};
        }
        match m {
            1 => places!(1, a 0),
            2 => places!(2, a 0 b 1),
            3 => places!(3, a 0 b 1 c 2),
            4 => places!(4, a 0 b 1 c 2 d 3),
            5 => places!(5, a 0 b 1 c 2 d 3 e 4),
            _ => places!(6, a 0 b 1 c 2 d 3 e 4 f 5),
        }
    }

    /// One or two places side by side, the second layer (every other place) and its ReLU: what is not zero for one of them is added for both.
    #[inline(always)]
    fn second(&self, m: usize, mid: &[f32], full: &[u16], at: usize, out: &mut [f32]) {
        let (f, s2) = (&self.c2.few, self.c2.side + 2);
        assert!(f.b.len() >= 2 * NR && out.len() >= m * 2 * NR);
        macro_rules! places {
            ($n:literal, $($a:ident $b:ident $m:literal)*) => {{
                $(let (mut $a, mut $b) = unsafe { (wide::V::load(f.b.as_ptr()), wide::V::load(f.b.as_ptr().add(NR))) };)*
                for dy in 0..3 {
                    let px = at + dy * s2;
                    let x = mid[px * NR..][..(2 * $n + 1) * NR].as_ptr();
                    let on = &full[px..][..2 * $n + 1];
                    let w = f.w[dy * 3 * NR * 2 * NR..][..3 * NR * 2 * NR].as_ptr();
                    let mut any = 0u64;
                    $(any |= on[2 * $m] as u64 | (on[2 * $m + 1] as u64) << 16 | (on[2 * $m + 2] as u64) << 32;)*
                    while any != 0 {
                        let k = any.trailing_zeros() as usize; // below 48: inside of both pieces cut above
                        any &= any - 1;
                        unsafe {
                            let (w0, w1) = (wide::V::load(w.add(k * 2 * NR)), wide::V::load(w.add(k * 2 * NR + NR)));
                            $(
                                let v = wide::all(*x.add(2 * $m * NR + k));
                                $a.add(&w0, v);
                                $b.add(&w1, v);
                            )*
                        }
                    }
                }
                $(unsafe {
                    $a.relu(out.as_mut_ptr().add(2 * $m * NR));
                    $b.relu(out.as_mut_ptr().add((2 * $m + 1) * NR));
                })*
            }};
        }
        if m == 2 {
            places!(2, a b 0 c d 1)
        } else {
            places!(1, a b 0)
        }
    }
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
    canvas: Canvas,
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
                if p.usual() {
                    p.run(g, &mut s.canvas, &mut s.c);
                } else {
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
                }
                let (o, cells) = (p.c2.few.o, p.c2.new * p.c2.new);
                let f = &mut s.pic[r * flat..(r + 1) * flat];
                for i in 0..cells {
                    for c in 0..o {
                        f[c * cells + i] = s.c[i * o + c];
                    }
                }
            }
            match &p.dense {
                #[cfg(target_os = "macos")]
                Some(l) if n >= l.from => l.run(&s.pic, n, &mut s.b),
                _ => p.fc.run(&s.pic, n, &mut s.at, &mut s.c, &mut s.b),
            }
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
    /// And `blas(.., same=True)`.
    #[classattr]
    const SAME: bool = true;

    /// Is the matrix unit used directly here (sme.rs)?
    #[staticmethod]
    fn unit() -> bool {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        return crate::sme::there();
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        false
    }

    /// On a Mac: from `rows` rows on the dense layers go to Apple's matrix unit. -> does it?
    /// pictures: the layer behind the pictures too. It is mostly zeros and its weights are there twice then, 1.3 MB: for a net that is asked for many rows and keeps its weights.
    /// same: only where the bits are those of our own sums (exams: an answer must not depend on how many ask; Speed 35). Without it a small layer may round in another way.
    #[pyo3(signature = (rows, pictures=false, same=false))]
    #[allow(unused_variables)]
    fn blas(&mut self, rows: usize, pictures: bool, same: bool) -> bool {
        #[cfg(target_os = "macos")]
        {
            let one = [&mut self.me].into_iter().chain(&mut self.opp).chain(&mut self.disc).chain(&mut self.trunk).chain(&mut self.heads);
            let core = self.lstm.iter_mut().flat_map(|m| [&mut m.ih, &mut m.hh, &mut m.out]);
            for l in one.chain(core).chain(self.res.iter_mut().flat_map(|r| [&mut r.a, &mut r.b])) {
                l.blas(rows, same);
            }
            for p in self.pics.iter_mut().filter(|_| pictures) {
                let (i, o, wide) = (p.fc.i, p.fc.o, p.fc.wide);
                let w: Vec<f32> = (0..o * i).map(|k| p.fc.w[k % i * wide + k / i]).collect();
                let mut l = Linear::new(&w, &p.fc.b[..o], i);
                l.blas(rows, same);
                l.w = vec![]; // for fewer rows there is `fc`
                p.dense = Some(l);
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
        let picture = |p: &(Ker, Ker, Mat, usize)| -> PyResult<Picture> { Ok(Picture { c1: conv(&p.0, 1, p.3)?, c2: conv(&p.1, 2, p.3)?, fc: few(&p.2)?, dense: None }) };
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

/// One of the columns for every row, by chance, with the odds softmax(x) (policy.draw; Speed 47). dice: a number in [0, 1) per row
#[pyfunction]
pub fn allen_draw<'py>(py: Python<'py>, x: PyReadonlyArray2<'py, f32>, dice: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let (rows, n) = x.as_array().dim();
    let (x, dice) = (x.as_slice()?, dice.as_slice()?);
    if n == 0 || dice.len() != rows {
        return Err(pyo3::exceptions::PyValueError::new_err("allen_draw: shapes"));
    }
    let mut sums = vec![0.0f32; n];
    let mut out = Vec::with_capacity(rows);
    for (q, &d) in x.chunks_exact(n).zip(dice) {
        let top = q.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let mut all = 0.0f32;
        for (s, &v) in sums.iter_mut().zip(q) {
            if v - top > -110.0 || v.is_nan() {
                all += (v - top).exp(); // below that it is 0
            }
            *s = all;
        }
        if !(all > 0.0 && all.is_finite()) {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("allen_draw: a row with inf or nan, or nothing to choose from"));
        }
        // the first place whose share of the sum is not below the dice; the last one holds everything
        out.push(sums[..n - 1].partition_point(|&s| ((s / all) as f64) < d) as i64);
    }
    Ok(PyArray1::from_vec(py, out))
}
