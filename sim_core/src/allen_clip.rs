//! Rust port of the pay learned from clips (`allen_bot/clipreward.py`: ClipReward.tick with `clipgroups.frame`, `clipnet.turned` and `guess`): the last second of
//! every match, and what a little net believes about it. Training only: numpy stays the reference, `test_clipreward.py` compares the two. What the net is
//! shown is the same to the last bit; its sums run in another order than BLAS's, so its answer differs by rounding.

use crate::allen_inputs::{hyp, yes};
use numpy::{IntoPyArray, PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const OBS: usize = 269;
const K: usize = 24; // clipgroups.CH
const OUT: usize = 24; // columns of clipnet.turned
const DISC: usize = 89;
const RAY: usize = 233;

/// clipgroups.frame of one match: its two players' observations
fn frame(obs: &[f32], wh: [f32; 2]) -> [f32; K] {
    let mut f = [0f32; K];
    for s in 0..2 {
        let o = &obs[s * OBS..(s + 1) * OBS];
        let p = [o[0] * wh[0] * 0.5, o[1] * wh[1] * 0.5];
        f[7 * s..7 * s + 2].copy_from_slice(&p);
        for (j, k) in [9, 10, 11, 7, 6].into_iter().enumerate() {
            f[7 * s + 2 + j] = yes(o[k] > 0.5);
        }
        f[22 + s] = (0..16).map(|k| o[RAY + 1 + 2 * k]).fold(f32::INFINITY, f32::min) * hyp(wh);
        if let Some(d) = o[DISC..DISC + 144].chunks_exact(12).find(|d| d[6] > 0.5 && d[7] > 0.5 && d[10] < 0.5 && hyp([d[2], d[3]]) > 0.0) {
            f[14 + 4 * s..18 + 4 * s].copy_from_slice(&[1.0, p[0] + d[0] * wh[0], p[1] + d[1] * wh[1], yes(d[9] > 0.5)]);
        }
    }
    f
}

/// ndarray.mean of up to 128 float32: pairwise
fn mean(a: &[f32]) -> f32 {
    let (mut r, m) = ([0f32; 8], a.len() / 8 * 8);
    for c in a[..m].chunks_exact(8) {
        (0..8).for_each(|i| r[i] += c[i]);
    }
    let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    a[m..].iter().for_each(|x| s += x);
    s / a.len() as f32
}

/// clipnet.turned of one window, laid flat: every second tick, turned so that he stands in the middle and I come from the same side
fn turned(x: &[[f32; K]], out: &mut Vec<f32>) {
    let (w, end) = (x.len(), x[x.len() - 1]);
    let he = [end[7], end[8]];
    let mut u = [he[0] - end[0], he[1] - end[1]];
    let d = hyp(u).max(1e-6);
    u = [u[0] / d, u[1] / d];
    let mut p = [[[0f32; 2]; 128]; 4]; // me, he, my disc, his disc
    for (k, c) in [0, 7, 15, 19].into_iter().enumerate() {
        for t in 0..w {
            let r = [x[t][c] - he[0], x[t][c + 1] - he[1]];
            p[k][t] = [0.0 + r[0] * u[0] + r[1] * u[1], r[1] * u[0] - r[0] * u[1]];
        }
    }
    let mut y = [0f32; 128];
    (0..w).for_each(|t| y[t] = p[0][t][1]);
    let m = mean(&y[..w]) + 1e-9;
    let s = if m > 0.0 { 1.0 } else if m < 0.0 { -1.0 } else { m };
    p.iter_mut().for_each(|q| q[..w].iter_mut().for_each(|v| v[1] *= s));
    let speed = |q: &[[f32; 2]; 128], t: usize, j: usize| (if t + 1 == w { q[t][j] - q[t - 1][j] } else { (q[t + 1][j] - q[t - 1][j]) / 2.0 }) * 10.0;
    out.clear();
    for t in (1..w).step_by(2) {
        for q in &p[..2] {
            out.extend([q[t][0], q[t][1], speed(q, t, 0), speed(q, t, 1)]);
        }
        for (k, c) in [(2, 14), (3, 18)] {
            let g = yes(x[t][c] > 0.5);
            out.extend([g, p[k][t][0] * g, p[k][t][1] * g]);
        }
        out.extend_from_slice(&x[t][2..7]);
        out.extend_from_slice(&x[t][9..14]);
    }
}

#[pyclass]
pub struct AllenClip {
    w: usize,
    lead: i32,
    every: u64,
    low: f32,
    range: f32,
    t: u64,
    ring: Vec<[f32; K]>, // (n, 2 w): every frame twice, so that the last w always lie in one piece
    held: Vec<[f32; K]>,
    age: Vec<usize>,
    best: Vec<f32>,
    wait: Vec<i32>,
    mean: Vec<f32>,
    std: Vec<f32>,
    layers: Vec<(Vec<f32>, Vec<f32>)>, // weights (in, out) by rows, bias
}

impl AllenClip {
    fn believe(&self, f: &[f32]) -> f32 {
        let mut h: Vec<f32> = f.iter().zip(self.mean.iter().zip(&self.std)).map(|(x, (m, s))| ((x - m) / s).clamp(-5.0, 5.0)).collect();
        for (i, (w, b)) in self.layers.iter().enumerate() {
            let mut o = b.clone();
            for (x, row) in h.iter().zip(w.chunks_exact(b.len())) {
                if *x != 0.0 {
                    o.iter_mut().zip(row).for_each(|(o, w)| *o += x * w);
                }
            }
            if i + 1 < self.layers.len() {
                o.iter_mut().for_each(|v| *v = v.max(0.0));
            }
            h = o;
        }
        let p = 1.0 / (1.0 + (-h[0]).exp());
        ((p - self.low) / self.range).clamp(0.0, 1.0)
    }
}

#[pymethods]
impl AllenClip {
    #[new]
    fn new(n: usize, w: usize, lead: i32, every: u64, low: f64, high: f64) -> PyResult<Self> {
        if !(2..=128).contains(&w) {
            return Err(PyValueError::new_err("a window has 2 to 128 ticks"));
        }
        Ok(Self {
            w, lead, every, low: low as f32, range: (high - low) as f32, t: 0, ring: vec![[0.0; K]; n * 2 * w], held: vec![[0.0; K]; n * w], age: vec![0; n], best: vec![0.0; n], wait: vec![-1; n],
            mean: vec![], std: vec![], layers: vec![],
        })
    }

    /// The weights of clipreward.train: m, s, and per layer (in, out) and (out,)
    fn load(&mut self, m: PyReadonlyArray1<f32>, s: PyReadonlyArray1<f32>, layers: Vec<(PyReadonlyArray2<f32>, PyReadonlyArray1<f32>)>) -> PyResult<()> {
        let mut width = self.w / 2 * OUT;
        let mut new = vec![];
        for (w, b) in &layers {
            if w.shape() != [width, b.len()] {
                return Err(PyValueError::new_err(format!("a layer of {:?} where {width} come in", w.shape())));
            }
            width = b.len();
            new.push((w.as_array().iter().copied().collect(), b.as_array().iter().copied().collect()));
        }
        if m.len() != self.w / 2 * OUT || s.len() != m.len() || width != 1 {
            return Err(PyValueError::new_err("AllenClip.load: widths"));
        }
        (self.mean, self.std, self.layers) = (m.as_array().iter().copied().collect(), s.as_array().iter().copied().collect(), new);
        Ok(())
    }

    /// ClipReward.tick -> (N,) how much of the full pay is newly earned, and the fakes (k, w, 24)
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn tick<'py>(
        &mut self, py: Python<'py>, obs: PyReadonlyArray3<f32>, wh: PyReadonlyArray2<f32>, killed: PyReadonlyArray1<bool>, live: PyReadonlyArray1<bool>, fin: PyReadonlyArray1<bool>,
        wild: PyReadonlyArray1<bool>,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray3<f32>>)> {
        let (n, w, seats) = (self.age.len(), self.w, obs.shape()[1]);
        let (obs, wh, killed, live, fin, wild) = (obs.as_slice()?, wh.as_slice()?, killed.as_slice()?, live.as_slice()?, fin.as_slice()?, wild.as_slice()?);
        if seats < 2 || obs.len() != n * seats * OBS || wh.len() != 2 * n || [killed.len(), live.len(), fin.len(), wild.len()] != [n; 4] || self.layers.is_empty() {
            return Err(PyValueError::new_err("AllenClip.tick: shapes, or no weights yet"));
        }
        let (mut out, mut fakes, mut f) = (vec![0f32; n], Vec::<f32>::new(), Vec::with_capacity(w / 2 * OUT));
        let at = (self.t % w as u64) as usize; // where this tick's frame goes, and where the window before it begins
        self.t += 1;
        for e in 0..n {
            let base = e * 2 * w;
            // (from a full pay on, looking again changes nothing but the clip that is kept)
            if live[e] && self.age[e] >= w && (killed[e] || self.t % self.every == 0) && self.best[e] < 1.0 {
                let x = &self.ring[base + at..base + at + w];
                turned(x, &mut f);
                let v = self.believe(&f);
                if v > self.best[e] {
                    if !wild[e] {
                        out[e] = v - self.best[e];
                        self.held[e * w..(e + 1) * w].copy_from_slice(x);
                        self.wait[e] = self.lead;
                    }
                    self.best[e] = v;
                }
            }
            if killed[e] {
                self.wait[e] = -1;
            }
            if self.wait[e] == 0 || (fin[e] && self.wait[e] > 0) {
                fakes.extend(self.held[e * w..(e + 1) * w].iter().flatten());
                self.wait[e] = -1;
            } else if self.wait[e] > 0 {
                self.wait[e] -= 1;
            }
            let now = frame(&obs[e * seats * OBS..(e * seats + 2) * OBS], [wh[2 * e], wh[2 * e + 1]]);
            self.ring[base + at] = now;
            self.ring[base + at + w] = now;
            self.age[e] = if fin[e] { 0 } else { self.age[e] + live[e] as usize };
            if fin[e] {
                self.best[e] = 0.0;
            }
        }
        let k = fakes.len() / (w * K);
        Ok((out.into_pyarray(py), fakes.into_pyarray(py).reshape([k, w, K])?))
    }

    /// For the test: what the net is shown about windows (M, w, 24), and what they are worth
    #[allow(clippy::type_complexity)]
    fn shown<'py>(&self, py: Python<'py>, x: PyReadonlyArray3<f32>) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>)> {
        if x.shape()[1..] != [self.w, K] {
            return Err(PyValueError::new_err("windows of another size"));
        }
        let (mut all, mut worth, mut f) = (vec![], vec![], vec![]);
        for c in x.as_slice()?.chunks_exact(self.w * K) {
            let rows: Vec<[f32; K]> = c.chunks_exact(K).map(|r| r.try_into().unwrap()).collect();
            turned(&rows, &mut f);
            all.extend_from_slice(&f);
            worth.push(self.believe(&f));
        }
        Ok((all.into_pyarray(py), worth.into_pyarray(py)))
    }

    /// For the test: frames, ages, best so far, ticks to wait; the frames of every match in order of time
    #[allow(clippy::type_complexity)]
    fn state<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyArray3<f32>>, Vec<usize>, Vec<f32>, Vec<i32>)> {
        let (n, at) = (self.age.len(), (self.t % self.w as u64) as usize);
        let x: Vec<f32> = (0..n).flat_map(|e| self.ring[e * 2 * self.w + at..e * 2 * self.w + at + self.w].iter().flatten().copied()).collect();
        Ok((x.into_pyarray(py).reshape([n, self.w, K])?, self.age.clone(), self.best.clone(), self.wait.clone()))
    }
}
