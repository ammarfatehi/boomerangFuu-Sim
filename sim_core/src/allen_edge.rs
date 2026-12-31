//! Rust port of the two inputs about falling: `allen_bot/pushes.py` (who is thrown into what if we clash) and `allen_bot/edges.py` with the part of
//! `allen_bot/dashahead.py` it asks (`quick`, only_way). The numpy code stays the reference; `allen_bot/test_fastedge.py` holds the two to the same bits.
//! Angles and the weighted sums over directions stay in numpy: its arctan2, sine and matrix product round in their own way. All else is float32, as there.

use crate::allen_path::{add, div, mul, norm, sub, AllenPath, Nearby, Walls, DT, V2};
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const NONE: f32 = 6.0; // pushes.NONE
const LOOKS: usize = 15; // dashahead
const CHUNK: usize = 5;
const REACH: f32 = 4.0; // edges
pub(crate) const DASH_BOX: f32 = 8.0; // SAFE_AT looks 6.8 far, a dash of 15 ticks goes 5.7; then the body, .5
const FLY_BOX: f32 = 7.5; // half a unit, 6 on, the body

#[inline]
fn dot(a: V2, b: V2) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}
#[inline]
fn at2(x: &[f32], k: usize) -> V2 {
    [x[2 * k], x[2 * k + 1]]
}

/// pushes: one direction of flight -> (water or cliff, border), 0 = nothing within reach .. 1 = right there
fn flight(w: &Walls, row: usize, wet: bool, mid: V2, u: V2, low: V2, high: V2, on: bool) -> [f32; 2] {
    let s = add(mid, mul(u, 0.5));
    let h = w.cast(row, s, u, NONE, 0.45);
    let far = if h.hit { h.t } else { NONE };
    let mut out = [0.0f32; 2];
    if wet {
        for i in 1..=12 {
            let d = 0.5 * i as f32;
            if d <= far && w.over_hazard(row, add(s, mul(u, d))) {
                let back = if w.over_hazard(row, add(s, mul(u, d - 0.25))) { 0.25f64 } else { 0.0 };
                out[0] = (1.0 - (d as f64 - back) / NONE as f64).clamp(0.0, 1.0) as f32;
                break;
            }
        }
    }
    if on {
        let mut d = f32::INFINITY;
        for x in 0..2 {
            if u[x] > 1e-6 {
                d = d.min((high[x] - s[x]) / u[x]);
            } else if u[x] < -1e-6 {
                d = d.min((low[x] - s[x]) / u[x]);
            }
        }
        if s[0] <= low[0] || s[1] <= low[1] || s[0] >= high[0] || s[1] >= high[1] {
            d = 0.0;
        }
        if d < far - 0.05 {
            out[1] = (1.0 - d / NONE).clamp(0.0, 1.0);
        }
    }
    out
}

#[pyclass]
pub struct AllenEdge {
    way: Vec<f32>,     // dashahead.WAY
    force: Vec<f32>,   // dashahead.FORCE
    turn: Vec<V2>,     // cosine and sine of the 8 dashes
    safe: [f32; 3],    // SAFE_AT and the middle of the two
    walk: f32,
    fast: f32,         // speed at the start of a dash
    dm: f32,
    glide: f32,
    o: Vec<V2>,        // edges.Field
    n: Vec<[i64; 2]>,
    d: Vec<f32>,
    shape: [usize; 3], // maps, rows, columns
}

impl AllenEdge {
    /// dashahead._slide -> (where he meets it, way until then, direction after, way after)
    pub(crate) fn slide(w: &Walls, row: usize, p: V2, u: V2, far: f32) -> (V2, f32, V2, f32) {
        let h = w.cast(row, p, u, far, 0.5);
        if !h.hit {
            return (add(p, mul(u, far)), far, u, 0.0);
        }
        let d = h.t.max(0.0).min(far);
        let at = add(p, mul(u, d));
        let t = sub(u, mul(h.n, dot(u, h.n)));
        let m = norm(t);
        let mut rest = (far - d) * m;
        let t = div(t, m.max(1e-6));
        if rest > 0.05 {
            let g = w.cast(row, add(at, mul(h.n, 0.01)), t, rest, 0.49);
            if g.hit {
                rest = g.t.max(0.0).min(rest);
            }
        }
        (at, d, t, rest)
    }

    /// dashahead._along_walls
    fn along_walls(&self, w: &Walls, row: usize, p: V2, u: V2, line: &mut [V2; LOOKS + 1]) {
        let (mut at, mut v) = (p, mul(u, self.fast));
        line[0] = p;
        for a in (0..LOOKS).step_by(CHUNK) {
            let (mut mv, start) = ([0.0f32; 2], at);
            for k in a..a + CHUNK {
                v = mul(add(v, mul(u, self.force[k])), self.dm);
                mv = add(mv, mul(v, DT));
            }
            for _ in 0..2 {
                let n_ = norm(mv);
                let q = div(mv, n_.max(1e-6));
                let h = w.cast(row, at, q, n_, 0.5);
                if h.hit {
                    let d = (h.t - 0.006).max(0.0);
                    at = add(at, mul(q, d));
                    let left = mul(q, n_ - d);
                    mv = sub(left, mul(h.n, dot(left, h.n).min(0.0)));
                    v = sub(v, mul(h.n, dot(v, h.n).min(0.0)));
                } else {
                    at = add(at, mul(q, n_));
                    mv = [0.0, 0.0];
                }
            }
            for i in 0..CHUNK {
                line[a + i + 1] = add(start, mul(sub(at, start), ((i + 1) as f64 / CHUNK as f64) as f32));
            }
        }
    }

    /// dashahead.quick(only_way=True) for one dash -> does he end in the water
    fn dash(&self, w: &Walls, row: usize, p: V2, u: V2, line: &mut [V2; LOOKS + 1]) -> bool {
        let (at, d, v, rest) = Self::slide(w, row, p, u, self.safe[1]);
        if d < self.way[LOOKS] {
            self.along_walls(w, row, p, u, line);
        } else {
            for k in 0..=LOOKS {
                line[k] = add(p, mul(u, self.way[k]));
            }
        }
        if w.map.floors[w.ai[row] as usize].is_none() {
            return false;
        }
        let along = |x: f32| if x < d { add(p, mul(u, x)) } else { add(at, mul(v, (x - d).max(0.0).min(rest))) };
        let mut shore = false;
        if self.safe.iter().any(|x| w.over_hazard(row, along(*x))) {
            for k in 7..LOOKS {
                let (a, b) = (line[k], line[k + 1]);
                if w.about_to_fall(row, a, div(sub(b, a), DT)) {
                    line[k..].fill(a);
                    shore = true;
                    break;
                }
            }
        }
        let end = line[LOOKS];
        let glide = if shore { [0.0, 0.0] } else { mul(sub(end, line[LOOKS - 1]), self.glide) };
        w.over_hazard(row, end) && w.over_hazard(row, add(end, glide))
    }

    /// edges.near
    fn near(&self, a: usize, p: V2, lo: V2, hi: V2, border: bool, begun: bool) -> f32 {
        let cell = |x: usize| (((p[x] - self.o[a][x]) / 0.25) as i64).max(0).min(self.n[a][x] - 1) as usize;
        let at = (a * self.shape[1] + cell(1)) * self.shape[2] + cell(0);
        let mut d = self.d[at];
        if begun {
            d = d.min((p[0] - lo[0]).min(hi[0] - p[0]).min((p[1] - lo[1]).min(hi[1] - p[1])).max(0.0).min(REACH));
        } else if border {
            d = d.min(self.d[self.shape.iter().product::<usize>() + at]);
        } else {
            d = d.min(REACH);
        }
        1.0 - d / REACH
    }
}

#[pymethods]
impl AllenEdge {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        way: Vec<f32>, force: Vec<f32>, turn: Vec<(f32, f32)>, safe: (f64, f64, f64), walk: f64, fast: f64, dm: f64, glide: f64, o: PyReadonlyArray2<f32>, n: PyReadonlyArray2<i64>,
        d: PyReadonlyArray4<f32>,
    ) -> PyResult<Self> {
        let s = d.shape().to_vec();
        if way.len() <= LOOKS || force.len() < LOOKS || turn.len() != 8 || s[0] != 2 {
            return Err(PyValueError::new_err("AllenEdge: not the tables of dashahead.py and edges.py"));
        }
        Ok(Self {
            way, force, turn: turn.into_iter().map(|t| [t.0, t.1]).collect(), safe: [safe.0 as f32, safe.1 as f32, safe.2 as f32], walk: walk as f32, fast: fast as f32, dm: dm as f32,
            glide: glide as f32, o: o.as_slice()?.chunks_exact(2).map(|q| [q[0], q[1]]).collect(), n: n.as_slice()?.chunks_exact(2).map(|q| [q[0], q[1]]).collect(),
            d: d.as_slice()?.to_vec(), shape: [s[1], s[2], s[3]],
        })
    }

    /// edges.edge_numbers -> (R, 16): 8 landings, 8 ways
    #[allow(clippy::too_many_arguments)]
    fn look<'py>(
        &self, py: Python<'py>, path: PyRef<AllenPath>, rows: PyReadonlyArray1<i64>, me: PyReadonlyArray2<f32>, foe: PyReadonlyArray2<f32>, there: PyReadonlyArray1<bool>,
        lo: PyReadonlyArray2<f32>, hi: PyReadonlyArray2<f32>, border: PyReadonlyArray1<bool>, begun: PyReadonlyArray1<bool>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        crate::allen_walls!(path, py, w);
        let (rows, me, foe, there) = (rows.as_slice()?, me.as_slice()?, foe.as_slice()?, there.as_slice()?);
        let (lo, hi, border, begun) = (lo.as_slice()?, hi.as_slice()?, border.as_slice()?, begun.as_slice()?);
        let mut out = Array2::<f32>::zeros((rows.len(), 16));
        let mut line = [[0.0f32; 2]; LOOKS + 1];
        let mut around = Nearby::default();
        for (r, &row) in rows.iter().enumerate() {
            let (row, m) = (row as usize, at2(me, r));
            let g = sub(at2(foe, r), m);
            let dist = norm(g);
            let t = if there[r] && dist > 1e-5 { div(g, dist.max(1e-5)) } else { [1.0, 0.0] };
            let a = w.ai[row] as usize;
            around.take(&w, row, m, DASH_BOX);
            let w = around.walls(&path.map);
            for (k, c) in self.turn.iter().enumerate() {
                let u = [t[0] * c[0] - t[1] * c[1], t[1] * c[0] + t[0] * c[1]];
                let wet = self.dash(&w, 0, add(m, mul(mul(u, self.walk), DT)), u, &mut line);
                let see = |p: V2| self.near(a, p, at2(lo, r), at2(hi, r), border[r], begun[r]);
                let end = see(line[LOOKS]);
                out[[r, k]] = if wet { 1.0 } else { 0.8 * end };
                out[[r, 8 + k]] = (1..LOOKS).step_by(2).map(|k| see(line[k])).fold(end, f32::max);
            }
        }
        Ok(out.into_pyarray(py))
    }
}

/// pushes.push_numbers between its angles and its sums. mid (Q, 2), u (2, Q * D, 2): the directions he and I may fly in -> (2 * Q, D, 2): water or cliff, border
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn allen_flights<'py>(
    py: Python<'py>, path: PyRef<AllenPath>, rows: PyReadonlyArray1<i64>, mid: PyReadonlyArray2<f32>, u: PyReadonlyArray3<f32>, lo: PyReadonlyArray2<f32>, hi: PyReadonlyArray2<f32>,
    border: PyReadonlyArray1<bool>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    crate::allen_walls!(path, py, w);
    let (rows, mid, lo, hi, border, n) = (rows.as_slice()?, mid.as_slice()?, lo.as_slice()?, hi.as_slice()?, border.as_slice()?, u.shape()[1]);
    let (u, q) = (u.as_slice()?, rows.len());
    if q == 0 || n % q != 0 {
        return Err(PyValueError::new_err("allen_flights: shapes"));
    }
    let turns = n / q;
    let mut out = vec![0.0f32; 4 * n];
    let mut around = Nearby::default();
    for r in 0..q {
        let row = rows[r] as usize;
        around.take(&w, row, at2(mid, r), FLY_BOX);
        let near = around.walls(&path.map);
        for k in (r * turns..(r + 1) * turns).chain(n + r * turns..n + (r + 1) * turns) {
            out[2 * k..2 * k + 2].copy_from_slice(&flight(&near, 0, w.map.floors[w.ai[row] as usize].is_some(), at2(mid, r), at2(u, k), at2(lo, r), at2(hi, r), border[r]));
        }
    }
    Ok(Array3::from_shape_vec((2 * q, turns, 2), out).unwrap().into_pyarray(py))
}
