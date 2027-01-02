//! Speed 34: `put_route` of allen_bot/bodyroute.py, the arrow to the enemy or to the area that stays, in one go. A row whose way leads over a switch or through pots that shut him off goes back
//! to Python, and so does a map that `AllenWays` was not told about yet. The numpy code stays the reference: allen_bot/test_fastways.py.

use crate::allen_path::{hypotf, AllenPath, V2};
use crate::allen_ways::{at2, length, AllenWays, To, Walk, INF};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Numbers of zonenav.py and ways.py
#[derive(FromPyObject)]
struct Sizes {
    #[pyo3(item)]
    final_half: f64,
    #[pyo3(item)]
    margin: f64,
    #[pyo3(item)]
    cap: f32,
    #[pyo3(item)]
    pot: f32,
    #[pyo3(item)]
    ahead: f32,
    #[pyo3(item)]
    body: f64,
}

struct Target {
    r: usize,
    to: To,
    u: V2,
    n: f32,
    rest: f32,
    far: f32,
    slash: bool,
    low: f32,       // the way is no shorter than this
    straight: bool, // he can walk straight there
}

#[pyclass]
pub struct AllenArrow {
    mid: Vec<f32>,
    half: Vec<f32>,
    bounds: Vec<f32>,
    switches: Vec<bool>,
    k: Sizes,
}

impl AllenArrow {
    /// bodyroute._box with ZoneNav._final_box: the corners of the area that stays, and its cells. None: cannot be told yet
    fn area(&self, ways: &AllenWays, a: usize, o: &[f32]) -> Option<([f32; 4], [i64; 4])> {
        let (h, c, b) = (at2(&self.half, a), at2(&self.mid, a), &self.bounds[4 * a..4 * a + 4]);
        let r = [0, 1, 2, 3].map(|k| o[271 + k] * h[k % 2] + c[k % 2]);
        let mut best: Option<(f32, f32)> = None;
        for x in 0..2 {
            let sw = b[2 + x] - b[x];
            let end = (2.0 * self.k.final_half) as f32;
            let more = sw - if sw < end { sw } else { end };
            if more > 1.0 && best.is_none_or(|q| more > q.1) {
                best = Some(((sw - (r[2 + x] - r[x])) / more, more));
            }
        }
        let t = match best {
            None => r,
            Some((t, _)) => {
                let t = if 1.0 < t { 1.0 } else { t };
                if t < 0.02 {
                    return None;
                }
                [0, 1, 2, 3].map(|k| b[k] + (r[k] - b[k]) / t)
            }
        };
        let margin = self.k.margin as f32;
        let m = if (t[2] - t[0]).min(t[3] - t[1]) > (2.0 * self.k.margin + 1.0) as f32 { margin } else { 0.0 };
        let (org, n) = (ways.org[a], ways.n[a]);
        let mut lo = [0, 1].map(|k| ((t[k] + m - org[k] - 0.5).ceil() as i64).max(0));
        let mut hi = [0, 1].map(|k| ((t[2 + k] - m - org[k] - 0.5).floor() as i64).min(n[k] - 1));
        if hi[0] < lo[0] || hi[1] < lo[1] {
            lo = ways.cell(a, [0.5 * (t[0] + t[2]), 0.5 * (t[1] + t[3])]);
            hi = lo;
        }
        Some(([t[0] + m, t[1] + m, t[2] - m, t[3] - m], [lo[0], hi[0], lo[1], hi[1]]))
    }
}

#[pymethods]
impl AllenArrow {
    /// A row for each map: its middle, half its size, its edges, has it a switch
    #[new]
    fn new(mid: PyReadonlyArray2<f32>, half: PyReadonlyArray2<f32>, bounds: PyReadonlyArray2<f32>, switches: Vec<bool>, sizes: Sizes) -> PyResult<Self> {
        let n = switches.len();
        if mid.shape() != [n, 2] || half.shape() != [n, 2] || bounds.shape() != [n, 4] {
            return Err(PyValueError::new_err("AllenArrow.new: the sizes do not fit"));
        }
        Ok(Self { mid: mid.as_slice()?.to_vec(), half: half.as_slice()?.to_vec(), bounds: bounds.as_slice()?.to_vec(), switches, k: sizes })
    }

    /// out (R, 5): what ZoneNav said, changed in place. path: the walls as they stand, bare: with every pot broken; rows (R,) of both. -> the rows that Python has to do, and those with gates and pots that AllenWays was not told about: both are as they were
    #[allow(clippy::too_many_arguments)]
    fn put<'py>(
        &self, py: Python<'py>, mut ways: PyRefMut<AllenWays>, path: &AllenPath, bare: &AllenPath, ai: PyReadonlyArray1<i64>, rows: PyReadonlyArray1<i64>, obs: PyReadonlyArray2<f32>, pb: PyReadonlyArray2<f32>, mw: PyReadonlyArray3<f32>,
        mut out: PyReadwriteArray2<f32>,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
        let (k, wide, pots, gates) = (ai.len(), obs.shape()[1], pb.shape()[1], 2 * mw.shape()[1]);
        let (ai, rows, obs, pb, mw) = (ai.as_slice()?, rows.as_slice()?, obs.as_slice()?, pb.as_slice()?, mw.as_slice()?);
        let maps = self.switches.len().min(ways.n.len());
        if rows.len() != k || obs.len() != k * wide || wide < 276 || pb.len() != k * pots || mw.len() != k * gates || out.shape() != [k, 5] || ai.iter().any(|a| *a < 0 || *a as usize >= maps) {
            return Err(PyValueError::new_err("AllenArrow.put: the sizes do not fit"));
        }
        let out = out.as_slice_mut()?;
        let mut key = vec![];
        let mut state = |ways: &AllenWays, r: usize| ways.state(&mut key, ai[r], &pb[r * pots..(r + 1) * pots], &mw[r * gates..(r + 1) * gates]);
        let (mut left, mut new): (Vec<i64>, Vec<i64>) = (vec![], vec![]);
        let (mut todo, mut there): (Vec<Target>, Vec<usize>) = (Vec::with_capacity(2 * k), vec![]);
        let mut me = vec![[0f32; 2]; k];
        // whom or what it points at
        for r in 0..k {
            if !(out[5 * r] > 0.5) {
                continue;
            }
            let (a, o) = (ai[r] as usize, &obs[r * wide..(r + 1) * wide]);
            let (h, c) = (at2(&self.half, a), at2(&self.mid, a));
            me[r] = [c[0] + o[0] * h[0], c[1] + o[1] * h[1]];
            if 0.5 * (o[273] - o[271]) < 0.995 || 0.5 * (o[274] - o[272]) < 0.995 || o[275] > 0.5 {
                if let Some((edge, cells)) = self.area(&ways, a, o) {
                    let s = state(&ways, r).0;
                    if s < 0 {
                        new.push(r as i64);
                    } else if ways.inside(s as usize, me[r], cells) {
                        there.push(r);
                    } else {
                        let off = [0, 1].map(|x| me[r][x].max(edge[x]).min(edge[2 + x]) - me[r][x]);
                        let n = length(off);
                        todo.push(Target { r, to: To::Area(cells), u: off, n, rest: 0.0, far: 0.0, slash: false, low: n.min(ways.least(a, me[r], edge)), straight: false });
                    }
                    continue;
                }
            }
            let mut two = [(INF, [0f32; 2]); 2]; // the nearest as the crow flies
            for e in o[15..95].chunks_exact(16).filter(|e| e[4] > 0.5) {
                let v = [e[0] * 2.0 * h[0], e[1] * 2.0 * h[1]];
                let d = unsafe { hypotf(v[0], v[1]) };
                if d < two[0].0 {
                    two = [(d, v), two[0]];
                } else if d < two[1].0 {
                    two[1] = (d, v);
                }
            }
            for (_, v) in two.iter().filter(|t| t.0 < INF) {
                let (q, n) = ([me[r][0] + v[0], me[r][1] + v[1]], length(*v));
                todo.push(Target { r, to: To::Place(q), u: *v, n, rest: 1.2, far: 0.0, slash: false, low: n.min(ways.least(a, me[r], [q[0], q[1], q[0], q[1]])), straight: false });
            }
        }
        crate::allen_walls!(path, py, w);
        crate::allen_walls!(bare, py, open);
        // straight on
        let mut shut: Vec<usize> = vec![];
        {
            crate::allen_ground!(ways, py, g);
            for (i, t) in todo.iter_mut().enumerate() {
                let m = t.n.max(1e-5);
                (t.u, t.far) = ([t.u[0] / m, t.u[1] / m], t.n);
                t.straight = g.clear(&w, rows[t.r] as usize, ai[t.r] as usize, me[t.r], t.u, t.n - t.rest);
                if !t.straight || t.low < t.n - 1.0 {
                    shut.push(i); // the way around, or through a portal though he could walk straight there
                }
            }
        }
        // the way around, and the one through the pots
        let mut walk: Vec<(usize, Walk, Option<Walk>)> = Vec::with_capacity(shut.len());
        for i in shut {
            let t = &todo[i];
            let (full, no_pots) = state(&ways, t.r);
            if full < 0 {
                new.push(t.r as i64);
                continue;
            }
            let a = ways.toward(full as usize, me[t.r], t.to);
            let b = (no_pots >= 0).then(|| ways.toward(no_pots as usize, me[t.r], t.to));
            walk.push((i, a, b));
        }
        crate::allen_ground!(ways, py, g);
        for (i, a, b) in &walk {
            let t = &mut todo[*i];
            let (p, row, map) = (me[t.r], rows[t.r] as usize, ai[t.r] as usize);
            let (mut u, mut far) = g.next(&w, row, map, p, a);
            if far == INF && (self.switches[map] || b.is_some()) {
                left.push(t.r as i64); // over a switch, or through pots that shut him off
                continue;
            }
            if a.near >= 0 && far < INF {
                let c = at2(&g.me.xy[map], a.near as usize);
                if (unsafe { hypotf(c[0] - p[0], c[1] - p[1]) }) < 1.0 {
                    far = INF; // out on the water, and he stands where it is nearest
                }
            }
            let mut slash = false;
            if let Some(b) = b {
                let (u2, far2) = g.next(&open, row, map, p, b);
                if far2 < INF && b.near < 0 && far2 + self.k.pot < far {
                    (u, far) = (u2, far2);
                }
                slash = far < INF && w.cast(row, p, u, self.k.ahead, self.k.body).hit && !open.cast(row, p, u, self.k.ahead, self.k.body).hit;
            }
            if t.straight && !(far + 1.0 < t.n) {
                continue;
            }
            if far < INF {
                (t.u, t.slash) = (u, slash);
                t.far = (far as f64 + if t.rest > 0.0 { 1.0 } else { 0.0 }).max(t.low as f64) as f32;
            } else {
                t.far = INF;
            }
        }
        new.sort_unstable();
        new.dedup();
        left.sort_unstable();
        left.dedup();
        left.retain(|r| new.binary_search(r).is_err());
        // of several enemies the nearest by walking
        for same in todo.chunk_by(|a, b| a.r == b.r).filter(|s| [&left, &new].iter().all(|l| l.binary_search(&(s[0].r as i64)).is_err())) {
            let t = same.iter().reduce(|a, b| if b.far < a.far { b } else { a }).unwrap();
            let far = if t.far < INF { t.far } else { t.n };
            out[5 * t.r + 1..5 * t.r + 5].copy_from_slice(&[t.u[0], t.u[1], far.min(self.k.cap) / self.k.cap, t.slash as u8 as f32]);
        }
        for r in there {
            out[5 * r + 1..5 * r + 5].fill(0.0);
        }
        Ok((left.into_pyarray(py), new.into_pyarray(py)))
    }
}
