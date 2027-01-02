//! Rust port of what `allen_bot/ways.py` (D270, D272: the way to a disc, to the enemy, to the area that stays) and the navigator (`allen_bot/routes.py`, body=True)
//! do at every decision: `Ways.clear`, `_disc` with `_goal`, `_next`; `Routes.stand`, `meet`, `first` with `_best` and `_through`; `Routes.sides`; `dashahead.reach`.
//! The numpy code stays the reference, `allen_bot/test_fastways.py` holds the two to the same bits; each line rounds as numpy does there.
//! Two things are done in another way, with the same result:
//!  - lines are looked at one after the other, the best first, until one is free: numpy looks at five or all at once
//!  - how far it is to a place is the least of how far it is to the cells around it, and that is kept per cell, not per place: so he who walks on needs a new search four times less often.
//!    A way is kept as its straight and its slanted steps, so no sum depends on the order of the steps.

use crate::allen_edge::{AllenEdge, DASH_BOX};
use crate::allen_path::{add, hypotf, mul, AllenPath, Nearby, Walls, V2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub(crate) const INF: f32 = f32::INFINITY;
const NO_WAY: u16 = u16::MAX;
pub(crate) const WINDOW: usize = 25; // ways.WIN: two cells to each side, the first number counts slowest
const HALF: usize = 4096; // searches kept: the last 4096 to 8192 used
const STATES: usize = 8192;
pub(crate) const LOOK: f32 = 3.0; // routes.LOOK

#[inline]
fn off(w: usize) -> (i64, i64) {
    (w as i64 / 5 - 2, w as i64 % 5 - 2)
}
#[inline]
pub(crate) fn length(v: V2) -> f32 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}
#[inline]
pub(crate) fn at2(x: &[f32], k: usize) -> V2 {
    [x[2 * k], x[2 * k + 1]]
}

/// One map with its gates and pots as they stand.
struct Cfg {
    a: usize,
    edges: Vec<u8>,
    pics: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Goal {
    Cell(u32),
    Area([i32; 4]),
}

/// Where to: to a place, or to the cells i0, i1, j0, j1
#[derive(Clone, Copy)]
pub(crate) enum To {
    Place(V2),
    Area([i64; 4]),
}

/// The cell he is in, how far it is from each of the 25 around him, and the nearest cell to what he can't pick up from any (else -1)
pub(crate) struct Walk {
    at: [i64; 2],
    f: [f32; WINDOW],
    pub(crate) near: i64,
}

/// D318: one mouth of a portal (portals.Cells): the cell before it, the cell whose place its front takes, where that is, the cell before the mouth he comes out of, how far it is from the cell to the
/// front, and what it costs from the front through the portal to that other cell
#[derive(Clone, Copy)]
pub(crate) struct Door {
    cell: usize,
    mouth: usize,
    front: V2,
    to: usize,
    near: f64,
    out: f64,
}

type Steps = Box<[(u16, u16)]>; // straight and slanted steps from each cell

#[pyclass]
pub struct AllenWays {
    pub(crate) org: Vec<V2>,
    pub(crate) n: Vec<[i64; 2]>,
    dots: Vec<[i64; 2]>,
    has: Vec<bool>,
    pub(crate) wet: Py<PyArray4<bool>>,
    pub(crate) xy: Vec<Vec<f32>>,
    line: Vec<f64>,
    fine: f64,
    body: f64,
    reach: f64,
    grain: f64,
    pics: Vec<Vec<bool>>,
    cfgs: Vec<Cfg>,
    states: HashMap<Vec<u32>, (i64, i64)>,
    fresh: HashMap<(u32, Goal), Steps>,
    older: HashMap<(u32, Goal), Steps>,
    searches: usize,
    spots: Vec<(u32, f64)>, // room to work in
    goals: Vec<(Goal, f64)>,
    doors: Vec<Vec<Door>>, // for each map
    legs: Vec<Vec<[f64; 5]>>, // portals.legs: where he goes in, where he comes out, how far that is at the least
}

/// What `clear` needs of the ground, with the picture of the water at hand.
pub(crate) struct Ground<'a> {
    pub(crate) me: &'a AllenWays,
    pub(crate) wet: &'a [bool],
    pub(crate) dim: [usize; 3],
}

impl Ground<'_> {
    #[inline]
    fn falls(&self, a: usize, near: usize, i: [i64; 2]) -> bool {
        let d = self.me.dots[a];
        let (x, y) = (i[0].max(0).min(d[0] - 1) as usize, i[1].max(0).min(d[1] - 1) as usize);
        self.wet[((a * self.dim[0] + near) * self.dim[1] + x) * self.dim[2] + y]
    }

    /// Ways._next for one: the cell to walk to next -> direction, length of the way, INF = none
    pub(crate) fn next(&self, w: &Walls, row: usize, a: usize, p: V2, k: &Walk) -> (V2, f32) {
        let mut s = [INF; WINDOW];
        let mut v = [[0f32; 2]; WINDOW];
        let mut d = [0f32; WINDOW];
        for x in 0..WINDOW {
            let o = off(x);
            v[x] = [(0, k.at[0] + o.0), (1, k.at[1] + o.1)].map(|(z, c)| (self.me.org[a][z] as f64 + (c as f64 + 0.5)) as f32 - p[z]);
            for m in &self.me.doors[a] {
                let ny = self.me.n[a][1];
                if (k.at[0] + o.0, k.at[1] + o.1) == (m.mouth as i64 / ny, m.mouth as i64 % ny) {
                    v[x] = [m.front[0] - p[0], m.front[1] - p[1]]; // right up to the mouth
                }
            }
            d[x] = length(v[x]);
            if d[x] > 0.02 {
                s[x] = k.f[x] + 0.98 * d[x];
            }
        }
        loop {
            let x = least(&s);
            if s[x] == INF {
                return ([0.0; 2], INF);
            }
            let to = [v[x][0] / d[x], v[x][1] / d[x]];
            if self.clear(w, row, a, p, to, d[x]) {
                return (to, k.f[x] + d[x]);
            }
            s[x] = INF;
        }
    }

    /// Ways.clear for one line
    #[inline]
    pub(crate) fn clear(&self, w: &Walls, row: usize, a: usize, p: V2, u: V2, far: f32) -> bool {
        if far <= 0.0 {
            return true;
        }
        if w.cast(row, p, u, far, self.me.body).hit {
            return false;
        }
        if self.me.has[a] {
            let (org, fine) = (self.me.org[a], self.me.fine);
            let here = [0, 1].map(|x| ((p[x] - org[x] + 1.0) / fine as f32) as i64);
            let near = !self.falls(a, 1, here) as usize + !self.falls(a, 2, here) as usize;
            for k in 1..=(far / fine as f32).ceil() as i64 {
                let s = (k as f64 * fine).min(far as f64);
                if self.falls(a, near, [0, 1].map(|x| ((p[x] as f64 + u[x] as f64 * s - org[x] as f64 + 1.0) / fine) as i64)) {
                    return false;
                }
            }
        }
        true
    }

    /// `walks` for several lines from the same place: from the second on it looks only at the walls within `far`
    #[inline]
    fn walks_near(&self, w: &Walls, row: usize, p: V2, q: V2, far: f32, l: &mut Look) -> bool {
        l.asked += 1;
        if l.asked == 1 {
            return self.walks(w, row, p, q, 0.0);
        }
        if l.asked == 2 {
            l.near.take(w, row, p, far + 0.6);
        }
        self.walks(&l.near.walls(w.map), 0, p, q, 0.0)
    }

    /// Routes._clear for one line: from p to q, or until it is `short` from there
    #[inline]
    pub(crate) fn walks(&self, w: &Walls, row: usize, p: V2, q: V2, short: f32) -> bool {
        let v = [q[0] - p[0], q[1] - p[1]];
        let l = length(v);
        let m = l.max(1e-6);
        self.clear(w, row, 0, p, [v[0] / m, v[1] / m], l - short)
    }
}

/// How many lines were looked at from here, and the walls around
#[derive(Default)]
pub(crate) struct Look {
    asked: usize,
    near: Nearby,
}

/// How far it is from every cell to the goal, in straight and slanted steps (ways._field)
fn search(edges: &[u8], ny: usize, goal: impl Iterator<Item = usize>) -> Steps {
    let long = |s: (u16, u16)| s.0 as f64 + s.1 as f64 * std::f64::consts::SQRT_2;
    let mut d = vec![(NO_WAY, 0u16); edges.len()].into_boxed_slice();
    let mut far = vec![f64::INFINITY; edges.len()];
    let mut heap: BinaryHeap<(Reverse<u64>, u32)> = BinaryHeap::with_capacity(edges.len());
    for c in goal {
        (d[c], far[c]) = ((0, 0), 0.0);
        heap.push((Reverse(0f64.to_bits()), c as u32));
    }
    let n = ny as i64;
    let jump = [(n, false), (1, false), (n + 1, true), (n - 1, true), (-n, false), (-1, false), (-n - 1, true), (1 - n, true)]; // ways.STEPS
    while let Some((Reverse(bits), c)) = heap.pop() {
        let c = c as usize;
        if f64::from_bits(bits) > far[c] {
            continue;
        }
        for (k, &(j, slanted)) in jump.iter().enumerate() {
            let v = c as i64 + j;
            if edges[c] >> k & 1 == 0 || v < 0 || v as usize >= d.len() {
                continue;
            }
            let (v, to) = (v as usize, if slanted { (d[c].0, d[c].1 + 1) } else { (d[c].0 + 1, d[c].1) });
            if long(to) < far[v] {
                (d[v], far[v]) = (to, long(to));
                heap.push((Reverse(far[v].to_bits()), v as u32));
            }
        }
    }
    d
}

#[macro_export]
macro_rules! allen_ground {
    ($me:expr, $py:ident, $g:ident) => {
        let wet = $me.wet.bind($py).readonly();
        let d = wet.shape();
        let $g = $crate::allen_ways::Ground { me: &*$me, wet: wet.as_slice()?, dim: [d[1], d[2], d[3]] };
    };
}

fn shape_error(what: &str) -> PyErr {
    PyValueError::new_err(format!("AllenWays.{what}: the sizes do not fit"))
}

impl AllenWays {
    /// The search from this cell or area, kept
    fn steps(&mut self, cfg: usize, goal: Goal) -> &Steps {
        let k = (cfg as u32, goal);
        if !self.fresh.contains_key(&k) {
            let s = self.older.remove(&k).unwrap_or_else(|| {
                self.searches += 1;
                let c = &self.cfgs[cfg];
                let (nx, ny) = (self.n[c.a][0], self.n[c.a][1]);
                match goal {
                    Goal::Cell(x) => search(&c.edges, ny as usize, std::iter::once(x as usize)),
                    Goal::Area(q) => {
                        let on = |i: i64, j: i64| (i >= q[0] as i64) & (i <= q[1] as i64) & (j >= q[2] as i64) & (j <= q[3] as i64);
                        let open: Vec<(i64, i64)> = (0..nx * ny).filter(|x| c.edges[*x as usize] > 0).map(|x| (x / ny, x % ny)).collect();
                        let mut to: Vec<usize> = open.iter().filter(|x| on(x.0, x.1)).map(|x| (x.0 * ny + x.1) as usize).collect();
                        if to.is_empty() {
                            // filled up by a gate: the cells nearest to it
                            let d = |x: &(i64, i64)| {
                                let (di, dj) = ((q[0] as i64 - x.0).max(x.0 - q[1] as i64).max(0), (q[2] as i64 - x.1).max(x.1 - q[3] as i64).max(0));
                                di * di + dj * dj
                            };
                            let least = open.iter().map(d).min();
                            to = open.iter().filter(|x| Some(d(x)) == least).map(|x| (x.0 * ny + x.1) as usize).collect();
                        }
                        search(&c.edges, ny as usize, to.into_iter())
                    }
                }
            });
            if self.fresh.len() >= HALF {
                self.older = std::mem::take(&mut self.fresh);
            }
            self.fresh.insert(k, s);
        }
        &self.fresh[&k]
    }

    /// Ways._goal: the cells to go to for a disc at q, how far it still is from each; and the nearest cell if he can't pick it up from any (else -1)
    fn goal(&self, cfg: usize, q: V2, out: &mut Vec<(u32, f64)>) -> i64 {
        out.clear();
        let c = &self.cfgs[cfg];
        let (a, [nx, ny]) = (c.a, self.n[c.a]);
        let org = self.org[a];
        let (qx, qy) = ((q[0] - org[0]) as f64, (q[1] - org[1]) as f64);
        let (i0, j0) = ((qx as i64 - 3).max(0), (qy as i64 - 3).max(0));
        let (i1, j1) = ((qx as i64 + 4).max(0).min(nx), (qy as i64 + 4).max(0).min(ny));
        let mut near = [(0i64, 0i64, 0f64, 0f64, 0f64); 49];
        let mut m = 0;
        let mut any = false;
        for i in i0..i1 {
            for j in j0..j1 {
                if c.edges[(i * ny + j) as usize] > 0 {
                    let (x, y) = (i as f64 + 0.5 - qx, j as f64 + 0.5 - qy);
                    let d = (x * x + y * y).sqrt();
                    any |= d <= self.reach;
                    if d <= 3.0 {
                        near[m] = (i, j, x, y, d);
                        m += 1;
                    }
                }
            }
        }
        for &(i, j, x, y, d) in &near[..m] {
            if any {
                if d > self.reach {
                    continue;
                }
            } else {
                let more = (d - self.reach).max(0.0);
                let dots = self.dots[a];
                let blocked = self.line.iter().any(|t| {
                    let go = d - more * t;
                    let at = [(0, x), (1, y)].map(|(z, v)| (((q[z] as f64 + v / d * go - org[z] as f64 + 1.0) / self.fine) as i64).max(0).min(dots[z] - 1));
                    c.pics.iter().any(|p| self.pics[*p][(at[0] * dots[1] + at[1]) as usize])
                });
                if blocked {
                    continue;
                }
            }
            out.push(((i * ny + j) as u32, ((d - self.reach).max(0.0) * 1000.0).round_ties_even() / 1000.0));
        }
        if !out.is_empty() {
            return -1;
        }
        let mut best = (INF, 0usize);
        for (k, e) in c.edges.iter().enumerate() {
            if *e > 0 {
                let p = at2(&self.xy[a], k);
                let d = unsafe { hypotf(p[0] - q[0], p[1] - q[1]) };
                if d < best.0 {
                    best = (d, k);
                }
            }
        }
        if best.0 == INF {
            return -1;
        }
        out.push((best.1 as u32, format!("{:.3}", best.0 as f64).parse().unwrap()));
        best.1 as i64
    }

    /// The cell he is in
    pub(crate) fn cell(&self, a: usize, p: V2) -> [i64; 2] {
        [0, 1].map(|x| ((p[x] - self.org[a][x]).floor() as i64).max(0).min(self.n[a][x] - 1))
    }

    /// Ways.inside
    pub(crate) fn inside(&mut self, cfg: usize, p: V2, q: [i64; 4]) -> bool {
        let a = self.cfgs[cfg].a;
        let ([i, j], ny) = (self.cell(a, p), self.n[a][1]);
        (q[0] <= i && i <= q[1] && q[2] <= j && j <= q[3]) || self.steps(cfg, Goal::Area(q.map(|x| x as i32)))[(i * ny + j) as usize] == (0, 0)
    }

    /// Ways._disc: how far it is from the cells around p to there
    pub(crate) fn toward(&mut self, cfg: usize, p: V2, to: To) -> Walk {
        let (mut near, at) = (-1, self.cell(self.cfgs[cfg].a, p));
        let (mut spots, mut goal) = (std::mem::take(&mut self.spots), std::mem::take(&mut self.goals));
        goal.clear();
        match to {
            To::Area(q) => goal.push((Goal::Area(q.map(|x| x as i32)), 0.0)),
            To::Place(q) => {
                near = self.goal(cfg, q.map(|x| ((x as f64 * self.grain).round_ties_even() / self.grain) as f32), &mut spots);
                goal.extend(spots.iter().map(|s| (Goal::Cell(s.0), s.1)));
            }
        }
        let a = self.cfgs[cfg].a;
        let mut through: Vec<(i64, f32)> = vec![];
        if !self.doors[a].is_empty() {
            // Ways._through
            let doors = self.doors[a].clone();
            let mills = |r: f64| (r as f32 as f64 * 1000.0).round_ties_even() / 1000.0;
            let mut rest: Vec<f64> = doors.iter().map(|m| mills(goal.iter().map(|(g, r)| r + self.far(cfg, *g, m.to)).fold(f64::INFINITY, f64::min))).collect();
            for _ in 1..doors.len() / 2 {
                // one portal after the other
                for (k, m) in doors.iter().enumerate() {
                    for (i, o) in doors.iter().enumerate().filter(|(i, o)| *i != k && o.cell != m.to) {
                        rest[k] = rest[k].min(mills(self.far(cfg, Goal::Cell(o.cell as u32), m.to)) + (o.near + o.out) + rest[i]);
                    }
                }
            }
            for (m, r) in doors.iter().zip(&rest).filter(|x| *x.1 < f64::INFINITY) {
                goal.push((Goal::Cell(m.cell as u32), r + m.out + m.near));
            }
            through.extend(doors.iter().zip(rest).map(|(m, r)| (m.mouth as i64, (r + m.out) as f32)));
        }
        let mut f = self.window(cfg, &goal, at);
        for (m, r) in through {
            let (i, j) = (m / self.n[a][1] - at[0], m % self.n[a][1] - at[1]);
            if let Some(w) = (0..WINDOW).find(|w| off(*w) == (i, j)) {
                f[w] = r;
            }
        }
        (self.spots, self.goals) = (spots, goal);
        Walk { at, f, near }
    }

    /// How far it is from this cell to that goal
    fn far(&mut self, cfg: usize, goal: Goal, cell: usize) -> f64 {
        match self.steps(cfg, goal)[cell] {
            (NO_WAY, _) => f64::INFINITY,
            s => s.0 as f64 + s.1 as f64 * std::f64::consts::SQRT_2,
        }
    }

    pub(crate) fn has_door(&self, a: usize) -> bool {
        !self.doors[a].is_empty()
    }

    /// No way through a portal is shorter than this (portals.least): from p to the place q, or to the area with these corners
    pub(crate) fn least(&self, a: usize, p: V2, q: [f32; 4]) -> f32 {
        let far = |x: V2, y: V2| ((x[0] as f64 - y[0] as f64).powi(2) + (x[1] as f64 - y[1] as f64).powi(2)).sqrt();
        self.legs[a].iter().fold(f64::INFINITY, |b, m| {
            let o = [m[2] as f32, m[3] as f32]; // both are f32 from the start
            b.min(far(p, [m[0] as f32, m[1] as f32]) + m[4] + far(o, [o[0].max(q[0]).min(q[2]), o[1].max(q[1]).min(q[3])]))
        }) as f32
    }

    /// What `tell` said about this map with its gates and pots like this; (-1, -1): nothing yet
    pub(crate) fn state(&self, key: &mut Vec<u32>, a: i64, pb: &[f32], mw: &[f32]) -> (i64, i64) {
        Self::key(key, a, pb, mw);
        self.states.get(key).copied().unwrap_or((-1, -1))
    }

    /// The field around him: how far it is from each of the 25 cells
    fn window(&mut self, cfg: usize, goal: &[(Goal, f64)], at: [i64; 2]) -> [f32; WINDOW] {
        let [nx, ny] = self.n[self.cfgs[cfg].a];
        let mut f = [f64::INFINITY; WINDOW];
        for (g, rest) in goal {
            let d = self.steps(cfg, *g);
            for (w, f) in f.iter_mut().enumerate() {
                let (i, j) = (at[0] + off(w).0, at[1] + off(w).1);
                if (i >= 0) & (j >= 0) & (i < nx) & (j < ny) {
                    let s = d[(i * ny + j) as usize];
                    if s.0 != NO_WAY {
                        *f = f.min(rest + (s.0 as f64 + s.1 as f64 * std::f64::consts::SQRT_2));
                    }
                }
            }
        }
        f.map(|x| x as f32)
    }
}

#[pymethods]
impl AllenWays {
    /// For each map: where its cells begin, how many there are, how many dots, is there water, the middles of the cells; wet (map, 3, x, y): Ways.wet; line: ways.LINE; sizes: FINE, BODY, REACH, GRAIN
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(py: Python, org: Vec<(f32, f32)>, n: Vec<(i64, i64)>, dots: Vec<(i64, i64)>, has: Vec<bool>, wet: Py<PyArray4<bool>>, xy: Vec<PyReadonlyArray3<f32>>, line: Vec<f64>, sizes: (f64, f64, f64, f64)) -> PyResult<Self> {
        let xy = xy.iter().map(|x| Ok(x.as_slice()?.to_vec())).collect::<PyResult<Vec<_>>>()?;
        if [n.len(), dots.len(), has.len(), xy.len()] != [org.len(); 4] || n.iter().zip(&xy).any(|(n, x)| (n.0 * n.1 * 2) as usize != x.len()) {
            return Err(shape_error("new"));
        }
        let two = |x: Vec<(i64, i64)>| x.into_iter().map(|q| [q.0, q.1]).collect();
        let (doors, legs) = (vec![vec![]; org.len()], vec![vec![]; org.len()]);
        if !wet.bind(py).is_c_contiguous() {
            return Err(shape_error("new"));
        }
        Ok(Self {
            org: org.into_iter().map(|q| [q.0, q.1]).collect(), n: two(n), dots: two(dots), has, wet, xy, line, fine: sizes.0, body: sizes.1, reach: sizes.2, grain: sizes.3,
            pics: vec![], cfgs: vec![], states: HashMap::new(), fresh: HashMap::new(), older: HashMap::new(), searches: 0, spots: vec![], goals: vec![], doors, legs,
        })
    }

    /// One mouth of a portal of map a
    #[allow(clippy::too_many_arguments)]
    fn door(&mut self, a: usize, cell: usize, mouth: usize, front: (f32, f32), to: usize, near: f64, out: f64) -> PyResult<()> {
        let most = self.n.get(a).map_or(0, |n| (n[0] * n[1]) as usize);
        if cell >= most || to >= most || mouth >= most {
            return Err(shape_error("door"));
        }
        self.doors[a].push(Door { cell, mouth, front: [front.0, front.1], to, near, out });
        Ok(())
    }

    /// portals.legs of map a: (x, y) where he goes in, (x, y) where he comes out, how far at the least
    fn legs(&mut self, a: usize, legs: Vec<[f64; 5]>) -> PyResult<()> {
        *self.legs.get_mut(a).ok_or_else(|| shape_error("legs"))? = legs;
        Ok(())
    }

    /// A picture (x, y) of where the middle of his body can't be, for `cfg` -> its number
    fn pic(&mut self, p: PyReadonlyArray2<bool>) -> PyResult<usize> {
        self.pics.push(p.as_slice()?.to_vec());
        Ok(self.pics.len() - 1)
    }

    /// Map a with its gates and pots as they stand: Ways._edges, and the pictures that Ways._full lays on top of each other -> its number
    fn cfg(&mut self, a: usize, edges: PyReadonlyArray2<u8>, pics: Vec<usize>) -> PyResult<usize> {
        let size = |d: &[i64; 2]| (d[0] * d[1]) as usize;
        if a >= self.n.len() || edges.as_array().len() != size(&self.n[a]) || pics.iter().any(|p| self.pics.get(*p).map_or(true, |x| x.len() != size(&self.dots[a]))) {
            return Err(shape_error("cfg"));
        }
        self.cfgs.push(Cfg { a, edges: edges.as_array().iter().copied().collect(), pics });
        Ok(self.cfgs.len() - 1)
    }

    fn forget(&mut self) {
        (self.cfgs.clear(), self.states.clear(), self.fresh.clear(), self.older.clear());
    }

    #[getter]
    fn searches(&self) -> usize {
        self.searches
    }

    /// pb (K, pots), mw (K, gates, 2) as they came -> the numbers of `cfg` said for them by `tell`: as they are, and with every pot broken (-2: none stands); -1: never seen
    fn ids<'py>(&mut self, py: Python<'py>, ai: PyReadonlyArray1<i64>, pb: PyReadonlyArray2<f32>, mw: PyReadonlyArray3<f32>) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
        if self.states.len() > STATES {
            self.states.clear();
        }
        let (ai, p, m) = (ai.as_slice()?, pb.as_slice()?, mw.as_slice()?);
        let k = ai.len();
        if pb.shape()[0] != k || mw.shape()[0] != k {
            return Err(shape_error("ids"));
        }
        let (np, nm) = (pb.shape()[1], mw.shape()[1] * 2);
        let mut key = Vec::with_capacity(1 + np + nm);
        let (mut x, mut y) = (Vec::with_capacity(k), Vec::with_capacity(k));
        for r in 0..k {
            Self::key(&mut key, ai[r], &p[r * np..(r + 1) * np], &m[r * nm..(r + 1) * nm]);
            let s = self.states.get(&key).copied().unwrap_or((-1, -1));
            x.push(s.0);
            y.push(s.1);
        }
        Ok((x.into_pyarray(py), y.into_pyarray(py)))
    }

    fn tell(&mut self, a: i64, pb: PyReadonlyArray1<f32>, mw: PyReadonlyArray2<f32>, full: i64, bare: i64) -> PyResult<()> {
        let mut key = vec![];
        Self::key(&mut key, a, pb.as_slice()?, mw.as_slice()?);
        self.states.insert(key, (full, bare));
        Ok(())
    }

    /// Ways.clear
    #[allow(clippy::too_many_arguments)]
    fn clear<'py>(&self, py: Python<'py>, path: &AllenPath, ai: PyReadonlyArray1<i64>, rows: PyReadonlyArray1<i64>, p: PyReadonlyArray2<f32>, u: PyReadonlyArray2<f32>, far: PyReadonlyArray1<f32>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        crate::allen_walls!(path, py, w);
        crate::allen_ground!(self, py, g);
        let (ai, rows, p, u, far) = (ai.as_slice()?, rows.as_slice()?, p.as_slice()?, u.as_slice()?, far.as_slice()?);
        let k = ai.len();
        if rows.len() != k || far.len() != k || p.len() != 2 * k || u.len() != 2 * k || ai.iter().any(|a| *a as usize >= self.n.len()) {
            return Err(shape_error("clear"));
        }
        Ok((0..k).map(|i| g.clear(&w, rows[i] as usize, ai[i] as usize, at2(p, i), at2(u, i), far[i])).collect::<Vec<_>>().into_pyarray(py))
    }

    /// Ways._disc and Ways._next in one: from me (K, 2) with map, gates and pots `cfg` (K,) to the place q (K, 2), or to the cells area (K, 4) = i0, i1, j0, j1 where i0 >= 0
    /// -> direction (K, 2), length (K,), the nearest cell where he can't pick it up from any (else -1)
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn way<'py>(
        &mut self, py: Python<'py>, path: &AllenPath, cfg: PyReadonlyArray1<i64>, rows: PyReadonlyArray1<i64>, me: PyReadonlyArray2<f32>, q: PyReadonlyArray2<f32>, area: PyReadonlyArray2<i64>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<i64>>)> {
        crate::allen_walls!(path, py, w);
        let (cfg, rows, me, q, area) = (cfg.as_slice()?, rows.as_slice()?, me.as_slice()?, q.as_slice()?, area.as_slice()?);
        let k = cfg.len();
        if rows.len() != k || me.len() != 2 * k || q.len() != 2 * k || area.len() != 4 * k || cfg.iter().any(|c| *c as usize >= self.cfgs.len()) {
            return Err(shape_error("way"));
        }
        let to = |i: usize| if area[4 * i] >= 0 { To::Area([0, 1, 2, 3].map(|x| area[4 * i + x])) } else { To::Place(at2(q, i)) };
        let walk: Vec<Walk> = (0..k).map(|i| self.toward(cfg[i] as usize, at2(me, i), to(i))).collect();
        crate::allen_ground!(self, py, g);
        let (mut u, mut far) = (Vec::with_capacity(2 * k), Vec::with_capacity(k));
        for (i, x) in walk.iter().enumerate() {
            let (v, f) = g.next(&w, rows[i] as usize, self.cfgs[cfg[i] as usize].a, at2(me, i), x);
            u.extend(v);
            far.push(f);
        }
        let near: Vec<i64> = walk.iter().map(|x| x.near).collect();
        Ok((PyArray1::from_vec(py, u).reshape([k, 2])?, far.into_pyarray(py), near.into_pyarray(py)))
    }
}

/// The first of the smallest, as numpy's argmin
#[inline]
fn least(s: &[f32; WINDOW]) -> usize {
    let mut b = 0;
    for x in 1..WINDOW {
        if s[x] < s[b] {
            b = x;
        }
    }
    b
}

impl AllenWays {
    fn key(key: &mut Vec<u32>, a: i64, pb: &[f32], mw: &[f32]) {
        key.clear();
        key.push(a as u32);
        key.extend(pb.iter().chain(mw).map(|x| x.to_bits()));
    }
}

/// The tables of one map (routes.Routes with body=True). They stay numpy's.
#[pyclass]
pub struct AllenSteps {
    org: V2,
    shape: [i64; 2],
    pub(crate) n: usize,
    pub(crate) cells: Py<PyArray2<f32>>,
    pub(crate) ok: Py<PyArray2<bool>>,
    pub(crate) d: Py<PyArray3<f32>>,
    pub(crate) back: Py<PyArray3<f32>>, // d with the goal first: the cells around him lie next to each other
    pub(crate) see: Py<PyArray3<bool>>,
    pub(crate) way: Py<PyArray3<i32>>,
    pub(crate) kind: Py<PyArray3<i8>>,
    pub(crate) win: Py<PyArray2<i64>>,
    pub(crate) of: Py<PyArray2<i64>>,
    crate_at: Vec<bool>,
    in_crate: Vec<bool>,
    mean: Vec<f32>,
}

/// The same, at hand
pub(crate) struct Tables<'a> {
    pub(crate) me: &'a AllenSteps,
    pub(crate) cells: &'a [f32],
    pub(crate) ok: &'a [bool],
    pub(crate) d: &'a [f32],
    pub(crate) win: &'a [i64],
    pub(crate) of: &'a [i64],
}

/// The cells around a place: their numbers (the last cell where there is none), is there one that is open now, how far away its middle is
struct Around {
    z: [usize; WINDOW],
    open: [bool; WINDOW],
    far: [f32; WINDOW],
}

impl Tables<'_> {
    #[inline]
    fn grid(&self, p: V2) -> usize {
        let i = [0, 1].map(|x| ((p[x] - self.me.org[x]).floor() as i64).max(0).min(self.me.shape[x] - 1));
        (i[0] * self.me.shape[1] + i[1]) as usize
    }

    /// Routes.cell
    #[inline]
    pub(crate) fn cell(&self, c: usize, p: V2) -> i64 {
        self.of[c * (self.me.shape[0] * self.me.shape[1]) as usize + self.grid(p)]
    }

    fn around(&self, c: usize, p: V2) -> Around {
        let (n, g) = (self.me.n, self.grid(p));
        let mut a = Around { z: [0; WINDOW], open: [false; WINDOW], far: [0.0; WINDOW] };
        for w in 0..WINDOW {
            let k = self.win[g * WINDOW + w] as usize;
            let z = k.min(n - 1);
            let q = at2(self.cells, z);
            (a.z[w], a.open[w], a.far[w]) = (z, k < n && self.ok[c * n + z], length([q[0] - p[0], q[1] - p[1]]));
        }
        a
    }

    /// Routes._through
    fn through(&self, p: V2, a: &Around) -> [f32; WINDOW] {
        let mut out = [0f32; WINDOW];
        if a.z.iter().any(|z| self.me.in_crate[*z]) {
            for w in 0..WINDOW {
                let q = at2(self.cells, a.z[w]);
                let v = [q[0] - p[0], q[1] - p[1]];
                let mut bits = 0;
                for t in 0..8 {
                    let s = (t as f64 + 0.5) / 8.0;
                    let i = [0, 1].map(|x| ((p[x] as f64 + v[x] as f64 * s - self.me.org[x] as f64).floor() as i64).max(0).min(self.me.shape[x] - 1));
                    bits |= (self.me.crate_at[(i[0] * self.me.shape[1] + i[1]) as usize] as usize) << t;
                }
                out[w] = self.me.mean[bits] * length(v);
            }
        }
        out
    }

    /// Routes._best for one place. s: what the way there costs by each of the cells around p. known, free: the lines looked at so far
    #[allow(clippy::too_many_arguments)]
    fn best(&self, g: &Ground, w: &Walls, row: usize, p: V2, a: &Around, s: &mut [f32; WINDOW], known: &mut [bool], free: &mut [bool], look: &mut Look) -> Option<(usize, f32)> {
        loop {
            let x = least(s);
            if s[x] == INF {
                return None;
            }
            if !known[x] {
                known[x] = true;
                free[x] = g.walks_near(w, row, p, at2(self.cells, a.z[x]), a.far.iter().zip(&a.open).fold(0.0, |m, (f, o)| if *o { m.max(*f) } else { m }), look);
            }
            if free[x] {
                return Some((x, s[x]));
            }
            s[x] = INF;
        }
    }

    /// Routes.stand for one player -> his cell. known, free: the lines looked at, and which of them are free
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stand(&self, g: &Ground, w: &Walls, row: usize, c: usize, p: V2, known: &mut [bool], free: &mut [bool]) -> i64 {
        let a = self.around(c, p);
        let mut s = [INF; WINDOW];
        for x in 0..WINDOW {
            if a.open[x] {
                s[x] = a.far[x];
            }
        }
        self.best(g, w, row, p, &a, &mut s, known, free, &mut Look::default()).map_or_else(|| self.cell(c, p), |b| a.z[b.0] as i64)
    }

    /// Routes.meet for one player in cell `from` and a thing at p
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn meet(&self, g: &Ground, w: &Walls, row: usize, c: usize, from: usize, p: V2, reach: f32) -> i64 {
        let a = self.around(c, p);
        let d = &self.d[(c * self.me.n + from) * self.me.n..][..self.me.n];
        let (mut close, mut other) = ([INF; WINDOW], [INF; WINDOW]);
        for x in 0..WINDOW {
            if a.open[x] {
                if a.far[x] <= reach {
                    close[x] = d[a.z[x]] + a.far[x];
                }
                if a.far[x] <= LOOK {
                    other[x] = d[a.z[x]] + a.far[x];
                }
            }
        }
        let x = least(&close);
        if close[x] < INF {
            return a.z[x] as i64;
        }
        loop {
            let x = least(&other);
            if other[x] == INF {
                return self.cell(c, p);
            }
            if g.walks(w, row, at2(self.cells, a.z[x]), p, reach) {
                return a.z[x] as i64;
            }
            other[x] = INF;
        }
    }

    /// Routes.sides for one player at m in cell `from`, his enemy at q in cell `his`
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sides(&self, see: &[bool], c: usize, from: usize, his: usize, m: V2, q: V2, chosen: i64, calm: bool, within: f32) -> ([i64; 5], [bool; 5]) {
        let n = self.me.n;
        let (own, other) = ((c * n + from) * n, (c * n + his) * n);
        let (own, there, see) = (&self.d[own..own + n], &self.d[other..other + n], &see[other..other + n]);
        let e = [q[0] - m[0], q[1] - m[1]];
        let gone = [0, 1, 2].map(|g| if chosen == g { 0.7f64 } else { 2.0 });
        let (mut best, mut to) = ([INF; 5], [0i64; 5]);
        let mut put = |g: usize, z: usize, s: f32| {
            if s < best[g] {
                (best[g], to[g]) = (s, z as i64);
            }
        };
        for z in 0..n {
            let d = own[z];
            if !(d < within) {
                continue;
            }
            let p = at2(self.cells, z);
            if see[z] {
                let far = length([p[0] - q[0], p[1] - q[1]]);
                if (far > 6.0) & (far < 9.0) {
                    put(1, z, d);
                }
            } else {
                put(0, z, d);
            }
            if (d < 7.0) & (there[z] < INF) {
                let s = [p[0] - m[0], p[1] - m[1]];
                let behind = -(s[0] * e[0] + s[1] * e[1]);
                if behind > 0.0 {
                    let left = e[0] * s[1] - e[1] * s[0];
                    let g = if !(left.abs() > 0.577 * behind) { 0 } else if left > 0.0 { 1 } else { 2 };
                    if d as f64 > gone[g] {
                        put(2 + g, z, -there[z]);
                    }
                }
            }
        }
        (to, best.map(|b| calm && b < INF))
    }

    /// Routes.first for one player, up to the jumps. (way, kinds, back): the tables of AllenSteps. out: the cell to walk to, what kind of step, what the way by it costs, how far it is in the tables
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn first(
        &self, g: &Ground, w: &Walls, (way, kinds, back): (&[i32], &[i8], &[f32]), row: usize, c: usize, from: usize, at: V2, to: &[i64], on: &[bool], known: &mut [bool], free: &mut [bool], look: &mut Look,
        mut out: impl FnMut(usize, i8, f32, f32),
    ) {
        let n = self.me.n;
        let a = self.around(c, at);
        let more = self.through(at, &a);
        let base: [f32; WINDOW] = std::array::from_fn(|x| 0.98 * a.far[x] + more[x]);
        look.asked = 0;
        for (goal, on) in to.iter().zip(on) {
            let goal = *goal as usize;
            let mut s = [INF; WINDOW];
            if *on {
                let from = &back[(c * n + goal) * n..][..n];
                for x in 0..WINDOW {
                    if a.open[x] {
                        let d = from[a.z[x]];
                        if !((a.far[x] < 0.02) & (d > 0.0)) {
                            s[x] = base[x] + d;
                        }
                    }
                }
            }
            let e = (c * n + from) * n + goal;
            let (z, v) = self.best(g, w, row, at, &a, &mut s, known, free, look).map_or((way[e] as usize, self.d[e]), |b| (a.z[b.0], b.1));
            out(z, kinds[e], v, self.d[e]);
        }
    }
}

#[macro_export]
macro_rules! allen_tables {
    ($me:ident, $py:ident, $t:ident) => {
        let cells = $me.cells.bind($py).readonly();
        let ok = $me.ok.bind($py).readonly();
        let d = $me.d.bind($py).readonly();
        let win = $me.win.bind($py).readonly();
        let of = $me.of.bind($py).readonly();
        let $t = $crate::allen_ways::Tables { me: $me, cells: cells.as_slice()?, ok: ok.as_slice()?, d: d.as_slice()?, win: win.as_slice()?, of: of.as_slice()? };
    };
}

#[pymethods]
impl AllenSteps {
    /// mean: what 8 dots in a row cost on average, by which of them lie in a crate (bit k = dot k), as numpy says it. back: d with the goal first; without it (code of Speed 22) it is made here
    #[classattr]
    const SHARED: bool = true;

    #[new]
    #[pyo3(signature = (org, shape, cells, ok, d, see, way, kind, win, of, crate_at, in_crate, mean, back=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python, org: (f32, f32), shape: (i64, i64), cells: Py<PyArray2<f32>>, ok: Py<PyArray2<bool>>, d: Py<PyArray3<f32>>, see: Py<PyArray3<bool>>, way: Py<PyArray3<i32>>, kind: Py<PyArray3<i8>>, win: Py<PyArray2<i64>>, of: Py<PyArray2<i64>>,
        crate_at: PyReadonlyArray2<bool>, in_crate: PyReadonlyArray1<bool>, mean: Vec<f32>, back: Option<Py<PyArray3<f32>>>,
    ) -> PyResult<Self> {
        let (n, c, grid) = (cells.bind(py).shape()[0], ok.bind(py).shape()[0], (shape.0 * shape.1) as usize);
        let three = [c, n, n];
        let rows_first = [back.as_ref().map_or(true, |b| b.bind(py).is_c_contiguous()), see.bind(py).is_c_contiguous(), cells.bind(py).is_c_contiguous(), ok.bind(py).is_c_contiguous(), d.bind(py).is_c_contiguous(), way.bind(py).is_c_contiguous(), kind.bind(py).is_c_contiguous(), win.bind(py).is_c_contiguous(), of.bind(py).is_c_contiguous()];
        if rows_first.contains(&false) {
            return Err(PyValueError::new_err("AllenSteps: a table that lies column by column"));
        }
        if n == 0 || ok.bind(py).shape() != [c, n] || d.bind(py).shape() != three || back.as_ref().is_some_and(|b| b.bind(py).shape() != three) || see.bind(py).shape() != three || way.bind(py).shape() != three || kind.bind(py).shape() != three || win.bind(py).shape() != [grid, WINDOW] || of.bind(py).shape() != [c, grid]
            || crate_at.as_array().len() != grid || in_crate.as_array().len() != n || mean.len() != 256
        {
            return Err(shape_error("steps"));
        }
        let back = match back {
            Some(b) => b,
            None => {
                let mut from = vec![0f32; c * n * n];
                for (d, f) in d.bind(py).readonly().as_slice()?.chunks_exact(n * n).zip(from.chunks_exact_mut(n * n)) {
                    for (z, d) in d.chunks_exact(n).enumerate() {
                        for (goal, x) in d.iter().enumerate() {
                            f[goal * n + z] = *x;
                        }
                    }
                }
                PyArray1::from_vec(py, from).reshape(three)?.unbind()
            }
        };
        let (crate_at, in_crate) = (crate_at.as_slice()?.to_vec(), in_crate.as_slice()?.to_vec());
        Ok(Self { org: [org.0, org.1], shape: [shape.0, shape.1], n, cells, ok, d, back, see, way, kind, win, of, crate_at, in_crate, mean })
    }

    /// Routes.stand -> the cell of each, the lines looked at (K, 25) and which of them are free
    #[allow(clippy::type_complexity)]
    fn stand<'py>(
        &self, py: Python<'py>, ways: PyRef<AllenWays>, path: &AllenPath, c: PyReadonlyArray1<i64>, rows: PyReadonlyArray1<i64>, me: PyReadonlyArray2<f32>,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<bool>>, Bound<'py, PyArray2<bool>>)> {
        crate::allen_walls!(path, py, w);
        crate::allen_ground!(ways, py, g);
        crate::allen_tables!(self, py, t);
        let (c, rows, me) = (c.as_slice()?, rows.as_slice()?, me.as_slice()?);
        let k = c.len();
        self.fits(k, c, &[(rows.len(), k), (me.len(), 2 * k)], "stand")?;
        let (mut at, mut known, mut free) = (Vec::with_capacity(k), vec![false; k * WINDOW], vec![false; k * WINDOW]);
        for i in 0..k {
            let l = i * WINDOW..(i + 1) * WINDOW;
            at.push(t.stand(&g, &w, rows[i] as usize, c[i] as usize, at2(me, i), &mut known[l.clone()], &mut free[l]));
        }
        Ok((at.into_pyarray(py), PyArray1::from_vec(py, known).reshape([k, WINDOW])?, PyArray1::from_vec(py, free).reshape([k, WINDOW])?))
    }

    /// Routes.meet
    #[allow(clippy::too_many_arguments)]
    fn meet<'py>(
        &self, py: Python<'py>, ways: PyRef<AllenWays>, path: &AllenPath, c: PyReadonlyArray1<i64>, i: PyReadonlyArray1<i64>, rows: PyReadonlyArray1<i64>, q: PyReadonlyArray2<f32>, reach: f32,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        crate::allen_walls!(path, py, w);
        crate::allen_ground!(ways, py, g);
        crate::allen_tables!(self, py, t);
        let (c, from, rows, q) = (c.as_slice()?, i.as_slice()?, rows.as_slice()?, q.as_slice()?);
        let k = c.len();
        self.fits(k, c, &[(rows.len(), k), (from.len(), k), (q.len(), 2 * k)], "meet")?;
        self.known(from, "meet")?;
        let one = |i: usize| t.meet(&g, &w, rows[i] as usize, c[i] as usize, from[i] as usize, at2(q, i), reach);
        Ok((0..k).map(one).collect::<Vec<_>>().into_pyarray(py))
    }

    /// Routes.sides -> the cells (K, 5) and is there one: out of his sight, a clear shot, away from him, away to the left, to the right
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn sides<'py>(
        &self, py: Python<'py>, c: PyReadonlyArray1<i64>, i: PyReadonlyArray1<i64>, f: PyReadonlyArray1<i64>, me: PyReadonlyArray2<f32>, foe: PyReadonlyArray2<f32>, chosen: PyReadonlyArray1<i64>, calm: PyReadonlyArray1<bool>, within: f32,
    ) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<bool>>)> {
        crate::allen_tables!(self, py, t);
        let see = self.see.bind(py).readonly();
        let see = see.as_slice()?;
        let (c, from, his, me, foe, chosen, calm) = (c.as_slice()?, i.as_slice()?, f.as_slice()?, me.as_slice()?, foe.as_slice()?, chosen.as_slice()?, calm.as_slice()?);
        let k = c.len();
        self.fits(k, c, &[(from.len(), k), (his.len(), k), (me.len(), 2 * k), (foe.len(), 2 * k), (chosen.len(), k), (calm.len(), k)], "sides")?;
        self.known(from, "sides")?;
        self.known(his, "sides")?;
        let (mut to, mut ok) = (vec![0i64; 5 * k], vec![false; 5 * k]);
        for i in 0..k {
            let (z, y) = t.sides(see, c[i] as usize, from[i] as usize, his[i] as usize, at2(me, i), at2(foe, i), chosen[i], calm[i], within);
            to[5 * i..5 * i + 5].copy_from_slice(&z);
            ok[5 * i..5 * i + 5].copy_from_slice(&y);
        }
        Ok((PyArray1::from_vec(py, to).reshape([k, 5])?, PyArray1::from_vec(py, ok).reshape([k, 5])?))
    }

    /// Routes.first, up to the jumps: the next point (K, G, 2), its kind, what the way by it costs (`D` where no line is free), and D: how far it is in the tables
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn first<'py>(
        &self, py: Python<'py>, ways: PyRef<AllenWays>, path: &AllenPath, c: PyReadonlyArray1<i64>, i: PyReadonlyArray1<i64>, rows: PyReadonlyArray1<i64>, me: PyReadonlyArray2<f32>, to: PyReadonlyArray2<i64>,
        on: PyReadonlyArray2<bool>, known: PyReadonlyArray2<bool>, free: PyReadonlyArray2<bool>,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<i8>>, Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
        crate::allen_walls!(path, py, w);
        crate::allen_ground!(ways, py, g);
        crate::allen_tables!(self, py, t);
        let (way, kinds) = (self.way.bind(py).readonly(), self.kind.bind(py).readonly());
        let (way, kinds) = (way.as_slice()?, kinds.as_slice()?);
        let back = self.back.bind(py).readonly();
        let back = back.as_slice()?;
        let ng = to.shape()[1];
        let (c, from, rows, me, to, on) = (c.as_slice()?, i.as_slice()?, rows.as_slice()?, me.as_slice()?, to.as_slice()?, on.as_slice()?);
        let (mut known, mut free) = (known.as_slice()?.to_vec(), free.as_slice()?.to_vec());
        let k = c.len();
        self.fits(k, c, &[(rows.len(), k), (from.len(), k), (me.len(), 2 * k), (to.len(), k * ng), (on.len(), k * ng), (known.len(), k * WINDOW), (free.len(), k * WINDOW)], "first")?;
        self.known(from, "first")?;
        self.known(to, "first")?;
        let mut look = Look::default();
        let (mut p, mut kind, mut cost, mut all) = (Vec::with_capacity(2 * k * ng), Vec::with_capacity(k * ng), Vec::with_capacity(k * ng), Vec::with_capacity(k * ng));
        for i in 0..k {
            let (l, j) = (i * WINDOW..(i + 1) * WINDOW, i * ng..(i + 1) * ng);
            t.first(&g, &w, (way, kinds, back), rows[i] as usize, c[i] as usize, from[i] as usize, at2(me, i), &to[j.clone()], &on[j], &mut known[l.clone()], &mut free[l], &mut look, |z, y, v, d| {
                p.extend(at2(t.cells, z));
                kind.push(y);
                cost.push(v);
                all.push(d);
            });
        }
        Ok((PyArray1::from_vec(py, p).reshape([k, ng, 2])?, PyArray1::from_vec(py, kind).reshape([k, ng])?, PyArray1::from_vec(py, cost).reshape([k, ng])?, PyArray1::from_vec(py, all).reshape([k, ng])?))
    }
}

impl AllenSteps {
    fn fits(&self, _k: usize, c: &[i64], n: &[(usize, usize)], what: &str) -> PyResult<()> {
        let most = self.crate_at.len();
        if n.iter().any(|x| x.0 != x.1) || c.iter().any(|x| *x < 0) || most == 0 {
            return Err(shape_error(what));
        }
        Ok(())
    }

    fn known(&self, cells: &[i64], what: &str) -> PyResult<()> {
        if cells.iter().any(|x| *x as usize >= self.n) {
            return Err(shape_error(what));
        }
        Ok(())
    }
}

/// How far one dash gets. w: the walls around p
pub(crate) fn reach(w: &Walls, p: V2, u: V2, steps: &[f32], far: f32) -> f32 {
    let (met, d, t, rest) = AllenEdge::slide(w, 0, p, u, far);
    let mut end = add(met, mul(t, rest));
    if w.map.floors[w.ai[0] as usize].is_some() && w.over_hazard(0, end) {
        let place = |s: f32| add(add(p, mul(u, s.min(d))), mul(t, (s - d).max(0.0).min(rest)));
        let k = steps.iter().position(|s| w.over_hazard(0, place(*s))).unwrap_or(0);
        end = place(steps[k.max(1) - 1]);
    }
    length([end[0] - p[0], end[1] - p[1]])
}

/// dashahead.reach: how far a dash from p (K, 2) along u (K, 2) gets. steps: the 13 places looked at where it would end in the water, the last one is how far a free dash goes
#[pyfunction]
pub fn allen_reach<'py>(py: Python<'py>, path: PyRef<AllenPath>, rows: PyReadonlyArray1<i64>, p: PyReadonlyArray2<f32>, u: PyReadonlyArray2<f32>, steps: Vec<f32>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    crate::allen_walls!(path, py, w);
    let (rows, p, u) = (rows.as_slice()?, p.as_slice()?, u.as_slice()?);
    let k = rows.len();
    let far = *steps.last().ok_or_else(|| shape_error("reach"))?;
    if p.len() != 2 * k || u.len() != 2 * k || far > DASH_BOX - 1.0 {
        return Err(shape_error("reach"));
    }
    let mut around = Nearby::default();
    let mut out = Vec::with_capacity(k);
    let mut whose = (usize::MAX, [f32::NAN; 2]); // the walls in `around`
    for i in 0..k {
        let (row, p) = (rows[i] as usize, at2(p, i));
        if whose != (row, p) {
            around.take(&w, row, p, DASH_BOX);
            whose = (row, p);
        }
        out.push(reach(&around.walls(&path.map), p, at2(u, i), &steps, far));
    }
    Ok(out.into_pyarray(py))
}
