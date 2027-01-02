//! Rust port of `Goals.refresh` and of the long part of `Goals.pay` (allen_bot/goals.py, body=True): the places he can walk to, the way to each and the inputs the net gets of them.
//! `look` goes as far as `Routes.first`. Whether a dash over water holds stays with Python (`Routes._holds`: numpy's sine and cosine), and `finish` does the rest.
//! The numpy code stays the reference, `allen_bot/test_fastgoals.py` holds the two to the same bits; each line rounds as numpy does there.

use crate::allen_edge::DASH_BOX;
use crate::allen_path::{hypotf, AllenPath, Nearby, V2};
use crate::allen_ways::{at2, length, reach, AllenSteps, AllenWays, Look, INF, LOOK, WINDOW};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const G: usize = 13; // goals.GOALS
const ENEMY: usize = 0;
const DISC: usize = 1;
const CENTER: usize = 2;
const COVER: usize = 3;
const AWAY: usize = 5;
const LEVER: usize = 8;
const ZONE: usize = 9;
const SPOT: usize = 10;
const CHOOSE: usize = 5 * G;
const FLAGS: usize = CHOOSE + 5;
const FIT: usize = FLAGS + 2;
const WIDE: usize = FIT + G; // recall.GOAL_W
const WALK: i8 = 0; // routes.py
const JUMP: i8 = 1;
const AT_LEVER: i8 = 3;
const REST: i64 = 12; // Gates.REST
const PLAYER_R: f64 = 0.5;

fn wrong(what: &str) -> PyErr {
    PyValueError::new_err(format!("AllenGoals.{what}: the sizes do not fit"))
}

/// One map: what routes.Routes knows of it
struct Map {
    steps: Py<AllenSteps>,
    ways: Py<AllenWays>,
    mid: i64,
    spots: Vec<i64>,
    hits: Vec<bool>, // (levers, cells)
    any: Option<Vec<bool>>,
    levers: Vec<V2>,
    lever: Vec<i64>, // (states, cells)
    flip: Vec<Vec<i64>>,
    cfgs: Vec<i64>, // (states, gates)
    ends: Vec<Vec<V2>>, // where each gate can stand, in the order a hit sends it there
    crates: Vec<(V2, f64, usize)>,
    bounds: [f32; 4],
}

impl Map {
    /// Routes.cfg_of: how the gates stand
    fn state(&self, mw: &[f32]) -> usize {
        let g = self.ends.len();
        let mw = &mw[..2 * g];
        if g == 0 || !mw.iter().all(|x| x.is_finite()) || !mw.iter().any(|x| x.abs() > 0.0) {
            return 0;
        }
        let far = |k: usize, e: usize| length([mw[2 * k] - self.ends[k][e][0], mw[2 * k + 1] - self.ends[k][e][1]]);
        let other: Vec<i64> = (0..g).map(|k| (1..self.ends[k].len()).fold(0, |b, e| if far(k, e) < far(k, b) { e } else { b }) as i64).collect();
        let off = |c: &[i64]| c.iter().zip(&other).filter(|(a, b)| a != b).count() as i64;
        let mut best = (i64::MAX, 0);
        for (k, c) in self.cfgs.chunks_exact(g).enumerate() {
            let o = off(c);
            if o < best.0 {
                best = (o, k);
            }
        }
        best.1
    }

    /// Goals._stays: the corners in between which a cell stays in bounds when the arena has shrunk. None: cannot be told yet
    fn stays(&self, now: [f32; 4], half: f64, margin: f64) -> Option<[f32; 4]> {
        let b = self.bounds;
        let (full, rect) = ([b[2] - b[0], b[3] - b[1]], [now[2] - now[0], now[3] - now[1]]);
        let end = full.map(|x| ((2.0 * half) as f32).min(x));
        let k = (full[1] - end[1] > full[0] - end[0]) as usize;
        let f = (((full[k] - rect[k]) / (full[k] - end[k]).max(1e-6)) as f64).min(1.0);
        if f < 0.02 {
            return None;
        }
        let (f, m) = (f as f32, margin as f32);
        let at = |x: usize| b[x] + (now[x] - b[x]) / f;
        Some([at(0) + m, at(1) + m, at(2) - m, at(3) - m])
    }
}

/// What `look` leaves for `finish`, a row for each player
#[derive(Default)]
struct Seen {
    rows: Vec<Vec<usize>>, // of each map
    me: Vec<f32>,
    foe: Vec<f32>,
    disc: Vec<f32>,
    there: Vec<bool>,
    toward: Vec<f32>, // from him to the enemy
    c: Vec<i64>,
    cell: Vec<i64>,
    to: Vec<i64>,
    ok: Vec<bool>,
    p: Vec<f32>,
    kind: Vec<i8>,
    cost: Vec<f32>,
    all: Vec<f32>,
    jumps: Vec<(usize, usize, V2, V2)>, // player, place, where the dash lands, the middle of his cell
}

/// Sizes and limits of goals.py, routes.py, ways.py, zonenav.py
#[derive(FromPyObject)]
struct Sizes {
    #[pyo3(item)]
    opp: usize, // where the enemy and the discs begin in the inputs, how wide a disc is
    #[pyo3(item)]
    disc: usize,
    #[pyo3(item)]
    wide: usize,
    #[pyo3(item)]
    reach: f32,
    #[pyo3(item)]
    meet: f32,
    #[pyo3(item)]
    pickup: f32,
    #[pyo3(item)]
    walked: bool, // of several discs the one with the shortest walk, not the nearest as the crow flies (D326)
    #[pyo3(item)]
    take: f32, // from which "is it mine" on he may take a disc: his own is 1, one that is nobody's .5 (D314)
    #[pyo3(item)]
    half: f64,
    #[pyo3(item)]
    margin: f64,
    #[pyo3(item)]
    far: f64,
    #[pyo3(item)]
    steps: Vec<f32>,
}

#[pyclass]
pub struct AllenGoals {
    s: Sizes,
    maps: Vec<Map>,
    seen: Seen,
}

#[pymethods]
impl AllenGoals {
    #[classattr]
    const WIDE: usize = WIDE;
    /// It knows Sizes.take
    #[classattr]
    const TAKES: bool = true;
    /// It knows Sizes.walked
    #[classattr]
    const WALKED: bool = true;

    #[new]
    fn new(sizes: Sizes) -> PyResult<Self> {
        if sizes.wide < 8 || sizes.far > (DASH_BOX - 1.0) as f64 || sizes.steps.is_empty() {
            return Err(wrong("new"));
        }
        Ok(Self { s: sizes, maps: vec![], seen: Seen::default() })
    }

    /// The next map, in the order of their numbers
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self, py: Python, steps: Py<AllenSteps>, ways: Py<AllenWays>, mid: i64, spots: Vec<i64>, hits: PyReadonlyArray2<bool>, levers: Vec<(f32, f32)>, lever: PyReadonlyArray2<i64>, flip: Vec<Vec<i64>>,
        cfgs: PyReadonlyArray2<i64>, ends: Vec<Vec<[f32; 2]>>, crates: Vec<(f32, f32, f64, usize)>, bounds: [f32; 4],
    ) -> PyResult<()> {
        let (n, c, l) = (steps.borrow(py).n, cfgs.shape()[0], levers.len());
        let states = |x: &i64| *x < c as i64;
        if hits.shape() != [l, n] || lever.shape() != [c, n] || c == 0 || flip.len() != c || flip.iter().any(|f| f.len() != l || !f.iter().all(states)) || cfgs.shape()[1] != ends.len() || ends.iter().any(|e| e.is_empty()) || spots.len() > G - SPOT
            || spots.iter().chain([&mid]).any(|x| *x < 0 || *x as usize >= n) || lever.as_array().iter().any(|x| *x >= l as i64)
        {
            return Err(wrong("add"));
        }
        let hits: Vec<bool> = hits.as_array().iter().copied().collect();
        let any: Vec<bool> = (0..n).map(|z| (0..l).any(|s| hits[s * n + z])).collect();
        self.maps.push(Map {
            steps, ways, mid, spots, hits, any: any.contains(&true).then_some(any), levers: levers.iter().map(|x| [x.0, x.1]).collect(), lever: lever.as_array().iter().copied().collect(), flip,
            cfgs: cfgs.as_array().iter().copied().collect(), ends, crates: crates.iter().map(|x| ([x.0, x.1], x.2, x.3)).collect(), bounds,
        });
        Ok(())
    }

    /// Goals.refresh up to `Routes.first`. bare: the walls without pots. goal, held, new and gates (Gates: cfg, cd, mw, still) are written on.
    /// -> the jumps to look at: player, map, where he would land (J, 2), and is he so near the middle of his cell that it holds
    #[pyo3(signature = (bare, ai, feat, wh, center, side, dynamic, reset, before, goal, held, new, gates))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn look<'py>(
        &mut self, py: Python<'py>, bare: PyRef<AllenPath>, ai: PyReadonlyArray1<i64>, feat: PyReadonlyArray2<f32>, wh: PyReadonlyArray2<f32>, center: PyReadonlyArray2<f32>, side: PyReadonlyArray2<f32>, dynamic: (PyReadonlyArray3<f32>, PyReadonlyArray2<f32>),
        reset: Option<PyReadonlyArray1<bool>>, before: (PyReadonlyArray1<i64>, PyReadonlyArray2<i64>, Option<PyReadonlyArray2<f32>>), mut goal: PyReadwriteArray1<i64>, mut held: PyReadwriteArray1<i64>, mut new: PyReadwriteArray1<bool>,
        mut gates: (PyReadwriteArray1<i64>, PyReadwriteArray2<f32>, PyReadwriteArray3<f32>, PyReadwriteArray1<i64>),
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<bool>>)> {
        let m = ai.len();
        let (fw, sw_w, mw_w) = (feat.shape()[1], dynamic.1.shape()[1], dynamic.0.shape()[1]);
        let two = [m, 2];
        if feat.shape()[0] != m || fw < self.s.disc + 12 * self.s.wide || fw < self.s.opp + 5 || wh.shape() != two || center.shape() != two || side.shape() != [m, 5] || dynamic.0.shape() != [m, mw_w, 2] || dynamic.1.shape()[0] != m
            || reset.as_ref().is_some_and(|r| r.shape() != [m]) || before.0.shape() != [m] || before.1.shape() != [m, G] || before.2.as_ref().is_some_and(|b| b.shape() != [m, sw_w]) || goal.shape() != [m] || held.shape() != [m] || new.shape() != [m]
            || gates.0.shape() != [m] || gates.1.shape() != [m, sw_w] || gates.2.shape() != [m, mw_w, 2] || gates.3.shape() != [m]
        {
            return Err(wrong("look"));
        }
        let (ai, feat, wh, center, side, mw, sw) = (ai.as_slice()?, feat.as_slice()?, wh.as_slice()?, center.as_slice()?, side.as_slice()?, dynamic.0.as_slice()?, dynamic.1.as_slice()?);
        let (seen, lever) = (before.0.as_slice()?, before.1.as_slice()?);
        let (goal, held, new) = (goal.as_slice_mut()?, held.as_slice_mut()?, new.as_slice_mut()?);
        let (cfg, cd, was, still) = (gates.0.as_slice_mut()?, gates.1.as_slice_mut()?, gates.2.as_slice_mut()?, gates.3.as_slice_mut()?);
        if let Some(old) = &before.2 {
            let old = old.as_slice()?;
            for r in 0..m {
                let l = lever[r * G + seen[r].max(0) as usize];
                let at = r * sw_w + l.max(0) as usize;
                if l >= 0 && seen[r] == LEVER as i64 && goal[r] == LEVER as i64 && sw[at] > old[at] + 1e-3 {
                    goal[r] = -1; // hit it, done there: what next?
                }
            }
        }
        if let Some(reset) = &reset {
            for (r, x) in reset.as_slice()?.iter().enumerate() {
                if *x {
                    (goal[r], held[r], new[r]) = (-1, 0, true);
                }
            }
        }
        let mut s = Seen {
            rows: vec![vec![]; self.maps.len()], me: vec![0.0; 2 * m], foe: vec![0.0; 2 * m], disc: vec![0.0; 2 * m], there: vec![false; m], toward: vec![0.0; 2 * m], c: vec![0; m], cell: vec![0; m], to: vec![0; m * G],
            ok: vec![false; m * G], p: vec![0.0; 2 * m * G], kind: vec![WALK; m * G], cost: vec![0.0; m * G], all: vec![0.0; m * G], jumps: vec![],
        };
        let (mut mine, mut several) = (vec![false; m], vec![false; m]);
        for r in 0..m {
            let (f, w) = (&feat[r * fw..(r + 1) * fw], at2(wh, r));
            for x in 0..2 {
                s.me[2 * r + x] = center[2 * r + x] + f[x] * w[x] * 0.5;
                s.toward[2 * r + x] = f[self.s.opp + x] * w[x];
                s.foe[2 * r + x] = s.me[2 * r + x] + s.toward[2 * r + x];
            }
            s.there[r] = f[self.s.opp + 4] > 0.5;
            let (mut best, mut many) = ((f32::NAN, [0.0; 2]), 0);
            for (k, q) in f[self.s.disc..].chunks_exact(self.s.wide).take(12).enumerate() {
                let v = [q[0] * w[0], q[1] * w[1]];
                let may = (q[6] > 0.5) & (q[7] > self.s.take);
                let far = if may { unsafe { hypotf(v[0], v[1]) } } else { 99.0 };
                many += may as usize;
                if k == 0 || far < best.0 {
                    best = (far, v);
                }
            }
            (s.disc[2 * r], s.disc[2 * r + 1]) = (s.me[2 * r] + best.1[0], s.me[2 * r + 1] + best.1[1]);
            mine[r] = (best.0 < 90.0) & (f[6] < 0.5);
            several[r] = mine[r] && many > 1 && self.s.walked;
            if ai[r] >= 0 {
                s.rows.get_mut(ai[r] as usize).ok_or_else(|| wrong("look"))?.push(r);
            }
        }
        crate::allen_walls!(bare, py, w);
        let mut look = Look::default();
        for (map, rows) in self.maps.iter().zip(&s.rows) {
            if rows.is_empty() {
                continue;
            }
            if map.ends.len() > mw_w || map.levers.len() > sw_w {
                return Err(wrong("look"));
            }
            let (steps, ways) = (map.steps.borrow(py), map.ways.borrow(py));
            let me: &AllenSteps = &steps;
            crate::allen_ground!(ways, py, g);
            crate::allen_tables!(me, py, t);
            let (see, way, kinds, back) = (me.see.bind(py).readonly(), me.way.bind(py).readonly(), me.kind.bind(py).readonly(), me.back.bind(py).readonly());
            let (see, way, kinds, back) = (see.as_slice()?, way.as_slice()?, kinds.as_slice()?, back.as_slice()?);
            let n = me.n;
            for &r in rows {
                // Gates.update
                let (now, old) = (&mw[r * mw_w * 2..(r + 1) * mw_w * 2], &mut was[r * mw_w * 2..(r + 1) * mw_w * 2]);
                let (cool, before) = (&sw[r * sw_w..(r + 1) * sw_w], &mut cd[r * sw_w..(r + 1) * sw_w]);
                let stand = map.state(now) as i64;
                let mut c = if new[r] { stand } else { cfg[r] };
                let mut moved = now.iter().zip(&*old).any(|(a, b)| (a - b).abs() > 1e-3);
                for l in 0..map.levers.len() {
                    if cool[l] > before[l] + 1e-3 && !new[r] {
                        let f = map.flip[c as usize][l];
                        (c, moved) = (if f >= 0 { f } else { c }, true);
                    }
                }
                still[r] = if moved && !new[r] { 0 } else { still[r] + 1 };
                if still[r] > REST {
                    c = stand;
                }
                cfg[r] = c;
                before.copy_from_slice(cool);
                old.copy_from_slice(now);
                // the places
                let (me, foe, mut disc, c) = (at2(&s.me, r), at2(&s.foe, r), at2(&s.disc, r), c as usize);
                let (mut known, mut free) = ([false; WINDOW], [false; WINDOW]);
                let i = t.stand(&g, &w, r, c, me, &mut known, &mut free);
                let his = t.cell(c, foe);
                let own = &t.d[(c * n + i as usize) * n..][..n];
                let edges = &side[5 * r..5 * r + 4]; // all 0: nobody told
                let sudden = side[5 * r + 4] > 0.5 || (edges.iter().any(|x| *x != 0.0) && edges.iter().any(|x| (x.abs() - 1.0).abs() > 1e-3));
                if several[r] {
                    let (mut p, mut far, mut cell, mut left, mut some) = ([[0f32; 2]; 12], [0f32; 12], [0i64; 12], [0f32; 12], 0);
                    for q in feat[r * fw + self.s.disc..(r + 1) * fw].chunks_exact(self.s.wide).take(12).filter(|q| (q[6] > 0.5) & (q[7] > self.s.take)) {
                        let v = [q[0] * wh[2 * r], q[1] * wh[2 * r + 1]];
                        (p[some], far[some]) = ([me[0] + v[0], me[1] + v[1]], unsafe { hypotf(v[0], v[1]) });
                        cell[some] = t.meet(&g, &w, r, c, i as usize, p[some], self.s.meet);
                        some += 1;
                    }
                    let mut k = 0;
                    t.first(&g, &w, (way, kinds, back), r, c, i as usize, me, &cell[..some], &[true; 12][..some], &mut known, &mut free, &mut look, |_, _, v, _| {
                        let z = at2(t.cells, cell[k] as usize);
                        left[k] = v + unsafe { hypotf(p[k][0] - z[0], p[k][1] - z[1]) };
                        k += 1;
                    });
                    let (mut walk, mut crow) = (f32::INFINITY, f32::INFINITY);
                    for k in 0..some {
                        if left[k] < walk || (left[k] == walk && far[k] < crow) {
                            (walk, crow, disc) = (left[k], far[k], p[k]);
                        }
                    }
                    (s.disc[2 * r], s.disc[2 * r + 1]) = (disc[0], disc[1]);
                }
                let mut to = [map.mid; G];
                let mut ok = [false; G];
                (to[ENEMY], ok[ENEMY], to[DISC], ok[DISC]) = (his, s.there[r], t.cell(c, disc), mine[r]);
                for (k, q) in [(ENEMY, foe), (DISC, disc)] {
                    if ok[k] {
                        to[k] = t.meet(&g, &w, r, c, i as usize, q, self.s.meet);
                    }
                }
                let (z, y) = t.sides(see, c, i as usize, his as usize, me, foe, goal[r] - AWAY as i64, s.there[r] && !sudden, self.s.reach);
                to[COVER..COVER + 5].copy_from_slice(&z);
                ok[COVER..COVER + 5].copy_from_slice(&y);
                let nearest = |fits: &dyn Fn(usize) -> bool| {
                    let mut b = (INF, 0);
                    for (z, d) in own.iter().enumerate() {
                        if *d < b.0 && fits(z) {
                            b = (*d, z as i64);
                        }
                    }
                    b.1
                };
                if let Some(any) = &map.any {
                    (to[LEVER], ok[LEVER]) = (nearest(&|z| any[z]), !sudden);
                }
                if sudden {
                    let edge = |x: usize| center[2 * r + x % 2] + side[5 * r + x] * wh[2 * r + x % 2] * 0.5;
                    if let Some(b) = map.stays([edge(0), edge(1), edge(2), edge(3)], self.s.half, self.s.margin) {
                        let inside = |z: usize| {
                            let q = at2(t.cells, z);
                            q[0] > b[0] && q[1] > b[1] && q[0] < b[2] && q[1] < b[3]
                        };
                        if (0..n).any(inside) {
                            (to[ZONE], ok[ZONE]) = (nearest(&inside), true);
                        }
                    }
                }
                for (k, x) in map.spots.iter().enumerate() {
                    (to[SPOT + k], ok[SPOT + k]) = (*x, !sudden);
                }
                for k in 0..G {
                    ok[k] &= own[to[k] as usize].is_finite();
                }
                ok[CENTER] = true; // so there is always one
                let mut k = r * G;
                t.first(&g, &w, (way, kinds, back), r, c, i as usize, me, &to, &ok, &mut known, &mut free, &mut look, |z, kind, v, d| {
                    s.p[2 * k..2 * k + 2].copy_from_slice(&at2(t.cells, z));
                    (s.kind[k], s.cost[k], s.all[k]) = (kind, v, d);
                    k += 1;
                });
                for k in 0..G {
                    if s.kind[r * G + k] == JUMP && ok[k] {
                        s.jumps.push((r, k, at2(t.cells, way[(c * n + i as usize) * n + to[k] as usize] as usize), at2(t.cells, i as usize)));
                    }
                }
                (s.c[r], s.cell[r]) = (c as i64, i);
                s.to[r * G..(r + 1) * G].copy_from_slice(&to);
                s.ok[r * G..(r + 1) * G].copy_from_slice(&ok);
            }
        }
        new.fill(false);
        let j = &s.jumps;
        let out = (
            j.iter().map(|x| x.0 as i64).collect::<Vec<_>>().into_pyarray(py), j.iter().map(|x| ai[x.0]).collect::<Vec<_>>().into_pyarray(py), PyArray1::from_vec(py, j.iter().flat_map(|x| x.2).collect()).reshape([j.len(), 2])?,
            j.iter().map(|x| length([x.3[0] - s.me[2 * x.0], x.3[1] - s.me[2 * x.0 + 1]]) < 0.25).collect::<Vec<_>>().into_pyarray(py),
        );
        self.seen = s;
        Ok(out)
    }

    /// The rest of it. holds: for each of the jumps. -> the inputs, then what Goals keeps: me, next, ok, dist, jump, lever, crate, ask, seen, and for `left`: the state of the gates and the cells to walk to
    #[allow(clippy::type_complexity)]
    fn finish<'py>(
        &mut self, py: Python<'py>, bare: PyRef<AllenPath>, full: PyRef<AllenPath>, pb: PyReadonlyArray2<f32>, holds: PyReadonlyArray1<bool>, goal: PyReadonlyArray1<i64>, held: PyReadonlyArray1<i64>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<bool>>, Bound<'py, PyArray2<f32>>), (Bound<'py, PyArray2<bool>>, Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<bool>>), (Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<i64>>), (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<i64>>))> {
        let mut s = std::mem::take(&mut self.seen);
        let (m, pots) = (s.c.len(), pb.shape()[1]);
        let holds = holds.as_slice()?;
        if pb.shape()[0] != m || holds.len() != s.jumps.len() || goal.shape() != [m] || held.shape() != [m] {
            return Err(wrong("finish"));
        }
        let (pb, goal, held) = (pb.as_slice()?, goal.as_slice()?, held.as_slice()?);
        for ((r, k, land, mid), holds) in s.jumps.iter().zip(holds) {
            let k = r * G + k;
            s.p[2 * k..2 * k + 2].copy_from_slice(if *holds { land } else { mid });
            if !holds {
                s.kind[k] = WALK;
            }
        }
        crate::allen_walls!(bare, py, w);
        crate::allen_walls!(full, py, all);
        let (mut dist, mut jump, mut lever, mut crates, mut at) = (vec![0f32; m * G], vec![false; m * G], vec![-1i64; m * G], vec![false; m * G], vec![0f32; 2 * m * G]);
        let mut door = vec![false; m]; // has his map a portal (D318)
        for (map, rows) in self.maps.iter().zip(&s.rows) {
            if rows.is_empty() {
                continue;
            }
            if map.crates.iter().any(|x| x.2 >= pots) {
                return Err(wrong("finish"));
            }
            let (steps, ways) = (map.steps.borrow(py), map.ways.borrow(py));
            let n = steps.n;
            crate::allen_ground!(ways, py, g);
            let cells = steps.cells.bind(py).readonly();
            let cells = cells.as_slice()?;
            for &r in rows {
                door[r] = ways.has_door(0);
                let l = r * G..(r + 1) * G;
                let (ok, kind, p, to) = (&s.ok[l.clone()], &s.kind[l.clone()], &mut s.p[2 * r * G..2 * (r + 1) * G], &s.to[l.clone()]);
                let (me, things, i) = (at2(&s.me, r), [at2(&s.foe, r), at2(&s.disc, r)], s.cell[r] as usize);
                let (jump, lever, crates, at) = (&mut jump[l.clone()], &mut lever[l.clone()], &mut crates[l.clone()], &mut at[2 * r * G..2 * (r + 1) * G]);
                let here = (0..map.levers.len()).rev().find(|x| map.hits[x * n + i]).map(|x| x as i64);
                for k in 0..G {
                    at[2 * k..2 * k + 2].copy_from_slice(&if k < 2 { things[k] } else { at2(cells, to[k] as usize) });
                    let d = if kind[k] == WALK { s.cost[r * G + k] } else { s.all[r * G + k] };
                    dist[r * G + k] = if d.is_finite() { d } else { 40.0 };
                    jump[k] = kind[k] == JUMP && ok[k];
                    if ok[k] {
                        lever[k] = if kind[k] == AT_LEVER { map.lever[s.c[r] as usize * n + i] } else { -1 };
                        if k == LEVER {
                            lever[k] = here.unwrap_or(lever[k]);
                        }
                        if lever[k] >= 0 {
                            p[2 * k..2 * k + 2].copy_from_slice(&map.levers[lever[k] as usize]);
                        }
                    }
                }
                for (k, q) in things.iter().enumerate() {
                    // the last bit goes to the thing itself, not to the middle of its cell: if he can walk straight there
                    if ok[k] && kind[k] == WALK && length([q[0] - me[0], q[1] - me[1]]) < LOOK + 1.0 && g.walks(&w, r, me, *q, self.s.pickup) {
                        p[2 * k..2 * k + 2].copy_from_slice(q);
                    }
                }
                if !map.crates.is_empty() {
                    let pb = &pb[r * pots..(r + 1) * pots];
                    for k in 0..G {
                        if ok[k] && !jump[k] {
                            crates[k] = ahead(&map.crates, me, at2(p, k), pb, |u, far| all.cast(r, me, u, far, 0.48).hit && !w.cast(r, me, u, far, 0.48).hit);
                        }
                    }
                }
            }
        }
        let (mut ask, mut chosen, mut out) = (vec![false; m], vec![-1i64; m], vec![0f32; m * WIDE]);
        let (far, near) = (self.s.far as f32, (self.s.far + 0.5) as f32);
        let mut around = Nearby::default();
        for r in 0..m {
            let (me, e, o) = (at2(&s.me, r), at2(&s.toward, r), &mut out[r * WIDE..(r + 1) * WIDE]);
            let g = goal[r];
            ask[r] = g < 0 || !s.ok[r * G + g as usize];
            let l = length(e);
            let u = if (l > 1e-5) & s.there[r] { [e[0] / l.max(1e-5), e[1] / l.max(1e-5)] } else { [1.0, 0.0] };
            let mut taken = false; // are his walls in `around`
            for k in 0..G {
                let x = r * G + k;
                let (ok, d, next, place) = (s.ok[x], dist[x], at2(&s.p, x), at2(&at, x));
                if !ok {
                    continue;
                }
                let v = [next[0] - me[0], next[1] - me[1]];
                let first = length(v);
                let t = [v[0] / first.max(0.5), v[1] / first.max(0.5)];
                o[4 * k] = 1.0;
                o[4 * k + 1] = t[0] * u[0] + t[1] * u[1];
                o[4 * k + 2] = u[0] * t[1] - u[1] * t[0];
                o[4 * k + 3] = d.min(20.0) / 20.0;
                // does a dash there fall short, fit or overshoot: not the straight way, or through a portal, means along the first leg, and all of the route counts
                let (mut v2, mut l) = ([place[0] - me[0], place[1] - me[1]], 0.0);
                l += length(v2);
                if d > 1.15 * l + 1.0 || (door[r] && d < l - 1.0) {
                    (v2, l) = (v, d);
                }
                let mut fit = ((far - l) / far).max(-1.0).min(1.0);
                if l < near {
                    if !taken {
                        around.take(&all, r, me, DASH_BOX);
                        taken = true;
                    }
                    let n = length(v2).max(1e-3);
                    let gets = reach(&around.walls(&all), me, [v2[0] / n, v2[1] / n], &self.s.steps, *self.s.steps.last().unwrap_or(&far));
                    fit = ((gets - l) / far).max(-1.0).min(1.0);
                }
                o[FIT + k] = fit;
            }
            if ask[r] {
                o[CHOOSE] = 1.0;
            } else {
                let k = g as usize;
                chosen[r] = g;
                o[4 * G + k] = 1.0;
                o[CHOOSE + 1] = (held[r] as f64 / 60.0).min(1.0) as f32;
                o.copy_within(4 * k + 1..4 * k + 4, CHOOSE + 2);
                o[FLAGS] = jump[r * G + k] as u8 as f32;
                o[FLAGS + 1] = (crates[r * G + k] || lever[r * G + k] >= 0) as u8 as f32;
            }
        }
        macro_rules! shaped {
            ($v:expr, $d:expr) => {
                PyArray1::from_vec(py, $v).reshape($d)?
            };
        }
        // a place on no map has no next point
        Ok((
            shaped!(out, [m, WIDE]), (shaped!(s.me, [m, 2]), shaped!(s.p, [m, G, 2]), shaped!(s.ok, [m, G]), shaped!(dist, [m, G])), (shaped!(jump, [m, G]), shaped!(lever, [m, G]), shaped!(crates, [m, G])),
            (ask.into_pyarray(py), chosen.into_pyarray(py)), (s.c.into_pyarray(py), shaped!(s.to, [m, G])),
        ))
    }

    /// For Goals.pay: how far it is now from `now` (K, 2) to the cell to (K,), for the players rows on the maps ai with their gates in state c -> (how far, is it a dash over water: then ask Routes.first)
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn left<'py>(
        &self, py: Python<'py>, bare: PyRef<AllenPath>, ai: PyReadonlyArray1<i64>, rows: PyReadonlyArray1<i64>, c: PyReadonlyArray1<i64>, to: PyReadonlyArray1<i64>, now: PyReadonlyArray2<f32>,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<bool>>)> {
        let (ai, rows, c, to, now) = (ai.as_slice()?, rows.as_slice()?, c.as_slice()?, to.as_slice()?, now.as_slice()?);
        let k = ai.len();
        if rows.len() != k || c.len() != k || to.len() != k || now.len() != 2 * k || ai.iter().any(|a| *a < 0 || *a as usize >= self.maps.len()) {
            return Err(wrong("left"));
        }
        crate::allen_walls!(bare, py, w);
        let (mut far, mut jump, mut look) = (vec![0f32; k], vec![false; k], Look::default());
        for (a, map) in self.maps.iter().enumerate() {
            if !ai.contains(&(a as i64)) {
                continue;
            }
            let (steps, ways) = (map.steps.borrow(py), map.ways.borrow(py));
            let me: &AllenSteps = &steps;
            crate::allen_ground!(ways, py, g);
            crate::allen_tables!(me, py, t);
            let (way, kinds, back) = (me.way.bind(py).readonly(), me.kind.bind(py).readonly(), me.back.bind(py).readonly());
            let (way, kinds, back) = (way.as_slice()?, kinds.as_slice()?, back.as_slice()?);
            for i in (0..k).filter(|i| ai[*i] == a as i64) {
                let (r, c, p) = (rows[i] as usize, c[i] as usize, at2(now, i));
                if to[i] as usize >= me.n {
                    return Err(wrong("left"));
                }
                let (mut known, mut free) = ([false; WINDOW], [false; WINDOW]);
                let z = t.stand(&g, &w, r, c, p, &mut known, &mut free) as usize;
                t.first(&g, &w, (way, kinds, back), r, c, z, p, &to[i..i + 1], &[true], &mut known, &mut free, &mut look, |_, kind, v, d| (far[i], jump[i]) = (if kind == WALK { v } else { d }, kind == JUMP));
            }
        }
        Ok((far.into_pyarray(py), jump.into_pyarray(py)))
    }
}

/// Routes.crate_ahead, then Routes.crate_touched, for one place: does he meet a crate that still stands on the first 2 units of the way from me to `to`. meets: a line with the pots and without
fn ahead(crates: &[(V2, f64, usize)], me: V2, to: V2, pb: &[f32], meets: impl Fn(V2, f32) -> bool) -> bool {
    let v = [to[0] - me[0], to[1] - me[1]];
    let l = length(v);
    if !(l > 1e-3) {
        return false;
    }
    let (u, far) = ([v[0] / l.max(1e-6), v[1] / l.max(1e-6)], l.min(2.0));
    let mut near = false;
    for (c, r, k) in crates {
        let w = [c[0] - me[0], c[1] - me[1]];
        if !(pb[*k] > 0.5) && w[0].abs().max(w[1].abs()) < (2.1 + 2.0 * r + PLAYER_R) as f32 {
            let along = w[0] * u[0] + w[1] * u[1];
            if along > -0.2 && along < far + *r as f32 && (w[0] * u[1] - w[1] * u[0]).abs() < (r + 0.9 * PLAYER_R) as f32 {
                return true;
            }
        }
        near |= pb[*k] < 0.5 && length(w) < (1.5 * r + 2.5) as f32;
    }
    near && meets([v[0] / l, v[1] / l], far)
}
