//! Row 237 (D320): where can he be when, on a map whose floors, walls, portals or tiles move (allen_bot/ahead.py). What moves is played ahead in layers of `DT`, and for each layer we keep the points he can be at:
//! a point is the middle of a cell of the map, or a place on a raft that travels with it. He walks at most `STEP` in a layer, waits, rides, steps over where a raft is near enough, dashes over water and goes
//! through portals. The first layer in which he is at a place is how long the way takes. Used only on maps where something moves by itself; the three maps we train on have only gates and keep their tables.

use crate::config::{Bounds, Shape, ShapeDef};
use crate::geom::signed_distance_shape;
use numpy::{PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Deserialize;

type V2 = [f32; 2];
const DT: f32 = 4.0 / 60.0; // a layer, seconds
const STEP: f32 = 7.5 * DT; // how far he walks in one
const BODY: f32 = 0.5;
const SHORE: f32 = -0.25; // who is told to go straight stays that far inside the floor where his way does: a net follows only roughly
const EDGE: f32 = 0.40; // he falls when all of a circle of .575 is off the floor (sim.rs, is_position_over_hazard): his middle may be this far out
const NEAR_WALL: f32 = 0.10; // he keeps this much more from a wall that moves
const RES: f32 = 0.2; // of the pictures of what never moves
const FAR: f32 = 3.0;
const LAND: [f32; 3] = [9.45 / 1.7556, 10.255 / 1.7556, 11.06 / 1.7556]; // routes.D_SAFE, the middle, D_FULL
const DASH: usize = 4; // layers a dash takes
const COST: usize = 12; // what it counts: as long as to walk as far, else he would dash over every corner of water
const TIGHT: usize = 20; // layers more for a dash that only lands on ground if its direction is exact: a net's is not (routes.OFF)
const SOFT: usize = 5; // layers a crate or pot costs
const LONG: usize = 5; // the longest step, in layers
const NONE: u32 = u32::MAX;
const LEAP: i8 = 100;
const WALLS: u8 = 1; // `near`: a wall, a tile or a mouth that moves comes near this square
const FLOORS: u8 = 2; // a floor does
const JUMPS: u8 = 4; // something does as near as he can dash

#[derive(Deserialize)]
struct MoverDef {
    home: [f32; 2],
    #[serde(default)]
    floors: Vec<ShapeDef>,
    #[serde(default)]
    walls: Vec<ShapeDef>,
    #[serde(default)]
    props: Vec<(usize, ShapeDef)>,
    #[serde(default)]
    points: Vec<V2>,
}

#[derive(Deserialize)]
struct DoorDef {
    shape: ShapeDef,
    mover: i32,
    front: V2,
    to: usize,
}

#[derive(Deserialize)]
struct Spec {
    bounds: Bounds,
    floors: Vec<ShapeDef>,
    walls: Vec<ShapeDef>,
    props: Vec<(usize, ShapeDef)>,
    tiles: Vec<Vec<ShapeDef>>,
    movers: Vec<MoverDef>,
    doors: Vec<DoorDef>,
    points: Vec<V2>,
    /// May he leave the box of the level?
    #[serde(default)]
    outside: bool,
}

struct Mover {
    home: V2,
    floor: Option<Field>,
    wall: Option<Field>,
    props: Vec<(usize, Shape)>,
    pots: Option<Field>, // how far to the nearest of them, broken or not
    pots_r: f32,
    spots: Spots,
    floor_r: f32, // all of its floor lies this near to home; of its walls
    wall_r: f32,
    at: std::ops::Range<usize>, // its points
}

struct Door {
    shape: Shape,
    mover: i32,
    front: V2,
    to: usize,
}

/// A picture of how far it is to something that never moves
struct Field {
    org: V2,
    n: [usize; 2],
    d: Vec<f32>,
    res: f32,
}

impl Field {
    fn new(b: &Bounds, shapes: &[Shape], res: f32) -> Field {
        let org = [b.min_x - 1.0, b.min_y - 1.0];
        let n = [((b.max_x + 1.0 - org[0]) / res) as usize + 2, ((b.max_y + 1.0 - org[1]) / res) as usize + 2];
        let mut d = vec![FAR; n[0] * n[1]];
        for s in shapes {
            let a = s.aabb;
            let lo = |v: f32, k: usize| (((v - FAR - org[k]) / res).max(0.0) as usize).min(n[k]);
            let hi = |v: f32, k: usize| (((v + FAR - org[k]) / res).max(0.0) as usize + 1).min(n[k]);
            for i in lo(a.min_x, 0)..hi(a.max_x, 0) {
                for j in lo(a.min_y, 1)..hi(a.max_y, 1) {
                    let v = signed_distance_shape(org[0] + i as f32 * res, org[1] + j as f32 * res, s).0;
                    let c = &mut d[i * n[1] + j];
                    *c = c.min(v);
                }
            }
        }
        Field { org, n, d, res }
    }

    #[inline]
    fn at(&self, p: V2) -> f32 {
        let res = self.res;
        let f = [((p[0] - self.org[0]) / res).clamp(0.0, self.n[0] as f32 - 1.001), ((p[1] - self.org[1]) / res).clamp(0.0, self.n[1] as f32 - 1.001)];
        let (i, j) = (f[0] as usize, f[1] as usize);
        let (u, v) = (f[0] - i as f32, f[1] - j as f32);
        let g = |i: usize, j: usize| self.d[i * self.n[1] + j];
        (g(i, j) * (1.0 - v) + g(i, j + 1) * v) * (1.0 - u) + (g(i + 1, j) * (1.0 - v) + g(i + 1, j + 1) * v) * u
    }
}

/// Which point is nearest to a place (not further than .9), looked up in squares of .25
struct Spots {
    org: V2,
    n: [i64; 2],
    v: Vec<u32>,
}

impl Spots {
    fn new(lo: V2, hi: V2, pts: &[V2], first: u32) -> Spots {
        let n = [((hi[0] - lo[0]) * 4.0).ceil().max(0.0) as i64 + 1, ((hi[1] - lo[1]) * 4.0).ceil().max(0.0) as i64 + 1];
        let mut best = vec![(0.9f32, NONE); (n[0] * n[1]) as usize];
        for (p, q) in pts.iter().enumerate() {
            let (a, b) = (((q[0] - lo[0]) * 4.0) as i64, ((q[1] - lo[1]) * 4.0) as i64);
            for i in (a - 4).max(0)..(a + 5).min(n[0]) {
                for j in (b - 4).max(0)..(b + 5).min(n[1]) {
                    let d = dist(*q, [lo[0] + (i as f32 + 0.5) * 0.25, lo[1] + (j as f32 + 0.5) * 0.25]);
                    let c = &mut best[(i * n[1] + j) as usize];
                    if d < c.0 {
                        *c = (d, first + p as u32);
                    }
                }
            }
        }
        Spots { org: lo, n, v: best.iter().map(|x| x.1).collect() }
    }
    #[inline]
    fn at(&self, q: V2) -> u32 {
        let (i, j) = (((q[0] - self.org[0]) * 4.0).floor() as i64, ((q[1] - self.org[1]) * 4.0).floor() as i64);
        if i >= 0 && j >= 0 && i < self.n[0] && j < self.n[1] { self.v[(i * self.n[1] + j) as usize] } else { NONE }
    }
}

fn dist(a: V2, b: V2) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn mix(a: V2, b: V2, t: f32) -> V2 {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

fn gap(shapes: &[Shape], p: V2) -> f32 {
    shapes.iter().map(|s| signed_distance_shape(p[0], p[1], s).0).fold(FAR, f32::min)
}

fn on(shapes: &[Shape], p: V2, lim: f32) -> bool {
    shapes.iter().any(|s| signed_distance_shape(p[0], p[1], s).0 <= lim)
}

fn dir(a: usize) -> V2 {
    let (s, c) = (a as f32 * std::f32::consts::PI / 8.0).sin_cos();
    [c, s]
}

fn turned(u: V2, by: V2) -> V2 {
    [u[0] * by[0] - u[1] * by[1], u[0] * by[1] + u[1] * by[0]]
}

fn layers(d: f32) -> usize {
    ((d / STEP - 0.05).ceil() as usize).max(1)
}

#[pyclass]
pub struct AllenAhead {
    walls: Field,
    floor: Field,
    tiles: Vec<Vec<Shape>>,
    tile_at: Vec<Vec<u16>>, // the tiles near each square of 1
    props: Vec<(usize, Shape)>,
    pots: Option<Field>,
    movers: Vec<Mover>,
    doors: Vec<Door>,
    pts: Vec<V2>,          // where each point lies when everything is as the map shows it
    frame: Vec<u16>,       // 0: the map; 1 + m: on mover m
    nb: Vec<Vec<(u32, u8, bool)>>, // from each point, within its frame: (to, layers, only something that moves can be in the way); nothing that never moves is
    fixed: usize,          // so many points do not move: the first ones
    land: Vec<bool>,       // there is always floor under this point
    space: Vec<f32>,       // room beyond his body to what never moves (points that do not move)
    dirs: Vec<u16>,        // the directions in which a dash may cross water and no wall that never moves is in the way
    sq: Vec<u32>,          // the square each of them is in
    spots: Spots,
    rim: Vec<u8>,          // on a mover: 2 at its edge, 1 near it, 0 in the middle: who leaves it from there has walked to the edge first. On the map: 1 where a mouth that never moves is near
    bucket: Vec<Vec<u32>>, // the points of the map in each square of 1
    org: V2,
    n: [i64; 2],
    last: [V2; 2], // the corners he has to stay in between
}

/// What is known for one look ahead
struct Now<'a> {
    w: &'a AllenAhead,
    pose: Vec<[f32; 4]>, // (layer, mover): x, y, cos, sin
    gone: Vec<bool>,     // (layer, tile)
    broken: Vec<bool>,
    k: usize,
    at: Vec<V2>,    // (layer, point that moves): where it is then
    front: Vec<V2>, // (layer, door): where he walks into it then
    near: Vec<u8>,  // for each square of 1: WALLS, FLOORS, JUMPS
}

impl Now<'_> {
    fn p(&self, k: usize, m: usize) -> [f32; 4] {
        self.pose[k.min(self.k - 1) * self.w.movers.len() + m]
    }
    fn out(&self, k: usize, f: u16, q: V2) -> V2 {
        if f == 0 {
            return q;
        }
        let (h, p) = (self.w.movers[f as usize - 1].home, self.p(k, f as usize - 1));
        let d = [q[0] - h[0], q[1] - h[1]];
        [p[0] + d[0] * p[2] - d[1] * p[3], p[1] + d[0] * p[3] + d[1] * p[2]]
    }
    /// How far what he stands on has turned (cos, sin): the directions of a dash turn with it
    fn turn(&self, k: usize, f: u16) -> V2 {
        if f == 0 { [1.0, 0.0] } else { let p = self.p(k, f as usize - 1); [p[2], p[3]] }
    }
    fn home(&self, k: usize, f: u16, q: V2) -> V2 {
        if f == 0 {
            return q;
        }
        let (h, p) = (self.w.movers[f as usize - 1].home, self.p(k, f as usize - 1));
        let d = [q[0] - p[0], q[1] - p[1]];
        [h[0] + d[0] * p[2] + d[1] * p[3], h[1] - d[0] * p[3] + d[1] * p[2]]
    }
    fn pos(&self, k: usize, i: usize) -> V2 {
        if i < self.w.fixed { self.w.pts[i] } else { self.at[k.min(self.k - 1) * (self.w.pts.len() - self.w.fixed) + i - self.w.fixed] }
    }
    /// Is it further than `lim` to the floor?
    fn wet(&self, k: usize, q: V2, lim: f32) -> bool {
        self.wet_since(k, k, q, lim)
    }
    /// The same for where a dash comes down in layer k: the game asks when he leaves (layer `from`) whether the tiles there stand
    fn wet_since(&self, from: usize, k: usize, q: V2, lim: f32) -> bool {
        let k = k.min(self.k - 1);
        if self.w.floor.at(q) <= lim {
            return false;
        }
        if let Some(l) = self.w.square(q).filter(|_| !self.w.tiles.is_empty()) {
            let n = self.w.tiles.len();
            if self.w.tile_at[l].iter().any(|&t| !self.gone[k * n + t as usize] && !self.gone[from.min(self.k - 1) * n + t as usize] && on(&self.w.tiles[t as usize], q, lim)) {
                return false;
            }
        }
        !self.w.movers.iter().enumerate().any(|(m, mv)| mv.floor.as_ref().is_some_and(|f| { let p = self.p(k, m); dist([p[0], p[1]], q) < mv.floor_r + 1.0 } && f.at(self.home(k, m as u16 + 1, q)) <= lim))
    }
    /// How much room there is to a wall or the mouth of a portal, beyond his body
    fn room(&self, k: usize, q: V2) -> f32 {
        self.w.walls.at(q).min(self.moving_room(k, q)) - BODY
    }
    fn moving_room(&self, k: usize, q: V2) -> f32 {
        let mut d = FAR;
        for (m, mv) in self.w.movers.iter().enumerate() {
            let Some(f) = &mv.wall else { continue };
            let p = self.p(k, m);
            if dist([p[0], p[1]], q) < mv.wall_r + 1.0 {
                d = d.min(f.at(self.home(k, m as u16 + 1, q)) - NEAR_WALL);
            }
        }
        for o in &self.w.doors {
            let l = self.home(k, (o.mover + 1) as u16, q);
            if dist(l, o.front) < 2.5 {
                d = d.min(signed_distance_shape(l[0], l[1], &o.shape).0 - 0.03);
            }
        }
        d
    }
    /// What he stands on now: 0 the map, 1 + m mover m
    fn lies(&self, q: V2) -> u16 {
        if self.w.floor.at(q) <= 0.0 { 0 } else { (0..self.w.movers.len()).find(|&m| self.w.movers[m].floor.as_ref().is_some_and(|f| dist([self.p(0, m)[0], self.p(0, m)[1]], q) < self.w.movers[m].floor_r + 1.0 && f.at(self.home(0, m as u16 + 1, q)) <= 0.0)).map_or(0, |m| m as u16 + 1) }
    }
    /// How far it is at least to a wall or a mouth that moves
    fn comes(&self, k: usize, q: V2) -> f32 {
        let mut d = 2.9f32;
        for (m, mv) in self.w.movers.iter().enumerate() {
            let Some(f) = &mv.wall else { continue };
            let p = self.p(k, m);
            if dist([p[0], p[1]], q) < mv.wall_r + 3.0 {
                d = d.min(f.at(self.home(k, m as u16 + 1, q)) - NEAR_WALL);
            }
        }
        for o in self.w.doors.iter().filter(|o| o.mover >= 0) {
            let l = self.home(k, (o.mover + 1) as u16, q);
            d = d.min(signed_distance_shape(l[0], l[1], &o.shape).0 - 0.03);
        }
        d
    }
    /// A crate or a pot that still stands
    fn soft(&self, k: usize, q: V2) -> bool {
        let hit = |(i, s): &(usize, Shape), l: V2| !self.broken.get(*i).copied().unwrap_or(false) && signed_distance_shape(l[0], l[1], s).0 < BODY - 0.05;
        self.w.pots.as_ref().is_some_and(|f| f.at(q) < BODY + 0.1) && self.w.props.iter().any(|x| hit(x, q))
            || self.w.movers.iter().enumerate().any(|(m, mv)| mv.pots.as_ref().is_some_and(|f| { let p = self.p(k, m); dist([p[0], p[1]], q) < mv.pots_r + 1.0 && f.at(self.home(k, m as u16 + 1, q)) < BODY + 0.1 }) && { let l = self.home(k, m as u16 + 1, q); mv.props.iter().any(|x| hit(x, l)) })
    }
    fn stand(&self, k: usize, i: usize) -> bool {
        let q = self.pos(k, i);
        if !self.w.inside(q, 0.0) || i < self.w.fixed && self.w.space[i] < -0.02 {
            return false;
        }
        (self.w.land[i] || !self.wet(k, q, 0.1)) && if i < self.w.fixed { self.moving_room(k, q) - BODY >= -0.02 } else { self.room(k, q) >= -0.02 }
    }
    /// He goes straight from a (layer k) to b (layer k + d): is there floor under him and no wall in his way?
    fn line(&self, k: usize, a: V2, b: V2, d: usize, from: f32) -> bool {
        let n = (dist(a, b) / 0.3).ceil().max(1.0) as usize;
        let air = from > 0.0 && self.wet(k, a, EDGE); // in the middle of a dash: he comes down further on
        (1..n).all(|i| {
            let t = i as f32 / n as f32;
            let (q, l) = (mix(a, b, t), k + (d as f32 * t).round() as usize);
            (air || !self.wet(l, q, EDGE)) && (t < from || self.room(l, q) >= -0.03)
        })
    }
    /// Does a dash along u that leaves in layer k also end on ground when it goes a 16th of a turn to either side (routes._holds), or a little later?
    fn firm(&self, k: usize, q: V2, u: V2) -> bool {
        let (c, s) = (std::f32::consts::FRAC_PI_8.cos(), std::f32::consts::FRAC_PI_8.sin());
        LAND.iter().all(|r| !self.wet_since(k + 2, k + 2 + DASH, [q[0] + u[0] * r, q[1] + u[1] * r], 0.0))
            && [s, -s].iter().all(|&s| {
                let v = [u[0] * c - u[1] * s, u[0] * s + u[1] * c];
                LAND.iter().all(|r| !self.wet_since(k, k + DASH, [q[0] + v[0] * r, q[1] + v[1] * r], 0.0)) && (1..=8).all(|i| { let r = i as f32 * 0.8; self.room(k + i / 2, [q[0] + v[0] * r, q[1] + v[1] * r]) >= -0.05 })
            })
    }
    /// Does he stay clear of the edge on the straight line from a (now) to b (layer l)? Not where he is at the edge already, or b is
    fn dry(&self, a: V2, b: V2, l: usize) -> bool {
        let n = (dist(a, b) / 0.3).ceil().max(1.0) as usize;
        let lim = if self.wet(0, a, SHORE) || self.wet(l, b, SHORE) { 0.05 } else { SHORE };
        (1..n).all(|i| { let t = i as f32 / n as f32; !self.wet((l as f32 * t).round() as usize, mix(a, b, t), lim) })
    }
    /// The same where nothing that never moves is in the way
    fn clear(&self, k: usize, a: V2, b: V2, d: usize) -> bool {
        let n = (dist(a, b) / 0.3).ceil().max(1.0) as usize;
        (1..n).all(|i| { let t = i as f32 / n as f32; self.moving_room(k + (d as f32 * t).round() as usize, mix(a, b, t)) - BODY >= -0.03 })
    }
    /// Marks the squares something that moves comes near in all these layers
    fn look(&mut self) {
        let w = self.w;
        let n = w.pts.len() - w.fixed;
        self.at = Vec::with_capacity(self.k * n);
        for k in 0..self.k {
            for i in w.fixed..w.pts.len() {
                self.at.push(self.out(k, w.frame[i], w.pts[i]));
            }
        }
        self.front = (0..self.k).flat_map(|k| w.doors.iter().map(move |o| (k, o))).map(|(k, o)| self.out(k, (o.mover + 1) as u16, o.front)).collect();
        let mut near = vec![0u8; (w.n[0] * w.n[1]) as usize];
        let mut mark = |p: V2, r: f32, bit: u8| {
            let r = r + 0.71;
            let lo = |c: usize| ((p[c] - r - w.org[c]).floor() as i64).clamp(0, w.n[c]);
            let hi = |c: usize| ((p[c] + r - w.org[c]).ceil() as i64 + 1).clamp(0, w.n[c]);
            for i in lo(0)..hi(0) {
                for j in lo(1)..hi(1) {
                    if dist([w.org[0] + i as f32 + 0.5, w.org[1] + j as f32 + 0.5], p) < r {
                        near[(i * w.n[1] + j) as usize] |= bit;
                    }
                }
            }
        };
        // `every` of his steps he may have moved on by that much: so much more is marked
        let mut follow = |c: V2, m: usize, every: f32, r: f32, bit: u8| {
            let mut last = [f32::MAX; 2];
            for k in 0..self.k {
                let p = self.out(k, m as u16 + 1, c);
                if dist(p, last) >= every || k == 0 {
                    mark(p, r + every, bit);
                    last = p;
                }
            }
        };
        for (m, mv) in w.movers.iter().enumerate() {
            let mut far = 0.0f32;
            if mv.wall.is_some() {
                follow(mv.home, m, 0.25, mv.wall_r + 0.65 + 1.2, WALLS);
                far = mv.wall_r + 0.65;
            }
            if mv.floor.is_some() {
                follow(mv.home, m, 0.25, mv.floor_r + 2.5, FLOORS);
                far = far.max(mv.floor_r + 1.0);
            }
            if far > 0.0 {
                follow(mv.home, m, 1.0, far + 6.6, JUMPS);
            }
        }
        for o in w.doors.iter().filter(|o| o.mover >= 0) {
            follow(o.front, o.mover as usize, 0.25, 2.5 + 1.2, WALLS);
            follow(o.front, o.mover as usize, 1.0, 2.5 + 6.6, JUMPS);
        }
        let t = w.tiles.len();
        for (l, near_tiles) in w.tile_at.iter().enumerate() {
            if near_tiles.iter().any(|&i| (1..self.k).any(|k| self.gone[k * t + i as usize] != self.gone[i as usize])) {
                let c = [w.org[0] + (l as i64 / w.n[1]) as f32 + 0.5, w.org[1] + (l as i64 % w.n[1]) as f32 + 0.5];
                mark(c, 1.5, WALLS);
                mark(c, 7.3, JUMPS);
            }
        }
        self.near = near;
    }
}

/// How he came to a point in a layer: from which point (NONE: from where he stands now), in which layer he left it, and how
#[derive(Clone, Copy)]
struct Came {
    from: u32,
    at: u16,
    how: i8, // -2 not at all, -1 on foot (or he waited), 1 + d through door d, LEAP + a a dash in direction a
}

impl AllenAhead {
    fn inside(&self, q: V2, more: f32) -> bool {
        let b = &self.last;
        q[0] > b[0][0] + more && q[1] > b[0][1] + more && q[0] < b[1][0] - more && q[1] < b[1][1] - more
    }
    fn square(&self, q: V2) -> Option<usize> {
        let (i, j) = ((q[0] - self.org[0]).floor() as i64, (q[1] - self.org[1]).floor() as i64);
        (i >= 0 && j >= 0 && i < self.n[0] && j < self.n[1]).then(|| (i * self.n[1] + j) as usize)
    }
    /// Room to the walls and the mouths that never move
    fn fixed_room(&self, q: V2) -> f32 {
        self.doors.iter().filter(|o| o.mover < 0 && dist(q, o.front) < 2.5).map(|o| signed_distance_shape(q[0], q[1], &o.shape).0 - 0.03).fold(self.walls.at(q), f32::min) - BODY
    }
    fn around(&self, q: V2, r: i64) -> impl Iterator<Item = u32> + '_ {
        let (i, j) = ((q[0] - self.org[0]).floor() as i64, (q[1] - self.org[1]).floor() as i64);
        (i - r..=i + r).flat_map(move |x| (j - r..=j + r).map(move |y| (x, y))).filter(|&(x, y)| x >= 0 && y >= 0 && x < self.n[0] && y < self.n[1]).flat_map(move |(x, y)| self.bucket[(x * self.n[1] + y) as usize].iter().copied())
    }
}

/// The search: `came[layer * points + point]`
struct Search<'a> {
    n: Now<'a>,
    came: Vec<Came>,
    size: usize,
    ends: usize,
    dash: usize,
    next: usize,    // the first layer not gone on from yet
    stand: Vec<u8>, // (layer, point): 0 not looked at yet, 1 yes, 2 no
    same: Vec<u8>,  // the same for a point that nothing that moves comes near (one on a mover: no wall): in every layer
    still: Vec<bool>, // is it one?
    awake: Vec<bool>, // has he been at a point next to it?
    soft: Vec<u8>,   // a crate or a pot stands there: 0 not looked at yet, 1 no, 2 yes
    tried: Vec<bool>, // has he dashed from it, and nothing that moves is near?
    known: Vec<bool>, // is `still` worked out for the points on this mover?
    safe: Vec<u16>,   // up to this layer nothing can have come near
    quick: f32,
    went: Vec<bool>,  // (door, layer): he has come out there then
}

impl<'a> Search<'a> {
    fn new(n: Now<'a>, dash: usize) -> Search<'a> {
        let (size, ends, w) = (n.w.pts.len(), n.k, n.w);
        let mut still: Vec<bool> = (0..w.fixed).map(|i| { let b = n.near[w.sq[i] as usize]; b & WALLS == 0 && (w.land[i] || b & FLOORS == 0) }).collect();
        let mut same = vec![0u8; size];
        still.resize(size, false);
        same[w.fixed..].fill(0);
        // how fast a wall or a mouth that moves comes nearer, in a layer
        let mut quick = 1e-3f32;
        for k in 1..ends {
            for (m, mv) in w.movers.iter().enumerate() {
                let (a, b) = (n.p(k - 1, m), n.p(k, m));
                let r = w.doors.iter().filter(|o| o.mover == m as i32).map(|o| dist(o.front, mv.home) + 2.0).fold(if mv.wall.is_some() { mv.wall_r } else { 0.0 }, f32::max);
                if r > 0.0 {
                    quick = quick.max(dist([a[0], a[1]], [b[0], b[1]]) + (a[2] - b[2]).hypot(a[3] - b[3]) * r);
                }
            }
        }
        Search { came: vec![Came { from: NONE, at: 0, how: -2 }; ends * size], size, ends, dash, next: 1, stand: vec![0; ends * size], same, still, awake: vec![false; size], soft: vec![0; size], tried: vec![false; size], known: vec![false; w.movers.len()], safe: vec![0; w.fixed], quick, went: vec![false; w.doors.len() * ends], n }
    }
    fn is(&self, k: usize, i: usize) -> bool {
        self.came[k * self.size + i].how > -2
    }
    fn can(&mut self, k: usize, i: usize) -> bool {
        let w = self.n.w;
        if i >= w.fixed && !self.known[w.frame[i] as usize - 1] {
            let m = w.frame[i] as usize - 1;
            self.known[m] = true;
            for i in w.movers[m].at.clone() {
                let free = w.land[i] && (0..self.ends).step_by(3).all(|k| { let q = self.n.pos(k, i); w.inside(q, 0.5) && self.n.room(k, q) >= 1.3 });
                self.still[i] = free;
                self.same[i] = free as u8;
            }
        }
        if i < w.fixed && k <= self.safe[i] as usize {
            return true;
        }
        let s = if self.still[i] { &mut self.same[i] } else { &mut self.stand[k * self.size + i] };
        if *s == 0 {
            *s = 2 - self.n.stand(k, i) as u8;
            if *s == 1 && i < w.fixed && w.land[i] && !self.still[i] {
                let far = self.n.comes(k, w.pts[i]) - BODY;
                self.safe[i] = (k + (far.max(0.0) / self.quick) as usize).min(self.ends) as u16;
            }
        }
        *s == 1
    }
    fn put(&mut self, k: usize, i: usize, c: Came) {
        if k < self.ends && !self.is(k, i) && self.can(k, i) {
            self.awake[i] = true;
            self.came[k * self.size + i] = c;
        }
    }
    fn pos(&self, k: usize, i: usize) -> V2 {
        self.n.pos(k, i)
    }
    fn crate_at(&mut self, k: usize, i: usize) -> bool {
        if self.soft[i] == 0 {
            self.soft[i] = 1 + self.n.soft(k, self.pos(k, i)) as u8;
        }
        self.soft[i] == 2
    }
    /// Where he can be in layer k: where he was, or a step on from a point next to it
    fn reach(&mut self, k: usize) {
        let w = self.n.w;
        for j in 0..self.size {
            if self.is(k, j) || !self.awake[j] || !self.can(k, j) {
                continue;
            }
            if self.is(k - 1, j) {
                self.came[k * self.size + j] = Came { from: j as u32, at: k as u16 - 1, how: -1 };
                continue;
            }
            let calm = self.still[j];
            let b = self.pos(k, j);
            let mut slow = 0;
            for &(i, d, flat) in &w.nb[j] {
                let (i, d) = (i as usize, d as usize);
                if k <= d || !self.is(k - d, i) {
                    continue;
                }
                if slow == 0 {
                    slow = if self.crate_at(k, j) { SOFT } else { 1 };
                }
                let l = if slow == SOFT && !self.crate_at(k, i) { if k <= d + SOFT || !self.is(k - d - SOFT, i) { continue } else { k - d - SOFT } } else { k - d };
                if calm && self.still[i] && (flat || j >= w.fixed) || { let q = self.pos(l, i); if flat { self.n.clear(l, q, b, k - l) } else { self.n.line(l, q, b, k - l, 0.0) } } {
                    self.came[k * self.size + j] = Came { from: i as u32, at: l as u16, how: -1 };
                    break;
                }
            }
        }
    }
    /// On from every point he can be at in layer k, over to what moves, over water and through portals
    fn expand(&mut self, k: usize) {
        let w = self.n.w;
        let swims = w.doors.iter().any(|o| o.mover >= 0);
        for i in 0..self.size {
            if !self.is(k, i) {
                continue;
            }
            let new = !self.is(k - 1, i);
            let fixed = i < w.fixed;
            let near = if fixed { self.n.near[w.sq[i] as usize] } else { WALLS | FLOORS | JUMPS };
            if new {
                self.awake[i] = true;
                for &(j, ..) in &w.nb[i] {
                    self.awake[j as usize] = true;
                }
            }
            if near & FLOORS > 0 && (fixed || w.rim[i] == 2) && (new || (k + i) % 2 == 0) {
                self.step_over(k, self.pos(k, i), Some(w.frame[i]), i as u32, false);
            }
            if (new || (k + i) % 3 == 0) && if fixed { w.rim[i] > 0 || swims && near & WALLS > 0 } else { !w.doors.is_empty() } {
                self.through(k, self.pos(k, i), i as u32);
            }
            if w.dirs[i] > 0 && k >= self.dash && (new || (k + i) % 6 == 0) && !self.tried[i] {
                self.jump(k, self.pos(k, i), w.frame[i], i as u32, w.dirs[i]);
                self.tried[i] = near & JUMPS == 0;
            }
        }
        self.next = k + 1;
    }
    /// The first point nearer than `near` to a goal that he can be at in layer k
    fn there(&self, k: usize, a: &(u16, V2), near: f32, fixed: &[u32]) -> Option<(usize, f32)> {
        let (w, q) = (self.n.w, self.n.out(k, a.0, a.1));
        let hit = |i: usize| { let d = dist(self.pos(k, i), q); (d < near && self.is(k, i)).then_some((i, d)) };
        let first = if a.0 == 0 { fixed.iter().find_map(|&i| hit(i as usize)) } else { w.around(q, near.ceil() as i64).filter_map(|i| hit(i as usize)).min_by_key(|x| x.0) };
        first.or_else(|| w.movers.iter().enumerate().filter(|(m, mv)| !mv.at.is_empty() && { let p = self.n.p(k, *m); dist([p[0], p[1]], q) < mv.floor_r + near + 0.1 }).find_map(|(_, mv)| mv.at.clone().find_map(hit)))
    }
    /// From the place q (on frame f, or where he stands now) in layer k to every point near enough that is on another frame, or to all
    fn step_over(&mut self, k: usize, q: V2, f: Option<u16>, from: u32, start: bool) {
        let w = self.n.w;
        let free = if start { 0.5 } else { 0.0 };
        if f != Some(0) && (w.floor.at(q) < 2.8 || !w.tiles.is_empty()) {
            for j in w.around(q, 2) {
                let b = w.pts[j as usize];
                if self.is(k, j as usize) {
                    continue;
                }
                if (q[0] - b[0]).abs() > 2.6 || (q[1] - b[1]).abs() > 2.6 {
                    continue;
                }
                // while he leaves a raft it still takes him along for about half the step
                let d = layers(dist(q, b));
                if d <= LONG && k + d < self.ends && !self.is(k + d, j as usize) {
                    let a = f.map_or(q, |f| mix(q, self.n.out(k + d, f, self.n.home(k, f, q)), 0.5));
                    let d2 = layers(dist(a, b));
                    if d2 <= LONG && k + d2 < self.ends && !self.is(k + d2, j as usize) && self.can(k + d2, j as usize) && self.n.line(k, q, b, d2, free) {
                        self.put(k + d2, j as usize, Came { from, at: k as u16, how: -1 });
                    }
                }
            }
        }
        for m in 0..w.movers.len() {
            if f == Some(m as u16 + 1) || w.movers[m].at.is_empty() {
                continue;
            }
            let p = self.n.p(k + 2, m);
            if dist([p[0], p[1]], q) > w.movers[m].floor_r + 2.5 || w.movers[m].floor.as_ref().is_some_and(|x| x.at(self.n.home(k + 2, m as u16 + 1, q)) > 2.9) {
                continue;
            }
            for j in w.movers[m].at.clone() {
                if w.rim[j] < 2 || self.is(k, j) {
                    continue;
                }
                let c = self.pos(k, j);
                if (q[0] - c[0]).abs() > 3.1 || (q[1] - c[1]).abs() > 3.1 {
                    continue;
                }
                let d = layers(dist(q, c));
                if d > LONG + 1 || k + d >= self.ends || self.is(k + d, j) {
                    continue;
                }
                let b = self.pos(k + d, j);
                let d2 = layers(dist(q, b));
                if d2 <= LONG && k + d2 < self.ends && !self.is(k + d2, j) && self.can(k + d2, j) {
                    let b = self.pos(k + d2, j);
                    if self.n.line(k, q, b, d2, free) {
                        self.put(k + d2, j, Came { from, at: k as u16, how: -1 });
                    }
                }
            }
        }
    }
    /// A dash from q over water, in any of 16 directions
    fn jump(&mut self, k: usize, q: V2, f: u16, from: u32, dirs: u16) {
        let l = k + DASH;
        if k + COST >= self.ends {
            return;
        }
        let w = self.n.w;
        let turn = self.n.turn(k, f);
        for a in (0..16).filter(|a| dirs >> a & 1 > 0) {
            let u = turned(dir(a), turn);
            let at = |r: f32| [q[0] + u[0] * r, q[1] + u[1] * r];
            let to = at(LAND[1]);
            let mut best = w.spots.at(to);
            if best == NONE || !self.is(k, best as usize) && !self.can(l, best as usize) {
                best = w.movers.iter().enumerate().filter(|(m, mv)| *m + 1 != f as usize && !mv.at.is_empty() && { let p = self.n.p(l, *m); dist([p[0], p[1]], to) < mv.floor_r }).map(|(m, mv)| mv.spots.at(self.n.home(l, m as u16 + 1, to))).find(|&j| j != NONE).unwrap_or(NONE);
            }
            // where he already is he need not land
            if best == NONE || self.is(k, best as usize) || self.is(k + COST, best as usize) || !self.can(l, best as usize) {
                continue;
            }
            let cost = if self.n.firm(k, q, u) { COST } else { COST + TIGHT };
            if k + cost >= self.ends || cost > COST && self.is(k + cost, best as usize) {
                continue;
            }
            if LAND.iter().any(|&r| self.n.wet_since(k, l, at(r), -0.1)) || !(2..10).any(|i| self.n.wet(k + i / 3, at(i as f32 * 0.5), EDGE)) || !(1..=16).all(|i| self.n.room(k + i / 4, at(i as f32 * 0.4)) >= 0.0 && !self.n.soft(k, at(i as f32 * 0.4))) {
                continue;
            }
            self.put(k + cost, best as usize, Came { from, at: k as u16, how: LEAP + a as i8 });
        }
    }
    /// Into a mouth that is near, and on from the other one
    fn through(&mut self, k: usize, q: V2, from: u32) {
        let w = self.n.w;
        for (i, o) in w.doors.iter().enumerate() {
            let f = (o.mover + 1) as u16;
            let a = self.n.front[k * w.doors.len() + i];
            if (q[0] - a[0]).abs() > 2.6 || (q[1] - a[1]).abs() > 2.6 {
                continue;
            }
            let d = layers(dist(q, a));
            if d > LONG || k + d + 1 >= self.ends || self.went[i * self.ends + k + d + 1] {
                continue;
            }
            let b = self.n.out(k + d, f, o.front);
            // the last bit of the way lies in the mouth itself
            let n = (dist(q, b) / 0.3).ceil().max(1.0) as usize;
            if !(1..n).all(|i| { let p = mix(q, b, i as f32 / n as f32); !self.n.wet(k + d, p, EDGE) && self.n.w.walls.at(p) >= BODY - 0.03 }) {
                continue;
            }
            let (e, l) = (&w.doors[o.to], k + d + 1);
            if l >= self.ends || std::mem::replace(&mut self.went[i * self.ends + l], true) {
                continue;
            }
            let out = self.n.out(l, (e.mover + 1) as u16, e.front);
            let near: Vec<usize> = w.around(out, 2).map(|j| j as usize).chain(w.movers.iter().enumerate().filter(|(m, mv)| { let p = self.n.p(l, *m); dist([p[0], p[1]], out) < mv.floor_r + 3.0 }).flat_map(|(_, m)| m.at.clone())).collect();
            for j in near {
                let d = layers(dist(out, self.pos(l, j)));
                if d <= LONG && l + d < self.ends && !self.is(l + d, j) && self.can(l + d, j) && self.n.line(l, out, self.pos(l + d, j), d, 0.6) {
                    self.put(l + d, j, Came { from, at: k as u16, how: 1 + i as i8 });
                }
            }
        }
    }
}

impl AllenAhead {
    pub fn build(spec: &str) -> Result<Self, String> {
        let s: Spec = serde_json::from_str(spec).map_err(|e| format!("AllenAhead: {e}"))?;
        let b = s.bounds;
        let all = |v: &[ShapeDef]| -> Vec<Shape> { v.iter().map(|d| Shape::from_def(d, &b)).collect() };
        let pots = |v: &[(usize, ShapeDef)]| -> Vec<(usize, Shape)> { v.iter().map(|(i, d)| (*i, Shape::from_def(d, &b))).collect() };
        let org = [b.min_x, b.min_y];
        let n = [(b.max_x - b.min_x).ceil() as i64 + 1, (b.max_y - b.min_y).ceil() as i64 + 1];
        let (mut pts, mut frame) = (s.points.clone(), vec![0u16; s.points.len()]);
        let reach = |v: &[Shape], h: V2| v.iter().map(|s| [(s.aabb.min_x, s.aabb.min_y), (s.aabb.min_x, s.aabb.max_y), (s.aabb.max_x, s.aabb.min_y), (s.aabb.max_x, s.aabb.max_y)].iter().map(|c| dist([c.0, c.1], h)).fold(0.0, f32::max)).fold(0.0, f32::max);
        let mut movers = vec![];
        for m in &s.movers {
            let at = pts.len();
            pts.extend(&m.points);
            frame.resize(pts.len(), movers.len() as u16 + 1);
            let (floors, walls) = (all(&m.floors), all(&m.walls));
            let field = |v: &[Shape], r: f32| (!v.is_empty()).then(|| Field::new(&Bounds { min_x: m.home[0] - r - 2.2, max_x: m.home[0] + r + 2.2, min_y: m.home[1] - r - 2.2, max_y: m.home[1] + r + 2.2, ..b }, v, RES / 2.0));
            let (floor_r, wall_r) = (reach(&floors, m.home), reach(&walls, m.home));
            let pot: Vec<Shape> = pots(&m.props).into_iter().map(|x| x.1).collect();
            let pots_r = reach(&pot, m.home);
            movers.push(Mover { home: m.home, floor_r, wall_r, floor: field(&floors, floor_r), wall: field(&walls, wall_r), pots: field(&pot, pots_r), pots_r, props: pots(&m.props), spots: Spots::new([m.home[0] - floor_r, m.home[1] - floor_r], [m.home[0] + floor_r, m.home[1] + floor_r], &m.points, at as u32), at: at..pts.len() });
        }
        let mut w = AllenAhead {
            walls: Field::new(&b, &all(&s.walls), RES),
            floor: Field::new(&b, &all(&s.floors), RES),
            tiles: s.tiles.iter().map(|t| all(t)).collect(),
            tile_at: vec![vec![]; (n[0] * n[1]) as usize],
            pots: (!s.props.is_empty()).then(|| Field::new(&b, &pots(&s.props).into_iter().map(|x| x.1).collect::<Vec<_>>(), RES)),
            props: pots(&s.props),
            movers,
            doors: s.doors.iter().map(|d| Door { shape: Shape::from_def(&d.shape, &b), mover: d.mover, front: d.front, to: d.to }).collect(),
            bucket: vec![vec![]; (n[0] * n[1]) as usize],
            nb: vec![],
            fixed: s.points.len(),
            land: vec![],
            space: vec![],
            dirs: vec![],
            sq: vec![],
            spots: Spots::new([b.min_x, b.min_y], [b.max_x, b.max_y], &s.points, 0),
            rim: vec![],
            pts,
            frame,
            org,
            n,
            last: if s.outside { [[f32::MIN; 2], [f32::MAX; 2]] } else { [[b.min_x + 0.4, b.min_y + 0.4], [b.max_x - 0.4, b.max_y - 0.4]] },
        };
        if w.doors.iter().any(|d| d.to >= w.doors.len() || d.mover >= w.movers.len() as i32) || w.pts.len() >= NONE as usize {
            return Err("AllenAhead: a door leads nowhere".into());
        }
        for i in 0..n[0] {
            for j in 0..n[1] {
                let c = [org[0] + i as f32 + 0.5, org[1] + j as f32 + 0.5];
                w.tile_at[(i * n[1] + j) as usize] = (0..w.tiles.len()).filter(|&t| gap(&w.tiles[t], c) < 1.3).map(|t| t as u16).collect();
            }
        }
        for i in 0..s.points.len() {
            if let Some(q) = w.square(w.pts[i]) {
                w.bucket[q].push(i as u32);
            }
        }
        // the ways between two points of one frame, as far as what never moves there allows
        for i in 0..w.pts.len() {
            let (a, f) = (w.pts[i], w.frame[i] as usize);
            let others: Vec<u32> = if f == 0 { w.around(a, 2).collect() } else { w.movers[f - 1].at.clone().map(|j| j as u32).collect() };
            let mut l = vec![];
            for j in others.into_iter().filter(|&j| j as usize != i) {
                let b = w.pts[j as usize];
                let d = dist(a, b);
                if d > 2.3 {
                    continue;
                }
                let n = (d / 0.2).ceil() as usize;
                if (1..n).all(|t| {
                    let q = mix(a, b, t as f32 / n as f32);
                    if f == 0 { w.walls.at(q) >= BODY - 0.03 && (!w.tiles.is_empty() || w.floor.at(q) <= EDGE) } else { let m = &w.movers[f - 1]; m.wall.as_ref().map_or(FAR, |x| x.at(q)) >= BODY - 0.03 && m.floor.as_ref().map_or(FAR, |x| x.at(q)) <= EDGE }
                }) {
                    let n = (d / 0.3).ceil().max(1.0) as usize;
                    let flat = f == 0 && (1..n).all(|t| { let q = mix(a, b, t as f32 / n as f32); w.floor.at(q) <= EDGE && w.fixed_room(q) >= -0.03 });
                    l.push((j, layers(d) as u8, flat));
                }
            }
            w.nb.push(l);
            w.land.push(if f == 0 { w.floor.at(a) <= 0.1 } else { w.movers[f - 1].floor.as_ref().is_some_and(|x| x.at(a) <= 0.1) });
            if f > 0 {
                let d = w.movers[f - 1].floor.as_ref().map_or(0.0, |x| x.at(a));
                w.rim.push(if d > -0.8 { 2 } else if d > -2.2 { 1 } else { 0 });
                w.dirs.push(if d > -2.2 { (0..16).filter(|&t| { let u = dir(t); let x = w.movers[f - 1].floor.as_ref(); (2..10).any(|i| { let q = [a[0] + u[0] * i as f32 * 0.5, a[1] + u[1] * i as f32 * 0.5]; dist(q, w.movers[f - 1].home) > w.movers[f - 1].floor_r || x.map_or(FAR, |x| x.at(q)) > EDGE }) }).fold(0, |m, t| m | 1 << t) } else { 0 });
                continue;
            }
            w.space.push(w.fixed_room(a));
            w.rim.push(w.doors.iter().any(|o| o.mover < 0 && dist(a, o.front) < 2.6) as u8);
            let Some(q) = w.square(a) else { return Err("AllenAhead: a point outside the map".into()) };
            w.sq.push(q as u32);
            w.dirs.push((0..16).filter(|&t| {
                let u = dir(t);
                let at = |r: f32| [a[0] + u[0] * r, a[1] + u[1] * r];
                (2..10).any(|i| w.floor.at(at(i as f32 * 0.5)) > EDGE) && (1..=16).all(|i| w.walls.at(at(i as f32 * 0.4)) - BODY >= 0.0)
            }).fold(0, |m, t| m | 1 << t));
        }
        Ok(w)
    }

    /// The first steps from where he stands
    pub fn start(&self, me: V2, pose: Vec<[f32; 4]>, gone: Vec<bool>, broken: Vec<bool>, k: usize, dash: usize) -> (Rest, u16) {
        let w = self;
        let mut now = Now { w, pose, gone, broken, k, at: vec![], front: vec![], near: vec![] };
        now.look();
        let my = now.lies(me);
        let mut s = Search::new(now, dash);
        // from where he stands, which is not the middle of a cell
        if my == 0 {
            s.step_over(0, me, None, NONE, true);
        } else {
            for j in w.movers[my as usize - 1].at.clone() {
                let d = layers(dist(s.n.home(0, my, me), w.pts[j]));
                if d <= LONG && s.n.line(0, me, s.pos(d, j), d, 0.5) {
                    s.put(d, j, Came { from: NONE, at: 0, how: -1 });
                }
            }
            s.step_over(0, me, Some(my), NONE, true);
        }
        s.through(0, me, NONE);
        if dash == 0 {
            s.jump(0, me, my, NONE, u16::MAX);
        }
        (s.rest(), my)
    }
}

#[pymethods]
impl AllenAhead {
    #[new]
    fn new(spec: &str) -> PyResult<Self> {
        Self::build(spec).map_err(PyValueError::new_err)
    }

    /// pose (layers, movers, 3): x, y, how far it has turned (radians); gone (layers, tiles); dash: the first layer in which he can dash. The look goes on only as far as it is asked
    fn look(slf: Py<Self>, py: Python<'_>, me: (f32, f32), pose: PyReadonlyArray3<f32>, gone: PyReadonlyArray2<bool>, broken: Vec<bool>, dash: usize) -> PyResult<AllenLook> {
        let w = slf.borrow(py);
        let (p, g) = (pose.as_array(), gone.as_array());
        let ends = p.shape()[0];
        if p.shape()[1] != w.movers.len() || p.shape()[2] != 3 || g.shape() != [ends, w.tiles.len()] || ends < 2 || ends > u16::MAX as usize {
            return Err(PyValueError::new_err("AllenAhead.look: the sizes do not fit"));
        }
        let pose: Vec<[f32; 4]> = p.outer_iter().flat_map(|l| l.outer_iter().map(|m| [m[0], m[1], m[2].cos(), m[2].sin()]).collect::<Vec<_>>()).collect();
        let me = [me.0, me.1];
        let (s, my) = w.start(me, pose, g.iter().copied().collect(), broken, ends, dash);
        drop(w);
        Ok(AllenLook { w: slf, s, me, my })
    }
}

/// A search that waits: what a `Search` holds without the map
#[derive(Default)]
pub struct Rest {
    pose: Vec<[f32; 4]>,
    gone: Vec<bool>,
    broken: Vec<bool>,
    at: Vec<V2>,
    front: Vec<V2>,
    near: Vec<u8>,
    came: Vec<Came>,
    dash: usize,
    next: usize,
    stand: Vec<u8>,
    same: Vec<u8>,
    still: Vec<bool>,
    awake: Vec<bool>,
    soft: Vec<u8>,
    tried: Vec<bool>,
    known: Vec<bool>,
    safe: Vec<u16>,
    quick: f32,
    went: Vec<bool>,
    ends: usize,
}

impl<'a> Search<'a> {
    fn rest(self) -> Rest {
        let n = self.n;
        Rest { pose: n.pose, gone: n.gone, broken: n.broken, at: n.at, front: n.front, near: n.near, came: self.came, dash: self.dash, next: self.next, stand: self.stand, same: self.same, still: self.still, awake: self.awake, soft: self.soft, tried: self.tried, known: self.known, safe: self.safe, quick: self.quick, went: self.went, ends: self.ends }
    }
    fn on(w: &'a AllenAhead, r: Rest) -> Search<'a> {
        Search { n: Now { w, pose: r.pose, gone: r.gone, broken: r.broken, k: r.ends, at: r.at, front: r.front, near: r.near }, came: r.came, size: w.pts.len(), ends: r.ends, dash: r.dash, next: r.next, stand: r.stand, same: r.same, still: r.still, awake: r.awake, soft: r.soft, tried: r.tried, known: r.known, safe: r.safe, quick: r.quick, went: r.went }
    }
}

/// One player at one moment: where he can be when
#[pyclass]
pub struct AllenLook {
    w: Py<AllenAhead>,
    s: Rest,
    me: V2,
    my: u16,
}

#[pymethods]
impl AllenLook {
    /// For each goal (x, y): (seconds to get there, or inf; where to go now, x and y; dash there; something to break is in the way). near: there is as near as this
    fn ways(&mut self, py: Python<'_>, goals: Vec<(f32, f32)>, near: f32) -> Vec<(f32, f32, f32, bool, bool)> {
        let w = self.w.borrow(py);
        w.ask(&mut self.s, self.me, self.my, goals, near)
    }
}

impl AllenAhead {
    pub fn ask(&self, r: &mut Rest, me: V2, my: u16, goals: Vec<(f32, f32)>, near: f32) -> Vec<(f32, f32, f32, bool, bool)> {
        let mut s = Search::on(self, std::mem::take(r));
        let out = self.answer(&mut s, me, my, goals, near);
        *r = s.rest();
        out
    }
    fn answer(&self, s: &mut Search, me: V2, my: u16, goals: Vec<(f32, f32)>, near: f32) -> Vec<(f32, f32, f32, bool, bool)> {
        let first = s.n.soft(0, me);
        let aims: Vec<(u16, V2)> = goals.iter().map(|g| { let q = [g.0, g.1]; let f = s.n.lies(q); (f, s.n.home(0, f, q)) }).collect();
        let fixed: Vec<Vec<u32>> = aims.iter().map(|a| {
            let mut l: Vec<u32> = if a.0 > 0 { vec![] } else { self.around(a.1, near.ceil() as i64).filter(|&i| dist(self.pts[i as usize], a.1) < near).collect() };
            l.sort_unstable();
            l
        }).collect();
        let mut got: Vec<Option<(usize, usize, f32)>> = vec![None; goals.len()]; // layer, point, what is left
        for k in 1..s.ends {
            if k >= s.next {
                s.reach(k);
            }
            for x in 0..aims.len() {
                if got[x].is_none() {
                    got[x] = s.there(k, &aims[x], near, &fixed[x]).map(|(i, d)| (k, i, d));
                }
            }
            if got.iter().all(|g| g.is_some()) {
                break;
            }
            if k >= s.next {
                s.expand(k);
            }
        }
        let s = &*s;
        let end = s.ends - 1;
        got.iter().zip(&aims).map(|(g, a)| {
            // no way: as near to it as he can be at the end
            let found = g.is_some();
            let Some((k, i, left)) = g.or_else(|| { let q = s.n.out(end, a.0, a.1); (0..s.size).filter(|&i| s.is(end, i)).map(|i| (end, i, dist(s.pos(end, i), q))).min_by(|x, y| x.2.total_cmp(&y.2)) }) else { return (f32::INFINITY, me[0], me[1], false, false) };
            // back to the start: (layer, point, how he came)
            let mut path = vec![];
            let (mut l, mut p) = (k, i);
            loop {
                let c = s.came[l * s.size + p];
                path.push((l, p, c));
                if c.from == NONE {
                    break;
                }
                (l, p) = (c.at as usize, c.from as usize);
            }
            path.reverse();
            let t = if found { (k as f32 * STEP + left) / 7.5 } else { f32::INFINITY };
            let c = path[0].2;
            let ride = |l: usize| { let a = s.n.out(l, my, s.n.home(0, my, me)); [a[0] - me[0], a[1] - me[1]] };
            let to = |l: usize, q: V2| { let r = ride(l); [q[0] - r[0], q[1] - r[1]] };
            if c.how >= LEAP {
                let u = turned(dir((c.how - LEAP) as usize), s.n.turn(0, my));
                return (t, me[0] + u[0] * LAND[1], me[1] + u[1] * LAND[1], true, first);
            }
            if c.how > 0 {
                let o = &self.doors[c.how as usize - 1];
                let d = layers(dist(me, s.n.out(0, (o.mover + 1) as u16, o.front)));
                let b = to(d, s.n.out(d, (o.mover + 1) as u16, o.front));
                return (t, b[0], b[1], false, first);
            }
            // as far along the way as he can go straight, and not beyond where he waits
            let (mut b, mut end) = (to(path[0].0, s.pos(path[0].0, path[0].1)), path[0].0);
            for x in 1..path.len() {
                let (l, p, c) = path[x];
                if c.how >= LEAP || l > 12 || c.from as usize == p {
                    break;
                }
                let q = if c.how > 0 { let o = &self.doors[c.how as usize - 1]; s.n.out(c.at as usize + 1, (o.mover + 1) as u16, o.front) } else { s.pos(l, p) };
                let l = if c.how > 0 { c.at as usize + layers(dist(s.pos(c.at as usize, c.from as usize), q)) } else { l };
                let e = to(l, q);
                if dist(me, e) > 3.0 || !(c.how > 0 && self.walls.at(mix(me, q, 0.5)) > BODY || s.n.line(0, me, q, l, 0.2)) || dist(me, b) > 0.7 && !s.n.dry(me, q, l) {
                    break;
                }
                (b, end) = (e, l);
                if c.how > 0 {
                    break;
                }
            }
            if found && path.len() == 1 && left > 0.05 && k <= 4 {
                // he is as good as there: straight on
                let e = to(end, s.n.out(end, a.0, a.1));
                if s.n.line(0, me, s.n.out(end, a.0, a.1), end, 0.2) {
                    b = e;
                }
            }
            let soft = (1..=4).any(|i| s.n.soft(0, { let d = dist(me, b).max(1e-3); mix(me, b, (i as f32 * 0.35).min(d) / d) }));
            (t, b[0], b[1], false, soft)
        }).collect()
    }
}
