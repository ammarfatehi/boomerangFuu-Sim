use crate::math::{Vec2, DEG2RAD};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
struct RawMap {
    scene: String,
    fixed_dt: f32,
    allow_oob: bool,
    destroy_discs_oob: bool,
    player_starting_discs: i32,
    bounds: Option<RawBox>,
    player_spawns: Vec<RawSpawn>,
    obstacles: Vec<RawCollider>,
    #[serde(default)]
    floors: Vec<RawCollider>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawBox {
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    rot_z: f32,
}

#[derive(Debug, Clone, Deserialize)]
struct RawSpawn {
    x: f32,
    y: f32,
    rot_z: f32,
}

#[derive(Debug, Clone, Deserialize)]
struct RawCollider {
    shape: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    tag: String,
    #[serde(default)]
    is_trigger: bool,
    #[serde(default)]
    is_moving: bool,
    #[serde(default)]
    is_interactive: bool,
    #[serde(default)]
    cx: f32,
    #[serde(default)]
    cy: f32,
    #[serde(default)]
    w: f32,
    #[serde(default)]
    h: f32,
    #[serde(default)]
    rot_z: f32,
    #[serde(default)]
    r: f32,
    #[serde(default)]
    paths: Vec<Vec<[f32; 2]>>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Aabb {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
}

impl Aabb {
    #[inline]
    pub fn expanded(self, r: f32) -> Self {
        Self {
            min_x: self.min_x - r,
            min_y: self.min_y - r,
            max_x: self.max_x + r,
            max_y: self.max_y + r,
        }
    }

    #[inline]
    pub fn overlaps_segment(self, a: Vec2, b: Vec2, pad: f32) -> bool {
        let min_x = a.x.min(b.x) - pad;
        let max_x = a.x.max(b.x) + pad;
        let min_y = a.y.min(b.y) - pad;
        let max_y = a.y.max(b.y) + pad;
        !(max_x < self.min_x || min_x > self.max_x || max_y < self.min_y || min_y > self.max_y)
    }

    #[inline]
    pub fn contains_point_pad(self, p: Vec2, pad: f32) -> bool {
        p.x >= self.min_x - pad
            && p.x <= self.max_x + pad
            && p.y >= self.min_y - pad
            && p.y <= self.max_y + pad
    }
}

#[derive(Debug, Clone)]
pub enum Shape {
    Box {
        center: Vec2,
        half_w: f32,
        half_h: f32,
        cos: f32,
        sin: f32,
        /// 4 world-space vertices (CCW)
        verts: [Vec2; 4],
    },
    Circle {
        center: Vec2,
        radius: f32,
    },
    Polygon {
        /// Closed loops of world-space vertices
        loops: Vec<Vec<Vec2>>,
    },
}

#[derive(Debug, Clone)]
pub struct Obstacle {
    pub name: String,
    pub is_interactive: bool,
    pub is_moving: bool,
    pub shape: Shape,
    pub aabb: Aabb,
}

#[derive(Debug, Clone, Copy)]
pub struct SpawnPoint {
    pub pos: Vec2,
    pub rot_z: f32,
}

#[derive(Debug, Clone)]
pub struct MapBounds {
    pub center: Vec2,
    pub half_w: f32,
    pub half_h: f32,
}

impl MapBounds {
    #[inline]
    pub fn contains(&self, p: Vec2) -> bool {
        (p.x - self.center.x).abs() < self.half_w && (p.y - self.center.y).abs() < self.half_h
    }
}

#[derive(Debug, Clone)]
pub struct ArenaMap {
    pub scene: String,
    pub fixed_dt: f32,
    pub allow_oob: bool,
    pub destroy_discs_oob: bool,
    pub player_starting_discs: i32,
    pub bounds: MapBounds,
    pub player_spawns: Vec<SpawnPoint>,
    pub obstacles: Vec<Obstacle>,
}

impl ArenaMap {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let txt = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("read map {}: {e}", path.as_ref().display()))?;
        Self::from_json_str(&txt)
    }

    pub fn from_json_str(txt: &str) -> Result<Self, String> {
        let raw: RawMap = serde_json::from_str(txt).map_err(|e| format!("parse map json: {e}"))?;
        let bounds = if let Some(b) = raw.bounds {
            MapBounds {
                center: Vec2::new(b.cx, b.cy),
                half_w: b.w * 0.5,
                half_h: b.h * 0.5,
            }
        } else {
            MapBounds {
                center: Vec2::ZERO,
                half_w: 30.0,
                half_h: 30.0,
            }
        };

        let player_spawns = raw
            .player_spawns
            .into_iter()
            .map(|s| SpawnPoint {
                pos: Vec2::new(s.x, s.y),
                rot_z: s.rot_z,
            })
            .collect();

        let mut obstacles = Vec::new();
        for c in raw.obstacles {
            if c.is_trigger {
                continue;
            }
            if let Some(obs) = build_obstacle(c) {
                obstacles.push(obs);
            }
        }

        let _ = raw.floors;

        Ok(Self {
            scene: raw.scene,
            fixed_dt: if raw.fixed_dt > 0.0 { raw.fixed_dt } else { 1.0 / 60.0 },
            allow_oob: raw.allow_oob,
            destroy_discs_oob: raw.destroy_discs_oob,
            player_starting_discs: raw.player_starting_discs.max(1),
            bounds,
            player_spawns,
            obstacles,
        })
    }

    pub fn empty_box(half_size: f32) -> Self {
        let wall_t = 2.0;
        let mut obs = Vec::new();
        let walls = [
            (0.0, half_size + wall_t * 0.5, half_size * 2.0 + wall_t * 2.0, wall_t),
            (0.0, -(half_size + wall_t * 0.5), half_size * 2.0 + wall_t * 2.0, wall_t),
            (half_size + wall_t * 0.5, 0.0, wall_t, half_size * 2.0 + wall_t * 2.0),
            (-(half_size + wall_t * 0.5), 0.0, wall_t, half_size * 2.0 + wall_t * 2.0),
        ];
        for (i, (cx, cy, w, h)) in walls.into_iter().enumerate() {
            let raw = RawCollider {
                shape: "box".to_string(),
                name: format!("wall_{i}"),
                tag: "Untagged".to_string(),
                is_trigger: false,
                is_moving: false,
                is_interactive: false,
                cx, cy, w, h, rot_z: 0.0, r: 0.0, paths: vec![],
            };
            if let Some(o) = build_obstacle(raw) {
                obs.push(o);
            }
        }
        Self {
            scene: "EmptyBox".to_string(),
            fixed_dt: 1.0 / 60.0,
            allow_oob: false,
            destroy_discs_oob: false,
            player_starting_discs: 1,
            bounds: MapBounds {
                center: Vec2::ZERO,
                half_w: half_size,
                half_h: half_size,
            },
            player_spawns: vec![
                SpawnPoint { pos: Vec2::new(-8.0, -8.0), rot_z: 0.0 },
                SpawnPoint { pos: Vec2::new(8.0, 8.0), rot_z: 180.0 },
                SpawnPoint { pos: Vec2::new(-8.0, 8.0), rot_z: 270.0 },
                SpawnPoint { pos: Vec2::new(8.0, -8.0), rot_z: 90.0 },
                SpawnPoint { pos: Vec2::new(0.0, 10.0), rot_z: 180.0 },
                SpawnPoint { pos: Vec2::new(0.0, -10.0), rot_z: 0.0 },
            ],
            obstacles: obs,
        }
    }
}

fn build_obstacle(c: RawCollider) -> Option<Obstacle> {
    match c.shape.as_str() {
        "box" => {
            let hw = c.w * 0.5;
            let hh = c.h * 0.5;
            let rad = c.rot_z * DEG2RAD;
            let (sin, cos) = rad.sin_cos();
            let center = Vec2::new(c.cx, c.cy);
            let local = [
                Vec2::new(-hw, -hh),
                Vec2::new(hw, -hh),
                Vec2::new(hw, hh),
                Vec2::new(-hw, hh),
            ];
            let mut verts = [Vec2::ZERO; 4];
            let (mut min_x, mut min_y, mut max_x, mut max_y) =
                (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for (i, lp) in local.iter().enumerate() {
                let wp = Vec2::new(
                    center.x + lp.x * cos - lp.y * sin,
                    center.y + lp.x * sin + lp.y * cos,
                );
                verts[i] = wp;
                min_x = min_x.min(wp.x);
                min_y = min_y.min(wp.y);
                max_x = max_x.max(wp.x);
                max_y = max_y.max(wp.y);
            }
            Some(Obstacle {
                name: c.name,
                is_interactive: c.is_interactive,
                is_moving: c.is_moving,
                shape: Shape::Box { center, half_w: hw, half_h: hh, cos, sin, verts },
                aabb: Aabb { min_x, min_y, max_x, max_y },
            })
        }
        "circle" => {
            let center = Vec2::new(c.cx, c.cy);
            let r = c.r.max(0.001);
            Some(Obstacle {
                name: c.name,
                is_interactive: c.is_interactive,
                is_moving: c.is_moving,
                shape: Shape::Circle { center, radius: r },
                aabb: Aabb {
                    min_x: center.x - r,
                    min_y: center.y - r,
                    max_x: center.x + r,
                    max_y: center.y + r,
                },
            })
        }
        "polygon" => {
            let mut loops = Vec::new();
            let (mut min_x, mut min_y, mut max_x, mut max_y) =
                (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for path in c.paths {
                if path.len() < 3 {
                    continue;
                }
                let mut pts = Vec::with_capacity(path.len());
                for p in path {
                    let v = Vec2::new(p[0], p[1]);
                    min_x = min_x.min(v.x);
                    min_y = min_y.min(v.y);
                    max_x = max_x.max(v.x);
                    max_y = max_y.max(v.y);
                    pts.push(v);
                }
                loops.push(pts);
            }
            if loops.is_empty() {
                return None;
            }
            Some(Obstacle {
                name: c.name,
                is_interactive: c.is_interactive,
                is_moving: c.is_moving,
                shape: Shape::Polygon { loops },
                aabb: Aabb { min_x, min_y, max_x, max_y },
            })
        }
        _ => None,
    }
}
