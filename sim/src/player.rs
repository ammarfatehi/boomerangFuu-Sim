use crate::geom::circle_cast_obstacles;
use crate::map::ArenaMap;
use crate::math::Vec2;

pub const WALK_SPEED: f32 = 200.0; // Actor.walkSpeed
pub const DRAG: f32 = 11.0; // Actor.drag (dry floor)
pub const SPEED_LIMIT: f32 = 40.0; // Actor.speedLimit

#[derive(Debug, Clone, Copy)]
pub struct PlayerBody {
    pub pos: Vec2,
    pub vel: Vec2,
    pub radius: f32,
}

/// Actor.CollideWithObstacles: cast, project out normal component, recurse once.
fn collide(map: &ArenaMap, pos: Vec2, r: f32, mv: Vec2, depth: u32, dt: f32, vel: &mut Vec2) -> Vec2 {
    let depth = depth + 1;
    let len = mv.mag();
    if len <= 0.0 {
        return mv;
    }
    match circle_cast_obstacles(map, pos, r, mv, len * dt) {
        Some(h) => {
            let out = if depth < 2 {
                let slid = mv - h.normal * mv.dot(h.normal) - mv.normalized() * 0.01;
                collide(map, pos, r, slid, depth, dt, vel)
            } else {
                Vec2::ZERO
            };
            *vel = out;
            out
        }
        None => mv,
    }
}

impl PlayerBody {
    /// One FixedUpdate of walking (no dash/lunge/pushback/hazards).
    pub fn step_walk(&mut self, map: &ArenaMap, input: Vec2, dt: f32) {
        self.vel += input * WALK_SPEED * dt;
        if self.vel.mag() > 0.0 {
            self.vel *= (1.0 - DRAG * dt).clamp(0.0, 1.0);
        } else {
            self.vel = Vec2::ZERO;
        }
        self.vel = self.vel.clamp_magnitude(SPEED_LIMIT);
        let mut vel = self.vel;
        let mv = collide(map, self.pos, self.radius, self.vel, 0, dt, &mut vel);
        self.vel = vel;
        self.pos += mv * dt;
    }
}
