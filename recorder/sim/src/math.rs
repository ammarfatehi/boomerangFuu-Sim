use serde::{Deserialize, Serialize};
use std::f32::consts::PI;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

pub const FIXED_DT: f32 = 0.016666; // exact TimeManager.asset Fixed Timestep (0.0166660007s)
pub const RAD2DEG: f32 = 180.0 / PI;
pub const DEG2RAD: f32 = PI / 180.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Vec2 = Vec2 { x: 0.0, y: 0.0 };
    pub const UP: Vec2 = Vec2 { x: 0.0, y: 1.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn from_arr(a: [f32; 2]) -> Self {
        Self { x: a[0], y: a[1] }
    }

    #[inline]
    pub fn to_arr(self) -> [f32; 2] {
        [self.x, self.y]
    }

    #[inline]
    pub fn sqr_mag(self) -> f32 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn mag(self) -> f32 {
        self.sqr_mag().sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let m = self.mag();
        if m > 1e-6 {
            Self { x: self.x / m, y: self.y / m }
        } else {
            Self::ZERO
        }
    }

    #[inline]
    pub fn clamp_magnitude(self, max_len: f32) -> Self {
        let sq = self.sqr_mag();
        if sq > max_len * max_len {
            let m = sq.sqrt();
            Self {
                x: self.x / m * max_len,
                y: self.y / m * max_len,
            }
        } else {
            self
        }
    }

    #[inline]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y
    }

    #[inline]
    pub fn cross(self, o: Self) -> f32 {
        self.x * o.y - self.y * o.x
    }

    #[inline]
    pub fn perp(self) -> Self {
        Self { x: -self.y, y: self.x }
    }

    #[inline]
    pub fn reflect(self, normal: Self) -> Self {
        self - normal * (2.0 * self.dot(normal))
    }

    #[inline]
    pub fn lerp(self, b: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        Self {
            x: self.x + (b.x - self.x) * t,
            y: self.y + (b.y - self.y) * t,
        }
    }

    #[inline]
    pub fn rotate_deg(self, deg: f32) -> Self {
        let r = deg * DEG2RAD;
        let (s, c) = r.sin_cos();
        Self {
            x: self.x * c - self.y * s,
            y: self.x * s + self.y * c,
        }
    }

    /// Unity Vector2.Angle in degrees [0, 180].
    #[inline]
    pub fn angle_deg(self, o: Self) -> f32 {
        let denom = (self.sqr_mag() * o.sqr_mag()).sqrt();
        if denom < 1e-12 {
            return 0.0;
        }
        let cos = (self.dot(o) / denom).clamp(-1.0, 1.0);
        cos.acos() * RAD2DEG
    }

    /// Unity transform.up for a 2D rotation around Z (degrees).
    /// When rot_z = 0, up = (0, 1); rot_z = 90, up = (-1, 0).
    #[inline]
    pub fn up_from_rot_z(rot_z_deg: f32) -> Self {
        let r = rot_z_deg * DEG2RAD;
        Self { x: -r.sin(), y: r.cos() }
    }

    /// Matches Actor.RotateSmoothlyTo: Atan2(y, x) * RAD2DEG - 90
    #[inline]
    pub fn rot_z_from_dir(self) -> f32 {
        self.y.atan2(self.x) * RAD2DEG - 90.0
    }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline]
    fn add(self, r: Self) -> Self { Self::new(self.x + r.x, self.y + r.y) }
}
impl AddAssign for Vec2 {
    #[inline]
    fn add_assign(&mut self, r: Self) { self.x += r.x; self.y += r.y; }
}
impl Sub for Vec2 {
    type Output = Self;
    #[inline]
    fn sub(self, r: Self) -> Self { Self::new(self.x - r.x, self.y - r.y) }
}
impl SubAssign for Vec2 {
    #[inline]
    fn sub_assign(&mut self, r: Self) { self.x -= r.x; self.y -= r.y; }
}
impl Mul<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f32) -> Self { Self::new(self.x * s, self.y * s) }
}
impl MulAssign<f32> for Vec2 {
    #[inline]
    fn mul_assign(&mut self, s: f32) { self.x *= s; self.y *= s; }
}
impl Div<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn div(self, s: f32) -> Self { Self::new(self.x / s, self.y / s) }
}
impl Neg for Vec2 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self { Self::new(-self.x, -self.y) }
}

/// Shortest angular slerp around Z axis in degrees (matches Quaternion.Slerp for 2D Z-rotations).
#[inline]
pub fn slerp_angle_deg(cur_deg: f32, target_deg: f32, t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    let mut diff = (target_deg - cur_deg) % 360.0;
    if diff > 180.0 { diff -= 360.0; }
    if diff < -180.0 { diff += 360.0; }
    (cur_deg + diff * t).rem_euclid(360.0)
}

#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

/// VectorExt.AddForce(..., ForceMode2D.Force, mass)
#[inline]
pub fn add_force(amount: Vec2, mass: f32, dt: f32) -> Vec2 {
    amount * (1.0 / mass) * dt
}

/// VectorExt.AddForce(..., ForceMode2D.Impulse, mass)
#[inline]
pub fn add_impulse(amount: Vec2, mass: f32) -> Vec2 {
    amount * (1.0 / mass)
}

pub mod easing {
    use std::f32::consts::FRAC_PI_2;

    #[inline]
    pub fn ease_in(t: f32) -> f32 {
        1.0 - (FRAC_PI_2 * t).cos()
    }

    #[inline]
    pub fn ease_out(t: f32) -> f32 {
        (FRAC_PI_2 * t).sin()
    }

    #[inline]
    pub fn cubic_in(t: f32) -> f32 {
        t * t * t
    }

    #[inline]
    pub fn cubic_out(mut t: f32) -> f32 {
        t -= 1.0;
        1.0 + t * t * t
    }

    #[inline]
    pub fn quart_out(mut t: f32) -> f32 {
        t -= 1.0;
        1.0 - t * t * t * t
    }
}
