use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::state::{ACTION_DIM, OBS_DIM};

pub const BOT_NONE: i32 = 0;
pub const BOT_RANDOM: i32 = 1;
pub const BOT_CHASER: i32 = 2;
pub const BOT_SPAMMER: i32 = 3;

const RAY_COS: [f32; 16] = [
    1.0,
    0.92387953,
    0.70710678,
    0.38268343,
    0.0,
    -0.38268343,
    -0.70710678,
    -0.92387953,
    -1.0,
    -0.92387953,
    -0.70710678,
    -0.38268343,
    0.0,
    0.38268343,
    0.70710678,
    0.92387953,
];

const RAY_SIN: [f32; 16] = [
    0.0,
    0.38268343,
    0.70710678,
    0.92387953,
    1.0,
    0.92387953,
    0.70710678,
    0.38268343,
    0.0,
    -0.38268343,
    -0.70710678,
    -0.92387953,
    -1.0,
    -0.92387953,
    -0.70710678,
    -0.38268343,
];

#[inline]
fn hazard_and_wall_avoidance(obs: &[f32]) -> (f32, f32) {
    let mut rep_x = 0.0f32;
    let mut rep_y = 0.0f32;
    for k in 0..16 {
        let off = 146 + k * 2;
        let wd = obs[off];
        let hd = obs[off + 1];
        if hd < 0.14 {
            let strength = (0.14 - hd) / 0.14 * 2.2;
            rep_x -= RAY_COS[k] * strength;
            rep_y -= RAY_SIN[k] * strength;
        }
        if wd < 0.07 {
            let strength = (0.07 - wd) / 0.07 * 1.1;
            rep_x -= RAY_COS[k] * strength;
            rep_y -= RAY_SIN[k] * strength;
        }
    }

    let zone_norm = obs[178];
    if zone_norm < 0.85 {
        let sx = obs[0];
        let sy = obs[1];
        let dist_center = (sx * sx + sy * sy).sqrt();
        if dist_center > zone_norm * 0.65 {
            rep_x -= sx * 1.8;
            rep_y -= sy * 1.8;
        }
    }
    (rep_x, rep_y)
}

#[inline]
fn nearest_alive_enemy(obs: &[f32]) -> Option<(f32, f32, f32)> {
    for slot in 0..5 {
        let off = 15 + slot * 7;
        if obs[off + 4] > 0.5 {
            let dx = obs[off];
            let dy = obs[off + 1];
            return Some((dx, dy, (dx * dx + dy * dy).sqrt()));
        }
    }
    None
}

#[inline]
fn incoming_enemy_boomerang(obs: &[f32]) -> Option<(f32, f32, f32)> {
    let mut best: Option<(f32, f32, f32)> = None;
    for slot in 0..12 {
        let off = 50 + slot * 7;
        let dx = obs[off];
        let dy = obs[off + 1];
        let vx = obs[off + 2];
        let vy = obs[off + 3];
        let is_mine = obs[off + 4] > 0.5;
        let spd = (vx * vx + vy * vy).sqrt();
        if is_mine || spd < 0.12 {
            continue;
        }
        let dist = (dx * dx + dy * dy).sqrt();
        if dist > 0.22 || dist < 1e-5 {
            continue;
        }
        let approaching = (dx * vx + dy * vy) / (dist * spd);
        if approaching < -0.45 && best.map_or(true, |b| dist < b.2) {
            best = Some((dx, dy, dist));
        }
    }
    best
}

#[inline]
fn nearest_powerup(obs: &[f32]) -> Option<(f32, f32, f32)> {
    if obs[136] <= 0.0 {
        return None;
    }
    let dx = obs[134];
    let dy = obs[135];
    Some((dx, dy, (dx * dx + dy * dy).sqrt()))
}

#[derive(Clone)]
pub struct RustBotState {
    rng: ChaCha8Rng,
    dir_x: f32,
    dir_y: f32,
    move_timer: i32,
    throw_timer: i32,
    charge_ticks: i32,
    target_charge: i32,
    recall_cd: i32,
    strafe_sign: f32,
    strafe_timer: i32,
}

impl RustBotState {
    pub fn new(seed: u64) -> Self {
        let mut s = Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
            dir_x: 1.0,
            dir_y: 0.0,
            move_timer: 0,
            throw_timer: 0,
            charge_ticks: 0,
            target_charge: 8,
            recall_cd: 0,
            strafe_sign: 1.0,
            strafe_timer: 40,
        };
        s.reset(seed);
        s
    }

    pub fn reset(&mut self, seed: u64) {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
        self.dir_x = 1.0;
        self.dir_y = 0.0;
        self.move_timer = 0;
        self.throw_timer = 0;
        self.charge_ticks = 0;
        self.target_charge = self.rng.gen_range(4..14);
        self.recall_cd = 0;
        self.strafe_sign = if self.rng.gen::<f32>() < 0.5 { 1.0 } else { -1.0 };
        self.strafe_timer = 40;
    }

    #[inline]
    pub fn act(
        &mut self,
        bot_type: i32,
        obs: &[f32],
        merged_dash_slash: bool,
    ) -> [f32; ACTION_DIM] {
        debug_assert!(obs.len() >= OBS_DIM);
        match bot_type {
            BOT_RANDOM => self.act_random(obs),
            BOT_CHASER => self.act_chaser(obs, merged_dash_slash),
            BOT_SPAMMER => self.act_spammer(obs, merged_dash_slash),
            _ => [0.0; ACTION_DIM],
        }
    }

    fn act_random(&mut self, obs: &[f32]) -> [f32; ACTION_DIM] {
        self.move_timer -= 1;
        if self.move_timer <= 0 {
            let angle = self.rng.gen_range(-std::f32::consts::PI..std::f32::consts::PI);
            self.dir_x = angle.cos();
            self.dir_y = angle.sin();
            self.move_timer = self.rng.gen_range(18..45);
        }

        let (rep_x, rep_y) = hazard_and_wall_avoidance(obs);
        let mut mx = self.dir_x + rep_x;
        let mut my = self.dir_y + rep_y;
        let norm = (mx * mx + my * my).sqrt();
        if norm > 1.0 {
            mx /= norm;
            my /= norm;
        }

        let has_boom = obs[6] > 0.5;
        let mut throw_hold = 0.0f32;
        if self.throw_timer > 0 {
            self.throw_timer -= 1;
            throw_hold = 1.0;
        } else if has_boom && self.rng.gen::<f32>() < 0.03 {
            self.throw_timer = self.rng.gen_range(2..14);
            throw_hold = 1.0;
        } else if !has_boom && self.rng.gen::<f32>() < 0.08 {
            self.throw_timer = self.rng.gen_range(10..28);
            throw_hold = 1.0;
        }

        let dash = if obs[7] <= 0.01 && self.rng.gen::<f32>() < 0.03 {
            1.0
        } else {
            0.0
        };
        let slash = if obs[8] <= 0.01 && self.rng.gen::<f32>() < 0.03 {
            1.0
        } else {
            0.0
        };
        [mx, my, throw_hold, dash, slash]
    }

    fn act_chaser(&mut self, obs: &[f32], merged_dash_slash: bool) -> [f32; ACTION_DIM] {
        if self.recall_cd > 0 {
            self.recall_cd -= 1;
        }
        let has_boom = obs[6] > 0.5;
        let dash_ready = obs[7] <= 0.01;
        let slash_ready = obs[8] <= 0.01;

        let mut mx = 0.0f32;
        let mut my = 0.0f32;
        let mut throw_hold = 0.0f32;
        let mut dash = 0.0f32;
        let mut slash = 0.0f32;

        if let Some((tdx, tdy, tdist)) = incoming_enemy_boomerang(obs) {
            if has_boom && tdist < 0.13 && ((!merged_dash_slash && slash_ready) || (merged_dash_slash && dash_ready)) {
                mx = tdx;
                my = tdy;
                if merged_dash_slash {
                    dash = 1.0;
                } else {
                    slash = 1.0;
                }
            } else if tdist < 0.16 && dash_ready {
                mx = -tdy * self.strafe_sign;
                my = tdx * self.strafe_sign;
                dash = 1.0;
            }
        }

        let enemy = nearest_alive_enemy(obs);
        let book = nearest_powerup(obs);
        let num_pu = obs[10] + obs[11] + obs[12] + obs[13] + obs[14];
        if let Some((bx, by, bdist)) = book {
            if num_pu < 3.0 && bdist < 0.22 && enemy.map_or(true, |e| bdist < e.2 * 0.7) {
                mx += bx * 3.0;
                my += by * 3.0;
            } else if let Some((edx, edy, edist)) = enemy {
                self.chaser_engage(
                    obs,
                    edx,
                    edy,
                    edist,
                    has_boom,
                    dash_ready,
                    slash_ready,
                    merged_dash_slash,
                    &mut mx,
                    &mut my,
                    &mut throw_hold,
                    &mut dash,
                    &mut slash,
                );
            }
        } else if let Some((edx, edy, edist)) = enemy {
            self.chaser_engage(
                obs,
                edx,
                edy,
                edist,
                has_boom,
                dash_ready,
                slash_ready,
                merged_dash_slash,
                &mut mx,
                &mut my,
                &mut throw_hold,
                &mut dash,
                &mut slash,
            );
        }

        let (rep_x, rep_y) = hazard_and_wall_avoidance(obs);
        mx += rep_x;
        my += rep_y;
        let norm = (mx * mx + my * my).sqrt();
        if norm > 1.0 {
            mx /= norm;
            my /= norm;
        }
        [mx, my, throw_hold, dash, slash]
    }

    #[allow(clippy::too_many_arguments)]
    fn chaser_engage(
        &mut self,
        obs: &[f32],
        edx: f32,
        edy: f32,
        edist: f32,
        has_boom: bool,
        dash_ready: bool,
        slash_ready: bool,
        merged_dash_slash: bool,
        mx: &mut f32,
        my: &mut f32,
        throw_hold: &mut f32,
        dash: &mut f32,
        slash: &mut f32,
    ) {
        let (ux, uy) = if edist > 1e-5 {
            (edx / edist, edy / edist)
        } else {
            (1.0, 0.0)
        };
        *mx += ux * 1.15 - uy * 0.2 * self.strafe_sign;
        *my += uy * 1.15 + ux * 0.2 * self.strafe_sign;

        if has_boom && edist < 0.135 && ((!merged_dash_slash && slash_ready) || (merged_dash_slash && dash_ready)) {
            *mx = ux;
            *my = uy;
            if merged_dash_slash {
                *dash = 1.0;
            } else {
                *slash = 1.0;
            }
        } else if edist < 0.28 && edist > 0.14 && dash_ready && self.rng.gen::<f32>() < 0.08 {
            *dash = 1.0;
        }

        let facing_dot = obs[4] * ux + obs[5] * uy;
        if has_boom && edist > 0.14 && edist < 0.42 && facing_dot > 0.78 && *dash < 0.5 && *slash < 0.5 {
            if self.charge_ticks < 6 {
                self.charge_ticks += 1;
                *throw_hold = 1.0;
            } else {
                self.charge_ticks = 0;
                *throw_hold = 0.0;
                self.recall_cd = 45;
            }
        } else if self.charge_ticks > 0 {
            self.charge_ticks = 0;
            *throw_hold = 0.0;
        } else if !has_boom && self.recall_cd <= 0 {
            *throw_hold = 1.0;
            if self.rng.gen::<f32>() < 0.05 {
                self.recall_cd = 35;
            }
        }
    }

    fn act_spammer(&mut self, obs: &[f32], merged_dash_slash: bool) -> [f32; ACTION_DIM] {
        self.strafe_timer -= 1;
        if self.strafe_timer <= 0 {
            self.strafe_sign = -self.strafe_sign;
            self.strafe_timer = self.rng.gen_range(30..75);
        }
        if self.recall_cd > 0 {
            self.recall_cd -= 1;
        }

        let has_boom = obs[6] > 0.5;
        let dash_ready = obs[7] <= 0.01;
        let slash_ready = obs[8] <= 0.01;

        let mut mx = 0.0f32;
        let mut my = 0.0f32;
        let mut throw_hold = 0.0f32;
        let mut dash = 0.0f32;
        let mut slash = 0.0f32;

        if let Some((tdx, tdy, tdist)) = incoming_enemy_boomerang(obs) {
            if has_boom && tdist < 0.13 && ((!merged_dash_slash && slash_ready) || (merged_dash_slash && dash_ready)) {
                mx = tdx;
                my = tdy;
                if merged_dash_slash {
                    dash = 1.0;
                } else {
                    slash = 1.0;
                }
            }
        }

        let enemy = nearest_alive_enemy(obs);
        let book = nearest_powerup(obs);
        let num_pu = obs[10] + obs[11] + obs[12] + obs[13] + obs[14];

        if let Some((edx, edy, edist)) = enemy {
            let (ux, uy) = if edist > 1e-5 {
                (edx / edist, edy / edist)
            } else {
                (1.0, 0.0)
            };
            let facing_dot = obs[4] * ux + obs[5] * uy;

            if has_boom && edist < 0.12 && ((!merged_dash_slash && slash_ready) || (merged_dash_slash && dash_ready)) {
                mx = ux;
                my = uy;
                if merged_dash_slash {
                    dash = 1.0;
                } else {
                    slash = 1.0;
                }
            } else if has_boom {
                if self.charge_ticks > 0 {
                    mx = ux * 0.65;
                    my = uy * 0.65;
                    self.charge_ticks += 1;
                    if self.charge_ticks >= self.target_charge && facing_dot > 0.80 {
                        throw_hold = 0.0;
                        self.charge_ticks = 0;
                        self.target_charge = self.rng.gen_range(3..13);
                        self.recall_cd = self.rng.gen_range(22..40);
                    } else {
                        throw_hold = 1.0;
                    }
                } else if let Some((bx, by, bdist)) = book {
                    if num_pu < 3.0 && bdist < 0.25 && edist > 0.20 {
                        mx = bx * 3.0;
                        my = by * 3.0;
                    } else {
                        self.spammer_position(ux, uy, edist, facing_dot, dash_ready, &mut mx, &mut my, &mut throw_hold, &mut dash);
                    }
                } else {
                    self.spammer_position(ux, uy, edist, facing_dot, dash_ready, &mut mx, &mut my, &mut throw_hold, &mut dash);
                }
            } else {
                self.charge_ticks = 0;
                if let Some((bx, by, bdist)) = book {
                    if num_pu < 3.0 && bdist < 0.28 {
                        mx = bx * 3.0;
                        my = by * 3.0;
                    } else {
                        let radial = if edist > 0.35 { 0.3 } else { -0.4 };
                        mx = -uy * self.strafe_sign * 0.9 + ux * radial;
                        my = ux * self.strafe_sign * 0.9 + uy * radial;
                    }
                } else {
                    let radial = if edist > 0.35 { 0.3 } else { -0.4 };
                    mx = -uy * self.strafe_sign * 0.9 + ux * radial;
                    my = ux * self.strafe_sign * 0.9 + uy * radial;
                }
                if self.recall_cd <= 0 {
                    throw_hold = 1.0;
                    if self.rng.gen::<f32>() < 0.06 {
                        self.recall_cd = 30;
                    }
                }
            }
        }

        let (rep_x, rep_y) = hazard_and_wall_avoidance(obs);
        mx += rep_x;
        my += rep_y;
        let norm = (mx * mx + my * my).sqrt();
        if norm > 1.0 {
            mx /= norm;
            my /= norm;
        }
        [mx, my, throw_hold, dash, slash]
    }

    #[allow(clippy::too_many_arguments)]
    fn spammer_position(
        &mut self,
        ux: f32,
        uy: f32,
        edist: f32,
        facing_dot: f32,
        dash_ready: bool,
        mx: &mut f32,
        my: &mut f32,
        throw_hold: &mut f32,
        dash: &mut f32,
    ) {
        if edist < 0.18 {
            *mx = -ux * 0.8 - uy * 0.6 * self.strafe_sign;
            *my = -uy * 0.8 + ux * 0.6 * self.strafe_sign;
            if dash_ready && edist < 0.13 {
                *dash = 1.0;
            }
        } else if edist > 0.42 {
            *mx = ux * 0.9 - uy * 0.4 * self.strafe_sign;
            *my = uy * 0.9 + ux * 0.4 * self.strafe_sign;
        } else {
            *mx = ux * 0.9 - uy * 0.25 * self.strafe_sign;
            *my = uy * 0.9 + ux * 0.25 * self.strafe_sign;
            if facing_dot > 0.72 {
                self.charge_ticks = 1;
                *throw_hold = 1.0;
            }
        }
    }
}
