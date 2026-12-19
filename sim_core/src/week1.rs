//! Week 1 duel state. The queue runs after bot selection and before physics.
use crate::state::{Boomerang, BoomerangState, SimWorld, ACTION_DIM, MAX_BOOMERANGS, NUM_PLAYERS};

pub const OBS_DIM_V3: usize = 167;
pub const DELAY: usize = 3;
type Actions = [[f32; ACTION_DIM]; NUM_PLAYERS];

#[derive(Default)]
pub struct Duel {
    pending: [Actions; DELAY],
    held: [[bool; 2]; NUM_PLAYERS],
    // Preserve appearance order even when a disc changes owners or a slot is reused.
    tags: [Option<(u32, u32)>; MAX_BOOMERANGS],
    last_tag: u32,
}

impl Duel {
    pub fn enqueue(&mut self, raw: &Actions, tick: u32) -> Actions {
        let mut next = *raw;
        for (row, held) in next.iter_mut().zip(&mut self.held) {
            for (level, previous) in row[3..].iter_mut().zip(held) {
                let pressed = *level >= 0.5;
                *level = (pressed && !*previous) as u8 as f32;
                *previous = pressed;
            }
        }
        std::mem::replace(&mut self.pending[tick as usize % DELAY], next)
    }

    pub fn track(&mut self, discs: &[Boomerang; MAX_BOOMERANGS]) {
        let mut new = [0usize; MAX_BOOMERANGS];
        let mut n = 0;
        for (i, disc) in discs.iter().enumerate() {
            if !disc.active {
                self.tags[i] = None;
            } else if self.tags[i].map(|t| t.0) != Some(disc.id) {
                new[n] = i;
                n += 1;
            }
        }
        new[..n].sort_unstable_by_key(|&i| discs[i].id);
        for &i in &new[..n] {
            self.last_tag += 1;
            self.tags[i] = Some((discs[i].id, self.last_tag));
        }
    }
}

impl SimWorld {
    pub fn write_v3(&self, out: &mut [f32]) {
        let duel = self.duel.as_ref().expect("v3 requires a duel");
        out.fill(0.0);
        let (obs, others) = out.split_at_mut(OBS_DIM_V3);
        let flag = |value: bool| value as u8 as f32;
        for (i, p) in self.players[..2].iter().enumerate() {
            if !p.alive {
                continue;
            }
            let off = 1 + 10 * i;
            let pi = std::f32::consts::PI;
            let angle = (p.facing + pi).rem_euclid(2.0 * pi) - pi;
            obs[off..off + 10].copy_from_slice(&[
                1.0, p.x, p.y, angle, flag(p.boomerangs_held > 0), flag(p.is_aiming),
                flag(p.dashing), flag(p.slashing || p.is_lunging), flag(p.stun_timer > 0.0),
                flag(p.is_falling),
            ]);
        }
        let mut order = [(0u32, 0usize); MAX_BOOMERANGS];
        let mut n = 0;
        for (i, slot) in duel.tags.iter().enumerate() {
            if let Some((_, tag)) = slot {
                order[n] = (*tag, i);
                n += 1;
            }
        }
        order[..n].sort_unstable();
        for (row, &(tag, i)) in order[..n].iter().enumerate() {
            let b = &self.boomerangs[i];
            let mode = match b.state {
                BoomerangState::Returning => 1.0,
                BoomerangState::Dropped => 2.0,
                _ => 0.0,
            };
            let owner = if b.owner_id < 2 { b.owner_id as f32 } else { -1.0 };
            let off = 61 + 5 * row;
            obs[off..off + 5].copy_from_slice(&[tag as f32, b.x, b.y, owner, mode]);
        }
        let b = &self.live_bounds;
        obs[121..125].copy_from_slice(&[b.min_x, b.min_y, b.max_x, b.max_y]);
        for (i, &broken) in self.prop_broken.iter().enumerate() {
            obs[125 + i] = flag(broken);
        }
        for (i, wall) in self.arena.moving_walls.iter().enumerate() {
            let (x, y) = self.arena.solid_walls[wall.wall_index].center().unwrap();
            obs[161 + 2 * i] = x;
            obs[162 + 2 * i] = y;
        }
        others[..OBS_DIM_V3].copy_from_slice(obs);
        others[0] = 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_keeps_throw_level_and_pulses_dash_and_slash() {
        let mut duel = Duel::default();
        let mut actions = [[0.0; ACTION_DIM]; NUM_PLAYERS];
        actions[0] = [0.3, -0.5, 1.0, 0.5, 1.0];
        for tick in 0..3 {
            assert_eq!(duel.enqueue(&actions, tick)[0], [0.0; 5]);
        }
        assert_eq!(duel.enqueue(&actions, 3)[0], [0.3, -0.5, 1.0, 1.0, 1.0]);
        assert_eq!(duel.enqueue(&actions, 4)[0], [0.3, -0.5, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn order_by_appearance_then_source_id_and_do_not_reuse_tags() {
        let mut duel = Duel::default();
        let mut discs = [Boomerang::empty(); MAX_BOOMERANGS];
        discs[0].id = 10;
        discs[1].id = 4;
        discs[0].active = true;
        discs[1].active = true;
        duel.track(&discs);
        assert_eq!(duel.tags[..2], [Some((10, 2)), Some((4, 1))]);
        discs[1].active = false;
        discs[0].owner_id = 1;
        duel.track(&discs);
        assert_eq!(duel.tags[..2], [Some((10, 2)), None]);
        discs[1].active = true;
        duel.track(&discs);
        assert_eq!(duel.tags[1], Some((4, 3)));
    }
}
