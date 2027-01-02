//! Row 228: how long the walls that a switch set off still move. The same sums in the same order as allen_bot/mapchange.py `left`, which has only what a bot is shown in a match.
use crate::state::{SimWorld, WallPhase};

pub fn left(w: &SimWorld) -> f32 {
    let mut out = 0.0f32;
    for (i, (m, st)) in w.arena.moving_walls.iter().zip(&w.moving_walls).enumerate() {
        if st.phase == WallPhase::Static {
            continue;
        }
        let mut t = m.move_dur * (1.0 - st.move_percent).max(0.0);
        if st.phase == WallPhase::PreMoving {
            // since when: the switch that was hit last. Its clock and the wall's run together (elapsed = cooldown - what is left of it)
            let mut ago = m.pre_move_dur;
            let mut any = false;
            for (s, cd) in w.arena.switches.iter().zip(&w.switch_cd) {
                if *cd > 0.0 && s.targets.contains(&i) && (!any || s.cooldown - cd < ago) {
                    ago = s.cooldown - cd;
                    any = true;
                }
            }
            t += (m.pre_move_dur - ago).max(0.0);
        }
        out = out.max(t);
    }
    out
}
