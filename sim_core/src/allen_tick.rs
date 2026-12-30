//! Rust port of the glue around the simulator in training: a tick of `allen_bot/env.py` (`AllenVecEnv.step` and `_tick`) with the seat swap
//! (`seatflip.py`), the observations (`features.adapt_obs_277`), the rewards (`reward.py`) and the critic's trackers (`privileged.py`), one match after
//! the other while its data is at hand; the critic's inputs; and the scripted opponent (`aimbot.py`). Training only: numpy stays the reference,
//! `allen_bot/test_fasttick.py` holds the two to the same bits. The state stays in the numpy arrays of the Python objects.

use crate::allen_inputs::*;
use crate::allen_path::{norm, sub, V2};
use crate::{VecSimCore, ACTION_DIM, NUM_PLAYERS, OBS_DIM_V2, TICK_STATS_DIM};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray1, PyReadwriteArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

const SEATS: usize = NUM_PLAYERS;
const RAW: usize = OBS_DIM_V2;
const SIDE: usize = 11;
const STATS: usize = TICK_STATS_DIM;
const PRIV: usize = 239;
const DT: f32 = (1.0 / 60.0f64) as f32;
const PLAYER_R: f32 = 0.5;
const DISC_R: f32 = 0.4058;
const DASH_CD: f32 = 0.55;
const SLASH_CD: f32 = 0.66;
const DUR: f32 = 0.2;
const FALL: f32 = 0.74;

crate::allen_state!(Env {
    obs: f32, SEATS * OBS; raw277: f32, SEATS * RAW; oob_side: f32, SEATS * SIDE; seat_alive: bool, SEATS;
    _opp_dash_cd: f32, SEATS; _opp_slash_cd: f32, SEATS; _opp_prev_dash: bool, SEATS; _opp_prev_slash: bool, SEATS; ep_sd: bool, 1;
});
crate::allen_state!(Prv {
    round_tick: i32, 1; dash_cd: f32, SEATS; slash_cd: f32, SEATS; dash_rem: f32, SEATS; slash_rem: f32, SEATS; invuln_rem: f32, SEATS; stun_elap: f32, SEATS;
    fall_elap: f32, SEATS; prev_dash: bool, SEATS; prev_slash: bool, SEATS; kills: f32, SEATS; parries: f32, SEATS; throws: f32, SEATS; all_alive: bool, SEATS;
});
crate::allen_state!(Who { bot_types: i32, SEATS; is_snap: bool, SEATS; aimbot_bucket: i64, SEATS; });

#[cfg(target_arch = "aarch64")]
fn exp32(x: f32) -> f32 {
    extern "C" {
        fn expf(x: f32) -> f32;
    }
    unsafe { expf(x) }
}
/// numpy's own float32 exp (loops_exponent_log): Cody-Waite and a rational function, with fused multiply-adds.
#[cfg(not(target_arch = "aarch64"))]
fn exp32(x: f32) -> f32 {
    if x <= -103.97208404541015625 {
        return 0.0;
    }
    let magic = f32::from_bits(0x4B40_0000);
    let q = (x * std::f32::consts::LOG2_E + magic) - magic;
    let r = q.mul_add(-1.42860677e-6, q.mul_add(-6.93145752e-1, x));
    let mut n = 5.082762527590693718096e-04f32;
    for c in [6.757896990527504603057e-03f32, 5.114512081637298353406e-02, 2.473615434895520810817e-01, 7.257664613233124478488e-01, 9.999999999980870924916e-01] {
        n = n.mul_add(r, c);
    }
    let d = 2.159509375685829852307e-02f32.mul_add(r, -2.742335390411667452936e-01).mul_add(r, 1.0);
    ((n / d) as f64 * 2f64.powi(q as i32)) as f32
}

/// seatflip.swap_ids and features.adapt_obs_277 / oob_side_277 for one player of one match. o: the simulator's row, swapped in place if flip.
fn look(o: &mut [f32], flip: bool, out: &mut [f32], side: Option<&mut [f32]>) {
    let other = |v: f32| if v == 0.0 { 1.0 } else if v == 1.0 { 0.0 } else { v };
    if flip {
        if o.iter().enumerate().any(|(k, v)| k != 14 && *v != 0.0) {
            o[14] = other(o[14]);
        }
        for k in 0..N_E {
            if o[15 + 16 * k + 4] > 0.5 {
                o[15 + 16 * k + 15] = other(o[15 + 16 * k + 15]);
            }
        }
        for k in 0..N_D {
            if o[95 + 12 * k + 6] > 0.5 {
                o[95 + 12 * k + 8] = other(o[95 + 12 * k + 8]);
            }
        }
    }
    out[..13].copy_from_slice(&o[..13]);
    out[13] = o[14];
    for k in 0..N_E {
        out[14 + 15 * k..28 + 15 * k].copy_from_slice(&o[15 + 16 * k..29 + 16 * k]);
        out[28 + 15 * k] = o[30 + 16 * k];
    }
    out[89..265].copy_from_slice(&o[95..271]);
    let r = &o[271..275];
    let (hw, hh) = (0.5 * (r[2] - r[0]), 0.5 * (r[3] - r[1]));
    let full = hw > 0.995 && hh > 0.995 && o[275] <= 0.5;
    let ratio = hyp([hw, hh]) as f64 / 2f64.sqrt();
    out[265] = if full { 1.0 } else if ratio < 0.998 { ratio as f32 } else { 0.998 };
    (out[266], out[267], out[268]) = (0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3]), o[276]);
    if let Some(s) = side {
        s[..5].copy_from_slice(&o[271..276]);
        s[5] = o[13];
        (0..N_E).for_each(|k| s[6 + k] = o[29 + 16 * k]);
    }
}

struct Cfg {
    win: f64,
    kill: f32,
    death: f32,
    unarmed_death: f32,
    parry: f64,
    throw_cost: f32,
    bad_death: f32,
    opp_kill: f32,
    vuln_death: f64,
    w_danger: f32,
    w_armed: f32,
    w_hazard: f32,
    w_zone: f32,
    w_aim: f32,
    slow_kills: bool,
}

#[pyclass]
pub struct AllenTick {
    n: usize,
    l: usize,
    active: usize,
    flip: Vec<bool>,
    cfg: Cfg,
    wh: Vec<V2>,
    meta: Vec<f32>,
    skill: Vec<f32>,
    dirs: Vec<f64>,
}

impl AllenTick {
    /// reward.potential for one row
    fn phi(&self, o: &[f32], wh: V2) -> f32 {
        let c = &self.cfg;
        let mut danger = 0f32;
        for d in o[D_OFF..D_OFF + N_D * D_W].chunks_exact(D_W) {
            let v = [d[2] * B_VEL, d[3] * B_VEL];
            if !(d[6] > 0.5 && d[7] < 0.5 && norm(v) > LETHAL) {
                continue;
            }
            let p = [d[0] * wh[0], d[1] * wh[1]];
            let t = clamp(-dot0(p, v) / mx(dot0(v, v), 1e-6), 0.0, 0.6);
            let miss = norm([p[0] + v[0] * t, p[1] + v[1] * t]);
            danger = mx(danger, exp32(-mx(miss - PLAYER_R - DISC_R, 0.0) / 0.75) * exp32(-t / 0.25));
        }
        let armed = o[6] > 0.5;
        let haz = o[RAY..WORLD].iter().skip(1).step_by(2).fold(f32::INFINITY, |a, b| a.min(*b)) * norm(wh);
        let hazard = clamp((3.0 - haz) / 3.0, 0.0, 1.0);
        let away = norm([(o[0] - o[WORLD + 1]) * wh[0] * 0.5, (o[1] - o[WORLD + 2]) * wh[1] * 0.5]);
        let zone = if o[WORLD] < 0.999 { clamp(away / 10.0, 0.0, 1.0) } else { 0.0 };
        let (mut near, mut at) = (f32::INFINITY, [0f32; 2]);
        for e in o[E_OFF..E_OFF + N_E * E_W].chunks_exact(E_W) {
            let p = [e[0] * wh[0], e[1] * wh[1]];
            let x = norm(p);
            if e[4] > 0.5 && x < near {
                (near, at) = (x, p);
            }
        }
        let aim = if near.is_finite() && armed { dot0([o[4], o[5]], [at[0] / mx(near, 1e-6), at[1] / mx(near, 1e-6)]) } else { 0.0 };
        -c.w_danger * danger + c.w_armed * yes(armed) - c.w_hazard * hazard - c.w_zone * zone + c.w_aim * aim
    }

    /// reward.sparse for one row
    fn sparse(&self, s: &[i32], won: bool, was_armed: bool, scale: f64) -> f32 {
        let c = &self.cfg;
        let s = |k: usize| s[k] as f32;
        let bad = s(3) + s(4) + s(1);
        let bare = yes(s(2) > 0.5 && !was_armed);
        (c.win * won as u8 as f64 + (c.kill * s(0)) as f64 + (c.death * s(2)) as f64 + (c.unarmed_death * bare) as f64 + ((c.parry * scale) as f32 * s(8)) as f64
            + (c.throw_cost * s(12)) as f64 + (c.bad_death * bad) as f64) as f32
    }
}

/// PrivilegedTracker.on_tick for one match that goes on
fn track(p: &Prv, e: usize, obs: &[f32], alive: &[bool], stats: &[i32]) {
    p.round_tick.r(e)[0] += 1;
    p.all_alive.r(e).copy_from_slice(alive);
    for s in 0..SEATS {
        let (o, st) = (&obs[s * OBS..(s + 1) * OBS], &stats[s * STATS..(s + 1) * STATS]);
        let (dashing, slashing, stunned, falling) = (o[9] > 0.5, o[10] > 0.5, o[11] > 0.5, o[12] > 0.5);
        for (k, x) in [(&p.kills, 0), (&p.parries, 8), (&p.throws, 12)] {
            k.r(e)[s] += st[x] as f32;
        }
        let dash = st[13] > 0 || (dashing && !p.prev_dash.r(e)[s]);
        let slash = st[14] > 0 || (slashing && !p.prev_slash.r(e)[s]);
        let down = |x: &Arr<f32>| mx(x.r(e)[s] - DT, 0.0);
        p.dash_cd.r(e)[s] = if dash { DASH_CD } else { down(&p.dash_cd) };
        p.slash_cd.r(e)[s] = if slash { SLASH_CD } else { down(&p.slash_cd) };
        p.dash_rem.r(e)[s] = if dash { DUR } else if dashing { down(&p.dash_rem) } else { 0.0 };
        p.slash_rem.r(e)[s] = if slash { DUR } else if slashing { down(&p.slash_rem) } else { 0.0 };
        p.invuln_rem.r(e)[s] = if dash { DUR } else { down(&p.invuln_rem) };
        let up = |x: &Arr<f32>, on: bool, top: f32| x.r(e)[s] = if on { mn(x.r(e)[s] + DT, top) } else { 0.0 };
        up(&p.stun_elap, stunned, 2.0);
        up(&p.fall_elap, falling, FALL);
        (p.prev_dash.r(e)[s], p.prev_slash.r(e)[s]) = (dashing, slashing);
    }
}

/// PrivilegedTracker.reset_envs for one match
fn forget(p: &Prv, e: usize) {
    p.round_tick.r(e)[0] = 0;
    for x in [&p.dash_cd, &p.slash_cd, &p.dash_rem, &p.slash_rem, &p.invuln_rem, &p.stun_elap, &p.fall_elap, &p.kills, &p.parries, &p.throws] {
        x.r(e).fill(0.0);
    }
    p.prev_dash.r(e).fill(false);
    p.prev_slash.r(e).fill(false);
    p.all_alive.r(e).fill(true);
}

/// ndarray.mean of 16 float32: pairwise
fn mean16(a: &[f32; 16]) -> f32 {
    let r = |i: usize| a[i] + a[i + 8];
    (((r(0) + r(1)) + (r(2) + r(3))) + ((r(4) + r(5)) + (r(6) + r(7)))) / 16.0
}

#[pymethods]
impl AllenTick {
    /// flip: the matches played from the other seat (seatflip.py). cfg: the weights of RewardCfg and vuln_death. meta: privileged.build_arena_meta.
    /// skill: of the aimbots by bucket. dirs: aimbot.RAY_DIRS.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        l: usize, active: usize, flip: Vec<bool>, cfg: &Bound<'_, PyDict>, arena_wh: PyReadonlyArray2<f32>, meta: PyReadonlyArray2<f32>, skill: Vec<f32>,
        dirs: PyReadonlyArray2<f64>,
    ) -> PyResult<Self> {
        let g = |k: &str| -> PyResult<f64> { cfg.get_item(k)?.ok_or_else(|| PyValueError::new_err(format!("no {k}")))?.extract() };
        let f = |k: &str| -> PyResult<f32> { Ok(g(k)? as f32) };
        Ok(Self {
            n: flip.len(), l, active, flip,
            cfg: Cfg {
                win: g("win")?, kill: f("kill")?, death: f("death")?, unarmed_death: f("unarmed_death")?, parry: g("parry")?, throw_cost: f("throw_cost")?,
                bad_death: f("bad_death")?, opp_kill: f("opp_kill")?, vuln_death: g("vuln_death")?, w_danger: f("w_danger")?, w_armed: f("w_armed")?,
                w_hazard: f("w_hazard")?, w_zone: f("w_zone")?, w_aim: f("w_aim")?,
                slow_kills: cfg.get_item("slow_kills")?.map_or(Ok(0.0), |x| x.extract::<f64>())? > 0.0,
            },
            wh: arena_wh.as_slice()?.chunks_exact(2).map(|x| [x[0], x[1]]).collect(), meta: meta.as_slice()?.to_vec(), skill, dirs: dirs.as_slice()?.to_vec(),
        })
    }

    /// One tick of every match, from the buttons (N, 6, 5) to the trackers: AllenVecEnv.step's loop without what a finished round needs.
    /// env, prv: vars() of the env and its PrivilegedTracker; now: what the loop collects over a decision, `ended` too (all changed in place).
    /// rays: (N, 6) whose rays the next tick needs. -> (the matches whose round is over, who won them)
    #[allow(clippy::too_many_arguments)]
    fn tick(
        &self, vec: &Bound<'_, VecSimCore>, env: &Bound<'_, PyDict>, prv: &Bound<'_, PyDict>, now: &Bound<'_, PyDict>, acts: PyReadonlyArray3<f32>,
        bots: PyReadonlyArray2<i32>, rays: PyReadonlyArray2<bool>, scale: f64,
    ) -> PyResult<(Vec<usize>, Vec<i32>)> {
        let (n, l) = (self.n, self.l);
        let mut sim = vec.try_borrow_mut()?;
        let sim: &mut VecSimCore = &mut sim;
        let (acts, bots, rays) = (acts.as_slice()?, bots.as_slice()?, rays.as_slice()?);
        if sim.slots.len() != n || sim.obs_dim != RAW || acts.len() != n * SEATS * ACTION_DIM || bots.len() != n * SEATS || rays.len() != n * SEATS {
            return Err(PyValueError::new_err("AllenTick.tick: shapes"));
        }
        let x = Env::new(env, n)?;
        let p = Prv::new(prv, n)?;
        let alive: Arr<bool> = Arr::new(env, "alive", n, l)?;
        let count = |k: &str| Arr::<i64>::new(env, k, n, l);
        let (kills, throws, parries, deaths) = (count("ep_kills")?, count("ep_throws")?, count("ep_parries")?, count("ep_deaths")?);
        let (unarmed, zone, vuln) = (count("ep_unarmed_deaths")?, count("ep_zone_deaths")?, count("ep_vuln_deaths")?);
        let (ended, m_died, m_parry, m_kill) =
            (Arr::<bool>::new(now, "ended", n, 1)?, Arr::<bool>::new(now, "mid_died", n, 1)?, Arr::<bool>::new(now, "mid_parry", n, 1)?, Arr::<bool>::new(now, "mid_kill", n, 1)?);
        let (died, gone) = (Arr::<bool>::new(now, "died", n, l)?, Arr::<bool>::new(now, "gone", n, l)?);
        let (reward, end_obs) = (Arr::<f32>::new(now, "sparse_r", n, l)?, Arr::<f32>::new(now, "end_obs", n, l * OBS)?);
        // what a pay worked out in Python (env._bias_pay) wants to know about the tick
        let told = if now.contains("stats")? { Some((Arr::<i32>::new(now, "stats", n, SEATS * STATS)?, Arr::<bool>::new(now, "up", n, SEATS)?)) } else { None };
        let (mut over, mut winners) = (vec![], vec![]);
        let mut last = vec![0f32; SEATS * RAW];
        for e in 0..n {
            let live = !ended.r(e)[0];
            let flip = self.flip[e];
            let seat = |s: usize| if flip && s < 2 { 1 - s } else { s };
            // before the tick
            let (obs, side) = (x.obs.r(e), x.oob_side.r(e));
            let (mut was_armed, mut was_vuln, mut was_oob) = ([false; SEATS], [false; SEATS], [false; SEATS]);
            for s in 0..l {
                was_armed[s] = obs[s * OBS + 6] > 0.5;
                was_vuln[s] = p.slash_cd.r(e)[s] > 0.0 || p.dash_cd.r(e)[s] > 0.0;
                was_oob[s] = side[s * SIDE + 5] > 0.5;
            }
            let was_sd = (0..SEATS).any(|s| side[s * SIDE + 4] > 0.5); // as any living player sees it
            // the simulator
            let slot = &mut sim.slots[e];
            let (mut act, mut want) = ([0f32; SEATS * ACTION_DIM], 0u8);
            for s in 0..SEATS {
                let (q, k) = (seat(s), e * SEATS + s);
                slot.bot_types[q] = bots[k];
                act[q * ACTION_DIM..(q + 1) * ACTION_DIM].copy_from_slice(&acts[k * ACTION_DIM..(k + 1) * ACTION_DIM]);
                want |= (rays[k] as u8) << q;
            }
            let (mut up, mut stat, mut res) = ([false; SEATS], [0i32; SEATS * STATS], (false, false, -1));
            if live {
                slot.hold = false;
                res = slot.advance(&act, &sim.arenas, &sim.arena_pool, sim.auto_reset, want, None, &mut up, &mut stat, &mut last);
            } else {
                (0..SEATS).for_each(|s| up[s] = slot.world.players[s].alive); // the new round waits for the next decision (VecSimCore.hold_next)
            }
            let (fin, _, winner) = res;
            let winner = if (0..2).contains(&winner) { seat(winner as usize) as i32 } else { winner };
            if flip {
                up.swap(0, 1);
                let (a, b) = stat.split_at_mut(STATS);
                a.swap_with_slice(&mut b[..STATS]);
            }
            if let Some((all, ups)) = &told {
                all.r(e).copy_from_slice(&stat);
                ups.r(e).copy_from_slice(&up);
                if !live {
                    slot.extra = Default::default();
                }
            }
            // what everybody sees now
            let raw = x.raw277.r(e);
            for s in 0..SEATS {
                let q = seat(s);
                raw[s * RAW..(s + 1) * RAW].copy_from_slice(&slot.last_obs[q * RAW..(q + 1) * RAW]);
                look(&mut raw[s * RAW..(s + 1) * RAW], flip, &mut obs[s * OBS..(s + 1) * OBS], Some(&mut side[s * SIDE..(s + 1) * SIDE]));
            }
            let seat_alive = x.seat_alive.r(e);
            seat_alive.copy_from_slice(&up);
            if fin {
                seat_alive[..self.active].fill(true);
            }
            // rewards and counts
            let st = |s: usize| &stat[s * STATS..(s + 1) * STATS];
            let k_all: f32 = (0..SEATS).map(|s| st(s)[0] as f32).sum();
            let (mut any_died, mut any_kill) = (false, false);
            for s in 0..l {
                let t = st(s);
                let won = fin && winner == s as i32;
                let on = alive.r(e)[s] && live;
                let r = &mut reward.r(e)[s];
                let mut pay = self.sparse(t, won, was_armed[s], scale);
                if self.cfg.opp_kill != 0.0 {
                    pay += self.cfg.opp_kill * (k_all - t[0] as f32);
                }
                *r += if on || won { pay } else if live { self.cfg.kill * t[0] as f32 } else { 0.0 };
                let dead = on && t[2] > 0;
                if self.cfg.vuln_death != 0.0 {
                    *r = (*r as f64 + self.cfg.vuln_death * (dead && was_vuln[s]) as u8 as f64) as f32;
                }
                kills.r(e)[s] += if live { t[0] as i64 } else { 0 };
                throws.r(e)[s] += if on { t[12] as i64 } else { 0 };
                parries.r(e)[s] += if on { t[8] as i64 } else { 0 };
                deaths.r(e)[s] += dead as i64;
                vuln.r(e)[s] += (dead && was_vuln[s]) as i64;
                unarmed.r(e)[s] += (dead && !was_armed[s]) as i64;
                zone.r(e)[s] += (dead && was_oob[s]) as i64;
                any_died |= dead;
                any_kill |= live && t[0] > 0;
                gone.r(e)[s] |= dead;
                let newly = on && !up[s] && !fin;
                died.r(e)[s] |= newly;
                let a = &mut alive.r(e)[s];
                *a = if fin || !live { *a } else { up[s] };
                *a &= !newly;
                if live {
                    let to = &mut end_obs.r(e)[s * OBS..(s + 1) * OBS];
                    if fin {
                        let q = seat(s);
                        look(&mut last[q * RAW..(q + 1) * RAW], flip, to, None);
                    } else {
                        to.copy_from_slice(&obs[s * OBS..(s + 1) * OBS]);
                    }
                }
            }
            m_died.r(e)[0] |= any_died;
            m_kill.r(e)[0] |= any_kill;
            m_parry.r(e)[0] |= live && (0..self.active).any(|s| st(s)[8] > 0);
            x.ep_sd.r(e)[0] |= was_sd && live;
            // cooldowns as a player can count them (_update_opp_cooldowns), and the critic's
            for s in 0..SEATS {
                let o = &obs[s * OBS..];
                for (now, cd, prev, full) in [(o[9] > 0.5, &x._opp_dash_cd, &x._opp_prev_dash, DASH_CD), (o[10] > 0.5, &x._opp_slash_cd, &x._opp_prev_slash, SLASH_CD)] {
                    let (cd, prev) = (&mut cd.r(e)[s], &mut prev.r(e)[s]);
                    *cd = if fin { 0.0 } else if now && !*prev { full } else { mx(*cd - DT, 0.0) };
                    *prev = now && !fin;
                }
            }
            if fin {
                forget(&p, e);
                ended.r(e)[0] = true;
                over.push(e);
                winners.push(winner);
            } else if live {
                track(&p, e, obs, &up, &stat);
            }
        }
        Ok((over, winners))
    }

    /// reward.potential of rows (M, 269)
    fn potential<'py>(&self, py: Python<'py>, obs: PyReadonlyArray2<f32>, wh: PyReadonlyArray2<f32>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let (obs, wh) = (obs.as_slice()?, wh.as_slice()?);
        if obs.len() / OBS != wh.len() / 2 {
            return Err(PyValueError::new_err("AllenTick.potential: shapes"));
        }
        Ok(obs.chunks_exact(OBS).zip(wh.chunks_exact(2)).map(|(o, w)| self.phi(o, [w[0], w[1]])).collect::<Vec<_>>().into_pyarray(py))
    }

    /// np.exp of float32 as this file computes it (to be compared with numpy's on this machine)
    #[staticmethod]
    fn exp<'py>(py: Python<'py>, x: PyReadonlyArray1<f32>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        Ok(x.as_slice()?.iter().map(|x| exp32(*x)).collect::<Vec<_>>().into_pyarray(py))
    }

    /// AllenVecEnv.privileged_obs: PrivilegedTracker.build_features with the potential
    fn critic<'py>(&self, py: Python<'py>, env: &Bound<'_, PyDict>, prv: &Bound<'_, PyDict>, ai: PyReadonlyArray1<i64>, scale: f64) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (n, l) = (self.n, self.l);
        let (x, p, who) = (Env::new(env, n)?, Prv::new(prv, n)?, Who::new(env, n)?);
        let (alive, ep_ret) = (Arr::<bool>::new(env, "alive", n, l)?, Arr::<f64>::new(env, "ep_ret", n, l)?);
        let ai = ai.as_slice()?;
        if ai.len() != n {
            return Err(PyValueError::new_err("AllenTick.critic: rows"));
        }
        let mut out = vec![0f32; n * l * PRIV];
        for e in 0..n {
            if alive.r(e).iter().all(|a| !a) {
                continue;
            }
            let (obs, wh, up) = (x.obs.r(e), self.wh[ai[e] as usize], p.all_alive.r(e));
            let diag = norm(wh);
            // who sits where, and everything about each of them
            let (mut kind, mut skill, mut full) = ([[0f32; 5]; SEATS], [0f32; SEATS], [[0f32; 22]; SEATS]);
            for s in 0..SEATS {
                let bot = who.bot_types.r(e)[s];
                let k = if s < l { Some(0) } else if who.is_snap.r(e)[s] { Some(4) } else { match bot { 0 => Some(1), 2 => Some(2), 3 => Some(3), _ => None } };
                if let Some(k) = k {
                    kind[s][k] = 1.0;
                }
                if k == Some(1) {
                    skill[s] = self.skill[who.aimbot_bucket.r(e)[s] as usize];
                }
                let o = &obs[s * OBS..(s + 1) * OBS];
                let (mut wall, mut haz) = ([0f32; 16], [0f32; 16]);
                let (mut front, mut best) = (0, f64::NEG_INFINITY);
                for r in 0..16 {
                    (wall[r], haz[r]) = (o[RAY + 2 * r] * diag, o[RAY + 2 * r + 1] * diag);
                    let d = o[4] as f64 * self.dirs[2 * r] + o[5] as f64 * self.dirs[2 * r + 1];
                    if d > best {
                        (front, best) = (r, d);
                    }
                }
                let near = |v: f32| clamp(v * 0.1, 0.0, 2.0);
                let low = |a: &[f32; 16]| a.iter().fold(f32::INFINITY, |a, b| a.min(*b));
                let g = |x: &Arr<f32>| x.r(e)[s];
                let f = &mut full[s];
                f[..5].copy_from_slice(&kind[s]);
                f[5..].copy_from_slice(&[
                    skill[s], g(&p.dash_cd) / DASH_CD, g(&p.slash_cd) / SLASH_CD, g(&p.dash_rem) / DUR, g(&p.slash_rem) / DUR, g(&p.invuln_rem) / DUR,
                    clamp(g(&p.stun_elap), 0.0, 2.0), clamp(g(&p.fall_elap) / FALL, 0.0, 1.5), near(low(&wall)), near(mean16(&wall)), near(low(&haz)), near(mean16(&haz)),
                    near(wall[front]), near(haz[front]), clamp(g(&p.kills) * 0.2, 0.0, 2.0), clamp(g(&p.parries) * 0.2, 0.0, 2.0), clamp(g(&p.throws) * 0.1, 0.0, 2.0),
                ]);
            }
            // the match
            let share = |f: &dyn Fn(usize) -> bool| ((0..SEATS).filter(|s| up[*s] && f(*s)).count() as f64 / 6.0) as f32;
            let foes: Vec<usize> = (l..SEATS).filter(|s| up[*s]).collect();
            let sum: f32 = foes.iter().fold(0.0, |a, s| a + skill[*s]);
            let rt = p.round_tick.r(e)[0] as f32;
            let mut all = [0f32; 21];
            all[..5].copy_from_slice(&[
                clamp(rt / 4500.0, 0.0, 1.5), clamp((2700.0 - rt) / 2700.0, 0.0, 1.0), clamp((4500.0 - rt) / 4500.0, 0.0, 1.0), yes(rt >= 2700.0), scale as f32,
            ]);
            all[5..13].copy_from_slice(&self.meta[ai[e] as usize * 8..(ai[e] as usize + 1) * 8]);
            all[13..].copy_from_slice(&[
                share(&|s| s < l), share(&|s| s >= l), share(&|s| kind[s][1] > 0.0), share(&|s| kind[s][2] > 0.0), share(&|s| kind[s][3] > 0.0), share(&|s| kind[s][4] > 0.0),
                (sum as f64 / foes.len().max(1) as f64) as f32, foes.iter().fold(0.0, |a, s| mx(a, skill[*s])),
            ]);
            let half = [wh[0] * 0.5, wh[1] * 0.5];
            let at = |s: usize| [obs[s * OBS] * half[0], obs[s * OBS + 1] * half[1]];
            for me in 0..l {
                if !alive.r(e)[me] {
                    continue;
                }
                let o = &obs[me * OBS..(me + 1) * OBS];
                let out = &mut out[(e * l + me) * PRIV..(e * l + me + 1) * PRIV];
                out[..7].copy_from_slice(&full[me][6..13]);
                out[7..10].copy_from_slice(&full[me][19..22]);
                out[10..31].copy_from_slice(&all);
                out[31] = clamp(self.phi(o, wh), -2.0, 2.0);
                let r = ep_ret.r(e)[me];
                let r = if r > -3.0 { r } else { -3.0 };
                out[32] = (if r < 3.0 { r } else { 3.0 }) as f32 * (1.0 / 3.0f64) as f32;
                for k in 0..N_E {
                    let q = &o[E_OFF + k * E_W..];
                    if q[4] > 0.5 {
                        out[33 + 22 * k..55 + 22 * k].copy_from_slice(&full[pid(q[14])]);
                    }
                }
                for k in 0..N_D {
                    let d = &o[D_OFF + k * D_W..D_OFF + (k + 1) * D_W];
                    if d[6] <= 0.5 {
                        continue;
                    }
                    let f = &mut out[143 + 8 * k..151 + 8 * k];
                    let own = d[8].round_ties_even() as i64;
                    if (0..6).contains(&own) {
                        f[..5].copy_from_slice(&kind[own as usize]);
                        f[5] = skill[own as usize];
                    }
                    let (mine, rel, v) = (at(me), [d[0] * wh[0], d[1] * wh[1]], [d[2] * B_VEL, d[3] * B_VEL]);
                    let to = |s: usize| sub([mine[0] + rel[0], mine[1] + rel[1]], at(s));
                    let mut near = f32::INFINITY;
                    let sq = v[0] * v[0] + v[1] * v[1];
                    let lethal = d[10] <= 0.5 && sq > if self.cfg.slow_kills { 0.0 } else { (5.6961 * 5.6961f64) as f32 };
                    let mut danger = 0f32;
                    for s in (0..SEATS).filter(|s| up[*s] && *s != me && *s as i64 != own) {
                        let r = to(s);
                        near = near.min((r[0] * r[0] + r[1] * r[1]).sqrt());
                        if lethal {
                            let t = clamp(-(r[0] * v[0] + r[1] * v[1]) / mx(sq, 1e-6), 0.0, 0.6);
                            let m = [r[0] + v[0] * t, r[1] + v[1] * t];
                            let miss = (m[0] * m[0] + m[1] * m[1]).sqrt();
                            danger = mx(danger, exp32(-mx(miss - PLAYER_R - DISC_R, 0.0) / 0.75) * exp32(-t / 0.25));
                        }
                    }
                    f[6] = if near.is_finite() { clamp(near * 0.05, 0.0, 1.0) } else { 0.0 };
                    f[7] = danger;
                }
            }
        }
        Ok(Array2::from_shape_vec((n * l, PRIV), out).unwrap().into_pyarray(py))
    }

    /// AimBot.act (obs v2) for the seats on (N, 6) into acts (N, 6, 5). react: did it react in time; turn: cos and sin of its aim error, if any (both by
    /// seat in order); tap: AimBot._recall_toggle, or none for the one that holds the button; was: (N, 6) recalling a tick ago (changed). bot: charge_s,
    /// parry_horizon_s, engage_range, melee_range, the speed of its throw.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (env, wh, on, acts, react, bot, turn=None, tap=None))]
    fn aimbot(
        &self, env: &Bound<'_, PyDict>, wh: PyReadonlyArray2<f32>, on: PyReadonlyArray2<bool>, mut acts: PyReadwriteArray3<f32>, react: PyReadonlyArray1<bool>,
        bot: [f64; 5], turn: Option<(PyReadonlyArray1<f64>, PyReadonlyArray1<f64>)>, mut tap: Option<PyReadwriteArray1<bool>>,
    ) -> PyResult<()> {
        let x = Env::new(env, self.n)?;
        let rec = Arr::<bool>::new(env, "_aim_rec", self.n, SEATS)?;
        let (wh, on, acts, react) = (wh.as_slice()?, on.as_slice()?, acts.as_slice_mut()?, react.as_slice()?);
        let turn = match &turn {
            Some((c, s)) => Some((c.as_slice()?, s.as_slice()?)),
            None => None,
        };
        let mut tap = match tap.as_mut() {
            Some(t) => Some(t.as_slice_mut()?),
            None => None,
        };
        let rows = on.iter().filter(|x| **x).count();
        if wh.len() != self.n * 2 || on.len() != self.n * SEATS || acts.len() != on.len() * 5 || react.len() != rows || turn.is_some_and(|t| t.0.len() != rows || t.1.len() != rows)
            || tap.as_ref().is_some_and(|t| t.len() != rows)
        {
            return Err(PyValueError::new_err("AllenTick.aimbot: shapes"));
        }
        let [charge_s, horizon, engage, melee_r, spd] = bot;
        let mul = |a: V2, k: f32| [a[0] * k, a[1] * k];
        let add = |a: V2, b: V2| [a[0] + b[0], a[1] + b[1]];
        let unit = |a: V2| {
            let n = mx(norm(a), 1e-6);
            [a[0] / n, a[1] / n]
        };
        let mut i = 0;
        for (k, _) in on.iter().enumerate().filter(|(_, x)| **x) {
            let (e, s) = (k / SEATS, k % SEATS);
            let (o, wh, react) = (&x.obs.r(e)[s * OBS..(s + 1) * OBS], [wh[2 * e], wh[2 * e + 1]], react[i]);
            let (armed, facing) = (o[6] > 0.5, [o[4], o[5]]);
            let (dash_ready, slash_ready) = (x._opp_dash_cd.r(e)[s] <= 0.01, x._opp_slash_cd.r(e)[s] <= 0.01);
            let charging = o[7] > 0.5 || o[8] > 0.0;
            // the nearest enemy
            let (mut n_dist, mut n_pos, mut n_vel) = (f32::INFINITY, [0f32; 2], [0f32; 2]);
            for q in o[E_OFF..E_OFF + N_E * E_W].chunks_exact(E_W) {
                let at = [q[0] * wh[0], q[1] * wh[1]];
                let far = norm(at);
                if q[4] > 0.5 && far < n_dist {
                    (n_dist, n_pos, n_vel) = (far, at, [q[2] * P_VEL, q[3] * P_VEL]);
                }
            }
            // the disc that comes first, and the nearest of its own on the floor
            let (mut t_min, mut t_miss, mut t_pos, mut t_vel) = (f32::INFINITY, 0f32, [0f32; 2], [0f32; 2]);
            let (mut floor, mut f_pos, mut out) = (f32::INFINITY, [0f32; 2], false);
            for d in o[D_OFF..D_OFF + N_D * D_W].chunks_exact(D_W) {
                if d[6] <= 0.5 {
                    continue;
                }
                let (p, v) = ([d[0] * wh[0], d[1] * wh[1]], [d[2] * B_VEL, d[3] * B_VEL]);
                let speed = norm(v);
                if d[7] > 0.5 {
                    out = true;
                    if speed < 1.0 && norm(p) < floor {
                        (floor, f_pos) = (norm(p), p);
                    }
                } else if speed > LETHAL {
                    let t = mx(-dot0(p, v) / mx(dot0(v, v), 1e-6), 0.0);
                    let miss = norm(add(p, mul(v, t)));
                    if miss < (1.916 + 0.4058f64) as f32 && t < t_min {
                        (t_min, t_miss, t_pos, t_vel) = (t, miss, p, v);
                    }
                }
            }
            let threat = t_min < 0.35;
            let (mut stick, mut throw, mut dash, mut slash) = ([0f32; 2], false, false, false);
            let to_n = unit(n_pos);
            let close = n_dist.is_finite() && n_dist < melee_r as f32;
            let (mut free, mut fetch) = (true, false);
            let mut decided = true;
            if threat && armed && slash_ready && !charging {
                stick = unit(t_pos); // parry
                slash = t_min < horizon as f32 && react && dot0(facing, unit(t_pos)) > 0.0;
                free = false;
            } else if threat && t_min < 0.15 && t_miss < (0.5 + 0.4058 + 0.5f64) as f32 {
                let perp = [-t_vel[1], t_vel[0]]; // dodge
                let side = if dot0(perp, [-t_pos[0], -t_pos[1]]) < 0.0 { -1.0 } else { 1.0 };
                stick = unit(mul(perp, side));
                dash = dash_ready && react;
            } else if armed && slash_ready && close && !charging {
                stick = unit(add(n_pos, mul(mul(n_vel, DT), 4.0))); // melee
                slash = dot0(facing, to_n) > 0.5 && react;
                free = false;
            } else if close && !charging {
                stick = [-to_n[0], -to_n[1]]; // retreat
                dash = n_dist < 3.5 && dash_ready && react;
            } else if armed && n_dist.is_finite() && n_dist < engage as f32 {
                // shoot, with the speed it lets go at
                free = false;
                let a = dot0(n_vel, n_vel) as f64 - spd * spd;
                let b = 2.0 * dot0(n_pos, n_vel);
                let c = dot0(n_pos, n_pos);
                let root = ((b * b) as f64 - 4.0 * a * c as f64).max(0.0).sqrt();
                let t = (-b as f64 - root) / if a.abs() > 1e-6 { 2.0 * a } else { -1e-6 };
                let t = if t > 0.0 && t.is_finite() { t } else { c.sqrt() as f64 / spd };
                let aim = [n_pos[0] as f64 + n_vel[0] as f64 * t, n_pos[1] as f64 + n_vel[1] as f64 * t];
                let len = (aim[0] * aim[0] + aim[1] * aim[1]).sqrt().max(1e-6);
                let mut aim = [aim[0] / len, aim[1] / len];
                if let Some((ca, sa)) = turn {
                    aim = [aim[0] * ca[i] - aim[1] * sa[i], aim[0] * sa[i] + aim[1] * ca[i]];
                }
                stick = [aim[0] as f32, aim[1] as f32];
                let aligned = facing[0] as f64 * aim[0] + facing[1] as f64 * aim[1] > 0.995;
                throw = !(o[8] >= charge_s as f32 && aligned);
            } else {
                decided = false;
                fetch = !armed && floor.is_finite();
                if fetch {
                    stick = unit(f_pos);
                }
            }
            if let Some(t) = tap.as_deref_mut() {
                let recall = !decided && !armed && !floor.is_finite();
                t[i] = recall && !t[i];
                throw |= t[i];
            } else {
                let recall = !decided && !armed && out && !(o[7] > 0.5 || o[9] > 0.5 || o[11] > 0.5);
                fetch &= !recall;
                throw |= recall;
                throw &= !(armed && rec.r(e)[s]);
                rec.r(e)[s] = recall;
            }
            if !decided && !fetch && n_dist.is_finite() {
                stick = if armed && n_dist < 6.0 { [-to_n[0], -to_n[1]] } else { to_n };
            }
            if free {
                // away from walls and holes, and to the middle in sudden death
                let diag = norm(wh);
                let mut rep = [0f64; 2];
                for r in 0..16 {
                    let push = clamp((2.0 - o[RAY + 2 * r] * diag) / 2.0, 0.0, 1.0) + 2.0 * clamp((3.5 - o[RAY + 2 * r + 1] * diag) / 3.5, 0.0, 1.0);
                    rep[0] += push as f64 * self.dirs[2 * r];
                    rep[1] += push as f64 * self.dirs[2 * r + 1];
                }
                let mid = [(o[WORLD + 1] - o[0]) * (wh[0] * 0.5), (o[WORLD + 2] - o[1]) * (wh[1] * 0.5)];
                let (dir, k) = (unit(mid), clamp(norm(mid) / 4.0, 0.0, 1.0));
                let shrink = if o[WORLD] < 0.999 { 2.0f64 } else { 0.0 };
                let rep = [-rep[0] + shrink * dir[0] as f64 * k as f64, -rep[1] + shrink * dir[1] as f64 * k as f64];
                let len = |a: [f64; 2]| (a[0] * a[0] + a[1] * a[1]).sqrt();
                let go = [stick[0] as f64 + 1.5 * rep[0], stick[1] as f64 + 1.5 * rep[1]];
                let (l, on) = (len(go).max(1e-6), if len([stick[0] as f64 + rep[0], stick[1] as f64 + rep[1]]) > 1e-3 { 1.0 } else { 0.0 });
                stick = [(go[0] / l * on) as f32, (go[1] / l * on) as f32];
            }
            acts[k * 5..(k + 1) * 5].copy_from_slice(&[stick[0], stick[1], yes(throw), yes(dash), yes(slash)]);
            i += 1;
        }
        Ok(())
    }
}
