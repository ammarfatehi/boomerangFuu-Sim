"""D243: the slash and dash clocks as the game runs them, for the nets with `map_truth`. FeatureExtractor counts them from when a flag goes on; this step puts right, after it,
what can't be counted that way. The rules were measured against the simulator's own clocks (VecSimCore.get_clocks, test_clocks.py):
 blade   an armed player who is stunned in the middle of a swing and hardly moves (a dash throws him five times as fast): the blades met, the clock starts again at .79 s
         (`ObsFix._clash` sees only those that are thrown straight apart, 4 of 5)
 disc    a disc on its way back that turns and gets faster next to a swinging player was parried, however slow it is; also one on its way out that
         keeps nearly all of its speed
 gone    a disc flew at a swinging player and is back in its owner's hand at the next look, and stuns the owner: parried, and caught by who threw it
 tap     thrown and caught again between two looks (the charge is gone, the disc is not): a catch starts the clock at .10 s
 hidden  a swing while the flag of the one before is still on (shove, catch, swing): seen by the jump of the lunge along the face
 cut     a dash ended by a slash, or stopped before water (`stop_dash` in sim.rs), leaves .35 s of its cooldown, whenever that was
 both    an enemy who dashes and swings between two looks: seen by how far he came
 ram     a dash that ran into somebody is at once two thirds over, but its cooldown is not: a cut leaves that much more
With them goes `ObsFix.strict`: a charged disc that bounced off a wall was taken for a parried one, and the nearest swinging player for the one who parried it."""
from __future__ import annotations

import numpy as np

from allen_bot.aimbot import B_VEL, N_DISC, N_ENEMY, P_VEL, V2_DISC_OFF, V2_DISC_W, V2_ENEMY_OFF, V2_ENEMY_W
from allen_bot.inputfix import BACK, CLASH_REACH, DISC_BASE_SPEED_LIMIT, KEEPS, PARRY_REACH, TURN_COS

CUT_S = 0.35
BLADE_V = 8.0  # units/s: blades that meet throw at 4.7 at most, a dash at 23
FLASH = 0.85, 1.12  # units in two ticks: a swing alone comes .75 far at most, with a dash before it .94 to 1.05
JUMP = 8.0  # units/s: the lunge gives up to 18.9
RAM_S = 0.66 * 0.2  # where the dash goes on from after it ran into somebody (Actor.cs, `dash_timer` in sim.rs)
RAM_V = 8.0  # units/s: he stands still at that moment, and the dash runs at 20 to 35
GONE_REACH = 4.0  # units between a disc and who parries it before the next look
NOW = "x y vx vy fx fy armed dash slash stun aim charge".split()
MINE = [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 7, 8]  # where they are in the raw obs
HIS = [0, 1, 2, 3, 5, 6, 7, 10, 11, 12, 8, 9]  # and in the block of an enemy
KEPT = ("initialized", "self_dash_cd", "opp_dash_cd", "prev_self_dash", "prev_self_slash", "self_dash_elap", "self_slash_cd", "opp_hist_valid", "opp_prev_dash", "opp_prev_slash", "opp_dash_elap", "opp_slash_cd", "opp_armed", "self_hist", "disc_prev_present", "disc_prev_tag", "disc_prev_owner", "disc_hist")
KEPT_FIX = ("stun", "phase", "vel", "tag", "own")


RUST = False  # also where the transform is numpy: exams (fastpath.whole_process)
NUMBERS = dict(p_vel=P_VEL, b_vel=B_VEL, cut=CUT_S, blade_v=BLADE_V, flash=FLASH, jump=JUMP, ram=RAM_S, ram_v=RAM_V, gone_reach=GONE_REACH, clash_reach=CLASH_REACH, parry_reach=PARRY_REACH, turn=TURN_COS,
               keeps=KEEPS, limit=DISC_BASE_SPEED_LIMIT, dash_cd=0.55, dash_dur=0.20, slash_cd=0.66, slash_dur=0.20, back=int(BACK))  # the last four but one: features.py, which imports this file


def before(fe):
    """How things stood at the last look: to be taken before the transform. Arrays by name, or the same in Rust (Speed 33), which then also does the rest of `settle`."""
    if RUST or fe.fast is not None:
        from allen_bot.fastpath import look
        from allen_bot.rustcore import core
        if look() and hasattr(core(), "AllenClocks"):
            return core().AllenClocks(NUMBERS, vars(fe), vars(fe.fix))
    return {k: getattr(fe, k).copy() for k in KEPT} | {"fix_" + k: getattr(fe.fix, k).copy() for k in KEPT_FIX}


def settle(fe, out: np.ndarray, obs: np.ndarray, wh: np.ndarray, on: np.ndarray, was, at: tuple[int, int, int]) -> None:
    """After the transform. on: the rows (M,) to put right (alive); at: where in `out` my dash clock is, where the enemies' four clocks start and how wide an enemy is.
    Writes the clocks into `out` and into fe, which goes on counting from there."""
    if not isinstance(was, dict):
        c = np.ascontiguousarray
        return was.settle(out, c(obs, np.float32), c(wh, np.float32), c(on, bool), at, fe.dt_dec, (fe.fix.PARRY, fe.fix.CATCH))
    from allen_bot.features import DASH_CD_S, DASH_DUR_S, SLASH_CD_S, SLASH_DUR_S
    r = np.nonzero(on & was["initialized"])[0]
    if r.size == 0:
        return
    R, i, fix, ticks = len(r), np.arange(len(r)), fe.fix, fe.dt_dec * 60.0
    raw = obs[r]
    e = raw[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(R, N_ENEMY, V2_ENEMY_W)
    me = np.clip(np.rint(raw[:, 13]).astype(np.int64), 0, 5)
    a, s = np.nonzero(e[:, :, 4] > 0.5)
    p = np.clip(np.rint(e[a, s, 14]).astype(np.int64), 0, 5)
    # everybody by player id
    x = np.zeros((R, 6, len(NOW)), np.float32)
    x[i, me], x[a, p] = raw[:, MINE], e[a, s][:, HIS]
    x[i, me, :2] = 0.0
    here, seen = np.zeros((R, 6), bool), np.zeros((R, 6), bool)
    here[i, me] = here[a, p] = seen[i, me] = True
    seen[a, p] = was["opp_hist_valid"][r[a], p]
    pos, v, face = x[:, :, :2] * wh[r][:, None], x[:, :, 2:4] * P_VEL, x[:, :, 4:6]
    armed, dash, slash, stun = (x[:, :, 6 + k] > 0.5 for k in range(4))

    def old(mine, his):
        y = was[his][r].copy()
        y[i, me] = was[mine][r]
        return y

    dash0, slash0, elap0, cd0 = old("prev_self_dash", "opp_prev_dash"), old("prev_self_slash", "opp_prev_slash"), old("self_dash_elap", "opp_dash_elap"), old("self_slash_cd", "opp_slash_cd")
    cdd0 = old("self_dash_cd", "opp_dash_cd")
    armed0 = was["opp_armed"][r].copy()
    armed0[i, me] = was["self_hist"][r, 0, 6] > 0.5
    v0 = fe.opp_hist[r][:, :, 1, 2:4] * P_VEL
    v0[i, me] = was["self_hist"][r, 0, 2:4] * P_VEL
    stun0, told = was["fix_stun"][r], fix.parried[r]
    old_enough = here & seen
    mine = np.zeros((R, 6), bool)
    mine[i, me] = True

    gap = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
    near = (gap < CLASH_REACH) & here[:, None] & ~np.eye(6, dtype=bool)
    n, n0 = np.linalg.norm(v, axis=-1), np.linalg.norm(v0, axis=-1)
    swing = old_enough & slash & armed & armed0 & stun  # an empty hand that is armed now has caught a hot disc, and that stuns
    other = slash & armed & (stun | ~dash0)  # whose blade it can have been: an empty hand only shoves, and who cut a dash in this look and stands ran into him
    blade = swing & ~stun0 & (n < BLADE_V) & (near & other[:, None]).any(-1) & ~(near & dash[:, None]).any(-1)
    blade |= swing & stun0 & (n < BLADE_V) & (near & blade[:, None]).any(-1)  # and the other one, who may have been stunned already

    pos0 = fe.opp_hist[r][:, :, 1, :2] * wh[r][:, None]
    pos0[i, me] = 0.0

    disc = np.zeros((R, 6), bool)
    d0, own0 = was["disc_hist"][r][:, :, 0], was["disc_prev_owner"][r]  # the discs of the last look: place and speed
    m = np.nonzero((slash & armed & here).any(1) & was["disc_prev_present"][r].any(1))[0]
    if m.size:
        d = raw[m, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(len(m), N_DISC, V2_DISC_W)
        same = (d[:, :, 6] > 0.5)[:, :, None] & (np.abs(d[:, :, 11][:, :, None] - was["fix_tag"][r[m]][:, None]) < 1e-4) & (np.rint(d[:, :, 8]).astype(np.int64)[:, :, None] == was["fix_own"][r[m]][:, None])
        j, w = same.argmax(-1), np.arange(len(m))[:, None]
        vd, vd0 = d[:, :, 2:4] * B_VEL, was["fix_vel"][r[m]][w, j]
        nd, nd0 = np.linalg.norm(vd, axis=-1), np.linalg.norm(vd0, axis=-1)
        back = was["fix_phase"][r[m]][w, j] == BACK
        hit = same.any(-1) & (d[:, :, 9] <= 0.5) & (d[:, :, 10] <= 0.5) & ((vd * vd0).sum(-1) < TURN_COS * nd * nd0) & np.where(back, (nd > 1.2 * nd0) & (nd > 15.0), (nd > KEEPS * nd0) & (nd > 0.94 * DISC_BASE_SPEED_LIMIT))
        g, k = np.nonzero(hit)
        if g.size:
            far = np.where((slash & armed & here)[m[g]], np.linalg.norm(pos[m[g]] - d[g, k, None, :2] * wh[r[m[g]]][:, None], axis=-1), 1e9)
            q = far.argmin(-1)
            ok = far[np.arange(g.size), q] < PARRY_REACH
            disc[m[g[ok]], q[ok]] = True
        w0 = wh[r[m]][:, None]
        at0, vd0, o = d0[m, :, :2] * w0, d0[m, :, 2:4] * B_VEL, np.clip(own0[m], 0, 5)
        still = ((d[:, :, 6] > 0.5)[:, :, None] & (np.abs(d[:, :, 11][:, :, None] - was["disc_prev_tag"][r[m]][:, None]) < 1e-4)).any(1)
        back_in_hand = was["disc_prev_present"][r[m]] & (own0[m] >= 0) & ~still & armed[m[:, None], o] & ~armed0[m[:, None], o]
        back_in_hand &= stun[m[:, None], o] & ~stun0[m[:, None], o]  # only a disc that was just parried stuns who catches it
        g, k = np.nonzero(back_in_hand)
        if g.size:
            to = pos0[m[g]] - at0[g, k][:, None]
            far = np.where((slash & armed & here)[m[g]] & (np.arange(6) != o[g, k][:, None]) & ((to * vd0[g, k][:, None]).sum(-1) > 0), np.linalg.norm(to, axis=-1), 1e9)
            q = far.argmin(-1)
            ok = far[np.arange(g.size), q] < GONE_REACH
            disc[m[g[ok]], q[ok]] = True
    parry = (blade | disc) & ~told
    fix.since[r] = np.where(parry, 0.0, fix.since[r])  # `_clash` waits for the next swing from here

    lunge = ((v - v0) * face).sum(-1)
    hidden = old_enough & slash & slash0 & armed & armed0 & ~stun & ~parry & ~told & (cd0 * SLASH_CD_S <= 1.5 * ticks / 60.0 + 1e-4) & (lunge > JUMP)

    water = ~stun & (elap0 >= 0.45) & ((v * v0).sum(-1) < -0.7 * n * n0) & (n < 4.9) & (n0 > 8.0)
    came = np.linalg.norm(pos - pos0 + ((raw[:, :2] - was["self_hist"][r, 0, :2]) * wh[r] / 2)[:, None], axis=-1)
    both = old_enough & slash & ~slash0 & ~dash & ~dash0 & ~stun & ~stun0 & (n > 20.0) & (came > FLASH[0] * ticks / 2) & (came < FLASH[1] * ticks / 2) & (cdd0 * DASH_CD_S <= 1.5 * ticks / 60.0)
    cut = old_enough & dash0 & ((slash & ~dash) | (water & ~slash))
    now = np.where(mine, fe.self_dash_cd[r][:, None], fe.opp_dash_cd[r])
    run = dash & ~stun & here
    ram = run & (n < RAM_V) & (near & (stun & ~stun0 & ~dash0)[:, None] & seen[:, None]).any(-1)
    into = DASH_CD_S * (1.0 - now) + (1.0 - (n > 0.01)) / 60.0  # how long it had run by then; pushed on for a tick already if it moves
    room = np.where(ram, np.maximum(RAM_S - into, 0.0), np.where(run & ~dash0, 0.0, fe.rammed[r]))
    fe.rammed[r] = room
    left = (CUT_S + room - np.where(dash, 0.0, (ticks - 1.0) / 60.0)) / DASH_CD_S

    aim = np.where(here & (x[:, :, 10] > 0.5), 1.0 + x[:, :, 11], 0.0).astype(np.float32)
    aim0 = fe.aimed[r]
    fe.aimed[r] = aim
    tap = old_enough & armed & armed0 & (aim0 > 0) & (aim < aim0 - 1e-3) & ~(dash | dash0 | stun | stun0 | slash | slash0)

    slot = np.full((R, 6), -1)
    slot[a, p] = s
    col = np.where(mine, at[0], at[1] + slot * at[2])

    def put(rows, new, my, his, c):
        b, q = np.nonzero(rows)
        y = new[b, q].astype(np.float32)
        own = mine[b, q]
        getattr(fe, my)[r[b[own]]] = y[own]
        getattr(fe, his)[r[b[~own]], q[~own]] = y[~own]
        out[r[b], col[b, q] + c] = y

    put(both | cut & (now > left), np.where(both, left - room / DASH_CD_S, left), "self_dash_cd", "opp_dash_cd", 0)
    put(parry | hidden | tap, np.where(parry, fix.PARRY, np.where(hidden, 1.0, fix.CATCH)), "self_slash_cd", "opp_slash_cd", 1)
    put(ram & (into < RAM_S), (RAM_S + (n > 0.01) / 60.0) / DASH_DUR_S, "self_dash_elap", "opp_dash_elap", 2)
    put(hidden, np.full((R, 6), fe.dt_dec / SLASH_DUR_S), "self_slash_elap", "opp_slash_elap", 3)
