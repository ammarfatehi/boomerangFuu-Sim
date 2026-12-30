"""D119: what the throw button is doing, and which discs are being recalled (--recall-feats).

Holding the throw button without a disc in hand pulls our disc back. Obs v2 says only that a disc is "returning", which is
also true of every disc on its normal way home, so a net without memory could not tell. And a recall does nothing for its
first ~0.22 s (sim.rs CalculateRetrieve: pull = 1 - (1 - t/4 s)^4 - 0.2, at least 0), so trying it for one decision shows nothing.

Ours is exact (we know our own button). An enemy's is an estimate: whoever recalls cannot walk, so "no disc in hand, its own
disc out, sliding to a stop or standing", and its disc speeds up towards it. The same class runs in training (M rows) and in the submission (1).

A held button can also be dead until it is let go: after a dash or stun, when the recalled disc arrives, or when the disc
being charged is lost.

Per row: button (5) held, seconds held, pulling strength, recalling, dead | per enemy (2) recalling?, seconds of it
         | per disc (2) its owner recalls it, acceleration towards its owner.
"""
from __future__ import annotations

import os

import numpy as np

from allen_bot.aimbot import B_VEL, N_DISC, N_ENEMY, P_VEL, V2_DISC_OFF, V2_DISC_W, V2_ENEMY_OFF, V2_ENEMY_W

REC_ME, REC_OPP, REC_DISC = 5, 2, 2
REC_W = REC_ME + N_ENEMY * REC_OPP + N_DISC * REC_DISC
RAMP_S = 4.0  # config.rs default_retrieve_charge_dur
DRAG = 11.0  # constants.movement.drag: nobody walking = only drag slows them, by the same factor every tick
COAST_U = 0.2  # units/s off that
SEE, SURE_S = 0.03, 0.36  # a pull this strong is one (.03: no more false alarms than .08, seen a tenth of a second sooner); after this long it must show


DASH_W = 8 * 5 + 2  # D175: after these, where each dash would end (dashahead.py)

SEER_W = 23  # D178: what the separate net says (seer.py); not part of the inputs, the net asks it itself
DASH_FIT = bool(int(os.environ.get("ALLEN_DASH_FIT", "1")))  # D204: per place, does a dash there fall short, fit or overshoot; 0 = to load a net with places from before
GOAL_W = 72 + 13 * DASH_FIT  # D177, D182: last of all, the places to walk to (goals.py)


def split_rec(obs_dim: int) -> tuple[int, bool]:
    """Input width -> (width without these inputs, are they there)."""
    from allen_bot.features import TOTAL_FEAT_DIM_PATH
    x = obs_dim - TOTAL_FEAT_DIM_PATH - REC_W
    return (TOTAL_FEAT_DIM_PATH, True) if x in (0, DASH_W, GOAL_W, DASH_W + GOAL_W) else (obs_dim, False)


def pull(t: np.ndarray) -> np.ndarray:
    """Seconds recalled -> share of full pull, 0 .. 0.8."""
    return np.clip(0.8 - (1.0 - np.minimum(t / RAMP_S, 1.0)) ** 4, 0.0, 1.0)


class RecallTracker:
    fast = None  # training: the same in Rust (fastinputs.py)

    def __init__(self, n: int, dt: float) -> None:
        self.M, self.dt = int(n), float(dt)
        self.t_held = np.zeros(self.M, np.float32)
        self.t_rec = np.zeros(self.M, np.float32)
        self.dead = np.zeros(self.M, bool)
        self.was = np.zeros((self.M, 2), bool)
        self.aimed = np.zeros(self.M, bool)  # this hold has charged a disc
        self.opp_t = np.zeros((self.M, 6), np.float32)  # by player id
        self.no = np.zeros((self.M, 6), bool)  # D148: stands still, but its disc shows no pull
        self.opp_v = np.zeros((self.M, 6, 2), np.float32)

    def reset(self, mask: np.ndarray | None = None) -> None:
        m = slice(None) if mask is None else np.asarray(mask, bool)
        self.t_held[m] = self.t_rec[m] = 0.0
        self.dead[m] = self.aimed[m] = False
        self.was[m] = False
        self.opp_t[m] = 0.0
        self.no[m] = False
        self.opp_v[m] = 0.0

    def update(self, raw: np.ndarray, held: np.ndarray, wh: np.ndarray, alive: np.ndarray | None = None, fix=None) -> np.ndarray:
        """Once per decision: raw obs (M, 269), was the button held during the last decision (M,), arena size (M, 2)."""
        if self.fast is not None:
            return self.fast.update(raw, held, wh, alive)
        M, dt = self.M, self.dt
        live = np.ones(M, bool) if alive is None else np.asarray(alive, bool)
        held = np.asarray(held, bool) & live
        d = raw[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(M, N_DISC, V2_DISC_W)
        e = raw[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(M, N_ENEMY, V2_ENEMY_W)
        here, mine = d[:, :, 6] > 0.5, d[:, :, 7] > 0.5
        owner = np.where(here, np.rint(d[:, :, 8]), -1).astype(np.int64)

        hand, fall = raw[:, 6] > 0.5, raw[:, 12] > 0.5
        busy = (raw[:, 9] > 0.5) | (raw[:, 10] > 0.5)  # dashing or slashing: a recall does not start or grow meanwhile
        now = np.stack([raw[:, 9] > 0.5, raw[:, 11] > 0.5], -1)
        stop = (now & ~self.was).any(-1)  # a dash or stun that began while the button was down
        self.was = now
        self.dead = held & (self.dead | stop | (hand & (self.t_rec > 0)) | (~hand & self.aimed))
        rec = held & ~self.dead & ~hand & ~fall & (here & mine).any(1) & (~busy | (self.t_rec > 0))
        self.aimed = held & ~self.dead & hand
        self.t_held = np.where(held, self.t_held + dt, 0.0).astype(np.float32)
        self.t_rec = np.where(rec, self.t_rec + dt * ~busy, 0.0).astype(np.float32)
        me = np.stack([held, np.minimum(self.t_held, 1.0), pull(self.t_rec), rec, self.dead], -1).astype(np.float32)

        ok = (e[:, :, 4] > 0.5) & live[:, None]
        pid = np.clip(np.rint(e[:, :, 14]).astype(np.int64), 0, 5)
        has_out = (owner[:, None, :] == pid[:, :, None]).any(-1)
        v = e[:, :, 2:4] * P_VEL
        keep = (1.0 - DRAG / 60.0) ** round(dt * 60)
        still = np.linalg.norm(v - keep * self.opp_v[np.arange(M)[:, None], pid], axis=-1) < COAST_U
        rows = np.arange(M)[:, None]
        still = np.where(e[:, :, 11] > 0.5, self.opp_t[rows, pid] > 0, still)  # a slash neither starts nor ends one, but it shoves them
        r = ok & has_out & still & (e[:, :, 7] < 0.5) & (e[:, :, 10] < 0.5) & (e[:, :, 12] < 0.5) & (e[:, :, 13] < 0.5)  # not dashing, stunned, falling
        t = np.where(r, self.opp_t[rows, pid] + dt, 0.0).astype(np.float32)
        if fix is not None:  # D148: the pull on its discs shows it, also while it is shoved, stunned or slashing
            can, p = fix.pull_ok[rows, pid] & ok & has_out, fix.pull[rows, pid]
            yes = can & (p > SEE)
            no = r & (self.no[rows, pid] | (can & (p < 0.5 * SEE) & (t > SURE_S)))
            r = (r & ~no) | yes
            t = np.where(yes, np.maximum(RAMP_S * (1.0 - np.clip(0.8 - p, 0.0, 1.0) ** 0.25), dt), np.where(r, t, 0.0)).astype(np.float32)
            a, b = np.nonzero(ok); self.no[:] = False; self.no[a, pid[a, b]] = (no & ~yes)[a, b]  # an empty slot has id 0 too: it wiped the note about player 0 (D243)
        new = np.zeros((M, 6), np.float32)
        mi, si = np.nonzero(ok)
        new[mi, pid[mi, si]] = t[mi, si]
        self.opp_t = new
        self.opp_v = np.zeros((M, 6, 2), np.float32)
        self.opp_v[mi, pid[mi, si]] = v[mi, si]
        opp = np.stack([r, np.minimum(t, 1.0)], -1).astype(np.float32)

        # discs: does its owner recall it, and how hard does it speed up towards that owner
        opos, orec, ook = np.zeros((M, 7, 2), np.float32), np.zeros((M, 7), bool), np.zeros((M, 7), bool)  # 6 = nobody
        opos[mi, pid[mi, si]], orec[mi, pid[mi, si]], ook[mi, pid[mi, si]] = e[mi, si, :2], r[mi, si], True
        o = np.where((owner >= 0) & (owner < 6), owner, 6)
        to = np.where(mine[:, :, None], 0.0, opos[rows, o]) - d[:, :, :2]
        to = to * wh[:, None, :]
        to /= np.maximum(np.linalg.norm(to, axis=-1, keepdims=True), 1e-5)
        known = here & (mine | ook[rows, o]) & live[:, None]
        acc = np.clip((d[:, :, 4:6] * to).sum(-1) * B_VEL / 2.0, -2.0, 2.0) * known  # units/s gained per tick, halved
        flag = np.where(mine, rec[:, None], orec[rows, o]) & known
        disc = np.stack([flag, acc], -1).astype(np.float32)
        return np.concatenate([me * live[:, None], opp.reshape(M, -1), disc.reshape(M, -1)], -1)
