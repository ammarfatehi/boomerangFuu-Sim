"""D78: moment-to-moment expert manager (submission bot, obs v2).

Every DECIDE ticks (0.1 s) a small MLP picks which expert's action we execute: the RL net (D71), MickBot
(aggressive / parry) or Juker (bait and punish). All experts are fed every tick ("shadow feeding"), so each is
ready to take over with valid trackers:
  * Mick is not run separately: Juker runs MickBot's decision first on its own state and only then overrides it,
    so the tapped MickBot output IS what a standalone MickBot would play (checked in test_manager.py).
  * Mick / Juker infer two things from their own previous outputs: `last_stick` (a slash lunges along the previous
    tick's stick, so Mick aims a tick before swinging) and `slam_until` (Mick decided a slam dash and follows it
    with a slash). After every tick both are corrected to what was actually executed (`ExpertBank.commit`).
  * The net keeps no state derived from its own outputs (frame stack + cooldowns come from obs flags).
Switching: a switch needs the active expert held >= MIN_HOLD ticks (0.25 s), and is blocked while we are
mid-slash, mid-dash or winding up a throw (interrupt mask). Both are action masks on the policy output.
"""
from __future__ import annotations

import math
import os
import zlib
from pathlib import Path

import numpy as np

from allen_bot.juker import Juker
from allen_bot.mickbot import DASH_CD, MickBot, P_VEL
from allen_bot.style import N_STATS, StyleTracker

HERE = Path(__file__).resolve().parent
DEFAULT_NET = str(HERE / "d73.npz")  # league r3 final, shipped with the package
DEFAULT_POLICY = HERE / "manager.npz"
EXPERTS = ("net", "mick", "juker")
NE = len(EXPERTS)
DECIDE = 6
MIN_HOLD = 15
DT = 1.0 / 60.0
TIMEOUT_TICKS = 5390
SLASH_CD = 0.66


class _MickTap(MickBot):
    """Sits between Juker and MickBot in the MRO: records MickBot's own output before Juker overrides it."""

    def act(self, obs):
        a = MickBot.act(self, obs)
        self.mick_a = np.asarray(a, np.float32).copy()
        self.mick_why = getattr(self, "why", "")
        self.mick_stick = self.last_stick.copy()  # before Juker's override touches it
        return a


class JukerTap(Juker, _MickTap):
    pass


def _net_cls():
    from allen_bot.submission_v2 import AllenBotV2

    class NetTap(AllenBotV2):
        """AllenBotV2 that keeps the last logits (policy entropy / confidence for the manager)."""

        def _decide(self, obs):
            from allen_bot.submission_v2 import DIRS, NVEC
            lg = self.logits(obs)
            self.ent, self.pmax = [], []
            out = []
            for l, n in zip(lg, NVEC):
                z = l - l.max()
                p = np.exp(z)
                p /= p.sum()
                self.ent.append(float(-(p * np.log(p + 1e-9)).sum() / math.log(n)))
                self.pmax.append(float(p.max()))
                if self.greedy:
                    out.append(int(np.argmax(l)))
                else:
                    zz = l / self.temperature
                    q = np.exp(zz - zz.max())
                    cdf = np.cumsum(q)
                    out.append(min(int(np.searchsorted(cdf, self.rng.random() * cdf[-1], side="right")), n - 1))
            a = np.zeros(5, dtype=np.float32)
            a[0:2] = DIRS[out[0]]
            a[2:5] = out[1:4]
            return a

    return NetTap


def _clip(a):
    a = np.nan_to_num(np.asarray(a, np.float32).reshape(-1), nan=0.0, posinf=1.0, neginf=-1.0)
    if a.shape[0] != 5:
        a = np.zeros(5, np.float32)
    return np.clip(a, [-1, -1, 0, 0, 0], [1, 1, 1, 1, 1]).astype(np.float32)


class ExpertBank:
    def __init__(self, net_weights: str | None = None, seed: int = 0):
        w = net_weights or DEFAULT_NET
        if not os.path.exists(w):
            w = os.path.expanduser("~/juker/d71.npz")
        if not os.path.exists(w):
            w = str(HERE / "weights_v2.npz")
        self.net = _net_cls()(weights_path=w, seed=seed)
        self.net.ent, self.net.pmax = [0.5] * 4, [0.5] * 4
        self.juk = JukerTap(seed=seed)
        self.prop = {n: np.zeros(5, np.float32) for n in EXPERTS}

    def reset(self, seed=None):
        self.net.reset()
        self.juk.reset(seed)

    def on_round_start(self, mi):
        self.net.on_round_start(mi)
        self.juk.on_round_start(mi)

    def observe_map(self, ms):
        self.net.observe_map(ms)
        self.juk.observe_map(ms)

    def step(self, o, net: bool = True, juk: bool = True):
        """The selected experts act on this tick's obs (juk -> Juker and the Mick tapped out of it)."""
        self._slam0 = (self.juk.slam_until, self.juk.slam_pid)
        if juk:
            self.prop["juker"] = _clip(self.juk.act(o))
            self.prop["mick"] = _clip(self.juk.mick_a)
        if net:
            self.prop["net"] = _clip(self.net.act(o))
        return self.prop

    def commit(self, a, chosen: str):
        """Correct Mick's self-output-derived state to the executed action `a`. Mick and Juker share one object:
        when Juker plays, its own updates are exactly a standalone Juker's (nothing to fix); when Mick plays,
        `last_stick` goes back to Mick's own value (Juker's override wrote over it); when the net plays, it is the
        executed stick, and a slam Mick planned but the net did not dash is cancelled."""
        j = self.juk
        if chosen == "juker":
            return
        if chosen == "mick":
            j.last_stick = j.mick_stick.copy()
            return
        if float(np.linalg.norm(a[0:2])) > 1e-6:
            j.last_stick = np.asarray(a[0:2], np.float32).copy()
        if j.slam_until != self._slam0[0] and a[3] < 0.5:
            j.slam_until, j.slam_pid = self._slam0


# ---------------------------------------------------------------------------------------------- manager obs
MICK_HIT = {"2s. SLAM SLASH", "2a. COMBO SLASH", "2. KILL SLASH", "3. SLAM"}
MICK_PARRY = {"1. PARRY / DODGE", "1b. COUNTER", "1c1. SWING BACK", "1d. HOLD SLASH", "1a. RECALL PARRY", "5. MEET SWING"}
JUKER_MODES = ("J. EVADE", "J. RETREAT", "J. PUNISH", "J. BAIT", "J. HOLD")
GEO_DIM, STYLE_DIM, OUT_DIM, INT_DIM, CUR_DIM, FFA_DIM, CTX_DIM = 18, 3 * N_STATS, 2 * NE, 2 + len(JUKER_MODES) + 1 + 3 + NE, NE + 2, 5, 2
OBS_DIM = GEO_DIM + STYLE_DIM + OUT_DIM + INT_DIM + CUR_DIM + FFA_DIM + CTX_DIM
CUR_START = GEO_DIM + STYLE_DIM + OUT_DIM + INT_DIM  # current-expert one-hot inside the obs


def _n(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.zeros_like(v)


def _differs(a, b):
    sa, sb = a[0:2], b[0:2]
    if float(np.linalg.norm(sa)) > 1e-6 and float(np.linalg.norm(sb)) > 1e-6:
        if float(np.dot(_n(sa), _n(sb))) < 0.5:
            return 1.0
    return float(bool(np.any((a[2:5] > 0.5) != (b[2:5] > 0.5))))


def build_obs(o, size, t_round, bank: ExpertBank, style: StyleTracker, outc: np.ndarray, cur: int, since: int,
              can_switch: bool, score_diff: float, n0: int) -> np.ndarray:
    """Compact manager observation (OBS_DIM floats). `outc`: (NE, 2) usage-weighted wins / losses this match."""
    j = bank.juk
    t = j.t
    E = o[15:95].reshape(5, 16)
    ens = [k for k in range(5) if E[k, 4] > 0.5]
    geo = np.zeros(GEO_DIM, np.float32)
    ffa = np.zeros(FFA_DIM, np.float32)
    pid = None
    my_face = o[4:6]
    if ens:
        k = ens[0]
        pid = int(round(E[k, 15]))
        rel = E[k, 0:2] * size
        d = float(np.linalg.norm(rel))
        u = _n(rel)
        v = E[k, 2:4] * P_VEL
        e_sl = max(0.0, j.e_ready.get(pid, -9.0) - t)
        e_da = max(0.0, DASH_CD - (t - j.e_dash_t.get(pid, -9.0)))
        geo[0:12] = [min(d, 30.0) / 10.0, float(np.dot(my_face, u)), float(my_face[0] * u[1] - my_face[1] * u[0]),
                     float(np.dot(E[k, 5:7], -u)), -float(np.dot(v, u)) / 8.46, e_sl / SLASH_CD, e_da / DASH_CD,
                     E[k, 7], E[k, 8], E[k, 10], E[k, 11], E[k, 12]]
        if len(ens) > 1:
            k2 = ens[1]
            rel2 = E[k2, 0:2] * size
            ffa[1] = min(float(np.linalg.norm(rel2)), 30.0) / 10.0
            ffa[2] = float(np.dot(u, _n(rel2)))
            # is my nearest enemy busy with someone else (another enemy nearer to it than I am)?
            dd = min(float(np.linalg.norm((E[q, 0:2] - E[k, 0:2]) * size)) for q in ens[1:])
            ffa[3] = float(dd < d and dd < 5.0)
        ffa[4] = sum(1 for q in ens if float(np.linalg.norm(E[q, 0:2] * size)) < 8.0) / 5.0
    else:
        geo[0] = 3.0
    my_sl = max(0.0, j.my_ready - t)
    my_da = max(0.0, DASH_CD - (t - j.my_dash_t))
    # lethal enemy discs: min distance of one closing on us
    D = o[95:239].reshape(12, 12)
    dmin = 9.0
    for q in range(12):
        if D[q, 6] > 0.5 and D[q, 7] < 0.5 and D[q, 10] < 0.5:
            p = D[q, 0:2] * size
            vv = D[q, 2:4] * 38.4484
            if float(np.linalg.norm(vv)) > 5.6961 and float(np.dot(vv, -p)) > 0:
                dmin = min(dmin, float(np.linalg.norm(p)))
    geo[12:18] = [my_sl / SLASH_CD, my_da / DASH_CD, o[6], dmin / 9.0, min(t_round, 90.0) / 90.0, o[275]]
    ffa[0] = float(np.clip(o[276], 0, 6)) / 6.0
    sty = style.ema_feats(pid)
    oc = np.log1p(outc.reshape(-1)).astype(np.float32)
    mw = getattr(j, "mick_why", "")
    jw = getattr(j, "why", "")
    jm = [float(jw.startswith(m)) for m in JUKER_MODES]
    ent = bank.net.ent
    cur_a = bank.prop[EXPERTS[cur]]
    dis = [_differs(bank.prop[n], cur_a) for n in EXPERTS]
    intents = np.array([float(mw in MICK_HIT), float(mw in MICK_PARRY)] + jm + [float(sum(jm) == 0)]
                       + [float(np.mean(ent)), float(ent[0]), float(bank.net.pmax[0])] + dis, np.float32)
    curv = np.zeros(CUR_DIM, np.float32)
    curv[cur] = 1.0
    curv[NE] = min(since, 120) / 60.0
    curv[NE + 1] = float(can_switch)
    ctx = np.array([score_diff / 3.0, min(n0, 5) / 5.0], np.float32)  # inferred duel score diff, opponents at start
    return np.concatenate([geo, sty, oc, intents, curv, ffa, ctx]).astype(np.float32)


class MLP:
    """numpy MLP policy: x -> (x - mu) / sd -> tanh layers -> NE logits."""

    def __init__(self, path):
        with np.load(path) as w:
            self.w = {k: w[k].astype(np.float32) for k in w.files}

    def logits(self, x):
        w = self.w
        h = (x - w["mu"]) / w["sd"]
        i = 0
        while f"W{i + 1}" in w:
            h = np.tanh(h @ w[f"W{i}"] + w[f"b{i}"])
            i += 1
        out = h @ w[f"W{i}"] + w[f"b{i}"]
        if "stick" in w:  # learned bonus for keeping the current expert
            out = out + w["stick"] * x[CUR_START:CUR_START + NE]
        return out


def masked(logits, cur, can_switch):
    lg = np.array(logits, np.float64)
    if not can_switch:
        m = np.full(NE, -1e9)
        m[cur] = 0.0
        lg = lg + m
    return lg


class Manager:
    """Submission bot. policy: path to manager.npz (MLP). fixed: play one expert (debug / baselines).
    For training, `chooser` (callable(obs_vec, cur, can_switch) -> expert index) replaces the MLP."""
    obs_version = 2

    def __init__(self, policy: str | None = None, weights: str | None = None, seed: int = 0, fixed: str | None = None,
                 sample: bool = False, first_to: int = 3, ffa_rounds: int = 5, chooser=None) -> None:
        from allen_bot.selector import OutcomeModel
        self.bank = ExpertBank(weights, seed)
        p = policy or str(DEFAULT_POLICY)
        self.pi = MLP(p) if (fixed is None and chooser is None and os.path.exists(p)) else None
        self.fixed = EXPERTS.index(fixed) if fixed else None
        self.sample = bool(sample)
        self.chooser = chooser
        self.seed = int(seed)
        self.first_to, self.ffa_rounds = int(first_to), int(ffa_rounds)
        self.om = OutcomeModel()
        self.style = StyleTracker()
        self.size = np.array([32.0, 32.0], np.float32)
        self.arena_key = None
        self.matches = 0
        self.usage_log: list = []
        self._new_match(None, None)
        self._round_reset()

    # ------------------------------------------------------------------ match bookkeeping (as selector.Selector)
    def _new_match(self, arena_key, n_opp):
        self.m_arena, self.m_nopp = arena_key, n_opp
        self.m_rounds = 0
        self.W = self.L = 0
        self.outc = np.zeros((NE, 2), np.float32)
        self.style.reset_match()
        self.matches += 1

    def _round_reset(self):
        self.n_acts = 0
        self.prev = self.last = None
        self.cur = self.fixed if self.fixed is not None else 1  # opening expert: Mick (maximin, D77)
        self.since = 10**6
        self.n_opp0 = None
        self.usage = np.zeros(NE)
        self.x = None
        self.rng = np.random.default_rng(zlib.crc32(repr((self.round_seed if hasattr(self, "round_seed") else None,
                                                           self.seed, self.matches, self.m_rounds)).encode()))
        self.style.new_round()

    def _close_round(self):
        if self.n_acts < 90:
            if self.n_acts:
                self._round_reset()
            return
        o = self.last
        n0 = max(int(self.n_opp0 or 1), 1)
        k = int(round(float(np.clip(o[276], 0, 6)))) - 1
        if self.n_acts >= TIMEOUT_TICKS - 5:
            r, p_died = (0.5 if n0 == 1 else 1.0 - 0.5 * k / n0), None
        elif k >= 2:
            r, p_died = (n0 - k) / n0, 1.0
        elif k <= 0:
            r, p_died = 1.0, 0.0
        else:
            p_died = self.om.p_died(self.prev, o, self.size)
            r = 1.0 - p_died / n0
        f = self.usage / max(self.usage.sum(), 1.0)
        self.outc[:, 0] += f * r
        self.outc[:, 1] += f * (1 - r)
        if n0 == 1 and p_died is not None:
            if p_died >= 0.5:
                self.L += 1
            else:
                self.W += 1
        self.m_rounds += 1
        self.usage_log.append((self.matches, self.usage.astype(int).tolist(), round(float(r), 3)))
        del self.usage_log[:-64]
        self._round_reset()

    def _begin_round(self, o):
        n_opp = max(int(round(float(np.clip(o[276], 0, 6)))) - 1, 1)
        new = (self.m_rounds > 0 and (
            (self.arena_key is not None and self.m_arena is not None and self.arena_key != self.m_arena)
            or n_opp != self.m_nopp
            or (n_opp == 1 and (max(self.W, self.L) >= self.first_to or self.m_rounds >= 2 * self.first_to - 1 + 4))
            or (n_opp > 1 and self.m_rounds >= self.ffa_rounds)))
        if new:
            self._new_match(self.arena_key, n_opp)
            self.style.new_round()
        else:
            self.m_arena = self.arena_key if self.m_arena is None else self.m_arena
            self.m_nopp = n_opp
        self.n_opp0 = n_opp

    # ------------------------------------------------------------------ hooks
    def reset(self, seed: int | None = None) -> None:
        self._close_round()
        self.round_seed = seed
        self.bank.reset(seed)
        self._round_reset()

    def on_round_start(self, map_info: dict) -> None:
        self._close_round()
        if isinstance(map_info, dict):
            if map_info.get("size") is not None:
                self.size = np.asarray(map_info["size"], np.float32).reshape(2)
            aid = map_info.get("arena_id")
            if not isinstance(aid, str):
                aid = zlib.crc32(repr((map_info.get("bounds"), len(map_info.get("solid_walls") or []))).encode())
            self.arena_key = aid
        self.bank.on_round_start(map_info)

    def observe_map(self, map_state: dict) -> None:
        self.bank.observe_map(map_state)

    def can_switch(self, o) -> bool:
        busy = o[9] > 0.5 or o[10] > 0.5 or o[7] > 0.5 or o[8] > 0.0  # dashing, slashing, throw wind-up
        return self.since >= MIN_HOLD and not busy

    def manager_obs(self, o):
        return build_obs(o, self.size, self.n_acts / 60.0, self.bank, self.style, self.outc, self.cur,
                         min(self.since, 10**4), self.can_switch(o), float(self.W - self.L), int(self.n_opp0 or 1))

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.nan_to_num(np.asarray(obs, np.float32).reshape(-1))
        if self.n_acts == 0:
            self._begin_round(o)
        self.n_acts += 1
        self.prev, self.last = self.last, o
        self.style.update(o, self.size, self.n_acts / 60.0)
        prop = self.bank.step(o)
        if (self.n_acts - 1) % DECIDE == 0 and self.fixed is None:
            cs = self.can_switch(o)
            self.x = self.manager_obs(o)
            if self.chooser is not None:
                nxt = int(self.chooser(self.x, self.cur, cs))
            elif self.pi is not None:
                lg = masked(self.pi.logits(self.x), self.cur, cs)
                if self.sample:
                    p = np.exp(lg - lg.max())
                    p /= p.sum()
                    nxt = int(self.rng.choice(NE, p=p))
                else:
                    nxt = int(np.argmax(lg))
            else:
                nxt = self.cur
            if nxt != self.cur and cs:
                self.cur, self.since = nxt, 0
        self.since += 1
        self.usage[self.cur] += 1
        a = prop[EXPERTS[self.cur]]
        self.bank.commit(a, EXPERTS[self.cur])
        return a.copy()

    def debug_state(self):
        return dict(matches=self.matches, W=self.W, L=self.L, outc=self.outc.round(2).tolist(), log=self.usage_log[-12:])
