"""D79: Bayesian Policy Reuse selector over the experts {net (D71), mick, juker} (obs v2 submission bot).

Belief over the opponent's type T in {net, mick, juker, unknown} (log space, reset per match; match boundaries as
D77 / manager.Manager). Evidence:
  * style: every STEP ticks of combat, the style classifier (bpr_model.npz: logistic regression on
    style.StyleTracker features of the nearest enemy, see bpr_fit.py) on a sliding window of the last WINDOW s
    gives P(T | behaviour); a diagonal-Gaussian density flags behaviour unlike every known type (-> unknown).
  * outcome: at round end, P(round result | expert played, T) from the measured round-win table PERF (D77).
Two belief modes:
  * forget=False ("plain BPR"): the round's style evidence enters the match belief once, at round end; inside a
    round the current window's evidence is added on top (not committed).
  * forget=True (BPR+-style, for opponents that change style): every step the belief decays towards the prior
    with half-life HALF s of combat and the window evidence is added; outcome evidence decays the same way.
    Change detection: if the MAP type is confident but the window says it is unlikely twice in a row, the belief
    resets to the prior (-> Mick until confident again).
Policy (duels, two arms; D79 review): Mick is the default everywhere (maximin: worst ~.46; Juker is 0.00 vs Mick
and ~.02 vs early-swing committers). Juker only while P(net type) >= p_juker (hysteresis: back to Mick below
p_back), never when the unknown mass > 0.5. Outcome veto: a round lost (or a death) with Juker in control raises
the bar to p_juker2 for the rest of the match; a second Juker loss bans Juker for the match. The D71 net is not run
in duels (it only adds value vs Mick-type, .54 vs .47, inside the noise) -> one expert call per tick (Juker, with
Mick tapped out of it). Mid-round handover (midround=True) at STEP checkpoints while we are not dashing/slashing.
FFA (3+ players, scored by kills): a fixed expert, `ffa` (default the net), picked by measured kills per game.
All experts are shadow-fed every tick (manager.ExpertBank).
"""
from __future__ import annotations

import os
import zlib
from pathlib import Path

import numpy as np

from allen_bot.manager import EXPERTS, NE, ExpertBank, TIMEOUT_TICKS
OBSERVERS = ["d71", "mick", "juker"]  # = allen_bot.recog.OBSERVERS (inlined: recog is eval-only, not shipped)
from allen_bot.style import N_STATS, PRIOR as SPRIOR, STATS, StyleTracker

HERE = Path(__file__).resolve().parent
MODEL = HERE / "bpr_model.npz"
TYPES = ("net", "mick", "juker")  # bpr_fit.TYPES order; index 3 = unknown
NT = 4
# P(round win | expert, type): D77 sel_eval matrix (450-750 rounds per cell); net type = mean of d71/d64/d66.
#            type: net    mick   juker
# 2026-12-20 re-measured with the loss-loop Mick (e021835) and the D73 net (league r3 final), 100 first-to-3 matches/cell
PERF = {"net": (0.540, 0.240, 0.200), "mick": (0.770, 0.500, 0.984), "juker": (0.800, 0.016, 0.501)}
PERF_M = np.array([PERF[e] for e in EXPERTS])  # (NE, 3)
LOG_PRIOR = np.log(np.array([0.4, 0.25, 0.25, 0.1]))
STEP = 30
MICK, JUKER, NET = EXPERTS.index("mick"), EXPERTS.index("juker"), EXPERTS.index("net")
COMBAT = 72  # 1.2 s


class StyleModel:
    def __init__(self, path=MODEL):
        with np.load(path) as w:
            self.w = {k: np.asarray(w[k], np.float64) for k in w.files}
        self.thr = float(self.w["ll_thr"])

    def evidence(self, feats, observer: str, p_unknown_hit=0.6, p_unknown_miss=0.05):
        """-> log P(T | window) for T in (net, mick, juker, unknown), minus the training class balance."""
        x = np.concatenate([feats, np.eye(3)[OBSERVERS.index(observer)]])
        w = self.w
        z = (x - w["mu"]) / w["sd"]
        q = z @ w["W"] + w["b"]
        q = np.exp(q - q.max())
        q /= q.sum()
        ll = float((-0.5 * ((z[None] - w["gm"]) / w["gs"]) ** 2 - np.log(w["gs"])).sum(1).max())
        pu = p_unknown_hit if ll < self.thr else p_unknown_miss
        p = np.concatenate([(1 - pu) * q, [pu]])
        return np.log(p + 1e-6), ll


def _wfeats(e, snap):
    """Style features over a window: (sum, cnt) now minus at the snapshot (StyleTracker.round_feats layout)."""
    s = e.sum - snap[0]
    c = e.cnt - snap[1]
    m = np.where(c > 0, s / np.maximum(c, 1), [SPRIOR[k] for k in STATS])
    return np.concatenate([m, np.log1p(c)]).astype(np.float32)


class BPR:
    obs_version = 2

    def __init__(self, weights: str | None = None, seed: int = 0, midround: bool = True, forget: bool = True,
                 half: float = 2.5, window: float = 2.5, temper: float = 0.35, w_out: float = 0.5,
                 p_juker: float = 2.0, p_juker2: float = 2.0, p_back: float = 0.6, p_net: float = 0.8,
                 p_net2: float = 0.95, net_arm: bool = False, vol_guard: bool = True, model: str | None = None,
                 first_to: int = 3, ffa_rounds: int = 5, ffa: str = "mick", ffa_weights: str | None = None, shift: int = 0, shift_order: str = "jn") -> None:
        from allen_bot.selector import OutcomeModel
        self.bank = ExpertBank(ffa_weights or weights, seed)
        from allen_bot.mickbot import MickBot
        self.solo = MickBot(seed=seed)  # plain Mick for rounds where no other expert can be chosen (fast path)
        self.solo_round = False
        self.sm = StyleModel(model or MODEL)
        self.om = OutcomeModel()
        self.style = StyleTracker()
        self.midround, self.forget = bool(midround), bool(forget)
        self.lam = 0.5 ** ((STEP / 60.0) / max(float(half), 1e-3))
        self.win_steps = max(1, int(round(float(window) * 60 / STEP)))
        self.temper, self.w_out = float(temper), float(w_out)
        self.p_juker, self.p_juker2, self.p_back = float(p_juker), float(p_juker2), float(p_back)
        self.p_net, self.p_net2, self.net_arm = float(p_net), float(p_net2), bool(net_arm)
        self.vol_guard = bool(vol_guard)
        self.shift_order = [{"n": NET, "j": JUKER, "m": MICK}[c] for c in ("m" + shift_order)]
        self.shift = int(shift)  # lose-shift: an arm down by this many rounds in the match hands over (0 = off)
        self.first_to, self.ffa_rounds = int(first_to), int(ffa_rounds)
        self.ffa = EXPERTS.index(ffa)
        self.size = np.array([32.0, 32.0], np.float32)
        self.arena_key = None
        self.matches = 0
        self.log: list = []
        self.n_acts = 0
        self._new_match(None, None)
        self._round_reset()

    # ------------------------------------------------------------------ belief
    def _new_match(self, arena_key, n_opp):
        self.m_arena, self.m_nopp = arena_key, n_opp
        self.m_rounds = 0
        self.W = self.L = 0
        self.Lb = LOG_PRIOR.copy()
        self.style.reset_match()
        self.matches += 1
        self.resets = 0
        self.vetoes = 0
        self.vetoes_net = 0
        self.arm_bal = [0, 0, 0]  # rounds won - lost per controlling expert, this match
        self.forced = None
        self.flips = 0  # confident MAP type changes this match (volatility guard)
        self.map_t = None

    def _round_reset(self):
        self.n_acts = 0
        self.prev = self.last = None
        self.n_opp0 = None
        self.usage = np.zeros(NE)
        self.snaps: dict = {}
        self.win_ev = np.zeros(NT)
        self.miss = 0
        self.switches = 0
        self.cur = MICK
        self.net_fed = 0  # ticks the net has been fed this round (lazy: only once it may be chosen)
        self.style.new_round()

    def belief(self):
        L = self.Lb + (0.0 if self.forget else self.win_ev)
        b = np.exp(L - L.max())
        return b / b.sum()

    def want_net(self, b) -> bool:
        """Mick-type opponents (incl. whiffing committers): the net beats Mick there (.52 vs .46 vs Mick,
        .56 vs .25 vs commit:early). Never while a juker-type is plausible (net .07 vs Juker)."""
        if self.forced is not None:
            return self.forced == NET
        if self.volatile():
            return False
        if not self.net_arm or self.vetoes_net >= 2 or b[3] > 0.5:
            return False
        bk = b[:3] / max(b[:3].sum(), 1e-9)
        thr = self.p_net if self.vetoes_net == 0 else self.p_net2
        return bk[1] >= thr and bk[2] < 0.1

    def volatile(self) -> bool:
        """The opponent changes style (2+ confident type flips or change-detection resets this match):
        play Mick, the maximin expert, for the rest of the match (D79: a 3 s style-cycler beat BPR+ .49 vs Mick .89)."""
        return self.vol_guard and (self.flips + self.resets) >= 2

    def _track_flips(self, b):
        bk = b[:3] / max(b[:3].sum(), 1e-9)
        m = int(np.argmax(bk))
        if bk[m] >= 0.85:
            if self.map_t is not None and m != self.map_t:
                self.flips += 1
            self.map_t = m

    def choose(self, b, cur):
        if self.forced is not None:
            return MICK if (self.forced == NET and self.net_fed < 12) else self.forced
        if b[3] > 0.5 or self.volatile():
            return MICK
        bk = b[:3] / max(b[:3].sum(), 1e-9)
        if self.vetoes < 2:
            thr = self.p_juker if self.vetoes == 0 else self.p_juker2
            if (cur == JUKER and bk[0] >= self.p_back) or bk[0] >= thr:
                return JUKER
        if self.want_net(b) and self.net_fed >= 12:
            return NET
        if cur == NET and self.want_net(b) is False and bk[1] >= 0.6 and bk[2] < 0.2 and self.vetoes_net < 2:
            return NET  # hysteresis
        return MICK

    def _step_evidence(self, o):
        E = o[15:95].reshape(5, 16)
        if E[0, 4] < 0.5:
            return
        pid = int(round(E[0, 15]))
        e = self.style.en.get(pid)
        if e is None:
            return
        obs_name = {"net": "d71", "mick": "mick", "juker": "juker"}[EXPERTS[self.cur]]
        S = self.snaps.setdefault(pid, [(np.zeros(N_STATS), np.zeros(N_STATS))])
        S.append((e.sum.copy(), e.cnt.copy()))
        if self.forget:
            lp, _ = self.sm.evidence(_wfeats(e, S[max(0, len(S) - 1 - self.win_steps)]), obs_name)
            b = self.belief()
            mp = int(np.argmax(b[:3]))
            self.miss = self.miss + 1 if (b[mp] > 0.8 and lp[mp] < np.log(0.1)) else 0
            if self.miss >= 2:  # change detected: back to the prior (-> Mick)
                self.Lb = LOG_PRIOR.copy()
                self.miss = 0
                self.resets += 1
            self.Lb = LOG_PRIOR + self.lam * (self.Lb - LOG_PRIOR) + self.temper * lp
            self._track_flips(self.belief())
        else:
            lp, _ = self.sm.evidence(_wfeats(e, S[0]), obs_name)
            self.win_ev = self.temper * 2.0 * lp

    # ------------------------------------------------------------------ rounds / matches
    def _close_round(self):
        if self.n_acts < 90:
            if self.n_acts:
                self._round_reset()
            return
        o = self.last
        n0 = max(int(self.n_opp0 or 1), 1)
        k = int(round(float(np.clip(o[276], 0, 6)))) - 1
        if self.n_acts >= TIMEOUT_TICKS - 5:
            r, p_died = 0.5, None
        elif k >= 2:
            r, p_died = (n0 - k) / n0, 1.0
        elif k <= 0:
            r, p_died = 1.0, 0.0
        else:
            p_died = self.om.p_died(self.prev, o, self.size)
            r = 1.0 - p_died / n0
        if n0 == 1:
            if not self.forget:
                self.Lb = self.Lb + self.win_ev
            e = int(np.argmax(self.usage))
            p = PERF_M[e]
            lo = np.log(np.clip(r * p + (1 - r) * (1 - p), 1e-3, 1))
            self.Lb = self.Lb + self.w_out * np.concatenate([lo, [np.log(0.5)]])
            if self.forget:
                self.Lb = LOG_PRIOR + self.lam ** 4 * (self.Lb - LOG_PRIOR)  # old outcomes decay too
            if p_died is not None:
                if p_died >= 0.5:
                    self.L += 1
                    if self.cur == JUKER:  # veto: lost with Juker in control
                        self.vetoes += 1
                    elif self.cur == NET:
                        self.vetoes_net += 1
                else:
                    self.W += 1
                self.arm_bal[e] += -1 if p_died >= 0.5 else 1
                if self.shift and self.arm_bal[e] <= -self.shift and (self.forced is None or self.forced == e):
                    order = [x for x in self.shift_order if x != e]
                    self.forced = max(order, key=lambda x: self.arm_bal[x])  # ties -> Mick, net, Juker
        self.m_rounds += 1
        self.log.append((self.matches, self.usage.astype(int).tolist(), round(float(r), 3), self.switches,
                         [round(float(x), 2) for x in self.belief()], self.vetoes))
        del self.log[:-64]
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
        else:
            self.m_arena = self.arena_key if self.m_arena is None else self.m_arena
            self.m_nopp = n_opp
        self.n_opp0 = n_opp
        if n_opp == 1 and self.want_net(self.belief()):
            self.net_fed = 12  # belief already says net: feed from the first tick
        self.cur = self.choose(self.belief(), MICK) if n_opp == 1 else self.ffa
        self.cur_name = EXPERTS[self.cur]

    # ------------------------------------------------------------------ hooks
    def _solo_ok(self) -> bool:
        """Only Mick can play this round: classifier arms off, FFA expert is Mick, no lose-shift hand-over pending."""
        return (self.p_juker > 1.0 and not self.net_arm and self.ffa == MICK and self.forced in (None, MICK))

    def reset(self, seed: int | None = None) -> None:
        self._close_round()
        self.bank.reset(seed)
        self.solo.reset(seed)
        self.solo_round = self._solo_ok()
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
        self.solo.on_round_start(map_info)
        self.solo_round = self._solo_ok()

    def observe_map(self, map_state: dict) -> None:
        if self.solo_round:
            self.solo.observe_map(map_state)
        else:
            self.bank.observe_map(map_state)

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.nan_to_num(np.asarray(obs, np.float32).reshape(-1))
        if self.n_acts == 0:
            self._begin_round(o)
        self.n_acts += 1
        self.prev, self.last = self.last, o
        duel = self.n_opp0 == 1
        if self.solo_round:
            self.cur, self.cur_name = MICK, "mick"
            self.usage[MICK] += 1
            return np.clip(np.nan_to_num(np.asarray(self.solo.act(o), np.float32).reshape(-1)), [-1, -1, 0, 0, 0], 1).astype(np.float32)
        if duel:
            self.style.update(o, self.size, self.n_acts / 60.0)
            if not self.net_fed and self.want_net(self.belief()):
                self.net_fed = 1
            if self.net_fed:
                self.net_fed += 1
            prop = self.bank.step(o, net=self.net_fed > 0, juk=True)
            if self.n_acts >= COMBAT and (self.n_acts - COMBAT) % STEP == 0:
                self._step_evidence(o)
                if self.midround and not (o[9] > 0.5 or o[10] > 0.5):
                    nxt = self.choose(self.belief(), self.cur)
                    if nxt != self.cur:
                        self.cur = nxt
                        self.switches += 1
        else:
            prop = self.bank.step(o, net=self.ffa == 0, juk=self.ffa != 0)
        self.cur_name = EXPERTS[self.cur]
        self.usage[self.cur] += 1
        a = prop[EXPERTS[self.cur]]
        self.bank.commit(a, EXPERTS[self.cur])
        return a.copy()

    def debug_state(self):
        return dict(matches=self.matches, W=self.W, L=self.L, resets=self.resets, vetoes=self.vetoes, log=self.log[-12:])


class Switcher:
    """Eval opponent that changes style. mode: 'round' (expert cycles every round), 'time' (every `period` s
    inside a round), 'bait' (net for the first `bait` s of each round, then juker). Shadow-fed ExpertBank."""
    obs_version = 2

    def __init__(self, mode: str = "round", period: float = 3.0, bait: float = 3.2, seed: int = 0, weights=None):
        self.bank = ExpertBank(weights, seed)
        self.mode, self.period, self.bait = mode, float(period), float(bait)
        self.k = int(seed) % NE
        self.t = 0

    def reset(self, seed=None):
        self.bank.reset(seed)
        self.k = (self.k + 1) % NE
        self.t = 0

    def on_round_start(self, mi):
        self.bank.on_round_start(mi)

    def observe_map(self, ms):
        self.bank.observe_map(ms)

    def act(self, obs):
        o = np.nan_to_num(np.asarray(obs, np.float32).reshape(-1))
        self.t += 1
        prop = self.bank.step(o)
        if self.mode == "round":
            e = EXPERTS[self.k]
        elif self.mode == "time":
            e = EXPERTS[(self.k + int(self.t / (self.period * 60))) % NE]
        else:
            e = "net" if self.t < self.bait * 60 else "juker"
        a = prop[e]
        self.bank.commit(a, e)
        return a.copy()
