"""Per-enemy style statistics from our own obs v2 stream (D78 manager obs; recognizability check).

Everything here is computed from what the bot itself observes (no privileged info), tick by tick, so the same
code runs in the submission, in training and in the offline analysis.

Per enemy (keyed by player id) and per tick, `StyleTracker.update(o, size, t)` detects events:
  commit     their dash or slash rising edge (value: distance to us at that moment, /10)
  first      one engagement = they come within ENGAGE of us after being beyond DISENGAGE; value 1 if their first
             commit (dash/slash) in it came before ours, 0 if ours came first
  standoff   per armed tick in 4..10 units with |radial speed| < 2: 1, else 0 (tick stat)
  dash_far   per dash start: 1 if it started > 8 units away
  throw      per armed tick: 1 on a throw (their disc newly in flight), else 0 (tick stat; x60 = per second)
  parry      per slash start: 1 if a lethal disc not owned by them was within 3.5 of them
  whiff      per slash start: 1 if no player was within 3.5 of them (we are the only other player in a duel)
  close_v    per tick within 3..12 units: their velocity towards us / walk speed (tick stat)
  dist       per tick: distance / 10, capped at 3 (tick stat)
Each stat keeps (a) a round-cumulative mean + count (recognizability), (b) a fast and a slow EMA + an evidence
count that survive round boundaries (manager obs; reset per match by the caller with `reset_match`).
"""
from __future__ import annotations

import numpy as np

P_VEL, B_VEL, LETHAL = 33.0277, 38.4484, 5.6961
WALK_V = 8.46
ENGAGE, DISENGAGE = 6.0, 8.0
STATS = ("commit", "first", "standoff", "dash_far", "throw", "parry", "whiff", "close_v", "dist")
TICK_STATS = {"standoff", "throw", "close_v", "dist"}
# population priors (rough means over the league pool); EMAs start here with evidence 0
PRIOR = {"commit": 0.45, "first": 0.5, "standoff": 0.3, "dash_far": 0.2, "throw": 0.003, "parry": 0.1,
         "whiff": 0.3, "close_v": 0.1, "dist": 0.8}
A_EVENT = (0.3, 0.05)  # fast / slow EMA step per event
A_TICK = (1.0 / 60.0, 1.0 / 600.0)  # per tick: ~1 s / ~10 s
N_STATS = len(STATS)


class _Enemy:
    __slots__ = ("sum", "cnt", "fast", "slow", "ev", "prev_da", "prev_sl", "prev_fly", "engaged", "eng_decided")

    def __init__(self):
        self.sum = np.zeros(N_STATS)
        self.cnt = np.zeros(N_STATS)
        self.fast = np.array([PRIOR[s] for s in STATS])
        self.slow = self.fast.copy()
        self.ev = np.zeros(N_STATS)
        self.new_round()

    def new_round(self):
        self.sum[:] = 0
        self.cnt[:] = 0
        self.prev_da = self.prev_sl = False
        self.prev_fly = 0
        self.engaged = False
        self.eng_decided = True

    def add(self, i: int, v: float):
        self.sum[i] += v
        self.cnt[i] += 1
        af, as_ = A_TICK if STATS[i] in TICK_STATS else A_EVENT
        self.fast[i] += af * (v - self.fast[i])
        self.slow[i] += as_ * (v - self.slow[i])
        self.ev[i] += 1


IDX = {s: i for i, s in enumerate(STATS)}


class StyleTracker:
    def __init__(self):
        self.reset_match()

    def reset_match(self):
        self.en: dict[int, _Enemy] = {}
        self.my_prev = (False, False)

    def new_round(self):
        for e in self.en.values():
            e.new_round()
        self.my_prev = (False, False)

    def update(self, o: np.ndarray, size: np.ndarray, t: float) -> None:
        """o: obs v2 (277); size: arena size; t: seconds since the round started (combat at 1.2 s)."""
        E = o[15:95].reshape(5, 16)
        my_da, my_sl = o[9] > 0.5, o[10] > 0.5
        my_commit = (my_da and not self.my_prev[0]) or (my_sl and not self.my_prev[1])
        self.my_prev = (my_da, my_sl)
        D = o[95:239].reshape(12, 12)
        for k in range(5):
            if E[k, 4] < 0.5:
                continue
            pid = int(round(E[k, 15]))
            e = self.en.get(pid)
            if e is None:
                e = self.en[pid] = _Enemy()
            rel = E[k, 0:2] * size
            d = float(np.hypot(rel[0], rel[1]))
            u = rel / max(d, 1e-4)
            v = E[k, 2:4] * P_VEL
            radial = -float(v[0] * u[0] + v[1] * u[1])  # their speed towards us
            armed = E[k, 7] > 0.5
            da, sl = E[k, 10] > 0.5, E[k, 11] > 0.5
            ds, ss = da and not e.prev_da, sl and not e.prev_sl
            e.prev_da, e.prev_sl = da, sl
            # nearest other player to them (us, or another enemy)
            near_other = d
            for j in range(5):
                if j != k and E[j, 4] > 0.5:
                    near_other = min(near_other, float(np.linalg.norm((E[j, 0:2] - E[k, 0:2]) * size)))
            # their discs in flight (owner id col 8, dropped col 10)
            fly = 0
            threat = False
            for q in range(12):
                if D[q, 6] < 0.5:
                    continue
                own = int(round(D[q, 8]))
                if own == pid and D[q, 10] < 0.5 and D[q, 7] < 0.5:
                    fly += 1
                elif own != pid and D[q, 10] < 0.5 and float(np.linalg.norm(D[q, 2:4] * B_VEL)) >= LETHAL:
                    if float(np.linalg.norm(D[q, 0:2] * size - rel)) < 3.5:
                        threat = True
            throw = fly > e.prev_fly
            e.prev_fly = fly
            combat = t >= 1.2
            if ds or ss:
                e.add(IDX["commit"], min(d, 30.0) / 10.0)
                if e.engaged and not e.eng_decided:
                    e.add(IDX["first"], 1.0)
                    e.eng_decided = True
            if my_commit and e.engaged and not e.eng_decided and k == 0:
                e.add(IDX["first"], 0.0)
                e.eng_decided = True
            if d < ENGAGE and not e.engaged and combat:
                e.engaged, e.eng_decided = True, False
            elif d > DISENGAGE and e.engaged:
                e.engaged = False
            if ds:
                e.add(IDX["dash_far"], float(d > 8.0))
            if ss:
                e.add(IDX["parry"], float(threat))
                e.add(IDX["whiff"], float(near_other > 3.5))
            if combat and armed:
                e.add(IDX["standoff"], float(4.0 < d < 10.0 and abs(radial) < 2.0))
                e.add(IDX["throw"], float(throw))
            if 3.0 < d < 12.0:
                e.add(IDX["close_v"], radial / WALK_V)
            e.add(IDX["dist"], min(d, 30.0) / 10.0)

    # ------------------------------------------------------------------ outputs
    def round_feats(self, pid: int) -> np.ndarray:
        """Round-cumulative means (prior where no evidence) + log1p counts: 2 * N_STATS."""
        e = self.en.get(pid)
        if e is None:
            return np.concatenate([[PRIOR[s] for s in STATS], np.zeros(N_STATS)]).astype(np.float32)
        m = np.where(e.cnt > 0, e.sum / np.maximum(e.cnt, 1), [PRIOR[s] for s in STATS])
        return np.concatenate([m, np.log1p(e.cnt)]).astype(np.float32)

    def ema_feats(self, pid: int | None) -> np.ndarray:
        """Fast EMA, slow EMA, evidence (log1p / 5) per stat: 3 * N_STATS (throw rescaled to per-second)."""
        e = self.en.get(pid) if pid is not None else None
        if e is None:
            f = np.array([PRIOR[s] for s in STATS])
            fast, slow, ev = f, f, np.zeros(N_STATS)
        else:
            fast, slow, ev = e.fast, e.slow, e.ev
        sc = np.ones(N_STATS)
        sc[IDX["throw"]] = 60.0
        return np.concatenate([fast * sc, slow * sc, np.log1p(ev) / 5.0]).astype(np.float32)
