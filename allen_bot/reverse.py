"""D98: reverse curriculum. Rounds start just before one of our own kills, then further and further back.

After Florensa et al. 2017 (Reverse Curriculum Generation): when wins are too rare to learn from, start next to the goal,
where the reward is easy to find, and move the start away from it as fast as the net keeps up.

- Goal = the learner's own kills in training (full rounds and practice rounds alike). No demonstrations, no scripted bot's wins.
- For each kill, copies of that round from up to `BINS[-1]` s earlier are kept, one per distance bin.
- Each opponent has its own frontier (a distance bin). `STEP_N` practice rounds at the frontier with >= `UP` kills move it one
  bin back, <= `DOWN` one bin closer. 70% of practice starts at the frontier, the rest closer.
- `share` is a share of the games running at any time, so of the training data. (A share of rounds would be far less: a practice
  round is much shorter than a full one, the D93 mistake.)

Differs from D87 (`midstart.py`), which starts at a fixed distance before our own *deaths* and around parries.
"""
from __future__ import annotations

import numpy as np

from allen_bot.midstart import MAX_USES, MIN_USES, MidStarts

BINS = (0.2, 0.5, 0.8, 1.2, 1.8, 2.7, 4.0, 6.0, 9.0)  # seconds before the kill; bin b = BINS[b] .. BINS[b + 1]
STEP_N, UP, DOWN, AT_FRONT = 20, 0.6, 0.25, 0.7
CAP = 48  # moments per opponent and bin


class ReverseStarts(MidStarts):
    def __init__(self, env, share: float, seed: int = 0, every: int = 6) -> None:
        if env.active_players != 2:
            raise ValueError("the reverse curriculum supports duels only")
        super().__init__(env, share, every=every, seconds=BINS[-1] + 0.2, seed=seed)
        self.buf = {}  # (opponent, bin) -> moments
        self.front: dict[int, int] = {}  # opponent -> frontier bin
        self.score: dict[int, list[bool]] = {}  # opponent -> results at the current frontier

    # ---- collecting ----------------------------------------------------------------------------------------------
    def _enemy(self, rows, e=None) -> int:
        """Pool index of the enemy, from the env's arrays (e given) or from a moment's rows."""
        s = self.env.opp_seats[0]
        g = (lambda k: getattr(self.env, k)[e, s]) if e is not None else (lambda k: rows[k][s])
        return int(g("snap_idx") if g("is_snap") else g("script_idx"))

    def _pick_kill(self, e: int) -> None:
        by_bin: dict[int, list] = {}
        for s in self.ring:
            if s["round"][e] != self.round[e] or not s["env"]["alive"][e, 0] or not s["env"]["seat_alive"][e, 1:].any() \
                    or s["priv"]["round_tick"][e] <= 0:
                continue
            b = int(np.searchsorted(BINS, (self.t - s["t"]) * self.dt, side="right")) - 1
            if 0 <= b < len(BINS) - 1:
                by_bin.setdefault(b, []).append(s)
        for b, ss in by_bin.items():
            s = ss[int(self.rng.integers(len(ss)))]
            m = self._cut(s, e)
            m.update(kind="kill", lag=(self.t - s["t"]) * self.dt, bin=b, opp=self._enemy(m["env"]))
            q = self.buf.setdefault((m["opp"], b), [])
            q.append(m)
            if len(q) > CAP:
                q.pop(0)

    def after_step(self, died, parried, ended, killed=None) -> np.ndarray:
        for e in np.nonzero(killed)[0]:
            self.t += 1  # the base class counts this decision below; the kill belongs to it
            self._pick_kill(int(e))
            self.t -= 1
        no = np.zeros(self.env.N, bool)
        return super().after_step(no, no, ended)

    # ---- practising ----------------------------------------------------------------------------------------------
    def _start_midway(self, e: int) -> bool:
        return sum(m is not None for m in self.cur) < self.share * self.env.N - 1e-6

    def _draw(self, e: int) -> dict | None:
        """A moment against the enemy this round was drawn for, so the opponent mix stays as asked."""
        k = self._enemy(None, e)
        have = [b for b in range(len(BINS) - 1) if self.buf.get((k, b))]
        f = self.front.setdefault(k, 0)
        near = [b for b in have if b <= f]
        if not near:
            return None
        b = f if f in near and self.rng.random() < AT_FRONT else near[int(self.rng.integers(len(near)))]
        q = self.buf[(k, b)]
        p = np.asarray([(m["wins"] + 1) / (m["uses"] + 2) for m in q])
        w = p * (1 - p)
        return q[int(self.rng.choice(len(q), p=w / w.sum()))]

    def finished(self, e: int, won: bool, killed: bool = False) -> str | None:
        m = self.cur[e]
        if m is None:
            return None
        m["uses"] += 1
        m["wins"] += bool(killed)
        if m["uses"] >= MAX_USES or (m["uses"] >= MIN_USES and m["wins"] in (0, m["uses"])):
            q = self.buf.get((m["opp"], m["bin"]), [])
            for i, x in enumerate(q):
                if x is m:
                    del q[i]
                    break
        self._note(m["opp"], m["bin"], bool(killed))
        return "kill"

    def _note(self, k: int, b: int, ok: bool) -> None:
        if b != self.front.setdefault(k, 0):
            return
        r = self.score.setdefault(k, [])
        r.append(ok)
        if len(r) < STEP_N:
            return
        p = float(np.mean(r))
        self.score[k] = []
        if p >= UP:
            self.front[k] = min(b + 1, len(BINS) - 2)
        elif p <= DOWN:
            self.front[k] = max(b - 1, 0)

    def front_s(self, k: int) -> float:
        """How far before the kill practice against this enemy starts at the moment (far end of its frontier bin)."""
        return BINS[self.front.get(k, 0) + 1]
