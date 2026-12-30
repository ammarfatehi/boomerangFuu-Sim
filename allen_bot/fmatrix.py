"""D134: who beats whom, in the match harness. python -m allen_bot.fmatrix ROWS COLS [--rounds 120] [--procs 6] [--seed ..]
ROWS, COLS: comma lists of mick | juker | aimbot | fighter:<name> | net.pt. Prints the row's win rate and how it plays."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from multiprocessing import get_context

import numpy as np

from allen_bot import field_eval as F


class AimSeat:
    """The training pool's aimed thrower as a match bot (cooldowns tracked the way AllenVecEnv does)."""
    obs_version = 2

    def __init__(self, seed: int = 0):
        from allen_bot.aimbot import AimBot
        self.bot, self.seed = AimBot(skill=1.0, seed=seed), seed

    def on_round_start(self, info):
        self.wh = np.asarray(info["size"], np.float32)[None]
        self.reset()

    def reset(self, seed=None):
        self.bot.reset()
        self.cd, self.prev = np.zeros(2), np.zeros(2, bool)

    def act(self, obs):
        from allen_bot.env import DASH_CD_S, SLASH_CD_S
        from allen_bot.features import adapt_obs_277
        x = adapt_obs_277(np.asarray(obs, np.float32)[None])
        now = np.array([x[0, 9] > 0.5, x[0, 10] > 0.5])
        self.cd = np.where(now & ~self.prev, [DASH_CD_S, SLASH_CD_S], np.maximum(self.cd - 1 / 60, 0.0))
        self.prev = now
        return self.bot.act(x, self.wh, dash_ready=np.array([self.cd[0] <= 0.01]), slash_ready=np.array([self.cd[1] <= 0.01]))[0]


class Watch:
    """Counts what a bot does, from its own observations."""

    def __init__(self, bot):
        self.b, self.obs_version, self.c = bot, getattr(bot, "obs_version", 1), np.zeros(7)
        if hasattr(bot, "observe_map"):
            self.observe_map = bot.observe_map

    def __setattr__(self, k, v):
        if k == "seed":
            self.b.seed = v
        object.__setattr__(self, k, v)

    def on_round_start(self, info):
        self.size, self.p, self.w, self.last = np.asarray(info["size"], np.float32), None, "", ""
        if hasattr(self.b, "on_round_start"):
            self.b.on_round_start(info)

    def reset(self, seed=None):
        self.p = None
        try:
            self.b.reset(seed)
        except TypeError:
            self.b.reset()

    def act(self, obs):
        o = np.asarray(obs).reshape(-1)
        if self.obs_version == 2 and o.size == 277:
            n = np.array([o[6] > .5, o[10] > .5, o[9] > .5])
            p = n if self.p is None else self.p
            E = o[15:95].reshape(5, 16)
            d = min((np.linalg.norm(E[k, :2] * self.size) for k in range(5) if E[k, 4] > .5), default=np.nan)
            if d == d:
                from allen_bot.mickbot import B_VEL
                hit = min(((np.linalg.norm(E[k, :2] * self.size)) for k in range(5) if E[k, 4] > .5 and E[k, 11] > .5), default=99) < 4.5
                D = o[95:239].reshape(12, 12)
                disc = any(D[k, 6] > .5 and D[k, 7] < .5 and np.linalg.norm(D[k, 2:4]) * B_VEL > 5.7 and np.linalg.norm(D[k, :2] * self.size) < 3.0 for k in range(12))
                self.last = ("slash" if hit else "disc" if disc else "other") + " | " + ("armed" if n[0] else "unarmed") + " | " + str(self.w)
                self.c += [1, p[0] and not n[0], n[1] and not p[1], n[2] and not p[2], d, n[0], d < 5]
            self.p = n
        a = self.b.act(obs)
        self.w = getattr(self.b, "why", "")
        return a


_old = F._make


def _make(spec, seed, greedy):
    if spec == "aimbot":
        return AimSeat(seed)
    if spec.startswith("fighter:"):
        from allen_bot.fighters import make
        return make(spec[8:], seed)
    return _old(spec, seed, greedy)


F._make = _make


def one(a):
    row, col, k, seed = a
    key = ("me", row, False)
    if key not in F._C:
        F._C[key] = Watch(_make(row, seed, False))
    if ("opp", col) not in F._C:  # both draw their moves: field_eval lets an opponent always play its best move, and M[a][b] would not be the other side of M[b][a]
        F._C[("opp", col)] = _make(col, seed + 101, False)
    w = F._C[key]
    w.c = np.zeros(7)
    r = F._round((row, col, k, seed, False))
    return r[0], r[1], r[2], w.c.copy(), r[3], w.last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows"), ap.add_argument("cols")
    ap.add_argument("--rounds", type=int, default=120)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5150)
    ap.add_argument("--maps", action="store_true")
    ap.add_argument("--deaths", action="store_true", help="what the row was doing when it died")
    ap.add_argument("--out")
    a = ap.parse_args()
    d = tempfile.mkdtemp()

    def fix(s):
        if not s.endswith(".pt"):
            return s
        from allen_bot.submission_v2 import export
        p = os.path.join(d, s.replace("/", "_") + ".npz")
        if not os.path.exists(p):
            export(s, p)
        return p
    n, out = max(12, a.rounds // 12 * 12), {}
    with get_context("spawn").Pool(a.procs) as P:
        for r in a.rows.split(","):
            W, C, T, M, line, X = {}, np.zeros(7), [], {}, [], Counter()
            for c in a.cols.split(","):
                if c == r:
                    continue
                R = P.map(one, [(fix(r), fix(c), k, a.seed + 7 * k) for k in range(n)], chunksize=2)
                W[c] = float(np.mean([x[0] for x in R]))
                C += sum(x[3] for x in R)
                T += [x[2] for x in R]
                line.append(f"{c.split('/')[-2] if '/' in c and c.endswith('final.pt') else c.split('/')[-1].replace('.pt', '')} {W[c]:.2f}")
                X.update(x[5] for x in R if not x[0] and not x[1])
                for x in R:
                    M.setdefault(x[4], []).append(x[0])
            m = 3600 / max(C[0], 1)
            out[r] = dict(win=W, mean=float(np.mean(list(W.values()))), per_min=dict(throws=C[1] * m, slashes=C[2] * m, dashes=C[3] * m), dist=C[4] / max(C[0], 1), armed=C[5] / max(C[0], 1), close=C[6] / max(C[0], 1))
            print(f"{r.split('/')[-2] if r.endswith('final.pt') else r:18s} mean {out[r]['mean']:.3f} | " + "  ".join(line) + f" | a minute: throws {C[1] * m:4.1f} slashes {C[2] * m:4.1f} dashes {C[3] * m:4.1f} | distance {out[r]['dist']:4.1f} holds disc {out[r]['armed']:.0%} | {np.mean(T) / 60:4.1f} s"
                  + (" | " + " ".join(f"{k} {np.mean(v):.2f}" for k, v in M.items()) if a.maps else "")
                  + ("".join(f"\n    deaths mean {r[-8:]} {v / sum(X.values()):4.0%} {k}" for k, v in X.most_common(9)) if a.deaths else ""), flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
