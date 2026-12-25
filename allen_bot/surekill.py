"""D151 (Allen): "if I slash right now, is it a sure kill?" The truth, by rewinding: at moments near the enemy, aim one tick, slash, and let the
enemy try every reply (walk 8 ways, stand, dash 8 ways, slash back now or a little later). Sure = he dies whatever he does, I live, and
he does not die anyway without my slash (a disc on its way). Rounds are kept whole (obs, map), so that a rule can be tried on them.

    python -m allen_bot.surekill BOT ROUNDS PROCS OUT.pkl [opponents]"""
from __future__ import annotations

import os
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from allen_bot.slashaudit import _branch, _new, _what, replies

LOOK, NEAR, EVERY = 18, 5.0, 4
TIME = os.environ.get("TIME") == "1"
WAITS, NEVER = (0, 1, 2, 3, 4, 6, 8, 10, 13), 18  # ticks
PLAIN = os.environ.get("PLAIN") == "1"
DELAY = int(os.environ.get("DELAY", "0"))  # ticks until the enemy answers my slash; before that he does what he did


class Rand:
    """Runs at the enemy, circles, flees or stands, and throws, dashes and slashes now and then: every kind of moment comes up, with and without a
    disc. New habits every round and every half second."""

    def __init__(self, seed: int) -> None:
        self.r = np.random.default_rng(seed)

    def reset(self) -> None:
        self.left, self.hold, self.p = 0, 0, self.r.choice([0.004, 0.012, 0.03], 3)

    def act(self, o: np.ndarray) -> np.ndarray:
        if self.left <= 0:
            self.left, self.way, self.speed = self.r.integers(6, 40), self.r.choice([0, 0, 0, 0.6, -0.6, 1.57, -1.57, 3.14]) + self.r.normal(0, 0.2), self.r.choice([1, 1, 1, 0])
        self.left -= 1
        self.hold = self.hold - 1 if self.hold > 0 else int(self.r.integers(3, 25)) * (self.r.random() < self.p[0])
        d = o[15:17] / max(float(np.linalg.norm(o[15:17])), 1e-5)
        c, s = np.cos(self.way) * self.speed, np.sin(self.way) * self.speed
        return np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c, self.hold > 1, self.r.random() < self.p[1], self.r.random() < self.p[2]], np.float32)


def one(a):
    spec, opp, k0, n = a
    import allen_bot.field_eval as F
    from tournament.submissions import find_submissions
    from training.map_info import call_round_start
    e = next((x for x in find_submissions(Path(os.path.expanduser("~/bfu-field")))[0] if x["owner"] == opp), None)
    me, foe = (Rand(k0), Rand(k0 + 100000)) if spec == "rand" else (F._make(spec, 1, False), F._make(f'{e["path"]}|{e["spec"]}' if e else opp, 2, True))  # a submitted bot, or one of ours: juker, mick, a net
    out = []
    for k in range(k0, k0 + n):
        ar, s, seed = F.EVENT_DUEL_MAPS[(k // 2) % 6], k % 2, 7700 + k
        en = _new(ar, seed)
        mi = en.get_map_info()
        for b in (me, foe):
            b.reset()
            call_round_start(b, mi)
        A, rows, O, MS = [], [], [], []
        for t in range(1500):
            if len(en.agents) < 2:
                break
            ob, ms = en.get_observations_version(2), en.get_map_state(mi)
            for b in (me, foe):
                if hasattr(b, "observe_map"):
                    b.observe_map(ms)
            p, q = en._sim.get_player_state(s), en._sim.get_player_state(1 - s)
            sn = en.get_snapshot()["players"]
            x = np.asarray(me.act(np.array(ob[f"player_{s}"], np.float32)), np.float32).reshape(-1)[:5].copy()
            y = np.asarray(foe.act(np.array(ob[f"player_{1 - s}"], np.float32)), np.float32).reshape(-1)[:5].copy()
            O.append(np.array(ob[f"player_{s}"], np.float32))
            MS.append(ms)
            v = np.array([q["x"] - p["x"], q["y"] - p["y"]], np.float32)
            d = float(np.hypot(*v))
            if t % EVERY == 0 and d < NEAR and sn[0]["alive"] and sn[1]["alive"]:
                ready = p["attacks_left"] > 0 and not p["is_aiming"] and not sn[s]["stunned"]
                r = dict(opp=opp, arena=ar, k=k, t=t, d=d, v=v, ready=bool(ready), p=p, q=q, me=sn[s], foe=sn[1 - s], pressed=x[4] > 0.5)
                rows.append(r)
            act = np.zeros((2, 5), np.float32)
            act[s], act[1 - s] = x, y
            A.append(act)
            en.step({f"player_{s}": x, f"player_{1 - s}": y})
        g = en.get_snapshot()["players"]
        for r in rows:
            r["won"] = bool(g[s]["alive"])
        for r in [r for r in rows if r["ready"]]:
            u, t = r["v"] / max(r["d"], 1e-6), r["t"]
            mine = lambda i: np.array([*u, 0, 0, 1 <= i <= 2], np.float32)
            last = A[max(t - 1, 0)][1 - s] * np.array([1, 1, 1, 0, 0], np.float32)  # PLAIN: until he answers he goes on as he was, pressing nothing
            R, mk = replies(DELAY, (lambda i: last) if PLAIN else (lambda i: A[min(t + i, len(A) - 1)][1 - s]))
            for w in (0, 2, 4, 7):
                R[f"slash{w}"] = mk(-u, slash_at=w)
            if TIME:  # Allen: how long has he got? The first answer time (ticks) from which nothing saves him any more; NEVER = not even if he never answers
                def dies(D):
                    R, mk = replies(D, lambda i: last)
                    for w in (0, 2, 4, 7):
                        R[f"slash{w}"] = mk(-u, slash_at=w)
                    for nm in sorted(R, key=lambda n: (n[:4] != "dash", n[:4] != "slas")):
                        w = _what(_branch(ar, seed, A, t, mine, R[nm], s, LOOK), s)
                        if w[0] != "kill" or not w[2]:
                            return False
                    return True
                hold = lambda i: np.array([*u, 0, 0, 0], np.float32)
                on = _what(_branch(ar, seed, A, t, mine, lambda i: last, s, LOOK), s)
                lo, hi = -1, len(WAITS) - 1
                if on[0] != "kill" or not on[2] or not dies(WAITS[-1]) or _what(_branch(ar, seed, A, t, hold, lambda i: last, s, LOOK), s)[0] == "kill":
                    r["x"] = NEVER
                else:
                    while hi - lo > 1:
                        m = (lo + hi) // 2
                        lo, hi = (lo, m) if dies(WAITS[m]) else (m, hi)
                    r["x"] = WAITS[hi]
                r["sure"] = r["x"] <= 6
                continue
            r["res"], r["sure"] = {}, True
            for nm in sorted(R, key=lambda n: (n[:4] != "dash", n[:4] != "slas")):  # the likeliest way out first; one is enough
                w = r["res"][nm] = _what(_branch(ar, seed, A, t, mine, R[nm], s, LOOK), s)
                if w[0] != "kill" or not w[2]:
                    r["sure"], r["out"] = False, nm
                    break
            if r["sure"]:
                hold = lambda i: np.array([*u, 0, 0, 0], np.float32)
                r["anyway"] = any(_what(_branch(ar, seed, A, t, hold, R[nm], s, LOOK), s)[0] == "kill" for nm in ("stand", "walk0", "walk4"))
                r["sure"] = not r["anyway"]
        g = en.get_snapshot()["players"]
        out.append(dict(won=bool(g[s]["alive"]) and not g[1 - s]["alive"], opp=opp, spec=spec, k=k, s=s, arena=ar, mi=mi, O=np.array(O), MS=MS, A=np.array(A), rows=rows))
    return out


if __name__ == "__main__":
    spec, n, procs, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    opps = sys.argv[5].split(",") if len(sys.argv) > 5 else ["chiraag", "ammar", "ian"]
    with get_context("spawn").Pool(procs) as P:
        D = [x for r in P.map(one, [(spec, o, k, 4) for o in opps for k in range(0, n, 4)], chunksize=1) for x in r]
    pickle.dump(D, open(out, "wb"))
    Q = [r for g in D for r in g["rows"] if r["ready"]]
    S = [r for r in Q if r["sure"]]
    print(f"{spec}: {len(D)} rounds, {len(Q)} moments near the enemy with a slash ready, sure kill {len(S)} ({len(S) / max(len(Q), 1):.1%}) in {len({(r['opp'], r['k']) for r in S})} rounds;",
          f"pressed at one {np.mean([r['pressed'] for r in S]) if S else 0:.2f}; dead anyway {sum(r.get('anyway', False) for r in Q)}")
    G = [g for g in D if any(r.get("sure") for r in g["rows"])]
    print(f"  won {np.mean([g['won'] for g in D]):.3f}; rounds with a sure kill {len(G)}, of those lost {sum(not g['won'] for g in G)} = {sum(not g['won'] for g in G) / len(D):.3f} of all rounds: the most that taking them can add")
    for o in opps:
        X = [g for g in D if g["opp"] == o]
        print(f"    {o:8} won {np.mean([g['won'] for g in X]):.3f}, could add {sum(not g['won'] and any(r.get('sure') for r in g['rows']) for g in X) / len(X):.3f}")
