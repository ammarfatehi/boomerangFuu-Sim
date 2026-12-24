"""D138: which move really wins more? From one saved moment, force one move, then let BOTH real bots play the round out, many times.
Unlike lookahead.py the enemy answers what we do. The value of a move is the share of rounds won, nothing else.

Per moment (taken at random while the net plays, never because of how it ended):
  1. 23 moves and "the net as it is", 6 rounds each   2. the best 4 and the net, 18 more   -> the pick
  3. fresh rounds the pick has never seen: the pick 48, the net 48, a random other move 24
  python -m allen_bot.replays run OUT.pkl NET.pt OPP SEED [MOMENTS=12] [N=48]
  python -m allen_bot.replays label OUT.npz NET.pt OPP SEED SECONDS
  python -m allen_bot.replays table OUT.npz NET.pt OPP SEED [MOMENTS=6]
  python -m allen_bot.replays show FILE.pkl ...
"""
from __future__ import annotations

import pickle
import sys
import time

import numpy as np

from allen_bot.lookahead import KINDS, _ask, _env, ints, towards
from allen_bot.midstart import MidStarts

HOLD = {"walk": 6, "dash": 1, "slash": 2, "walk slash": 5, "stand": 6, "throw": 6}  # decisions a move is forced for; then the net plays
OWN = -1


class Queue(MidStarts):
    """Plays a list of (moment, move) to the end of the round in the env's matches, a new one as soon as a match is free."""

    def __init__(self, env) -> None:
        super().__init__(env, 1.0, every=1, seconds=0.1)
        self.jobs, self.res, self.job, self.age, self.tape = [], {}, [None] * env.N, np.zeros(env.N, int), None

    def _pick_before(self, kind, e):
        pass

    def _start_midway(self, e):
        self.job[e] = None
        return bool(self.jobs)

    def _draw(self, e):
        key, m, move = self.jobs.pop()
        self.job[e], self.age[e] = (key, move, m["k0"]), 0
        return m

    def finished(self, e, won, killed=False):
        if self.job[e] is not None:
            self.res.setdefault(self.job[e][0], []).append(bool(won))
        return None

    def play(self, p, jobs) -> dict:
        """jobs: [(key, moment, move)] -> {key: [won, ...]}"""
        env = self.env
        self.jobs, self.res, self.share = list(jobs)[::-1], {}, 0.0  # share 0: no more copies are taken
        self.ring.clear()
        n = len(jobs)
        for e in range(env.N):
            self.job[e] = None
            if self.jobs:
                self.restore(e, self._draw(e))
        env._refresh_features(None)
        while sum(map(len, self.res.values())) < n:
            o, a, _ = _ask(p, env)
            for e in range(env.N):
                if self.job[e] is not None:
                    key, mv, k0 = self.job[e]
                    if mv != OWN and self.age[e] < HOLD[KINDS[mv][0]]:
                        a[e] = ints(mv, k0, 2 * int(self.age[e]))
                        if self.tape is not None and env.alive[e, 0]:  # what the net sees while it makes this move, twice per move
                            rows = self.tape.setdefault(key, [])
                            if sum(1 for x in rows if x[2] == self.age[e]) < 2:
                                rows.append((o[e].astype(np.float16), a[e].copy(), int(self.age[e])))
                    self.age[e] += 1
            env.step(a)
            env.pop_infos()
        return self.res


def find(env, p, q, rng, M) -> list[dict]:
    """M moments at random while the net plays, each with how its round really ended."""
    sizes = [np.asarray(i["size"], np.float32) for i in env.arena_infos]
    q.share, q.jobs, q.job = 1.0, [], [None] * env.N
    got, t = [], 0
    while len(got) < M or any(m["won"] is None for m in got):
        o, a, lp = _ask(p, env)
        if len(got) < M and t > 60 and t % 11 == 0 and q.ring:
            s, e = q.ring[-1], int(rng.integers(env.N))
            r = env.raw277[e, 0]
            E = r[15:95].reshape(5, 16); E = E[E[:, 4] > .5]
            if env.alive[e, 0] and len(E) and s["round"][e] == q.round[e] and s["priv"]["round_tick"][e] > 90:
                rel = E[0, :2] * sizes[int(env.get_arena_indices()[e])]
                d = float(np.hypot(*rel))
                if d < 12:
                    m = q._cut(s, e)
                    m.update(kind="x", k0=towards(rel / max(d, 1e-6)), d=d, slot=e, won=None, round=int(q.round[e]), obs=o[e].astype(np.float16),
                             lp=[x[e].copy() for x in lp])
                    got.append(m)
        env.step(a)
        for i in env.pop_infos():
            for m in got:
                if m["won"] is None and m["slot"] == i["env"]:
                    m["won"] = bool(i["win"])
        t += 1
    return got


def run(net, opp, seed, M=12, N=48) -> dict:
    env, p = _env(net, [(opp, 1.0)], seed, N)
    q, rng, t0 = Queue(env), np.random.default_rng(seed + 9), time.time()
    env.mid = q
    got = find(env, p, q, rng, M)
    t1 = time.time()
    moves = [OWN] + list(range(len(KINDS)))
    r1 = q.play(p, [((k, mv), m, mv) for k, m in enumerate(got) for mv in moves for _ in range(6)])
    top = {k: sorted(range(len(KINDS)), key=lambda mv: -np.mean(r1[(k, mv)]) + 1e-6 * rng.random())[:4] for k in range(M)}
    r2 = q.play(p, [((k, mv), m, mv) for k, m in enumerate(got) for mv in top[k] + [OWN] for _ in range(18)])
    est = {x: float(np.mean(r1[x] + r2[x])) for x in r2}
    pick = {k: max(top[k], key=lambda mv: est[(k, mv)]) for k in range(M)}
    other = {k: int(rng.choice([mv for mv in range(len(KINDS)) if mv != pick[k]])) for k in range(M)}
    r3 = q.play(p, [((k, w), m, mv) for k, m in enumerate(got) for w, mv, n in (("pick", pick[k], 48), ("own", OWN, 48), ("other", other[k], 24)) for _ in range(n)])
    out = [dict(opp=opp, seed=seed, won=m["won"], d=m["d"], k0=m["k0"], obs=m["obs"], act=ints(pick[k], m["k0"], 0), est=est[(k, pick[k])] - est[(k, OWN)], est_own=est[(k, OWN)],
                like=float(sum(x[v] for x, v in zip(m["lp"], ints(pick[k], m["k0"], 0)))), **{w: float(np.mean(r3[(k, w)])) for w in ("pick", "own", "other")} | {"kind": KINDS[pick[k]]}) for k, m in enumerate(got)]
    for x, k in zip(out, range(M)):  # "pick" above is the fresh win rate
        x["move"] = pick[k]
    n = sum(len(v) for r in (r1, r2, r3) for v in r.values())
    print(f"{opp} seed {seed}: {M} moments, {n} rounds played out in {time.time() - t1:.0f} s (+{t1 - t0:.0f} s to find them)", flush=True)
    return dict(rows=out, rounds=n, secs=time.time() - t1)


def label(out, net, opp, seed, secs, M=12, N=48) -> None:
    """Moments with a move that wins at least LABEL more, for `--labels`. 132 rounds a moment instead of 234: poor moves are dropped early.
    What looks LABEL better is played 24 more rounds against the net's own play and has to be CONFIRM better there too. Saved after every batch."""
    env, p = _env(net, [(opp, 1.0)], seed, N)
    q, rng, t0 = Queue(env), np.random.default_rng(seed + 9), time.time()
    env.mid = q
    X = dict(obs=[], act=[], group=[], gain=[], like=[], move=[])
    looked, fresh = 0, []
    while time.time() - t0 < secs:
        got = find(env, p, q, rng, M)
        r1 = q.play(p, [((k, mv), m, mv) for k, m in enumerate(got) for mv in range(len(KINDS)) for _ in range(2)])
        best = lambda r, k, c, n: sorted(c, key=lambda mv: -np.mean(r[(k, mv)]) + 1e-6 * rng.random())[:n]
        top8 = {k: best(r1, k, range(len(KINDS)), 8) for k in range(M)}
        r2 = q.play(p, [((k, mv), m, mv) for k, m in enumerate(got) for mv in top8[k] for _ in range(4)])
        r12 = {x: r1[x] + r2[x] for x in r2}
        top3 = {k: best(r12, k, top8[k], 3) for k in range(M)}
        q.tape = {}
        r3 = q.play(p, [((k, mv), m, mv) for k, m in enumerate(got) for mv, n in [(v, 12) for v in top3[k]] + [(OWN, 18)] for _ in range(n)])
        tape, q.tape = q.tape, None
        looked0, looked = looked, looked + M
        cand = {}
        for k in range(M):
            mv = best(r3, k, top3[k], 1)[0]
            if np.mean(r3[(k, mv)]) - np.mean(r3[(k, OWN)]) >= LABEL:
                cand[k] = mv
        r4 = q.play(p, [((k, v), got[k], v) for k, mv in cand.items() for v in (mv, OWN) for _ in range(24)]) if cand else {}
        for k, mv in cand.items():  # rounds that had no say in the choice: an honest gain, and lucky picks are thrown out
            m, gain = got[k], float(np.mean(r4[(k, mv)]) - np.mean(r4[(k, OWN)]))
            fresh.append(gain)
            if gain < CONFIRM:
                continue
            for o, act, _age in tape[(k, mv)]:
                for n, v in (("obs", o), ("act", act), ("group", seed * 100000 + looked0 + k), ("gain", gain), ("move", mv),
                             ("like", sum(x[c] for x, c in zip(m["lp"], ints(mv, m["k0"], 0))))):
                    X[n].append(v)
        if X["obs"]:
            np.savez(out, **{n: np.asarray(v) for n, v in X.items()}, looked=looked, fresh=np.asarray(fresh))
        print(f"{opp} {time.time() - t0:.0f} s: {looked} moments, {len(fresh)} looked better (fresh rounds {np.mean(fresh or [0]):+.3f}), {len(set(X['group']))} confirmed, {len(X['obs'])} positions", flush=True)


def table(out, net, opp, seed, M=6, N=48, half=12) -> None:
    """Every move from every moment, two independent halves: do they agree on what is best, and how many moves are about as good?"""
    env, p = _env(net, [(opp, 1.0)], seed, N)
    q, rng = Queue(env), np.random.default_rng(seed + 9)
    env.mid = q
    got = find(env, p, q, rng, M)
    r = q.play(p, [((k, mv, h), m, mv) for h in (0, 1) for k, m in enumerate(got) for mv in [OWN] + list(range(len(KINDS))) for _ in range(half)])
    T = np.array([[[np.mean(r[(k, mv, h)]) for h in (0, 1)] for mv in [OWN] + list(range(len(KINDS)))] for k in range(M)])  # (moment, own + 23 moves, half)
    np.savez(out, win=T, obs=np.stack([m["obs"] for m in got]), k0=[m["k0"] for m in got], d=[m["d"] for m in got], half=half)


CONFIRM = 0.10  # and it has to win this much more again in 24 fresh rounds each
LABEL = 0.15  # a moment would be used for teaching if the pick looked at least this much better


def show(files) -> None:
    X = [x for f in files for x in pickle.load(open(f, "rb"))["rows"]]
    ci = lambda v: 1.96 * np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    print(f"{len(X)} moments | check: the net's replays win {np.mean([x['own'] for x in X]):.3f}, the rounds they came from {np.mean([x['won'] for x in X]):.3f} +- {ci([float(x['won']) for x in X]):.3f}")
    print("opponent | moments | the net | the pick | gain, fresh rounds | a random other move || would teach | promised | gain, fresh rounds | net gives it under 1%")
    for o in sorted({x["opp"] for x in X}) + ["ALL"]:
        r = [x for x in X if o in (x["opp"], "ALL")]
        g = [x["pick"] - x["own"] for x in r]
        l = [x for x in r if x["est"] >= LABEL]
        h = [x["pick"] - x["own"] for x in l]
        print(f"{o[-24:]} | {len(r)} | {np.mean([x['own'] for x in r]):.3f} | {np.mean([x['pick'] for x in r]):.3f} | {np.mean(g):+.3f} +- {ci(g):.3f} | {np.mean([x['other'] - x['own'] for x in r]):+.3f} || "
              + (f"{len(l)} ({len(l) / len(r):.0%}) | {np.mean([x['est'] for x in l]):+.3f} | {np.mean(h):+.3f} +- {ci(h):.3f} | {np.mean([x['like'] < np.log(.01) for x in l]):.0%}" if l else "0"))
    from collections import Counter
    print("moves it would teach:", dict(Counter(x["kind"][0] for x in X if x["est"] >= LABEL)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "label":
        label(a[1], a[2], a[3], int(a[4]), float(a[5]))
    elif a[0] == "table":
        table(a[1], a[2], a[3], int(a[4]), *(int(x) for x in a[5:6]))
    elif a[0] == "show":
        show(a[1:])
    else:
        r = run(a[2], a[3], int(a[4]), *(int(x) for x in a[5:7]))
        pickle.dump(r, open(a[1], "wb"))
