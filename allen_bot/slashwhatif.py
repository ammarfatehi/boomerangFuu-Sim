"""D150: at the tick a MickBot rule asks for a slash, what if it did something else? The round is rewound to that tick, MickBot makes one
other move, and both bots (copied with all they remember) play on to the end: the win rate per move, on the same moments.

    python -m allen_bot.slashwhatif mick ROUNDS PROCS OUT.pkl [opponents]"""
from __future__ import annotations

import copy
import os
import pickle
import sys
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from allen_bot.slashaudit import _new

END = 420  # ticks played on


def _turn(v, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]], np.float32)


def moves():
    """name -> f(i, own action, unit vector to the enemy) -> action; None = MickBot goes on by itself."""
    def dash(deg):  # a dash goes where the stick was the tick before: aim, then press
        return lambda i, a, u: np.array([*_turn(u, deg), 0, i == 1, 0], np.float32) if i <= 1 else None
    def walk(deg, n=12):
        return lambda i, a, u: np.array([*_turn(u, deg), 0, 0, 0], np.float32) if i < n else None
    def wait(n):
        return lambda i, a, u: np.array([*(u * (0.15 if i < n - 1 else 1.0)), 0, 0, i == n], np.float32) if i <= n else None
    M = {"slash now": lambda i, a, u: None if i else np.array([*a[:2], 0, 0, 1], np.float32), "no slash": lambda i, a, u: np.array([*a[:4], 0], np.float32) if i < 14 else None}
    def own(n):  # the same slash, later, where MickBot itself looks
        return lambda i, a, u: np.array([*a[:2], 0, 0, i == n], np.float32) if i <= n else None
    for n in (2, 3, 4, 6, 9):
        M[f"foe in {n}"], M[f"own in {n}"] = wait(n), own(n)
    for nm, d in (("at", 0), ("left", 90), ("right", -90), ("away", 180)):
        M[f"dash {nm}"] = dash(d)
        if d:
            M[f"walk {nm}"] = walk(d)
    return M


def _play(arena, seed, A, t, s, me, foe, mi, move):
    en = _new(arena, seed)
    buf = np.zeros((6, 5), np.float32)
    for a in A[:t]:
        buf[:2] = a
        en._sim.step(buf)
    me, foe = copy.deepcopy(me), copy.deepcopy(foe)
    for i in range(END):
        g = en._sim.get_snapshot()["players"]
        if not (g[0]["alive"] and g[1]["alive"]):
            break
        ob, ms = en.get_observations_version(2), en.get_map_state(mi)
        for b in (me, foe):
            if hasattr(b, "observe_map"):
                b.observe_map(ms)
        x = me.act(np.array(ob[f"player_{s}"], np.float32)).copy()
        y = np.asarray(foe.act(np.array(ob[f"player_{1 - s}"], np.float32)), np.float32).reshape(-1)[:5]
        u = np.array([g[1 - s]["x"] - g[s]["x"], g[1 - s]["y"] - g[s]["y"]], np.float32)
        f = move(i, x, u / max(float(np.linalg.norm(u)), 1e-6))
        if f is not None:
            x = f
            me.last_stick, me._held = f[:2].copy(), False
        buf[s], buf[1 - s] = x, y
        en._sim.step(buf)
    g = en._sim.get_snapshot()["players"]
    return (1.0 if g[s]["alive"] and not g[1 - s]["alive"] else 0.0 if not g[s]["alive"] else 0.5), i


def one(a):
    spec, opp, k0, n, per = a
    import allen_bot.field_eval as F
    from tournament.submissions import find_submissions
    from training.map_info import call_round_start
    e = [x for x in find_submissions(Path(os.path.expanduser("~/bfu-field")))[0] if x["owner"] == opp][0]
    me, foe = F._make(spec, 1, True), F._make(f'{e["path"]}|{e["spec"]}', 2, True)
    out = []
    for k in range(k0, k0 + n):
        ar, s, seed = F.EVENT_DUEL_MAPS[(k // 2) % 6], k % 2, 7700 + k
        en = _new(ar, seed)
        mi = en.get_map_info()
        for b in (me, foe):
            b.reset()
            call_round_start(b, mi)
        A, last, got = [], -99, 0
        for t in range(2500):
            if len(en.agents) < 2:
                break
            ob, ms = en.get_observations_version(2), en.get_map_state(mi)
            for b in (me, foe):
                if hasattr(b, "observe_map"):
                    b.observe_map(ms)
            o = np.array(ob[f"player_{s}"], np.float32)
            c = (copy.deepcopy(me), copy.deepcopy(foe))
            x = me.act(o).copy()
            y = np.asarray(foe.act(np.array(ob[f"player_{1 - s}"], np.float32)), np.float32).reshape(-1)[:5].copy()
            if x[4] > 0.5 and t - last > 30 and got < per:
                g = en.get_snapshot()["players"]
                p, q = g[s], g[1 - s]
                r = {nm: _play(ar, seed, A, t, s, *c, mi, m) for nm, m in moves().items()}
                out.append(dict(opp=opp, k=k, t=t, rule=me.why, res=r, d=float(np.hypot(p["x"] - q["x"], p["y"] - q["y"])), foe_armed=q["boomerangs_held"] > 0,
                                foe_dash=q["dashing"], cd=max(p["slash_cd"], 0.0), foe_cd=max(q["slash_cd"], 0.0), foe_stun=q["stunned"]))
                got += 1
            if x[4] > 0.5:
                last = t
            act = np.zeros((2, 5), np.float32)
            act[s], act[1 - s] = x, y
            A.append(act)
            en.step({f"player_{s}": x, f"player_{1 - s}": y})
    return out


def show(R):
    G = defaultdict(list)
    for r in R:
        G[r["rule"] + (" / disc" if r["foe_armed"] else " / no disc"), r["opp"]].append(r)
        G[r["rule"] + (" / disc" if r["foe_armed"] else " / no disc"), "ALL"].append(r)
    N = list(moves())
    print(f"{'':34}{'n':>4}" + "".join(f"{x:>11}" for x in N))
    for (rule, o), X in sorted(G.items()):
        if len(X) >= 8:
            print(f"{rule[:24] + rule[rule.index(' /'):] if len(rule) > 34 else rule:34}"[:26] + f"{o:>8}{len(X):4}" + "".join(f"{np.mean([r['res'][x][0] for r in X]):11.2f}" for x in N))


if __name__ == "__main__":
    spec, n, procs, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    opps = sys.argv[5].split(",") if len(sys.argv) > 5 else ["chiraag", "ammar", "ian"]
    with get_context("spawn").Pool(procs) as P:
        R = [x for r in P.map(one, [(spec, o, k, 4, 2) for o in opps for k in range(0, n, 4)], chunksize=1) for x in r]
    pickle.dump(R, open(out, "wb"))
    show(R)
