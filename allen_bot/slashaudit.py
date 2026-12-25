"""D150: every slash MickBot makes has to be a sure kill or a sure parry (Allen). Which are, and which are not?

For each swing: the rule that asked for it, what it hit, whether MickBot died before its next slash was ready, whether it would have died
without it, and a rewind of the round to that tick in which the enemy tries every reply (walk 8 ways, stand, dash 8 ways, slash back):
the swing is sure if none of them gets away.

    python -m allen_bot.slashaudit mick[:cd,disc,own,dash] ROUNDS PROCS OUT.pkl [opponents]"""
from __future__ import annotations

import os
import pickle
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

WIN = 30  # ticks after the press in which a swing can still hit something (its flag is up that long)
SURE = os.environ.get("SURE", "1") == "1"  # 0: leave the enemy's other replies out (faster)
NEXT = 45  # ticks until the next slash is ready at the latest after a miss
DIRS = [(np.cos(a), np.sin(a)) for a in np.arange(8) * np.pi / 4]


def _new(arena, seed):
    from bfu_sim.env import BoomerangFuEnv
    o = {"arena_id": arena, "active_players": 2, "powerups_enabled": False, "spawn_jitter": 1.5}
    e = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False, combat_delay_at_start_s=1.2)
    e.reset(seed=seed, options=o)
    return e


def _what(snaps, s):
    """What a swing did, from the snapshots after it: (kill / parry / clash / crate / nothing, ticks until then, do I live)."""
    got, when = "nothing", -1
    for n, g in enumerate(snaps):
        for v in g.get("events", []):
            t, k, w = v["type"], v.get("killer_id"), v.get("victim_id")
            x = "clash" if t == "clash" and s in (k, w) else "parry" if t == "parry" and k == s else "crate" if t == "prop_break" and k == s else None
            if x and (got == "nothing" or (got == "crate" and x != "crate")):
                got, when = x, n
        if not g["players"][1 - s]["alive"]:
            return "kill", n, g["players"][s]["alive"]
        if not g["players"][s]["alive"]:
            return got, when, False
    return got, when, True


def _slim(p):
    return dict(x=p["x"], y=p["y"], vx=p["vx"], vy=p["vy"], f=p["facing"], a=p["boomerangs_held"] > 0, d=p["dashing"], s=p["slashing"], st=p["stunned"], cd=p["slash_cd"], al=p["alive"])


def _branch(arena, seed, A, t, mine, his, s, n):
    """The round again up to tick t, then n ticks of (mine, his)."""
    e = _new(arena, seed)
    buf = np.zeros((6, 5), np.float32)
    for a in A[:t]:
        buf[:2] = a
        e._sim.step(buf)
    out = []
    for i in range(n):
        buf[s], buf[1 - s] = mine(i), his(i)
        e._sim.step(buf)
        out.append(e._sim.get_snapshot())
        if not all(p["alive"] for p in out[-1]["players"][:2]):
            break
    return out


def replies(start: int, rec):
    """The enemy's replies: from tick `start` after the press on; before that it does what it did."""
    def mk(stick, dash=False, slash_at=None):
        def f(i):
            if i < start:
                return rec(i)
            return np.array([*stick, 0, dash and i == start, slash_at is not None and start + slash_at <= i < start + slash_at + 2], np.float32)
        return f
    R = {"stand": mk((0, 0))}
    for k, d in enumerate(DIRS):
        R[f"walk{k}"], R[f"dash{k}"] = mk(d), mk(d, True)
    return R, mk


def one(a):
    spec, opp, k0, n = a
    import allen_bot.field_eval as F
    from tournament.submissions import find_submissions
    from training.map_info import call_round_start
    foe = opp
    if opp != "juker":
        e = [x for x in find_submissions(Path(os.path.expanduser("~/bfu-field")))[0] if x["owner"] == opp][0]
        foe = f'{e["path"]}|{e["spec"]}'
    me, foe = F._make(spec, 1, True), F._make(foe, 2, True)
    rows, rounds = [], []
    for k in range(k0, k0 + n):
        ar, s, seed = F.EVENT_DUEL_MAPS[(k // 2) % 6], k % 2, 7700 + k
        en = _new(ar, seed)
        mi = en.get_map_info()
        for b in (me, foe):
            b.reset()
            call_round_start(b, mi)
        A, W, S = [], [], [en.get_snapshot()]
        for t in range(3000):
            if len(en.agents) < 2:
                break
            ob, ms = en.get_observations_version(2), en.get_map_state(mi)
            for b in (me, foe):
                if hasattr(b, "observe_map"):
                    b.observe_map(ms)
            x = me.act(np.array(ob[f"player_{s}"], np.float32)).copy()
            y = np.asarray(foe.act(np.array(ob[f"player_{1 - s}"], np.float32)), np.float32).reshape(-1)[:5].copy()
            act = np.zeros((2, 5), np.float32)
            act[s], act[1 - s] = x, y
            A.append(act)
            W.append(me.why)
            en.step({f"player_{s}": x, f"player_{1 - s}": y})
            S.append(en.get_snapshot())
        T = len(A)
        last = S[-1]["players"]
        rounds.append(dict(opp=opp, won=last[s]["alive"] and not last[1 - s]["alive"], died=not last[s]["alive"], T=T))
        swings = [t for t in range(T) if any(v["type"] == "slash" and v.get("killer_id") == s for v in S[t + 1].get("events", []))]
        for t in swings:
            q, f = S[t]["players"][s], S[t]["players"][1 - s]
            t0 = t  # when the press began
            while t0 > 0 and A[t0 - 1][s, 4] > 0.5:
                t0 -= 1
            u = next((x for x in range(t, max(t - 25, -1), -1) if A[x][s, 4] > 0.5), t)  # a press is remembered: the tick that asked for it
            real = _what(S[t + 1: t + 1 + WIN], s)
            mine = lambda i: A[t + i][s] if t + i < T else np.zeros(5, np.float32)
            his = lambda i: A[t + i][1 - s] if t + i < T else np.zeros(5, np.float32)
            again = _what(_branch(ar, seed, A, t, mine, his, s, min(WIN, T - t)), s)
            noslash = lambda i: np.array([*mine(i)[:4], 0], np.float32)
            B = [x.copy() for x in A[:t]]
            for x in range(min(t0, u), t):
                B[x][s, 4] = 0
            without = _what(_branch(ar, seed, B, t, noslash, his, s, 20), s)
            sure = {}
            to = np.array([q["x"] - f["x"], q["y"] - f["y"]])
            to = to / max(np.linalg.norm(to), 1e-6)
            for start in (0, 6) if SURE else ():
                R, mk = replies(start, his)
                for w in (0, 3, 6):
                    R[f"slash{w}"] = mk(to, slash_at=w)
                sure[start] = {nm: _what(_branch(ar, seed, A, t, mine, h, s, WIN), s) for nm, h in R.items()}
            die = next((i for i in range(1, NEXT + 1) if t + i < len(S) and not S[t + i]["players"][s]["alive"]), None)
            face = np.array([np.cos(q["facing"]), np.sin(q["facing"])]) if "facing" in q else np.zeros(2)
            rows.append(dict(opp=opp, arena=ar, k=k, t=t, rule=W[u], late=t - u, real=real, same=again == real, without=without, sure=sure, die=die, me=q, foe=f,
                             d=float(np.hypot(q["x"] - f["x"], q["y"] - f["y"])), aim=float(face @ -to), act=A[t].copy(), discs=S[t]["boomerangs"],
                             path=[[_slim(p) for p in (g["players"][s], g["players"][1 - s])] for g in S[max(0, t - 12): t + NEXT + 1]], before=t - max(0, t - 12),
                             his=[A[x][1 - s].copy() for x in range(max(0, t - 12), min(T, t + NEXT))],
                             ev=[(x - t, v["type"], v.get("killer_id") == s) for x in range(max(0, t - 12), min(len(S), t + NEXT + 1)) for v in S[x].get("events", [])]))
    return rows, rounds


GOOD = ("kill", "parry", "clash")


def is_sure(r, start):
    return bool(r["sure"]) and all(w in GOOD and live for w, _, live in r["sure"][start].values())


def show(rows, rounds):
    for o in list(dict.fromkeys(r["opp"] for r in rounds)) + ["all"]:
        X, G = [r for r in rows if o in ("all", r["opp"])], [r for r in rounds if o in ("all", r["opp"])]
        if not X:
            continue
        n = len(X)
        real = Counter(r["real"][0] for r in X)
        miss = [r for r in X if r["real"][0] not in GOOD]
        print(f"== {o}: {len(G)} rounds, won {np.mean([g['won'] for g in G]):.3f}, {n} slashes ({n / len(G):.1f} a round); rewinds that repeat {np.mean([r['same'] for r in X]):.3f}")
        print("   hit:", {k: f"{v} ({v / n:.0%})" for k, v in real.most_common()}, "| sure against every reply at once", f"{np.mean([is_sure(r, 0) for r in X]):.0%}", "after .1 s", f"{np.mean([is_sure(r, 6) for r in X]):.0%}")
        d = sum(g["died"] for g in G)
        print(f"   died {d}: within {NEXT} ticks of a slash that hit nothing {sum(r['die'] is not None for r in miss)}, of one that hit {sum(r['die'] is not None for r in X) - sum(r['die'] is not None for r in miss)}")
    print(f"{'rule':24}{'n':>5}{'kill':>6}{'parry':>6}{'clash':>6}{'crate':>6}{'none':>6}{'sure':>6}{'sure.1':>7}{'none&died':>10}{'needed':>7}")
    for rule, _ in Counter(r["rule"] for r in rows).most_common():
        X = [r for r in rows if r["rule"] == rule]
        c, n = Counter(r["real"][0] for r in X), len(X)
        print(f"{rule:24}{n:5}" + "".join(f"{c[k] / n:6.0%}" for k in ("kill", "parry", "clash", "crate", "nothing")) +
              f"{np.mean([is_sure(r, 0) for r in X]):6.0%}{np.mean([is_sure(r, 6) for r in X]):7.0%}{sum(r['real'][0] not in GOOD and r['die'] is not None for r in X):10}{np.mean([not r['without'][2] for r in X]):7.0%}")


if __name__ == "__main__":
    spec, n, procs, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    opps = sys.argv[5].split(",") if len(sys.argv) > 5 else ["chiraag", "ammar", "ian"]
    with get_context("spawn").Pool(procs) as P:
        R = P.map(one, [(spec, o, k, 6) for o in opps for k in range(0, n, 6)], chunksize=1)
    rows, rounds = [x for r in R for x in r[0]], [x for r in R for x in r[1]]
    pickle.dump((rows, rounds), open(out, "wb"))
    show(rows, rounds)
