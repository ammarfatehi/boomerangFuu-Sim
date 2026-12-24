"""D132: does the finding from the hunters carry over to the unseen bots? Real tournament rounds; the net plays as usual except in one
situation: it has its disc and the enemy is closer than NEAR. MEASUREMENT ONLY, never part of the bot.
  base   nothing changed      throw   it throws straight at the enemy there (at most once a second)      walk   same moments, same steering, no throw

  python -m allen_bot.forcethrow PROCS ROUNDS "Ammar,Chiraag,Self-play A,Juker" NET.pt [ARMS]
"""
import os
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from allen_bot import field_eval as F

NEAR, LOCK, HOLD = 10.0, 60, 9


def go(a):
    arm, me, on, opp, k, seed = a
    from tournament.backends import SimBackend
    ar = F.EVENT_DUEL_MAPS[(k // 2) % 6]
    for key, mk in ((("w", ar), lambda: SimBackend(record_replays=False)), (("o", opp), lambda: F._make(opp, seed + 101, True)), (("m", me), lambda: F._make(me, seed, False))):
        if key not in F._C:
            F._C[key] = mk()
    be, B, A = F._C[("w", ar)], F._C[("o", opp)], F._C[("m", me)]
    A.seed, s = seed, k % 2
    if hasattr(B, "seed"):
        B.seed = seed + 101
    if be._env is None:
        be.play_round([A, B] if s == 0 else [B, A], ar, 1)
    env = be._env
    if not hasattr(env, "_snap0"):
        env._snap0, A0 = env.get_snapshot, None
    st = dict(P=None, t=0, start=-999, n=0, thr=[0, 0])

    def snap():
        x = env._snap0()
        st["P"] = x.get("players", [])[:2]
        for e in x.get("events", []):
            if e["type"] == "throw" and e.get("killer_id") in (0, 1):
                st["thr"][e["killer_id"]] += 1
        return x
    env.get_snapshot = snap
    if not hasattr(A, "_act0"):
        A._act0 = A.act

    def act(obs):
        x, P, st["t"] = A._act0(obs), st["P"], st["t"] + 1
        if arm == "base" or not P or st["t"] < 75:  # discs work after 1.2 s
            return x
        q, z = P[s], P[1 - s]
        d = np.array([z["x"] - q["x"], z["y"] - q["y"]])
        n = float(np.hypot(*d))
        if st["t"] - st["start"] > LOCK and q["boomerangs_held"] > 0 and z.get("alive") and n < NEAR:
            st["start"] = st["t"]
            st["n"] += 1
        w = st["t"] - st["start"]
        if w <= HOLD:
            x[:2] = d / max(n, 1e-6)
            x[2], x[3], x[4] = float(arm == "throw" and w < HOLD), 0., 0.
            A.last = x.copy()
        return x
    A.act = act
    r = be.play_round([A, B] if s == 0 else [B, A], ar, seed)
    return arm, on, k, float(r.winner_seat == s), st["n"], st["thr"][s], st["thr"][1 - s]


if __name__ == "__main__":
    from allen_bot.submission_v2 import export
    from tournament.submissions import find_submissions
    O = {e["name"]: f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path(os.path.expanduser("~/bfu-field")))[0] if e["owner"] != "allen"}
    O.update(Mick="mick", Juker="juker")
    D = tempfile.mkdtemp()

    def npz(c):
        p = f"{D}/{c.replace('/', '_')}.npz"
        export(c, p)
        return p
    me, arms = npz(sys.argv[4]), (sys.argv[5] if len(sys.argv) > 5 else "base,throw,walk").split(",")
    ons = sys.argv[3].split(",")
    for o in ons:
        if o.endswith(".pt"):
            O[o] = npz(o)
    J = [(m, me, o, O[o], k, 91000 + 7 * k) for o in ons for k in range(int(sys.argv[2])) for m in arms]
    G = {}
    with get_context("spawn").Pool(int(sys.argv[1])) as P:
        for r in P.imap_unordered(go, J, chunksize=6):
            G.setdefault((r[1], r[0]), {})[r[2]] = r[3:]
    for o in ons:
        b = G[(o, arms[0])]
        for m in arms:
            g = G[(o, m)]
            v = np.array([g[k] for k in sorted(g)])
            df = np.array([g[k][0] - b[k][0] for k in sorted(g)])
            print(f"{o:30s} {m:6s} win {v[:, 0].mean():.3f} n{len(v)} change {df.mean():+.3f} +-{1.96 * df.std() / len(df) ** .5:.3f} | forced {v[:, 1].mean():.1f} a round, throws us {v[:, 2].mean():.1f} them {v[:, 3].mean():.1f}", flush=True)
