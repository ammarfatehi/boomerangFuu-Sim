"""Free for all: how our bot does against everybody at once.   FLD=~/bfu-field python -m allen_bot.ffaexam PROCS ROUNDS PLAYER ...
PLAYER: NET.npz (draws its moves) or mick or juker. pod4 = PLAYER, Ammar, Chiraag, Self-play A; pod6 = and Mick and Juker (Mick twice if PLAYER is Mick).
Event maps, seats turn every round. An even share of wins would be 1 in 4 and 1 in 6."""
import os
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from allen_bot import field_eval as F


def go(a):
    who, pod, k, seed, field = a
    from allen_bot.mickbot import MickBot
    from tournament.backends import SimBackend
    n = len(pod)
    if ("be", n) not in F._C: F._C[("be", n)] = SimBackend(record_replays=False)
    be = F._C[("be", n)]
    for j, s in enumerate(pod):
        if (n, j, s) not in F._C: F._C[(n, j, s)] = MickBot(seed=seed + j) if s == "mick" else F._make(s, seed + j, j > 0)
    turn = k % n; seats = [(j + turn) % n for j in range(n)]; bots = [None] * n  # seats[j]: where player j sits
    for j, s in enumerate(pod): bots[seats[j]] = F._C[(n, j, s)]
    ar = F.EVENT_DUEL_MAPS[(k // n) % 6]
    if be._env is None: be.play_round(bots, ar, 1)
    env, ev = be._env, []
    if not hasattr(env, "_snap0"): env._snap0 = env.get_snapshot
    def snap():
        x = env._snap0(); ev.extend(x.get("events", [])); return x
    env.get_snapshot = snap
    r = be.play_round(bots, ar, seed); place = r.placements(n); died = next((e for e in ev if e["type"] == "kill" and e.get("victim_id") == seats[0]), None)
    return who, n, [r.winner_seat == s for s in seats], [r.kills[s] for s in seats], [place[s] for s in seats], str(died.get("cause")) if died else None, r.ticks / 60


if __name__ == "__main__":
    from tournament.submissions import find_submissions
    procs, rounds, players = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
    O = {e["name"]: f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path(os.environ["FLD"]))[0] if e["owner"] != "allen"}
    P4, P6 = list(O), [*O, "Mick", "Juker"]; J = []
    for v in players:
        for names, extra in ((P4, []), (P6, ["mick", "juker"])):
            J += [(v, [v, *O.values(), *extra], k, 9800000 + 7 * k, None) for k in range(rounds)]
    G = {}
    with get_context("spawn").Pool(procs) as P:
        for r in P.imap_unordered(go, J, chunksize=6): G.setdefault(r[:2], []).append(r[2:])
    for (v, n), R in sorted(G.items(), key=lambda x: (x[0][1], x[0][0])):
        W, K, L = (np.array([r[i] for r in R], float) for i in range(3)); names = [os.path.basename(v), *(P4 if n == 4 else P6)]; se = lambda x: 1.96 * x.std(0) / len(x) ** .5
        print(f"{n} players, {len(R)} rounds, {np.mean([r[4] for r in R]):.0f} s each; even share {1 / n:.2f}")
        for j, m in enumerate(names): print(f"   {m[:16]:16s} wins {W[:, j].mean():.2f} +- {se(W)[j]:.2f} | kills a round {K[:, j].mean():.2f} | place {L[:, j].mean():.2f}")
        print("   ours died by", dict(Counter(r[3] for r in R)), flush=True)
