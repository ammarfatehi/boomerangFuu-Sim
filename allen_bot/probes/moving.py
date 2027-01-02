"""Row 236 (D320): the same net on both seats on maps where things move, one of them with the look ahead (ahead.py) and one with its tables as before. Who wins, and what do they die of?
   bfu run allen_bot/probes/moving.py NET.npz MAP[,MAP ..] [ROUNDS a map=16] [SEED=1]      (a map named twice plays twice as many rounds)"""
from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np

if __name__ == "__main__": os.environ.setdefault("OMP_NUM_THREADS", "1")


def play(net: str, arena: str, rounds: int, seed: int) -> tuple:
    from allen_bot.submission_v2 import AllenBotV2
    from bfu_sim.env import BoomerangFuEnv
    env = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False); bots = [AllenBotV2(weights_path=net, seed=k, greedy=False) for k in range(2)]; won, died, slow = Counter(), {w: Counter() for w in ("ahead", "tables")}, []
    import time
    for n in range(rounds):
        env.reset(seed=seed * 1000 + n // 2); mi = env.get_map_info(); who = ("ahead", "tables") if n % 2 else ("tables", "ahead")  # each start twice, seats changed
        for k, (b, w) in enumerate(zip(bots, who)):
            b.seed = (seed * 1000 + n // 2) * 2 + k; b.reset(); b.on_round_start(mi)  # without a seed of its own every round would be the same one
            if w == "tables":
                b._ahead = None
                for g in (b._goals, b._nav and b._nav.goals):
                    if g is not None: g.ahead = None
        s = env._sim; act = np.zeros((6, 5), np.float32); t = 0
        while not s.done and t < 60 * 60:
            o = np.asarray(s.get_observations_version(2)); ms = env.get_map_state(mi)
            for k, b in enumerate(bots):
                if s.get_player_state(k)["alive"]:
                    b.observe_map(ms); a = time.process_time(); act[k] = np.asarray(b.act(o[k])).reshape(-1)[:5]
                    if who[k] == "ahead" and t % 2 == 0: slow.append(time.process_time() - a)  # the processor's time: the laptop is busy
            s.step(act); t += 1
            for e in s.get_snapshot()["events"]:
                if e["type"] == "kill" and e["victim_id"] < 2: died[who[e["victim_id"]]][e["cause"]] += 1
        left = [k for k in range(2) if s.get_player_state(k)["alive"]]; won[who[left[0]] if len(left) == 1 else "draw"] += 1
    return arena, won, died, float(np.mean(slow)) * 1000, float(np.quantile(slow, .99)) * 1000


def _play(x): return play(*x)


if __name__ == "__main__":
    import multiprocessing as mp
    net, A = sys.argv[1], sys.argv[2].split(","); n = int(sys.argv[3]) if len(sys.argv) > 3 else 16; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1; W = Counter(); D = {w: Counter() for w in ("ahead", "tables")}
    with mp.Pool(min(8, len(A))) as pool:
        for a, won, died, ms, worst in pool.imap_unordered(_play, [(net, a, n, seed + 100 * A[:i].count(a)) for i, a in enumerate(A)]):
            W += won; [D[w].update(died[w]) for w in D]; print(f"{a:18s} won: ahead {won['ahead']:3d}, tables {won['tables']:3d}, draw {won['draw']}; died ahead {dict(died['ahead'])}, tables {dict(died['tables'])}; {ms:.1f} ms a move, 1 in 100 over {worst:.0f}", flush=True)
    print("all:", dict(W), {w: dict(c) for w, c in D.items()})
