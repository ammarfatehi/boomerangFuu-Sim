"""Juke-behaviour stats for a 1v1 (AGENT vs OPP), from the sim snapshot every tick.

Usage: python -m allen_bot.juke_stats AGENT OPP N PROCS [seed0] [--replay OUT_PREFIX K]
  AGENT / OPP: as in juker_eval (juker | mick | commit:* | path.npz).

Per game, with d = centre distance between the two players and REACH = 3.6 (MickBot's reach):
  entries    : ticks where the agent enters the opponent's reach (d crosses below REACH while the opp is armed)
  entry_whiff: entries followed within 0.5 s by an opponent slash start that WHIFFS
  commits    : opponent slash starts with d < REACH + 1.0
  whiff      : an opponent slash that does not kill the agent within 0.5 s of its start (clashes/parries count as whiffs)
  punish     : a whiff followed by an agent kill of the opponent within 0.6 s of the whiff's slash start + 0.24 s
               (the end of the slash hitbox; i.e. the kill lands in the opponent's recovery)
Prints RESULT json with totals and rates.
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from allen_bot.juker_eval import _arenas, _jitter, make

HZ = 60
REACH = 3.6
WHIFF_T = int(0.5 * HZ)
PUNISH_T = int(0.6 * HZ)
HITBOX_T = int(0.24 * HZ)


def _pos(p):
    return np.array(p["position"][:2] if "position" in p else (p.get("x", 0), p.get("y", 0)), np.float32)


def play(args):
    agent, opp, seed, rec = args
    from bfu_sim.env import BoomerangFuEnv
    from tournament.backends import call_round_start, wants_map_state
    arenas = _arenas()
    rng = np.random.default_rng(seed)
    arena = arenas[seed % len(arenas)]
    me = int(rng.integers(2))
    bots = [make(opp, seed + 1000), make(opp, seed + 1001)]
    bots[me] = make(agent, seed)
    them = 1 - me
    env = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False, combat_delay_at_start_s=1.2)
    opts = {"arena_id": arena, "active_players": 2, "powerups_enabled": False}
    if rec:
        opts["record_replay"] = True
    env.reset(seed=seed, options=opts)
    if not rec:
        _jitter(env, float(os.environ.get("JITTER", "3.0")), seed)
    mi = env.get_map_info()
    for b in bots:
        b.reset()
        call_round_start(b, mi)
    d_hist, e_slash_starts, my_kill_t, my_death_t, armed_hist = [], [], None, None, []
    prev_sl = False
    ticks = 0
    while env.agents and ticks < 6000:
        ms = env.get_map_state(mi)
        ob = env.get_observations_version(2)
        acts = {}
        for s, b in enumerate(bots):
            aid = f"player_{s}"
            if aid not in env.agents:
                continue
            if wants_map_state(b):
                b.observe_map(ms)
            acts[aid] = np.clip(np.nan_to_num(np.asarray(b.act(ob[aid]), np.float32)), [-1, -1, 0, 0, 0], 1)
        P = env.get_snapshot()["players"]
        d_hist.append(float(np.linalg.norm(_pos(P[me]) - _pos(P[them]))))
        armed_hist.append(int(P[them].get("boomerangs_held", 1)) > 0)
        sl = bool(P[them].get("slashing"))
        if sl and not prev_sl:
            e_slash_starts.append((ticks, d_hist[-1]))
        prev_sl = sl
        env.step(acts)
        ticks += 1
        snap = env.get_snapshot()
        for ev in snap.get("events", []):
            if ev.get("type") == "kill":
                k, v = ev.get("killer_id"), ev.get("victim_id")
                if k == me and v == them and my_kill_t is None:
                    my_kill_t = ticks
                if v == me and my_death_t is None:
                    my_death_t = ticks
        alive = [int(p.get("id", -1)) for p in snap.get("players", [])[:2] if p.get("alive", True)]
        if len(alive) <= 1:
            break
    if rec:
        env.save_replay(rec)
    commits = whiffs = punish = 0
    whiff_ticks = []
    for t0, d0 in e_slash_starts:
        if d0 >= REACH + 1.0:
            continue
        commits += 1
        hit = my_death_t is not None and t0 <= my_death_t <= t0 + WHIFF_T
        if hit:
            continue
        whiffs += 1
        whiff_ticks.append(t0)
        if my_kill_t is not None and t0 < my_kill_t <= t0 + HITBOX_T + PUNISH_T:
            punish += 1
    entries = entry_whiff = 0
    for i in range(1, len(d_hist)):
        if d_hist[i] < REACH <= d_hist[i - 1] and armed_hist[i]:
            entries += 1
            if any(i <= w <= i + WHIFF_T for w in whiff_ticks):
                entry_whiff += 1
    win = my_kill_t is not None and my_death_t is None
    return dict(arena=arena, win=win, ticks=ticks, commits=commits, whiffs=whiffs, punish=punish,
                entries=entries, entry_whiff=entry_whiff, killed_after_whiff=punish > 0)


if __name__ == "__main__":
    agent, opp, N, P = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    base = int(sys.argv[5]) if len(sys.argv) > 5 and not sys.argv[5].startswith("--") else 0
    rec_prefix, K = None, 0
    if "--replay" in sys.argv:
        i = sys.argv.index("--replay")
        rec_prefix, K = sys.argv[i + 1], int(sys.argv[i + 2])
    jobs = [(agent, opp, base + i, f"{rec_prefix}_s{base + i}.json" if rec_prefix and i < K else None) for i in range(N)]
    with Pool(P) as pool:
        R = pool.map(play, jobs, chunksize=1)
    tot = {k: int(sum(r[k] for r in R)) for k in ("commits", "whiffs", "punish", "entries", "entry_whiff")}
    out = dict(agent=agent.split("/")[-1], opp=opp, n=N, win=round(float(np.mean([r["win"] for r in R])), 3), **tot,
               whiff_per_game=round(tot["whiffs"] / N, 2), punish_per_game=round(tot["punish"] / N, 2),
               whiff_rate_of_commits=round(tot["whiffs"] / max(tot["commits"], 1), 3),
               entry_whiff_rate=round(tot["entry_whiff"] / max(tot["entries"], 1), 3),
               punish_rate_of_whiffs=round(tot["punish"] / max(tot["whiffs"], 1), 3),
               wins_by_punish=round(float(np.mean([r["killed_after_whiff"] for r in R])), 3))
    print("RESULT", json.dumps(out), flush=True)
    if rec_prefix:
        for j, r in zip(jobs, R):
            if j[3]:
                print("REPLAY", j[3], r["arena"], "win" if r["win"] else "loss", r["ticks"], flush=True)
