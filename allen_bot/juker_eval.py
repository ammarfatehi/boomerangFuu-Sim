"""1v1 / FFA eval for scripted bots (juker, mick) vs nets on the tournament maps.

Usage: python -m allen_bot.juker_eval AGENT OPP N PROCS [seed0]
  AGENT: juker | mick ;  OPP: path/to/weights.npz (export with `submission_v2 export`) | mick | juker
  env: NPLAYERS (default 2), ALLEN_ARENAS (default rooms,maze,enclosed; arenas cycle evenly),
  JITTER (spawn jitter radius, default 3.0: a sim duel is otherwise deterministic per spawn pair), TRACE=1 dumps death traces.
Prints RESULT json: win rate, kills / deaths per game, death causes keyed by (kill cause, our decision branch,
the killer's visible state), per-arena win rate.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np


def make(spec: str, seed: int):
    if spec == "juker":
        from allen_bot.juker import Juker
        return Juker(seed=seed)
    if spec == "mick":
        from allen_bot.mickbot import MickBot
        return MickBot(seed=seed)
    if spec.startswith("commit:"):  # whiffing-committer MickBot variants (allen_bot/committers.py)
        from allen_bot.committers import make as make_committer
        return make_committer(spec, seed)
    from allen_bot.submission_v2 import AllenBotV2
    if "@" in spec:  # D74: path.npz@T = sampled play at temperature T
        path, t = spec.rsplit("@", 1)
        return AllenBotV2(weights_path=path, seed=seed, greedy=False, temperature=float(t))
    return AllenBotV2(weights_path=spec, seed=seed)


def _jitter(env, radius: float, seed: int) -> None:
    """Spawn jitter (bfu_sim.spawn_jitter), applied here so it also works on sims whose env lacks the option."""
    if radius <= 0:
        return
    from bfu_sim.spawn_jitter import jitter_spawns
    from training.map_info import build_map_info
    info = build_map_info(env._arenas_dict[env.arena_id], env._constants_dict)
    players = [p for p in env._sim.get_snapshot().get("players", []) if p.get("alive")]
    rng = np.random.default_rng((seed * 2654435761 + 97) & 0xFFFFFFFF)
    new = jitter_spawns([(float(p["x"]), float(p["y"])) for p in players], info, radius, rng)
    for p, (x, y) in zip(players, new):
        env._sim.set_player_state(int(p["id"]), {"x": float(x), "y": float(y)})


def _death_kind(c: str, trace: list) -> str:
    """Coarse death story from the last 0.6 s: was the killer's slash set up by its dash (and did it slam /
    stun us first), and were we frozen by our own dash / slash lock?"""
    if c != "slash":
        return c
    w = trace[-36:]
    their_dash = any("D" in (x[4][0][1] if x[4] else "") for x in w)
    stunned = any("s" in x[3] for x in w)
    my_lock = any("D" in x[3] for x in trace[-34:]) or any("S" in x[3] for x in trace[-30:])
    k = ("dash-slam+slash" if stunned else "dash+slash") if their_dash else ("slash (stunned)" if stunned else "slash")
    return k + (" / we were locked" if my_lock else "")


def _arenas():
    return [a for a in os.environ.get("ALLEN_ARENAS", "rooms,maze,enclosed").split(",") if a]


def play(args):
    agent, opp, seed = args
    from bfu_sim.env import BoomerangFuEnv
    from tournament.backends import call_round_start, wants_map_state
    arenas = _arenas()
    rng = np.random.default_rng(seed)
    arena = arenas[seed % len(arenas)]
    n = int(os.environ.get("NPLAYERS", "2"))
    me = int(rng.integers(n))
    bots = [make(opp, seed + 1000 + i) for i in range(n)]
    bots[me] = make(agent, seed)
    m = bots[me]
    env = BoomerangFuEnv(arena_id=arena, active_players=n, powerups_enabled=False, combat_delay_at_start_s=1.2)
    env.reset(seed=seed, options={"arena_id": arena, "active_players": n, "powerups_enabled": False})
    _jitter(env, float(os.environ.get("JITTER", "3.0")), seed)
    mi = env.get_map_info()
    for b in bots:
        b.reset()
        call_round_start(b, mi)
    kills, died, winner, ticks = 0, False, None, 0
    cause, trace, tr_out, kind, act_ms = None, [], None, None, []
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
            t0 = time.perf_counter()
            acts[aid] = np.clip(np.nan_to_num(np.asarray(b.act(ob[aid]), np.float32)), [-1, -1, 0, 0, 0], 1)
            if s == me:
                act_ms.append((time.perf_counter() - t0) * 1000.0)
        snap0 = env.get_snapshot()
        P = snap0["players"]
        mine = P[me]
        if mine.get("alive", True) and f"player_{me}" in acts:
            mp = np.array(mine["position"][:2] if "position" in mine else (mine.get("x", 0), mine.get("y", 0)), np.float32)
            others = []
            for j, p in enumerate(P):
                if j == me or not p.get("alive", True):
                    continue
                pp = np.array(p["position"][:2] if "position" in p else (p.get("x", 0), p.get("y", 0)), np.float32)
                st = "".join(c for c, f in zip("DSs", (p.get("dashing"), p.get("slashing"), p.get("is_stunned"))) if f)
                others.append((round(float(np.linalg.norm(pp - mp)), 1), st, round(float(p.get("slash_cd", 0)), 2),
                               round(float(p.get("dash_cd", 0)), 2)))
            a = acts[f"player_{me}"]
            trace.append((ticks, getattr(m, "why", "?"), round(float(mine.get("slash_cd", 0)), 2),
                          "".join(c for c, f in zip("DSs", (mine.get("dashing"), mine.get("slashing"), mine.get("is_stunned"))) if f),
                          others[:2], "".join(c for c, f in zip("TDS", a[2:5]) if f > 0.5)))
            del trace[:-40]
        env.step(acts)
        ticks += 1
        snap = env.get_snapshot()
        for ev in snap.get("events", []):
            if ev.get("type") == "kill":
                k, v = ev.get("killer_id"), ev.get("victim_id")
                if k == me and v != me:
                    kills += 1
                if v == me and cause is None:
                    died = True
                    last = trace[-1] if trace else (0, "?", 0, "", [], "")
                    kst = ""
                    if isinstance(k, int) and 0 <= k < n and k != me:
                        kp = P[k]
                        kst = "".join(c for c, f in zip("DS", (kp.get("dashing"), kp.get("slashing"))) if f) or "-"
                    cause = f"{ev.get('cause')}|{last[1]}|k:{kst}"
                    tr_out = trace[-24:]
                    kind = _death_kind(str(ev.get("cause")), trace)
        alive = [int(p.get("id", -1)) for p in snap.get("players", [])[:n] if p.get("alive", True)]
        if me not in alive:
            died = True
        if len(alive) <= 1 or died:
            winner = alive[0] if len(alive) == 1 else None
            break
    if died and cause is None:
        cause = "other"
    return dict(arena=arena, win=(winner == me) and not died, k=kills, d=died, cause=cause, kind=kind, ticks=ticks, ms=act_ms,
                st=dict(getattr(m, "stats", {})), tr=tr_out, seed=seed)


if __name__ == "__main__":
    agent, opp, N, P = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    base = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    with Pool(P) as pool:
        R = pool.map(play, [(agent, opp, base + i) for i in range(N)], chunksize=1)
    c: dict = {}
    for r in R:
        if r["d"]:
            c[r["cause"]] = c.get(r["cause"], 0) + 1
    kinds: dict = {}
    for r in R:
        if r["d"]:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    st: dict = {}
    for r in R:
        for k, v in r["st"].items():
            st[k] = st.get(k, 0) + v
    per = {}
    for a in _arenas():
        rr = [r for r in R if r["arena"] == a]
        if rr:
            per[a] = round(float(np.mean([r["win"] for r in rr])), 3)
    out = dict(agent=agent, opp=opp.split("/")[-1], n=N, win=round(float(np.mean([r["win"] for r in R])), 3),
               kills=round(float(np.mean([r["k"] for r in R])), 3), deaths=round(float(np.mean([r["d"] for r in R])), 3),
               timeouts=int(sum(1 for r in R if not r["d"] and not r["win"])), ticks=int(np.mean([r["ticks"] for r in R])),
               act_ms_mean=round(float(np.mean(np.concatenate([r["ms"] for r in R]))), 3),
               act_ms_p95=round(float(np.percentile(np.concatenate([r["ms"] for r in R]), 95)), 3),
               per_arena=per, death_kinds=dict(sorted(kinds.items(), key=lambda x: -x[1])), causes=dict(sorted(c.items(), key=lambda x: -x[1])),
               per_game={k: round(v / N, 2) for k, v in st.items()})
    print("RESULT", json.dumps(out), flush=True)
    if os.environ.get("TRACE"):
        for r in R:
            if r["d"]:
                print("DEATH", r["seed"], r["arena"], r["cause"])
                for x in (r["tr"] or []):
                    print("   ", x)
