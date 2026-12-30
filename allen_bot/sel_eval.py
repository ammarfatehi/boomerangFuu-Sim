"""Match eval (first-to-3 duels / 5-round FFAs) for the expert selector and single experts, sim, tournament maps.

Usage: python -m allen_bot.sel_eval AGENT OPPS N PROCS [seed0] [out.npz]
  AGENT: a spec (see `make`), e.g. sel | sel:{"prior":"net"} | juker | mick | ~/juker/d71.npz
  OPPS:  one spec (duel) or several joined by '+' (FFA with AGENT + those seats), e.g. d71+juker+mick
  env: ALLEN_ARENAS (default: the six maps of the duels), JITTER (default 1.5), MAXT (5400 =
  tournament SimBackend), KEEP_AGENT=1 (default) keeps one AGENT object per worker process across matches, like
  tournament/runner.py does, so the selector's match-boundary detection is exercised for real.
Rounds follow tournament/runner.py: duel = first to 3 round wins (seats swap every round, up to 2*3-1+4 rounds,
ties broken by kills); FFA = 5 rounds, seats rotate, a point per kill. Bots are reset + on_round_start'ed every
round, observe_map'ed every tick, exactly like tournament/backends.py SimBackend.
Prints a progress line every 10 matches and RESULT json (match / round win rate with Wilson 95% intervals).
out.npz (optional) stores every seat's last two observations of every round + whether it died (outcome-classifier
training data) and the agent's per-round expert choice.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from allen_bot.juker_eval import _arenas, _jitter

D = os.path.expanduser("~/juker")
NETS = {"d71": f"{D}/d71.npz", "d66": f"{D}/d66.npz", "d64": f"{D}/d64.npz", "lg68r2": f"{D}/lg68r2.npz",
        "r5": os.path.expanduser("~/mgr/r5.npz"), "d72": os.path.expanduser("~/mgr/d72.npz")}


class AimAdapter:
    """allen_bot.aimbot.AimBot (vectorised, v1-layout) behind the single-bot interface (v2 obs adapted)."""
    obs_version = 2

    def __init__(self, skill: float = 1.0, seed: int = 0, **kw):
        from allen_bot.aimbot import AimBot
        self.b = AimBot(skill=skill, seed=seed, **kw)
        self.wh = np.array([[32, 32]], np.float32)

    def reset(self, seed=None):
        self.b.reset()

    def on_round_start(self, mi):
        self.wh = np.array([mi["size"]], np.float32)

    def act(self, o):
        from allen_bot.features import adapt_obs_277
        return np.asarray(self.b.act(adapt_obs_277(np.asarray(o, np.float32)[None], self.wh), self.wh)[0], np.float32)


def _kw(s: str) -> dict:
    """'a=1,b=2' or a json object -> kwargs."""
    s = s.strip()
    if not s:
        return {}
    if s.startswith("{"):
        return json.loads(s)
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = {"true": True, "false": False}.get(v.lower(), v)
    return out


def make(spec: str, seed: int):
    name, _, rest = spec.partition(":")
    if name in ("sel", "selector"):
        from allen_bot.selector import Selector
        return Selector(seed=seed, **_kw(rest))
    if name == "commit":
        from allen_bot.committers import make as make_committer
        return make_committer(spec, seed)
    if name == "bot":  # release-tree builtins (scripts/run_tournament.py), obs v1
        from bfu_sim import bots as B
        return {"chaser": B.ChaserBot, "spammer": B.BoomerangSpammerBot, "random": B.RandomBot}[rest](seed=seed)
    if name == "bpr":
        from allen_bot.bpr import BPR
        return BPR(seed=seed, **_kw(rest))
    if name == "switch":
        from allen_bot.bpr import Switcher
        return Switcher(seed=seed, **_kw(rest))
    if name == "mgr":
        from allen_bot.manager import Manager
        return Manager(seed=seed, **_kw(rest))
    if name == "juker":
        from allen_bot.juker import Juker
        return Juker(seed=seed, **_kw(rest))
    if name == "mick":
        from allen_bot.mickbot import MickBot
        return MickBot(seed=seed, **_kw(rest))
    if name == "aimbot":
        return AimAdapter(skill=float(rest or 1.0), seed=seed)
    from allen_bot.submission_v2 import AllenBotV2
    path, t = (spec.rsplit("@", 1) + [None])[:2] if "@" in spec else (spec, None)
    path = NETS.get(path, os.path.expanduser(path))
    if t is not None:
        return AllenBotV2(weights_path=path, seed=seed, greedy=False, temperature=float(t))
    return AllenBotV2(weights_path=path, seed=seed)


def _reset(b, seed):
    r = getattr(b, "reset", None)
    if callable(r):
        try:
            r(seed=seed)
        except TypeError:
            r()


_KEEP: dict = {}


def play_round(env_cls, bots, arena, seed, jitter, maxt):
    from training.map_info import call_round_start, wants_map_state
    n = len(bots)
    env = env_cls(arena_id=arena, active_players=n, powerups_enabled=False, combat_delay_at_start_s=1.2)
    env.reset(seed=seed, options={"arena_id": arena, "active_players": n, "powerups_enabled": False, "round_end_delay_s": 1.45})  # as SimBackend
    _jitter(env, jitter, seed)
    mi = env.get_map_info()
    rng = np.random.default_rng(seed + 17)
    for b in bots:
        _reset(b, int(rng.integers(0, 2**31 - 1)))
        call_round_start(b, mi)
    alive = [True] * n
    kills = [0] * n
    elim = []
    last = [[None, None] for _ in range(n)]
    ms_max = [0.0] * n
    ms_sum = [0.0] * n
    ms_n = [0] * n
    ticks = 0
    winner = None
    vers = [getattr(b, "obs_version", 1) for b in bots]
    while env.agents and ticks < maxt:
        ms = env.get_map_state(mi)
        obv = {v: env.get_observations_version(v) for v in set(vers)}
        acts = {}
        for s, b in enumerate(bots):
            aid = f"player_{s}"
            if aid not in env.agents:
                continue
            o = obv[vers[s]][aid]
            if vers[s] == 2:
                last[s] = [last[s][1], np.asarray(o, np.float32).copy()]
            t0 = time.perf_counter()
            if wants_map_state(b):
                b.observe_map(ms)
            a = np.asarray(b.act(np.asarray(o, np.float32)), np.float32).reshape(-1)
            dt = (time.perf_counter() - t0) * 1e3
            ms_max[s] = max(ms_max[s], dt)
            ms_sum[s] += dt
            ms_n[s] += 1
            acts[aid] = np.clip(np.nan_to_num(a), [-1, -1, 0, 0, 0], 1).astype(np.float32)
        _, _, terms, truncs, infos = env.step(acts)
        ticks += 1
        snap = env.get_snapshot()
        for ev in snap.get("events", []):
            k, v = ev.get("killer_id"), ev.get("victim_id")
            if ev.get("type") == "kill" and isinstance(k, int) and 0 <= k < n and k != v:
                kills[k] += 1
        for p in snap.get("players", []):
            pid = int(p.get("id", -1))
            if 0 <= pid < n and alive[pid] and not p.get("alive", False):
                alive[pid] = False
                elim.append(pid)
        for info in infos.values():
            if isinstance(info, dict) and info.get("winner_id") is not None:
                winner = int(info["winner_id"])
        if all(terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents[:n]):
            break
    surv = [s for s in range(n) if alive[s]]
    if winner is None and len(surv) == 1:
        winner = surv[0]
    if len(surv) > 1:
        winner = None
    return dict(winner=winner, alive=alive, kills=kills, ticks=ticks, last=last, ms_max=ms_max,
                ms_mean=[ms_sum[s] / max(ms_n[s], 1) for s in range(n)], n_acts=ms_n)


def play_match(args):
    agent, opps, k, seed = args
    from bfu_sim.env import BoomerangFuEnv
    from allen_bot.field_eval import EVENT_DUEL_MAPS
    arenas = _arenas() if os.environ.get("ALLEN_ARENAS") else list(EVENT_DUEL_MAPS)
    arena = arenas[k % len(arenas)]
    jitter = float(os.environ.get("JITTER", "1.5"))
    maxt = int(os.environ.get("MAXT", "5400"))
    if os.environ.get("KEEP_AGENT", "1") == "1":
        if agent not in _KEEP:
            _KEEP[agent] = make(agent, 12345)
        A = _KEEP[agent]
    else:
        A = make(agent, seed)
    players = [A] + [make(o, seed + 101 * (i + 1)) for i, o in enumerate(opps)]
    n = len(players)
    ffa = n > 2
    n_rounds = 5 if ffa else 2 * 3 - 1 + 4
    wins = [0] * n
    kills = [0] * n
    rounds = []
    for r in range(n_rounds):
        seating = [(r + j) % n for j in range(n)]  # seat s holds player seating[s]
        bots = [players[p] for p in seating]
        res = play_round(BoomerangFuEnv, bots, arena, seed * 1000 + 1009 * r, jitter, maxt)
        me = seating.index(0)
        wp = seating[res["winner"]] if res["winner"] is not None else None
        if wp is not None:
            wins[wp] += 1
        for s in range(n):
            kills[seating[s]] += res["kills"][s]
        rounds.append(dict(win=wp == 0, draw=wp is None, died=not res["alive"][me], k=res["kills"][me], ticks=res["ticks"],
                           choice=getattr(A, "cur_name", None), sw=getattr(A, "switched", None), ms_max=res["ms_max"][me], ms_mean=res["ms_mean"][me],
                           n_acts=res["n_acts"][me], post=A.mp.state() if hasattr(A, "mp") else None,
                           bw=(A.bs.flush() or [w.tolist() for w in A.bs.windows]) if getattr(A, "record", False) else None,
                           # every seat's last two v2 obs + died label (outcome-classifier data)
                           fin=[(res["last"][s][0], res["last"][s][1], not res["alive"][s], res["ticks"], n, arena)
                                for s in range(n) if res["last"][s][1] is not None]))
        if not ffa and max(wins) >= 3:
            break
    if ffa:
        top = max(kills)
        mwin = kills[0] == top and kills.count(top) == 1
    else:
        top = max(wins)
        lead = [p for p in range(n) if wins[p] == top]
        mwin = (lead == [0]) or (len(lead) > 1 and 0 in lead and max(lead, key=lambda p: (kills[p], -p)) == 0)
    return dict(k=k, arena=arena, mwin=bool(mwin), wins=wins, kills=kills, rounds=rounds,
                sel=getattr(A, "debug_state", lambda: None)())


def wilson(x: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def summarize(agent, opps, R):
    N = len(R)
    mw = sum(r["mwin"] for r in R)
    rr = [x for r in R for x in r["rounds"]]
    rw = sum(x["win"] for x in rr)
    out = dict(agent=agent, opp="+".join(o.split("/")[-1] for o in opps), matches=N, match_win=round(mw / N, 3),
               match_ci=wilson(mw, N), rounds=len(rr), round_win=round(rw / len(rr), 3), round_ci=wilson(rw, len(rr)),
               round_draw=round(sum(x["draw"] for x in rr) / len(rr), 3),
               kills_per_round=round(float(np.mean([x["k"] for x in rr])), 3),
               kills_per_match=round(float(np.mean([r["kills"][0] for r in R])), 3),
               ms_mean=round(float(np.sum([x["ms_mean"] * x["n_acts"] for x in rr]) / max(1, sum(x["n_acts"] for x in rr))), 3),
               ms_max=round(float(max(x["ms_max"] for x in rr)), 2),
               per_arena={a: round(float(np.mean([r["mwin"] for r in R if r["arena"] == a])), 3) for a in _arenas()
                          if any(r["arena"] == a for r in R)})
    ch = [x["choice"] for x in rr if x["choice"]]
    if ch:
        out["choices"] = {c: ch.count(c) for c in sorted(set(ch))}
        # round win rate by the expert the selector played that round
        out["switches"] = sum(1 for x in rr if x.get("sw"))
        out["round_win_by_choice"] = {c: round(float(np.mean([x["win"] for x in rr if x["choice"] == c])), 3) for c in sorted(set(ch))}
    return out


if __name__ == "__main__":
    agent, opps = sys.argv[1], sys.argv[2].split("+")
    N, P = int(sys.argv[3]), int(sys.argv[4])
    base = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    outp = sys.argv[6] if len(sys.argv) > 6 else None
    R = []
    t0 = time.time()
    jobs = [(agent, opps, k, base + k) for k in range(N)]
    with Pool(P) as pool:
        for r in pool.imap_unordered(play_match, jobs, chunksize=1):
            R.append(r)
            if len(R) % 10 == 0 or len(R) == N:
                print(f"progress {len(R)}/{N} match_win {np.mean([x['mwin'] for x in R]):.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    R.sort(key=lambda r: r["k"])
    print("RESULT", json.dumps(summarize(agent, opps, R)), flush=True)
    if outp:
        F = [f for r in R for x in r["rounds"] for f in x["fin"] if f[0] is not None]
        np.savez_compressed(outp, prev=np.stack([f[0] for f in F]), last=np.stack([f[1] for f in F]),
                            died=np.array([f[2] for f in F]), ticks=np.array([f[3] for f in F]),
                            nplayers=np.array([f[4] for f in F]), arena=np.array([f[5] for f in F]),
                            rounds=np.array(json.dumps([[{k: v for k, v in x.items() if k != "fin"} for x in r["rounds"]]
                                                        for r in R])))
