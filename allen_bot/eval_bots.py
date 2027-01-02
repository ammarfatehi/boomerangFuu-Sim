"""Quick arena: seats 0..2 run one controller, 3..5 another. Reports wins / kills / parries per seat group.

python -m allen_bot.eval_bots --a aimbot --b chaser --envs 64 --ticks 20000
"""
from __future__ import annotations

import os

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bfu_sim._sim_core import VecSimCore
from allen_bot.aimbot import AimBot

ROOT = Path(__file__).resolve().parents[1]
RUST_BOTS = {"random": 1, "chaser": 2, "spammer": 3}
STAT = {"kills": 0, "deaths": 2, "d_boom": 5, "d_slash": 6, "d_hazard": 3, "d_sd": 4, "self_k": 1, "parries": 8, "throws": 12, "slashes": 14, "pickups": 10}


def at_the_door(arena_json: str, k: int) -> str:
    """D319, "maze~1": the same map, and the two start at moving wall k (from 1): one where the wall stands after the next switch, the other in front of the nearest switch
    (each up to 1.5 from there by the tournament's own jitter, and who gets which place is a coin, as on any map). For practice starts of a bot that shall learn to squish."""
    a = json.loads(arena_json); m = a["moving_walls"][k - 1]["positions"][1]
    s = min(a["switches"], key=lambda s: (s["x"] - m["x"]) ** 2 + (s["y"] - m["y"]) ** 2)
    a["player_spawns"] = [{"x": s["x"] + .9 * s["up_x"], "y": s["y"] + .9 * s["up_y"]}, {"x": m["x"], "y": m["y"]}]
    return json.dumps(a)


def load_world(arena_glob: str = "*.json"):
    const = (ROOT / "data" / "game_constants.json").read_text()
    files = sorted((ROOT / "data" / "arenas").glob(arena_glob))
    only = os.environ.get("ALLEN_ARENAS")  # D73: e.g. "rooms,maze,enclosed" = the tournament maps
    if only and arena_glob == "*.json":
        want = [n.strip() for n in only.split(",") if n.strip()]
        files = [ROOT / "data" / "arenas" / f"{n.partition('~')[0]}.json" for n in want]
        missing = [str(f) for f in files if not f.exists()]
        assert not missing, f"ALLEN_ARENAS: no such arena {missing}"
    jsons = [f.read_text() for f in files]
    if only and arena_glob == "*.json":
        jsons = [at_the_door(j, int(n.partition("~")[2])) if "~" in n else j for j, n in zip(jsons, want)]
    wh = []
    for j in jsons:
        b = json.loads(j)["bounds"]
        wh.append((b["max_x"] - b["min_x"], b["max_y"] - b["min_y"]))
    return const, jsons, np.array(wh, dtype=np.float32)


def make_controller(name: str, seed: int):
    if name.startswith("aimbot"):
        skill = float(name.split(":")[1]) if ":" in name else 1.0
        return AimBot(skill=skill, seed=seed)
    return None  # rust bot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="aimbot")
    ap.add_argument("--b", default="chaser")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--ticks", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    const, jsons, arena_wh = load_world()
    vec = VecSimCore(const, jsons, args.envs, seed=args.seed, active_players=6, powerups_enabled=False)
    N = args.envs
    groups = {"A": [0, 1, 2], "B": [3, 4, 5]}
    names = {"A": args.a, "B": args.b}
    ctrl = {g: make_controller(names[g], args.seed + i) for i, g in enumerate(groups)}
    bot_types = np.zeros((N, 6), dtype=np.int32)
    for g, seats in groups.items():
        if ctrl[g] is None:
            bot_types[:, seats] = RUST_BOTS[names[g]]

    obs = np.asarray(vec.get_observations())  # (N, 6, 179)
    totals = {g: {k: 0 for k in STAT} | {"wins": 0} for g in groups}
    episodes = 0
    t0 = time.time()
    for _ in range(args.ticks):
        actions = np.zeros((N, 6, 5), dtype=np.float32)
        wh = arena_wh[np.asarray(vec.get_arena_indices())]
        for g, seats in groups.items():
            if ctrl[g] is not None:
                o = obs[:, seats].reshape(-1, obs.shape[-1])
                w = np.repeat(wh, len(seats), axis=0)
                actions[:, seats] = ctrl[g].act(o, w).reshape(N, len(seats), 5)
        out = vec.step(actions, bot_types)
        obs, _rew, _alive, done, trunc, winner, stats = (np.asarray(x) for x in out[:7])
        for g, seats in groups.items():
            for k, i in STAT.items():
                totals[g][k] += int(stats[:, seats, i].sum())
            totals[g]["wins"] += int(np.isin(winner[done], seats).sum())
        episodes += int((done | trunc).sum())
    dt = time.time() - t0
    print(f"{episodes} episodes, {args.ticks * N / dt:,.0f} env-steps/s")
    for g in groups:
        t = totals[g]
        print(f"{g} {names[g]:>10}: win {t['wins'] / max(episodes, 1):.1%}  " +
              "  ".join(f"{k} {v}" for k, v in t.items() if k != "wins"))


if __name__ == "__main__":
    main()
