"""Week 1 round robin for exported PPO .npz policies, on CPU or a single CUDA GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

from bfu_sim import BoomerangFuEnv
from training.agents import ACTION_HIGH, ACTION_LOW, NumpyMLPSubmission, OBS_DIM_V3
from training.map_info import call_round_start

ARENAS = ("rooms", "enclosed", "maze")
SEATS = ("player_0", "player_1")


def fixtures(names, seed):
    """Pair in ASCII order using the wiki's circle schedule and unsigned seed arithmetic."""
    order = sorted(names)
    if not 2 <= len(order) <= 64 or len(set(order)) != len(order):
        raise ValueError("Expected 2–64 distinct handles")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    if len(order) % 2:
        order.append(None)
    for day in range(1, len(order)):
        for i in range(len(order) // 2):
            pair = (order[i], order[-1-i])
            if None in pair:
                continue
            a, b = sorted(pair)
            for j in range(12):
                seats = (a, b) if j % 2 == 0 else (b, a)
                yield day, j + 1, ARENAS[j // 4], (seed + j // 2) % 2**32, seats
        order.insert(1, order.pop())


def standings(names, series):
    """Apply head-to-head once within each group tied on series points."""
    rows = {name: dict(handle=name, points=0, head=0, diff=0, wins=0) for name in sorted(names)}
    for a, b, x, y in series:
        for name, own, other in ((a, x, y), (b, y, x)):
            row = rows[name]
            row["points"] += 3 if own > other else int(own == other)
            row["diff"] += own - other
            row["wins"] += own
    for a, b, x, y in series:
        if rows[a]["points"] == rows[b]["points"]:
            rows[a]["head"] += 3 if x > y else int(x == y)
            rows[b]["head"] += 3 if y > x else int(x == y)

    def key(row):
        return row["points"], row["head"], row["diff"], row["wins"]

    table = sorted(rows.values(), key=key, reverse=True)
    for i, row in enumerate(table):
        row["rank"] = table[i-1]["rank"] if i and key(table[i-1]) == key(row) else i + 1
    return table


class Export:
    """Load only numeric PPO exports. No submitted Python or pickle execution."""

    def __init__(self, path, device):
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        policy = NumpyMLPSubmission.from_npz(path)
        if policy.obs_version != 3:
            raise ValueError(f"{path} is not a Week 1 checkpoint")
        size = OBS_DIM_V3
        params = 0
        for w, b in zip(policy._weights, policy._biases, strict=True):
            if b.ndim != 1 or w.shape != (size, b.size) or not b.size:
                raise ValueError("Invalid dense layer")
            size = b.size
            params += w.size + b.size
        if size != 5 or params > 1_000_000:
            raise ValueError("Expected five outputs and at most 1M parameters")
        with np.load(path, allow_pickle=False) as arrays:
            if sum(arrays[k].nbytes for k in arrays.files) > 4 * 1024**2:
                raise ValueError("Weight budget exceeded")
            if any(not np.isfinite(arrays[k]).all() for k in arrays.files):
                raise ValueError("Non-finite model data")
        self.device = device
        self.policy = policy
        if device == "cuda:0":
            import torch

            self.torch = torch
            self.stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(self.stream):
                tensor = lambda x: torch.as_tensor(x, device=device)
                self.layers = [(tensor(w), tensor(b)) for w, b in zip(policy._weights, policy._biases, strict=True)]
                self.norm = None if policy._obs_mean is None else (
                    tensor(policy._obs_mean), tensor(policy._obs_inv_std)
                )
            self.stream.synchronize()

    def act(self, obs):
        if self.device == "cpu":
            return self.policy.act(obs)
        torch = self.torch
        with torch.cuda.stream(self.stream), torch.inference_mode():
            x = torch.as_tensor(obs.copy(), device=self.device).clamp(-100, 100)
            if self.norm is not None:
                x = ((x - self.norm[0]) * self.norm[1]).clamp(-10, 10)
            for w, b in self.layers[:-1]:
                x = (x @ w + b).tanh()
            w, b = self.layers[-1]
            logits = x @ w + b
            result = torch.cat((logits[:2].tanh(), (logits[2:] > 0).float())).cpu().numpy()
        self.stream.synchronize()
        return result


class Controller:
    """Per-game policy state. Repeat levels on a miss, letting the core detect edges."""

    def __init__(self, policy, arena):
        self.policy = policy
        self.previous = np.zeros(5, np.float32)
        self.late = 0
        self.times = []
        self.fault = None
        call_round_start(policy, arena)

    def decide(self, obs):
        start = time.perf_counter_ns()
        try:
            action = self.policy.act(obs)
            if (not isinstance(action, np.ndarray) or action.shape != (5,) or action.dtype != np.float32
                    or not action.flags.c_contiguous or not np.isfinite(action).all()
                    or (action < ACTION_LOW).any() or (action > ACTION_HIGH).any()):
                self.fault = "invalid output"
        except Exception as exc:
            self.fault = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter_ns() - start
        self.times.append(elapsed)
        if self.fault is None:
            if elapsed > 4_000_000:
                self.late += 1
                if elapsed > 12_000_000 or self.late >= 3:
                    self.fault = "deadline"
            else:
                self.previous[:] = action
        return self.previous


def play(env, arena, seed, seats, policies):
    obs, _ = env.reset(seed=seed, options={"arena_id": arena})
    geometry = env.get_map_info()
    controllers = [Controller(policies[name], geometry) for name in seats]
    tick = 0
    faults = {}
    while env.agents:
        actions = {}
        for i in ((0, 1) if tick % 2 == 0 else (1, 0)):
            controller = controllers[i]
            actions[SEATS[i]] = controller.decide(obs[SEATS[i]])
            if controller.fault:
                faults[seats[i]] = controller.fault
        if faults:
            break
        obs, _, _, _, _ = env.step(actions)
        tick += 1
    if faults:
        winner = next((s for s in seats if s not in faults), None)
    else:
        winner = None if env.sim.winner_id is None else seats[env.sim.winner_id]
    return dict(arena=arena, seed=seed, seats=seats, winner=winner, ticks=tick, faults=faults,
                late=[c.late for c in controllers], times_ns=[c.times for c in controllers])


def run_league(policies, seed, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    env = BoomerangFuEnv(arena_id="rooms", active_players=2, powerups_enabled=False,
                         merged_dash_slash=False, obs_version=3)
    faults = Counter()
    disqualified = set()
    games = []
    series = []
    try:
        with (out_dir / "timings.jsonl").open("w", encoding="utf8") as timings:
            for day, index, arena, game_seed, seats in fixtures(policies, seed):
                if disqualified.intersection(seats):
                    continue
                if index == 1:
                    wins = Counter()
                game = play(env, arena, game_seed, seats, policies)
                game.update(matchday=day, game=index)
                timings.write(json.dumps(dict(id=len(games), times_ns=game.pop("times_ns"))) + "\n")
                games.append(game)
                wins[game["winner"]] += 1
                faults.update(game["faults"].keys())
                disqualified.update(k for k in seats if faults[k] >= 2)
                if index == 12:
                    a, b = sorted(seats)
                    series.append((a, b, wins[a], wins[b]))
    finally:
        env.close()
    valid = [s for s in series if not disqualified.intersection(s[:2])]
    table = standings(set(policies) - disqualified, valid)
    report = dict(seed=seed, games=games, standings=table, disqualified=sorted(disqualified),
                  champions=[r["handle"] for r in table if len(table) >= 2 and r["rank"] == 1])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entrants", nargs="+", help="handle=path/to/policy.npz")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/week1-eval"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    policies = {}
    for entry in args.entrants:
        handle, _, filename = entry.partition("=")
        if not re.fullmatch("[a-z0-9_]{3,24}", handle) or handle in policies or not filename.endswith(".npz"):
            parser.error("Expected unique handle=policy.npz entries")
        policies[handle] = Export(filename, args.device)
    # Stateless feed-forward weights can be shared between games. Warm up before timing.
    for policy in policies.values():
        for _ in range(200):
            policy.act(np.zeros(OBS_DIM_V3, np.float32))
    result = run_league(policies, args.seed, args.out_dir)
    result["device"] = args.device
    result["artifacts"] = {k: v.sha256 for k, v in policies.items()}
    (args.out_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(f"{len(result['games'])} games. Standings: {result['standings']}. DQ: {result['disqualified']}")


if __name__ == "__main__":
    main()
