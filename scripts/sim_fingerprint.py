"""Bit-exact determinism fingerprint of the sim over every arena.

Runs SimCore with fixed random actions on each arena (with resets), hashing the full obs,
reward, alive and tick-stat streams, plus a VecSimCore run with built-in bots. Two builds
with identical behaviour print identical hashes; use it to check perf work changes nothing:

    python scripts/sim_fingerprint.py > before.txt   # on the old build
    python scripts/sim_fingerprint.py > after.txt    # on the new build
    diff before.txt after.txt
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

from bfu_sim import SimCore, VecSimCore, _sim_core

DATA = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=3000)
    args = ap.parse_args()
    print(f"build: {_sim_core.__file__}", file=sys.stderr)  # two builds to compare: make sure it is the one you mean
    const = (DATA / "game_constants.json").read_text(encoding="utf-8")
    files = sorted((DATA / "arenas").glob("*.json"))
    total = hashlib.sha256()
    for i, f in enumerate(files):
        arena = f.read_text(encoding="utf-8")
        sim = SimCore(const, arena, 1)
        sim.reset(1, 6)
        rng = np.random.default_rng(1000 + i)
        acts = rng.uniform([-1, -1, 0, 0, 0], [1, 1, 1, 1, 1], size=(args.ticks, 6, 5)).astype(np.float32)
        acts[:, :, 2:] = (acts[:, :, 2:] > 0.85).astype(np.float32)
        h = hashlib.sha256()
        resets = 0
        for t in range(args.ticks):
            obs, rew, alive, done, trunc, win = sim.step(acts[t])
            h.update(obs.tobytes())
            h.update(rew.tobytes())
            h.update(alive.tobytes())
            h.update(sim.get_tick_stats().tobytes())
            h.update(bytes([done, trunc, 255 if win is None else win]))
            if done:
                resets += 1
                sim.reset(100 + resets, 6)
        print(f"{f.stem:24s} {h.hexdigest()[:16]} resets={resets}")
        total.update(h.digest())
    jsons = [f.read_text(encoding="utf-8") for f in files]
    for obs_version in (1, 2):
        try:
            vec = VecSimCore(const, jsons, 32, seed=3, obs_version=obs_version)
        except TypeError:  # build without obs versions
            if obs_version != 1:
                continue
            vec = VecSimCore(const, jsons, 32, seed=3)
        bt = np.zeros((32, 6), dtype=np.int32)
        bt[:, 1:] = 1
        bt[::2, 1:] = 2
        vec.set_bot_types(bt)
        rng = np.random.default_rng(5)
        hv = hashlib.sha256()
        for _ in range(args.ticks):
            for arr in vec.step(rng.uniform(-1, 1, size=(32, 6, 5)).astype(np.float32)):
                hv.update(arr.tobytes())
        print(f"{f'VecSimCore(bots, obs v{obs_version})':24s} {hv.hexdigest()[:16]}")
        total.update(hv.digest())
    print(f"TOTAL {total.hexdigest()}")


if __name__ == "__main__":
    main()
