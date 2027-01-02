"""Reproducible sim throughput benchmark.

Measures env steps/sec (one step = one 60 Hz tick for all 6 players) for:
  - single SimCore.step (Python loop, obs+rewards returned)
  - single SimCore.step_fast (physics only)
  - VecSimCore.step / step_into with N envs over all arenas (rayon, GIL released),
    1 thread and all threads, and 4N envs on all threads

Also prints a determinism checksum of the obs stream so behaviour changes are visible.

Usage: python scripts/bench_sim.py [--steps 20000] [--envs 64] [--arena rooms]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(arena: str) -> tuple[str, list[str], list[str]]:
    data = ROOT / "data"
    const = (data / "game_constants.json").read_text(encoding="utf-8")
    files = sorted((data / "arenas").glob("*.json"))
    ids = [f.stem for f in files]
    jsons = [f.read_text(encoding="utf-8") for f in files]
    return const, ids, jsons


def bench_single(args: argparse.Namespace) -> None:
    from bfu_sim.env import BoomerangFuEnv

    env = BoomerangFuEnv(arena_id=args.arena, record_replay=False)
    env.reset(seed=42)
    sim = env.sim
    rng = np.random.default_rng(42)
    pool = rng.uniform([-1, -1, 0, 0, 0], [1, 1, 1, 1, 1], size=(256, 6, 5)).astype(np.float32)

    for name, fn in (("SimCore.step", sim.step), ("SimCore.step_fast", sim.step_fast)):
        sim.reset(42)
        h = hashlib.sha256()
        resets = 0
        t0 = time.perf_counter()
        for i in range(args.steps):
            out = fn(pool[i & 255])
            if name == "SimCore.step":
                if i % 97 == 0:
                    h.update(out[0].tobytes())
                done = out[3]
            else:
                done = out[0]
            if done:
                resets += 1
                sim.reset(1000 + resets)
        dt = time.perf_counter() - t0
        extra = f" obs_sha={h.hexdigest()[:12]}" if name == "SimCore.step" else ""
        print(f"{name:22s} {args.steps / dt:10.0f} steps/s  (resets={resets}){extra}")


def bench_vec(args: argparse.Namespace) -> None:
    from bfu_sim import VecSimCore

    const, _ids, jsons = _load(args.arena)
    vec = VecSimCore(const, [jsons[_ids.index(a)] for a in args.maps.split(",")] if args.maps else jsons, args.envs, seed=7,
                     obs_version=args.obs)
    rng = np.random.default_rng(7)
    pool = rng.uniform([-1, -1, 0, 0, 0], [1, 1, 1, 1, 1], size=(16, args.envs, 6, 5)).astype(np.float32)
    bt = np.zeros((args.envs, 6), dtype=np.int32)
    if not args.self_play:
        bt[:, 1:] = 1  # opponents driven by built-in Rust bots
    vec.set_bot_types(bt)
    n = args.envs
    iters = max(50, args.steps * 4 // n)
    # Warm up past the start of episodes (all 6 alive = the most expensive ticks).
    for i in range(300):
        vec.step(pool[i & 15])
    threads = os.environ.get("RAYON_NUM_THREADS", "all")

    h = hashlib.sha256()
    t0 = time.perf_counter()
    for i in range(iters):
        out = vec.step(pool[i & 15])
        if i % 31 == 0:
            h.update(out[0].tobytes())
    dt = time.perf_counter() - t0
    mode = "self-play" if args.self_play else "vs-bots"
    print(f"[{mode}] VecSimCore.step      n={n:<4d} t={threads:>3s} {iters * n / dt:10.0f} env-steps/s"
          f"  obs_sha={h.hexdigest()[:12]}")

    if hasattr(vec, "set_ray_seats"):
        want = np.zeros((args.envs, 6), bool)
        want[:, 0] = True
        vec.set_ray_seats(want)
        t0 = time.perf_counter()
        for i in range(iters):
            vec.step(pool[i & 15])
        print(f"  step, rays for seat 0 only    {iters * n / (time.perf_counter() - t0):10.0f} env-steps/s")
        vec.set_ray_seats(None)

    if hasattr(vec, "step_into"):
        from bfu_sim import TICK_STATS_DIM

        OBS_DIM = out[0].shape[2]

        bufs = (
            np.empty((n, 6, OBS_DIM), np.float32), np.empty((n, 6), np.float32),
            np.empty((n, 6), bool), np.empty(n, bool), np.empty(n, bool),
            np.empty(n, np.int32), np.empty((n, 6, TICK_STATS_DIM), np.int32),
            np.empty((n, 6, OBS_DIM), np.float32),
        )
        t0 = time.perf_counter()
        for i in range(iters):
            vec.step_into(pool[(i + iters) & 15], *bufs)
        dt = time.perf_counter() - t0
        print(f"VecSimCore.step_into n={n:<4d} t={threads:>3s} {iters * n / dt:10.0f} env-steps/s")

        fs = args.frame_skip
        if fs > 1:
            it_fs = max(20, iters // fs)
            t0 = time.perf_counter()
            for i in range(it_fs):
                vec.step_into(pool[i & 15], *bufs, frame_skip=fs)
            dt = time.perf_counter() - t0
            dec = it_fs * n / dt
            print(f"  step_into frame_skip={fs}        {dec * fs:10.0f} ticks/s  {dec:9.0f} decisions/s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--arena", default="rooms")
    ap.add_argument("--maps", default="", help="maps of the batched runs, e.g. rooms,maze,enclosed (default: all)")
    ap.add_argument("--obs", type=int, default=1, help="obs version of the batched runs")
    ap.add_argument("--self-play", action="store_true",
                    help="all 6 seats are learner seats (default: seat 0 learner, 5 Rust bots)")
    ap.add_argument("--frame-skip", type=int, default=4, help="action repeat for the step_into row")
    ap.add_argument("--only", choices=["single", "vec"], default=None)
    args = ap.parse_args()
    if args.only == "single":
        bench_single(args)
        return
    if args.only == "vec":
        bench_vec(args)
        return
    bench_single(args)
    # rayon pool size is fixed per process: run each thread setting in a subprocess
    for envs, threads in ((args.envs, "1"), (args.envs, None), (args.envs * 4, None)):
        env = dict(os.environ)
        if threads:
            env["RAYON_NUM_THREADS"] = threads
        else:
            env.pop("RAYON_NUM_THREADS", None)
        subprocess.run(
            [sys.executable, __file__, "--only", "vec", "--steps", str(args.steps),
             "--envs", str(envs), "--arena", args.arena, "--frame-skip", str(args.frame_skip), "--maps", args.maps, "--obs", str(args.obs)]
            + (["--self-play"] if args.self_play else []),
            env=env, check=True,
        )


if __name__ == "__main__":
    main()
