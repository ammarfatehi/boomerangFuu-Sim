"""Phase 2 exit gate: single-core performance benchmark (>= 10,000 steps/sec)."""

from __future__ import annotations

import time

import numpy as np

from bfu_sim.env import BoomerangFuEnv


def test_single_core_step_benchmark() -> None:
    """Assert single-core headless throughput >= 10,000 steps/sec."""
    env = BoomerangFuEnv(arena_id="bamboo_courtyard", record_replay=False)
    env.reset(seed=42)

    # Pre-generate deterministic non-trivial actions so physics exercises movement/throw/dash/slash
    rng = np.random.default_rng(42)
    action_pool = rng.uniform(
        low=[-1.0, -1.0, 0.0, 0.0, 0.0],
        high=[1.0, 1.0, 1.0, 1.0, 1.0],
        size=(256, 6, 5),
    ).astype(np.float32)

    # 1. Benchmark Rust SimCore directly (6-agent simultaneous ticks/sec)
    sim = env.sim
    for i in range(500):
        _, _, _, done, _, _ = sim.step(action_pool[i & 255])
        if done:
            sim.reset(i + 1)

    n_sim_steps = 30_000
    t0 = time.perf_counter()
    resets = 0
    for i in range(n_sim_steps):
        _, _, _, done, _, _ = sim.step(action_pool[i & 255])
        if done:
            resets += 1
            sim.reset(1000 + resets)
    dt_sim = time.perf_counter() - t0
    sim_sps = n_sim_steps / dt_sim

    # 2. Benchmark full Python PettingZoo BoomerangFuEnv.step() wrapper
    dict_pool = [
        {f"player_{p}": action_pool[k, p] for p in range(6)}
        for k in range(256)
    ]
    env.reset(seed=42)
    for i in range(500):
        if not env.agents:
            env.reset(seed=i + 1)
        env.step(dict_pool[i & 255])

    n_env_steps = 20_000
    t1 = time.perf_counter()
    env_resets = 0
    for i in range(n_env_steps):
        if not env.agents:
            env_resets += 1
            env.reset(seed=2000 + env_resets)
        env.step(dict_pool[i & 255])
    dt_env = time.perf_counter() - t1
    env_sps = n_env_steps / dt_env

    print(
        f"\n[BENCH] SimCore.step(): {sim_sps:,.0f} steps/sec ({n_sim_steps:,} steps in {dt_sim:.3f}s) | "
        f"BoomerangFuEnv.step(): {env_sps:,.0f} steps/sec ({n_env_steps:,} steps in {dt_env:.3f}s)"
    )

    assert sim_sps >= 10_000.0, f"SimCore throughput {sim_sps:,.0f} < 10,000 steps/sec"
    assert env_sps >= 10_000.0, f"BoomerangFuEnv throughput {env_sps:,.0f} < 10,000 steps/sec"
