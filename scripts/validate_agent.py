#!/usr/bin/env python3
"""Submission validator for Boomerang Fu AI Competition agents.

Verifies contract compliance and CPU inference latency (< 5.0 ms):
- Observation: flat float32 array, width 179 (v1), 269 (v2) or 167 (v3)
- Action:      np.ndarray, shape (5,),   dtype float32
               [move_x, move_y, throw_hold, dash, slash]
               bounds: low=[-1, -1, 0, 0, 0], high=[1, 1, 1, 1, 1]
- Stress suite: 200+ boundary, extreme, realistic, and random observations
- Determinism: repeatable outputs after reset()
- CPU Latency: 50 warmup + 1,000 timed passes; strict mean < 5.0 ms and p95 < 5.0 ms
- Optional live match check via `--with-env` when `bfu_sim` is installed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from training.agents import (
    ACTION_DIM,
    ACTION_HIGH,
    ACTION_LOW,
    OBS_DIM,
    OBS_DIM_V2,
    OBS_DIM_V3,
    agent_obs_version,
    obs_dim_for_version,
    load_agent,
)
from training.map_info import call_round_start, wants_map_state

BOUNDS_EPS: float = 1e-5


@dataclass
class LatencyStats:
    warmup_iters: int
    benchmark_iters: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    budget_ms: float
    passed: bool


@dataclass
class ValidationReport:
    agent_label: str
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    num_obs_tested: int = 0
    obs_dim: int = OBS_DIM
    latency: LatencyStats | None = None
    env_ticks_completed: int | None = None


def _make_realistic_obs(rng: np.random.Generator, obs_dim: int = OBS_DIM) -> np.ndarray:
    """Generate a spec-conformant synthetic float32(obs_dim,) observation."""
    if obs_dim == OBS_DIM_V3:
        obs = np.zeros(obs_dim, dtype=np.float32)
        obs[0] = rng.integers(2)
        for off in (1, 11):
            obs[off] = 1.0
            obs[off+1:off+3] = rng.uniform(-9, 9, size=2)
            obs[off+3] = rng.uniform(-np.pi, np.pi)
            obs[off+4] = 1.0
        obs[121:125] = (-15, -12, 15, 12)
        return obs
    if obs_dim == OBS_DIM_V2:
        return _make_realistic_obs_v2(rng)
    obs = np.zeros(obs_dim, dtype=np.float32)
    # Self (15): x, y, vx, vy, cos, sin, has_boom, dash_cd, slash_cd, charge, powerups[5]
    obs[0:2] = rng.uniform(-1.0, 1.0, size=2)
    obs[2:4] = rng.uniform(-1.0, 1.0, size=2)
    angle = float(rng.uniform(-np.pi, np.pi))
    obs[4] = np.cos(angle)
    obs[5] = np.sin(angle)
    obs[6] = float(rng.integers(0, 2))
    obs[7:10] = rng.uniform(0.0, 1.0, size=3)
    obs[10:15] = rng.integers(0, 2, size=5).astype(np.float32)

    # Other 5 players (35): (dx, dy, vx, vy, alive, has_boomerang, has_shield)
    for i in range(5):
        base = 15 + i * 7
        alive = float(rng.integers(0, 2))
        if alive > 0.5:
            obs[base : base + 4] = rng.uniform(-1.0, 1.0, size=4)
            obs[base + 4] = 1.0
            obs[base + 5] = float(rng.integers(0, 2))
            obs[base + 6] = float(rng.integers(0, 2))

    # Active boomerangs up to 12 slots (84): (dx, dy, vx, vy, is_mine, is_returning, is_explosive)
    num_booms = int(rng.integers(0, 7))
    for i in range(num_booms):
        base = 50 + i * 7
        obs[base : base + 4] = rng.uniform(-1.0, 1.0, size=4)
        obs[base + 4 : base + 7] = rng.integers(0, 2, size=3).astype(np.float32)

    # Power-up books up to 4 slots (12): (dx, dy, powerup_type_norm)
    num_books = int(rng.integers(0, 4))
    for i in range(num_books):
        base = 134 + i * 3
        obs[base : base + 2] = rng.uniform(-1.0, 1.0, size=2)
        obs[base + 2] = float(rng.integers(1, 6)) / 5.0

    # Environment (33): 16 rays * (wall_dist_norm, hazard_dist_norm) + zone_radius_norm
    obs[146:178] = rng.uniform(0.0, 1.0, size=32)
    obs[178] = float(rng.uniform(0.1, 1.0))

    return obs


def _make_realistic_obs_v2(rng: np.random.Generator) -> np.ndarray:
    """Synthetic obs v2 (277): see training/README.md for the layout."""
    obs = np.zeros(OBS_DIM_V2, dtype=np.float32)

    def player(off: int) -> None:
        ang = rng.uniform(-np.pi, np.pi)
        obs[off : off + 2] = (np.cos(ang), np.sin(ang))
        obs[off + 2] = float(rng.integers(0, 2))
        aiming = float(rng.integers(0, 2))
        obs[off + 3] = aiming
        obs[off + 4] = rng.uniform(0.0, 1.0) * aiming
        obs[off + 5 : off + 10] = (rng.random(5) < 0.15).astype(np.float32)

    obs[0:4] = rng.uniform(-1.0, 1.0, size=4)
    player(4)
    n_alive = int(rng.integers(0, 6))
    ids = rng.permutation(np.arange(1, 6))
    for i in range(5):
        off = 15 + i * 16
        if i < n_alive:
            obs[off : off + 4] = rng.uniform(-1.0, 1.0, size=4)
            obs[off + 4] = 1.0
            player(off + 5)
            obs[off + 15] = float(ids[i])
        else:
            obs[off + 15] = -1.0
    n_discs = int(rng.integers(0, 7))
    for i in range(12):
        off = 95 + i * 12
        if i < n_discs:
            obs[off : off + 4] = rng.uniform(-1.0, 1.0, size=4)
            obs[off + 4 : off + 6] = rng.uniform(-0.2, 0.2, size=2)
            obs[off + 6] = 1.0
            owner = int(rng.integers(-1, 6))
            obs[off + 7] = 1.0 if owner == 0 else 0.0
            obs[off + 8] = float(owner)
            obs[off + 9] = float(rng.integers(0, 2))
            obs[off + 10] = 0.0 if obs[off + 9] else float(rng.integers(0, 2))
            obs[off + 11] = float(rng.integers(0, 256)) / 256.0
        else:
            obs[off + 8] = -1.0
    obs[239:271] = rng.uniform(0.0, 1.0, size=32)
    shrink = float(rng.uniform(0.3, 1.0))
    obs[271:275] = (-shrink, -shrink, shrink, shrink)
    obs[275] = float(shrink < 1.0)
    obs[276] = float(n_alive + 1)
    return obs


def build_stress_observations(num_total: int, seed: int, obs_dim: int = OBS_DIM) -> list[tuple[str, np.ndarray]]:
    """Build >= 200 boundary, extreme, realistic, and random float32 observations."""
    rng = np.random.default_rng(seed)
    cases: list[tuple[str, np.ndarray]] = [
        ("all_zeros", np.zeros(obs_dim, dtype=np.float32)),
        ("all_ones", np.ones(obs_dim, dtype=np.float32)),
        ("all_minus_ones", -np.ones(obs_dim, dtype=np.float32)),
        ("extreme_pos_1e3", np.full(obs_dim, 1e3, dtype=np.float32)),
        ("extreme_neg_1e3", np.full(obs_dim, -1e3, dtype=np.float32)),
        ("extreme_pos_1e6", np.full(obs_dim, 1e6, dtype=np.float32)),
        ("extreme_neg_1e6", np.full(obs_dim, -1e6, dtype=np.float32)),
        (
            "alternating_1e4",
            np.where(np.arange(obs_dim) % 2 == 0, 1e4, -1e4).astype(np.float32),
        ),
        ("tiny_1e-7", np.full(obs_dim, 1e-7, dtype=np.float32)),
        ("tiny_neg_1e-7", np.full(obs_dim, -1e-7, dtype=np.float32)),
    ]

    # Single-feature boundary spikes across key observation sections
    for idx in (0, 6, 15, 50, 134, 146, 178) + ((OBS_DIM, obs_dim - 1) if obs_dim > OBS_DIM else ()):
        if idx >= obs_dim:
            continue
        spike = np.zeros(obs_dim, dtype=np.float32)
        spike[idx] = 100.0
        cases.append((f"spike_idx_{idx}", spike))

    remaining = max(200, num_total) - len(cases)
    n_realistic = remaining // 2
    n_uniform = remaining // 4
    n_gaussian = remaining - n_realistic - n_uniform

    for i in range(n_realistic):
        cases.append((f"realistic_{i}", _make_realistic_obs(rng, obs_dim)))
    for i in range(n_uniform):
        cases.append((f"uniform_{i}", rng.uniform(-1.0, 1.0, size=obs_dim).astype(np.float32)))
    for i in range(n_gaussian):
        cases.append((f"gaussian_{i}", rng.normal(0.0, 2.0, size=obs_dim).astype(np.float32)))

    return cases


def validate_single_action(action: Any, context: str) -> str | None:
    """Validate an action returned by `agent.act(obs)`. Returns an error string or None."""
    if not isinstance(action, np.ndarray):
        return f"[{context}] Expected np.ndarray, got {type(action).__name__}"
    if action.shape != (ACTION_DIM,):
        return f"[{context}] Expected shape ({ACTION_DIM},), got {action.shape}"
    if action.dtype != np.float32:
        return f"[{context}] Expected dtype float32, got {action.dtype}"
    if not np.all(np.isfinite(action)):
        return f"[{context}] Action contains NaN or Inf: {action!r}"
    if np.any(action < ACTION_LOW - BOUNDS_EPS) or np.any(action > ACTION_HIGH + BOUNDS_EPS):
        return (
            f"[{context}] Action out of bounds "
            f"(low={ACTION_LOW.tolist()}, high={ACTION_HIGH.tolist()}): {action.tolist()}"
        )
    return None


def _safe_reset(agent: Any) -> None:
    reset_fn = getattr(agent, "reset", None)
    if callable(reset_fn):
        reset_fn()


def _discover_default_arena() -> str:
    arenas_dir = REPO_ROOT / "data" / "arenas"
    if arenas_dir.is_dir():
        stems = sorted(p.stem for p in arenas_dir.glob("*.json"))
        if "rooms" in stems:
            return "rooms"
        if stems:
            return stems[0]
    return "rooms"


def run_live_env_check(
    agent: Any,
    *,
    arena_id: str | None,
    seed: int,
    max_steps: int,
) -> tuple[bool, int, str | None]:
    """Run a live match in BoomerangFuEnv with the candidate controlling `player_0`."""
    try:
        from bfu_sim import bots as bfu_bots
        from bfu_sim.env import BoomerangFuEnv
    except ImportError as exc:
        return (
            False,
            0,
            f"--with-env requires `bfu_sim` to be built and installed: {exc}",
        )

    chosen_arena = arena_id or _discover_default_arena()
    agent_version = agent_obs_version(agent)
    env = BoomerangFuEnv(
        arena_id=chosen_arena, record_replay=False, powerups_enabled=False,
        active_players=2 if agent_version == 3 else 6, obs_version=3 if agent_version == 3 else 1,
    )
    try:
        observations, _ = env.reset(seed=seed)
        _safe_reset(agent)
        map_info = env.get_map_info()
        call_round_start(agent, map_info)
        bot_classes = [bfu_bots.ChaserBot, bfu_bots.BoomerangSpammerBot, bfu_bots.RandomBot]
        bot_rng = np.random.default_rng(seed + 7919)
        opponents = {
            f"player_{i}": bot_classes[(i - 1) % len(bot_classes)](
                seed=int(bot_rng.integers(0, 2**31 - 1))
            )
            for i in range(1, 6)
        }
        for bot in opponents.values():
            _safe_reset(bot)

        ticks = 0
        while env.agents and ticks < max_steps:
            actions: dict[str, np.ndarray] = {}
            for agent_id in env.agents:
                obs = np.asarray(observations[agent_id], dtype=np.float32)
                if agent_id == "player_0":
                    if agent_version != 3 and wants_map_state(agent):
                        agent.observe_map(env.get_map_state(map_info))
                    if agent_version == 2:
                        obs = env.get_observations_version(agent_version)[agent_id]
                    act = agent.act(obs)
                    err = validate_single_action(act, f"live_env_tick_{ticks}")
                    if err is not None:
                        return False, ticks, err
                    actions[agent_id] = act
                else:
                    if agent_version == 3:
                        obs = env.get_observations_version(1)[agent_id]
                    actions[agent_id] = opponents[agent_id].act(obs)

            observations, _, terminations, truncations, _ = env.step(actions)
            ticks += 1
            if all(terminations.get(a, False) or truncations.get(a, False) for a in env.possible_agents):
                break
        return True, ticks, None
    finally:
        close_fn = getattr(env, "close", None)
        if callable(close_fn):
            close_fn()


def validate_agent_instance(
    agent: Any,
    *,
    agent_label: str,
    num_tests: int = 256,
    warmup: int = 50,
    benchmark_iters: int = 1000,
    max_latency_ms: float = 5.0,
    seed: int = 42,
    check_determinism: bool = True,
    with_env: bool = False,
    arena_id: str | None = None,
    env_max_steps: int = 1800,
) -> ValidationReport:
    """Run the complete validation suite on an instantiated agent."""
    report = ValidationReport(agent_label=agent_label, passed=True)
    try:
        obs_dim = obs_dim_for_version(agent_obs_version(agent))
    except (TypeError, ValueError) as exc:
        report.checks["interface"] = False
        report.errors.append(f"Invalid obs_version: {exc}")
        report.passed = False
        return report
    report.obs_dim = obs_dim

    # 1. Interface check
    if not callable(getattr(agent, "act", None)):
        report.checks["interface"] = False
        report.errors.append("Agent object does not expose a callable `act(obs)` method.")
        report.passed = False
        return report
    report.checks["interface"] = True

    # 2. Boundary & random observation stress suite (>= 200 vectors)
    _safe_reset(agent)
    cases = build_stress_observations(num_total=max(200, num_tests), seed=seed, obs_dim=obs_dim)
    report.num_obs_tested = len(cases)
    stress_ok = True
    for name, obs in cases:
        try:
            obs_copy = obs.copy()
            action = agent.act(obs_copy)
        except Exception as exc:  # noqa: BLE001 - report arbitrary user agent crashes cleanly
            report.errors.append(f"[{name}] agent.act() raised {type(exc).__name__}: {exc}")
            stress_ok = False
            break
        err = validate_single_action(action, name)
        if err is not None:
            report.errors.append(err)
            stress_ok = False
            break
    report.checks["stress_suite"] = stress_ok
    if not stress_ok:
        report.passed = False

    # 3. Determinism check
    if check_determinism:
        rng = np.random.default_rng(seed + 999)
        probe_obs = [_make_realistic_obs(rng, obs_dim) for _ in range(10)]
        det_ok = True
        try:
            _safe_reset(agent)
            run_a = [np.asarray(agent.act(o.copy()), dtype=np.float32) for o in probe_obs]
            _safe_reset(agent)
            run_b = [np.asarray(agent.act(o.copy()), dtype=np.float32) for o in probe_obs]
            for idx, (a, b) in enumerate(zip(run_a, run_b, strict=True)):
                if a.shape != b.shape or not np.allclose(a, b, atol=1e-6, rtol=0.0):
                    report.errors.append(
                        f"[determinism] Output diverged on probe {idx}: {a.tolist()} vs {b.tolist()}"
                    )
                    det_ok = False
                    break
        except Exception as exc:  # noqa: BLE001
            report.errors.append(f"[determinism] Exception during check: {type(exc).__name__}: {exc}")
            det_ok = False
        report.checks["determinism"] = det_ok
        if not det_ok:
            report.passed = False

    # 4. CPU latency benchmark (50 warmup + 1,000 timed passes)
    if stress_ok:
        rng = np.random.default_rng(seed + 1337)
        bench_pool = [_make_realistic_obs(rng, obs_dim) for _ in range(64)]
        _safe_reset(agent)
        for i in range(warmup):
            agent.act(bench_pool[i % len(bench_pool)])

        latencies_ms = np.empty(benchmark_iters, dtype=np.float64)
        for i in range(benchmark_iters):
            obs_i = bench_pool[i % len(bench_pool)]
            t0 = time.perf_counter_ns()
            agent.act(obs_i)
            t1 = time.perf_counter_ns()
            latencies_ms[i] = (t1 - t0) / 1e6

        mean_ms = float(np.mean(latencies_ms))
        p50_ms = float(np.percentile(latencies_ms, 50))
        p95_ms = float(np.percentile(latencies_ms, 95))
        p99_ms = float(np.percentile(latencies_ms, 99))
        max_ms = float(np.max(latencies_ms))
        latency_ok = (mean_ms < max_latency_ms) and (p95_ms < max_latency_ms)

        report.latency = LatencyStats(
            warmup_iters=warmup,
            benchmark_iters=benchmark_iters,
            mean_ms=mean_ms,
            p50_ms=p50_ms,
            p95_ms=p95_ms,
            p99_ms=p99_ms,
            max_ms=max_ms,
            budget_ms=max_latency_ms,
            passed=latency_ok,
        )
        report.checks["cpu_latency"] = latency_ok
        if not latency_ok:
            report.errors.append(
                f"[cpu_latency] Exceeded {max_latency_ms:.2f} ms budget "
                f"(mean={mean_ms:.3f} ms, p95={p95_ms:.3f} ms, p99={p99_ms:.3f} ms)."
            )
            report.passed = False
    else:
        report.checks["cpu_latency"] = False

    # 5. Optional live environment check
    if with_env:
        env_ok, ticks, env_err = run_live_env_check(
            agent,
            arena_id=arena_id,
            seed=seed,
            max_steps=env_max_steps,
        )
        report.env_ticks_completed = ticks
        report.checks["live_env"] = env_ok
        if not env_ok:
            report.errors.append(env_err or "[live_env] Unknown environment validation error.")
            report.passed = False

    return report


def _print_report(report: ValidationReport, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(asdict(report), indent=2))
        return

    status = "PASS" if report.passed else "FAIL"
    print(f"=== Boomerang Fu Agent Validation: {status} ===")
    print(f"Agent:          {report.agent_label}")
    print(f"Contract:       obs=float32({report.obs_dim},) -> action=float32({ACTION_DIM},)")
    print(f"Obs Tested:     {report.num_obs_tested}")
    for check_name, ok in report.checks.items():
        print(f"  - {check_name:<14}: {'PASS' if ok else 'FAIL'}")

    if report.latency is not None:
        lat = report.latency
        print(
            f"CPU Latency ({lat.benchmark_iters} iters, {lat.warmup_iters} warmup, "
            f"budget < {lat.budget_ms:.2f} ms):"
        )
        print(
            f"  mean={lat.mean_ms:.4f} ms | p50={lat.p50_ms:.4f} ms | "
            f"p95={lat.p95_ms:.4f} ms | p99={lat.p99_ms:.4f} ms | max={lat.max_ms:.4f} ms"
        )

    if report.env_ticks_completed is not None:
        print(f"Live Env Ticks: {report.env_ticks_completed}")

    if report.errors:
        print("Errors:")
        for err in report.errors:
            print(f"  * {err}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a Boomerang Fu agent submission for contract compliance and <5ms CPU latency."
    )
    parser.add_argument(
        "--agent",
        type=str,
        default=None,
        help="Agent spec: `module:ClassName`, `path/to/agent.py[:ClassName]`, `.onnx`, `.pt`, or `.npz`.",
    )
    parser.add_argument(
        "--onnx",
        type=str,
        default=None,
        help="Path to an `.onnx` model file (runs on CPUExecutionProvider).",
    )
    parser.add_argument(
        "--torch",
        type=str,
        default=None,
        help="Path to a CPU-safe PyTorch `.pt` checkpoint.",
    )
    parser.add_argument(
        "--agent-kwargs",
        type=str,
        default=None,
        help="Optional JSON dict of keyword arguments passed to the agent constructor.",
    )
    parser.add_argument(
        "--num-tests",
        type=int,
        default=256,
        help="Number of boundary + random observations to test (minimum 200; default 256).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
        help="Untimed warmup passes before CPU latency benchmarking (default 50).",
    )
    parser.add_argument(
        "--benchmark-iters",
        type=int,
        default=1000,
        help="Timed forward passes for CPU latency benchmarking (default 1000).",
    )
    parser.add_argument(
        "--max-latency-ms",
        type=float,
        default=5.0,
        help="Strict maximum mean & p95 CPU latency in milliseconds (default 5.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="PRNG seed for synthetic test observations and live match check.",
    )
    parser.add_argument(
        "--allow-stochastic",
        action="store_true",
        help="Skip strict determinism verification after reset().",
    )
    parser.add_argument(
        "--with-env",
        action="store_true",
        help="Also run a live match check in `bfu_sim.env.BoomerangFuEnv`.",
    )
    parser.add_argument(
        "--arena",
        type=str,
        default=None,
        help="Arena ID to use with `--with-env` (defaults to `rooms` if present in data/arenas/).",
    )
    parser.add_argument(
        "--env-max-steps",
        type=int,
        default=1800,
        help="Maximum ticks to step during `--with-env` check (default 1800).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON validation report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # Enforce CPU-only execution during submission validation.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    args = parse_args(argv)
    if args.agent is None and args.onnx is None and args.torch is None:
        print(
            "Error: Provide at least one of `--agent`, `--onnx`, or `--torch`.",
            file=sys.stderr,
        )
        return 1

    kwargs: dict[str, Any] = {}
    if args.agent_kwargs:
        try:
            parsed = json.loads(args.agent_kwargs)
            if not isinstance(parsed, dict):
                raise TypeError("--agent-kwargs must decode to a JSON object.")
            kwargs = parsed
        except (ValueError, TypeError) as exc:
            print(f"Error parsing --agent-kwargs: {exc}", file=sys.stderr)
            return 1

    label = args.agent or args.onnx or args.torch or "unknown"
    try:
        agent = load_agent(
            args.agent,
            onnx_path=args.onnx,
            torch_path=args.torch,
            kwargs=kwargs,
        )
    except Exception as exc:  # noqa: BLE001 - cleanly report agent load errors
        report = ValidationReport(
            agent_label=str(label),
            passed=False,
            checks={"load": False},
            errors=[f"[load] Failed to load agent '{label}': {type(exc).__name__}: {exc}"],
        )
        _print_report(report, as_json=args.json)
        return 1

    report = validate_agent_instance(
        agent,
        agent_label=str(label),
        num_tests=args.num_tests,
        warmup=args.warmup,
        benchmark_iters=args.benchmark_iters,
        max_latency_ms=args.max_latency_ms,
        seed=args.seed,
        check_determinism=not args.allow_stochastic,
        with_env=args.with_env,
        arena_id=args.arena,
        env_max_steps=args.env_max_steps,
    )
    _print_report(report, as_json=args.json)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
