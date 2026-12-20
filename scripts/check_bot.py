#!/usr/bin/env python3
"""Check a bot against the frozen release interface (docs/BOT_INTERFACE.md). Run before submitting.

    python scripts/check_bot.py submissions/yourname            # a submission folder (bot.json or one model)
    python scripts/check_bot.py --spec path/to/agent.py:MyBot     # or a spec, as training/agents.load_agent takes
    python scripts/check_bot.py submissions/yourname --json report.json

Exits 0 only if every check passes. Each FAIL says what is wrong and what the contract expects.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.agents import ACTION_DIM, ACTION_HIGH, ACTION_LOW, OBS_DIMS  # noqa: E402

ALLOWED_OBS = (1, 2)
LIVE_ARENAS = MATCH_ARENAS = ("rooms", "maze", "enclosed")
OBS_TOL = 2e-3


class Report:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def add(self, name: str, ok: bool, detail: str = "", warn: str = "") -> bool:
        self.checks.append({"check": name, "ok": bool(ok), "detail": detail, "warn": warn})
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name:<16} {detail}")
        if warn:
            print(f"       {'':<16} warning: {warn}")
        return ok

    @property
    def passed(self) -> bool:
        return all(c["ok"] for c in self.checks)


def action_problem(raw: Any) -> str | None:
    """Why `raw` breaks the action contract (None if it is fine as returned)."""
    if not isinstance(raw, np.ndarray):
        return f"act() returned {type(raw).__name__}, expected np.ndarray"
    if raw.shape != (ACTION_DIM,):
        return f"act() returned shape {raw.shape}, expected ({ACTION_DIM},)"
    if raw.dtype != np.float32:
        return f"act() returned dtype {raw.dtype}, expected float32"
    if not np.all(np.isfinite(raw)):
        return f"act() returned non-finite values {raw.tolist()}"
    if np.any(raw < ACTION_LOW - 1e-6) or np.any(raw > ACTION_HIGH + 1e-6):
        return (f"act() returned {np.round(raw, 3).tolist()} outside [-1,1]x2 + [0,1]x3 "
                f"(move in [-1,1]; throw_hold/dash/slash in [0,1], >= 0.5 = pressed)")
    return None


class Spy:
    """Wraps the bot: records every call, its result and errors, and enforces the contract per call."""

    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self.obs_version = getattr(bot, "obs_version", 1)
        self.problems: list[str] = []
        self.acts = 0
        self.times: list[float] = []
        self.map_seconds = 0.0

    def _note(self, msg: str) -> None:
        if len(self.problems) < 20 and msg not in self.problems:
            self.problems.append(msg)

    def reset(self, seed: int | None = None) -> None:
        self.map_seconds = 0.0
        fn = getattr(self.bot, "reset", None)
        if callable(fn):
            try:
                fn(seed=seed)
            except TypeError:
                fn()

    def on_round_start(self, map_info: dict[str, Any]) -> None:
        fn = getattr(self.bot, "on_round_start", None)
        if callable(fn):
            fn(map_info)

    def observe_map(self, map_state: dict[str, Any]) -> None:
        fn = getattr(self.bot, "observe_map", None)
        if callable(fn):
            start = time.perf_counter()
            fn(map_state)
            self.map_seconds = time.perf_counter() - start

    def act(self, obs: np.ndarray) -> np.ndarray:
        want = OBS_DIMS[int(self.obs_version)]
        if obs.shape != (want,):
            self._note(f"harness gave obs of shape {obs.shape}, bot declares v{self.obs_version} ({want})")
        t0 = time.perf_counter()
        raw = self.bot.act(obs)
        self.times.append((time.perf_counter() - t0 + self.map_seconds) * 1e3)
        self.map_seconds = 0.0
        self.acts += 1
        p = action_problem(raw)
        if p:
            self._note(p)
        return raw


def load(target: str | None, spec: str | None, rep: Report) -> tuple[Any, str] | None:
    from training.agents import load_agent

    try:
        if spec:
            name = spec
        else:
            from tournament.submissions import find_submissions

            folder = Path(target).resolve()
            if not folder.is_dir():
                rep.add("load", False, f"{folder} is not a folder")
                return None
            entrants, problems = find_submissions(folder.parent)
            mine = [e for e in entrants if Path(e["path"]).resolve() == folder]
            probs = [p for p in problems if p.startswith(folder.name)]
            if probs or not mine:
                rep.add("load", False, "; ".join(probs) or "no bot found in the folder (bot.json or one model file)")
                return None
            e = mine[0]
            if e["path"] not in sys.path:
                sys.path.insert(0, e["path"])
            spec, name = e["spec"], e["name"]
        bot = load_agent(spec)
    except Exception as exc:  # noqa: BLE001
        rep.add("load", False, f"{type(exc).__name__}: {exc}")
        return None
    v = getattr(bot, "obs_version", 1)
    if v not in ALLOWED_OBS:
        rep.add("load", False, f"obs_version = {v!r}; this release accepts 1 (179 floats) or 2 (277 floats)")
        return None
    if not callable(getattr(bot, "act", None)):
        rep.add("load", False, "the bot has no act(obs) method")
        return None
    hooks = [h for h in ("reset", "on_round_start", "observe_map") if callable(getattr(bot, h, None))]
    rep.add("load", True, f"{name}: obs v{v} ({OBS_DIMS[v]} floats), hooks: {', '.join(hooks) or 'none'}")
    return bot, name


def check_sim(rep: Report) -> None:
    from tournament.release import check

    try:
        errors, notes = check()
    except Exception as exc:  # noqa: BLE001
        rep.add("sim", False, f"could not fingerprint the simulator: {exc}")
        return
    rep.add("sim", not errors,
            "simulator and interface match the frozen release" if not errors else
            "this checkout is NOT the frozen release: " + "; ".join(errors[:3]) +
            " (git switch release/2026-12-20, then maturin develop --release)",
            warn="; ".join(notes[:1]))


def check_stress(bot: Any, rep: Report) -> None:
    from scripts.validate_agent import validate_agent_instance

    r = validate_agent_instance(bot, agent_label="bot", benchmark_iters=500)
    rep.add("stress", not [e for e in r.errors if "latency" not in e.lower()],
            "256 extreme observations: finite, in range, deterministic" if r.passed else "; ".join(r.errors[:3]))


def rollout(bot: Any, rep: Report) -> None:
    """Plays real sim rounds (contract + hooks + match + speed), and replays the same states through the
    real-game converter (live inputs)."""
    from bfu_sim.env import BoomerangFuEnv
    from scripts.run_live_game import MockBfuBridgeServer
    from tournament.backends import SimBackend
    from training.agents import load_agent
    from training.bridge_obs import BridgeObsConverter, load_game_constants
    from training.map_info import map_state_from_bridge_tick

    spy = Spy(bot)
    # -- match: whole rounds the way the tournament plays them
    be = SimBackend(record_replays=False)
    results = []
    crash = ""
    try:
        for i, arena in enumerate(MATCH_ARENAS):
            for seat in (0, 1):
                seats = [spy, load_agent("bot:chaser")] if seat == 0 else [load_agent("bot:spammer"), spy]
                res = be.play_round(seats, arena, 100 + 7 * i + seat)
                results.append((arena, seat, res))
    except Exception:  # noqa: BLE001
        crash = traceback.format_exc(limit=4).strip().splitlines()[-1]
    if crash:
        rep.add("hooks/act", False, f"the bot raised during a sim round: {crash}")
        return
    rep.add("contract", not spy.problems,
            f"{spy.acts} real actions, all 5 finite float32 in range" if not spy.problems else "; ".join(spy.problems[:3]))
    rep.add("hooks", True, "reset / on_round_start / observe_map / act accepted what the harness passed")
    wins = sum(1 for _, seat, r in results if r.winner_seat == seat)
    rep.add("match", True, f"{len(results)} sim rounds vs built-ins without errors; won {wins}")
    t = np.asarray(spy.times) if spy.times else np.zeros(1)
    mean, p95 = float(t.mean()), float(np.percentile(t, 95))
    rep.add("speed", mean < 5.0 and p95 < 5.0, f"observe_map + act in sim rounds: mean {mean:.2f} ms, p95 {p95:.2f} ms (limit 5 ms)",
            warn="max %.1f ms" % float(t.max()) if t.max() > 12 else "")

    # -- live inputs: the same game states through the real-game converter must give the same obs
    v = int(spy.obs_version)
    constants = load_game_constants()
    worst = 0.0
    worst_at = ""
    agree = total = 0
    ms_err = ""
    for arena in LIVE_ARENAS:
        env = BoomerangFuEnv(arena_id=arena, active_players=2)
        env.reset(seed=5)
        arena_dict = env.get_arena_dict()
        conv = BridgeObsConverter(arena_dict, constants_dict=constants)
        info = env.get_map_info()
        a_sim, a_live = load_agent_clone(bot), load_agent_clone(bot)
        for b in (a_sim, a_live):
            Spy(b).reset(seed=1)
            Spy(b).on_round_start(info)
        other = load_agent("bot:chaser")
        other.reset(seed=5)
        for t_ in range(400):
            if "player_0" not in env.agents:
                break
            snap = env.get_snapshot()
            tick = MockBfuBridgeServer.snapshot_to_bridge_tick(
                snap, arena_dict, tick=t_, round_num=1, scene_name=arena, active_players=2, controlled_slots={0})
            o_sim = env.get_observations_version(v)["player_0"]
            o_live = conv.build_obs(tick, 0, obs_version=v)
            d = np.abs(np.asarray(o_live, np.float32) - np.asarray(o_sim, np.float32))
            if v == 2:
                d[[95 + i * 12 + 11 for i in range(12)]] = 0  # disc tags: different ids, same meaning
            if d.max() > worst:
                worst, worst_at = float(d.max()), f"{arena} tick {t_} index {int(np.argmax(d))}"
            try:
                if callable(getattr(a_live, "observe_map", None)):
                    a_live.observe_map(map_state_from_bridge_tick(tick, info, conv, conv.last_zone_radius_norm))
                if callable(getattr(a_sim, "observe_map", None)):
                    a_sim.observe_map(env.get_map_state(info))
            except Exception as exc:  # noqa: BLE001
                ms_err = ms_err or f"observe_map with real-game map_state: {type(exc).__name__}: {exc}"
            act_sim = np.asarray(a_sim.act(np.asarray(o_sim, np.float32)), np.float32)
            act_live = np.asarray(a_live.act(np.asarray(o_live, np.float32)), np.float32)
            total += 1
            agree += bool(np.allclose(act_sim, act_live, atol=1e-3))
            if act_sim.shape != ACTION_LOW.shape:  # already a contract FAIL; keep the rollout going
                act_sim = np.zeros_like(ACTION_LOW)
            acts = {"player_0": np.clip(np.nan_to_num(act_sim), ACTION_LOW, ACTION_HIGH)}
            if "player_1" in env.agents:
                acts["player_1"] = np.asarray(other.act(env.get_observations_version(1)["player_1"]), np.float32)
            env.step(acts)
    ok = worst <= OBS_TOL and not ms_err
    rate = agree / max(total, 1)
    rep.add("live inputs", ok,
            (f"real-game converter gives the same v{v} obs as the sim (max diff {worst:.1e}); "
             f"your bot's actions agree on {rate:.0%} of {total} ticks") if ok else
            (ms_err or f"real-game obs differ from sim by {worst:.3f} at {worst_at}: report this to the organisers"),
            warn="" if rate >= 0.9 else "your bot reacts to sub-0.002 obs differences; it may act differently in the real game")


def load_agent_clone(bot: Any) -> Any:
    """A fresh instance of the same bot (so the sim and live replays don't share state)."""
    import copy

    try:
        return copy.deepcopy(bot)
    except Exception:  # noqa: BLE001
        return type(bot)()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="submission folder")
    ap.add_argument("--spec", help="agent spec instead of a folder")
    ap.add_argument("--json", help="write the report here")
    ap.add_argument("--skip-sim-fingerprint", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not a.folder and not a.spec:
        ap.error("give a submission folder or --spec")
    rep = Report()
    if not a.skip_sim_fingerprint:
        check_sim(rep)
    loaded = load(a.folder, a.spec, rep)
    if loaded:
        bot, _ = loaded
        check_stress(bot, rep)
        rollout(bot, rep)
    print("ALL PASS" if rep.passed else f"{sum(not c['ok'] for c in rep.checks)} FAILED: fix them before submitting")
    if a.json:
        Path(a.json).write_text(json.dumps({"passed": rep.passed, "checks": rep.checks}, indent=1), encoding="utf-8")
    return 0 if rep.passed else 1


if __name__ == "__main__":
    sys.exit(main())
