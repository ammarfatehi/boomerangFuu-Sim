#!/usr/bin/env python3
"""Multi-round 6-player tournament runner for Boomerang Fu AI Competition.

Loads submitted agents (`.onnx`, CPU-safe `.pt`, `.npz`, Python `module:Class` or
`file.py[:Class]`, or built-in bots `bot:chaser`/`bot:spammer`/`bot:random`),
pads to 6 players with built-in bots if fewer than 6 are supplied, executes
`--rounds-per-arena` matches across all arenas in `data/arenas/*.json`, tracks
leaderboard scores (`wins`, `kills`, `survival_ticks`, `parries`), prints an
ASCII + JSON leaderboard, and saves Replay JSON v1 files to
`replays/tournament_<timestamp>/` for playback in `viewer/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import inspect
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from scripts.validate_agent import validate_agent_instance
from training.agents import ACTION_HIGH, ACTION_LOW, agent_obs_version, load_agent
from training.map_info import call_round_start, wants_map_state

SEATS_PER_MATCH: int = 6
DEFAULT_PAD_BOTS: tuple[str, ...] = ("bot:chaser", "bot:spammer", "bot:random")


@dataclass
class Entrant:
    entrant_id: str
    name: str
    spec: str
    agent: Any
    is_padding_bot: bool = False


@dataclass
class EntrantStats:
    entrant_id: str
    name: str
    spec: str
    is_padding_bot: bool
    points: int = 0
    wins: int = 0
    kills: int = 0
    deaths: int = 0
    survival_ticks: int = 0
    parries: int = 0
    shield_breaks: int = 0
    powerups: int = 0
    rounds_played: int = 0
    total_inference_ms: float = 0.0
    total_inference_calls: int = 0

    def to_summary_dict(self) -> dict[str, Any]:
        mean_survival = (
            self.survival_ticks / self.rounds_played if self.rounds_played > 0 else 0.0
        )
        mean_latency = (
            self.total_inference_ms / self.total_inference_calls
            if self.total_inference_calls > 0
            else 0.0
        )
        win_rate = self.wins / self.rounds_played if self.rounds_played > 0 else 0.0
        return {
            "entrant_id": self.entrant_id,
            "name": self.name,
            "spec": self.spec,
            "is_padding_bot": self.is_padding_bot,
            "points": self.points,
            "wins": self.wins,
            "win_rate": round(win_rate, 4),
            "kills": self.kills,
            "deaths": self.deaths,
            "survival_ticks": self.survival_ticks,
            "mean_survival_ticks": round(mean_survival, 1),
            "parries": self.parries,
            "shield_breaks": self.shield_breaks,
            "powerups": self.powerups,
            "rounds_played": self.rounds_played,
            "mean_latency_ms": round(mean_latency, 4),
        }


@dataclass
class MatchRecord:
    match_index: int
    arena_id: str
    round_num: int
    seed: int
    duration_ticks: int
    winner_seat: int | None
    winner_name: str | None
    seat_assignments: dict[str, str]
    replay_path: str | None


def _derive_display_name(raw_spec: str, existing_names: set[str]) -> tuple[str, str]:
    """Parse optional `name=spec` alias and guarantee a unique readable name."""
    if "=" in raw_spec:
        alias, spec = raw_spec.split("=", 1)
        base = alias.strip() or spec.strip()
        spec = spec.strip()
    else:
        spec = raw_spec.strip()
        if ":" in spec and not spec.lower().startswith("bot:"):
            base = spec.rsplit(":", 1)[1]
        elif spec.lower().startswith("bot:"):
            base = f"Bot_{spec.split(':', 1)[1].capitalize()}"
        else:
            base = Path(spec).stem or spec

    name = base
    suffix = 2
    while name in existing_names:
        name = f"{base}_{suffix}"
        suffix += 1
    existing_names.add(name)
    return name, spec


def discover_arenas(arenas_arg: str | None) -> list[str]:
    """Discover all arena IDs in `data/arenas/*.json` or filter by `--arenas`."""
    arenas_dir = REPO_ROOT / "data" / "arenas"
    available = sorted(p.stem for p in arenas_dir.glob("*.json")) if arenas_dir.is_dir() else []

    if not arenas_arg or arenas_arg.strip().lower() == "all":
        if not available:
            raise FileNotFoundError(
                f"No arena JSON files found in {arenas_dir}. Run Phase 1/2 data setup first."
            )
        return available

    requested = [a.strip() for a in arenas_arg.split(",") if a.strip()]
    if available:
        missing = [a for a in requested if a not in available]
        if missing:
            raise ValueError(f"Unknown arena(s): {missing}. Available: {available}")
    return requested


def _instantiate_builtin_bot(spec: str, *, seed: int | None) -> Any | None:
    """If `spec` refers to a built-in bot, instantiate it with an explicit deterministic seed."""
    lower = spec.strip().lower()
    if not (lower.startswith("bot:") or lower in {"random", "chaser", "spammer"}):
        return None
    key = lower.removeprefix("bot:")
    from bfu_sim import bots as bfu_bots

    mapping = {
        "random": "RandomBot",
        "randombot": "RandomBot",
        "chaser": "ChaserBot",
        "chaserbot": "ChaserBot",
        "spammer": "BoomerangSpammerBot",
        "boomerangspammer": "BoomerangSpammerBot",
        "boomerangspammerbot": "BoomerangSpammerBot",
    }
    cls_name = mapping.get(key)
    if cls_name is None:
        raise ValueError(
            f"Unknown built-in bot '{spec}'. Choose from: random, chaser, spammer."
        )
    return getattr(bfu_bots, cls_name)(seed=seed)


def _reset_agent_with_optional_seed(agent: Any, seed: int) -> None:
    """Call `agent.reset(seed=...)` when supported, otherwise `agent.reset()`."""
    reset_fn = getattr(agent, "reset", None)
    if not callable(reset_fn):
        return
    try:
        sig = inspect.signature(reset_fn)
        accepts_seed = "seed" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_seed = False
    if accepts_seed:
        reset_fn(seed=seed)
    else:
        reset_fn()


def load_entrants(
    raw_specs: list[str],
    *,
    validate_first: bool = False,
    max_latency_ms: float = 5.0,
    seed: int = 1000,
) -> list[Entrant]:
    """Load submitted agents and pad up to 6 entrants with deterministically seeded built-in bots."""
    expanded: list[str] = []
    for item in raw_specs:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                expanded.append(cleaned)

    entrants: list[Entrant] = []
    used_names: set[str] = set()
    bot_rng = np.random.default_rng(int(seed) + 5153)

    for idx, raw_spec in enumerate(expanded):
        name, spec = _derive_display_name(raw_spec, used_names)
        bot_seed = int(bot_rng.integers(0, 2**31 - 1))
        agent = _instantiate_builtin_bot(spec, seed=bot_seed)
        if agent is None:
            agent = load_agent(spec)
        if agent_obs_version(agent) == 3:
            raise ValueError("Run Week 1 duels with python -m scripts.run_week1")
        if validate_first:
            rep = validate_agent_instance(
                agent,
                agent_label=f"{name} ({spec})",
                max_latency_ms=max_latency_ms,
                seed=int(seed),
            )
            if not rep.passed:
                err_text = "; ".join(rep.errors)
                raise ValueError(f"Entrant '{name}' failed pre-tournament validation: {err_text}")
        entrants.append(
            Entrant(
                entrant_id=f"entrant_{idx}",
                name=name,
                spec=spec,
                agent=agent,
                is_padding_bot=False,
            )
        )

    pad_idx = 0
    while len(entrants) < SEATS_PER_MATCH:
        bot_spec = DEFAULT_PAD_BOTS[pad_idx % len(DEFAULT_PAD_BOTS)]
        name, spec = _derive_display_name(bot_spec, used_names)
        bot_seed = int(bot_rng.integers(0, 2**31 - 1))
        agent = _instantiate_builtin_bot(spec, seed=bot_seed)
        if agent is None:
            agent = load_agent(spec)
        entrants.append(
            Entrant(
                entrant_id=f"entrant_{len(entrants)}",
                name=name,
                spec=spec,
                agent=agent,
                is_padding_bot=True,
            )
        )
        pad_idx += 1

    return entrants


def _select_pod(
    entrants: list[Entrant],
    rng: np.random.Generator,
    *,
    rounds_played: dict[str, int] | None = None,
    seat_counts: dict[str, list[int]] | None = None,
) -> list[Entrant]:
    """Select 6 entrants for a match using balanced/stratified round & seat sampling."""
    if len(entrants) == SEATS_PER_MATCH:
        chosen = list(entrants)
    elif rounds_played is not None:
        # Stratified selection: prioritize entrants with the fewest rounds played so far
        # (guarantees max(rounds) - min(rounds) <= 1 across all entrants).
        tie_breakers = rng.random(len(entrants))
        ranked = sorted(
            range(len(entrants)),
            key=lambda i: (rounds_played.get(entrants[i].entrant_id, 0), float(tie_breakers[i])),
        )
        chosen = [entrants[i] for i in ranked[:SEATS_PER_MATCH]]
    else:
        indices = rng.choice(len(entrants), size=SEATS_PER_MATCH, replace=False)
        chosen = [entrants[int(i)] for i in indices]

    if seat_counts is None:
        order = rng.permutation(SEATS_PER_MATCH)
        return [chosen[int(i)] for i in order]

    # Assign chosen entrants to seats 0..5 minimizing repeated seat placements.
    pod: list[Entrant | None] = [None] * SEATS_PER_MATCH
    remaining = list(chosen)
    seat_order = rng.permutation(SEATS_PER_MATCH)
    for seat_raw in seat_order:
        seat = int(seat_raw)
        ties = rng.random(len(remaining))
        best_idx = min(
            range(len(remaining)),
            key=lambda k: (
                seat_counts.get(remaining[k].entrant_id, [0] * SEATS_PER_MATCH)[seat],
                float(ties[k]),
            ),
        )
        pod[seat] = remaining.pop(best_idx)
    return [e for e in pod if e is not None]


def _extract_winner_seat(
    snapshot: dict[str, Any] | None,
    infos: dict[str, Any],
) -> int | None:
    if isinstance(infos, dict):
        for info in infos.values():
            if isinstance(info, dict) and info.get("winner_id") is not None:
                return int(info["winner_id"])
    if snapshot is not None:
        alive_ids = [int(p["id"]) for p in snapshot.get("players", []) if p.get("alive")]
        if len(alive_ids) == 1:
            return alive_ids[0]
    return None


def _run_single_match(
    *,
    env_cls: Any = None,
    env: Any = None,
    arena_id: str,
    pod: list[Entrant],
    stats_map: dict[str, EntrantStats],
    match_index: int,
    round_num: int,
    seed: int,
    max_ticks: int,
    win_points: int,
    kill_points: int,
    replay_path: Path | None,
) -> MatchRecord:
    record_replay = replay_path is not None
    owns_env = env is None
    if owns_env:
        if env_cls is None:
            raise ValueError("Either `env` or `env_cls` must be provided.")
        env = env_cls(arena_id=arena_id, record_replay=record_replay)
    try:
        observations, infos = env.reset(
            seed=seed,
            options={"arena_id": arena_id, "record_replay": record_replay, "powerups_enabled": False},
        )
        map_info = env.get_map_info() if hasattr(env, "get_map_info") else None
        need_map_state = map_info is not None and any(wants_map_state(e.agent) for e in pod)
        match_bot_rng = np.random.default_rng(int(seed) + 17)
        for entrant in pod:
            agent_seed = int(match_bot_rng.integers(0, 2**31 - 1))
            _reset_agent_with_optional_seed(entrant.agent, agent_seed)
            if map_info is not None:
                call_round_start(entrant.agent, map_info)
            stats_map[entrant.entrant_id].rounds_played += 1

        seat_alive = [True] * SEATS_PER_MATCH
        ticks = 0
        last_snapshot: dict[str, Any] | None = (
            env.get_snapshot() if hasattr(env, "get_snapshot") else None
        )

        while env.agents and ticks < max_ticks:
            actions: dict[str, np.ndarray] = {}
            map_state = env.get_map_state(map_info) if need_map_state else None
            obs_by_version: dict[int, dict[str, np.ndarray]] = {}
            for seat_idx, entrant in enumerate(pod):
                agent_id = f"player_{seat_idx}"
                if agent_id not in env.agents:
                    continue
                obs = np.asarray(observations[agent_id], dtype=np.float32)
                if map_state is not None and wants_map_state(entrant.agent):
                    entrant.agent.observe_map(map_state)
                t0 = time.perf_counter_ns()
                version = agent_obs_version(entrant.agent)
                if version != 1:
                    if version not in obs_by_version:
                        obs_by_version[version] = env.get_observations_version(version)
                    obs = obs_by_version[version][agent_id]
                raw_act = entrant.agent.act(obs)
                elapsed_ms = (time.perf_counter_ns() - t0) / 1e6

                ent_stats = stats_map[entrant.entrant_id]
                ent_stats.total_inference_ms += elapsed_ms
                ent_stats.total_inference_calls += 1

                act = np.asarray(raw_act, dtype=np.float32).reshape(-1)
                act = np.nan_to_num(act, nan=0.0, posinf=1.0, neginf=-1.0)
                actions[agent_id] = np.clip(act, ACTION_LOW, ACTION_HIGH).astype(np.float32)

            observations, _, terminations, truncations, infos = env.step(actions)
            ticks += 1

            snapshot = env.get_snapshot() if hasattr(env, "get_snapshot") else None
            if snapshot is not None:
                last_snapshot = snapshot
                for p in snapshot.get("players", []):
                    pid = int(p.get("id", -1))
                    if 0 <= pid < SEATS_PER_MATCH:
                        alive_now = bool(p.get("alive", False))
                        if alive_now:
                            stats_map[pod[pid].entrant_id].survival_ticks += 1
                        elif seat_alive[pid]:
                            stats_map[pod[pid].entrant_id].deaths += 1
                        seat_alive[pid] = alive_now

                for ev in snapshot.get("events", []):
                    ev_type = str(ev.get("type", ""))
                    killer_id = ev.get("killer_id")
                    victim_id = ev.get("victim_id")
                    if (
                        ev_type == "kill"
                        and isinstance(killer_id, int)
                        and 0 <= killer_id < SEATS_PER_MATCH
                        and killer_id != victim_id
                    ):
                        ent_stats = stats_map[pod[killer_id].entrant_id]
                        ent_stats.kills += 1
                        ent_stats.points += kill_points
                    elif (
                        ev_type == "parry"
                        and isinstance(killer_id, int)
                        and 0 <= killer_id < SEATS_PER_MATCH
                    ):
                        stats_map[pod[killer_id].entrant_id].parries += 1
                    elif (
                        ev_type == "shield_break"
                        and isinstance(killer_id, int)
                        and 0 <= killer_id < SEATS_PER_MATCH
                    ):
                        stats_map[pod[killer_id].entrant_id].shield_breaks += 1
                    elif ev_type == "powerup_pickup":
                        picker = killer_id if isinstance(killer_id, int) else victim_id
                        if isinstance(picker, int) and 0 <= picker < SEATS_PER_MATCH:
                            stats_map[pod[picker].entrant_id].powerups += 1

            if all(
                terminations.get(a, False) or truncations.get(a, False)
                for a in env.possible_agents
            ):
                break

        winner_seat = _extract_winner_seat(last_snapshot, infos)
        winner_name: str | None = None
        if winner_seat is not None and 0 <= winner_seat < SEATS_PER_MATCH:
            winner_entrant = pod[winner_seat]
            winner_name = winner_entrant.name
            stats_map[winner_entrant.entrant_id].wins += 1
            stats_map[winner_entrant.entrant_id].points += win_points

        saved_replay_str: str | None = None
        if replay_path is not None and hasattr(env, "save_replay"):
            replay_path.parent.mkdir(parents=True, exist_ok=True)
            env.save_replay(str(replay_path))
            saved_replay_str = str(replay_path)

        return MatchRecord(
            match_index=match_index,
            arena_id=arena_id,
            round_num=round_num,
            seed=seed,
            duration_ticks=ticks,
            winner_seat=winner_seat,
            winner_name=winner_name,
            seat_assignments={f"player_{i}": pod[i].name for i in range(SEATS_PER_MATCH)},
            replay_path=saved_replay_str,
        )
    finally:
        if owns_env:
            close_fn = getattr(env, "close", None)
            if callable(close_fn):
                close_fn()


def format_ascii_leaderboard(
    standings: list[dict[str, Any]],
    *,
    win_points: int,
    kill_points: int,
) -> str:
    """Format a clean ASCII leaderboard table for terminal display."""
    headers = [
        ("Rank", 4, ">"),
        ("Agent", 22, "<"),
        ("Pts", 5, ">"),
        ("Wins", 5, ">"),
        ("Kills", 6, ">"),
        ("Deaths", 6, ">"),
        ("Parries", 7, ">"),
        ("AvgSurv(s)", 10, ">"),
        ("Lat(ms)", 8, ">"),
    ]
    header_line = " | ".join(f"{title:{align}{width}}" for title, width, align in headers)
    sep_line = "-+-".join("-" * width for _, width, _ in headers)

    lines = [
        f"=== Boomerang Fu Tournament Leaderboard (Points = {win_points}*Wins + {kill_points}*Kills) ===",
        header_line,
        sep_line,
    ]
    for rank, row in enumerate(standings, start=1):
        name = str(row["name"])
        if len(name) > 22:
            name = name[:19] + "..."
        avg_surv_sec = float(row["mean_survival_ticks"]) / 60.0
        lines.append(
            f"{rank:>4} | {name:<22} | {row['points']:>5} | {row['wins']:>5} | "
            f"{row['kills']:>6} | {row['deaths']:>6} | {row['parries']:>7} | "
            f"{avg_surv_sec:>10.2f} | {row['mean_latency_ms']:>8.3f}"
        )
    return "\n".join(lines)


def run_tournament(
    *,
    raw_agents: list[str],
    rounds_per_arena: int = 3,
    arenas_arg: str | None = None,
    seed: int = 1000,
    max_ticks: int = 5400,
    win_points: int = 3,
    kill_points: int = 1,
    out_dir: Path | None = None,
    save_replays: bool = True,
    validate_first: bool = False,
) -> dict[str, Any]:
    """Execute the multi-arena tournament and return full structured results."""
    try:
        from bfu_sim.env import BoomerangFuEnv
    except ImportError as exc:
        raise ImportError(
            "`bfu_sim` is required to run tournaments. Build the simulator first with "
            "`maturin develop --release`."
        ) from exc

    arenas = discover_arenas(arenas_arg)
    entrants = load_entrants(raw_agents, validate_first=validate_first, seed=seed)

    timestamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")
    tournament_dir = out_dir or (REPO_ROOT / "replays" / f"tournament_{timestamp}")
    tournament_dir.mkdir(parents=True, exist_ok=True)

    stats_map: dict[str, EntrantStats] = {
        e.entrant_id: EntrantStats(
            entrant_id=e.entrant_id,
            name=e.name,
            spec=e.spec,
            is_padding_bot=e.is_padding_bot,
        )
        for e in entrants
    }
    rounds_played_map: dict[str, int] = {e.entrant_id: 0 for e in entrants}
    seat_counts_map: dict[str, list[int]] = {
        e.entrant_id: [0] * SEATS_PER_MATCH for e in entrants
    }

    rng = np.random.default_rng(seed)
    matches: list[MatchRecord] = []
    match_idx = 0

    # Reuse a single BoomerangFuEnv across all arenas and rounds via env.reset(options=...).
    # Env emits v1; entrants with `obs_version = 2` get v2 via env.get_observations_version(2).
    env = BoomerangFuEnv(arena_id=arenas[0], record_replay=save_replays, powerups_enabled=False)
    try:
        for arena_id in arenas:
            for round_num in range(1, rounds_per_arena + 1):
                pod = _select_pod(
                    entrants,
                    rng,
                    rounds_played=rounds_played_map,
                    seat_counts=seat_counts_map,
                )
                for seat_idx, entrant in enumerate(pod):
                    rounds_played_map[entrant.entrant_id] += 1
                    seat_counts_map[entrant.entrant_id][seat_idx] += 1
                match_seed = seed + match_idx * 101
                replay_file = (
                    tournament_dir / f"match_{match_idx:03d}_{arena_id}_r{round_num}.json"
                    if save_replays
                    else None
                )
                record = _run_single_match(
                    env=env,
                    arena_id=arena_id,
                    pod=pod,
                    stats_map=stats_map,
                    match_index=match_idx,
                    round_num=round_num,
                    seed=match_seed,
                    max_ticks=max_ticks,
                    win_points=win_points,
                    kill_points=kill_points,
                    replay_path=replay_file,
                )
                matches.append(record)
                match_idx += 1
    finally:
        close_fn = getattr(env, "close", None)
        if callable(close_fn):
            close_fn()

    standings = sorted(
        (s.to_summary_dict() for s in stats_map.values()),
        key=lambda r: (r["points"], r["wins"], r["kills"], r["survival_ticks"]),
        reverse=True,
    )

    payload: dict[str, Any] = {
        "timestamp_utc": timestamp,
        "seed": seed,
        "arenas": arenas,
        "rounds_per_arena": rounds_per_arena,
        "total_matches": len(matches),
        "scoring": {"win_points": win_points, "kill_points": kill_points},
        "replays_dir": str(tournament_dir),
        "leaderboard": standings,
        "matches": [asdict(m) for m in matches],
    }
    leaderboard_path = tournament_dir / "leaderboard.json"
    leaderboard_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["leaderboard_path"] = str(leaderboard_path)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a multi-round 6-player Boomerang Fu tournament across arenas."
    )
    parser.add_argument(
        "--agents",
        nargs="*",
        default=[],
        help=(
            "Submitted agent specs (`[name=]module:Class`, `file.py[:Class]`, `.onnx`, `.pt`, "
            "`.npz`, or `bot:chaser`/`bot:spammer`/`bot:random`). Pads to 6 with built-in bots."
        ),
    )
    parser.add_argument(
        "--rounds-per-arena",
        type=int,
        default=3,
        help="Number of rounds to run per arena (default 3).",
    )
    parser.add_argument(
        "--arenas",
        type=str,
        default="all",
        help="Comma-separated arena IDs or `all` (default `all` from data/arenas/*.json).",
    )
    parser.add_argument("--seed", type=int, default=1000, help="Base deterministic PRNG seed.")
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=5400,
        help="Safety cap per round in ticks at 60 Hz (default 5400 = 90s).",
    )
    parser.add_argument(
        "--win-points",
        type=int,
        default=3,
        help="Leaderboard points awarded per round win (default 3).",
    )
    parser.add_argument(
        "--kill-points",
        type=int,
        default=1,
        help="Leaderboard points awarded per kill (default 1).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for replays and leaderboard.json (default replays/tournament_<ts>/).",
    )
    parser.add_argument(
        "--no-replays",
        action="store_true",
        help="Skip saving per-match Replay JSON v1 files.",
    )
    parser.add_argument(
        "--validate-first",
        action="store_true",
        help="Validate every submitted agent with `validate_agent.py` checks before running.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Also print the full JSON leaderboard summary to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        results = run_tournament(
            raw_agents=list(args.agents),
            rounds_per_arena=max(1, args.rounds_per_arena),
            arenas_arg=args.arenas,
            seed=args.seed,
            max_ticks=args.max_ticks,
            win_points=args.win_points,
            kill_points=args.kill_points,
            out_dir=Path(args.out_dir) if args.out_dir else None,
            save_replays=not args.no_replays,
            validate_first=args.validate_first,
        )
    except (ImportError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        format_ascii_leaderboard(
            results["leaderboard"],
            win_points=args.win_points,
            kill_points=args.kill_points,
        )
    )
    print(f"\nMatches played: {results['total_matches']} across arenas: {', '.join(results['arenas'])}")
    print(f"Leaderboard JSON: {results['leaderboard_path']}")
    if not args.no_replays:
        print(f"Replays saved in: {results['replays_dir']}")

    if args.json:
        print("\n" + json.dumps(results["leaderboard"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
