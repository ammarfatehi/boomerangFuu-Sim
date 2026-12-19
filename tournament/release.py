"""Frozen-release fingerprints: the bot interface and the simulator, pinned for release/2026-12-20.

    python -m tournament.release            # compare this checkout with the pinned values
    python -m tournament.release --write    # re-pin (only in a PR that is allowed to change them, RELEASE.md)

Two parts:
- interface: obs sizes, action format, map hook schemas. Exact.
- sim: fixed scripted rollouts on several maps; player positions and velocities every 10 ticks and a hash of the
  observations. Positions are compared with a tolerance, so a platform's float rounding does not fail
  it but a physics change does; the exact hash is reported for information.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PINNED = Path(__file__).with_name("release_fingerprint.json")
RELEASE = "2026-12-20"
SIM_CASES = [("square", 2), ("rooms", 2), ("maze", 2), ("temple", 6), ("big_raft", 6), ("pinball", 4)]
SIM_TICKS = 600
POS_TOL = 0.01  # arena units (positions), arena units/s / 10 for velocities
SAMPLE_EVERY = 10  # ticks
OBS_TOL = 1e-3  # relative, on per-feature sums over a rollout
OBS_LEN = {1: 179, 2: 277}


def _scripted(rng: np.random.Generator, t: int, n: int) -> np.ndarray:
    a = np.zeros((n, 5), dtype=np.float32)
    a[:, 0:2] = rng.uniform(-1.0, 1.0, size=(n, 2))
    a[:, 2] = 1.0 if (t % 40) < 25 else 0.0
    a[:, 3] = 1.0 if t % 31 == 0 else 0.0
    a[:, 4] = 1.0 if t % 17 == 0 else 0.0
    return a


def interface_fingerprint() -> dict[str, Any]:
    from bfu_sim.env import BoomerangFuEnv
    from training.agents import ACTION_DIM, ACTION_HIGH, ACTION_LOW, OBS_DIM, OBS_DIM_V2
    from training.map_info import MAP_INFO_SCHEMA_VERSION

    env = BoomerangFuEnv(arena_id="rooms", active_players=2)
    env.reset(seed=1)
    info = env.get_map_info()
    state = env.get_map_state(info)
    return {
        "obs_dims": {"1": OBS_DIM, "2": OBS_DIM_V2},
        "action_dim": ACTION_DIM,
        "action_low": [float(x) for x in ACTION_LOW],
        "action_high": [float(x) for x in ACTION_HIGH],
        "button_threshold": 0.5,
        "map_info_schema_version": MAP_INFO_SCHEMA_VERSION,
        "map_info_keys": sorted(info),
        "map_state_keys": sorted(state),
        "moving_wall_keys": sorted(state["moving_walls"][0]) if state.get("moving_walls") else
                            ["move_percent", "state", "wall_index", "x", "y"],
    }


def sim_fingerprint() -> dict[str, Any]:
    from bfu_sim._sim_core import SimCore
    from training.bridge_obs import load_arena_dict, load_game_constants

    constants = json.dumps(load_game_constants())
    out: dict[str, Any] = {}
    for arena, n in SIM_CASES:
        sim = SimCore(constants, json.dumps(load_arena_dict(arena)), 7, n, False, False, obs_version=2)
        sim.reset(7, n)
        rng = np.random.default_rng(3)
        h = hashlib.sha256()
        track: list[list[float]] = []
        stats = {v: [np.zeros(OBS_LEN[v]), np.zeros(OBS_LEN[v])] for v in (1, 2)}
        for t in range(1, SIM_TICKS + 1):
            sim.step(_scripted(rng, t, 6))
            for v in (1, 2):
                o = np.asarray(sim.get_observations_version(v), np.float32)
                h.update(np.round(o, 4).tobytes())
                if t % SAMPLE_EVERY == 0:
                    o = o[:n].astype(np.float64)
                    stats[v][0] += o.sum(0)
                    stats[v][1] += np.abs(o).sum(0)
            if t % SAMPLE_EVERY == 0:
                snap = sim.get_snapshot()
                track.append([round(float(c), 3) for p in snap["players"][:n]
                              for c in (p["x"], p["y"], p["vx"] / 10, p["vy"] / 10, 1.0 if p["alive"] else 0.0)])
        out[f"{arena}/{n}p"] = {"obs_sha256": h.hexdigest(), "positions": track,
                                "obs_stats": {str(v): [[round(float(x), 4) for x in a] for a in st]
                                              for v, st in stats.items()}}
    return out


def current() -> dict[str, Any]:
    return {"release": RELEASE, "interface": interface_fingerprint(), "sim": sim_fingerprint()}


def compare(pinned: dict[str, Any], cur: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(errors, notes). Errors: the interface differs, or a sim position drifts past POS_TOL."""
    errors: list[str] = []
    notes: list[str] = []
    for k, v in pinned["interface"].items():
        if cur["interface"].get(k) != v:
            errors.append(f"interface.{k}: pinned {v!r}, this checkout {cur['interface'].get(k)!r}")
    for case, pv in pinned["sim"].items():
        cv = cur["sim"].get(case)
        if cv is None:
            errors.append(f"sim {case}: missing")
            continue
        for sec, (a, b) in enumerate(zip(pv["positions"], cv["positions"], strict=True), start=1):
            d = max(abs(x - y) for x, y in zip(a, b, strict=True))
            if d > POS_TOL:
                errors.append(f"sim {case}: players differ by {d:.3f} at tick {sec * SAMPLE_EVERY} (physics changed)")
                break
        for v, (psum, pabs) in pv.get("obs_stats", {}).items():
            csum, cabs = cv["obs_stats"][v]
            for i, (a, b, m) in enumerate(zip(psum, csum, pabs, strict=True)):
                if abs(a - b) > OBS_TOL * max(1.0, m) or abs(m - cabs[i]) > OBS_TOL * max(1.0, m):
                    errors.append(f"sim {case}: obs v{v} feature {i} changed (sum {a} -> {b}): "
                                  "observations changed (physics, layout or scaling)")
                    break
        if pv["obs_sha256"] != cv["obs_sha256"]:
            notes.append(f"sim {case}: observation hash differs (fine if positions match: float rounding)")
    return errors, notes


def check() -> tuple[list[str], list[str]]:
    if not PINNED.is_file():
        return [f"{PINNED.name} missing"], []
    return compare(json.loads(PINNED.read_text(encoding="utf-8")), current())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="re-pin the current values")
    a = ap.parse_args(argv)
    if a.write:
        PINNED.write_text(json.dumps(current(), indent=1) + "\n", encoding="utf-8")
        print(f"pinned -> {PINNED}")
        return 0
    errors, notes = check()
    for n in notes:
        print(f"note: {n}")
    for e in errors:
        print(f"FAIL: {e}")
    print("release fingerprint: " + ("MATCH" if not errors else "MISMATCH"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    sys.exit(main())
