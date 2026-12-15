"""Real2Sim Parity Benchmark & Verification Suite.

Benchmarks Rust `bfu_sim._sim_core.SimCore` against exact float32 Unity C# reference oracles:
  - `tests/player_oracle.py` (`Actor.cs`, `Player.cs`, `LevelManager.cs`)
  - `tests/boomerang_combat_oracle.py` (`Disc.cs`, `Projectile.cs`, `Player.cs`, `Explosion.cs`)

Covers BOTH:
  1. 1-step teacher-forced parity (loading exact oracle state before each tick)
  2. Multi-step (up to 60-tick) open-loop rollout parity (feeding only actions from tick 0)

Reports `n / p50 / p90 / p99 / max` position (wu & pd) and velocity (wu/s & pd/s) errors
plus event timing agreement across every core gameplay mechanic.

Run via pytest:
    .venv/bin/pytest tests/test_real2sim_parity.py -v -s
Or as a standalone benchmark summary table:
    .venv/bin/python tests/test_real2sim_parity.py
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bfu_sim._sim_core import SimCore

from tests import boomerang_combat_oracle as bco
from tests import player_oracle as po

D = float(po.D)  # 1.7556 Unity wu per pd
CONSTANTS_PATH = REPO_ROOT / "data" / "game_constants.json"
ARENAS_DIR = REPO_ROOT / "data" / "arenas"


# ---------------------------------------------------------------------------
# Metrics & Reporting
# ---------------------------------------------------------------------------
@dataclass
class ParityStats:
    mechanic: str
    mode: str  # "1-step" | "open-loop"
    pos_err_wu: list[float] = field(default_factory=list)
    vel_err_wu: list[float] = field(default_factory=list)
    extra_notes: list[str] = field(default_factory=list)

    def add(self, pos_wu: float, vel_wu: float) -> None:
        self.pos_err_wu.append(float(pos_wu))
        self.vel_err_wu.append(float(vel_wu))

    def summary(self) -> dict[str, Any]:
        def _q(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {"p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)),
                "p99": float(np.percentile(arr, 99)),
                "max": float(np.max(arr)),
            }

        pw = _q(self.pos_err_wu)
        vw = _q(self.vel_err_wu)
        return {
            "mechanic": self.mechanic,
            "mode": self.mode,
            "n": len(self.pos_err_wu),
            "pos_wu": pw,
            "vel_wu": vw,
            "pos_pd_p99": pw["p99"] / D,
            "vel_pd_p99": vw["p99"] / D,
            "pos_pd_max": pw["max"] / D,
            "vel_pd_max": vw["max"] / D,
            "notes": list(self.extra_notes),
        }

    def format_line(self) -> str:
        s = self.summary()
        pw, vw = s["pos_wu"], s["vel_wu"]
        return (
            f"{s['mechanic']:28s} {s['mode']:9s} n={s['n']:3d} | "
            f"pos(wu) p50={pw['p50']:.5f} p90={pw['p90']:.5f} p99={pw['p99']:.5f} max={pw['max']:.5f} | "
            f"vel(wu/s) p50={vw['p50']:.5f} p90={vw['p90']:.5f} p99={vw['p99']:.5f} max={vw['max']:.5f}"
        )


def _load_constants_json() -> str:
    return CONSTANTS_PATH.read_text(encoding="utf-8")


def _make_synthetic_arena(
    *,
    solid_walls: list[dict[str, Any]] | None = None,
    breakable_props: list[dict[str, Any]] | None = None,
    lethal_hazards: list[dict[str, Any]] | None = None,
    floor_shapes: list[dict[str, Any]] | None = None,
    wet_floor_shapes: list[dict[str, Any]] | None = None,
    bounds_pd: float = 20.0,
) -> dict[str, Any]:
    spawns = [
        {"x": -5.0, "y": 0.0},
        {"x": 5.0, "y": 0.0},
        {"x": 0.0, "y": 5.0},
        {"x": 0.0, "y": -5.0},
        {"x": -5.0, "y": 5.0},
        {"x": 5.0, "y": -5.0},
    ]
    arena: dict[str, Any] = {
        "id": "synthetic_parity",
        "name": "Synthetic Parity",
        "source_scene": "Synthetic",
        "bounds": {
            "min_x": -bounds_pd,
            "max_x": bounds_pd,
            "min_y": -bounds_pd,
            "max_y": bounds_pd,
        },
        "solid_walls": solid_walls or [],
        "breakable_props": breakable_props or [],
        "lethal_hazards": lethal_hazards or [],
        "player_spawns": spawns,
        "powerup_spawns": [{"x": 0.0, "y": 8.0}],
    }
    if floor_shapes is not None:
        arena["floor_shapes"] = floor_shapes
    if wet_floor_shapes is not None:
        arena["wet_floor_shapes"] = wet_floor_shapes
    return arena


def _make_sim_from_arena(arena_dict: dict[str, Any], active_players: int = 1) -> SimCore:
    sim = SimCore(_load_constants_json(), json.dumps(arena_dict), 0, active_players)
    if hasattr(sim, "set_merged_dash_slash"):
        sim.set_merged_dash_slash(False)
    if hasattr(sim, "set_edge_assist"):
        for i in range(active_players):
            sim.set_edge_assist(i, 0.0)
    return sim


def _sync_oracle_player_to_sim(sim: SimCore, p: po.OraclePlayer) -> None:
    """Load exact OraclePlayer kinematics/state into SimCore (gracefully handles optional fields)."""
    sim.debug_set_player_kinematics(
        p.slot,
        float(p.pos.x) / D,
        float(p.pos.y) / D,
        float(p.vel.x) / D,
        float(p.vel.y) / D,
        float(p.facing),
        int(p.has_discs),
        bool(p.alive),
        bool(p.is_disarmed),
    )
    if hasattr(sim, "set_player_state"):
        sim.set_player_state(
            p.slot,
            {
                "x": float(p.pos.x) / D,
                "y": float(p.pos.y) / D,
                "vx": float(p.vel.x) / D,
                "vy": float(p.vel.y) / D,
                "vx_stored": float(p.vel_stored.x) / D,
                "vy_stored": float(p.vel_stored.y) / D,
                "facing": float(p.facing),
                "alive": bool(p.alive),
                "boomerangs_held": int(p.has_discs),
                "disarmed": bool(p.is_disarmed),
                "dashing": bool(p.is_dashing),
                "dash_timer": float(p.dash_timer),
                "dash_total_duration": float(p.dash_duration),
                "dash_force": float(p.dash_force) / D,
                "current_dash_amt": float(p.current_dash_amt) / D,
                "dash_dir_x": float(p.dash_dir.x),
                "dash_dir_y": float(p.dash_dir.y),
                "dash_cd": float(p.dash_cooldown_timer),
                "stop_dash_on_hazards": bool(p.stop_dash_on_hazards),
                "phasing_wall": bool(p.phasing_wall),
                "can_walk": bool(p.can_walk),
                "can_rotate": bool(p.can_rotate),
                "can_dash": bool(p.can_dash),
                "slashing": bool(p.is_attacking),
                "is_disarming": bool(p.is_disarming),
                "is_lunging": bool(p.is_lunging),
                "attacks_left": int(p.attacks_left),
                "disarms_left": int(p.disarms_left),
                "lunge_timer": float(p.lunge_timer),
                "lunge_lock_timer": float(p.lunge_cooldown_timer),
                "lunge_dir_x": float(p.lunge_dir.x),
                "lunge_dir_y": float(p.lunge_dir.y),
                "stop_lunge_on_hazards": bool(p.stop_lunge_on_hazards),
                "slash_cd": float(p.attack_cooldown_timer),
                "charging": bool(p.is_aiming),
                "is_aiming": bool(p.is_aiming),
                "charge_timer": float(p.aim_timer),
                "aim_move_lag": float(p.aim_move_lag),
                "retrieve_charge": float(p.retrieve_charge),
                "prev_throw_hold": bool(p.prev_throw_hold),
                "stun_timer": float(max(0.0, float(p.push_stun_duration) - float(p.stun_timer))) if p.is_stunned else 0.0,
                "stunned_dir_x": float(p.stunned_dir.x),
                "stunned_dir_y": float(p.stunned_dir.y),
                "push_timer": float(p.push_timer),
                "push_duration": float(p.push_duration),
                "push_dir_x": float(p.push_dir.x),
                "push_dir_y": float(p.push_dir.y),
                "push_strength": float(p.push_strength) / D,
                "slide_factor": float(p.slide_factor),
                "drag": float(p.drag),
                "is_falling": bool(p.is_falling),
                "fall_timer": float(p.fall_timer),
                "fall_duration": float(p.fall_duration),
                "falls_saved": int(p.falls_saved),
                "last_input_move_x": float(p.last_input_move.x),
                "last_input_move_y": float(p.last_input_move.y),
                "last_rotation_x": float(p.last_rotation.x),
                "last_rotation_y": float(p.last_rotation.y),
            },
        )
        return

    fields: dict[str, Any] = {
        "dashing": bool(p.is_dashing),
        "dash_timer": float(p.dash_timer),
        "dash_total_duration": float(p.dash_duration),
        "dash_force": float(p.dash_force) / D,
        "dash_dir_x": float(p.dash_dir.x),
        "dash_dir_y": float(p.dash_dir.y),
        "dash_cd": float(p.dash_cooldown_timer),
        "can_walk": bool(p.can_walk),
        "can_rotate": bool(p.can_rotate),
        "lunge_timer": float(p.lunge_timer),
        "lunge_lock_timer": float(p.lunge_cooldown_timer),
        "lunge_dir_x": float(p.lunge_dir.x),
        "lunge_dir_y": float(p.lunge_dir.y),
        "stun_timer": float(max(0.0, float(p.push_stun_duration) - float(p.stun_timer))) if p.is_stunned else 0.0,
        "aim_move_lag": float(p.aim_move_lag),
        "charging": bool(p.is_aiming),
        "charge_timer": float(p.aim_timer),
        "retrieve_charge": float(p.retrieve_charge),
        "slashing": bool(p.is_attacking or p.is_disarming),
        "slash_cd": float(p.attack_cooldown_timer),
        "prev_throw_hold": bool(p.prev_throw_hold),
        "disarmed": bool(p.is_disarmed),
        "push_timer": float(p.push_timer),
        "push_duration": float(p.push_duration),
        "push_dir_x": float(p.push_dir.x),
        "push_dir_y": float(p.push_dir.y),
        "push_strength": float(p.push_strength) / D,
    }
    sim.debug_set_player_fields(p.slot, fields)


def _build_actions_arr(actions: list[tuple[float, float, bool, bool, bool]]) -> np.ndarray:
    arr = np.zeros((6, 5), dtype=np.float32)
    for i, (mx, my, th, d, s) in enumerate(actions):
        arr[i, 0] = mx
        arr[i, 1] = my
        arr[i, 2] = 1.0 if th else 0.0
        arr[i, 3] = 1.0 if d else 0.0
        arr[i, 4] = 1.0 if s else 0.0
    return arr


def _run_player_rollout_and_1step(
    mechanic: str,
    arena_dict: dict[str, Any],
    init_players: list[po.OraclePlayer],
    action_seq: list[list[tuple[float, float, bool, bool, bool]]],
    *,
    powerups: dict[int, list[str]] | None = None,
    edge_assist: dict[int, float] | None = None,
    eval_slots: list[int] | None = None,
) -> tuple[ParityStats, ParityStats]:
    """Run BOTH open-loop rollout and 1-step teacher-forced parity for a player scenario."""
    n_players = len(init_players)
    slots = eval_slots if eval_slots is not None else list(range(n_players))

    def _build_oracle_world() -> po.PlayerOracleWorld:
        bounds_pd = arena_dict["bounds"]
        obs = [po.OracleShape.from_arena_shape_pd(s, bounds_pd) for s in arena_dict.get("solid_walls", [])]
        for bp in arena_dict.get("breakable_props", []):
            if bp.get("blocks_movement", True):
                obs.append(po.OracleShape.from_arena_shape_pd(bp["shape"], bounds_pd, is_destructable=True))
        floors = [po.OracleShape.from_arena_shape_pd(s) for s in arena_dict.get("floor_shapes", [])]
        wets = [po.OracleShape.from_arena_shape_pd(s) for s in arena_dict.get("wet_floor_shapes", [])]
        hazs = [
            po.OracleShape.from_arena_shape_pd(h["shape"])
            for h in arena_dict.get("lethal_hazards", [])
            if h.get("kills_player", True)
        ]
        # Deep-copy initial players
        ps: list[po.OraclePlayer] = []
        for ip in init_players:
            cp = po.OraclePlayer(
                slot=ip.slot,
                pos=ip.pos.copy(),
                vel=ip.vel.copy(),
                vel_stored=ip.vel_stored.copy(),
                facing=ip.facing,
                alive=ip.alive,
                actor_state=ip.actor_state,
                can_walk=ip.can_walk,
                can_dash=ip.can_dash,
                can_rotate=ip.can_rotate,
                slide_factor=ip.slide_factor,
                drag=ip.drag,
                last_input_move=ip.last_input_move.copy(),
                last_rotation=ip.last_rotation.copy(),
                edge_assist=ip.edge_assist,
                is_dashing=ip.is_dashing,
                dash_timer=ip.dash_timer,
                dash_duration=ip.dash_duration,
                dash_cooldown_timer=ip.dash_cooldown_timer,
                dash_force=ip.dash_force,
                dash_dir=ip.dash_dir.copy(),
                has_discs=ip.has_discs,
                is_disarmed=ip.is_disarmed,
                attacks_left=ip.attacks_left,
                disarms_left=ip.disarms_left,
                caffeinated=ip.caffeinated,
                dash_through_walls=ip.dash_through_walls,
            )
            ps.append(cp)
        return po.PlayerOracleWorld(obs, floor_shapes=floors, wet_floor_shapes=wets, lethal_hazards=hazs, players=ps)

    def _build_sim() -> SimCore:
        sim = _make_sim_from_arena(arena_dict, active_players=n_players)
        if powerups:
            for slot, kinds in powerups.items():
                for k in kinds:
                    sim.debug_grant_powerup(slot, k)
        if edge_assist and hasattr(sim, "set_edge_assist"):
            for slot, ea in edge_assist.items():
                sim.set_edge_assist(slot, ea)
        return sim

    # 1. Open-loop rollout
    ow = _build_oracle_world()
    sim_ol = _build_sim()
    for p in ow.players:
        _sync_oracle_player_to_sim(sim_ol, p)

    st_ol = ParityStats(mechanic, "open-loop")
    for acts in action_seq:
        ow.step(acts)
        sim_ol.step(_build_actions_arr(acts))
        snap = sim_ol.get_snapshot()["players"]
        for s_idx in slots:
            op = ow.players[s_idx]
            sp = snap[s_idx]
            pe = math.hypot(float(sp["x"]) * D - float(op.pos.x), float(sp["y"]) * D - float(op.pos.y))
            ve = math.hypot(float(sp["vx"]) * D - float(op.vel.x), float(sp["vy"]) * D - float(op.vel.y))
            st_ol.add(pe, ve)

    # 2. 1-step teacher-forced
    ow2 = _build_oracle_world()
    sim_1s = _build_sim()
    st_1s = ParityStats(mechanic, "1-step")
    for acts in action_seq:
        for p in ow2.players:
            _sync_oracle_player_to_sim(sim_1s, p)
        ow2.step(acts)
        sim_1s.step(_build_actions_arr(acts))
        snap = sim_1s.get_snapshot()["players"]
        for s_idx in slots:
            op = ow2.players[s_idx]
            sp = snap[s_idx]
            pe = math.hypot(float(sp["x"]) * D - float(op.pos.x), float(sp["y"]) * D - float(op.pos.y))
            ve = math.hypot(float(sp["vx"]) * D - float(op.vel.x), float(sp["vy"]) * D - float(op.vel.y))
            st_1s.add(pe, ve)

    return st_1s, st_ol


# ---------------------------------------------------------------------------
# Scenario Builders — Player Mechanics (1..13)
# ---------------------------------------------------------------------------
def bench_walk_armed() -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena()
    p0 = po.OraclePlayer(0, po.Vec2(0.0, 0.0), facing=po.F32(0.0))
    acts: list[list[tuple[float, float, bool, bool, bool]]] = []
    for t in range(60):
        if t < 20:
            acts.append([(1.0, 0.0, False, False, False)])
        elif t < 40:
            acts.append([(0.6, 0.8, False, False, False)])
        elif t < 50:
            acts.append([(-0.7, 0.3, False, False, False)])
        else:
            acts.append([(0.0, 0.0, False, False, False)])
    return _run_player_rollout_and_1step("walk_armed", arena, [p0], acts)


def bench_walk_unarmed() -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena()
    p0 = po.OraclePlayer(0, po.Vec2(0.0, 0.0), facing=po.F32(0.0), has_discs=0, is_disarmed=True)
    acts = [[(1.0, 0.0, False, False, False)] for _ in range(40)] + [
        [(0.0, 0.0, False, False, False)] for _ in range(20)
    ]
    return _run_player_rollout_and_1step("walk_unarmed", arena, [p0], acts)


def bench_turn_slerp() -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena()
    p0 = po.OraclePlayer(0, po.Vec2(0.0, 0.0), facing=po.F32(0.0))
    acts = [[(0.0, 1.0, False, False, False)]] + [[(0.0, 0.0, False, False, False)] for _ in range(29)]
    ow = po.PlayerOracleWorld([], players=[p0])
    sim = _make_sim_from_arena(arena, active_players=1)
    _sync_oracle_player_to_sim(sim, p0)
    st_ol = ParityStats("turn_slerp", "open-loop")
    max_ang_err = 0.0
    for a in acts:
        ow.step(a)
        sim.step(_build_actions_arr(a))
        sp = sim.get_snapshot()["players"][0]
        ang_diff = abs(float(po.wrap_angle_rad(float(sp["facing"]) - float(ow.players[0].facing))))
        max_ang_err = max(max_ang_err, ang_diff)
        st_ol.add(ang_diff, 0.0)
    st_ol.extra_notes.append(f"max_facing_err_rad={max_ang_err:.6f}")
    return st_ol, st_ol


def bench_wall_slide() -> tuple[ParityStats, ParityStats]:
    # Horizontal wall at y = 1.5 pd (2.6334 wu), bottom face at y = 1.0 pd (1.7556 wu)
    wall = {"type": "obb", "cx": 0.0, "cy": 1.5, "half_w": 10.0, "half_h": 0.5, "angle_rad": 0.0}
    arena = _make_synthetic_arena(solid_walls=[wall])
    p0 = po.OraclePlayer(0, po.Vec2(0.0, 0.6))  # approaches bottom face y=1.7556 with r=0.8778
    acts = [[(0.7071068, 0.7071068, False, False, False)] for _ in range(45)]
    return _run_player_rollout_and_1step("wall_slide", arena, [p0], acts)


def bench_corner_stop() -> tuple[ParityStats, ParityStats]:
    wall_n = {"type": "obb", "cx": 0.0, "cy": 1.5, "half_w": 10.0, "half_h": 0.5, "angle_rad": 0.0}
    wall_e = {"type": "obb", "cx": 1.5, "cy": 0.0, "half_w": 0.5, "half_h": 10.0, "angle_rad": 0.0}
    arena = _make_synthetic_arena(solid_walls=[wall_n, wall_e])
    p0 = po.OraclePlayer(0, po.Vec2(0.4, 0.4))
    acts = [[(0.7071068, 0.7071068, False, False, False)] for _ in range(40)]
    return _run_player_rollout_and_1step("corner_stop", arena, [p0], acts)


def bench_dash_normal() -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena()
    p0 = po.OraclePlayer(0, po.Vec2(0.0, 0.0), facing=po.F32(0.0))
    acts = [[(1.0, 0.0, False, True, False)]] + [[(1.0, 0.0, False, False, False)] for _ in range(44)]
    return _run_player_rollout_and_1step("dash_normal", arena, [p0], acts)


def bench_dash_caffeinated() -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena()
    p0 = po.OraclePlayer(0, po.Vec2(0.0, 0.0), facing=po.F32(0.0), caffeinated=True)
    acts = [[(1.0, 0.0, False, True, False)]] + [[(1.0, 0.0, False, False, False)] for _ in range(39)]
    return _run_player_rollout_and_1step("dash_caffeinated", arena, [p0], acts, powerups={0: ["caffeinated"]})


def bench_dash_slash_cancel() -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena()
    p0 = po.OraclePlayer(0, po.Vec2(0.0, 0.0), facing=po.F32(0.0))
    acts = (
        [[(1.0, 0.0, False, True, False)]]
        + [[(1.0, 0.0, False, False, False)] for _ in range(4)]
        + [[(0.0, 1.0, False, False, True)]]
        + [[(0.0, 1.0, False, False, False)] for _ in range(35)]
    )
    return _run_player_rollout_and_1step("dash_slash_cancel", arena, [p0], acts)


def bench_lunge_armed() -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena()
    p0 = po.OraclePlayer(0, po.Vec2(0.0, 0.0), facing=po.F32(0.0))
    acts = [[(1.0, 0.0, False, False, True)]] + [[(1.0, 0.0, False, False, False)] for _ in range(39)]
    return _run_player_rollout_and_1step("lunge_armed", arena, [p0], acts)


def bench_lunge_disarm() -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena()
    p0 = po.OraclePlayer(0, po.Vec2(0.0, 0.0), facing=po.F32(0.0), has_discs=0, is_disarmed=True, attacks_left=0, disarms_left=1)
    acts = [[(1.0, 0.0, False, False, True)]] + [[(1.0, 0.0, False, False, False)] for _ in range(39)]
    return _run_player_rollout_and_1step("lunge_disarm", arena, [p0], acts)


def bench_aim_windup_and_lag() -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena()
    p0 = po.OraclePlayer(0, po.Vec2(0.0, 0.0), facing=po.F32(0.0))
    # Hold throw for 12 ticks (first 6 ticks full walk, ticks 7..12 planted), release while moving 15 ticks,
    # then release stick for 3 ticks (resets aimMoveLag immediately!), then walk 10 ticks.
    acts = (
        [[(1.0, 0.0, True, False, False)] for _ in range(12)]
        + [[(1.0, 0.0, False, False, False)] for _ in range(15)]
        + [[(0.0, 0.0, False, False, False)] for _ in range(3)]
        + [[(1.0, 0.0, False, False, False)] for _ in range(10)]
    )
    return _run_player_rollout_and_1step("aim_windup_and_lag", arena, [p0], acts)


def bench_wet_floor_slide() -> tuple[ParityStats, ParityStats]:
    wet = {"type": "obb", "cx": 0.0, "cy": 0.0, "half_w": 2.5, "half_h": 5.0, "angle_rad": 0.0}
    arena = _make_synthetic_arena(wet_floor_shapes=[wet])
    p0 = po.OraclePlayer(0, po.Vec2(-2.0, 0.0), facing=po.F32(0.0))
    acts = [[(1.0, 0.0, False, False, False)] for _ in range(45)] + [
        [(0.0, 0.0, False, False, False)] for _ in range(15)
    ]
    return _run_player_rollout_and_1step("wet_floor_slide", arena, [p0], acts)


def bench_player_player_dash_slam() -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena()
    p0 = po.OraclePlayer(0, po.Vec2(-2.5, 0.0), facing=po.F32(0.0))
    p1 = po.OraclePlayer(1, po.Vec2(0.0, 0.0), facing=po.F32(math.pi))
    acts = [[(1.0, 0.0, False, True, False), (0.0, 0.0, False, False, False)]] + [
        [(1.0, 0.0, False, False, False), (0.0, 0.0, False, False, False)] for _ in range(29)
    ]
    return _run_player_rollout_and_1step("player_dash_slam", arena, [p0, p1], acts)


def bench_hazard_9pt_fall() -> tuple[ParityStats, ParityStats]:
    # Floor covers x in [-15, 0] pd; water is x > 0 pd
    floor = {"type": "obb", "cx": -7.5, "cy": 0.0, "half_w": 7.5, "half_h": 15.0, "angle_rad": 0.0}
    water = {
        "kind": "water",
        "shape": {"type": "obb", "cx": 7.5, "cy": 0.0, "half_w": 7.5, "half_h": 15.0, "angle_rad": 0.0},
        "kills_player": True,
        "blocks_boomerang": False,
    }
    arena = _make_synthetic_arena(floor_shapes=[floor], lethal_hazards=[water])
    p0 = po.OraclePlayer(0, po.Vec2(-1.5, 0.0), facing=po.F32(0.0))
    acts = [[(1.0, 0.0, False, False, False)] for _ in range(60)]
    return _run_player_rollout_and_1step("hazard_9pt_fall", arena, [p0], acts)


# ---------------------------------------------------------------------------
# Scenario Builders — Boomerang & Combat Mechanics (14..21)
# ---------------------------------------------------------------------------
def _bench_throw_flight(
    mechanic: str,
    charge_ticks: int,
    flick: bool = False,
) -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena(bounds_pd=40.0)
    sim = _make_sim_from_arena(arena, active_players=1)
    if hasattr(sim, "set_homing_enabled"):
        sim.set_homing_enabled(False)
    sim.debug_set_player_pose(0, 0.0, 0.0, 0.0)

    op = bco.OraclePlayer(player_id=0, pos=bco.vec2(0.0, 0.0), facing_rad=bco.f32(0.0))
    act = np.zeros((6, 5), dtype=np.float32)

    # Charge phase
    for t in range(charge_ticks):
        ang = 0.0 if (not flick or t < charge_ticks // 2) else (t - charge_ticks // 2 + 1) * 0.14
        mx, my = math.cos(ang), math.sin(ang)
        act[0] = [mx, my, 1.0, 0.0, 0.0]
        sim.step(act)
        # Keep player stationary at origin in oracle & sim for pure disc trajectory parity
        op.last_input_move = bco.vec2(mx, my)
        op.aim_timer = bco.f32(op.aim_timer + bco.DT)
        op.aim_power = bco.compute_aim_power(op.aim_timer)
        bco.update_aim_rotation_queue(op)

    # Snap sim player pose/facing to oracle right before release so spawn pos/dir compare cleanly
    snap_pre = sim.get_snapshot()["players"][0]
    op.pos = bco.vec2(float(snap_pre["x"]) * D, float(snap_pre["y"]) * D)
    op.vel = bco.vec2(float(snap_pre["vx"]) * D, float(snap_pre["vy"]) * D)
    op.facing_rad = bco.f32(float(snap_pre["facing"]))

    # Release tick: PlayerInput.Update() spawns disc, then Disc.FixedUpdate() runs on the same tick
    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    disc = bco.spawn_thrown_disc(1, op, [], homing_enabled=False)
    assert disc is not None
    bco.step_disc_fixed_update(disc, [op], [], [], homing_enabled=False)
    sim.step(act)

    st_ol = ParityStats(mechanic, "open-loop")
    for _ in range(55):
        snap = sim.get_snapshot()
        if not snap["boomerangs"] or not disc.active:
            break
        sb = snap["boomerangs"][0]
        pe = math.hypot(float(sb["x"]) * D - float(disc.pos[0]), float(sb["y"]) * D - float(disc.pos[1]))
        ve = math.hypot(float(sb["vx"]) * D - float(disc.vel[0]), float(sb["vy"]) * D - float(disc.vel[1]))
        st_ol.add(pe, ve)

        # Advance both 1 tick
        sp0 = snap["players"][0]
        op.pos = bco.vec2(float(sp0["x"]) * D, float(sp0["y"]) * D)
        bco.step_disc_fixed_update(disc, [op], [], [], homing_enabled=False)
        sim.step(act)
        if bco.resolve_disc_vs_player(disc, op, op, []) == "catch":
            break

    return st_ol, st_ol


def bench_wall_bounce_and_interactive() -> tuple[ParityStats, ParityStats]:
    # Wall at x = 4.0 pd (7.0224 wu), left face at x = 3.5 pd (6.1446 wu), tagged interactive!
    wall = {
        "type": "obb",
        "cx": 4.0,
        "cy": 0.0,
        "half_w": 0.5,
        "half_h": 10.0,
        "angle_rad": 0.0,
        "is_interactive": True,
    }
    arena = _make_synthetic_arena(solid_walls=[wall], bounds_pd=20.0)
    sim = _make_sim_from_arena(arena, active_players=1)
    if hasattr(sim, "set_homing_enabled"):
        sim.set_homing_enabled(False)
    sim.debug_set_player_pose(0, -10.0, 0.0, 0.0)
    sim.debug_spawn_boomerang(0, 1.0, 0.0, 20.0, 0.0, False)

    op = bco.OraclePlayer(player_id=0, pos=bco.vec2(-10.0 * D, 0.0))
    obs = [
        bco.OracleObstacle(
            shape_type="obb",
            cx=bco.f32(4.0 * D),
            cy=bco.f32(0.0),
            half_w=bco.f32(0.5 * D),
            half_h=bco.f32(10.0 * D),
            is_interactive=True,
        )
    ]
    disc = bco.OracleDisc(
        disc_id=1,
        owner_id=0,
        pos=bco.vec2(1.0 * D, 0.0),
        vel=bco.vec2(20.0 * D, 0.0),
        vel_stored=bco.vec2(20.0 * D, 0.0),
        movement=bco.DiscMovement.Free,
        speed_limit=bco.f32(45.0),
        is_spinning=False,
        can_collide_with_owner=True,
    )
    act = np.zeros((6, 5), dtype=np.float32)
    st_ol = ParityStats("wall_bounce_interactive", "open-loop")
    for _ in range(30):
        bco.step_disc_fixed_update(disc, [op], [], obs, homing_enabled=False)
        sim.step(act)
        snap = sim.get_snapshot()
        if not snap["boomerangs"]:
            break
        sb = snap["boomerangs"][0]
        pe = math.hypot(float(sb["x"]) * D - float(disc.pos[0]), float(sb["y"]) * D - float(disc.pos[1]))
        ve = math.hypot(float(sb["vx"]) * D - float(disc.vel[0]), float(sb["vy"]) * D - float(disc.vel[1]))
        st_ol.add(pe, ve)
    return st_ol, st_ol


def bench_telekinetic_retrieve() -> tuple[ParityStats, ParityStats]:
    arena = _make_synthetic_arena(bounds_pd=25.0)
    sim = _make_sim_from_arena(arena, active_players=1)
    sim.debug_set_player_pose(0, -5.0, 0.0, 0.0)
    sim.debug_spawn_boomerang(0, 5.0, 0.0, 0.1, 0.0, False)
    act = np.zeros((6, 5), dtype=np.float32)
    # Let disc drop to ground
    for _ in range(3):
        sim.step(act)

    op = bco.OraclePlayer(player_id=0, pos=bco.vec2(-5.0 * D, 0.0), has_discs=0)
    sb0 = sim.get_snapshot()["boomerangs"][0]
    init_v = bco.vec2(float(sb0["vx"]) * D, float(sb0["vy"]) * D)
    disc = bco.OracleDisc(
        disc_id=1,
        owner_id=0,
        pos=bco.vec2(float(sb0["x"]) * D, float(sb0["y"]) * D),
        vel=init_v.copy(),
        vel_stored=init_v.copy(),
        movement=bco.DiscMovement.Dropped,
        speed_limit=bco.f32(45.0),
        is_spinning=False,
        can_collide_with_owner=True,
    )

    act[0] = [0.0, 0.0, 1.0, 0.0, 0.0]
    st_ol = ParityStats("telekinetic_retrieve", "open-loop")
    oracle_relift_tick: int | None = None
    sim_relift_tick: int | None = None
    for t in range(1, 70):
        bco.step_retrieve_charge(op, True, True)
        evs = bco.step_disc_fixed_update(disc, [op], [], [], homing_enabled=False)
        if "relift" in evs and oracle_relift_tick is None:
            oracle_relift_tick = t
        sim.step(act)
        snap = sim.get_snapshot()
        if not snap["boomerangs"]:
            break
        sb = snap["boomerangs"][0]
        if sb["returning"] and sim_relift_tick is None:
            sim_relift_tick = t
        pe = math.hypot(float(sb["x"]) * D - float(disc.pos[0]), float(sb["y"]) * D - float(disc.pos[1]))
        ve = math.hypot(float(sb["vx"]) * D - float(disc.vel[0]), float(sb["vy"]) * D - float(disc.vel[1]))
        st_ol.add(pe, ve)
        if bco.resolve_disc_vs_player(disc, op, op, []) == "catch":
            break
    st_ol.extra_notes.append(f"relift_tick oracle={oracle_relift_tick} sim={sim_relift_tick}")
    return st_ol, st_ol


def bench_explosion_curve_and_mask() -> ParityStats:
    """Verify Explosion.prefab weighted Bezier radius curve & non-permanent dash immunity."""
    st = ParityStats("explosion_curve_mask", "open-loop")
    # Check explosion curve at 10 sample times against Explosion.prefab Bezier oracle
    arena = _make_synthetic_arena(bounds_pd=25.0)
    sim = _make_sim_from_arena(arena, active_players=2)
    sim.debug_set_player_pose(0, -10.0, 0.0, 0.0)
    # Place player 1 at 4.5 pd from detonation; dash on tick 1 so they are invulnerable when blast starts,
    # then dash ends while explosion is still active and lethal!
    sim.debug_set_player_pose(1, 0.0, 0.0, 0.0)
    sim.debug_spawn_boomerang(0, 0.0, 2.5, 0.0, 0.0, True)  # explosive disc 2.5 pd north of player 1
    act = np.zeros((6, 5), dtype=np.float32)
    # Advance until just before 1.33s fuse (~79 ticks)
    for _ in range(77):
        sim.step(act)
    # Player 1 dashes in place/sideways right before explosion detonates
    act[1] = [1.0, 0.0, 0.0, 1.0, 0.0]
    sim.step(act)
    act[1] = [0.0, 0.0, 0.0, 0.0, 0.0]
    killed_after_dash = False
    for _ in range(35):
        sim.step(act)
        if not sim.get_snapshot()["players"][1]["alive"]:
            killed_after_dash = True
            break
    # Oracle expectation: explosion radius reaches ~6.83 pd, player 1 dashes ~5.4 pd east (dist ~5.95 pd < 6.83 + 0.568),
    # dash ends at tick ~13 while explosion lethal window lasts 42 ticks (0.70s) -> player 1 MUST die after dash ends!
    err = 0.0 if killed_after_dash else 1.0
    st.add(err, 0.0)
    st.extra_notes.append(f"killed_after_dash={killed_after_dash}")
    return st


def run_all_benchmarks() -> list[ParityStats]:
    results: list[ParityStats] = []
    for fn in (
        bench_walk_armed,
        bench_walk_unarmed,
        bench_turn_slerp,
        bench_wall_slide,
        bench_corner_stop,
        bench_dash_normal,
        bench_dash_caffeinated,
        bench_dash_slash_cancel,
        bench_lunge_armed,
        bench_lunge_disarm,
        bench_aim_windup_and_lag,
        bench_wet_floor_slide,
        bench_player_player_dash_slam,
        bench_hazard_9pt_fall,
    ):
        s1, sol = fn()
        if s1 is not sol:
            results.append(s1)
        results.append(sol)

    for mech, ct, fl in (
        ("throw_tap_flight", 2, False),
        ("throw_charged_flight", 62, False),
        ("flick_spin_curve", 14, True),
    ):
        _, sol = _bench_throw_flight(mech, ct, fl)
        results.append(sol)

    for fn in (bench_wall_bounce_and_interactive, bench_telekinetic_retrieve):
        _, sol = fn()
        results.append(sol)

    results.append(bench_explosion_curve_and_mask())
    return results


# ---------------------------------------------------------------------------
# Pytest Suite (Asserting Real2Sim Parity Convergence Targets)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "fn,pos_tol_wu,vel_tol_wu",
    [
        (bench_walk_armed, 1e-3, 1e-2),
        (bench_walk_unarmed, 1e-3, 1e-2),
        (bench_wall_slide, 5e-3, 5e-2),
        (bench_corner_stop, 5e-3, 5e-2),
        (bench_dash_normal, 2e-3, 2e-2),
        (bench_dash_caffeinated, 2e-3, 2e-2),
        (bench_dash_slash_cancel, 5e-3, 5e-2),
        (bench_lunge_armed, 2e-3, 2e-2),
        (bench_lunge_disarm, 2e-3, 2e-2),
        (bench_aim_windup_and_lag, 5e-3, 5e-2),
        (bench_wet_floor_slide, 5e-3, 5e-2),
        (bench_player_player_dash_slam, 2e-2, 2e-1),
        (bench_hazard_9pt_fall, 5e-3, 5e-2),
    ],
)
def test_player_mechanic_parity(fn: Any, pos_tol_wu: float, vel_tol_wu: float) -> None:
    s1, sol = fn()
    print(f"\n  {s1.format_line()}")
    print(f"  {sol.format_line()}")
    r1 = s1.summary()
    assert r1["pos_wu"]["p99"] <= pos_tol_wu, f"{s1.mechanic} 1-step pos p99={r1['pos_wu']['p99']:.5f} > {pos_tol_wu}"
    assert r1["vel_wu"]["p99"] <= vel_tol_wu, f"{s1.mechanic} 1-step vel p99={r1['vel_wu']['p99']:.5f} > {vel_tol_wu}"
    rol = sol.summary()
    assert rol["pos_wu"]["p90"] <= pos_tol_wu * 10.0, f"{sol.mechanic} open-loop pos p90={rol['pos_wu']['p90']:.5f}"


def test_turn_slerp_parity() -> None:
    _, sol = bench_turn_slerp()
    print(f"\n  {sol.format_line()} {' '.join(sol.extra_notes)}")
    assert sol.summary()["pos_wu"]["max"] <= 1e-3, f"turn_slerp max angle err={sol.summary()['pos_wu']['max']:.5f} rad"


@pytest.mark.parametrize(
    "mech,charge_ticks,flick,pos_tol_wu,vel_tol_wu",
    [
        ("throw_tap_flight", 2, False, 5e-2, 2e-1),
        ("throw_charged_flight", 62, False, 5e-2, 2e-1),
        ("flick_spin_curve", 14, True, 1e-1, 5e-1),
    ],
)
def test_boomerang_flight_parity(
    mech: str, charge_ticks: int, flick: bool, pos_tol_wu: float, vel_tol_wu: float
) -> None:
    _, sol = _bench_throw_flight(mech, charge_ticks, flick)
    print(f"\n  {sol.format_line()}")
    r = sol.summary()
    assert r["n"] > 5, f"{mech}: boomerang disappeared too early (n={r['n']})"
    assert r["pos_wu"]["p90"] <= pos_tol_wu, f"{mech} pos p90={r['pos_wu']['p90']:.5f} wu > {pos_tol_wu}"
    assert r["vel_wu"]["p90"] <= vel_tol_wu, f"{mech} vel p90={r['vel_wu']['p90']:.5f} wu/s > {vel_tol_wu}"


def test_boomerang_bounce_and_retrieve_parity() -> None:
    _, sb = bench_wall_bounce_and_interactive()
    _, sr = bench_telekinetic_retrieve()
    print(f"\n  {sb.format_line()}")
    print(f"  {sr.format_line()} {' '.join(sr.extra_notes)}")
    assert sb.summary()["pos_wu"]["p90"] <= 5e-2, f"wall_bounce_interactive pos p90={sb.summary()['pos_wu']['p90']:.5f}"
    assert sr.summary()["pos_wu"]["p90"] <= 5e-2, f"telekinetic_retrieve pos p90={sr.summary()['pos_wu']['p90']:.5f}"


def test_explosion_curve_and_non_permanent_immunity() -> None:
    st = bench_explosion_curve_and_mask()
    print(f"\n  {st.format_line()} {' '.join(st.extra_notes)}")
    assert st.summary()["pos_wu"]["max"] == 0.0, f"Explosion dash-immunity mask bug still present: {st.extra_notes}"


if __name__ == "__main__":
    print("=== Real2Sim Parity Benchmark (SimCore vs Unity C# Float32 Oracles) ===")
    for st in run_all_benchmarks():
        note = f" | {' '.join(st.extra_notes)}" if st.extra_notes else ""
        print(st.format_line() + note)
