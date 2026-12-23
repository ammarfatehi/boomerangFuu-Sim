"""One-step parity of sim_core vs real-game recordings.

For each recorded tick pair (a -> b): load every player's real state from `a` into
SimCore, apply the inputs recorded on `b`, step once, compare against `b`.
Errors are reported in real game units, bucketed by what the player was doing.

Usage: python recorder/validate/sim_core_parity.py [recordings/*.jsonl] [--json out.json]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bfu_sim._sim_core import SimCore
from training.bridge_obs import (
    load_arena_dict,
    resolve_arena_id,
    unity_pos_to_arena_pd,
    unity_vec_to_arena,
)
from training.live_geometry import rest_pos, wall_center  # noqa: E402

D = 1.7556  # real units per player diameter
DT = 0.016666  # exact TimeManager.asset Fixed Timestep
FAR = 1000.0
MAX_BOOMERANGS = 12


def hold_input_on_death(ticks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A player's logged input reads all zeros once it is dead, so the tick it dies on looks like a
    throw release (and stick release) that never happened. Keep the previous tick's input there."""
    for j in range(1, len(ticks)):
        prev = _players_by_slot(ticks[j - 1].get("players", []))
        for p in ticks[j].get("players", []):
            q = prev.get(p["slot"])
            if q is not None and q.get("state") == "Alive" and p.get("state") != "Alive" and "inp" in q:
                p["inp"] = dict(q["inp"], tr=0, d=0, a=0, df=0, af=0, tf=0)
    mark_throw_sources(ticks)
    return ticks


def double_level(ticks: list[dict[str, Any]], arena_dict: dict[str, Any]) -> bool:
    """A round whose first tick already has a moving wall away from its start slot was recorded
    with a stale second Level instance loaded: the recorder logs one copy of each MovingObstacle
    while the other (always in the complementary slot) still collides. Discs and players bounce
    off walls the recording doesn't contain (Dec 17 Maze r6, r9, r11-r17), so these rounds can't
    be replayed exactly."""
    # The stale copy's Switch fires too: any melee x Switch trigger logged twice in one tick
    # (Dec 17 Maze r5, r8, r10; r8 t132's bounce is exactly the switch bounce applied twice).
    for t in ticks:
        seen = set()
        for tr in t.get("triggers") or []:
            if tr.get("k") == "melee" and tr.get("bt") == "Switch":
                key = (tr.get("a"), tr.get("bn"))
                if key in seen:
                    return True
                seen.add(key)
    mws = arena_dict.get("moving_walls", [])
    t0 = next((t for t in ticks if t.get("moving_obstacles")), None)
    if t0 is None or not mws:
        return False
    for k, (mw, mo) in enumerate(zip(mws, t0["moving_obstacles"])):
        x, y = wall_center(arena_dict, k, *unity_pos_to_arena_pd(float(mo["pos"][0]), float(mo["pos"][1]), arena_dict, wu_per_pd=D))
        p0 = mw["positions"][0]
        if math.hypot(x - p0["x"], y - p0["y"]) > 0.05:
            return True
    return False


def mark_throw_sources(ticks: list[dict[str, Any]]) -> None:
    """Annotate players for the harness (keys start with '_'):
    - '_controlled': a slot driven through PlayerInput (bridge bots record is_bot=True too) owns a
      ThrowDisc_Controlled disc somewhere in the file. Those never call PlayerAI's RotateSnapTo.
    - '_launch_dir': on the tick a ThrowDisc_AI disc spawns without bouncing, its recorded
      throw_dir (Unity frame) is the exact direction PlayerAI snapped to (or the facing, no snap)."""
    controlled: set[int] = set()
    for t in ticks:
        for d in t.get("discs", []) or []:
            if d.get("spawn_source") == "ThrowDisc_Controlled":
                controlled.add(int(d["owner_id"]))
    for j, t in enumerate(ticks):
        by_id = {int(p["id"]): p for p in t.get("players", []) if "id" in p}
        prev_by_id = {int(p["id"]): p for p in ticks[j - 1].get("players", []) if "id" in p} if j > 0 else {}
        for pid, p in by_id.items():
            if pid in controlled:
                p["_controlled"] = True
        for d in t.get("discs", []) or []:
            if d.get("spawn_source") != "ThrowDisc_AI" or d.get("spawn_tick") != t.get("tick"):
                continue
            p, q = by_id.get(int(d["owner_id"])), prev_by_id.get(int(d["owner_id"]))
            td = d.get("throw_dir")
            if p is None or q is None or not td:
                continue
            rvx, rvy = d["vel"][0] - q["vel"][0], d["vel"][1] - q["vel"][1]
            rl = math.hypot(rvx, rvy)
            sp, f = d.get("spawn_pos"), d.get("spawn_interp_factor")
            z = {int(x["id"]): x for x in ticks[j - 2].get("players", []) if "id" in x}.get(int(d["owner_id"])) if j > 1 else None
            if sp and f is not None and z is not None:
                # The disc spawns straight ahead of the drawn player. A throw_dir far off that line is
                # a bounce off a wall right in front of the player (r70_LevelHenge t600).
                ox, oy = (sp[k] - z["pos"][k] - (q["pos"][k] - z["pos"][k]) * f for k in (0, 1))
                if ox * td[0] + oy * td[1] < 0.5 * math.hypot(ox, oy):
                    continue
                step = math.dist(d["pos"], sp)
                if int(d.get("fixed_steps", 1)) == 1 and step < 0.5 * math.hypot(*d["vel"]) * 0.016666:
                    continue  # stopped by a wall in its first step (r44_LevelFalling t399)
            if rl > 1e-6 and (rvx * td[0] + rvy * td[1]) / rl > 0.98:  # not reflected on its first tick
                p["_launch_dir"] = (float(td[0]), float(td[1]))


def seed_slash_disc_touch(sim: SimCore, prev_players: dict[int, dict], prev_discs: dict[int, dict], disc_ids: dict[int, int]) -> None:
    """Mark the discs (sim slot -> recorded id) already inside each MeleeCollider one tick before the load."""
    for s, p in prev_players.items():
        if p.get("state") != "Alive" or not p.get("is_attacking") or float(p.get("melee_timer", 0.0)) <= 0.0 or p.get("is_disarming"):
            continue
        mask = sum(1 << slot for slot, did in disc_ids.items()
                   if did in prev_discs and _melee_gap(p, tuple(map(float, prev_discs[did]["pos"][:2]))) <= 0.7125)
        if mask:
            sim.debug_set_player_fields(s, {"slash_disc_touch_mask": mask})


def apply_broken_props(sim: SimCore, tick: dict[str, Any], arena_dict: dict[str, Any]) -> None:
    """Load the recorded broken props. The recorder logs scene names and positions; the arena
    uses its own ids, so match each to the nearest breakable prop (within 0.5 pd)."""
    props = arena_dict.get("breakable_props", [])
    ids = []
    for bp in tick.get("broken_props", []) or []:
        x, y = rest_pos(arena_dict, bp, lambda u, v: unity_pos_to_arena_pd(u, v, arena_dict, wu_per_pd=D))
        best = None
        for pr in props:
            sh = pr["shape"]
            cx, cy = sh.get("cx"), sh.get("cy")
            if cx is None:
                continue
            d = math.hypot(cx - x, cy - y)
            if d < 0.5 and (best is None or d < best[0]):
                best = (d, pr["id"])
        if best:
            ids.append(best[1])
    sim.debug_set_broken_props(ids)


def apply_moving_walls(sim: SimCore, tick: dict[str, Any], arena_dict: dict[str, Any]) -> None:
    """Load recorded MovingObstacle state (newer recordings) and switch cooldowns. Each recorded
    wall is matched to the sim wall with the nearest stop; a moving wall targets the stop ahead
    along its velocity and starts from the stop behind it."""
    for k, sw in enumerate(tick.get("switches") or []):
        sim.debug_set_switch_cooldown(k, float(sw.get("cooldown", 0.0)))
    rec = [] if __import__("os").environ.get("NOMW") else (tick.get("moving_obstacles") or [])
    if not rec:
        return
    if "time" in tick and hasattr(sim, "debug_set_keeper_time"):
        # TimeKeeper.timeCounter ~ Time.time: its f32 resolution sets the pre-move timing
        sim.debug_set_keeper_time(float(tick["time"]))
    elif "keeper_time_est" in tick and hasattr(sim, "debug_set_keeper_time"):
        sim.debug_set_keeper_time(float(tick["keeper_time_est"]))
    stops = sim.debug_moving_wall_positions()
    used: set[int] = set()
    for k, mo in enumerate(rec):
        x, y = wall_center(arena_dict, k, *unity_pos_to_arena_pd(float(mo["pos"][0]), float(mo["pos"][1]), arena_dict, wu_per_pd=D))
        best = None
        for i, st in enumerate(stops):
            if i in used or not st:
                continue
            d = min(math.hypot(sx - x, sy - y) for sx, sy in st)
            if best is None or d < best[0]:
                best = (d, i)
        if best is None:
            continue
        i = best[1]
        used.add(i)
        st = stops[i]
        vx, vy = unity_vec_to_arena(float(mo["vel"][0]), float(mo["vel"][1]), arena_dict, scale=1.0 / D)
        phase = str(mo.get("state", "Static"))
        near = min(range(len(st)), key=lambda k: math.hypot(st[k][0] - x, st[k][1] - y))
        if phase == "Moving" and math.hypot(vx, vy) > 1e-3 and len(st) > 1:
            ahead = max(range(len(st)), key=lambda k: (st[k][0] - x) * vx + (st[k][1] - y) * vy)
            behind = min(range(len(st)), key=lambda k: (st[k][0] - x) * vx + (st[k][1] - y) * vy)
            start, target, idx = st[behind], st[ahead], ahead
        else:
            start = target = st[near]
            idx = near
        timer = 0.0
        reverse = False
        if phase == "PreMoving" and len(st) > 1 and float(mo.get("move_percent", 0.0)) >= 1.0:
            # Toggled again while PreMoving (MovingObstacle.ToggleTargetPosition, MovingObstacle.cs:
            # 388-427): posIndex stepped back, reverse, movePercent = 1 - 0 = 1, so when the pre-move
            # ends it snaps to its own stop and goes Static (r10_LevelMaze t118-129).
            reverse = True
        elif phase == "PreMoving" and len(st) > 1:
            # Toggle already advanced posIndex: still at the old stop, heading for the next one.
            idx = (near + 1) % len(st)
            target = st[idx]
            # Elapsed on the Update clock since the toggle = cooldownDur - the cooldown of the
            # switch that fired it (both count Update deltaTime from the same tick).
            cds = [float(sw.get("cooldown", 0.0)) for k, sw in enumerate(tick.get("switches") or [])
                   if k < len(arena_dict.get("switches") or []) and i in (arena_dict["switches"][k].get("targets") or [])]
            live = [c for c in cds if c > 0.0]
            if live:
                dur = float((arena_dict["switches"][0].get("cooldown") or 0.5))
                timer = max(0.0, dur - min(live))
                kt = tick.get("time", tick.get("keeper_time_est"))
                if kt is not None and timer > 0.0:
                    # the real f32 clock added each Update dt rounded to its resolution
                    ulp = 2.0 ** (math.floor(math.log2(max(1.0, float(kt)))) - 23)
                    n = max(1, round(timer * 60.0))
                    timer = n * round(timer / n / ulp) * ulp
        sim.debug_set_moving_wall(i, x, y, phase, float(mo.get("move_percent", 0.0)), tuple(start), tuple(target),
                                  idx, reverse, timer, (vx, vy))


DISC_SWITCH_R_WU = 0.7125 + 0.01  # sim check_disc_switch_trigger: trigger radius + Box2D skin


def switch_touch_mask(disc: dict[str, Any] | None, arena_dict: dict[str, Any]) -> int:
    """Bit per switch whose trigger box this recorded disc overlaps (sim Boomerang.switch_touch)."""
    if disc is None or disc.get("movement") == "Dropped":
        return 0
    x, y = unity_pos_to_arena_pd(float(disc["pos"][0]), float(disc["pos"][1]), arena_dict, wu_per_pd=D)
    mask = 0
    for k, sw in enumerate((arena_dict.get("switches") or [])[:8]):
        sh = sw["shape"]
        c, sn = math.cos(float(sh["angle_rad"])), math.sin(float(sh["angle_rad"]))
        dx, dy = x - float(sh["cx"]), y - float(sh["cy"])
        lx, ly = c * dx + sn * dy, -sn * dx + c * dy
        qx, qy = max(abs(lx) - float(sh["half_w"]), 0.0), max(abs(ly) - float(sh["half_h"]), 0.0)
        if math.hypot(qx, qy) * D < DISC_SWITCH_R_WU:
            mask |= 1 << k
    return mask


def _resolve_optional_arena(scene: str) -> str | None:
    try:
        return resolve_arena_id(scene)
    except ValueError:
        return None


def _pid_to_slot_map(players: list[dict[str, Any]]) -> dict[int, int]:
    return {
        int(p.get("id", p.get("slot", idx))): int(p.get("slot", idx))
        for idx, p in enumerate(players)
    }


def _players_by_slot(players: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(p.get("slot", idx)): p for idx, p in enumerate(players)}


def facing_from_player(p: dict[str, Any], arena_dict: dict[str, Any]) -> float:
    up = p.get("up")
    if isinstance(up, (list, tuple)) and len(up) >= 2:
        ux, uy = unity_vec_to_arena(float(up[0]), float(up[1]), arena_dict, scale=1.0)
        if math.hypot(ux, uy) > 1e-6:
            return math.atan2(uy, ux)
    r = math.radians(float(p.get("rot_z", 0.0)))
    ux, uy = unity_vec_to_arena(-math.sin(r), math.cos(r), arena_dict, scale=1.0)
    return math.atan2(uy, ux)


def facing_from_rot_z(rot_z: float) -> float:
    r = math.radians(rot_z)
    return math.atan2(math.cos(r), -math.sin(r))  # transform.up = (-sin, cos)


def moving_wall_zones(arena_dict: dict[str, Any]) -> list[tuple[float, float, float]]:
    """(cx, cy, radius) in pd around each `moving_wall`. The sim has these walls frozen at their
    scene-start position, but in the game Switch.Toggle() slides them between scene-authored
    positions that neither the map dump nor the recordings capture yet. Anything inside a zone
    is bucketed separately so it doesn't pollute the other buckets."""
    zones = []
    for w in arena_dict.get("solid_walls", []):
        if w.get("tag") == "moving_wall" and w.get("type") == "obb":
            reach = 2.0 * max(float(w["half_w"]), float(w["half_h"])) + 1.0
            zones.append((float(w["cx"]), float(w["cy"]), reach))
    return zones


def in_zone(zones: list[tuple[float, float, float]], x: float, y: float) -> bool:
    return any(math.hypot(x - cx, y - cy) < r for cx, cy, r in zones)


def bucket(pa: dict[str, Any], pb: dict[str, Any]) -> str:
    def any_(k: str) -> bool:
        return bool(pa.get(k, False)) or bool(pb.get(k, False))

    if pb.get("is_dashing") and not pa.get("is_dashing"):
        return "dash_start"
    if any_("is_dashing"):
        return "dash"
    if float(pb.get("push_timer", 0.0)) > float(pa.get("push_timer", 0.0)) + 1e-4:
        return f"push_start_{float(pb['push_timer']):.2f}"  # by duration = trigger source
    if float(pa.get("push_timer", 0.0)) > 0 or float(pb.get("push_timer", 0.0)) > 0 or any_("is_stunned"):
        return "pushback"
    if pb.get("is_lunging") and not pa.get("is_lunging"):
        return "slash_start"
    if float(pa.get("lunge_timer", 0.0)) > 0:
        return "slash_lunge"
    if any_("is_lunging") or any_("is_attacking") or any_("is_disarming"):
        return "slash_coast"
    if any_("is_aiming") or float(pb.get("retrieve_charge", 0.0)) > 0:
        return "aim"
    if float(pb.get("slide_factor", 1.0)) < 1.0 or float(pa.get("slide_factor", 1.0)) < 1.0:
        return "slide"
    return "walk"


def remaining_flag_time(ticks: list[dict[str, Any]], flag: str) -> list[list[float]]:
    """Seconds until slot `i`'s `flag` next becomes false, per tick (0 if already false)."""
    out = [[0.0] * 6 for _ in ticks]
    for i in range(6):
        run = 0
        for t in range(len(ticks) - 1, -1, -1):
            p = _players_by_slot(ticks[t].get("players", [])).get(i)
            run = run + 1 if (p is not None and bool(p.get(flag, False))) else 0
            # (run - 0.5) ticks: legacy recordings rounded fixed_dt to 0.01667, so a whole
            # number of ticks would leave a few microseconds and keep the flag on a tick too long.
            out[t][i] = max(run - 0.5, 0.0) * DT
    return out


def stun_fields(p: dict[str, Any], left: float) -> dict[str, Any]:
    """sim stun_timer = duration - stunTimer (Actor.CooldownStun counts up); stun_over when the
    timer already reached the duration (IsStunned clears on the next Update). Recordings without
    push_stun_duration fall back to the recorded flag's remaining run."""
    if p.get("is_stunned") and "push_stun_duration" in p and "stun_timer" in p:
        return {"stun_clock": (float(p["stun_timer"]), float(p["push_stun_duration"]))}
    if p.get("is_stunned") and "stun_timer" in p and _rounded(float(p["stun_timer"])) and float(p["stun_timer"]) > 0.0:
        # Dec 12: no frame times, so the sim counts 60 fps frames by the game's rule, where the flag goes
        # one frame after the timer fills up. `left` runs until the flag goes.
        left -= DT
        return {"stun_timer": max(left, 1e-7), "stun_over": left <= 0.0}
    return {"stun_timer": left, "stun_over": False}


DISC_STATES = ("Throwing", "Returning", "Free", "Dropped", "Controlled")
DISC_THROW_FORCE = 190.0 / D
WALK, UNARMED, DRAG_K = 200.0, 230.0, 1.0 - 11.0 * DT


def push_fields(ev: tuple[float, float, float] | None, timer: float, arena_dict: dict[str, Any]) -> dict[str, float]:
    if ev is None or timer <= 0:
        return {"push_timer": 0.0, "push_duration": 0.0, "push_strength": 0.0, "push_dir_x": 0.0, "push_dir_y": 0.0}
    dur, sx, sy = ev
    rx, ry = unity_vec_to_arena(sx, sy, arena_dict, scale=1.0)
    mag = math.hypot(rx, ry)
    return {
        "push_timer": timer,
        "push_duration": dur,
        "push_strength": mag / D,
        "push_dir_x": rx / mag if mag else 0.0,
        "push_dir_y": ry / mag if mag else 0.0,
    }


def infer_push_state(
    ticks: list[dict[str, Any]],
    disarmed_by_tick: list[list[bool]],
) -> tuple[dict[tuple[int, int], tuple[float, float, float]], set[tuple[int, int]]]:
    """Per (tick, slot): push state in Unity game units. Uses recorded push_* fields when
    present (new recorder); otherwise infers strength*dir for each push event from its first
    clean tick. Returns (state, fit_ticks) - fit ticks are excluded from scoring."""
    state: dict[tuple[int, int], tuple[float, float, float]] = {}
    fit: set[tuple[int, int]] = set()
    by_tick = [_players_by_slot(tk.get("players", [])) for tk in ticks]
    for i in range(6):
        event: list[Any] | None = None  # [duration, sx, sy]
        for t in range(len(ticks) - 1):
            pa = by_tick[t].get(i)
            pb = by_tick[t + 1].get(i)
            if pa is None or pb is None:
                event = None
                continue
            pt = float(pa.get("push_timer", 0.0))
            if pt <= 0:
                event = None
                continue
            if "push_strength" in pa and "push_dir" in pa:
                pdir = pa["push_dir"]
                pstr = float(pa["push_strength"])
                event = [float(pa.get("push_duration", pt)), float(pdir[0]) * pstr, float(pdir[1]) * pstr]
            else:
                prev_p = by_tick[t - 1].get(i) if t > 0 else None
                prev = float(prev_p.get("push_timer", 0.0)) if prev_p is not None else 0.0
                if event is None or pt > prev + 1e-4:  # new push started
                    event = [pt, None, None]
                if (
                    event[1] is None
                    and not any(pa.get(k) or pb.get(k) for k in ("is_dashing", "is_lunging"))
                    and pa.get("state") == "Alive"
                ):
                    w = 0.0
                    if pb.get("can_walk", True) and not pb.get("is_stunned", False):
                        w = UNARMED if disarmed_by_tick[t][i] else WALK
                    inp = pb.get("inp", {})
                    u = (float(inp.get("mx", 0.0)), float(inp.get("my", 0.0)))
                    frac = pt / max(float(event[0]), 1e-6)
                    if frac > 0.05:
                        r = [
                            float(pb["vel"][j]) / DRAG_K - float(pa["vel"][j]) - u[j] * w * DT
                            for j in (0, 1)
                        ]
                        event[1], event[2] = r[0] / (frac * DT * DT), r[1] / (frac * DT * DT)
                        fit.add((t, i))
            if event is not None and event[1] is not None:
                state[(t, i)] = (float(event[0]), float(event[1]), float(event[2]))
    return state, fit


@dataclass
class RecordingContext:
    """State the game doesn't log directly (or older recordings lack), rebuilt from a whole
    recording: remaining stun/lunge/invulnerability time, disarmed flag, in-progress pushback,
    dash start points and disc deflect bookkeeping. Shared by the single-tick and free-run checks."""
    stun_left: list
    lunge_left: list
    invuln_left: list
    defl_start: dict
    defl_left: dict
    by_tick: list
    dash_from: list
    disarmed_by_tick: list
    push_state: dict
    push_fit: set
    just_vuln: list
    player_defl: list


def estimate_interp_factors(ticks: list[dict[str, Any]], dt: float = 0.016666) -> None:
    """Recordings before Dec 15 do not log interp_factor (render interpolation phase of the frame's
    Update, (Time.time - Time.fixedTime) / fixedDeltaTime). Recover it from the recording: every
    Actor.ForgetPreviousTransforms on a moving player (RotateSnapTo at a bot's lunge / throw / silent
    snap) moves the body back by (1 - f) of its previous step, so that tick's residual
    pos_b - pos_a - vel_b * dt is exactly -(1 - f) * (pos_a - pos_z). On the Dec 15/17 files (logged f)
    1463 of 1486 such residuals give the logged value within 2e-3. Writes "interp_factor_est" on every
    tick that lacks "interp_factor": the event's own value on event ticks, circular-linear
    interpolation between neighbouring events elsewhere (f drifts slowly; 12_r5_LevelRooms t639)."""
    if not ticks or any("interp_factor" in t for t in ticks[:3]):
        return
    ev: dict[int, list[float]] = {}
    for i in range(2, len(ticks)):
        z, a, b = ticks[i - 2], ticks[i - 1], ticks[i]
        if "players" not in b or "players" not in a or "players" not in z:
            continue
        if b.get("tick") != a.get("tick", -9) + 1 or a.get("tick") != z.get("tick", -9) + 1:
            continue
        for s_ in range(min(len(z["players"]), len(a["players"]), len(b["players"]))):
            pz, pa, pb = z["players"][s_], a["players"][s_], b["players"][s_]
            if not (pz.get("state") == pa.get("state") == pb.get("state") == "Alive"):
                continue
            # A bot's dash start is always a RotateSnapTo (AI.cs:712-716) and obeys the same rule
            # (Dec 15/17: 466 of 478 dash starts give the logged f within 5e-3), also when the
            # residual is small (f near 1: 13_r11_LevelMaze(001843) t84, 0.0026 wu). A zero residual
            # is no event (13_r79_LevelMaze: it contradicts the neighbouring events). Mid-dash
            # steps never qualify.
            dash_start = bool(pb.get("is_dashing")) and not pa.get("is_dashing") \
                and bool(pb.get("is_bot")) and not pb.get("_controlled")
            if (pa.get("is_dashing") or pb.get("is_dashing")) and not dash_start:
                continue
            px, py = pa["pos"][0] - pz["pos"][0], pa["pos"][1] - pz["pos"][1]
            pl = math.hypot(px, py)
            if pl < 0.05:
                continue
            rx = pb["pos"][0] - pa["pos"][0] - pb["vel"][0] * dt
            ry = pb["pos"][1] - pa["pos"][1] - pb["vel"][1] * dt
            if math.hypot(rx, ry) < (1e-3 if dash_start else 3e-3):
                continue
            k = -(rx * px + ry * py) / (pl * pl)
            if abs(rx * py - ry * px) / pl < 3e-5 and 0.0 < k <= 1.001:
                ev.setdefault(i, []).append(min(1.0, max(0.0, 1.0 - k)))
    if not ev:
        return
    idx = sorted(ev)
    val = [sorted(ev[i])[len(ev[i]) // 2] for i in idx]

    # Between events f follows the frame clock exactly: one fixed step (0.016666 s) per record and
    # round_timer advancing by the frame's deltaTime give f_n = f_m + ((round_timer_n -
    # round_timer_m) - (n - m) * dt) / dt. Dec 15/17 (logged f): max error 0.003-0.0075 over whole
    # rounds, including the jumps at frame hitches; on Dec 12/13 all events of a file agree within
    # 0.002 (12_r5_LevelRooms: 35 events while f goes 0.135 -> 0.375). Carry f from the nearest
    # event (least clock drift). Linear interpolation cannot follow a hitch or the 0/1 wrap
    # (13_r79_LevelMaze t475: f = 0 at a lunge start 28 records before the next event).
    def _phase(t: dict[str, Any]) -> float | None:
        if "round_timer" not in t or "tick" not in t or t.get("game_state") != "Playing":
            return None
        return (float(t["round_timer"]) - int(t["tick"]) * dt) / dt

    def _cdist(a: float, b: float) -> float:
        return abs((a - b + 0.5) % 1.0 - 0.5)

    anchors = [(i, v, ph) for i, v in zip(idx, val) if (ph := _phase(ticks[i])) is not None]
    c_med = min(((v - ph) % 1.0 for _, v, ph in anchors),
                key=lambda c: sum(_cdist(c, (v - ph) % 1.0) for _, v, ph in anchors)) if anchors else None
    # events whose constant disagrees with the round's are not forgets (bogus residuals)
    anchors = [(i, v, ph) for i, v, ph in anchors if _cdist((v - ph) % 1.0, c_med) < 0.02]
    ja = 0
    j = 0
    for i, t in enumerate(ticks):
        while j + 1 < len(idx) and idx[j + 1] <= i:
            j += 1
        ph = _phase(t)
        if anchors and ph is not None:
            while ja + 1 < len(anchors) and abs(anchors[ja + 1][0] - i) <= abs(anchors[ja][0] - i):
                ja += 1
            va = anchors[ja][1]
            f = (va + ph - anchors[ja][2]) % 1.0
            # The carried value is good to about 0.005: within that of the 0/1 wrap take the side
            # the event itself is on (a frame-locked round sits at the wrap for long stretches).
            if f > 0.99 and va < 0.5:
                f = 0.0
            elif f < 0.01 and va > 0.5:
                f = 1.0
            t["interp_factor_est"] = f
            continue
        if i <= idx[0]:
            f = val[0]
        elif i >= idx[-1]:
            f = val[-1]
        else:
            i0, i1, f0, f1 = idx[j], idx[j + 1], val[j], val[j + 1]
            d = (f1 - f0 + 0.5) % 1.0 - 0.5  # shortest way round: f wraps at 1
            f = (f0 + d * (i - i0) / (i1 - i0)) % 1.0
        t["interp_factor_est"] = f


def interp_of(t: dict[str, Any]) -> float | None:
    """Logged interp_factor, or the estimate from estimate_interp_factors for older recordings."""
    v = t.get("interp_factor", t.get("interp_factor_est"))
    return None if v is None else float(v)


def estimate_keeper_time(ticks: list[dict[str, Any]]) -> None:
    """Recordings without Time.time (before Dec 15): pick the f32 binade of TimeKeeper.timeCounter.
    MovingObstacle leaves PreMoving when timeCounter - toggleTimestamp >= 0.2 s (12 frames), and
    timeCounter += deltaTime rounds every frame to the counter's f32 grid: below 1024 s and above
    2048 s a frame rounds down (13 frames, 12 records in PreMoving), in [1024, 2048) it rounds up
    (12 frames, 11 records). The Dec 13 session shows exactly that: 11-record pre-moves in every
    file from 00:39:49 to 00:56:19, 12 before and after. Choose the base that reproduces this file's
    own Static -> PreMoving -> Moving durations (per-file choice + round_timer dts: 136 of 136 on
    Dec 13, 77 of 77 on Dec 15/17) and write it as "keeper_time_est" on every tick."""
    if not ticks or any("time" in t for t in ticks[:3]):
        return
    T = [t for t in ticks if t.get("moving_obstacles")]
    if not T:
        return
    f32 = np.float32
    dts = [0.016666] + [float(T[k].get("round_timer", 0.0)) - float(T[k - 1].get("round_timer", 0.0)) for k in range(1, len(T))]
    dts = [d if 0.0 <= d < 0.05 else 0.016666 for d in dts]
    st = [t["moving_obstacles"][0].get("state") for t in T]
    togg: list[tuple[int, int]] = []
    for i in range(1, len(T)):
        if st[i] == "PreMoving" and st[i - 1] == "Static":
            j = i
            while j < len(T) and st[j] == "PreMoving":
                j += 1
            if j < len(T) and st[j] == "Moving" and all(T[k]["tick"] == T[k - 1]["tick"] + 1 for k in range(i, j + 1)):
                togg.append((i, j - i))

    def pred(i: int, base: float) -> int:
        k = f32(base)
        ts = k  # toggleTimestamp: the counter before the toggle tick's Update is added
        for n in range(0, 24):
            if i + n >= len(T):
                break
            k = f32(k + f32(dts[i + n]))
            if f32(k - ts) >= f32(0.2):
                return n
        return -1

    best, score = 600.0, -1
    for base in (600.0, 1500.0, 3000.0):
        sc = sum(pred(i, base) == n for i, n in togg)
        if sc > score:
            best, score = base, sc
    for t in ticks:
        t["keeper_time_est"] = best


def no_sim_books(sim: SimCore) -> SimCore:
    """Window replays load each player's powerups from the recording; the sim must not add books of
    its own (its spawner follows the game's rule and would put one near the players right away)."""
    sim.set_powerup_state_json(json.dumps({"persist": False, "available": []}))
    return sim


def recording_context(ticks: list[dict[str, Any]], arena_dict: dict[str, Any]) -> RecordingContext:
    # Game timers that are counted in Update (frame time) or count UP don't map onto
    # sim_core's count-down timers; derive the remaining time by look-ahead instead.
    stun_left = remaining_flag_time(ticks, "is_stunned")
    lunge_left = remaining_flag_time(ticks, "is_lunging")
    invuln_left = remaining_flag_time(ticks, "is_invulnerable")
    # Disc deflect start tick (first tick of a just_deflected run) and who deflected it:
    # armed slashers within 5 wu then. The game keeps the disc in their
    # Actor.deflectedColliders for 10 physics frames, blocking a second parry.
    defl_start: dict[tuple[int, int], tuple[int, list[int]]] = {}
    for ti_ in range(len(ticks)):
        for d in ticks[ti_].get("discs", []):
            if not d.get("just_deflected"):
                continue
            prev = defl_start.get((ti_ - 1, int(d["id"])))
            if prev is not None:
                defl_start[(ti_, int(d["id"]))] = prev
                continue
            who = sorted({
                q["slot"] for t_ in ticks[max(ti_ - 1, 0) : ti_ + 1] for q in t_["players"]
                if q.get("is_attacking") and float(q.get("melee_timer", 0)) > 0
                and math.dist(q["pos"], d["pos"]) < 5.0
            })
            defl_start[(ti_, int(d["id"]))] = (ti_, who)
    # Disc wasJustDeflectedTimer (Projectile.Update): from the record where the flag is seen to go off when the
    # disc is still there, else 0.15 s minus the frame times since the deflection.
    defl_left: dict[tuple[int, int], float] = {}
    upd_ = [float(tk.get("update_dt_sum", 1.0 / 60.0)) for tk in ticks]
    on_ = [{int(d["id"]): bool(d.get("just_deflected")) for d in tk.get("discs", [])} for tk in ticks]
    for (ti_, did), (t0, _) in defl_start.items():
        end = ti_ + 1
        while end < len(ticks) and on_[end].get(did):
            end += 1
        if end < len(ticks) and did in on_[end]:
            defl_left[(ti_, did)] = sum(upd_[ti_ + 1 : end]) - 0.5 / 60.0 if end > ti_ + 1 else 0.0
            continue
        # A parry comes from a trigger callback, ahead of that frame's Update; a disc clash from Disc.FixedUpdate, after it.
        clash = any(t.get("ph") == "D" and t.get("bt") == "Disc" and t.get("a") == did for t in ticks[t0].get("triggers") or [])
        first = t0 + 1 if clash or not defl_start[(ti_, did)][1] else t0
        defl_left[(ti_, did)] = max(0.15 - sum(upd_[first : ti_ + 1]), 0.0)

    # Dash start (pos, pre-dash velocity) for each dashing tick: the game decides
    # stopDashOnHazards from these in Dash().
    by_tick = [_players_by_slot(tk.get("players", [])) for tk in ticks]
    dash_from: list[list[tuple[float, float, float, float] | None]] = [[None] * 6 for _ in ticks]
    for i in range(6):
        cur = None
        for t in range(1, len(ticks)):
            p0 = by_tick[t - 1].get(i)
            p1 = by_tick[t].get(i)
            if p0 is None or p1 is None:
                cur = None
                continue
            if p1.get("is_dashing") and not p0.get("is_dashing"):
                x0, y0 = unity_pos_to_arena_pd(float(p0["pos"][0]), float(p0["pos"][1]), arena_dict, wu_per_pd=D)
                vx0, vy0 = unity_vec_to_arena(float(p0["vel"][0]), float(p0["vel"][1]), arena_dict, scale=1.0 / D)
                cur = (x0, y0, vx0, vy0)
            if p1.get("is_dashing") or not p1.get("can_walk", True):
                dash_from[t][i] = cur
            else:
                cur = None

    disarmed = [False] * 6  # replays Player.IsDisarmed (older recordings don't log it)
    disarmed_by_tick: list[list[bool]] = []
    # Track thrown discs: DropDisc (Player.cs:1760-1767) calls Init(isDropped) before HasDiscs--,
    # so only a thrown disc transitioning to Free sets IsDisarmed = true (Disc.cs:1117).
    dis_thrown_ids: set[int] = set()
    dis_prev_ids: set[int] = set()
    for a in ticks:
        plist = a.get("players", [])
        p_by_slot = _players_by_slot(plist)
        pid_to_slot = _pid_to_slot_map(plist)
        cur_dids = {int(d["id"]) for d in a.get("discs", [])}
        for did in dis_prev_ids - cur_dids:
            dis_thrown_ids.discard(did)
        for slot, p in p_by_slot.items():
            if not (0 <= slot < 6):
                continue
            if "is_disarmed" in p:
                disarmed[slot] = bool(p["is_disarmed"])
            elif int(p.get("has_discs", 0)) > 0 or bool(p.get("is_spawning", False)):
                disarmed[slot] = False
        for d in a.get("discs", []):
            did = int(d["id"])
            mv = d.get("movement")
            if d.get("spawn_source") == "Init_Dropped":
                dis_thrown_ids.discard(did)
            elif mv in ("Throwing", "Returning"):
                dis_thrown_ids.add(did)
            elif mv == "Dropped":
                dis_thrown_ids.discard(did)
            owner_slot = pid_to_slot.get(int(d.get("owner_id", -1)), -1)
            if owner_slot in p_by_slot and 0 <= owner_slot < 6:
                op = p_by_slot[owner_slot]
                if mv == "Free" and did in dis_thrown_ids and int(op.get("has_discs", 0)) == 0 and "is_disarmed" not in op:
                    disarmed[owner_slot] = True
        dis_prev_ids = cur_dids
        disarmed_by_tick.append(list(disarmed))

    push_state, push_fit = infer_push_state(ticks, disarmed_by_tick)
    # Actor.justBecomeVulernable: set true when TemporaryInvulnerability ends and stays latched
    # until consumed by OnDamageColliderStay (Actor.cs:1772-1776, Player.cs:3167).
    just_vuln: list[list[bool]] = [[False] * 6 for _ in ticks]
    jv = [False] * 6
    # The latch is consumed by ANY collider that stays in the DamageCollider for a second physics
    # step (OnDamageColliderStay is not tag-filtered): an armed MeleeCollider, a DisarmCollider, or a
    # Throwing/Returning/Free disc, the player's own throw included. With `triggers` logged, a stay
    # re-fire is a `dmg` pair repeated on consecutive records; a Melee/Disarm repeat with no known
    # latch means it was set before the recording started (17_r7_LevelMaze t370/371).
    has_trig_ = any("triggers" in tk_ for tk_ in ticks[:3])
    jv_known = [False] * 6
    life0 = [0] * 6
    # Only a TemporaryInvulnerability coroutine sets the latch (Actor.cs:2787-2798, Player.cs:3136-3168:
    # shield break 0.85 s, respawn 1.5 s). The round-start SpawnIn() clears IsInvulnerable directly
    # (Player.cs:1019-1022), so an invulnerability that was already on at the first record of a life
    # leaves no latch (r11_LevelRooms t167, 15_r4_LevelMaze t259, 15_r6_LevelMaze t392: single disarm).
    inv_spawn = [False] * 6
    pid_slot_ = _pid_to_slot_map(ticks[0].get("players", [])) if ticks else {}

    def _dmg_pairs(tk_: dict[str, Any], slot_: int) -> set:
        return {(e_.get("bt"), e_.get("b")) for e_ in (tk_.get("triggers") or [])
                if e_.get("k") == "dmg" and int(e_.get("a", -1)) == slot_}

    for ti_ in range(len(ticks)):
        cur_p = by_tick[ti_]
        prev_p = by_tick[ti_ - 1] if ti_ > 0 else {}
        for i_ in range(6):
            p_ = cur_p.get(i_)
            pp_ = prev_p.get(i_)
            if p_ is None or p_.get("state") != "Alive":
                jv[i_] = False
                jv_known[i_] = False
                life0[i_] = ti_ + 1
                continue
            if p_.get("is_invulnerable") and (pp_ is None or pp_.get("state") != "Alive" or ti_ == life0[i_]
                                               or (p_.get("is_spawning") and not pp_.get("is_invulnerable"))):
                inv_spawn[i_] = True
            if pp_ is not None and pp_.get("is_invulnerable") and not p_.get("is_invulnerable"):
                if not inv_spawn[i_]:
                    jv[i_] = True
                    jv_known[i_] = True
                inv_spawn[i_] = False
            if has_trig_ and ti_ > 0:
                rep_ = _dmg_pairs(ticks[ti_], i_) & _dmg_pairs(ticks[ti_ - 1], i_)
                if rep_:
                    if not jv[i_] and not jv_known[i_] and any(bt_ in ("DisarmCollider", "MeleeCollider") for bt_, _ in rep_):
                        for tk_ in range(life0[i_], ti_):
                            just_vuln[tk_][i_] = True
                    jv[i_] = False
                    jv_known[i_] = True
            if not has_trig_ and ti_ > 0 and pp_ is not None and not jv[i_] and not jv_known[i_] \
                    and p_.get("is_stunned") and pp_.get("is_stunned") \
                    and abs(float(p_.get("push_duration", 0.0)) - 0.5) < 1e-3 \
                    and abs(float(pp_.get("push_duration", 0.0)) - 0.5) < 1e-3 \
                    and float(pp_.get("push_timer", 0.0)) > 0.45 \
                    and float(p_.get("push_timer", 0.0)) >= float(pp_.get("push_timer", 0.0)) - 1e-4 \
                    and math.hypot(float(p_["push_dir"][0]) - float(pp_["push_dir"][0]),
                                   float(p_["push_dir"][1]) - float(pp_["push_dir"][1])) > 1e-3:
                # No trigger log: the stay re-fire of a DisarmCollider shows as GetDisarmed's 0.5 s
                # pushback restarted on the very next record from a new direction, so the latch was
                # set before the recording started (13_r51_LevelMaze(003507) t165/166).
                for tk_ in range(life0[i_], ti_):
                    just_vuln[tk_][i_] = True
                jv_known[i_] = True
            just_vuln[ti_][i_] = jv[i_]
            # Consume on any unshielded stay tick inside an active melee collider (matches OnDamageColliderStay)
            if jv[i_] and not p_.get("is_shielded") and ti_ > 0:
                px_, py_ = float(p_["pos"][0]), float(p_["pos"][1])
                ppx_, ppy_ = (float(pp_["pos"][0]), float(pp_["pos"][1])) if pp_ else (px_, py_)
                for j_, att_ in cur_p.items():
                    if j_ == i_ or att_.get("state") != "Alive" or not att_.get("is_attacking") \
                            or float(att_.get("melee_timer", 0.0)) <= 0.0 or att_.get("is_disarming"):
                        continue
                    patt_ = prev_p.get(j_)
                    if patt_ and patt_.get("state") == "Alive" and patt_.get("is_attacking") \
                            and float(patt_.get("melee_timer", 0.0)) > 0.0 and not patt_.get("is_disarming"):
                        if _melee_gap(att_, (px_, py_)) <= 1.0075 and _melee_gap(patt_, (ppx_, ppy_)) <= 1.0075:
                            jv[i_] = False
                            jv_known[i_] = True
                            break
            if jv[i_] and not has_trig_ and not p_.get("is_shielded") and ti_ > 0 and pp_ is not None:
                # Disc stay: within DamageCollider + disc trigger reach (0.9975 + 0.7125) on this record
                # and the previous one (enter on step ti-1, stay on step ti).
                r_ = float(p_.get("damage_r", 0.9975)) + 0.7125
                prev_d_ = {int(d_["id"]): d_ for d_ in ticks[ti_ - 1].get("discs", [])}
                for d_ in ticks[ti_].get("discs", []):
                    d0_ = prev_d_.get(int(d_["id"]))
                    if d0_ is None or d_.get("movement") not in ("Throwing", "Returning", "Free") \
                            or d0_.get("movement") not in ("Throwing", "Returning", "Free"):
                        continue
                    if math.hypot(float(d_["pos"][0]) - float(p_["pos"][0]), float(d_["pos"][1]) - float(p_["pos"][1])) <= r_ \
                            and math.hypot(float(d0_["pos"][0]) - float(pp_["pos"][0]), float(d0_["pos"][1]) - float(pp_["pos"][1])) <= r_:
                        jv[i_] = False
                        jv_known[i_] = True
                        break
                # Disarm stay: a GetDisarmed pushback (duration 0.5) started on this record while the
                # disarming attacker's collider is still live: the stay on step ti consumes the latch.
                if jv[i_] and abs(float(p_.get("push_duration", 0.0)) - 0.5) < 1e-4 \
                        and float(p_.get("push_timer", 0.0)) > float(pp_.get("push_timer", 0.0)) + 1e-6 \
                        and any(j_ != i_ and q_.get("state") == "Alive" and q_.get("is_disarming")
                                and float(q_.get("melee_timer", 0.0)) > 0.0 for j_, q_ in cur_p.items()):
                    jv[i_] = False
                    jv_known[i_] = True
    # Actor.deflectedColliders for MeleeCollider clashes (Actor.cs:1895-1950): when an armed
    # attacker clashes with another armed attacker's MeleeCollider, it is stunned (0.4s pushback,
    # meleeTimer = 0) and ignores that attacker's MeleeCollider for 10 physics frames.
    player_defl: list[list[list[tuple[int, int]]]] = [[[] for _ in range(6)] for _ in ticks]
    last_clash_tick: dict[tuple[int, int], int] = {}
    for ti_ in range(len(ticks)):
        cur_p = by_tick[ti_]
        if ti_ > 0:
            prev_p = by_tick[ti_ - 1]
            prev_t = ticks[ti_ - 1]
            cur_t = ticks[ti_]
            for i_, p_ in cur_p.items():
                pp_ = prev_p.get(i_)
                if not (0 <= i_ < 6) or pp_ is None or p_.get("state") != "Alive":
                    continue
                if (
                    pp_.get("is_attacking")
                    and float(pp_.get("melee_timer", 0.0)) > 0.0
                    and not pp_.get("is_disarming")
                    and p_.get("is_stunned")
                    and not pp_.get("is_stunned")
                    and float(p_.get("push_timer", 0.0)) > 0.35
                    and float(p_.get("melee_timer", 0.0)) == 0.0
                ):
                    for j_, q_ in prev_p.items():
                        if j_ == i_ or not (0 <= j_ < 6) or q_.get("state") != "Alive":
                            continue
                        if (
                            q_.get("is_attacking")
                            and float(q_.get("melee_timer", 0.0)) > 0.0
                            and not q_.get("is_disarming")
                            and math.dist(pp_["pos"], q_["pos"]) < 6.5
                        ):
                            last_clash_tick[(i_, j_)] = ti_
            # Projectile.cs:608-611 & Actor.cs:1635-1640: when an armed slasher j_ deflects an
            # opponent's non-Dropped disc owned by ow_ and the disc is closer to ow_ than j_'s
            # MeleeCollider transform (3D magnitude, disc z=-0.75 vs mc z=0), ow_ immediately
            # adds j_.meleeCollider to deflectedColliders for 10 physics frames.
            pid_to_slot_prev = _pid_to_slot_map(prev_t.get("players", []))
            prev_d_by_id = {int(d_["id"]): d_ for d_ in prev_t.get("discs", [])}
            for dc_ in cur_t.get("discs", []):
                if not dc_.get("just_deflected"):
                    continue
                dp_ = prev_d_by_id.get(int(dc_["id"]))
                if dp_ is None or dp_.get("just_deflected") or dp_.get("movement") == "Dropped":
                    continue
                ow_ = pid_to_slot_prev.get(int(dp_.get("owner_id", -1)), -1)
                po_ = prev_p.get(ow_)
                if not (0 <= ow_ < 6) or po_ is None or po_.get("state") != "Alive":
                    continue
                dx_, dy_ = float(dp_["pos"][0]), float(dp_["pos"][1])
                ox_, oy_ = float(po_["pos"][0]), float(po_["pos"][1])
                d_disc_sq = (dx_ - ox_) ** 2 + (dy_ - oy_) ** 2 + 0.75 ** 2
                for j_, q_ in prev_p.items():
                    if j_ == ow_ or not (0 <= j_ < 6) or q_.get("state") != "Alive":
                        continue
                    if not (q_.get("is_attacking") and float(q_.get("melee_timer", 0.0)) > 0.0 and not q_.get("is_disarming")):
                        continue
                    if _melee_gap(q_, (dx_, dy_)) <= 0.7225:
                        up_ = q_.get("up", [0.0, 1.0])
                        mcx_ = float(q_["pos"][0]) + float(up_[0]) * (0.24 * 1.33)
                        mcy_ = float(q_["pos"][1]) + float(up_[1]) * (0.24 * 1.33)
                        d_mc_sq = (mcx_ - ox_) ** 2 + (mcy_ - oy_) ** 2
                        if d_disc_sq < d_mc_sq:
                            last_clash_tick[(ow_, j_)] = ti_
        for (i_, j_), start_ti in list(last_clash_tick.items()):
            frames = 10 - (ti_ - start_ti)
            if 0 < frames <= 10:
                player_defl[ti_][i_].append((j_, frames))
            elif frames <= 0:
                del last_clash_tick[(i_, j_)]
    return RecordingContext(stun_left, lunge_left, invuln_left, defl_start, defl_left, by_tick, dash_from,
                            disarmed_by_tick, push_state, push_fit, just_vuln, player_defl)


_MELEE_VERTS = [(-1.0281132, 0.65424764), (-0.5614553, 1.0644764), (0.02671758, 1.204608), (0.6079602, 1.0797237),
                (1.0266707, 0.70296764), (1.1867019, 0.19184022), (1.1008831, -0.08461853), (-1.1031315, -0.0864089),
                (-1.1599835, 0.15738079)]


def apply_recorded_callback_order(
    sim: Any,
    b: dict[str, Any],
    rec_id_to_sim_id: dict[int, int] | None = None,
    arena_dict: dict[str, Any] | None = None,
) -> None:
    """When a recording logs Box2D trigger callback order (`triggers`) and/or `disc_fixed_order`,
    replay that exact execution order in the upcoming `sim.step()` (no-op on older recordings)."""
    trigs = b.get("triggers")
    dfo = b.get("disc_fixed_order")
    if trigs is None and dfo is None:
        return

    player_order: list[int] | None = None
    parry_before_slash_mask = 0
    slash_before_parry_mask = 0
    switch_after_clash_mask = 0
    parry_before_dmg_mask = 0
    catch_before_parry_mask = 0
    catch_before_death_mask = 0
    charge_before_parry_mask = 0
    if trigs:
        f_trigs = [t for t in trigs if t.get("ph") == "F"]
        kinds = {("melee", "ShieldCollider"): 0, ("melee", "Disc"): 1, ("melee", "MeleeCollider"): 2, ("shield", "MeleeCollider"): 3,
                 ("melee", "InteractiveObstacle"): 4}
        contacts = [(kinds[key], int(t["a"]), 255 if key[1] in ("Disc", "InteractiveObstacle") else int(t["b"])) for t in f_trigs
                    if (key := (t.get("k"), t.get("bt"))) in kinds and 0 <= int(t.get("a", -1)) < 6]
        # A parried disc's collider comes back after 0.02 s of wall-clock time (Projectile.cs:700), i.e.
        # on the 2nd or 3rd physics step after the parry depending on the PC, not on the game state.
        for t in f_trigs:
            did = t.get("b") if t.get("bt") == "Disc" else t.get("a") if t.get("k") == "proj" else None
            sid = (rec_id_to_sim_id or {}).get(int(did)) if did is not None else None
            if sid is not None and t.get("bt") != "MeleeCollider" and t.get("k") != "melee":
                sim.debug_disc_collider_back(sid)
        if len(contacts) > 1 and hasattr(sim, "debug_set_contact_order"):
            sim.debug_set_contact_order([c for c in contacts if 0 <= c[2] < 256])
        if arena_dict is not None and hasattr(sim, "debug_set_prop_hint"):
            for q in b.get("players", []):
                s_ = int(q["slot"])
                if q.get("push_dir") and any(c[0] == 4 and c[1] == s_ for c in contacts):
                    sim.debug_set_prop_hint(s_, *unity_vec_to_arena(float(q["push_dir"][0]), float(q["push_dir"][1]), arena_dict, scale=1.0))
        # The sword on an invulnerable player's DamageCollider ends the lunge without the speed cut (Actor.cs:1843), so a
        # switch touched after it bounces the player at full speed (r69_LevelMaze t939).
        # Player.FlipSwitch adds its bounce to the current velocity and the clash / shield recoil
        # zeroes it (Actor.cs:1908), so their order decides whether the bounce survives. A disc
        # parry likewise overwrites the velocity (Actor.cs:1892): FlipSwitch after it adds
        # Reflect(1.5 v) to the parry bounce (13_r37_LevelMaze t103, 13_r10_LevelMaze(001832) t186).
        # A player whose shield was hit this step only became invulnerable by it (r68_LevelMaze t1969).
        vulnerable = {int(p.get("slot", -1)) for p in b.get("players", []) if not p.get("is_invulnerable")}
        vulnerable |= {int(t.get("a", -1)) for t in f_trigs if t.get("k") == "shield"}
        for att in range(6):
            mine = [(idx, t.get("bt")) for idx, t in enumerate(f_trigs)
                    if t.get("k") == "melee" and int(t.get("a", -1)) == att]
            first_sw = next((idx for idx, bt in mine if bt == "Switch"), None)
            first_clash = next((idx for idx, bt in mine if bt in ("MeleeCollider", "ShieldCollider", "Disc")
                                or bt == "DamageCollider" and int(f_trigs[idx].get("b", -1)) not in vulnerable), None)
            if first_sw is not None and first_clash is not None and first_clash < first_sw:
                switch_after_clash_mask |= 1 << att
        seen_att: list[int] = []
        for t in f_trigs:
            if t.get("k") == "dmg" and t.get("bt") in ("MeleeCollider", "DisarmCollider"):
                att = int(t.get("b", -1))
                if 0 <= att < 6 and att not in seen_att:
                    seen_att.append(att)
        if seen_att:
            for s in (5, 4, 3, 2, 1, 0):
                if s not in seen_att:
                    seen_att.append(s)
            player_order = seen_att

        for n, t in enumerate(f_trigs):
            if t.get("k") == "melee" and t.get("bt") == "Disc" and 0 <= int(t.get("a", -1)) < 6 and any(
                    u.get("k") == "proj" and u.get("bt") == "MeleeCollider" and u.get("a") == t.get("b") and u.get("b") == t["a"] for u in f_trigs[:n]):
                charge_before_parry_mask |= 1 << int(t["a"])
            if t.get("k") == "die" and t.get("bt") == "melee" and 0 <= int(t.get("a", -1)) < 6 and any(
                    u.get("k") == "pickup" and u.get("bt") == "Disc" and u.get("a") == t["a"] for u in f_trigs[:n]):
                catch_before_death_mask |= 1 << int(t["a"])
        seq = [(t.get("k"), int(t.get("a", -1)), t.get("b")) for t in f_trigs if t.get("bt") == "Disc"]
        for att in range(6):
            if any(k == "melee" and a == att and ("dmg", att, d) in seq[n:] for n, (k, a, d) in enumerate(seq)):
                parry_before_dmg_mask |= 1 << att
            # The shield's touch makes a disc catchable, and its owner took it before the sword did (r69_LevelWheel t118).
            if any(k == "shield" and a == att and any(("pickup", o, d) in seq[n:m] for o in range(6) if o != att)
                   for m, (k2, a2, d2) in enumerate(seq) if (k2, a2) == ("melee", att)
                   for n, (k, a, d) in enumerate(seq[:m]) if d == d2):
                catch_before_parry_mask |= 1 << att
            first_proj_mc = next(
                (idx for idx, t in enumerate(f_trigs)
                 if t.get("k") == "proj" and t.get("bt") == "MeleeCollider" and int(t.get("b", -1)) == att),
                None,
            )
            first_dmg_disc = next(
                (idx for idx, t in enumerate(f_trigs)
                 if t.get("k") == "dmg" and t.get("bt") == "Disc" and int(t.get("a", -1)) == att),
                None,
            )
            first_dmg_mc = next(
                (idx for idx, t in enumerate(f_trigs)
                 if t.get("k") == "dmg" and t.get("bt") == "MeleeCollider" and int(t.get("b", -1)) == att),
                None,
            )
            if first_dmg_mc is not None:
                if first_proj_mc is not None and first_proj_mc < first_dmg_mc:
                    parry_before_slash_mask |= 1 << att
                elif first_dmg_disc is not None and first_dmg_disc < first_dmg_mc:
                    pass  # the disc reached the slasher first: its owner may already be spared (Actor.cs:1639)
                elif first_proj_mc is not None or first_dmg_disc is not None:
                    slash_before_parry_mask |= 1 << att

    disc_order: list[int] | None = None
    if dfo and rec_id_to_sim_id:
        mapped = [rec_id_to_sim_id[int(did)] for did in dfo if int(did) in rec_id_to_sim_id]
        if len(mapped) >= 2:
            disc_order = mapped

    if (player_order is not None or parry_before_slash_mask or slash_before_parry_mask or disc_order is not None
            or switch_after_clash_mask or parry_before_dmg_mask or catch_before_parry_mask
            or catch_before_death_mask or charge_before_parry_mask):
        sim.debug_set_callback_order(player_order, parry_before_slash_mask, slash_before_parry_mask, disc_order,
                                     switch_after_clash_mask, parry_before_dmg_mask, catch_before_parry_mask, catch_before_death_mask, charge_before_parry_mask)


def pose_switch_mask(sim: Any, ticks: list[dict[str, Any]], ti: int, slot: int, arena_dict: dict[str, Any]) -> int:
    """slash_switch_mask for slot at tick ti from geometry alone (no trigger log needed).

    The sim keeps a bit while the swing's Melee/Disarm polygon overlapped the switch at its last
    evaluation, i.e. at the previous record's pose while the same swing was already live. Dec 17
    cross-check against the logged Switch enters: this never masks a real enter (0 of 290 bits; the
    current record's pose would, 37 of 326). 15_r3_LevelMaze t309-318: an armed swing loaded
    mid-overlap re-fired the FlipSwitch bounce."""
    if ti <= 0:
        return 0
    cur = next((p for p in ticks[ti].get("players", []) if int(p.get("slot", -1)) == slot), None)
    prev = next((p for p in ticks[ti - 1].get("players", []) if int(p.get("slot", -1)) == slot), None)
    if not cur or not prev or cur.get("state") != "Alive" or prev.get("state") != "Alive":
        return 0

    def live(p: dict[str, Any]) -> bool:
        return bool(p.get("is_attacking") or p.get("is_disarming")) and float(p.get("melee_timer", 0.0)) > 0.0

    if not (live(cur) and live(prev)) or float(prev.get("melee_timer", 0.0)) <= float(cur.get("melee_timer", 0.0)) - 1e-4:
        return 0  # not swinging, or a new swing started on this record
    x, y = unity_pos_to_arena_pd(float(prev["pos"][0]), float(prev["pos"][1]), arena_dict, wu_per_pd=D)
    return int(sim.debug_attack_switch_mask(x, y, facing_from_player(prev, arena_dict), bool(prev.get("is_disarming"))))


def estimate_update_dt(pa: dict[str, Any], b: dict[str, Any]) -> float | None:
    """Per-tick Update() dt for recordings without `update_dt_sum` (Dec 12-14): the median one-record
    change of any running Update-clock timer (Time.deltaTime * timeScaler; timeScaler 1 assumed).
    Returns None when no player has such a timer running across both records.

    Thresholds that sit on an exact frame count (lunge lock 0.2 s = 12 frames, aim start 0.1 s,
    out-of-bounds 3.0 s) are decided by float noise in the real dt sum: with the nominal
    0.016666 s the sim lands one tick late (13_r70_LevelMaze t407, 13_r4_LevelMaze t676)."""
    # TimeKeeper's round timer accumulates the same Time.deltaTime in Update: its one-record change
    # is the tick's update_dt_sum (Dec 15/17: identical to the logged sum on every tick checked,
    # and it reproduces all 77 pre-move durations there).
    rt: float | None = None
    if "round_timer" in pa and "round_timer" in b and pa.get("game_state") == "Playing" == b.get("game_state"):
        r0, r1 = float(pa["round_timer"]), float(b["round_timer"])
        # A zero change is real too: a hitch frame runs two FixedUpdates with no Update between them
        # (13_r50_LevelMaze(003456) t116: 0 then 0.028214; switch cooldown and wall pre-move agree).
        if 0.0 <= r1 - r0 < 0.05 and not (_rounded(r0) and _rounded(r1)):
            rt = r1 - r0
    cand: list[float] = []
    prev = {int(p.get("slot", -1)): p for p in pa.get("players", [])}
    for p in b.get("players", []):
        q = prev.get(int(p.get("slot", -1)))
        if q is None or p.get("state") != "Alive" or q.get("state") != "Alive":
            continue
        for key, sgn in _UPDATE_TIMERS:
            v0, v1 = float(q.get(key, 0.0) or 0.0), float(p.get(key, 0.0) or 0.0)
            d = (v1 - v0) * sgn
            # A countdown needs both values clear of its clamp at 0; a count-up (stun) only v0 > 0.
            lo = 0.02 if sgn < 0 else 1e-4
            if v0 > lo and v1 > 0.02 and 0.012 < d < 0.021 and not (_rounded(v0) and _rounded(v1)):
                cand.append(d)
        # A stun started by a physics callback has counted exactly this frame's dt (v1 = 0 + dt).
        s0, s1 = float(q.get("stun_timer", 0.0) or 0.0), float(p.get("stun_timer", 0.0) or 0.0)
        if p.get("is_stunned") and 0.012 < s1 < 0.021 and (s0 > s1 or s0 < 1e-6) and not _rounded(s1):
            cand.append(s1)
        # A timer set in this tick's Update has already taken the frame's dt off its start value
        # (lunge lock / lunge cooldown 0.5 s, melee 0.2 s): the only precise dt for the start tick,
        # and the 12-frame lock sum needs it (13_r64_LevelMaze t516: lock ends on -2.5e-7).
        for key, start in _START_TIMERS:
            v0, v1 = float(q.get(key, 0.0) or 0.0), float(p.get(key, 0.0) or 0.0)
            if v0 <= 1e-6 and 0.012 < start - v1 < 0.021 and not _rounded(v1):
                cand.append(start - v1)
    if not cand:
        return rt
    cand.sort()
    med = cand[len(cand) // 2]
    # A running player timer (below 1 s: f32 step <= 6e-8) holds the frame's dt far more precisely
    # than the round timer (f32 step 1e-6 to 4e-6 at 8-64 s), and a threshold that sits on an exact
    # frame count needs that (lunge lock 12 frames: 13_r25_LevelMaze t242, 13_r36 t710; stun 9
    # frames: 13_r18 t396 sums to 0.150001). Use it when it agrees with the round timer.
    if rt is None or (abs(med - rt) < 8e-6):
        return med
    return rt


def _rounded(v: float) -> bool:
    """True for a timer logged with <= 5 decimals (Dec 12 recorder): its deltas are quantised to
    1e-5 s, too coarse to place a threshold crossing, so such files keep the nominal dt."""
    return abs(v * 1e5 - round(v * 1e5)) < 1e-3


# Timers that Actor.Update steps by Time.deltaTime. dash_cd, push_timer, lunge_timer and dash_timer
# are NOT among them: they step by the fixed 0.016666 s (12 Dec 13 Maze files: dash_cd 90 of 90
# deltas, push_timer 412 of 412, lunge_timer 105 of 105 equal 0.016666 within 1.2e-7, against
# about 9% of the Update timers' deltas).
_START_TIMERS = (("lunge_lock_timer", 0.5), ("lunge_cd", 0.5), ("melee_timer", 0.2))
_UPDATE_TIMERS = (("aim_timer", 1.0), ("attack_cd", -1.0), ("lunge_cd", -1.0), ("lunge_lock_timer", -1.0),
                  ("stun_timer", 1.0), ("melee_timer", -1.0))


def shield_touch_mask(disc: dict[str, Any] | None, players: dict[int, dict[str, Any]]) -> int:
    """Shielded players this disc's trigger touched in the physics step after the given record."""
    if disc is None or disc.get("movement") not in ("Throwing", "Returning", "Free"):
        return 0
    return sum(1 << s for s, p in players.items() if 0 <= s < 6 and p.get("state") == "Alive" and p.get("is_shielded")
               and math.dist(disc["pos"][:2], p["pos"][:2]) <= 1.862 + 0.7125)


def set_step_timing(sim: Any, pa: dict[str, Any], b: dict[str, Any]) -> None:
    """debug_set_step_timing for the step pa -> b: recorded values when present, otherwise the
    estimated interp_factor (estimate_interp_factors) and the estimated Update dt.

    Also tells the sim which recorded invulnerabilities end in this step: the game counts them in
    Time.unscaledDeltaTime, which no recording logs, and the 0.85 s shield-break one is 51 frames to
    within float noise, so the Update dt puts 28% of them one tick off (244 Dec 13-17 breaks)."""
    ends = holds = 0
    pa_by_slot = {int(p["slot"]): p for p in pa.get("players", [])}
    for p in b.get("players", []):
        q = pa_by_slot.get(int(p["slot"]))
        if q is None or q.get("state") != "Alive" or p.get("state") != "Alive" or not q.get("is_invulnerable"):
            continue
        if p.get("is_invulnerable"):
            holds |= 1 << int(p["slot"])
        else:
            ends |= 1 << int(p["slot"])
    if ends or holds:
        sim.debug_set_invuln_sync(ends, holds)
    if "interp_factor" in b:
        sim.debug_set_step_timing(float(b["interp_factor"]), float(b["update_dt_sum"]) if "update_dt_sum" in b else -1.0)
        return
    f = interp_of(b)
    est = estimate_update_dt(pa, b)
    if f is not None or est is not None:
        # A round_timer delta is the real Update dt sum (as good as a logged update_dt_sum), so the
        # sim can use its exact Update-clock paths (stun cooldown); a timer-median guess cannot.
        exact = est is not None and "round_timer" in pa and "round_timer" in b \
            and pa.get("game_state") == "Playing" == b.get("game_state") \
            and abs(float(est) - (float(b["round_timer"]) - float(pa["round_timer"]))) < 8e-6
        sim.debug_set_step_timing(1.0 if f is None else f, -1.0 if est is None else float(est), est is not None and not exact)


def _melee_gap(att: dict[str, Any], c: tuple[float, float]) -> float:
    """Signed distance (wu) from point c to the attacker's MeleeCollider polygon (negative inside)."""
    a = math.radians(float(att["rot_z"]))
    fx, fy = -math.sin(a), math.cos(a)
    rx, ry = fy, -fx
    sx, sy, yo = 1.5 * 1.33, 1.9 * 1.33, 0.24 * 1.33
    px, py = float(att["pos"][0]), float(att["pos"][1])
    vs = [(px + x * sx * rx + (yo + y * sy) * fx, py + x * sx * ry + (yo + y * sy) * fy) for x, y in _MELEE_VERTS]
    best, inside = 1e9, False
    for k in range(len(vs)):
        (ax_, ay_), (bx_, by_) = vs[k], vs[k - 1]
        dx, dy = bx_ - ax_, by_ - ay_
        t = max(0.0, min(1.0, ((c[0] - ax_) * dx + (c[1] - ay_) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(c[0] - ax_ - t * dx, c[1] - ay_ - t * dy))
        if (ay_ > c[1]) != (by_ > c[1]) and c[0] < dx * (c[1] - ay_) / (dy or 1e-12) + ax_:
            inside = not inside
    return -best if inside else best


def slash_touch_mask(prev_by_slot: dict[int, dict[str, Any]], i: int) -> int:
    """Bit per slot whose DamageCollider (0.9975 wu) was inside slot i's swinging MeleeCollider on the
    previous recorded tick (sim Player.slash_touch_mask: OnTriggerEnter2D is enter-only)."""
    att = prev_by_slot.get(i)
    if not att or att.get("state") != "Alive" or not att.get("is_attacking") or float(att.get("melee_timer", 0.0)) <= 0.0 \
            or att.get("is_disarming"):
        return 0
    m = 0
    for j, v in prev_by_slot.items():
        if j != i and 0 <= j < 6 and v.get("state") == "Alive" and _melee_gap(att, (float(v["pos"][0]), float(v["pos"][1]))) <= 1.0075:
            m |= 1 << j
    return m


def load_player(sim: SimCore, ctx: RecordingContext, ticks: list[dict[str, Any]], ti: int, i: int,
                arena_dict: dict[str, Any]) -> None:
    """Load slot i's real state at tick ti (alive, with tick ti+1 present) into the sim."""
    stun_left, lunge_left, invuln_left = ctx.stun_left, ctx.lunge_left, ctx.invuln_left
    dash_from, disarmed_by_tick, push_state = ctx.dash_from, ctx.disarmed_by_tick, ctx.push_state
    pa_by_slot = ctx.by_tick[ti]
    pa = pa_by_slot[i]
    pb = ctx.by_tick[ti + 1][i]
    ax, ay = unity_pos_to_arena_pd(float(pa["pos"][0]), float(pa["pos"][1]), arena_dict, wu_per_pd=D)
    avx, avy = unity_vec_to_arena(float(pa["vel"][0]), float(pa["vel"][1]), arena_dict, scale=1.0 / D)
    vs_raw = pa.get("vel_stored", pa["vel"])
    avsx, avsy = unity_vec_to_arena(float(vs_raw[0]), float(vs_raw[1]), arena_dict, scale=1.0 / D)
    ddx, ddy = unity_vec_to_arena(float(pa["dash_dir"][0]), float(pa["dash_dir"][1]), arena_dict, scale=1.0)
    ldx, ldy = unity_vec_to_arena(float(pa["lunge_dir"][0]), float(pa["lunge_dir"][1]), arena_dict, scale=1.0)

    sim.debug_set_player_kinematics(
        i,
        ax,
        ay,
        avx,
        avy,
        facing_from_player(pa, arena_dict),
        int(pa.get("has_discs", 0)),
        True,
        disarmed_by_tick[ti][i],
    )
    has_discs = int(pa.get("has_discs", 0))
    atk_left = int(pa.get("attacks_left", has_discs))
    dis_left = int(pa.get("disarms_left", 1 if has_discs == 0 else 0))
    dash_locked = (not pa.get("can_walk", True) and float(pa.get("dash_cd", 0.0)) > 0.0
                   and not pa.get("is_lunging", False))
    fields: dict[str, Any] = {
        "dashing": bool(pa.get("is_dashing", False)),
        "dash_timer": float(pa.get("dash_timer", 0.2)),
        "dash_total_duration": 0.2,  # Actor.dashDuration
        "dash_force": 660.0 / D,  # Actor.dashSpeed
        "dash_dir_x": ddx,
        "dash_dir_y": ddy,
        "dash_cd": float(pa.get("dash_cd", 0.0)),
        # canWalk/canRotate are toggled in Update (between physics ticks): if Update unlocked
        # them (pa=False -> pb=True), seed True; if an action on tick b locked them (pa=True ->
        # pb=False), keep True so tick b's own Attack()/Dash() sets False rather than stranding
        # can_walk=False when pa.is_lunging is False.
        # A dash-cooldown lock is lifted by CooldownDash in FixedUpdate, after this tick's walk
        # (Actor.cs:2202-2223): keep the recorded False (r2_LevelMaze t408: pb=True, no walk).
        "can_walk": bool(pa.get("can_walk", True) or (pb.get("can_walk", True) and not dash_locked)),
        "can_rotate": bool(pa.get("can_rotate", True) or (pb.get("can_rotate", True) and not dash_locked)),
        **stun_fields(pa, stun_left[ti][i]),
        "retrieve_charge": float(pa.get("retrieve_charge", 0.0)),
        "prev_throw_hold": bool(pa.get("inp", {}).get("th", 0)),
        "lunge_timer": float(pa.get("lunge_timer", 0.0)),
        "lunge_dir_x": ldx,
        "lunge_dir_y": ldy,
        # Actor.CooldownAttack (Actor.cs:2438-2452) checks `if (lungeCooldownTimer > 0f)`
        # before decrementing and returns early, so `canWalk = true` / `isLunging = false`
        # happens on the NEXT tick after the timer crosses <= 0 (1 tick after `run - 1`
        # decrements). Subtract DT so `run` remaining `is_lunging` ticks clear on tick `ti+run`.
        "is_lunging": bool(pa.get("is_lunging", False)),
        "lunge_lock_timer": max(lunge_left[ti][i] - DT, 0.0),
        # Attack() needs attacksLeft>0 (armed) or disarmsLeft>0 (unarmed); both are re-armed by
        # the first Update that finds the cooldown <= 0, i.e. on the next tick, and the sim's
        # pre-Update gate makes them usable the tick after that (as PlayerInput.Update sees them).
        "slash_cd": max(float(pa.get("attack_cd", 0.0)), 0.0),
        "invuln_timer": invuln_left[ti][i],
        # Actor.IsAttacking directly controls meleeCollider.enabled (Actor.cs:534):
        # both after a parry (Actor.cs:1861 sets meleeTimer=0f without clearing IsAttacking)
        # and on the final swing tick when CooldownAttack decrements meleeTimer <= 0 in its
        # else-branch (Actor.cs:2429-2437), the collider remains enabled for this physics step.
        "slashing": bool(pa.get("is_attacking")),
        "is_disarming": bool(pa.get("is_disarming", False)),
        "shield": bool(pa.get("is_shielded", False)),
        "attacks_left": atk_left,
        "disarms_left": dis_left,
        "slash_phase_timer": max(0.0, 0.2 - float(pa.get("melee_timer", 0.0))),
        "slash_total_duration": 0.5,
        "slash_touch_mask": slash_touch_mask(ctx.by_tick[ti - 1], i) if ti > 0 else 0,
        # justBecomeVulernable: latched bool from TemporaryInvulnerability end until OnDamageColliderStay
        "just_vulnerable": int(ctx.just_vuln[ti][i]),
        "slash_hit_players_mask": sum(
            1 << s_j
            for s_j, q in pa_by_slot.items()
            if 0 <= s_j < 6 and (float(q.get("push_timer", 0.0)) > 0.0 or q.get("state") != "Alive")
        ) if (pa.get("is_disarming") and float(pa.get("melee_timer", 0.0)) <= 0.175) else 0,  # disarm hits each target once per swing; first tick cannot have hit yet
        "vs_x": avsx,
        "vs_y": avsy,
        "slide_factor": float(pa.get("slide_factor", 1.0)),
        **push_fields(push_state.get((ti, i)), float(pa.get("push_timer", 0.0)), arena_dict),
    }
    if dash_from[ti][i] is not None:
        fields["dash_hazard_from"] = dash_from[ti][i]
    if ctx.player_defl[ti][i]:
        fields["deflected_player_frames"] = ctx.player_defl[ti][i]
    if "can_dash" in pa:
        fields["can_dash"] = bool(pa["can_dash"])
    if "drag" in pa:
        fields["drag"] = float(pa["drag"])
    if "aim_move_lag" in pa:
        fields["aim_move_lag"] = float(pa["aim_move_lag"])
    if "is_aiming" in pa:
        fields["is_aiming"] = bool(pa["is_aiming"])
        fields["charging"] = bool(pa["is_aiming"])
    if "aim_timer" in pa:
        fields["charge_timer"] = float(pa["aim_timer"])
    inp = pa.get("inp", {})
    fields["fixed_move"] = unity_vec_to_arena(float(inp.get("mx", 0.0)), float(inp.get("my", 0.0)), arena_dict, scale=1.0)
    if "last_input_move" in pa:
        lmx, lmy = unity_vec_to_arena(
            float(pa["last_input_move"][0]), float(pa["last_input_move"][1]), arena_dict, scale=1.0
        )
        fields["last_input_move_x"] = lmx
        fields["last_input_move_y"] = lmy
    if ti > 0:
        pp = ctx.by_tick[ti - 1].get(i)
        if pp is not None and pp.get("state") == "Alive":
            px0, py0 = unity_pos_to_arena_pd(float(pp["pos"][0]), float(pp["pos"][1]), arena_dict, wu_per_pd=D)
            fields["prev_x"] = px0
            fields["prev_y"] = py0
            fields["prev_facing"] = facing_from_player(pp, arena_dict)
            # A snap on the loaded tick itself (RotateSnapTo -> ForgetPreviousTransforms) restarts
            # the render interpolation from the post-snap pose: prev = pos - vel*dt, facing = snap.
            from trace_parity import snap_aim_dir  # noqa: PLC0415 (circular)
            pz = ctx.by_tick[ti - 2].get(i) if ti > 1 else None
            sd = snap_aim_dir(pp, pa, pz, interp_of(ticks[ti]))
            if sd is not None:
                fields["prev_x"], fields["prev_y"] = unity_pos_to_arena_pd(
                    float(pa["pos"][0]) - float(pa["vel"][0]) * 0.016666,
                    float(pa["pos"][1]) - float(pa["vel"][1]) * 0.016666, arena_dict, wu_per_pd=D)
                sx, sy = unity_vec_to_arena(sd[0], sd[1], arena_dict, scale=1.0)
                fields["prev_facing"] = math.atan2(sy, sx)
            if "_carried" in pa:
                # Where the moving floor had taken the player before their own move: the render interpolation
                # only covers the own move (r2_LevelDrift t314 started 0.02 wu behind without this).
                cx, cy = pa["_carried"][:2]
                own = fields["prev_x"], fields["prev_y"]
                carried = unity_pos_to_arena_pd(float(cx), float(cy), arena_dict, wu_per_pd=D)
                if sd is not None:
                    fields["prev_x"] += px0 - carried[0]
                    fields["prev_y"] += py0 - carried[1]
                fields["prev_ride"] = carried if sd is None else own
    if "is_out_of_bounds" in pa:
        if pa["is_out_of_bounds"]:
            oob_dur = float(pa.get("oob_duration", 3.0))
            oob_rem = float(pa.get("oob_timer", 0.0))
            fields["oob_duration"] = oob_dur
            fields["oob_timer"] = oob_dur if oob_rem <= 0.0 else max(0.0, oob_dur - oob_rem)
        else:
            fields["oob_duration"] = 3.0
            fields["oob_timer"] = 0.0
    pws = set(pa.get("active_powerups") or ())
    if pws:
        if "caffeinated" in pws:
            fields["caffeinated"] = True
        if "extra_boomerang" in pws:
            fields["extra_boomerang"] = True
        if "dash_through_walls" in pws:
            fields["dash_through_walls"] = True
        if "fire" in pws:
            fields["has_fire"] = True
    if "is_on_fire" in pa:
        fields["is_on_fire"] = bool(pa["is_on_fire"])
        fields["burn_timer"] = float(pa.get("burn_timer", 0.0))
        fields["burn_duration"] = float(pa.get("burn_duration", 2.5))
        foid = int(pa.get("fire_owner_id", -1))
        pid_to_slot = _pid_to_slot_map(list(pa_by_slot.values()))
        fields["fire_owner"] = pid_to_slot.get(foid, -1)

    sim.debug_set_player_fields(i, fields)
    # Teleportal OnTriggerEnter2D is enter-only: a player who already overlapped a portal trigger on
    # the previous record (standing at the exit portal) must not be teleported again on load
    # (13_r61_LevelMaze t432: sim-only jump one tick after loading).
    if ti > 0 and hasattr(sim, "debug_player_touches_portal"):
        pp_ = ctx.by_tick[ti - 1].get(i)
        if pp_ and pp_.get("state") == "Alive":
            x0_, y0_ = unity_pos_to_arena_pd(float(pp_["pos"][0]), float(pp_["pos"][1]), arena_dict, wu_per_pd=D)
            x1_, y1_ = unity_pos_to_arena_pd(float(pa["pos"][0]), float(pa["pos"][1]), arena_dict, wu_per_pd=D)
            if sim.debug_player_touches_portal(x0_, y0_) and sim.debug_player_touches_portal(x1_, y1_):
                sim.debug_set_player_fields(i, {"portal_touch": True})



def run(files: list[str], dump: str | None = None, only_tick: int | None = None) -> dict[str, Any]:
    global DISC_THROW_FORCE
    consts_text = (REPO / "data/game_constants.json").read_text(encoding="utf-8")
    DISC_THROW_FORCE = float(json.loads(consts_text)["boomerang"]["recall_acceleration"]) * 0.6
    sims: dict[str, SimCore] = {}
    arenas: dict[str, dict[str, Any]] = {}
    errs: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    skipped: dict[str, int] = defaultdict(int)
    worst: list[tuple[float, str]] = []
    parry_audit: dict[str, int] = defaultdict(int)
    parry_cases: dict[str, list[str]] = defaultdict(list)

    for f in files:
        ticks = hold_input_on_death([json.loads(ln) for ln in open(f, encoding="utf-8") if ln.strip()])
        estimate_interp_factors(ticks)
        estimate_keeper_time(ticks)
        if len(ticks) < 2:
            continue
        scene = str(ticks[0].get("scene", ""))
        arena = _resolve_optional_arena(scene)
        if arena is None:
            skipped[scene] += len(ticks)
            continue
        if arena not in sims:
            arena_dict = load_arena_dict(arena)
            arenas[arena] = arena_dict
            sims[arena] = SimCore(consts_text, json.dumps(arena_dict), 0, 6, merged_dash_slash=False)  # real game: separate dash / attack buttons
            sims[arena].debug_set_continue_after_done(True)
            no_sim_books(sims[arena])
            sims[arena].press_gate = False  # dash / attack are injected on the tick the recording accepted them
        sim = sims[arena]
        arena_dict = arenas[arena]
        mw_zones = moving_wall_zones(arena_dict)

        ctx = recording_context(ticks, arena_dict)
        stun_left, lunge_left, invuln_left = ctx.stun_left, ctx.lunge_left, ctx.invuln_left
        defl_start, defl_left, by_tick, dash_from = ctx.defl_start, ctx.defl_left, ctx.by_tick, ctx.dash_from
        disarmed_by_tick, push_state, push_fit = ctx.disarmed_by_tick, ctx.push_state, ctx.push_fit

        # Free discs knocked loose (not thrown since they last landed or spawned): the game keeps
        # them out of disc clashes, parries, and switch triggers (sim: projectile_started_dropped).
        # Unity pools Disc GameObjects, so an ID absent on the previous tick (or spawn_source
        # Init_Dropped) starts a fresh life and must be cleared from thrown_ids.
        knocked_free: list[set[int]] = []
        thrown_ids: set[int] = set()
        prev_disc_ids: set[int] = set()
        for t_ in ticks:
            cur_disc_ids = {int(dd_["id"]) for dd_ in t_.get("discs", [])}
            for did_ in prev_disc_ids - cur_disc_ids:
                thrown_ids.discard(did_)
            for dd_ in t_.get("discs", []):
                did_ = int(dd_["id"])
                mv_ = dd_.get("movement")
                if dd_.get("spawn_source") == "Init_Dropped":
                    thrown_ids.discard(did_)
                elif mv_ in ("Throwing", "Returning"):
                    thrown_ids.add(did_)
                elif mv_ == "Dropped":
                    thrown_ids.discard(did_)
            knocked_free.append({int(dd_["id"]) for dd_ in t_.get("discs", [])
                                 if dd_.get("movement") == "Free" and int(dd_["id"]) not in thrown_ids})
            prev_disc_ids = cur_disc_ids

        for ti, (a, b) in enumerate(zip(ticks, ticks[1:])):
            if a.get("game_state", "Playing") != "Playing":
                continue
            if only_tick is not None and b.get("tick") != only_tick:
                continue
            sim.reset(0)
            sim.debug_clear_boomerangs()
            apply_broken_props(sim, a, arena_dict)
            apply_moving_walls(sim, a, arena_dict)
            pa_by_slot = by_tick[ti]
            pb_by_slot = by_tick[ti + 1]
            pid_to_slot_a = _pid_to_slot_map(a.get("players", []))
            act = np.zeros((6, 5), dtype=np.float32)

            for i in range(6):
                pa = pa_by_slot.get(i)
                pb = pb_by_slot.get(i)
                if pa is None or pb is None or pa.get("state") != "Alive":
                    sim.debug_set_player_kinematics(i, FAR + 10.0 * i, FAR, 0.0, 0.0, 0.0, 0, False, False)
                    continue

                load_player(sim, ctx, ticks, ti, i, arena_dict)

                inp = pb.get("inp", {})
                # Dash()/Attack() run in Update, so a press takes effect on the tick where the
                # game actually starts the dash/lunge (often one tick after it's logged). Apply
                # presses exactly there; their timing is frame-rate dependent in the real game.
                mx, my = unity_vec_to_arena(float(inp.get("mx", 0.0)), float(inp.get("my", 0.0)), arena_dict, scale=1.0)
                dash = 0.0
                if pb.get("is_dashing") and not pa.get("is_dashing"):
                    sim.debug_set_player_fields(i, {"fixed_move": unity_vec_to_arena(float(pb["dash_dir"][0]), float(pb["dash_dir"][1]), arena_dict, scale=1.0)})
                    dash = 1.0
                atk = 0.0
                if pb.get("is_lunging") and not pa.get("is_lunging"):
                    mx, my = unity_vec_to_arena(float(pb["lunge_dir"][0]), float(pb["lunge_dir"][1]), arena_dict, scale=1.0)
                    atk = 1.0
                act[i] = [mx, my, float(inp.get("th", 0)), dash, atk]

            prev_discs = {int(x_["id"]): x_ for x_ in (ticks[ti - 1].get("discs", []) if ti > 0 else [])}
            disc_slots: list[int] = []
            for dd in a.get("discs", []):
                if len(disc_slots) >= MAX_BOOMERANGS:
                    break
                if dd.get("movement") not in DISC_STATES:
                    continue
                owner_slot = pid_to_slot_a.get(int(dd.get("owner_id", -1)), -1)
                if not (0 <= owner_slot < 6):
                    continue
                slot = len(disc_slots)
                bx, by = unity_pos_to_arena_pd(float(dd["pos"][0]), float(dd["pos"][1]), arena_dict, wu_per_pd=D)
                bvx, bvy = unity_vec_to_arena(float(dd["vel"][0]), float(dd["vel"][1]), arena_dict, scale=1.0 / D)
                tdx, tdy = unity_vec_to_arena(float(dd["throw_dir"][0]), float(dd["throw_dir"][1]), arena_dict, scale=1.0)
                # Seed damage_touch_mask from tick ti-1 (Box2D OnTriggerEnter2D is enter-only).
                prev_d_ = prev_discs.get(int(dd["id"]))
                dmg_mask = 0
                if prev_d_ is not None and ti > 0 and prev_d_.get("movement") in ("Throwing", "Returning", "Free"):
                    pdx_, pdy_ = float(prev_d_["pos"][0]), float(prev_d_["pos"][1])
                    for pi_, pp_ in ctx.by_tick[ti - 1].items():
                        if 0 <= pi_ < 6 and pp_.get("state") == "Alive":
                            if math.hypot(pdx_ - float(pp_["pos"][0]), pdy_ - float(pp_["pos"][1])) <= 1.71:
                                dmg_mask |= 1 << pi_
                sim.debug_set_boomerang(
                    slot,
                    owner_slot,
                    dd["movement"],
                    {
                        "x": bx,
                        "y": by,
                        "vx": bvx,
                        "vy": bvy,
                        "dz_wu": -0.25 - float(dd["pos_z"]) if dd.get("pos_z") is not None else 0.5,
                        "throw_dir_x": tdx,
                        "throw_dir_y": tdy,
                        "throw_timer": float(dd["throw_timer"]),
                        "throw_duration": float(dd["throw_dur"]),
                        "throw_strength": DISC_THROW_FORCE * (1.0 + float(dd["aim_power"])),
                        "return_timer": float(dd["return_timer"]),
                        "speed_limit": float(dd["speed_limit"]) / D,
                        "aim_power": float(dd["aim_power"]),
                        "is_spinning": bool(dd["is_spinning"]),
                        "spin_angle_deg": float(dd["spin_angle"]),
                        "spin_timer": float(dd["spin_timer"]),
                        "can_collide_with_owner": bool(dd["can_collide_owner"]),
                        "was_just_deflected": bool(dd.get("just_deflected", False)),
                        "projectile_started_dropped": int(dd["id"]) in knocked_free[ti],
                        "is_mini": bool(dd.get("is_mini", False)),
                        "switch_touch": switch_touch_mask(prev_discs.get(int(dd["id"])), arena_dict),
                        "damage_touch_mask": dmg_mask,
                        "was_just_deflected_timer": defl_left.get((ti, int(dd["id"])), 0.0),
                    },
                )
                if ti > 0:
                    sim.debug_set_disc_shield_touch(slot, shield_touch_mask(prev_d_, ctx.by_tick[ti - 1]))
                if prev_d_ is not None and ti > 0 and hasattr(sim, "debug_seed_disc_portal_touch"):
                    qx_, qy_ = unity_pos_to_arena_pd(float(prev_d_["pos"][0]), float(prev_d_["pos"][1]), arena_dict, wu_per_pd=D)
                    sim.debug_seed_disc_portal_touch(slot, qx_, qy_)
                disc_slots.append(int(dd["id"]))

            if only_tick is not None:
                pre = sim.get_snapshot()
            blocked: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for slot_, did_ in enumerate(disc_slots):
                st_ = defl_start.get((ti, did_))
                if st_ is not None:
                    frames = 10 - (ti - st_[0])
                    if frames > 0:
                        for who_ in st_[1]:
                            blocked[who_].append((slot_, frames))
            for who_, lst_ in blocked.items():
                sim.debug_set_player_fields(who_, {"deflected_disc_frames": lst_})
            # Seed slash_disc_touch_mask from tick ti-1 (MeleeCollider.OnTriggerEnter2D is enter-only).
            if ti > 0 and disc_slots:
                seed_slash_disc_touch(sim, ctx.by_tick[ti - 1], prev_discs, dict(enumerate(disc_slots)))
            # Seed slash_switch_mask from earlier ticks of the same swing when `triggers` is logged
            # (Switch.OnTriggerEnter2D is enter-only, even when entering while cooldown > 0, Maze r4 t449->451..461).
            ra_sw_names = [sw_.get("name") for sw_ in (a.get("switches") or [])]
            if ti > 0 and ra_sw_names and "triggers" in a:
                for i_ in range(6):
                    pa_i = a["players"][i_] if i_ < len(a["players"]) else None
                    if not pa_i or pa_i.get("state") != "Alive":
                        continue
                    if not (pa_i.get("is_attacking") or pa_i.get("is_disarming")):
                        continue
                    smask = 0
                    # Walk back through the active swing (at most 14 ticks)
                    prev_mt = float(pa_i.get("melee_timer", 0.0))
                    for tj_ in range(ti, max(0, ti - 14), -1):
                        tk_row = ticks[tj_]
                        p_row = tk_row["players"][i_] if i_ < len(tk_row["players"]) else None
                        if not p_row or not (p_row.get("is_attacking") or p_row.get("is_disarming")):
                            break
                        cur_mt = float(p_row.get("melee_timer", 0.0))
                        if tj_ < ti and cur_mt < prev_mt - 1e-4:
                            break  # crossed into a previous swing
                        prev_mt = cur_mt
                        for tr_ in (tk_row.get("triggers") or []):
                            if tr_.get("k") in ("melee", "disarm") and tr_.get("bt") == "Switch" and int(tr_.get("a", -1)) == i_:
                                bn_ = tr_.get("bn")
                                if bn_ in ra_sw_names:
                                    si_ = ra_sw_names.index(bn_)
                                    if si_ < 8:
                                        smask |= 1 << si_
                    if smask:
                        sim.debug_set_player_fields(i_, {"slash_switch_mask": smask})
            if ti > 0 and ra_sw_names and "triggers" not in a:
                for i_ in range(6):
                    smask = pose_switch_mask(sim, ticks, ti, i_, arena_dict)
                    if smask:
                        sim.debug_set_player_fields(i_, {"slash_switch_mask": smask})
            if "fire_cells" in a:
                pid_to_slot = _pid_to_slot_map(a.get("players", []))
                fcs = []
                for fc in a["fire_cells"]:
                    fx, fy = unity_pos_to_arena_pd(float(fc["pos"][0]), float(fc["pos"][1]), arena_dict, wu_per_pd=D)
                    fcs.append((fx, fy, float(fc.get("remaining", 0.0)), pid_to_slot.get(int(fc.get("owner_id", -1)), -1)))
                sim.debug_set_fire_cells(fcs)
            set_step_timing(sim, a, b)
            if "triggers" in b or "disc_fixed_order" in b:
                snap_pre = sim.get_snapshot()
                slot_to_sim_id = {int(bb["slot"]): int(bb["id"]) for bb in snap_pre["boomerangs"]}
                rec_to_sim = {did_: slot_to_sim_id[slot_] for slot_, did_ in enumerate(disc_slots) if slot_ in slot_to_sim_id}
                apply_recorded_callback_order(sim, b, rec_to_sim, arena_dict)
            sim.step(act)
            full = sim.get_snapshot()
            # Deflect audit, split by cause, ticks where a disc was newly deflected:
            #  parry: an armed slasher's MeleeCollider touched a non-dropped disc (or launched it >500 wu/s)
            #  knock: an armed slasher's MeleeCollider touched a Dropped / projectileStartedDropped disc (Actor.cs:1857)
            #  disc_clash: two discs collided (real: both flip just_deflected; sim: same flag)
            sim_parries = sum(1 for ev in full.get("events", []) if ev.get("type") == "parry")
            prev_defl = {int(d["id"]): bool(d.get("just_deflected")) for d in a.get("discs", [])}
            newly = [d for d in b.get("discs", [])
                     if d.get("just_deflected") and not prev_defl.get(int(d["id"]), True)]
            a_discs_by_id = {int(d["id"]): d for d in a.get("discs", [])}
            pb_by_slot_ = {int(p["slot"]): p for p in b["players"]}
            slashers_a = [p for p in a["players"]
                          if p.get("state") == "Alive" and p.get("is_attacking")]
            # Actor.cs:1861: an Update()-started slash that parries during Disc.FixedUpdate() has
            # is_attacking=True and melee_timer=0.0 at tick b while launching the disc >500 wu/s.
            slashers_b = [p for p in b["players"]
                          if p.get("state") == "Alive" and p.get("is_attacking")]
            a_mov = {int(d["id"]): d.get("movement") for d in a.get("discs", [])}

            def _is_knock_disc(d_: dict[str, Any]) -> bool:
                return a_mov.get(int(d_["id"])) == "Dropped" or int(d_["id"]) in knocked_free[ti]

            def _slashed_disc(d_: dict[str, Any]) -> bool:
                if math.hypot(*d_["vel"]) > 500.0 and (slashers_a or slashers_b):
                    return True
                da_ = a_discs_by_id.get(int(d_["id"]))
                if da_ is None:
                    return False
                pos_a = (float(da_["pos"][0]), float(da_["pos"][1]))
                is_knock = _is_knock_disc(d_)
                for p_ in slashers_a:
                    if _melee_gap(p_, pos_a) <= 0.7225:
                        if is_knock:
                            return True
                        pb_p = pb_by_slot_.get(int(p_["slot"]))
                        # Actor.cs:1861: a parry sets meleeTimer = 0f (or kills/ends the swing).
                        if pb_p is None or pb_p.get("state") != "Alive" or float(pb_p.get("melee_timer", 0.0)) == 0.0:
                            return True
                return False

            if "triggers" in b:
                # Exact real-game attribution from logged Harmony trigger callbacks + post-state
                # (Prefix hooks fire before LOS / deflectedColliders / !canCollideWithOwner early returns).
                b_trigs = b["triggers"] or []
                b_discs_by_id = {int(d["id"]): d for d in b.get("discs", [])}
                seen_md: set[tuple[int, int]] = set()
                real_knocks = 0
                real_parries = 0
                picked_up_discs: set[int] = set()
                for tr_ in b_trigs:
                    if tr_.get("k") == "pickup" and tr_.get("bt") == "Disc":
                        picked_up_discs.add(int(tr_.get("b", -1)))
                        continue
                    if tr_.get("k") == "melee" and tr_.get("bt") == "Disc":
                        sl_, did_ = int(tr_.get("a", -1)), int(tr_.get("b", -1))
                        db_ = b_discs_by_id.get(did_)
                        if (sl_, did_) in seen_md or (db_ is None and did_ in picked_up_discs):
                            continue
                        pa_p = pa_by_slot.get(sl_)
                        pb_p = pb_by_slot_.get(sl_)
                        is_knock = a_mov.get(did_) == "Dropped" or did_ in knocked_free[ti]
                        if is_knock:
                            # Knock flips just_deflected on the Dropped/Free disc without zeroing meleeTimer.
                            if db_ is not None and db_.get("just_deflected") and not prev_defl.get(did_, False):
                                seen_md.add((sl_, did_))
                                real_knocks += 1
                        else:
                            # Actor.cs:1861: a real parry ALWAYS zeroes meleeTimer (or kills slasher)
                            # and deflects the disc (or owner catches it same tick after deflection).
                            parried_p = pb_p is None or pb_p.get("state") != "Alive" or float(pb_p.get("melee_timer", 0.0)) == 0.0
                            if db_ is None:
                                # Disc vanished on same tick (caught after parry): require cut-short swing or pushback.
                                parried_d = (
                                    (pa_p is not None and float(pa_p.get("melee_timer", 0.0)) > 1.5 * DT)
                                    or (pb_p is not None and float(pb_p.get("push_duration", 0.0)) >= 0.09)
                                )
                            else:
                                parried_d = bool(db_.get("just_deflected")) or math.hypot(*db_["vel"]) > 500.0
                            if parried_p and parried_d:
                                seen_md.add((sl_, did_))
                                real_parries += 1
                real_clash = len(newly) - real_parries - real_knocks >= 2
            else:
                near = [d for d in newly if _slashed_disc(d)]
                # Actor.cs:1857: Dropped or projectileStartedDropped (knocked_free) is a knock, not a parry.
                real_knocks = sum(1 for d in near if _is_knock_disc(d))
                real_parries = len(near) - real_knocks
                # A parried disc can be caught by its owner within the same tick, so it never shows as
                # deflected. Signature: the slasher's meleeTimer is cut to 0 (Actor parry branch) while a
                # disc that was within reach at tick a is gone at tick b.
                b_ids = {int(d["id"]) for d in b.get("discs", [])}
                for pa_, pb_ in zip(a["players"], b["players"]):
                    if (pa_.get("is_attacking") and float(pa_.get("melee_timer", 0)) > 1.5 * DT
                            and float(pb_.get("melee_timer", 0)) == 0.0
                            and any(int(d["id"]) not in b_ids and math.dist(pa_["pos"], d["pos"]) < 5.0
                                    for d in a.get("discs", []))):
                        real_parries += 1
                real_clash = len(newly) - real_parries - real_knocks >= 2
            loaded_defl = {slot_: prev_defl.get(did_, False) for slot_, did_ in enumerate(disc_slots)}
            loaded_knock = {
                slot_: (a_mov.get(did_) == "Dropped" or did_ in knocked_free[ti])
                for slot_, did_ in enumerate(disc_slots)
            }
            sim_newly_discs = [
                bb for bb in full["boomerangs"]
                if bb.get("just_deflected") and not loaded_defl.get(int(bb["slot"]), False)
            ]
            # Actor.cs:1857: newly deflected Dropped or projectileStartedDropped discs are knocks
            # (can happen on the same tick as a parry of another disc, e.g. Enclosed r1 t460).
            sim_knocks = sum(1 for bb in sim_newly_discs if loaded_knock.get(int(bb["slot"]), False))
            sim_clash = (len(sim_newly_discs) - sim_knocks) >= 2 and not sim_parries
            # Switch.Activate: a switch's cooldown jumps back up on the tick it flips.
            ra_sw, rb_sw = a.get("switches") or [], b.get("switches") or []
            sim_cd = full.get("switch_cooldowns") or []
            sw_defs = arena_dict.get("switches") or []

            def sw_cause(k_: int) -> str:
                # slash if a slashing player is within 3 pd of the switch at tick a, else disc
                if k_ >= len(sw_defs):
                    return "disc"
                sx_, sy_ = float(sw_defs[k_]["x"]), float(sw_defs[k_]["y"])
                for p_ in a.get("players", []):
                    if p_.get("state") == "Alive" and (p_.get("is_attacking") or p_.get("is_disarming")):
                        px_, py_ = unity_pos_to_arena_pd(float(p_["pos"][0]), float(p_["pos"][1]), arena_dict, wu_per_pd=D)
                        if math.hypot(px_ - sx_, py_ - sy_) < 3.0:
                            return "slash"
                return "disc"

            real_k = [k_ for k_, (sa_, sb_) in enumerate(zip(ra_sw, rb_sw)) if float(sb_["cooldown"]) > float(sa_["cooldown"]) + 0.1]
            sim_k = [k_ for k_, (sa_, c_) in enumerate(zip(ra_sw, sim_cd)) if float(c_) > float(sa_["cooldown"]) + 0.1]
            sw_checks = []
            for cause_ in ("slash", "disc"):
                sw_checks.append(("switch_" + cause_, sum(1 for k_ in sim_k if sw_cause(k_) == cause_),
                                  sum(1 for k_ in real_k if sw_cause(k_) == cause_)))
            # Slash-kill audit: real = alive at a, dead at b, touched by an armed slasher's MeleeCollider
            # (polygon + 0.9975 + 0.01 wu skin; attackers may still have is_disarming set while armed)
            # and not touched by an enemy flying disc's trigger (<= 1.71 wu); sim = "kill" cause "slash".
            sim_slash_kills = sum(1 for ev in full.get("events", []) if ev.get("type") == "kill" and ev.get("cause") == "slash")
            pb_slots = {int(q["slot"]): q for q in b.get("players", [])}
            real_slash_kills = 0
            if "triggers" in b:
                die_melee_slots = {
                    int(tr_.get("a", -1))
                    for tr_ in (b.get("triggers") or [])
                    if tr_.get("k") == "die" and (tr_.get("bt") == "melee" or tr_.get("kt") == "Melee")
                }
                for q in a.get("players", []):
                    sl_ = int(q["slot"])
                    qb = pb_slots.get(sl_)
                    if q.get("state") == "Alive" and qb and qb.get("state") == "Dead":
                        if sl_ in die_melee_slots or qb.get("death_type") == "melee":
                            real_slash_kills += 1
            else:
                for q in a.get("players", []):
                    qb = pb_slots.get(int(q["slot"]))
                    if q.get("state") != "Alive" or not qb or qb.get("state") != "Dead":
                        continue
                    qp = (float(q["pos"][0]), float(q["pos"][1]))
                    qid = int(q.get("id", -2))
                    slash_touch = any(
                        o_ is not q and o_.get("state") == "Alive" and o_.get("is_attacking")
                        and float(o_.get("melee_timer", 0.0)) > 0
                        and _melee_gap(o_, qp) <= 1.01
                        for o_ in a.get("players", [])
                    )
                    disc_touch = any(
                        d_.get("movement") in ("Throwing", "Returning", "Free")
                        and int(d_.get("owner_id", -1)) != qid
                        and int(d_.get("id", -1)) not in knocked_free[ti]
                        and math.dist(d_["pos"], qp) <= 1.71
                        for d_ in a.get("discs", [])
                    )
                    if slash_touch and not disc_touch:
                        real_slash_kills += 1
            # Player clash: two players swinging at a, both still alive, cut short with clash pushback at b,
            # within tip-to-tip MeleeCollider reach (2 * 3.37 = 6.74 wu).
            sim_pclash = sum(1 for ev in full.get("events", []) if ev.get("type") == "clash")
            if "triggers" in b:
                alive_a_slots = {int(q["slot"]) for q in a.get("players", []) if q.get("state") == "Alive"}
                pclash_pairs: set[tuple[int, int]] = set()
                for tr_ in (b.get("triggers") or []):
                    if tr_.get("k") == "melee" and tr_.get("bt") == "MeleeCollider":
                        u_, v_ = int(tr_.get("a", -1)), int(tr_.get("b", -1))
                        if u_ != v_ and u_ in alive_a_slots and v_ in alive_a_slots:
                            bu, bv = pb_slots.get(u_), pb_slots.get(v_)
                            # Actor.cs:1898, 1922: a real melee clash cuts meleeTimer to 0 and starts 0.4s pushback
                            # (which a same-tick InteractiveObstacle hit can overwrite to 0.1s, e.g. Enclosed r1 t136).
                            if (bu and bv and bu.get("state") == "Alive" and bv.get("state") == "Alive"
                                    and float(bu.get("melee_timer", 0.0)) == 0.0 and float(bv.get("melee_timer", 0.0)) == 0.0
                                    and float(bu.get("push_duration", 0.0)) >= 0.09 and float(bv.get("push_duration", 0.0)) >= 0.09):
                                pclash_pairs.add((min(u_, v_), max(u_, v_)))
                real_pclash = len(pclash_pairs)
            else:
                swing_a = [q for q in a.get("players", []) if q.get("state") == "Alive" and q.get("is_attacking")
                           and float(q.get("melee_timer", 0.0)) > 0]
                real_pclash = 0
                for i_, q1 in enumerate(swing_a):
                    for q2 in swing_a[i_ + 1:]:
                        b1, b2 = pb_slots.get(int(q1["slot"])), pb_slots.get(int(q2["slot"]))
                        if b1 and b2 and b1.get("state") == "Alive" and b2.get("state") == "Alive" \
                                and not b1.get("is_attacking") and not b2.get("is_attacking") \
                                and float(q1.get("melee_timer", 0.0)) > 1.5 * DT and float(q2.get("melee_timer", 0.0)) > 1.5 * DT \
                                and math.dist(q1["pos"], q2["pos"]) < 7.0:
                            real_pclash += 1
            for kind, sv, rv in (("parry", sim_parries, real_parries), ("disc_clash", sim_clash, real_clash),
                                 ("slash_kill", sim_slash_kills, real_slash_kills), ("player_clash", sim_pclash, real_pclash),
                                 ("knock", sim_knocks, real_knocks), *sw_checks):
                if not (sv or rv):
                    continue
                key = kind + ":" + ("both" if sv and rv else "sim_only" if sv else "real_only")
                parry_audit[key] += 1
                if not key.endswith("both") and len(parry_cases[key]) < 40:
                    parry_cases[key].append(f"{Path(f).name} t{b.get('tick')}")
            if only_tick is not None:
                # Debug view of one recorded tick (--tick): sim before/after vs real, in game units.
                print(f"== {Path(f).name} tick {a.get('tick')} -> {b.get('tick')}")
                for sp0, sp1 in zip(pre["players"], full["players"]):
                    i = int(sp1["id"])
                    if i >= len(b["players"]):
                        continue
                    rb = b["players"][i]
                    print(f"  p{i} sim pre pos=({sp0['x']*D:.3f},{sp0['y']*D:.3f}) vel=({sp0['vx']*D:.2f},{sp0['vy']*D:.2f})"
                          f" -> post pos=({sp1['x']*D:.3f},{sp1['y']*D:.3f}) vel=({sp1['vx']*D:.2f},{sp1['vy']*D:.2f})"
                          f" | real pos=({rb['pos'][0]:.3f},{rb['pos'][1]:.3f}) vel=({rb['vel'][0]:.2f},{rb['vel'][1]:.2f})")
                for ev in full.get("events", []):
                    print("  event", ev)
                if full.get("switch_cooldowns") is not None:
                    print("  switch cd sim", [round(float(c_), 3) for c_ in full["switch_cooldowns"]],
                          "real", [round(float(s_["cooldown"]), 3) for s_ in (b.get("switches") or [])])
                for sp0 in pre["players"]:
                    if sp0.get("slashing") or sp0.get("is_disarming"):
                        print(f"  p{sp0['id']} pre slashing={sp0.get('slashing')} disarming={sp0.get('is_disarming')}"
                              f" slash_cd={sp0.get('slash_cd')} slash_rem={sp0.get('slash_remaining', sp0.get('slash_rem'))}")
                rb_ = {int(d["id"]): d for d in b.get("discs", [])}
                for slot_, did_ in enumerate(disc_slots):
                    sd_ = next((bb for bb in full["boomerangs"] if int(bb["slot"]) == slot_), None)
                    if sd_ is None or did_ is None:
                        continue
                    rd_ = rb_.get(int(did_))
                    print(f"  disc{slot_} id={did_} sim {sd_.get('state')} pos=({sd_['x']*D:.3f},{sd_['y']*D:.3f})"
                          f" vel=({sd_['vx']*D:.2f},{sd_['vy']*D:.2f}) defl={sd_.get('just_deflected')}"
                          + (f" | real {rd_['movement']} pos=({rd_['pos'][0]:.3f},{rd_['pos'][1]:.3f})"
                             f" vel=({rd_['vel'][0]:.2f},{rd_['vel'][1]:.2f}) defl={rd_.get('just_deflected')}"
                             if rd_ else " | real gone"))
            snap_by_id = {int(sp["id"]): sp for sp in full["players"]}
            real_b = {int(d["id"]): d for d in b.get("discs", [])}
            sim_b = {int(bb["slot"]): bb for bb in full["boomerangs"]}
            da_by_id = {int(d["id"]): d for d in a.get("discs", [])}

            for slot, did in enumerate(disc_slots):
                rd, sd = real_b.get(did), sim_b.get(slot)
                if rd is None or sd is None or rd.get("movement") not in DISC_STATES:
                    continue  # caught / destroyed - outcome checked separately
                da = da_by_id[did]
                k = "disc_" + da["movement"].lower() + (
                    "" if da["movement"] == rd["movement"] else "_to_" + rd["movement"].lower()
                )
                tx, ty = unity_pos_to_arena_pd(float(rd["pos"][0]), float(rd["pos"][1]), arena_dict, wu_per_pd=D)
                tvx, tvy = unity_vec_to_arena(float(rd["vel"][0]), float(rd["vel"][1]), arena_dict, scale=1.0 / D)
                if in_zone(mw_zones, tx, ty):
                    k = "moving_wall_zone_disc"
                pe = math.hypot(float(sd["x"]) - tx, float(sd["y"]) - ty) * D
                ve = math.hypot(float(sd["vx"]) - tvx, float(sd["vy"]) - tvy) * D
                errs[k]["pos"].append(pe)
                errs[k]["vel"].append(ve)
                if k == dump:
                    worst.append((
                        pe + ve * 0.01,
                        f"{Path(f).name} t{b['tick']} disc {did} pos_err={pe:.2f} vel_err={ve:.2f} | "
                        f"real {da['movement']}->{rd['movement']} a.pos={da['pos']} a.vel={da['vel']} -> b.pos={rd['pos']} b.vel={rd['vel']} | "
                        f"sim {sd['state']} pos=[{sd['x']*D:.3f}, {sd['y']*D:.3f}] vel=[{sd['vx']*D:.3f}, {sd['vy']*D:.3f}] | "
                        f"tt {da['throw_timer']} rt {da['return_timer']} ap {da['aim_power']} spin {da['is_spinning']} {da['spin_angle']}",
                    ))

            for i in range(6):
                pa = pa_by_slot.get(i)
                pb = pb_by_slot.get(i)
                if pa is None or pb is None or i not in snap_by_id:
                    continue
                if pa.get("state") != "Alive" or pb.get("state") != "Alive" or pb.get("is_spawning", False):
                    continue
                s = snap_by_id[i]
                tx, ty = unity_pos_to_arena_pd(float(pb["pos"][0]), float(pb["pos"][1]), arena_dict, wu_per_pd=D)
                tvx, tvy = unity_vec_to_arena(float(pb["vel"][0]), float(pb["vel"][1]), arena_dict, scale=1.0 / D)
                pe = math.hypot(float(s["x"]) - tx, float(s["y"]) - ty) * D
                ve = math.hypot(float(s["vx"]) - tvx, float(s["vy"]) - tvy) * D
                k = "push_fit" if (ti, i) in push_fit else bucket(pa, pb)
                if in_zone(mw_zones, tx, ty):
                    k = "moving_wall_zone"
                errs[k]["pos"].append(pe)
                errs[k]["vel"].append(ve)
                if k == (dump or "walk"):
                    worst.append((
                        pe + ve * 0.01,
                        f"{Path(f).name} t{b['tick']} s{i} pos_err={pe:.2f} vel_err={ve:.2f} | "
                        f"real a.pos={pa['pos']} a.vel={pa['vel']} -> b.pos={pb['pos']} b.vel={pb['vel']} | "
                        f"sim pos=[{s['x']*D:.3f}, {s['y']*D:.3f}] vel=[{s['vx']*D:.3f}, {s['vy']*D:.3f}] | "
                        f"dash_timer {pa['dash_timer']}->{pb['dash_timer']} dashing {pa['is_dashing']}->{pb['is_dashing']} "
                        f"push {pb['push_timer']} stun {pb['is_stunned']} inp {pb['inp']}",
                    ))

    report: dict[str, Any] = {"skipped_ticks_no_arena": dict(skipped), "buckets": {},
                              "parry_audit": dict(parry_audit), "parry_cases": dict(parry_cases)}
    for k, d in sorted(errs.items()):
        report["buckets"][k] = {
            "n": len(d["pos"]),
            **{f"{m}_p{q}": round(float(np.percentile(d[m], q)), 4) for m in ("pos", "vel") for q in (50, 90, 99)},
            "pos_max": round(float(np.max(d["pos"])), 4),
            "vel_max": round(float(np.max(d["vel"])), 4),
        }
    report["worst"] = [w for _, w in sorted(worst, key=lambda x: -x[0])[:10]]
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--json")
    ap.add_argument("--dump", help="bucket whose worst cases to print (default walk)")
    ap.add_argument("--tick", type=int, help="debug: run only this recorded tick and print sim vs real")
    args = ap.parse_args()
    files = args.files or sorted(glob.glob(str(REPO / "recordings/*.jsonl")))
    rep = run(files, args.dump, args.tick)
    print(f"{'bucket':14} {'n':>7} {'pos p50':>9} {'p90':>8} {'p99':>8} {'max':>8} {'vel p50':>9} {'p90':>8} {'p99':>8} {'max':>8}")
    for k, r in rep["buckets"].items():
        print(
            f"{k:14} {r['n']:>7} "
            f"{r['pos_p50']:>9.4f} {r['pos_p90']:>8.4f} {r['pos_p99']:>8.4f} {r['pos_max']:>8.4f} "
            f"{r['vel_p50']:>9.4f} {r['vel_p90']:>8.4f} {r['vel_p99']:>8.4f} {r['vel_max']:>8.4f}"
        )
    print("skipped (no arena):", rep["skipped_ticks_no_arena"])
    print("parry audit (ticks):", rep["parry_audit"])
    for k, cases in rep["parry_cases"].items():
        print(f"  {k}: " + ", ".join(cases[:40]))
    for w in rep["worst"][: 10 if args.dump else 3]:
        print("  worst:", w)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    sys.exit(main())
