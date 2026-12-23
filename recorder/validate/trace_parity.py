#!/usr/bin/env python3
"""Whole-trace parity: replay real recordings in the sim and measure how far the sim drifts.

Real -> sim loop (see recorder/validate/VALIDATION.md):
  1. Record real rounds on the game (BfuBridge recorder -> recordings/*.jsonl). Each tick has
     every player's input ("inp") and full state, plus every disc.
  2. This script cuts each recording into windows. At each window start it loads the REAL state
     (all players + all discs) into the sim, then free-runs it with ONLY the recorded inputs
     (no re-syncing) and compares every player and disc against the recording, tick by tick.
  3. It reports error curves per quantity, ranks the worst windows (where to look first), and
     compares against a stored baseline, so a sim change that makes parity worse fails.

Unlike sim_core_parity.py (reloads real state every tick) and freerun.py (one actor, one move),
this follows everything at once over long windows, so it catches errors that build up and
interactions (catches, bounces, hits).

Notes / limits:
  * Dash and slash presses are applied on the tick the real game starts the dash/lunge
    (Update-timed in the game; same rule as sim_core_parity.py).
  * Discs with no player owner (dropped on death) are loaded under a dead player's slot and
    matched to leftover dropped sim discs by position.
  * Discs are matched by owner and spawn order. A disc that exists in only one of the two
    traces counts as a "disc existence" mismatch.
  * Windows overlapping LevelMaze moving walls or a player death in the real trace are cut
    short at that tick (deaths are compared, but nothing after them).

usage:
  python recorder/validate/trace_parity.py [files...] [--n 90] [--stride 60] [--max 200]
  python recorder/validate/trace_parity.py --save-baseline      # record current numbers
  python recorder/validate/trace_parity.py --check              # exit 1 if worse than baseline
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bfu_sim._sim_core import SimCore  # noqa: E402
from sim_core_parity import estimate_keeper_time, estimate_interp_factors, interp_of, pose_switch_mask, set_step_timing, DISC_STATES, D, _resolve_optional_arena, apply_broken_props, apply_moving_walls, apply_recorded_callback_order, hold_input_on_death, load_player, shield_touch_mask, seed_slash_disc_touch, no_sim_books, recording_context, facing_from_player, in_zone, moving_wall_zones  # noqa: E402
from training.bridge_obs import load_arena_dict, unity_pos_to_arena_pd, unity_vec_to_arena  # noqa: E402

BASELINE = Path(__file__).resolve().parent / "trace_parity_baseline.json"
CHECKPOINTS = (10, 30, 60, 90)  # ticks into a window where errors are summarised
DIVERGE_WU = 1.0  # a player/disc counts as diverged once its position error exceeds this


def owner_slots(tick: dict) -> dict[int, int]:
    """Recorded discs name their owner by player id; the sim uses the player's slot."""
    return {int(p["id"]): int(p["slot"]) for p in tick["players"]}


def disc_fields(dd: dict, ad: dict) -> dict:
    bx, by = unity_pos_to_arena_pd(dd["pos"][0], dd["pos"][1], ad, wu_per_pd=D)
    bvx, bvy = unity_vec_to_arena(dd["vel"][0], dd["vel"][1], ad, scale=1.0 / D)
    tdx, tdy = unity_vec_to_arena(dd["throw_dir"][0], dd["throw_dir"][1], ad, scale=1.0)
    ap = float(dd["aim_power"])
    return {
        "x": bx, "y": by, "vx": bvx, "vy": bvy, "throw_dir_x": tdx, "throw_dir_y": tdy,
        "throw_timer": dd["throw_timer"], "throw_duration": dd["throw_dur"],
        "throw_strength": 190.0 * (1.0 + ap) / D,
        "homing_radius": 7.0 * (1.0 + ap) / D,
        "return_timer": dd["return_timer"], "speed_limit": dd["speed_limit"] / D,
        "aim_power": ap, "is_spinning": dd["is_spinning"],
        "spin_angle_deg": dd["spin_angle"], "spin_timer": dd["spin_timer"],
        "can_collide_with_owner": dd["can_collide_owner"],
        "is_mini": bool(dd.get("is_mini", False)),
    }


def adopt_bot_throws(sim: SimCore, pa: dict, b: dict, snap_before_ids: set[int], ad: dict) -> None:
    """Both controlled and AI throws run Player.ThrowDisc() in Update() followed by their first
    Disc.FixedUpdate() on the same tick (verified 16/16 controlled + 158/158 AI in BfuBridge).
    However, PlayerAI sets its own throwDirection/spinAngle internally via RotateSnapTo; replace
    a bot's freshly thrown sim disc with the recorded launch state so downstream flight matches."""
    prev_ids = {d["id"] for d in pa.get("discs", [])}
    slot_of = owner_slots(b)
    bots = {int(p["id"]) for p in b["players"] if p.get("is_bot")}
    new_real = [
        d for d in b.get("discs", [])
        if d["id"] not in prev_ids
        and d.get("movement") == "Throwing"
        and int(d["owner_id"]) in slot_of
        and (d.get("spawn_source") == "ThrowDisc_AI" or (d.get("spawn_source") is None and int(d["owner_id"]) in bots))
    ]
    if not new_real:
        return
    snap = sim.get_snapshot()
    for d in new_real:
        owner = slot_of[int(d["owner_id"])]
        fresh = [s for s in snap["boomerangs"] if int(s["owner_id"]) == owner and int(s["id"]) not in snap_before_ids]
        if fresh:
            df = disc_fields(d, ad)
            # canHome is not recorded and debug_set_boomerang resets it: keep the sim's own value
            # (set by the throw; the damage/shield trigger rule clears it from the next step on).
            # 13_r47_LevelMaze(002612) t408: the owner moves away, the disc never enters its
            # DamageCollider (1.754 wu > 1.71) and homes on four ticks.
            st0 = sim.get_boomerang_state(int(fresh[0]["slot"]))
            df["can_home"] = bool(st0.get("can_home", False))
            df["return_dir_x"], df["return_dir_y"] = st0["return_dir_x"], st0["return_dir_y"]
            # A throw that clashed with another disc on its spawn tick is recorded with
            # just_deflected already set; debug_set_boomerang clears the flag, and the owner's
            # catch kick (wasJustDeflected) on the next tick was lost
            # (13_r27_LevelMaze(002202) t323/t324: push 34230 on the catch).
            if d.get("just_deflected"):
                df["was_just_deflected"] = True
                df["was_just_deflected_timer"] = (
                    float(st0.get("was_just_deflected_timer", 0.0)) if st0.get("was_just_deflected") else 0.15
                )
            sim.debug_set_boomerang(int(fresh[0]["slot"]), owner, "Throwing", df)
            sim.debug_seed_disc_portal_touch(int(fresh[0]["slot"]), 1e4, 1e4)  # thrown this tick: touched nothing before
    # Projectile.cs:450-457: if a bot's freshly adopted disc clashed immediately on spawn with an
    # enemy disc (both flipped just_deflected=True on tick b), seed close-owner deflect immunity.
    prev_defl = {int(x["id"]): bool(x.get("just_deflected")) for x in pa.get("discs", [])}
    newly_defl = [x for x in b.get("discs", []) if x.get("just_deflected") and not prev_defl.get(int(x["id"]), False)]
    if len(newly_defl) >= 2:
        snap_after = sim.get_snapshot()
        pairs, _ = match_discs(b.get("discs", []), snap_after["boomerangs"], ad, slot_of)
        rec_to_slot = {int(r["id"]): int(s["slot"]) for r, s in pairs}
        p_by_slot = {int(p["slot"]): p for p in b["players"]}
        for d1 in newly_defl:
            ow1 = slot_of.get(int(d1["owner_id"]))
            if ow1 is None or ow1 not in p_by_slot or p_by_slot[ow1].get("state") != "Alive":
                continue
            p1_pos = p_by_slot[ow1]["pos"]
            dist1 = math.dist(d1["pos"], p1_pos)
            if dist1 >= 9.0:
                continue
            for d2 in newly_defl:
                if int(d2["id"]) == int(d1["id"]) or int(d2["owner_id"]) == int(d1["owner_id"]):
                    continue
                if dist1 < math.dist(d2["pos"], p1_pos) and int(d2["id"]) in rec_to_slot:
                    sim.debug_set_player_fields(ow1, {"deflected_disc_frames": [(rec_to_slot[int(d2["id"])], 10)]})


def estimate_aim_move_lag(hist: list[dict], i: int, slot: int, dt: float = 1 / 60) -> float:
    """Older recordings don't log aimMoveLag. Rebuild it: Actor.StopAiming (Actor.cs:2549-2552)
    sets aimMoveLag = 1f ONLY when IsAiming was true and inputMove.magnitude > 0f (never on
    tap-throws where IsAiming stayed false); GetMoveSpeed then lowers it by dt/0.5 each walking
    tick, and a zero stick resets it to 0 (Actor.cs:1404-1435)."""
    lag = 0.0
    for j in range(max(1, i - 30), i + 1):
        q, p = hist[j - 1]["players"][slot], hist[j]["players"][slot]
        inp = p.get("inp", {})
        has_stick = abs(float(inp.get("mx", 0))) + abs(float(inp.get("my", 0))) > 0
        if bool(q.get("is_aiming")) and not bool(p.get("is_aiming")):
            lag = 1.0 if has_stick else 0.0
            continue
        if not has_stick:
            lag = 0.0
        elif lag > 0 and p.get("can_walk", True) and not p.get("is_lunging") and not p.get("is_aiming"):
            lag = max(0.0, lag - dt / 0.5)
    return lag


def _oob_margin_wu(tick_row: dict, slot: int, ad: dict) -> float | None:
    """Signed distance past LevelManager.levelBoundary in Unity wu (>= 0 means out of bounds)."""
    p = next((q for q in tick_row["players"] if int(q["slot"]) == slot), None)
    if p is None or p.get("state") != "Alive":
        return None
    bs = tick_row.get("boundary_size")
    if bs:
        bc = tick_row.get("boundary_center", [0.0, 0.0])
        return max(
            abs(float(p["pos"][0]) - float(bc[0])) - float(bs[0]) * 0.5,
            abs(float(p["pos"][1]) - float(bc[1])) - float(bs[1]) * 0.5,
        )
    b = ad.get("bounds")
    if not b:
        return None
    x, y = unity_pos_to_arena_pd(float(p["pos"][0]), float(p["pos"][1]), ad, wu_per_pd=D)
    return max(b["min_x"] - x, x - b["max_x"], b["min_y"] - y, y - b["max_y"]) * D


def estimate_oob_state(hist: list[dict], i: int, slot: int, ad: dict, dt: float = 1 / 60) -> tuple[float, float]:
    """Rebuild Player.outOfBoundsTimer/Duration at window start `i` from prior OOB ticks
    (Player.cs:1528-1584, LevelManager.cs:606-624, InterpolatedTransform.cs:87)."""
    m_cur = _oob_margin_wu(hist[i], slot, ad)
    if m_cur is None or m_cur < 0.0:
        return 0.0, 3.0
    k = i - 1
    while k >= 0:
        mk = _oob_margin_wu(hist[k], slot, ad)
        if mk is None or mk < 0.0:
            break
        k -= 1
    te = k + 1
    shr = bool(hist[te].get("is_shrinking", False))
    dur = 3.75 if shr else 3.0
    m0 = _oob_margin_wu(hist[te - 1], slot, ad) if te > 0 else None
    m1 = _oob_margin_wu(hist[te], slot, ad)
    # Player.Update checks InterpolatedTransform (~0.5 lerp between prev & curr FixedUpdate pos).
    crossed_early = (m0 is None) or (m1 is not None and (m0 + m1) >= 0.0)
    if shr:
        elapsed_ticks = (i - te + 1) if crossed_early else (i - te)
    else:
        elapsed_ticks = (i - te) if crossed_early else max(0, i - te - 1)
    return elapsed_ticks * dt, dur


def estimate_falls_saved(hist: list[dict], i: int, slot: int) -> int:
    """Rebuild Actor.fallsSaved at window start `i` (Actor.cs:639, 2188-2191, 2938-2950):
    increments on Falling -> Alive and only resets to 0 on StopDash() (is_dashing True -> False)
    while not over a hazard."""
    saved = 0
    for j in range(1, i + 1):
        prev_p = next((q for q in hist[j - 1]["players"] if int(q["slot"]) == slot), None)
        cur_p = next((q for q in hist[j]["players"] if int(q["slot"]) == slot), None)
        if prev_p is None or cur_p is None:
            continue
        if prev_p.get("state") == "Falling" and cur_p.get("state") == "Alive":
            saved += 1
        elif saved > 0 and prev_p.get("is_dashing") and not cur_p.get("is_dashing") and cur_p.get("state") == "Alive":
            saved = 0
    return saved


def estimate_aim_rot_queue(hist: list[dict], i: int, slot: int, ad: dict) -> list[tuple[float, float]]:
    """Rebuild Player.rotationQueue at window start `i` (Player.cs:1139-1146, 1857):
    enqueues lastInputMove.normalized while aimTimer > aimStartTime * 0.5f (0.05s), capped at 10."""
    p_cur = next((q for q in hist[i]["players"] if int(q["slot"]) == slot), None)
    if p_cur is None or float(p_cur.get("aim_timer", 0.0)) <= 0.05:
        return []
    q_dirs: list[tuple[float, float]] = []
    # Scan back to the start of this aiming window (capped at 10 entries)
    j = i
    while j >= 0 and len(q_dirs) < 10:
        pj = next((q for q in hist[j]["players"] if int(q["slot"]) == slot), None)
        if pj is None or float(pj.get("aim_timer", 0.0)) <= 0.05:
            break
        lim = pj.get("last_input_move")
        if lim:
            lx, ly = unity_vec_to_arena(float(lim[0]), float(lim[1]), ad, scale=1.0)
            ll = math.hypot(lx, ly)
            if ll > 1e-6:
                q_dirs.append((lx / ll, ly / ll))
        j -= 1
    q_dirs.reverse()
    return q_dirs


def _rect_pd(bc, bs, ad: dict) -> tuple[float, float, float, float]:
    cx, cy = unity_pos_to_arena_pd(float(bc[0]), float(bc[1]), ad, wu_per_pd=D)
    hx, hy = float(bs[0]) * 0.5 / D, float(bs[1]) * 0.5 / D
    return (cx - hx, cx + hx, cy - hy, cy + hy)


def _load_shrink_state(sim: SimCore, hist: list[dict], i: int, ad: dict, dt: float = 0.016666) -> None:
    """LevelManager boundary shrink (LevelManager.cs:151-174, 746-792): the box eases from the
    pre-shrink boundary to a 10x10 wu box around a random target over width/7 s. Rebuild start,
    target and timer from the recording so a window loaded mid-shrink keeps shrinking (and one
    loaded before it doesn't pick its own random target in the sim)."""
    ks = next((k for k, t in enumerate(hist) if t.get("is_shrinking")), None)
    if ks is None or ks == 0 or not hist[ks - 1].get("boundary_size"):
        return
    bs0, bc0 = hist[ks - 1]["boundary_size"], hist[ks - 1].get("boundary_center", [0.0, 0.0])
    # the furthest-along recorded box pins the target: edge(t) = s + (e - s) * t, size -> 10 wu
    kl = max((k for k, t in enumerate(hist) if t.get("boundary_size") and k >= ks), default=None)
    if kl is None:
        return
    bsl, bcl = hist[kl]["boundary_size"], hist[kl].get("boundary_center", [0.0, 0.0])
    if abs(float(bs0[0]) - 10.0) < 1e-6:
        return
    tl = (float(bs0[0]) - float(bsl[0])) / (float(bs0[0]) - 10.0)
    if tl < 1e-3:
        return
    ce = [float(bc0[j]) + (float(bcl[j]) - float(bc0[j])) / tl for j in range(2)]
    start = _rect_pd(bc0, bs0, ad)
    target = _rect_pd(ce, [10.0, 10.0], ad)
    duration = float(bs0[0]) / 7.0
    # timer < 0 before the shrink starts: shrinkCurve is flat near 0, so the box holds still until then
    # LevelManager.Update advances the shrink timer by Time.deltaTime from the tick after the start
    if i >= ks:
        timer = sum(float(hist[k].get("update_dt_sum", dt)) for k in range(ks + 1, i + 1))
    else:
        timer = -sum(float(hist[k].get("update_dt_sum", dt)) for k in range(i + 1, ks + 1))
    ended = i >= ks and not hist[i].get("is_shrinking")
    sim.debug_set_shrink(True, not ended, start, target, timer, duration)


def stunned_dir_at(hist: list[dict], i: int, slot: int) -> tuple[float, float] | None:
    """Actor.stunnedDirection for a player stunned at hist[i] (the rotation slerps toward it at 0.2
    per tick). At the stun start it is -push_dir; mid-stun, infer it from the last two rotations
    (1216/1255 Dec 15/17 Maze stunned ticks exact; -push_dir alone 909/1297)."""
    p1 = hist[i]["players"][slot] if slot < len(hist[i]["players"]) else None
    if p1 is None or not p1.get("is_stunned") or "up" not in p1 or "push_dir" not in p1 or i < 1 \
            or slot >= len(hist[i - 1]["players"]):
        return None
    p0 = hist[i - 1]["players"][slot]
    if "up" not in p0:
        return None
    start = (not p0.get("is_stunned") or p1["stun_timer"] < p0["stun_timer"]
             or p1.get("push_stun_duration") != p0.get("push_stun_duration"))
    if start:
        return (-p1["push_dir"][0], -p1["push_dir"][1])
    wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
    a0 = math.atan2(p0["up"][1], p0["up"][0])
    a1 = math.atan2(p1["up"][1], p1["up"][0])
    tg = a0 + wrap(a1 - a0) / 0.2
    return (math.cos(tg), math.sin(tg))


def _dead_fields(hist: list[dict[str, Any]], i: int, s: int) -> dict[str, Any]:
    """How far Disc.BecomePublic's wait (a frame, then one second) is for the discs of a player dead at tick i."""
    j = i
    while j > 0 and any(int(q["slot"]) == s and q["state"] == "Dead" for q in hist[j - 1]["players"]):
        j -= 1
    in_fixed = any(e.get("k") == "die" and int(e.get("a", -1)) == s and e.get("ph") == "D" for e in hist[j].get("triggers") or [])
    wait, t = 2 if in_fixed else 1, 0.0
    for h in hist[j + 1 : i + 1]:
        if h.get("update_count", 1) == 0:
            continue
        if wait:
            wait -= 1
        else:
            t += float(h.get("update_dt_sum", 1.0 / 60.0))
    return {"dead_wait": wait, "dead_time": t}


def _fall_fields(hist: list[dict] | None, i: int, slot: int) -> dict:
    """Actor.StartFall state of a player who is falling at hist[i] (the full-state file, when there is
    one, replaces the timer and duration with the recorded ones)."""
    n = 0
    while hist is not None and i - n >= 0 and any(
            int(q["slot"]) == slot and q["state"] == "Falling" for q in hist[i - n].get("players", [])):
        n += 1
    return {"is_falling": True, "fall_timer": n * 0.016666, "fall_duration": 0.74}


def load_window_state(sim: SimCore, a: dict, ad: dict, hist: list[dict] | None = None, i: int = 0, ctx=None) -> list[tuple[int, int, int]]:
    """Load real tick `a` into the sim. Returns [(sim_slot, real_disc_id, owner)] for discs."""
    sim.reset(0)
    sim.debug_clear_boomerangs()
    bs = a.get("boundary_size")
    if bs:
        bc = a.get("boundary_center", [0.0, 0.0])
        # boundary_size is in the level box's own axes, which are the arena's axes
        cx, cy = unity_pos_to_arena_pd(float(bc[0]), float(bc[1]), ad, wu_per_pd=D)
        hx, hy = float(bs[0]) * 0.5 / D, float(bs[1]) * 0.5 / D
        sim.debug_set_bounds(cx - hx, cx + hx, cy - hy, cy + hy)
        if hist is not None:
            _load_shrink_state(sim, hist, i, ad)
    used = {int(p["slot"]) for p in a["players"]}
    for j in range(6):  # recordings can have fewer than 6 players: park the rest, dead, far away
        if j not in used:
            sim.debug_set_player_kinematics(j, 1000.0 + 3 * j, 1000.0, 0, 0, 0.0, 0, False, False)
    for p in a["players"]:
        s = p["slot"]
        if ctx is not None and hist is not None and p["state"] != "Dead" and i + 1 < len(hist):
            # Same loader as the single-tick check: also rebuilds in-progress pushback, stun,
            # lunge lock, invulnerability, disarm and dash-start state from the recording.
            load_player(sim, ctx, hist, i, s, ad)
            sd = stunned_dir_at(hist, i, s)
            if sd is not None:
                sdx, sdy = unity_vec_to_arena(sd[0], sd[1], ad, scale=1.0)
                sim.debug_set_player_fields(s, {"stunned_dir_x": sdx, "stunned_dir_y": sdy})
            if "aim_move_lag" not in p:
                sim.debug_set_player_fields(s, {"aim_move_lag": estimate_aim_move_lag(hist, i, s)})
            if "is_out_of_bounds" not in p:
                oob_t, oob_d = estimate_oob_state(hist, i, s, ad)
                if oob_t > 0.0 or oob_d != 3.0:
                    sim.debug_set_player_fields(s, {"oob_timer": oob_t, "oob_duration": oob_d})
            fs = estimate_falls_saved(hist, i, s)
            if fs > 0:
                sim.debug_set_player_fields(s, {"falls_saved": fs})
            rq = estimate_aim_rot_queue(hist, i, s, ad)
            if rq:
                sim.debug_set_player_fields(s, {"aim_rot_queue": rq})
            # Switch.OnTriggerEnter2D is enter-only: a swing loaded while already inside a switch
            # must not fire the enter (FlipSwitch bounce, activation) again.
            sm = pose_switch_mask(sim, hist, i, s, ad)
            if sm:
                sim.debug_set_player_fields(s, {"slash_switch_mask": sm})
            if p["state"] == "Falling":
                sim.debug_set_player_fields(s, _fall_fields(hist, i, s))
            continue
        x, y = unity_pos_to_arena_pd(p["pos"][0], p["pos"][1], ad, wu_per_pd=D)
        vx, vy = unity_vec_to_arena(p["vel"][0], p["vel"][1], ad, scale=1.0 / D)
        alive = p["state"] != "Dead"
        held = int(p.get("has_discs", 0))
        sim.debug_set_player_kinematics(s, x, y, vx, vy, facing_from_player(p, ad), held, alive, bool(p.get("is_disarmed", False)))
        f: dict = {
            "dashing": bool(p.get("is_dashing", False)),
            "dash_timer": float(p.get("dash_timer", 0.2)),
            "dash_cd": float(p.get("dash_cd", 0.0)),
            "retrieve_charge": float(p.get("retrieve_charge", 0.0)),
            "prev_throw_hold": bool(p.get("inp", {}).get("th", 0)),
            "shield": bool(p.get("is_shielded", False)),
            "slide_factor": float(p.get("slide_factor", 1.0)),
            "attacks_left": int(p.get("attacks_left", held)),
            "disarms_left": int(p.get("disarms_left", 1 if held == 0 else 0)),
        }
        if "aim_move_lag" in p:
            f["aim_move_lag"] = float(p["aim_move_lag"])
        elif hist is not None:
            f["aim_move_lag"] = estimate_aim_move_lag(hist, i, s)
        if "aim_timer" in p:
            f["charge_timer"] = float(p["aim_timer"])
            f["is_aiming"] = f["charging"] = bool(p.get("is_aiming", False))
        if "last_input_move" in p:
            lmx, lmy = unity_vec_to_arena(p["last_input_move"][0], p["last_input_move"][1], ad, scale=1.0)
            f["last_input_move_x"], f["last_input_move_y"] = lmx, lmy
        if "vel_stored" in p:
            f["vs_x"], f["vs_y"] = unity_vec_to_arena(p["vel_stored"][0], p["vel_stored"][1], ad, scale=1.0 / D)
        if p["state"] == "Falling":
            f |= _fall_fields(hist, i, s)
        sim.debug_set_player_fields(s, f)
    apply_broken_props(sim, a, ad)
    apply_moving_walls(sim, a, ad)
    slot_of = owner_slots(a)
    if "fire_cells" in a:
        fcs = []
        for fc in a["fire_cells"]:
            fx, fy = unity_pos_to_arena_pd(float(fc["pos"][0]), float(fc["pos"][1]), ad, wu_per_pd=D)
            fcs.append((fx, fy, float(fc.get("remaining", 0.0)), slot_of.get(int(fc.get("owner_id", -1)), -1)))
        sim.debug_set_fire_cells(fcs)
    # Track Free discs knocked loose from Dropped / Init_Dropped (projectileStartedDropped=True ->
    # non-lethal, Actor.cs:1857 knock). Unity pools Disc IDs, so discard IDs absent on prev tick.
    knocked_free: set[int] = set()
    if hist is not None:
        thrown_ids: set[int] = set()
        prev_ids: set[int] = set()
        for t_ in hist[: i + 1]:
            cur_ids = {int(dd_["id"]) for dd_ in t_.get("discs", [])}
            for did_ in prev_ids - cur_ids:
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
            prev_ids = cur_ids
        knocked_free = {
            int(dd_["id"]) for dd_ in a.get("discs", [])
            if dd_.get("movement") == "Free" and int(dd_["id"]) not in thrown_ids
        }
    discs = []
    # Unowned dropped discs (the game clears the owner when it dies) go to a dead player's slot:
    # the sim keeps the owner on a death drop, and a dead owner behaves the same for pickup.
    # A falling player still owns its disc.
    dead = [p["slot"] for p in a.get("players", []) if p["state"] == "Dead"]
    prev_discs_win = {int(x["id"]): x for x in hist[i - 1].get("discs", [])} if (hist is not None and i > 0) else {}
    prev_players_win = {int(p["slot"]): p for p in hist[i - 1].get("players", [])} if (hist is not None and i > 0) else {}
    for dd in a.get("discs", []):
        if dd.get("movement") not in DISC_STATES:
            continue
        is_public = False
        if int(dd["owner_id"]) in slot_of:
            owner = slot_of[int(dd["owner_id"])]
        elif dd["movement"] == "Dropped":
            # Already public (DiscOwner == null, Disc.cs:631/1364): seed public_timer >= 1.0
            # so any alive player with HasDiscs < 2 can pick it up immediately.
            owner = dead[0] if dead else 0
            is_public = True
        else:
            continue
        slot = len(discs)
        df = disc_fields(dd, ad)
        if is_public:
            df["public_timer"] = 2.0
        elif hist is not None and owner in dead:
            sim.debug_set_player_fields(owner, _dead_fields(hist, i, owner))
        if int(dd["id"]) in knocked_free:
            df["projectile_started_dropped"] = True
        if hist is not None and dd["movement"] == "Throwing" and getattr(ctx, "homing", False):
            # canHome is set in Disc.Init and cleared by any CollisionEnter2D / melee / shield /
            # damage trigger (Disc.cs:298-301, 1176-1201); not recorded. A bounce rewrites throw_dir
            # and a deflect flags just_deflected: seed it when neither happened since the spawn.
            k, ok = i, True
            td0 = dd["throw_dir"]
            while k >= 0:
                x = next((q for q in hist[k].get("discs", []) if int(q["id"]) == int(dd["id"])), None)
                if x is None or x.get("movement") != "Throwing":
                    break
                if x.get("just_deflected") or abs(x["throw_dir"][0] - td0[0]) > 1e-6 or abs(x["throw_dir"][1] - td0[1]) > 1e-6:
                    ok = False
                    break
                # touched a DamageCollider (0.9975 + 0.7125 wu) or ShieldCollider (1.862 + 0.7125),
                # its owner's included (Disc.cs:1199-1202); the sim applies this from the loaded tick on
                if k < i and any(q.get("state") == "Alive" and math.dist(q["pos"], x["pos"])
                                 <= (2.5745 if q.get("is_shielded") else 1.71) for q in hist[k].get("players", [])):
                    ok = False
                    break
                k -= 1
            df["can_home"] = ok
        if hist is not None and dd["movement"] == "Free":
            # freeStrength is not recorded: StartFreeform sets |velocity| * bounciness (0.8) on the
            # tick the disc went Free/Dropped, then CalculateFreeform lerps it toward 0 by 20*dt twice
            # per FixedUpdate (Disc.cs:587 + Projectile.FixedUpdate). Without it a fresh Free disc
            # lost ~0.85 wu/s on its next tick.
            k0 = i
            while k0 > 0:
                prev_d = next((x for x in hist[k0 - 1].get("discs", []) if int(x["id"]) == int(dd["id"])), None)
                if prev_d is None or prev_d.get("movement") != dd["movement"]:
                    break
                k0 -= 1
            d0 = next(x for x in hist[k0].get("discs", []) if int(x["id"]) == int(dd["id"]))
            v0 = math.hypot(float(d0["vel"][0]), float(d0["vel"][1]))
            # A parry kick (StartFreeform(2000)) adds its impulse after setting freeStrength, so the
            # recorded speed overstates it: leave those (and windows starting on the kick) unseeded.
            dm = next((x for x in hist[k0 - 1].get("discs", []) if int(x["id"]) == int(dd["id"])), None) if k0 > 0 else None
            owner0 = next((p for p in hist[k0].get("players", []) if int(p["id"]) == int(dd["owner_id"])), None)
            if dm is not None and dm.get("movement") == "Returning" and owner0 is not None and owner0.get("state") != "Alive":
                # Disc.Update (Disc.cs:327-330): the owner died, StartFreeform(-10) runs in Update
                # before tick k0's FixedUpdate, from the previous tick's velocity: one more decay tick.
                vm = math.hypot(float(dm["vel"][0]), float(dm["vel"][1]))
                df["free_strength"] = vm * 0.8 * (1.0 - 20.0 / 60.0) ** (2 * (i - k0 + 1)) / D
            elif v0 <= float(d0.get("speed_limit", 45.0)) * 1.001 and k0 > 0:
                df["free_strength"] = v0 * 0.8 * (1.0 - 20.0 / 60.0) ** (2 * (i - k0)) / D
        pd_prev = prev_discs_win.get(int(dd["id"]))
        if pd_prev is not None and pd_prev.get("movement") in ("Throwing", "Returning", "Free"):
            pdx, pdy = float(pd_prev["pos"][0]), float(pd_prev["pos"][1])
            dmg_mask = 0
            for ps_i, pp_i in prev_players_win.items():
                if 0 <= ps_i < 6 and pp_i.get("state") == "Alive":
                    if math.hypot(pdx - float(pp_i["pos"][0]), pdy - float(pp_i["pos"][1])) <= 1.71:
                        dmg_mask |= 1 << ps_i
            if dmg_mask:
                df["damage_touch_mask"] = dmg_mask
        if dd.get("just_deflected"):
            # Projectile.wasJustDeflected drives the owner's catch kick (Player.cs:2610): r8_LevelMaze t187.
            df["was_just_deflected"] = True
            df["was_just_deflected_timer"] = ctx.defl_left.get((i, int(dd["id"])), 0.0) if ctx is not None else 0.0
        if dd.get("pos_z") is not None:
            df["dz_wu"] = -0.25 - float(dd["pos_z"])  # players lie at z -0.25
        sim.debug_set_boomerang(slot, owner, dd["movement"], df)
        sim.debug_set_disc_shield_touch(slot, shield_touch_mask(pd_prev, prev_players_win))
        if pd_prev is not None and hasattr(sim, "debug_seed_disc_portal_touch"):
            # Teleportal enter is enter-only: a touch that began on the loaded record still fires
            # (13_211153_r7_LevelMaze t432 -> 433: a Returning disc teleports one tick after loading).
            qx, qy = unity_pos_to_arena_pd(float(pd_prev["pos"][0]), float(pd_prev["pos"][1]), ad, wu_per_pd=D)
            sim.debug_seed_disc_portal_touch(slot, qx, qy)
        discs.append((slot, int(dd["id"]), owner))
    if hist is not None and i > 0:
        seed_slash_disc_touch(sim, {int(p["slot"]): p for p in hist[i - 1]["players"]},
                              {int(x["id"]): x for x in hist[i - 1].get("discs", [])}, {sl_: did_ for sl_, did_, _ in discs})
    # Projectile.cs:450-457: seed close-owner disc-clash deflect immunity from recent ticks in hist.
    if hist is not None and discs:
        rec_to_slot = {did_: sl_ for sl_, did_, _ in discs}
        blocked_d: dict[int, list[tuple[int, int]]] = {}
        for j_ in range(max(1, i - 9), i + 1):
            t_prev, t_cur = hist[j_ - 1], hist[j_]
            p_defl = {int(x["id"]): bool(x.get("just_deflected")) for x in t_prev.get("discs", [])}
            n_defl = [x for x in t_cur.get("discs", []) if x.get("just_deflected") and not p_defl.get(int(x["id"]), False)]
            if len(n_defl) < 2:
                continue
            frames = 10 - (i - j_)
            if frames <= 0:
                continue
            so_j = owner_slots(t_cur)
            p_by_sl = {int(p["slot"]): p for p in t_cur["players"]}
            for d1 in n_defl:
                ow1 = so_j.get(int(d1["owner_id"]))
                if ow1 is None or ow1 not in p_by_sl or p_by_sl[ow1].get("state") != "Alive":
                    continue
                dist1 = math.dist(d1["pos"], p_by_sl[ow1]["pos"])
                if dist1 >= 9.0:
                    continue
                for d2 in n_defl:
                    if int(d2["id"]) == int(d1["id"]) or int(d2["owner_id"]) == int(d1["owner_id"]):
                        continue
                    if dist1 < math.dist(d2["pos"], p_by_sl[ow1]["pos"]) and int(d2["id"]) in rec_to_slot:
                        blocked_d.setdefault(ow1, []).append((rec_to_slot[int(d2["id"])], frames))
        for ow_, lst_ in blocked_d.items():
            sim.debug_set_player_fields(ow_, {"deflected_disc_frames": lst_})
    if hist is not None and i > 0 and hasattr(sim, "debug_seed_swing_contacts"):
        was = {int(p["slot"]): p for p in hist[i - 1].get("players", []) if p.get("state") == "Alive"}
        spots = {s_: unity_pos_to_arena_pd(float(p["pos"][0]), float(p["pos"][1]), ad, wu_per_pd=D) for s_, p in was.items()}
        for p in a["players"]:
            s_ = int(p["slot"])
            left = float(p.get("melee_timer", 0) or 0)
            swinging = all(q.get("is_attacking") or q.get("is_disarming") for q in (p, was.get(s_, {})))
            if p["state"] == "Alive" and s_ in was and swinging and float(was[s_].get("melee_timer", 0) or 0) > left:
                sim.debug_seed_swing_contacts(s_, *spots[s_], facing_from_player(was[s_], ad), [(k, *v) for k, v in spots.items() if k != s_])
    return discs


def step_residual(pz: dict, pa: dict, pb: dict, dt: float = 0.016666) -> tuple[tuple[float, float], tuple[float, float]]:
    """(the previous step, what this step has beyond vel*dt), both as the player's own movement:
    a moving floor's carry is taken out, and its turn is applied to the previous step."""
    base, was = pb.get("_carried") or (*pa["pos"][:2], 0.0, 1.0), pa.get("_carried") or pz["pos"]
    own = (pa["pos"][0] - was[0], pa["pos"][1] - was[1])
    return ((own[0] * base[3] - own[1] * base[2], own[0] * base[2] + own[1] * base[3]),
            (pb["pos"][0] - base[0] - pb["vel"][0] * dt, pb["pos"][1] - base[1] - pb["vel"][1] * dt))


def full_step(pz: dict | None, pa: dict, pb: dict, f: float | None) -> bool:
    """A moving player whose step is exactly vel*dt: no frame-time ForgetPreviousTransforms cost it anything."""
    if pz is None or f is None or f >= 0.98 or pz.get("state") != "Alive" or pa.get("state") != "Alive":
        return False
    prev, res = step_residual(pz, pa, pb)
    # After a snap on pa the positions barely moved, but the step taken since that snap is still vel*dt.
    step = max(math.hypot(*prev), math.hypot(*pa["vel"][:2]) * 0.016666)
    return step >= 0.02 and math.hypot(*res) < 2e-4


def detect_silent_snap(pz: dict | None, pa: dict, pb: dict, f: float | None, dt: float = 0.016666) -> bool:
    """The game's AI calls RotateSnapTo (-> ForgetPreviousTransforms) before a throw attempt even
    when PlayerAI.PushButtonDown then refuses the press (PlayerAI.cs:1638-1676, 2063-2067), so no
    input is logged. Its signature in the recording: this tick's step is vel*dt minus
    (1 - interp_factor) of the previous step (r9_LevelMaze t338, exact to ~1e-6 wu)."""
    if pb.get("_step_forgot") is not None and pb.get("is_bot") and "Dead" not in (pa.get("state"), pb.get("state")):
        starts = any(pb.get(k_) and not pa.get(k_) for k_ in ("is_dashing", "is_lunging")) or pb.get("inp", {}).get("af")
        return bool(pb["_step_forgot"]) and not starts
    if f is None or pz is None or not pb.get("is_bot") or pb.get("state") != "Alive" or pa.get("state") != "Alive":
        return False
    if pb.get("_forgot") is False:
        return False
    if pz.get("state") != "Alive" or pb.get("is_dashing") or pb.get("is_lunging") or pa.get("is_lunging"):
        return False
    if "_forgot" in pb:
        return bool(pb["_forgot"])
    if pb.get("_turned"):
        return True
    prev, res = step_residual(pz, pa, pb, dt)
    exp = (-(1.0 - f) * prev[0], -(1.0 - f) * prev[1])
    if math.hypot(*exp) < 4e-4:  # lost in the recording's rounding
        return False
    return math.hypot(*res) > 2e-4 and math.hypot(res[0] - exp[0], res[1] - exp[1]) < 2e-5


def _slerp_step(diff: float, t: float) -> float:
    """slerp_step in geom.rs."""
    h = abs(diff) * 0.5
    if math.cos(h) < 0.95:
        return diff * t
    return math.copysign(2.0 * math.atan2(t * math.sin(h), (1.0 - t) + t * math.cos(h)), diff)


def snap_dir_unity(pb: dict) -> tuple[float, float] | None:
    """Direction the AI snapped to this tick (Unity frame). Player.FixedUpdate then slerps the
    rotation k = fixedDeltaTime * 12 (0.19999) of the way back toward lastInputMove (the stick), so
    invert that: pre = a + (a - b) * k / (1 - k). Matches the thrown disc's throw_dir exactly
    (r1_LevelMaze t141: 132.4 deg, while the post-tick lastInputMove points 19 deg away)."""
    up, lim = pb.get("up"), pb.get("_target") or pb.get("last_input_move")
    if up is None:
        return None
    a = math.atan2(up[1], up[0])
    if pb.get("is_lunging"):
        return (math.cos(a), math.sin(a))
    if "_target" not in pb and pb.get("is_stunned") and pb.get("can_rotate", True) and pb.get("push_dir"):
        # A stunned player slerps toward stunnedDirection = -push_dir instead (Actor.cs:883-897;
        # r9_LevelMaze t119).
        pdir = pb["push_dir"]
        if math.hypot(pdir[0], pdir[1]) > 1e-6:
            lim = (-pdir[0], -pdir[1])
    if not lim or math.hypot(lim[0], lim[1]) < 1e-6 or not pb.get("can_rotate", True):
        return (math.cos(a), math.sin(a))
    bang = math.atan2(lim[1], lim[0])
    k = 0.016666 * 12.0 * float(pb.get("time_scaler", 1.0) or 1.0)
    dlt = (a - bang + math.pi) % (2 * math.pi) - math.pi
    full = dlt / (1.0 - k)
    for _ in range(12):  # Quaternion.Slerp turns a little less than k of the way at small angles
        full = dlt + _slerp_step(full, k)
    pre = a + full - dlt
    return (math.cos(pre), math.sin(pre))


def snap_aim_dir(pa: dict, pb: dict, pz: dict | None = None, f: float | None = None) -> tuple[float, float] | None:
    """The game's bots aim a throw with PlayerAI -> RotateSnapTo(target), which sets lastInputMove
    and the rotation directly and forgets the interpolated transform; the throw then flies along
    that direction (Player.cs:1670). On a throw release tick (or a refused throw attempt,
    detect_silent_snap), return the snapped direction (Unity frame), else None. Controlled players
    (PlayerInput-driven, '_controlled') never call RotateSnapTo before ThrowDisc."""
    if not pb.get("is_bot") or pb.get("_controlled") or pb.get("_sinking"):
        return None
    if "_snap" in pb:
        return pb["_snap"]
    if pb.get("_cb_snap") and not pb.get("is_dashing") and not pb.get("is_lunging"):
        return snap_dir_unity(pb)
    if pb.get("_forgot") is False:
        return None
    inp = pb.get("inp", {})
    released = bool(inp.get("tr")) or (bool(pa.get("inp", {}).get("th")) and not inp.get("th"))
    # A stun/pushback that starts this tick cancels a held throw (th 1 -> 0) without any throw or
    # snap, and the rotation then slerps toward stunnedDirection (r9_LevelMaze t228).
    stun_start = bool(pb.get("is_stunned")) and not bool(pa.get("is_stunned"))
    # pa's timer can read slightly negative at the pushback's end and clamp to 0 (r4_LevelMaze t139).
    push_restart = float(pb.get("push_timer", 0) or 0) > max(float(pa.get("push_timer", 0) or 0), 0.0) + 1e-6
    if stun_start or push_restart:
        # ...unless the AI pressed throw in that same frame: its RotateSnapTo ran in Update before
        # the hit's callbacks, and the forgotten interpolation shows in the step (13_r38_LevelMaze
        # t573: shield broken on the press tick, step = vel*dt - (1 - f) * previous step).
        # (a refused dash press snaps the same way: r44_LevelRooms t192).
        if not ((inp.get("tr") or inp.get("d") or pb.get("_step_forgot")) and detect_silent_snap(pz, pa, pb, f)):
            return None
    if not (released or detect_silent_snap(pz, pa, pb, f)):
        return None
    ld = pb.get("_launch_dir")
    if released and ld is not None:
        # The spawned disc's throw_dir is the snap direction exactly; equal to the previous
        # lastInputMove means the accuracy roll failed and nothing snapped (PlayerAI.cs:1653).
        lim = pa.get("last_input_move")
        if lim and math.hypot(*lim) > 1e-6:
            ll = math.hypot(*lim)
            if abs(lim[0] / ll - ld[0]) < 1e-5 and abs(lim[1] / ll - ld[1]) < 1e-5:
                return None
        return ld
    if released and not pb.get("_forgot") and full_step(pz, pa, pb, f):
        # On a failed accuracy roll PlayerAI.Throw throws along the current facing, no snap.
        return None
    return snap_dir_unity(pb)


def locked_snap_dir(pa: dict, pb: dict) -> tuple[float, float] | None:
    """The AI also calls RotateSnapTo before a dash or throw press that Actor.Dash / ThrowDisc then
    refuses (AI.cs:712-716, Actor.cs:2128) while the player is lunge-locked or stunned. With
    can_rotate False nothing else turns the player, so any facing change is that snap
    (r9_LevelMaze t363: 74.4 -> 12.5 deg, the stick direction)."""
    if not pb.get("is_bot") or pb.get("_controlled") or pb.get("state") != "Alive" or pa.get("state") != "Alive":
        return None
    inp = pb.get("inp", {})
    locked = not pa.get("can_rotate", True) and not pb.get("can_rotate", True)
    if ((pb.get("is_stunned") and pa.get("is_stunned")) or locked) and inp.get("d") and not pa.get("inp", {}).get("d") \
            and pb.get("can_dash", True) and not pb.get("is_dashing"):
        # A stunned bot keeps canDash: AI.Dash (AI.cs:712-716) passes IsDashSafe, snaps to the dash
        # direction and writes it to inputMove (a unit vector, unlike the pathing stick) before
        # Actor.Dash refuses. The stun slerp then turns back, so the facing barely moves
        # (17_r7_LevelMaze t371: 297.13 -> 297.00 deg between steps of -9 and -7 deg). Same for a
        # lunge-locked bot dashing along its own facing: no turn to see, but RotateSnapTo's
        # ForgetPreviousTransforms still pins the position (13_r20_LevelMaze(002039) t150: the
        # record sits at the f = 0.82 interpolated point, 0.073 wu back).
        m = (float(inp.get("mx", 0.0) or 0.0), float(inp.get("my", 0.0) or 0.0))
        ml = math.hypot(*m)
        up = pb.get("up")
        # Lunge-locked: nothing turns the player back, so after the snap the facing IS the dash
        # direction; a press that AI.Dash rejected (IsDashSafe) leaves it elsewhere.
        faces = up is not None and abs(up[0] * m[1] - up[1] * m[0]) < 0.01 * max(ml, 1e-6) and up[0] * m[0] + up[1] * m[1] > 0.0
        if abs(ml - 1.0) < 2e-3 and (pb.get("is_stunned") or faces):
            return (m[0] / ml, m[1] / ml)
    if pa.get("can_rotate", True) or pb.get("can_rotate", True):
        return None
    ua, ub = pa.get("up"), pb.get("up")
    if not ua or not ub:
        return None
    if pb.get("_forgot") is False:
        return None
    turn = math.asin(pb["_carried"][2]) if "_carried" in pb else 0.0  # a turning floor turns its riders
    dang = abs((math.atan2(ub[1], ub[0]) - math.atan2(ua[1], ua[0]) - turn + math.pi) % (2 * math.pi) - math.pi)
    if dang < math.radians(0.05):
        return None
    if (pb.get("is_dashing") and not pa.get("is_dashing")) or pb.get("inp", {}).get("af") \
            or (pb.get("is_lunging") and not pa.get("is_lunging")) \
            or float(pb.get("lunge_timer", 0) or 0) > float(pa.get("lunge_timer", 0) or 0) + 1e-6 \
            or (pb.get("is_attacking") and not pa.get("is_attacking")):
        return None
    return (ub[0], ub[1])


def apply_snap_aim(sim: SimCore, pa: dict, pb: dict, ad: dict, pz: dict | None = None,
                   f: float | None = None) -> None:
    """Give the sim the AI's RotateSnapTo direction for this tick (see snap_aim_dir)."""
    inp = pb.get("inp", {})
    if (inp.get("d") and not (pb.get("is_dashing") and not pa.get("is_dashing"))) or (inp.get("a") and not inp.get("af")):
        # A dash or attack press the game refused still keeps the input buffer from retrying this
        # frame (PlayerInput.cs:220; r31_LevelWasher t1130).
        sim.debug_set_player_fields(int(pb["slot"]), {"refused_press": True})
    if pb.get("is_dashing") and not pa.get("is_dashing"):
        # Actor.inputMove at the dash: the last FixedUpdate's stick, or what the game's AI put there itself.
        dx, dy = unity_vec_to_arena(pb["dash_dir"][0], pb["dash_dir"][1], ad, scale=1.0)
        # a stick below 1e-5 normalizes to zero but still counts as input
        sim.debug_set_player_fields(int(pb["slot"]), {"fixed_move": (dx if dx or dy else 1e-7, dy)})
    lost = pb.get("_step_forgot", pb.get("_rider_lost"))
    if pb.get("is_bot") and (not lost if lost is not None else pb.get("_cb_snap") or full_step(pz, pa, pb, f)):
        # A snap from a trigger callback (AI.Block, AI.Dash) finds the transform at its fixed-step pose: no step lost.
        sim.debug_set_player_fields(int(pb["slot"]), {"snap_raw": True})
    if pb.get("_sinking"):
        return
    d = snap_aim_dir(pa, pb, pz, f)
    if d is None:
        d = None if full_step(pz, pa, pb, f) and pb.get("is_stunned") else locked_snap_dir(pa, pb)
    if d is None:
        return
    ux, uy = unity_vec_to_arena(d[0], d[1], ad, scale=1.0)
    sim.debug_set_player_fields(int(pb["slot"]), {"snap_aim_x": ux, "snap_aim_y": uy})


def is_tap_repress(pa_p: dict, pb_p: dict) -> bool:
    """A throw released and re-pressed within one frame ('tr', 'th' and 'tf' all set); action_for drops th."""
    inp = pb_p.get("inp", {})
    return bool(inp.get("tr") and inp.get("th") and inp.get("tf"))


def is_tap_throw(pa_p: dict, pb_p: dict) -> bool:
    """True when a 1-tick 'tr' pulse (without 'th') represents a real tap-throw rather than a
    stale inputThrowReleased edge rejected by Player.ThrowDisc() (Player.cs:1651, PlayerInput.cs:123).
    Actor.Update() runs CooldownAttack/CooldownStun before Player.Update() handles inputThrowReleased,
    so check post-cooldown state on pb_p (and allow attacks_left > 0 on either pa_p or pb_p since a
    same-tick throw decrements pb_p.attacks_left to 0)."""
    inp = pb_p.get("inp", {})
    if is_tap_repress(pa_p, pb_p):
        return True  # tap and re-press within one frame (r2_LevelMaze t1173); action_for drops th
    if not (inp.get("tr") and not inp.get("th")):
        return False
    if "tf" in inp:
        return bool(inp.get("tf"))
    return (
        not pb_p.get("is_stunned")
        and not pb_p.get("is_lunging")
        and (int(pa_p.get("attacks_left", 1)) > 0 or int(pb_p.get("attacks_left", 0)) > 0)
    )


def _homing_blockers(ad: dict | None) -> list[dict]:
    """Shapes on the obstacle layer for ApplyHoming's line-of-sight Raycast (arena pd): solid walls
    (every stop of a moving wall, conservatively) and breakable props."""
    if ad is None:
        return []
    out = [w.get("shape", w) for w in ad.get("solid_walls", [])]
    out += [p_.get("shape", p_) for p_ in ad.get("breakable_props", [])]
    for mw in ad.get("moving_walls", []):
        base = ad["solid_walls"][mw["wall_index"]]
        base = base.get("shape", base)
        for pos in mw["positions"]:
            sh = dict(base)
            if sh.get("type") == "polygon":
                cx = sum(v["x"] for v in sh["vertices"]) / len(sh["vertices"])
                cy = sum(v["y"] for v in sh["vertices"]) / len(sh["vertices"])
                sh["vertices"] = [{"x": v["x"] - cx + pos["x"], "y": v["y"] - cy + pos["y"]} for v in sh["vertices"]]
            else:
                sh["cx"], sh["cy"] = pos["x"], pos["y"]
            out.append(sh)
    return out


def _los_blocked(a_u: list, b_u: list, ad: dict, blockers: list[dict]) -> bool:
    from bfu_sim.spawn_jitter import _dist_to_shape  # noqa: PLC0415
    ax, ay = unity_pos_to_arena_pd(float(a_u[0]), float(a_u[1]), ad, wu_per_pd=D)
    bx, by = unity_pos_to_arena_pd(float(b_u[0]), float(b_u[1]), ad, wu_per_pd=D)
    n = max(2, int(math.hypot(bx - ax, by - ay) / 0.05))
    for k in range(1, n):
        x, y = ax + (bx - ax) * k / n, ay + (by - ay) * k / n
        if any(_dist_to_shape(x, y, sh) <= 0.0 for sh in blockers):
            return True
    return False


def detect_homing_enabled(ticks: list[dict], ad: dict | None = None) -> bool:
    """Infer MatchSettings.homingEnabled from unbounced, non-spinning Throwing discs passing
    within homingRadius of an enemy in the dot > 0.75 homing cone (Disc.cs:942-979).
    ApplyHoming only pushes with a clear Raycast to the target (Disc.cs:972), so with the arena
    given, a straight flight past a target behind a wall is no evidence (r2_LevelMaze t109).
    Scripted scenarios (physics_tests.py, director.py) record with homing=False."""
    blockers = _homing_blockers(ad)
    homing_votes = 0
    straight_votes = 0
    first_td: dict[int, list[float]] = {}
    for i in range(1, len(ticks)):
        a, b = ticks[i - 1], ticks[i]
        db = {d["id"]: d for d in b.get("discs", [])}
        for d in a.get("discs", []):
            if d.get("movement") != "Throwing" or d.get("just_deflected"):
                continue
            if abs(float(d.get("spin_angle", 0.0))) > 0.5:
                continue
            did = d["id"]
            if did not in first_td:
                first_td[did] = d["throw_dir"]
            dn = db.get(did)
            if not dn or dn.get("movement") != "Throwing":
                continue
            if d["throw_dir"] != first_td[did] or dn["throw_dir"] != first_td[did]:
                continue
            vx, vy = float(d["vel"][0]), float(d["vel"][1])
            vnx, vny = float(dn["vel"][0]), float(dn["vel"][1])
            sp, spn = math.hypot(vx, vy), math.hypot(vnx, vny)
            if sp < 35.0 or spn < 35.0:
                continue
            ux, uy = vx / sp, vy / sp
            ap = float(d.get("aim_power", 0.0))
            best = None
            best_pos = None
            for p in a.get("players", []):
                if p.get("state") != "Alive" or p["id"] == d["owner_id"] or p.get("is_dashing"):
                    continue
                rx, ry = float(p["pos"][0]) - float(d["pos"][0]), float(p["pos"][1]) - float(d["pos"][1])
                dist = math.hypot(rx, ry)
                if 2.0 < dist < 6.5 * (1.0 + ap):
                    proj = (rx * ux + ry * uy) / dist
                    lat = (rx * (-uy) + ry * ux) / dist
                    if proj > 0.78 and abs(lat) > 0.15 and (best is None or dist < best[0]):
                        best = (dist, 1.0 if lat > 0 else -1.0)
                        best_pos = p["pos"]
            if best is not None:
                turn = (vnx * (-uy) + vny * ux) / spn * best[1]
                if turn > 0.015:
                    homing_votes += 1
                elif abs(turn) < 0.005 and not (blockers and _los_blocked(d["pos"], best_pos, ad, blockers)):
                    straight_votes += 1
    if homing_votes + straight_votes == 0:
        return True
    return homing_votes >= straight_votes


def detect_homing_by_sim(sim: SimCore, ticks: list[dict], ad: dict, ctx, max_tests: int = 40) -> bool:
    """MatchSettings.homingEnabled, decided by replaying disc launch ticks one tick each with
    homing on and off: a homed first FixedUpdate (Disc.ApplyHoming, Disc.cs:942-979) is exact
    only with the right setting. The trajectory vote (detect_homing_enabled) misses most homing:
    Disc velocity is clamped back to its old magnitude, and AI throws aim straight at the target.
    With no launch telling them apart: on (the game's default). Leaves the sim's setting unchanged."""
    on_votes = off_votes = tests = 0
    for i in range(1, len(ticks) - 1):
        if tests >= max_tests:
            break
        a, b = ticks[i], ticks[i + 1]
        if a.get("game_state") != "Playing" or b["tick"] != a["tick"] + 1 or "interp_factor" not in b:
            continue
        prev_ids = {d["id"] for d in a.get("discs", [])}
        launches = [d for d in b.get("discs", []) if d["id"] not in prev_ids
                    and str(d.get("spawn_source", "")).startswith("ThrowDisc") and d.get("spawn_tick") == b["tick"]]
        if not launches:
            continue
        tests += 1
        errs = {}
        for hom in (True, False):
            sim.set_homing_enabled(hom)
            loaded = load_window_state(sim, a, ad, ticks, i, ctx)
            act = np.zeros((6, 5), dtype=np.float32)
            for pb in b["players"]:
                pa_p = a["players"][pb["slot"]]
                act[pb["slot"]] = action_for(pa_p, pb, ad)
                if is_tap_throw(pa_p, pb):
                    sim.debug_set_player_fields(pb["slot"], {"prev_throw_hold": True, "tap_repress": is_tap_repress(pa_p, pb)})
                apply_snap_aim(sim, pa_p, pb, ad, ticks[i - 1]["players"][pb["slot"]], b.get("interp_factor"))
            sim.debug_set_step_timing(float(b["interp_factor"]), float(b.get("update_dt_sum", -1.0)))
            sim.step(act)
            snap = sim.get_snapshot()
            known = {slot_ + 1 for slot_, _, _ in loaded}
            slots = owner_slots(b)
            e = 0.0
            for rb in launches:
                ow = slots.get(int(rb["owner_id"]))
                cand = [x for x in snap["boomerangs"] if x["id"] not in known and x["owner_id"] == ow]
                if not cand:
                    e += 99.0
                    continue
                rvx, rvy = unity_vec_to_arena(rb["vel"][0], rb["vel"][1], ad, scale=1.0 / D)
                e += min(math.hypot(x["vx"] - rvx, x["vy"] - rvy) * D for x in cand)
            errs[hom] = e
        if errs[True] < 0.01 and errs[False] > 0.05:
            on_votes += 1
        elif errs[False] < 0.01 and errs[True] > 0.05:
            off_votes += 1
    # Dec 15/17 recordings: 112 launches decide "on", 6 "off" (noise); none decide a file "off".
    return on_votes >= off_votes


def homing_setting(sim: SimCore, ticks: list[dict], ad: dict, ctx) -> bool:
    """Set and return the recording's homing setting (see detect_homing_by_sim)."""
    hom = detect_homing_by_sim(sim, ticks, ad, ctx) if len(ticks) > 2 and "interp_factor" in ticks[1] \
        else detect_homing_enabled(ticks, ad)
    sim.set_homing_enabled(hom)
    ctx.homing = hom  # load_window_state seeds can_home from it
    return hom


def recording_powerups(ticks: list[dict]) -> bool:
    """Powerup books on? Recordings that log `books` and never show one ran without them; the sim
    must not spawn its own (r5_LevelMaze t199: a sim-only dash_through_walls book)."""
    logged = [t["books"] for t in ticks if "books" in t]
    return bool(any(logged)) if logged else True


def action_for(pa: dict, pb: dict, ad: dict) -> list[float]:
    inp = pb.get("inp", {})
    mx, my = unity_vec_to_arena(float(inp.get("mx", 0.0)), float(inp.get("my", 0.0)), ad, scale=1.0)
    dash = atk = 0.0
    if pb.get("is_dashing") and not pa.get("is_dashing"):
        dash = 1.0  # apply_snap_aim gives the direction
    # inp.af marks every recorded attack start (556/556 Dec 15/17 Maze); the is_lunging edge misses a
    # disarm started while the previous lunge flag is still set (r4_LevelMaze t108).
    if inp.get("af") or (pb.get("is_lunging") and not pa.get("is_lunging")) or (pb.get("is_attacking") and not pa.get("is_attacking")):
        mx, my = unity_vec_to_arena(pb["lunge_dir"][0], pb["lunge_dir"][1], ad, scale=1.0)
        atk = 1.0
    th = float(inp.get("th", 0))
    if inp.get("tf") and inp.get("tr") and th:
        # Released and re-pressed within one frame (bots): the throw fired this tick (tf) although
        # th still reads held. Present the release to the sim; the re-press shows on the next tick.
        th = 0.0
    elif inp.get("tr") and th and pa.get("retrieve_charge", 0) > 0 and pb.get("retrieve_charge", 0) == 0:
        # Held in the tick's first frame, let go in its second: the pull is already over (r62_LevelMaze t443).
        th = 0.0
    return [mx, my, th, dash, atk]


def match_discs(real: list[dict], sim: list[dict], ad: dict, slot_of: dict[int, int]) -> tuple[list[tuple[dict, dict]], int]:
    """Pair real and sim discs per owner, nearest first. Returns (pairs, unmatched count)."""
    pairs = []
    left_r: list[dict] = []
    left_s: list[dict] = []
    unowned: list[dict] = []
    by_owner_r, by_owner_s = defaultdict(list), defaultdict(list)
    for d in real:
        if d.get("movement") not in DISC_STATES:
            continue
        if int(d["owner_id"]) in slot_of:
            by_owner_r[slot_of[int(d["owner_id"])]].append(d)
        elif d.get("movement") == "Dropped":
            unowned.append(d)
    for b in sim:
        by_owner_s[int(b["owner_id"])].append(b)
    for o in set(by_owner_r) | set(by_owner_s):
        rs, ss = list(by_owner_r[o]), list(by_owner_s[o])
        while rs and ss:
            best = None
            for r in rs:
                rx, ry = unity_pos_to_arena_pd(r["pos"][0], r["pos"][1], ad, wu_per_pd=D)
                for s in ss:
                    e = math.hypot(s["x"] - rx, s["y"] - ry)
                    if best is None or e < best[0]:
                        best = (e, r, s)
            pairs.append((best[1], best[2]))
            rs.remove(best[1])
            ss.remove(best[2])
        left_r += rs
        left_s += ss
    # Dropped discs whose owner differs between the two (the game clears it on death, the sim
    # keeps it): pair the leftovers by position.
    lr = [d for d in left_r if d.get("movement") == "Dropped"] + unowned
    ls = [b for b in left_s if b.get("state") == "dropped"]
    while lr and ls:
        best = None
        for r in lr:
            rx, ry = unity_pos_to_arena_pd(r["pos"][0], r["pos"][1], ad, wu_per_pd=D)
            for s in ls:
                e = math.hypot(s["x"] - rx, s["y"] - ry)
                if best is None or e < best[0]:
                    best = (e, r, s)
        pairs.append((best[1], best[2]))
        lr.remove(best[1])
        ls.remove(best[2])
    unmatched = len(lr) + len(ls) + len([d for d in left_r if d.get("movement") != "Dropped"]) + len([b for b in left_s if b.get("state") != "dropped"])
    return pairs, unmatched


def run(files: list[str], n: int, stride: int, max_windows: int) -> dict:
    consts = (REPO / "data/game_constants.json").read_text()
    err = {k: [[] for _ in range(n)] for k in ("player_pos", "player_vel", "disc_pos", "disc_vel")}
    disc_miss = [0] * n  # summed over ticks: (real discs + sim discs that found no partner)
    alive_miss = [0] * n
    alive_cases: list[dict] = []  # one-sided deaths, for --deaths
    diverge_at: list[int] = []
    worst: list[tuple[float, str, int, str]] = []
    win_disc60: dict[str, list[float]] = {}  # per-window disc velocity errors at k=60 (for --json diffs)
    win_player90: dict[str, list[float]] = {}  # per-window player velocity errors at k=90
    windows = 0
    for f in files:
        if windows >= max_windows:
            break
        ticks = hold_input_on_death([json.loads(ln) for ln in open(f) if ln.strip()])
        estimate_interp_factors(ticks)
        estimate_keeper_time(ticks)
        ticks = [t for t in ticks if t.get("type", "tick") == "tick"]
        arena = _resolve_optional_arena(str(ticks[0].get("scene", ""))) if ticks else None
        if arena is None:
            continue
        ad = load_arena_dict(arena)
        zones = moving_wall_zones(ad)
        ctx = recording_context(ticks, ad)
        grant_i = next((j for j, t in enumerate(ticks) if any(int(p.get("has_discs", 0)) > 0 for p in t["players"])), 0)
        sim = SimCore(consts, json.dumps(ad), 0, 6, powerups_enabled=recording_powerups(ticks), merged_dash_slash=False)
        no_sim_books(sim)
        homing_setting(sim, ticks, ad, ctx)
        sim.debug_set_continue_after_done(True)
        sim.press_gate = False  # dash / attack are injected on the tick the recording accepted them
        for i in range(0, len(ticks) - n - 1, stride):
            if windows >= max_windows:
                break
            a = ticks[i]
            if a.get("game_state") != "Playing" or not any(p["state"] == "Alive" for p in a["players"]):
                continue
            # Round start: everyone spawns empty-handed and the game hands out discs at the end of
            # the spawn-in (tick ~72). A window loaded before that can't reproduce the grant: skip.
            if i < grant_i:
                continue
            load_window_state(sim, a, ad, ticks, i, ctx)
            windows += 1
            first_div = None
            worst_here = (0.0, "")
            for k in range(n):
                pa, b = ticks[i + k], ticks[i + k + 1]
                act = np.zeros((6, 5), dtype=np.float32)
                for p in b["players"]:
                    pa_p = pa["players"][p["slot"]]
                    act[p["slot"]] = action_for(pa_p, p, ad)
                    # A tap throw (press+release inside one game frame) is logged as a one-tick
                    # "tr" pulse with "th" never set. Mark throw as held on the previous tick so
                    # the sim sees the release this tick, with no charge (aim_power 0).
                    if is_tap_throw(pa_p, p):
                        sim.debug_set_player_fields(p["slot"], {"prev_throw_hold": True, "tap_repress": is_tap_repress(pa_p, p)})
                    apply_snap_aim(sim, pa_p, p, ad, ticks[i + k - 1]["players"][p["slot"]] if i + k >= 1 else None,
                                   interp_of(b))
                snap_pre = sim.get_snapshot()
                ids_before = {int(x["id"]) for x in snap_pre["boomerangs"]}
                set_step_timing(sim, pa, b)
                if "triggers" in b or "disc_fixed_order" in b:
                    pairs_pre, _ = match_discs(pa.get("discs", []), snap_pre["boomerangs"], ad, owner_slots(pa))
                    rec_to_sim = {int(r["id"]): int(s["id"]) for r, s in pairs_pre}
                    apply_recorded_callback_order(sim, b, rec_to_sim, ad)
                sim.step(act)
                adopt_bot_throws(sim, pa, b, ids_before, ad)
                snap = sim.get_snapshot()
                stop = False
                for p in b["players"]:
                    s = p["slot"]
                    sp = snap["players"][s]
                    real_alive = p["state"] == "Alive"
                    # out of play: the real game leaves Alive when a fall starts; the sim keeps
                    # alive=True during the fall with falling=True
                    sim_in_play = bool(sp["alive"]) and not bool(sp.get("falling"))
                    if real_alive != sim_in_play:
                        alive_miss[k] += 1
                        stop = True
                        # how far this player had drifted, and the nearest real disc
                        rpx, rpy = unity_pos_to_arena_pd(p["pos"][0], p["pos"][1], ad, wu_per_pd=D)
                        drift = math.hypot(sp["x"] - rpx, sp["y"] - rpy) * D
                        near = min((math.dist(p["pos"], x["pos"]) for x in b.get("discs", [])
                                    if x.get("movement") != "Dropped"), default=None)
                        alive_cases.append({"file": Path(f).name, "window_tick": a["tick"], "tick": b["tick"],
                                            "k": k + 1, "slot": s, "dies_in": "real" if not real_alive else "sim",
                                            "drift_wu": round(drift, 2),
                                            "nearest_disc_wu": None if near is None else round(near, 2)})
                    if not real_alive or not pa["players"][s]["state"] == "Alive":
                        continue
                    rx, ry = unity_pos_to_arena_pd(p["pos"][0], p["pos"][1], ad, wu_per_pd=D)
                    if in_zone(zones, rx, ry):
                        stop = True
                    e = math.hypot(sp["x"] - rx, sp["y"] - ry) * D
                    rvx, rvy = unity_vec_to_arena(p["vel"][0], p["vel"][1], ad, scale=1.0 / D)
                    err["player_pos"][k].append(e)
                    err["player_vel"][k].append(math.hypot(sp["vx"] - rvx, sp["vy"] - rvy) * D)
                    if k == 89:
                        win_player90.setdefault(f"{Path(f).name}:{a['tick']}", []).append(round(err["player_vel"][k][-1], 3))
                    if e > worst_here[0]:
                        worst_here = (e, f"player slot {s}")
                    if first_div is None and e > DIVERGE_WU:
                        first_div = k + 1
                pairs, miss = match_discs(b.get("discs", []), snap["boomerangs"], ad, owner_slots(b))
                disc_miss[k] += miss
                for r, s in pairs:
                    rx, ry = unity_pos_to_arena_pd(r["pos"][0], r["pos"][1], ad, wu_per_pd=D)
                    e = math.hypot(s["x"] - rx, s["y"] - ry) * D
                    rvx, rvy = unity_vec_to_arena(r["vel"][0], r["vel"][1], ad, scale=1.0 / D)
                    err["disc_pos"][k].append(e)
                    err["disc_vel"][k].append(math.hypot(s["vx"] - rvx, s["vy"] - rvy) * D)
                    if k == 59:
                        win_disc60.setdefault(f"{Path(f).name}:{a['tick']}", []).append(round(err["disc_vel"][k][-1], 3))
                    if e > worst_here[0]:
                        worst_here = (e, f"disc owner {r['owner_id']} ({r['movement']})")
                    if first_div is None and e > DIVERGE_WU:
                        first_div = k + 1
                if stop:
                    break
            diverge_at.append(first_div or n + 1)
            worst.append((worst_here[0], Path(f).name, a["tick"], worst_here[1]))

    def q(xs: list[float], p: float) -> float:
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(len(xs) * p))] if xs else float("nan")

    summary: dict = {"windows": windows, "n": n, "stride": stride, "metrics": {}}
    for name, per in err.items():
        for c in CHECKPOINTS:
            if c <= n and per[c - 1]:
                summary["metrics"][f"{name}@{c}_mean"] = round(sum(per[c - 1]) / len(per[c - 1]), 3)
                summary["metrics"][f"{name}@{c}_p90"] = round(q(per[c - 1], 0.9), 3)
    summary["metrics"]["disc_existence_mismatch_per_window"] = round(sum(disc_miss) / max(1, windows), 3)
    summary["metrics"]["alive_mismatch_per_window"] = round(sum(alive_miss) / max(1, windows), 3)
    summary["metrics"]["median_ticks_to_diverge"] = q(diverge_at, 0.5) if diverge_at else None
    summary["alive_cases"] = alive_cases
    summary["window_disc_vel60"] = win_disc60
    summary["window_player_vel90"] = win_player90
    summary["worst"] = [
        {"err_wu": round(e, 2), "file": fn, "tick": t, "what": w} for e, fn, t, w in sorted(worst, reverse=True)[:15]
    ]
    summary["curves"] = {
        name: [round(sum(per[k]) / len(per[k]), 3) if per[k] else None for k in range(n)] for name, per in err.items()
    }
    return summary


# Metrics where bigger is better; everything else: smaller is better.
HIGHER_IS_BETTER = {"median_ticks_to_diverge"}
TOLERANCE = 0.05  # 5% slack (plus a small absolute floor) before calling it a regression


def compare(cur: dict, base: dict) -> list[str]:
    bad = []
    for k, bv in base["metrics"].items():
        cv = cur["metrics"].get(k)
        if bv is None or cv is None or (isinstance(cv, float) and math.isnan(cv)):
            continue
        slack = max(abs(bv) * TOLERANCE, 0.02)
        worse = cv < bv - slack if k in HIGHER_IS_BETTER else cv > bv + slack
        if worse:
            bad.append(f"{k}: {bv} -> {cv}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--n", type=int, default=90, help="ticks to free-run per window")
    ap.add_argument("--stride", type=int, default=60, help="ticks between window starts")
    ap.add_argument("--max", type=int, default=400, help="max windows")
    ap.add_argument("--json", help="write the full summary (with error curves) here")
    ap.add_argument("--deaths", action="store_true", help="list players who die in only one of real/sim")
    ap.add_argument("--save-baseline", action="store_true", help=f"write metrics to {BASELINE.name}")
    ap.add_argument("--check", action="store_true", help="exit 1 if any metric is worse than the baseline")
    args = ap.parse_args()
    # sorted: --max caps windows, so input order would otherwise change which windows are scored
    files = sorted(args.files) if args.files else sorted(glob.glob(str(REPO / "recordings/*.jsonl")))
    s = run(files, args.n, args.stride, args.max)

    print(f"{s['windows']} windows x {s['n']} ticks (free-run, recorded inputs only)")
    for k, v in s["metrics"].items():
        print(f"  {k:42s} {v}")
    print("worst windows (start here):")
    for w in s["worst"][:8]:
        print(f"  {w['err_wu']:7.2f} wu  {w['file']} tick {w['tick']}  {w['what']}")
    if args.deaths:
        print(f"one-sided deaths ({len(s['alive_cases'])}):")
        for c in s["alive_cases"]:
            print(f"  dies in {c['dies_in']:4s} {c['file']} t{c['tick']} slot {c['slot']} "
                  f"({c['k']} ticks into window t{c['window_tick']}; drift {c['drift_wu']} wu, "
                  f"nearest disc {c['nearest_disc_wu']} wu)")
    if args.json:
        Path(args.json).write_text(json.dumps(s, indent=1))
    if args.save_baseline:
        BASELINE.write_text(json.dumps({k: s[k] for k in ("windows", "n", "stride", "metrics")}, indent=1) + "\n")
        print(f"baseline saved to {BASELINE}")
    if args.check:
        if not BASELINE.exists():
            sys.exit(f"no baseline at {BASELINE}; run with --save-baseline first")
        bad = compare(s, json.loads(BASELINE.read_text()))
        if bad:
            print("REGRESSION vs baseline:\n  " + "\n  ".join(bad))
            sys.exit(1)
        print("OK: no metric worse than baseline")


if __name__ == "__main__":
    main()
