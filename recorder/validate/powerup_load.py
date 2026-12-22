"""Powerup state for the replay windows: what a full-state recording knows about each player's and
disc's powers is loaded at the start of a window, and pickups, random numbers and the presses the
plain tick loader cannot see are fed on the way."""
from __future__ import annotations

import json
import math
from typing import Any

from training.bridge_obs import unity_pos_to_arena_pd, unity_vec_to_arena

NAMES = {0x2: "MoveFaster", 0x4: "DashThroughWalls", 0x8: "ReverseInputs", 0x10: "Shield", 0x20: "ExplosiveDisc",
         0x40: "MultiDisc", 0x80: "TeleportDisc", 0x100: "FireDisc", 0x200: "ExtraDisc", 0x400: "SlimeDisc",
         0x800: "Disguise", 0x1000: "TimeImmune", 0x2000: "ControlledDisc", 0x4000: "ShrinkingBounds",
         0x8000: "Decoy", 0x10000: "DrillDisc"}
WALLS, D = 0x4, 1.7556  # D: wu per pd
SHIELD, EXPLOSIVE, TELEPORT, FIRE, SLIME, REVERSE = 0x10, 0x20, 0x80, 0x100, 0x400, 0x8
PLAYER_KEYS = ("activePowerup", "powerupTimer", "miniDiscsCollected", "miniDiscsRequired", "isOnFire", "burnTimer", "burnDuration",
               "_isSlimed", "isSlimeTiming", "slimeTimer", "_isFrozen", "freezeTimer", "chipTimer", "pendingDiscs", "dashForce", "_colOn",
               "hasCreatedDecoy", "_isDisguised", "disguiseTimer")
DECOY_KEYS = ("_p", "_q", "velocity", "velocityStored", "actorState", "_isStunned", "stunTimer", "pushStunDuration", "stunnedDirection",
              "canWalk", "canDash", "canRotate", "_isDashing", "fallTimer", "fallDuration", "slideFactor", "drag", "inputMove",
              "lastInputMove", "lastRotation", "dashTimer", "dashDuration", "dashCooldownTimer", "dashForce", "dashDirection",
              "currentDashAmt", "stopDashOnHazards", "pushDuration", "pushDirection", "pushTimer", "pushStrength", "isOutOfBounds",
              "outOfBoundsTimer", "activePowerup", "timeScaler")
DISC_KEYS = ("discPowerup", "canBeControlled", "controlledFactor", "isDrilling", "disableDrillingInFreeMovement", "isBurning",
             "isSliming", "fireDistance", "slimeDistance")
CLEAR_TICKS = 75  # an explosion and its frame-timed blast are over by then


def mask(p: dict[str, Any]) -> int:
    return int(p.get("active_powerups_mask") or 0)


def used(ticks: list[dict[str, Any]]) -> bool:
    return any(mask(p) & ~SHIELD for t in ticks for p in t["players"])


def starts(ticks: list[dict[str, Any]], nominal: range, n: int) -> list[int]:
    """Window starts moved on to the next tick whose state is all recorded: no live explosion, explosive disc or
    disc about to respawn. A `lab` command that placed the players starts the count afresh."""
    if not used(ticks):
        return list(nominal)
    busy = -10**9
    ok = []
    for i, t in enumerate(ticks):
        if any(d.get("explosive") for d in t.get("discs", [])):
            busy = i
        waits = any(f and f.get("pendingDiscs") for f in (t.get("_mv") or {}).get("pf") or [])
        ok.append(i - busy > CLEAR_TICKS and not waits)
    lab = 0
    for i in range(1, len(ticks)):
        far = sum(math.dist(p["pos"][:2], q["pos"][:2]) > 3.0 and p["state"] == q["state"] == "Alive"
                  for p, q in zip(ticks[i]["players"], ticks[i - 1]["players"]))
        lab = i if far >= 3 else lab
    out: list[int] = []
    if lab:
        nominal = range(lab, nominal.stop, nominal.step)
    for i in nominal:
        j = max(i, out[-1] + 1 if out else 0)
        while j < min(i + nominal.step, len(ticks) - n - 1) and not ok[j]:
            j += 1
        if j < len(ticks) - n - 1 and ok[j] and j < i + nominal.step:
            out.append(j)
    return out


def cells_known(prev: tuple[int, bool] | None, ticks: list[dict[str, Any]], i: int) -> bool:
    """Ice cells (4 s) are not recorded: the sim's own ones carry over from a window that ended clean here."""
    if prev is not None and prev == (i, True):
        return True
    return not any(mask(p) & SLIME for t in ticks[max(0, i - 260) : i + 1] for p in t["players"])


def load(sim: Any, t: dict[str, Any], discs: list[tuple[int, int, int]], cells: list[Any]) -> None:
    pf, df = (t.get("_mv") or {}).get("pf"), (t.get("_mv") or {}).get("df") or {}
    if pf is None:
        return
    players: list[Any] = [None] * 6
    for p in t["players"]:
        s, m = int(p["slot"]), mask(p)
        f = pf[s] or {}
        names = [n for b, n in NAMES.items() if m & b and b != SHIELD]
        players[s] = {"active": names, "history": names[-3:], "shielded": bool(p.get("is_shielded"))}
        if m & REVERSE:
            players[s]["reverse_timer"] = float(f.get("powerupTimer", 0.0))
        if "dashForce" in f:
            # _colOn 0x80: the insidesCollider, on for the length of a DashThroughWalls dash
            sim.debug_set_player_fields(s, {"dash_force": float(f["dashForce"]) / D,
                                            "phasing_wall": bool(m & WALLS and int(f["_colOn"]) & 0x80)})
        if "_isDisguised" in f:
            sim.debug_set_player_fields(s, {"is_disguised": bool(f["_isDisguised"]), "disguise_timer": float(f["disguiseTimer"])})
        if "slimeTimer" in f:
            sim.debug_set_player_fields(s, {
                "slimed": bool(f["_isSlimed"]), "slime_timing": bool(f["isSlimeTiming"]), "slime_timer": float(f["slimeTimer"]),
                "frozen": bool(f["_isFrozen"]), "freeze_timer": float(f["freezeTimer"]), "chip_timer": float(f["chipTimer"]),
                "minis_collected": int(f["miniDiscsCollected"]), "minis_required": int(f["miniDiscsRequired"])})
    sim.set_powerup_state_json(json.dumps({"persist": False, "available": [], "players": players}))
    ice = [(c[0], c[1], c[3], c[4]) for c in cells if c[2] == 2]
    if ice:
        sim.debug_set_cells(ice, 2)
    recorded = {int(d["id"]): d for d in t.get("discs", [])}
    for slot, rid, _ in discs:
        d = df.get(rid)
        if d is None or "discPowerup" not in d:
            continue
        q = {"disc_powerup": int(d["discPowerup"]) & ~SHIELD, "can_be_controlled": bool(d["canBeControlled"]),
             "controlled_factor": float(d["controlledFactor"]), "is_drilling": bool(d["isDrilling"]),
             "disable_drill_free": bool(d["disableDrillingInFreeMovement"]), "is_burning": bool(d["isBurning"]),
             "is_sliming": bool(d["isSliming"]), "fire_distance": float(d["fireDistance"]), "slime_distance": float(d["slimeDistance"])}
        if recorded.get(rid, {}).get("movement") == "Controlled":
            q["state"] = "controlled"
        sim.set_boomerang_state(slot, q)


def load_decoys(sim: Any, t: dict[str, Any], prev: dict[str, Any] | None, ad: dict[str, Any]) -> None:
    mv = t.get("_mv") or {}
    if "decoys" not in mv:
        return
    vec = lambda v, k=1.0: unity_vec_to_arena(v[0], v[1], ad, scale=k)  # noqa: E731
    pos = lambda v: unity_pos_to_arena_pd(v[0], v[1], ad, wu_per_pd=D)  # noqa: E731
    before = ((prev or {}).get("_mv") or {}).get("decoys") or {}
    for s, f in enumerate(mv["pf"]):
        d = mv["decoys"].get(s)
        made = bool((f or {}).get("hasCreatedDecoy"))
        if d is None:
            sim.debug_set_decoy(s, made)
            continue
        turn = 2.0 * math.atan2(d["_q"][2], d["_q"][3])
        up = vec((-math.sin(turn), math.cos(turn)))
        x, y = pos(d["_p"])
        px, py = pos(before[s]["_p"]) if s in before else (x, y)
        q: dict[str, Any] = {"x": x, "y": y, "prev_x": px, "prev_y": py, "prev_ride": (px, py), "facing": math.atan2(up[1], up[0]),
                             "time_scaler": float(d["timeScaler"]), "boomerangs_held": 0}
        for r, k, v in (("velocity", "v", 1 / D), ("velocityStored", "vs_", 1 / D), ("lastInputMove", "last_input_", 1.0),
                        ("lastRotation", "last_rot_", 1.0), ("dashDirection", "dash_dir_", 1.0), ("pushDirection", "push_dir_", 1.0)):
            q[k + "x"], q[k + "y"] = vec(d[r], v)
        for r, k, v in (("dashTimer", "dash_timer", 1.0), ("dashDuration", "dash_total_duration", 1.0), ("dashCooldownTimer", "dash_cd", 1.0),
                        ("dashForce", "dash_force", 1 / D), ("currentDashAmt", "current_dash_amt", 1 / D), ("slideFactor", "slide_factor", 1.0),
                        ("drag", "drag", 1.0), ("pushDuration", "push_duration", 1.0), ("pushTimer", "push_timer", 1.0),
                        ("pushStrength", "push_strength", 1 / D)):
            q[k] = float(d[r]) * v
        for r, k in (("_isDashing", "dashing"), ("canWalk", "can_walk"), ("canRotate", "can_rotate"), ("canDash", "can_dash"),
                     ("stopDashOnHazards", "stop_dash_on_hazards")):
            q[k] = bool(d[r])
        if d["_isStunned"]:
            left = float(d["pushStunDuration"]) - float(d["stunTimer"])
            q["stun_timer"], q["stun_over"] = (left, False) if left > 0 else (1e-7, True)
            q["stunned_dir_x"], q["stunned_dir_y"] = vec(d["stunnedDirection"])
        if d["actorState"] == 2:
            q["is_falling"], q["fall_timer"], q["fall_duration"] = True, float(d["fallTimer"]), float(d["fallDuration"])
        if d["isOutOfBounds"]:
            q["oob_timer"] = 3.0 - float(d["outOfBoundsTimer"])
        sim.debug_set_decoy(s, True, bool(int(d["activePowerup"]) & 0x2), q)


def feed_decoys(sim: Any, ticks: list[dict[str, Any]], i: int, ad: dict[str, Any]) -> None:
    """Before the step to ticks[i]. The decoy's walk is its bot's choice: its stick and its dashes come from the
    recording. So does the frame its owner's death takes it: 0.333 s of the PC's clock are 20 to 22 frames."""
    b = ticks[i]
    for s, d in ((b.get("_mv") or {}).get("decoys") or {}).items():
        new = d["_isDashing"] and float(d["dashTimer"]) < 0.0168
        dash = unity_vec_to_arena(*d["dashDirection"], ad, scale=1.0) if new else None
        dead_s = None if b["players"][s]["state"] == "Alive" or ticks[i - 1]["players"][s]["state"] == "Alive" else 0.0
        sim.debug_feed_decoy(s, *unity_vec_to_arena(*d["inputMove"], ad, scale=1.0), dash, dead_s)
    for s in set((ticks[i - 1].get("_mv") or {}).get("decoys") or {}) - set((b.get("_mv") or {}).get("decoys") or {}):
        if all(t["players"][s]["state"] == "Dead" for t in ticks[max(0, i - 19) : i]):
            sim.debug_feed_decoy(s, 0.0, 0.0, None, 1.0)


def compare(snap: dict[str, Any], b: dict[str, Any], ad: dict[str, Any], tol_wu: float = 0.05) -> list[tuple[str, str]]:
    mv = b.get("_mv") or {}
    if "decoys" not in mv:
        return []
    out = []
    mine = {int(d["owner_id"]): d for d in snap.get("decoys", [])}
    for s in sorted(set(mine) ^ set(mv["decoys"])):
        out.append(("decoy_life", f"decoy of slot{s}: {'only in the sim' if s in mine else 'gone from the sim'}"))
    for s in sorted(set(mine) & set(mv["decoys"])):
        x, y = unity_pos_to_arena_pd(*mv["decoys"][s]["_p"][:2], ad, wu_per_pd=D)
        off = math.dist((x, y), (mine[s]["x"], mine[s]["y"])) * D
        if off > tol_wu:
            out.append(("decoy_pos", f"decoy of slot{s} off {off:.3f} wu"))
    for s, f in enumerate(mv["pf"]):
        if f and f["_state"] == 0 and snap["players"][s]["alive"] and "_isDisguised" in f and bool(f["_isDisguised"]) != snap["players"][s]["disguised"]:
            out.append(("disguise", f"slot{s} real {bool(f['_isDisguised'])}"))
    return out


def feed(sim: Any, pa: dict[str, Any], b: dict[str, Any], act: Any) -> None:
    """Before the step pa -> b."""
    rng = (pa.get("_mv") or {}).get("rng")
    if rng and any(mask(p) for p in pa["players"]):
        sim.set_powerup_state_json(json.dumps({"persist": False, "available": [], "round": {"rng": list(rng)}}))
    pf = (pa.get("_mv") or {}).get("pf") or [None] * 6
    for p in b["players"]:
        s = int(p["slot"])
        q = pa["players"][s]
        m = mask(q)
        new = mask(p) & ~m
        if new:
            for bit, name in NAMES.items():
                if new & bit:
                    sim.debug_grant_powerup(s, name)
            # a fourth power pushes out the oldest one, and the order they came in is not recorded
            names = [n for b_, n in NAMES.items() if mask(p) & b_ and b_ != SHIELD]
            names.sort(key=lambda n: any(new & b_ and NAMES[b_] == n for b_ in NAMES))
            row: list[Any] = [None] * 6
            row[s] = {"active": names, "history": names[-3:], "shielded": bool(mask(p) & SHIELD)}
            sim.set_powerup_state_json(json.dumps({"persist": False, "available": [], "players": row}))
        if m & REVERSE and (act[s][3] or act[s][4]):  # the recorded dash / lunge direction is the flipped one
            act[s][0] *= -1
            act[s][1] *= -1
        if m & TELEPORT and p["state"] == q["state"] == "Alive" and math.dist(p["pos"][:2], q["pos"][:2]) > 3.0:
            act[s][3] = 1.0  # a game bot calls Player.Teleport directly
            sim.debug_set_player_fields(s, {"force_teleport": True})
        if (pf[s] or {}).get("_isFrozen"):  # presses chip the ice; the dash / slash they ask for is refused
            act[s][3] = float(bool(p["inp"]["d"]) and not q["inp"]["d"])
            act[s][4] = float(bool(p["inp"]["a"]) and not q["inp"]["a"])


def adopt_minis(sim: Any, a: dict[str, Any], b: dict[str, Any], boomerangs: list[dict[str, Any]], to_arena: Any) -> None:
    """After the step a -> b: a mini disc comes out of the game's pool with the spin of the throw it last flew
    and the returnDirection of that flight (SpawnMiniDisc sets neither), so each new one gets its recorded ones."""
    before = {int(d["id"]) for d in a.get("discs", [])}
    free = [s for s in boomerangs if s["is_mini"]]
    for r in b.get("discs", []):
        if not r.get("is_mini") or int(r["id"]) in before:
            continue
        v = to_arena(r["vel"])
        mine = [s for s in free if s["owner_id"] == int(r["owner_id"]) - 1]
        if not mine:
            continue
        s = min(mine, key=lambda s: math.dist(v, (s["vx"], s["vy"])))
        free.remove(s)
        q = {"spin_angle_deg": float(r["spin_angle"])}
        full = ((b.get("_mv") or {}).get("df") or {}).get(int(r["id"]))
        if full and "returnDirection" in full:
            q["return_dir_x"], q["return_dir_y"] = to_arena([v * D for v in full["returnDirection"]])
        sim.set_boomerang_state(int(s["slot"]), q)
