"""Powerup state for the replay windows: what a full-state recording knows about each player's and
disc's powers is loaded at the start of a window, and pickups, random numbers and the presses the
plain tick loader cannot see are fed on the way."""
from __future__ import annotations

import json
import math
from typing import Any

NAMES = {0x2: "MoveFaster", 0x4: "DashThroughWalls", 0x8: "ReverseInputs", 0x10: "Shield", 0x20: "ExplosiveDisc",
         0x40: "MultiDisc", 0x80: "TeleportDisc", 0x100: "FireDisc", 0x200: "ExtraDisc", 0x400: "SlimeDisc",
         0x800: "Disguise", 0x1000: "TimeImmune", 0x2000: "ControlledDisc", 0x4000: "ShrinkingBounds",
         0x8000: "Decoy", 0x10000: "DrillDisc"}
WALLS, D = 0x4, 1.7556  # D: wu per pd
SHIELD, EXPLOSIVE, TELEPORT, FIRE, SLIME, REVERSE = 0x10, 0x20, 0x80, 0x100, 0x400, 0x8
PLAYER_KEYS = ("activePowerup", "powerupTimer", "miniDiscsCollected", "miniDiscsRequired", "isOnFire", "burnTimer", "burnDuration",
               "_isSlimed", "isSlimeTiming", "slimeTimer", "_isFrozen", "freezeTimer", "chipTimer", "pendingDiscs", "dashForce", "_colOn")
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
