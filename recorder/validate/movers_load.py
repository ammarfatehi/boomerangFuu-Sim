"""Feed recorded moving-part state (full-state files) into the sim: spinners, moving floors, falling floors.

`annotate(ticks, path, ad)` attaches t["_mv"] to each recorded tick; `load(sim, t)` puts that state into
the sim at a window start; `sync_draws(sim, t)` passes on, per step, only what the game drew at random
(a floor's next travel time, the next falling tile and the delay before it). Everything else must come
out of the sim, which is what the harness checks with `compare`.
"""
from __future__ import annotations

import math
import os
import struct
from typing import Any

import powerup_load
from fullstate import FullState, of_class
from training.bridge_obs import unity_pos_to_arena_pd, unity_vec_to_arena
from training.live_geometry import rest_pos, wall_center

D = 1.7556
_PHASE = {"Idle": 0, "Warning": 1, "Falling": 2, "Fallen": 3}


_PATHS = ("MovingObstacleBezier", "MovingObstacleCycling", "MovingObstacleBull")
_FLOORS = ("MovingFloor", "MovingFloorReactive", "MovingFloorAnimationCurve")


def f32(x: float) -> float:
    """The exact float32 behind a shortest-round-trip decimal."""
    return struct.unpack("f", struct.pack("f", x))[0]


def _deg(q: list[float]) -> float:
    return math.degrees(2.0 * math.atan2(q[2], q[3]))


def has_movers(ad: dict[str, Any]) -> bool:
    return bool(ad.get("rotators") or ad.get("moving_floors") or ad.get("falling") or ad.get("path_movers") or ad.get("trap_floors") or ad.get("manholes") or ad.get("turntables"))


def _turned(a: dict[str, Any], b: dict[str, Any], q: dict[str, Any]) -> bool:
    """The facing moved by something other than RotateSmoothlyTo (a fifth of the way to lastRotation per
    step): the only other thing that turns a player is RotateSnapTo."""
    if a["state"] != "Alive" or b["state"] != "Alive" or not q["canRotate"] or q["isLunging"] or b.get("is_dashing") != a.get("is_dashing"):
        return False
    turn = lambda u, v: math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])  # noqa: E731
    was = a["up"][:2]
    if "_carried" in b:
        sn, cs = b["_carried"][2:]
        was = (was[0] * cs - was[1] * sn, was[0] * sn + was[1] * cs)
    k = 0.016666 * 12.0 * float(b.get("time_scaler", 1.0) or 1.0)
    want = turn(was, q["lastRotation"])
    return abs(want) < 3.1 and abs(turn(was, b["up"][:2]) - want * k) > math.radians(0.5)


def _rider_step_forgot(a: dict[str, Any], b: dict[str, Any], q: dict[str, Any], f: float | None) -> bool | None:
    """_step_forgot for a player on a moving floor: compare its own step (the floor's carry taken out) with moveAmount."""
    c = b.get("_carried")
    if c is None:
        return None
    own = b["_own"] = (b["pos"][0] - c[0], b["pos"][1] - c[1])
    was = a.get("_own")
    if was is None or f is None or (1.0 - f) * math.hypot(*was) < 2e-4:
        return None
    lost = math.dist(own, [v * 0.016666 for v in q["moveAmount"]]) / ((1.0 - f) * math.hypot(*was))
    return False if lost < 0.1 else True if 0.9 < lost < 1.1 else None


def _forgot_before_update(p0: Any, p1: Any, q: dict[str, Any], up: list[Any]) -> bool:
    """Actor.Update noted the player at its fixed-step position instead of the interpolated one: a physics
    callback (PlayerAI.Block on a thrown disc) had already called RotateSnapTo that frame."""
    if p0 is None or len(up) != 1 or up[0][4] is None or up[0][4] > 0.97 or q["actorState"] != 0:
        return False
    a, b, seen = p0[3][:2], p1[3][:2], q["positionLastFrame"][:2]
    if not 1e-4 < math.dist(a, b) < 3.0:
        return False
    lerp = [u + (v - u) * up[0][4] for u, v in zip(a, b)]
    return math.dist(seen, b) < 0.1 * math.dist(seen, lerp)


def _step_forgot(a: list[float], q: dict[str, Any]) -> bool | None:
    """Where this tick's move started from: the interpolated position Actor.Update saw (something called
    ForgetPreviousTransforms) or the last fixed step's. None when the two are too close to tell."""
    a, b, seen, mv = a[:2], q["_p"][:2], q["positionLastFrame"][:2], q["moveAmount"]
    if not 2e-3 < math.dist(a, seen) < 3.0:
        return None
    start = [u - v * 0.016666 for u, v in zip(b, mv)]
    return True if math.dist(start, seen) < 3e-4 else False if math.dist(start, a) < 3e-4 else None


def _place_broken(ticks: list[dict[str, Any]], ad: dict[str, Any], floors_at: list[list[float]]) -> None:
    """Older recordings don't say which moving floor a broken crate stood on: find it from where the floors were."""
    to_pos = lambda x, y: unity_pos_to_arena_pd(x, y, ad, wu_per_pd=D)  # noqa: E731
    props = [p["shape"] for p in ad.get("breakable_props", [])]
    known: dict[tuple[float, ...], int] = {}
    for bp in (b for t in ticks for b in t.get("broken_props") or [] if floors_at and "floor" not in b):
        key = tuple(bp["pos"])
        if key not in known:
            best = (0.05, -1)
            for k, f in enumerate(ad.get("moving_floors", [])):
                x, y = rest_pos(ad, {**bp, "floor": k, "floor_at": floors_at[k]}, to_pos)
                best = min([best, *((math.hypot(props[i]["cx"] - x, props[i]["cy"] - y), k) for i in f["props"])])
            known[key] = best[1]
        if known[key] >= 0:
            bp["floor"], bp["floor_at"] = known[key], floors_at[known[key]]


def annotate(ticks: list[dict[str, Any]], path: str, ad: dict[str, Any]) -> bool:
    """False when the arena needs a full-state file and this recording has none."""
    fs_path = path[: -len(".jsonl")] + ".fs.jsonl.gz"
    if not os.path.exists(fs_path):
        return not has_movers(ad)
    fs = FullState(fs_path)
    by_tick = {t["tick"]: t for t in ticks if t.get("type", "tick") == "tick"}
    order: dict[str, list[str]] = {}
    pd = lambda p: unity_pos_to_arena_pd(p[0], p[1], ad, wu_per_pd=D)  # noqa: E731
    rot0 = ad.get("box_rot_deg", 0.0)
    pids = fs.player_ids
    last_p: list[Any] = [None] * len(pids)
    before: list[Any] = [None] * len(pids)
    last_tick = -9
    last_poses: list[Any] | None = None
    floors_at: list[list[float]] | None = None
    for tick, o in fs:
        if floors_at is None:
            # smashed before the first recorded tick (the bull runs from the moment the level loads): never reported
            gone = [{"name": b["_name"], "pos": b["_p"][:2], "floor": -1, "floor_at": None}
                    for b in of_class(o, "DestructableObstacle").values() if b["hitsLeft"] <= 0 and not b["movingFloor"]]
            for t in ticks if gone else []:
                t["broken_props"] = [*(t.get("broken_props") or []), *gone]
            floors_at = [[*f["_p"][:2], _deg(f["_q"])] for f in of_class(o, *_FLOORS).values() if f["_on"]]
            _place_broken(ticks, ad, floors_at)
        t = by_tick.get(tick)
        if t is None:
            continue
        if not order:  # the level's own component order, which the arena lists follow
            order["mo"] = list(of_class(o, "MovingObstacle", "MovingObstacleRollingPin"))
            order["rot"] = [i for i in order["mo"] if o[i]["isRotatingObstacle"] and o[i]["_on"]]
            order["slide"] = [i for i in order["mo"] if not o[i]["isRotatingObstacle"] and o[i]["_on"]]
            order["path"] = [i for i in of_class(o, *_PATHS) if o[i]["_on"]]
            order["trap"] = _by_place(of_class(o, "TrapFloor"), [_middle(ad["floor_shapes"][f["floor"]]) for f in ad.get("trap_floors", [])], pd)
            order["hole"] = _by_place(of_class(o, "Manhole"), [(m["x"], m["y"]) for m in ad.get("manholes", [])], pd)
            order["tk"] = list(of_class(o, "TimeKeeper"))
            order["floor"] = [i for i in of_class(o, *_FLOORS) if o[i]["_on"]]
            order["tile"] = [i for i in of_class(o, "FallingFloor") if o[i]["_on"]]
            order["level"] = list(of_class(o, "Level", "LevelTutorial"))
            order["tr_floor"] = [o[i]["_tr"] for i in order["floor"]]
        mv: dict[str, Any] = {"keeper": o[order["tk"][0]]["timeCounter"]}
        slot_of = {int(pid): s for s, pid in enumerate(pids)}
        mv["rot"] = [dict(q=o[i]["_q"], dur=o[i]["rotatingDur"], vel=o[i]["angularVelocityAcceleration"], pos=o[i]["posIndex"],
                          cw=bool(o[i]["isRotatingClockwise"]), owner=slot_of.get(o[i]["moveOwner"])) for i in order["rot"] if i in o]
        now = o[order["tk"][0]]["timeCounter"]
        mv["slide"] = []
        for i, wd in zip(order["slide"], ad.get("moving_walls", [])):
            w = o[i]
            n, k1, rev = len(wd["positions"]), w["posIndex"], bool(w["reverse"])
            k0 = (k1 + (1 if rev else -1)) % n  # ToggleTargetPosition: startPos is the stop it was heading for
            stop = lambda k: (wd["positions"][k]["x"], wd["positions"][k]["y"])  # noqa: E731, B023
            state = ("Static", "Moving", "PreMoving", "SpringPausing")[w["movementState"]]
            mv["slide"].append(dict(pos=wall_center(ad, int(wd["mo"]), *pd(w["_p"])), state=state, pct=w["movePercent"], start=stop(k0), target=stop(k1), k=k1, rev=rev,
                                    since=f32(now) - f32(w["toggleTimestamp"]), vel=unity_vec_to_arena(*w["velocity"], ad, scale=1.0 / D),
                                    back=bool(w["isSpringingBack"]), owner=slot_of.get(w["moveOwner"])))
        mv["floor"] = []
        for i, fd in zip(order["floor"], ad.get("moving_floors", [])):
            f = o[i]
            # startPos/targetPos are in the parent's frame; the stops give the same points in arena units
            n = len(fd["stops"])
            k1 = f["posIndex"]
            react = fd.get("reactive")
            k0 = (k1 + (1 if react and f["reverse"] else -1)) % n
            s, e = list(fd["stops"][k0]), list(fd["stops"][k1])
            if not react or fd["use_rotations"]:
                s[2], e[2] = f["startRot"], f["targetRot"]
            mv["floor"].append(dict(pose=[*pd(f["_p"]), _deg(f["_q"]) - fd.get("parent_deg", 0.0) if fd["use_rotations"] else fd["rot_deg"]], pos=k1, start=s, target=e, pct=f["movePercent"], dur=f["moveDur"],
                                    new=f["newMoveDur"], vel=unity_vec_to_arena(*f["velocity"], ad, scale=1.0 / D),
                                    switch=(f["movementState"], bool(f["reverse"]), bool(f["isSpringingBack"]), f32(now) - f32(f["toggleTimestamp"]),
                                            slot_of.get(f["moveOwner"])) if react else None))
        mv["path"] = []
        for i, p in zip(order["path"], ad.get("path_movers", [])):
            m = o[i]
            bull = [m["speedSlowdown"], m["targetTurn"], m["desiredTurn"], m["turnVelocity"], m["directionTimer"]] if p.get("bull") else None
            mv["path"].append(dict(pose=[*pd(m["_p"]), _deg(m["_q"]) - rot0], t=m.get("t", m["movePercent"]) or 0.0,
                                   vel=unity_vec_to_arena(*m["velocity"], ad, scale=1.0 / D), bull=bull))
        mv["turn"] = [next(v["angle"][2] for v in of_class(o, "AutoRotate").values() if math.dist(pd(v["_p"]), (f["x"], f["y"])) < 0.05)
                      for f in ad.get("turntables", [])]
        mv["trap"] = [(int(v["fallState"]), float(v[("fallTimer", "warningTimer", "fallTimer", "respawnTimer", "risingTimer")[v["fallState"]]]),
                       v["fallState"] in (0, 1) or (v["fallState"] == 4 and bool(v["risingSolidThresholdReached"]))) for v in (o[i] for i in order["trap"])]
        mv["hole"] = [(f32(now) - f32(o[i]["entryTimestamp"]), f32(now) - f32(o[i]["exitTimestamp"])) for i in order["hole"]]
        if order["hole"]:
            at = {int(i): k for k, i in enumerate(order["hole"])}
            holes = [o[i]["_p"][:2] for i in order["hole"]]
            # the game has already forgotten which one a player came out of: it is the one next to them
            near = lambda q: min(range(len(holes)), key=lambda k: math.dist(holes[k], q["_p"][:2]))  # noqa: E731, B023
            mv["in_hole"] = [(1, at.get(q["enteredManhole"], 0), q["enteringManholeTimer"]) if q and q["isEnteringManhole"]
                             else (2, near(q), q["exitingManholeTimer"]) if q and q["isExitingManhole"] else (0, 0, 0.0)
                             for q in (o.get(p) for p in pids)]
        if ad.get("falling") and order["level"]:
            lv = o[order["level"][0]]
            tiles = []
            for i in order["tile"]:
                st = o[i]["fallState"]
                tiles.append((int(st), o[i]["warningTimer"] if st == 1 else o[i]["fallTimer"]))
            mv["fall"] = dict(active=bool(lv["isFallingApart"]), timer=lv["fallingApartTimer"], tiles=tiles)
        mv["pf"] = [{r: o[p][r] for r in (*PLAYER_FIELDS, *_PLAYER_LOAD) if r in o[p]} | {"_state": o[p]["actorState"]} if p in o else None for p in pids]
        mv["df"] = {int(i): {r: d[r] for r in _DISC_LOAD if r in d} for i, d in of_class(o, "Disc").items() if d["_on"]}
        mv["rng"] = fs.row.get("rng")
        mv["decoys"] = {slot_of.get(d["owner"]): {k: d[k] for k in powerup_load.DECOY_KEYS} for d in of_class(o, "Decoy").values()
                        if d["_on"] and d["actorState"] != 1}
        mv["late_af"] = [s for s, q in enumerate(t["players"]) if q.get("inp", {}).get("af") and fs.row["up"]
                         and not any(u[5][s] and int(u[5][s][2]) & 2 for u in fs.row["up"])]
        mv["mag"] = [math.hypot(*q["inputMove"]) if q else 0.0 for q in (o.get(p) for p in pids)]
        par = {tr: k for k, tr in enumerate(order["tr_floor"])}
        mv["ride"] = [par.get(o[p]["_par"], -1) if p in o else -1 for p in pids]
        mv["disc_ride"] = {int(i): par.get(d["_par"], -1) for i, d in of_class(o, "Disc").items()}
        t["_mv"] = mv
        # Actor.RotateSnapTo: InterpolatedTransform's index flips every fixed step, and going 1 -> 1
        # means ForgetPreviousTransforms reset it in between. Nothing but a snap (or a dash / lunge,
        # which the sim does itself) sets lastInputMove to anything other than the stick.
        if "it" not in order:
            tr_it = {o[i]["_tr"]: i for i in of_class(o, "InterpolatedTransform")}
            order["it"] = [tr_it.get(o[p]["_tr"], "") if p in o else "" for p in pids]
        now_p = [(o[k]["m_newTransformIndex"], list(o[p]["lastInputMove"]), o[p]["_par"], list(o[p]["_p"])) if p in o and k in o else None
                 for p, k in zip(pids, order["it"])]
        for s, (was, is_) in enumerate(zip(last_p, now_p)):
            row = t["players"][s] if s < len(t["players"]) else None
            if was is None or is_ is None or row is None or last_tick != tick - 1:
                continue
            if was[0] == 1:
                # a teleport forgets the transforms too (Actor.cs:1384): that is no RotateSnapTo
                row["_forgot"] = is_[0] == 1 and math.dist(was[3][:2], is_[3][:2]) < 3.0
            row["_rides"] = mv["ride"][s] >= 0
            row["_cb_snap"] = mv["ride"][s] < 0 and is_[0] == 1 and _forgot_before_update(before[s], was, o[pids[s]], fs.row["up"])
            q = o[pids[s]]
            dash_start = q["dashTimer"] < 0.02 if row.get("is_dashing") else False
            busy = dash_start or row.get("is_lunging") or row.get("inp", {}).get("af")
            if math.dist(q["inputMove"], is_[1]) > 1e-5 and is_[1] != was[1] and not busy and math.hypot(*is_[1]) > 0.5:
                row["_snap"] = tuple(is_[1])
        for s, h in enumerate(mv.get("in_hole", [])):
            if h and h[0] == 1 and s < len(t["players"]):
                t["players"][s]["_sinking"] = True  # drawn into a manhole: neither a step nor a snap (Actor.cs:672)
        before, last_p, last_tick = last_p, now_p, tick
        # What the floor underfoot did to each rider this tick, in wu: detect_silent_snap needs the rest.
        poses = [(o[i]["_p"][0], o[i]["_p"][1], _deg(o[i]["_q"])) if i in o else None for i in order["floor"]]
        prev_t = by_tick.get(tick - 1)
        if last_poses is not None and prev_t is not None:
            for s, r in enumerate(mv["ride"]):
                if r < 0 or poses[r] is None or last_poses[r] is None or s >= len(prev_t["players"]):
                    continue
                (ox, oy, oa), (nx, ny, na) = last_poses[r], poses[r]
                sn, cs = math.sin(math.radians(na - oa)), math.cos(math.radians(na - oa))
                px, py = prev_t["players"][s]["pos"][:2]
                dx, dy = px - ox, py - oy
                t["players"][s]["_carried"] = (nx + dx * cs - dy * sn, ny + dx * sn + dy * cs, sn, cs)
        last_poses = poses
        if prev_t is not None:
            for s, p in enumerate(pids):
                if s < len(t["players"]) and s < len(prev_t["players"]) and p in o:
                    if mv["ride"][s] < 0:
                        t["players"][s]["_step_forgot"] = _step_forgot(prev_t["players"][s]["pos"], o[p])
                    else:
                        t["players"][s]["_rider_lost"] = _rider_step_forgot(prev_t["players"][s], t["players"][s], o[p], t.get("interp_factor"))
                    t["players"][s]["_target"] = o[p]["lastRotation"]
                    t["players"][s]["_turned"] = _turned(prev_t["players"][s], t["players"][s], o[p])
    for t, u in zip(ticks, ticks[1:]):
        if "_mv" in t and "_mv" in u:
            t["_mv"]["next"] = {k: u["_mv"][k] for k in ("path", "in_hole") if k in u["_mv"]}
    # the order tiles will drop in: known only by looking ahead
    if ad.get("falling"):
        seq: list[int] = []
        prev = None
        rows = [t for t in ticks if "_mv" in t and "fall" in t["_mv"]]
        for t in rows:
            cur = t["_mv"]["fall"]["tiles"]
            if prev:
                new = [k for k in range(len(cur)) if cur[k][0] != 0 and prev[k][0] == 0]
                seq += new
            prev = cur
        first = rows[0]["_mv"]["fall"]["tiles"] if rows else []
        gone = {k for k, c in enumerate(first) if c[0] != 0}
        rest = [k for k in range(len(first)) if k not in gone and k not in seq]
        full = rest + seq[::-1]  # next to drop is last
        for t in rows:
            idle = {k for k, c in enumerate(t["_mv"]["fall"]["tiles"]) if c[0] == 0}
            t["_mv"]["fall"]["playlist"] = [k for k in full if k in idle]
    del rot0
    return True


def _middle(s: dict[str, Any]) -> tuple[float, float]:
    if "cx" in s:
        return s["cx"], s["cy"]
    p = [(q["x"], q["y"]) if isinstance(q, dict) else q for q in s["points"]]
    return (min(q[0] for q in p) + max(q[0] for q in p)) / 2, (min(q[1] for q in p) + max(q[1] for q in p)) / 2


def _by_place(objs: dict[str, dict[str, Any]], places: list[tuple[float, float]], pd: Any) -> list[str]:
    """The recorded object standing at each of the arena's places."""
    out = []
    for at in places:
        if not objs:
            raise SystemExit("recorded before the map had loaded")
        d, k = min((math.dist(pd(o["_p"]), at), k) for k, o in objs.items())
        if d > 0.3:
            raise SystemExit(f"nothing recorded at {at} (nearest {d:.2f} off)")
        out.append(k)
    return out


# recorded field -> (sim get_player_state key, scale real -> sim, tolerance)
PLAYER_FIELDS = {
    "lungeCooldownTimer": ("lunge_lock_timer", 1.0, 2e-4), "attackCooldownTimer": ("slash_cd", 1.0, 2e-4),
    "lungeTimer": ("lunge_timer", 1.0, 2e-4), "dashCooldownTimer": ("dash_cd", 1.0, 2e-4), "pushTimer": ("push_timer", 1.0, 2e-4),
    "pushStrength": ("push_strength", 1.0 / D, 0.5), "aimTimer": ("charge_timer", 1.0, 2e-4), "aimMoveLag": ("aim_move_lag", 1.0, 1e-3),
    "slideFactor": ("slide_factor", 1.0, 1e-3), "drag": ("drag", 1.0, 1e-3), "retrieveCharge": ("retrieve_charge", 1.0, 1e-3),
    "canWalk": ("can_walk", 1, 0), "canRotate": ("can_rotate", 1, 0), "canDash": ("can_dash", 1, 0), "isLunging": ("is_lunging", 1, 0),
    "attacksLeft": ("attacks_left", 1, 0), "disarmsLeft": ("disarms_left", 1, 0), "_hasDiscs": ("boomerangs_held", 1, 0),
    "_isDisarmed": ("disarmed", 1, 0), "fallsSaved": ("falls_saved", 1, 0), "outOfBoundsTimer": (None, 1, 0),
}


_PLAYER_LOAD = ("stopDashOnHazards", "stopLungeOnHazards", "pushDuration", "pushDirection", "stunTimer", "pushStunDuration", "_isStunned", "stunnedDirection", "lastInputMove",
                "lastRotation", "meleeTimer", "canUseTeleportal", "currentDashAmt", "_isAiming", "velocityStored", "killer", "killerTimer",
                "fallTimer", "fallDuration", "justBecomeVulernable", *powerup_load.PLAYER_KEYS)
_DISC_LOAD = ("_velocityStored", "freeStrength", "throwStrength", "throwTimer", "returnTimer", "returnDirection",
              "homingRadius", "canHome", "canBePickedUp", "canCollideWithOwner", "projectileStartedDropped", "wasJustDeflected",
              "wasJustDeflectedTimer", "orbitTimer", "orbitIsCharged", "canUseTeleportal", *powerup_load.DISC_KEYS)


def load_exact(sim: Any, mv: dict[str, Any], ad: dict[str, Any], disc_slots: dict[int, int]) -> None:
    """Replace what the window loader had to estimate from the plain recording with the recorded values."""
    vec = lambda v, k=1.0: unity_vec_to_arena(v[0], v[1], ad, scale=k)  # noqa: E731
    for s, f in enumerate(mv["pf"]):
        if f is None or f["_state"] == 1:  # ActorState.Dead
            continue
        q: dict[str, Any] = {k: float(f[r]) for r, k in (
            ("lungeCooldownTimer", "lunge_lock_timer"), ("attackCooldownTimer", "slash_cd"), ("lungeTimer", "lunge_timer"),
            ("dashCooldownTimer", "dash_cd"), ("aimTimer", "charge_timer"), ("aimMoveLag", "aim_move_lag"),
            ("slideFactor", "slide_factor"), ("retrieveCharge", "retrieve_charge"), ("pushTimer", "push_timer"),
            ("pushDuration", "push_duration"))}
        q["push_strength"] = f["pushStrength"] / D
        q["push_dir_x"], q["push_dir_y"] = vec(f["pushDirection"])
        q["last_rot_x"], q["last_rot_y"] = vec(f["lastRotation"])
        q["vs_x"], q["vs_y"] = vec(f["velocityStored"], 1.0 / D)
        q["current_dash_amt"] = f["currentDashAmt"] / D
        q["falls_saved"] = int(f["fallsSaved"])
        q["just_vulnerable"] = int(f["justBecomeVulernable"])
        if f["_isStunned"]:
            q["stun_clock"] = (f["stunTimer"], f["pushStunDuration"])
            q["stunned_dir_x"], q["stunned_dir_y"] = vec(f["stunnedDirection"])
        if f["_state"] == 2:
            q["is_falling"], q["fall_timer"], q["fall_duration"] = True, f["fallTimer"], f["fallDuration"]
        q["input_mag"] = mv["mag"][s]
        q["stop_dash_on_hazards"] = bool(f["stopDashOnHazards"])
        q["stop_lunge_on_hazards"] = bool(f["stopLungeOnHazards"])
        # slash_cd alone would derive attacksLeft = 0 for a player cooling with a swing left (two discs)
        q["attacks_left"], q["disarms_left"] = int(f["attacksLeft"]), int(f["disarmsLeft"])
        sim.debug_set_player_fields(s, q)
    for did, slot in disc_slots.items():
        d = mv["df"].get(did)
        if d is None:
            continue
        q = {"free_strength": d["freeStrength"] / D, "throw_strength": d["throwStrength"] / D, "homing_radius": d["homingRadius"] / D,
             "throw_timer": d["throwTimer"], "return_timer": d["returnTimer"], "can_home": bool(d["canHome"]),
             "can_be_picked_up": bool(d["canBePickedUp"]), "can_collide_with_owner": bool(d["canCollideWithOwner"]),
             "projectile_started_dropped": bool(d["projectileStartedDropped"]), "was_just_deflected": bool(d["wasJustDeflected"]),
             "was_just_deflected_timer": d["wasJustDeflectedTimer"], "orbit_timer": d["orbitTimer"], "orbit_is_charged": bool(d["orbitIsCharged"])}
        q["vs_x"], q["vs_y"] = vec(d["_velocityStored"], 1.0 / D)
        q["return_dir_x"], q["return_dir_y"] = vec(d["returnDirection"])
        sim.debug_patch_boomerang(slot, q)


def feed_stale_dirs(sim: Any, a: dict[str, Any], b: dict[str, Any], ad: dict[str, Any]) -> None:
    """A pooled disc starts with the returnDirection of its previous flight: pass on that of each new disc."""
    if "_mv" not in b or "_mv" not in a:
        return
    minis = {int(d["id"]) for d in b.get("discs", []) if d.get("is_mini")}  # powerup_load.adopt_minis
    new = [i for i in b["_mv"]["df"] if i not in a["_mv"]["df"] and i not in minis]
    own = {int(d["id"]): int(d.get("owner_id", -1)) for d in b.get("discs", [])}
    sim.debug_set_stale_return_dirs([tuple(unity_vec_to_arena(*b["_mv"]["df"][i]["returnDirection"], ad, scale=1.0))
                                     for i in sorted(new, key=lambda i: own.get(i, 99))])


def field_diffs(sim: Any, t: dict[str, Any]) -> list[str]:
    """Internal player state that disagrees with recorded tick t, as "slotN field real sim"."""
    out = []
    for s, f in enumerate((t.get("_mv") or {}).get("pf", [])):
        if f is None or f["_state"] != 0:
            continue
        st = sim.get_player_state(s)
        if not st["alive"]:
            continue
        for r, (k, sc, tol) in PLAYER_FIELDS.items():
            if k is None or r not in f or k not in st:
                continue
            a, b = float(f[r]) * sc, float(st[k])
            if r.endswith("Timer") and a <= 0 and b <= 0:
                continue
            if abs(a - b) > tol:
                out.append(f"slot{s} {r} {a:.5g} {b:.5g}")
    return out


def _rel_q(q: list[float], ref_deg: float) -> tuple[float, float]:
    """(z, w) of the turn from the arena's stored pose to q."""
    h = math.atan2(q[2], q[3]) - math.radians(ref_deg) / 2
    return math.sin(h), math.cos(h)


def rotator_refs(ad: dict[str, Any]) -> list[float]:
    return [r.get("rot_deg", 0.0) for r in ad.get("rotators", [])]


def load(sim: Any, t: dict[str, Any], ad: dict[str, Any], disc_slots: dict[int, int] | None = None,
         prev: dict[str, Any] | None = None) -> None:
    mv = t.get("_mv")
    if mv is None:
        return
    sim.debug_set_keeper_time(mv["keeper"])
    load_exact(sim, mv, ad, disc_slots or {})
    for i, (r, ref) in enumerate(zip(mv["rot"], rotator_refs(ad))):
        sim.debug_set_rotator(i, _rel_q(r["q"], ref), r["dur"], r["vel"], r["pos"], r["cw"], r["owner"])
    for i, w in enumerate(mv["slide"]):
        sim.debug_set_moving_wall(i, *w["pos"], w["state"], w["pct"], w["start"], w["target"], w["k"], w["rev"], w["since"], w["vel"])
        sim.debug_set_wall_spring(i, w["back"], w["owner"])
    for i, f in enumerate(mv["floor"]):
        sim.debug_set_floor(i, f["pose"], f["pos"], f["start"], f["target"], f["pct"], f["dur"], f["new"], f["vel"])
        if f["switch"]:
            sim.debug_set_floor_switch(i, *f["switch"])
    for i, p in enumerate(mv["path"]):
        sim.debug_set_path_mover(i, p["pose"], p["t"], p["vel"], p["bull"])
    if mv["turn"]:
        sim.debug_set_turntables(mv["turn"])
    if mv["trap"]:
        sim.debug_set_trap_floors(mv["trap"])
    if mv["hole"]:
        sim.debug_set_manholes(mv["hole"])
        for s, h in enumerate(mv["in_hole"]):
            sim.debug_set_player_fields(s, {"manhole": h})
    _next_draws(sim, mv)
    if "fall" in mv:
        f = mv["fall"]
        sim.debug_set_falling(f["active"], f["timer"], f["playlist"], f["tiles"])
    if mv["floor"]:
        for s, r in enumerate(mv["ride"]):
            sim.debug_set_player_fields(s, {"floor": r})
        for did, slot in (disc_slots or {}).items():
            sim.debug_set_boomerang_floor(slot, mv["disc_ride"].get(did, -1))
    if mv["floor"] or mv["trap"]:
        at: list[tuple[float, float] | None] = [None] * 6
        for p in (prev or t)["players"]:
            at[int(p["slot"])] = unity_pos_to_arena_pd(p["pos"][0], p["pos"][1], ad, wu_per_pd=D)
        sim.debug_seed_floor_touch(at)


def _bull_draw(a: list[float], b: list[float], smooth: float = 0.5, dt: float = 0.016666) -> float:
    """The turn the bull drew during a -> b. When it is near the edge the game overwrites the draw in the same
    step, but SmoothDamp had already used it: solve its velocity for the target."""
    w = 2.0 / smooth
    x = w * dt
    e = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x**3)
    return max(-1.0, min(1.0, a[1] - ((a[3] - b[3] / e) / (w * dt) - a[3]) / w))


def _next_draws(sim: Any, mv: dict[str, Any]) -> None:
    """What the game draws at random during the next tick: the bull's new turn, the manhole a player comes up."""
    nxt = mv.get("next") or {}
    for i, p in enumerate(nxt.get("path", [])):
        if p["bull"]:
            sim.debug_set_bull_draw(i, _bull_draw(mv["path"][i]["bull"], p["bull"]))
    for s, h in enumerate(nxt.get("in_hole", [])):
        sim.debug_set_player_fields(s, {"manhole_draw": h[1] if h[0] == 2 else None})


def sync_draws(sim: Any, t: dict[str, Any]) -> None:
    """After a step that should have reached recorded tick t."""
    mv = t.get("_mv")
    if mv is None:
        return
    for i, f in enumerate(mv["floor"]):
        sim.debug_set_floor_dur(i, f["new"])
    _next_draws(sim, mv)
    if "fall" in mv:
        f = mv["fall"]
        sim.debug_set_falling(f["active"], f["timer"], f["playlist"], [])


def compare(snap: dict[str, Any], t: dict[str, Any], ad: dict[str, Any], tol_wu: float = 0.02) -> list[tuple[str, str]]:
    """Moving parts whose sim pose disagrees with recorded tick t."""
    mv = t.get("_mv")
    out: list[tuple[str, str]] = []
    if mv is None:
        return out
    for i, (r, ref) in enumerate(zip(mv["rot"], rotator_refs(ad))):
        z, w = _rel_q(r["q"], ref)
        d = snap["rotators"][i]["angle"] - 2 * math.atan2(z, w)
        d = (d + math.pi) % (2 * math.pi) - math.pi
        if abs(d) > 2e-4:
            out.append(("rotator", f"rotator{i} off {math.degrees(d):.3f} deg"))
    for i, f in enumerate(mv["floor"]):
        s = snap["moving_floors"][i]
        d = math.hypot(s["x"] - f["pose"][0], s["y"] - f["pose"][1]) * D
        a = s["angle"] - math.radians(f["pose"][2] - ad["moving_floors"][i]["rot_deg"])
        a = (a + math.pi) % (2 * math.pi) - math.pi
        if d > tol_wu or abs(a) > 1e-3:
            out.append(("floor", f"floor{i} off {d:.3f} wu, {math.degrees(a):.3f} deg"))
    for i, (r, s) in enumerate(zip(mv["path"], snap.get("path_movers", []))):
        d = math.hypot(s["x"] - r["pose"][0], s["y"] - r["pose"][1]) * D
        a = (s["angle"] - math.radians(r["pose"][2] - ad["path_movers"][i]["rot_deg"]) + math.pi) % (2 * math.pi) - math.pi
        if d > tol_wu or abs(a) > 1e-3:
            out.append(("path", f"path{i} off {d:.4f} wu, {math.degrees(a):.3f} deg"))
    for k, (r, s) in enumerate(zip(mv["turn"], snap.get("turntables", []))):
        if abs(r - s) > 5e-3:
            out.append(("turn", f"turntable{k} real {r:.4f} sim {s:.4f}"))
    for k, (r, s) in enumerate(zip(mv["trap"], snap.get("trap_floors", []))):
        if r[0] != s[0] or abs(r[1] - s[1]) > 2e-3:
            out.append(("trap", f"trap{k} real {r} sim {s}"))
            break
    for s, h in enumerate(mv.get("in_hole", [])):
        g = snap["players"][s].get("manhole", (0, 0.0, 0))
        if h[0] != g[0] or (h[0] and h[1] != g[2]):
            out.append(("manhole", f"slot{s} real {h} sim {g}"))
    if "fall" in mv:
        for k, (r, s) in enumerate(zip(mv["fall"]["tiles"], snap["falling_tiles"])):
            if r[0] != s[0]:
                out.append(("tile", f"tile{k} real {r} sim {s}"))
                break
    return out
