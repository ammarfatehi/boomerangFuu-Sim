"""One-step parity of sim_core vs real-game recordings.

For each recorded tick pair (a -> b): load every player's real state from `a` into
SimCore, apply the inputs recorded on `b`, step once, compare against `b`.
Errors are reported in real game units, bucketed by what the player was doing.

Usage: python recorder/validate/sim_core_parity.py [recordings/*.jsonl] [--json out.json]
"""
from __future__ import annotations

import argparse, glob, json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from bfu_sim._sim_core import SimCore

D = 1.7556  # real units per player diameter
REPO = Path(__file__).resolve().parents[2]
SCENE_TO_ARENA = {"LevelRooms": "rooms", "LevelEnclosed": None, "LevelMaze": None}
FAR = 1000.0


def facing_from_rot_z(rot_z: float) -> float:
    r = math.radians(rot_z)
    return math.atan2(math.cos(r), -math.sin(r))  # transform.up = (-sin, cos)


def bucket(pa: dict, pb: dict) -> str:
    def any_(k):
        return pa[k] or pb[k]
    if pb["is_dashing"] and not pa["is_dashing"]:
        return "dash_start"
    if any_("is_dashing"):
        return "dash"
    if pb["push_timer"] > pa["push_timer"] + 1e-4:
        return f"push_start_{pb['push_timer']:.2f}"  # by duration = trigger source
    if pa["push_timer"] > 0 or pb["push_timer"] > 0 or any_("is_stunned"):
        return "pushback"
    if pb["is_lunging"] and not pa["is_lunging"]:
        return "slash_start"
    if pa["lunge_timer"] > 0:
        return "slash_lunge"
    if any_("is_lunging") or any_("is_attacking"):
        return "slash_coast"
    if any_("is_aiming") or pb["retrieve_charge"] > 0:
        return "aim"
    if pb["slide_factor"] < 1:
        return "slide"
    return "walk"


def remaining_flag_time(ticks: list[dict], flag: str) -> list[list[float]]:
    """Seconds until players[i][flag] next becomes false, per tick (0 if already false)."""
    out = [[0.0] * 6 for _ in ticks]
    for i in range(6):
        run = 0
        for t in range(len(ticks) - 1, -1, -1):
            pl = ticks[t]["players"]
            run = run + 1 if i < len(pl) and pl[i][flag] else 0
            # (run - 0.5) ticks: recorded fixed_dt is rounded (0.01667 > 1/60), so a whole
            # number of ticks would leave a few microseconds and keep the flag on a tick too long.
            out[t][i] = max(run - 0.5, 0.0) / 60.0
    return out


DISC_STATES = ("Throwing", "Returning", "Free", "Dropped")
DISC_THROW_FORCE = 190.0 / 1.7556 * 0.6 * 0.0 + 0.0  # set from constants in run()
WALK, UNARMED, DRAG_K = 200.0, 230.0, 1.0 - 11.0 / 60.0


def push_fields(ev, timer: float) -> dict:
    if ev is None or timer <= 0:
        return {"push_timer": 0.0, "push_duration": 0.0, "push_strength": 0.0, "push_dir_x": 0.0, "push_dir_y": 0.0}
    dur, sx, sy = ev
    mag = math.hypot(sx, sy)
    return {"push_timer": timer, "push_duration": dur, "push_strength": mag / D,
            "push_dir_x": sx / mag if mag else 0.0, "push_dir_y": sy / mag if mag else 0.0}


def infer_push_state(ticks: list[dict], disarmed_by_tick: list[list[bool]]) -> tuple[dict, set]:
    """Per (tick, slot): push state in game units. Uses recorded push_* fields when present
    (new recorder); otherwise infers strength*dir for each push event from its first clean
    tick. Returns (state, fit_ticks) - fit ticks are excluded from scoring."""
    state: dict = {}
    fit: set = set()
    dt = 1.0 / 60.0
    for i in range(6):
        event = None  # (duration, sx, sy)
        for t in range(len(ticks) - 1):
            pa, pb = ticks[t]["players"][i], ticks[t + 1]["players"][i]
            if pa["push_timer"] <= 0:
                event = None
                continue
            if "push_strength" in pa:
                event = (pa["push_duration"], pa["push_dir"][0] * pa["push_strength"], pa["push_dir"][1] * pa["push_strength"])
            else:
                prev = ticks[t - 1]["players"][i]["push_timer"] if t > 0 else 0.0
                if event is None or pa["push_timer"] > prev + 1e-4:  # new push started
                    event = [pa["push_timer"], None, None]
                if event[1] is None and not any(pa[k] or pb[k] for k in ("is_dashing", "is_lunging")) and pa["state"] == "Alive":
                    w = 0.0
                    if pb["can_walk"] and not pb["is_stunned"]:
                        w = UNARMED if disarmed_by_tick[t][i] else WALK
                    u = (pb["inp"]["mx"], pb["inp"]["my"])
                    frac = pa["push_timer"] / event[0]
                    if frac > 0.05:
                        r = [pb["vel"][j] / DRAG_K - pa["vel"][j] - u[j] * w * dt for j in (0, 1)]
                        event[1], event[2] = r[0] / (frac * dt * dt), r[1] / (frac * dt * dt)
                        fit.add((t, i))
            if event is not None and event[1] is not None:
                state[(t, i)] = tuple(event)
    return state, fit


def run(files: list[str], dump: str | None = None) -> dict:
    global DISC_THROW_FORCE
    consts = (REPO / "data/game_constants.json").read_text()
    DISC_THROW_FORCE = json.loads(consts)["boomerang"]["recall_acceleration"] * 0.6  # sim disc_throw_force()
    sims: dict[str, SimCore] = {}
    errs: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    skipped = defaultdict(int)
    worst: list[tuple[float, str]] = []
    for f in files:
        ticks = [json.loads(l) for l in open(f)]
        scene = ticks[0]["scene"]
        arena = SCENE_TO_ARENA.get(scene)
        if arena is None:
            skipped[scene] += len(ticks)
            continue
        if arena not in sims:
            sims[arena] = SimCore(consts, (REPO / f"data/arenas/{arena}.json").read_text(), 0, 6)
        sim = sims[arena]
        # Game timers that are counted in Update (frame time) or count UP don't map onto
        # sim_core's count-down timers; derive the remaining time by look-ahead instead.
        stun_left = remaining_flag_time(ticks, "is_stunned")
        lunge_left = remaining_flag_time(ticks, "is_lunging")
        invuln_left = remaining_flag_time(ticks, "is_invulnerable")
        # Dash start (pos, pre-dash velocity) for each dashing tick: the game decides
        # stopDashOnHazards from these in Dash().
        dash_from = [[None] * 6 for _ in ticks]
        for i in range(6):
            cur = None
            for t in range(1, len(ticks)):
                p0, p1 = ticks[t - 1]["players"][i], ticks[t]["players"][i]
                if p1["is_dashing"] and not p0["is_dashing"]:
                    cur = (p0["pos"][0] / D, p0["pos"][1] / D, p0["vel"][0] / D, p0["vel"][1] / D)
                if p1["is_dashing"] or not p1["can_walk"]:
                    dash_from[t][i] = cur
                else:
                    cur = None
        disarmed = [False] * 6  # replays Player.IsDisarmed (older recordings don't log it)
        disarmed_by_tick = []
        for a in ticks:
            for p in a["players"]:
                if "is_disarmed" in p:
                    disarmed[p["slot"]] = p["is_disarmed"]
                elif p["has_discs"] > 0 or p["is_spawning"]:
                    disarmed[p["slot"]] = False
            for d in a.get("discs", []):
                o = d["owner_id"]
                if d["movement"] == "Free" and 0 <= o < 6 and a["players"][o]["has_discs"] == 0 and "is_disarmed" not in a["players"][o]:
                    disarmed[o] = True
            disarmed_by_tick.append(list(disarmed))
        push_state, push_fit = infer_push_state(ticks, disarmed_by_tick)
        for ti, (a, b) in enumerate(zip(ticks, ticks[1:])):
            if a["game_state"] != "Playing":
                continue
            sim.reset(0)
            sim.debug_clear_boomerangs()
            pa_list, pb_list = a["players"], b["players"]
            act = np.zeros((6, 5), dtype=np.float32)
            for i in range(6):
                if i >= len(pa_list) or pa_list[i]["state"] != "Alive":
                    sim.debug_set_player_kinematics(i, FAR + 10 * i, FAR, 0, 0, 0, 0, False)
                    continue
                pa, pb = pa_list[i], pb_list[i]
                sim.debug_set_player_kinematics(
                    i, pa["pos"][0] / D, pa["pos"][1] / D, pa["vel"][0] / D, pa["vel"][1] / D,
                    facing_from_rot_z(pa["rot_z"]), pa["has_discs"], True, disarmed_by_tick[ti][i])
                sim.debug_set_player_fields(i, {
                    "dashing": pa["is_dashing"],
                    "dash_timer": pa["dash_timer"],
                    "dash_total_duration": 0.2,  # Actor.dashDuration
                    "dash_force": 660.0 / D,  # Actor.dashSpeed
                    "dash_dir_x": pa["dash_dir"][0],
                    "dash_dir_y": pa["dash_dir"][1],
                    "dash_cd": pa["dash_cd"],
                    # canWalk/canRotate are toggled in Update (between physics ticks), so the
                    # value in effect during tick b's FixedUpdate is the one recorded at b.
                    "can_walk": pb["can_walk"],
                    "can_rotate": pb["can_rotate"],
                    "stun_timer": stun_left[ti][i],
                    "retrieve_charge": pa["retrieve_charge"],
                    "prev_throw_hold": bool(pa["inp"]["th"]),
                    "lunge_timer": pa["lunge_timer"],
                    "lunge_dir_x": pa["lunge_dir"][0],
                    "lunge_dir_y": pa["lunge_dir"][1],
                    "lunge_lock_timer": lunge_left[ti][i],
                    # Attack() needs attacksLeft>0 (armed) or disarmsLeft>0 (unarmed); both are
                    # re-armed in Update after the cooldown, so they can lag attack_cd by a frame.
                    "slash_cd": max(pa["attack_cd"], 0.025 if (pa["attacks_left"] if pa["has_discs"] > 0 else pa["disarms_left"]) == 0 else 0.0),
                    "invuln_timer": invuln_left[ti][i],
                    **({"dash_hazard_from": dash_from[ti][i]} if dash_from[ti][i] else {}),
                    # Attack in progress: IsAttacking (armed) / IsDisarming (unarmed) while
                    # meleeTimer (attackDuration 0.2s) runs. Targets already being pushed were
                    # hit earlier in this attack (OnTriggerEnter fires once) - pre-mask them.
                    "slashing": bool(pa["is_attacking"] or pa["is_disarming"]) and pa["melee_timer"] > 0,
                    "slash_phase_timer": max(0.0, 0.2 - pa["melee_timer"]),
                    "slash_total_duration": 0.5,
                    "slash_hit_players_mask": sum(1 << j for j, q in enumerate(pa_list) if q["push_timer"] > 0 or q["state"] != "Alive"),
                    "vs_x": pa["vel_stored"][0] / D,
                    "vs_y": pa["vel_stored"][1] / D,
                    **push_fields(push_state.get((ti, i)), pa["push_timer"]),
                })
                inp = pb["inp"]
                # Dash()/Attack() run in Update, so a press takes effect on the tick where the
                # game actually starts the dash/lunge (often one tick after it's logged). Apply
                # presses exactly there; their timing is frame-rate dependent in the real game.
                mx, my, dash = inp["mx"], inp["my"], 0
                if pb["is_dashing"] and not pa["is_dashing"]:
                    # Dash() runs in Update, so it may see this tick's or the previous tick's
                    # stick depending on frame interleaving (48/15 split in data), and bots can
                    # call Dash() with no logged input. Feed the realized direction instead.
                    mx, my, dash = pb["dash_dir"][0], pb["dash_dir"][1], 1
                atk = 0
                if pb["is_lunging"] and not pa["is_lunging"]:
                    # Attack() also runs in Update; feed the realized lunge direction.
                    mx, my, atk = pb["lunge_dir"][0], pb["lunge_dir"][1], 1
                act[i] = [mx, my, inp["th"], dash, atk]
            disc_slots = []
            for slot, dd in enumerate(d for d in a.get("discs", []) if d["movement"] in DISC_STATES and 0 <= d["owner_id"] < 6):
                sim.debug_set_boomerang(slot, dd["owner_id"], dd["movement"], {
                    "x": dd["pos"][0] / D, "y": dd["pos"][1] / D,
                    "vx": dd["vel"][0] / D, "vy": dd["vel"][1] / D,
                    "throw_dir_x": dd["throw_dir"][0], "throw_dir_y": dd["throw_dir"][1],
                    "throw_timer": dd["throw_timer"], "throw_duration": dd["throw_dur"],
                    "throw_strength": DISC_THROW_FORCE * (1.0 + dd["aim_power"]),
                    "return_timer": dd["return_timer"], "speed_limit": dd["speed_limit"] / D,
                    "aim_power": dd["aim_power"], "is_spinning": dd["is_spinning"],
                    "spin_angle_deg": dd["spin_angle"], "spin_timer": dd["spin_timer"],
                    "can_collide_with_owner": dd["can_collide_owner"],
                })
                disc_slots.append(dd["id"])
            sim.step(act)
            full = sim.get_snapshot()
            snap = full["players"]
            real_b = {d["id"]: d for d in b.get("discs", [])}
            sim_b = {bb["slot"]: bb for bb in full["boomerangs"]}
            for slot, did in enumerate(disc_slots):
                rd, sd = real_b.get(did), sim_b.get(slot)
                if rd is None or sd is None or rd["movement"] not in DISC_STATES:
                    continue  # caught / destroyed - outcome checked separately
                da = next(d for d in a["discs"] if d["id"] == did)
                k = "disc_" + da["movement"].lower() + ("" if da["movement"] == rd["movement"] else "_to_" + rd["movement"].lower())
                pe = math.hypot(sd["x"] * D - rd["pos"][0], sd["y"] * D - rd["pos"][1])
                ve = math.hypot(sd["vx"] * D - rd["vel"][0], sd["vy"] * D - rd["vel"][1])
                errs[k]["pos"].append(pe)
                errs[k]["vel"].append(ve)
                if k == dump:
                    worst.append((pe + ve * 0.01, f"{Path(f).name} t{b['tick']} disc {did} pos_err={pe:.2f} vel_err={ve:.2f} | real {da['movement']}->{rd['movement']} a.pos={da['pos']} a.vel={da['vel']} -> b.pos={rd['pos']} b.vel={rd['vel']} | sim {sd['state']} pos=[{sd['x']*D:.3f}, {sd['y']*D:.3f}] vel=[{sd['vx']*D:.3f}, {sd['vy']*D:.3f}] | tt {da['throw_timer']} rt {da['return_timer']} ap {da['aim_power']} spin {da['is_spinning']} {da['spin_angle']}"))
            for i, (pa, pb) in enumerate(zip(pa_list, pb_list)):
                if pa["state"] != "Alive" or pb["state"] != "Alive" or pb["is_spawning"]:
                    continue
                s = snap[i]
                pe = math.hypot(s["x"] * D - pb["pos"][0], s["y"] * D - pb["pos"][1])
                ve = math.hypot(s["vx"] * D - pb["vel"][0], s["vy"] * D - pb["vel"][1])
                k = "push_fit" if (ti, i) in push_fit else bucket(pa, pb)
                errs[k]["pos"].append(pe)
                errs[k]["vel"].append(ve)
                if k == (dump or "walk"):
                    worst.append((pe + ve * 0.01, (
                        f"{Path(f).name} t{b['tick']} s{i} pos_err={pe:.2f} vel_err={ve:.2f} | "
                        f"real a.pos={pa['pos']} a.vel={pa['vel']} -> b.pos={pb['pos']} b.vel={pb['vel']} | "
                        f"sim pos=[{s['x']*D:.3f}, {s['y']*D:.3f}] vel=[{s['vx']*D:.3f}, {s['vy']*D:.3f}] | "
                        f"dash_timer {pa['dash_timer']}->{pb['dash_timer']} dashing {pa['is_dashing']}->{pb['is_dashing']} "
                        f"push {pb['push_timer']} stun {pb['is_stunned']} inp {pb['inp']}")))
    report = {"skipped_ticks_no_arena": dict(skipped), "buckets": {}}
    for k, d in sorted(errs.items()):
        report["buckets"][k] = {
            "n": len(d["pos"]),
            **{f"{m}_p{q}": round(float(np.percentile(d[m], q)), 4) for m in ("pos", "vel") for q in (50, 90, 99)},
        }
    report["worst"] = [w for _, w in sorted(worst, key=lambda x: -x[0])[:10]]
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--json")
    ap.add_argument("--dump", help="bucket whose worst cases to print (default walk)")
    args = ap.parse_args()
    files = args.files or sorted(glob.glob(str(REPO / "recordings/*.jsonl")))
    rep = run(files, args.dump)
    print(f"{'bucket':10} {'n':>7} {'pos p50':>9} {'p90':>8} {'p99':>8} {'vel p50':>9} {'p90':>8} {'p99':>8}")
    for k, r in rep["buckets"].items():
        print(f"{k:10} {r['n']:>7} {r['pos_p50']:>9} {r['pos_p90']:>8} {r['pos_p99']:>8} {r['vel_p50']:>9} {r['vel_p90']:>8} {r['vel_p99']:>8}")
    print("skipped (no arena):", rep["skipped_ticks_no_arena"])
    for w in rep["worst"][: 10 if args.dump else 3]:
        print("  worst:", w)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    sys.exit(main())
