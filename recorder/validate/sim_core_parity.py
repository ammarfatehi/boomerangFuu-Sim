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
    if any_("is_lunging") or any_("is_attacking"):
        return "slash"
    if pa["push_timer"] > 0 or pb["push_timer"] > 0 or any_("is_stunned"):
        return "pushback"
    if any_("is_aiming") or pb["retrieve_charge"] > 0:
        return "aim"
    if pb["slide_factor"] < 1:
        return "slide"
    return "walk"


def run(files: list[str], dump: str | None = None) -> dict:
    consts = (REPO / "data/game_constants.json").read_text()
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
        # Game stunTimer counts UP and persists; sim_core stun_timer counts DOWN (>0 = stunned).
        # Remaining stun = ticks until is_stunned clears (look-ahead), in seconds.
        stun_left = [[0.0] * 6 for _ in ticks]
        for i in range(6):
            run = 0
            for t in range(len(ticks) - 1, -1, -1):
                pl = ticks[t]["players"]
                run = run + 1 if i < len(pl) and pl[i]["is_stunned"] else 0
                stun_left[t][i] = run * ticks[t]["fixed_dt"]
        disarmed = [False] * 6  # replays Player.IsDisarmed (not recorded directly)
        for ti, (a, b) in enumerate(zip(ticks, ticks[1:])):
            for p in a["players"]:
                if p["has_discs"] > 0 or p["is_spawning"]:
                    disarmed[p["slot"]] = False
            for d in a.get("discs", []):
                o = d["owner_id"]
                if d["movement"] == "Free" and 0 <= o < 6 and a["players"][o]["has_discs"] == 0:
                    disarmed[o] = True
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
                    facing_from_rot_z(pa["rot_z"]), pa["has_discs"], True, disarmed[i])
                sim.debug_set_player_fields(i, {
                    "dashing": pa["is_dashing"],
                    "dash_timer": pa["dash_timer"],
                    "dash_total_duration": 0.2,  # Actor.dashDuration
                    "dash_force": 660.0 / D,  # Actor.dashSpeed
                    "dash_dir_x": pa["dash_dir"][0],
                    "dash_dir_y": pa["dash_dir"][1],
                    "dash_cd": pa["dash_cd"],
                    "can_walk": pa["can_walk"],
                    "can_rotate": pa["can_rotate"],
                    "stun_timer": stun_left[ti][i],
                    "retrieve_charge": pa["retrieve_charge"],
                    "prev_throw_hold": bool(pa["inp"]["th"]),
                })
                inp = pb["inp"]
                act[i] = [inp["mx"], inp["my"], inp["th"], inp["d"], inp["a"]]
            sim.step(act)
            snap = sim.get_snapshot()["players"]
            for i, (pa, pb) in enumerate(zip(pa_list, pb_list)):
                if pa["state"] != "Alive" or pb["state"] != "Alive" or pb["is_spawning"]:
                    continue
                s = snap[i]
                pe = math.hypot(s["x"] * D - pb["pos"][0], s["y"] * D - pb["pos"][1])
                ve = math.hypot(s["vx"] * D - pb["vel"][0], s["vy"] * D - pb["vel"][1])
                k = bucket(pa, pb)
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
