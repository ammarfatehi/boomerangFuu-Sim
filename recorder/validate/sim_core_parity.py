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


def run(files: list[str]) -> dict:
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
        disarmed = [False] * 6  # replays Player.IsDisarmed (not recorded directly)
        for a, b in zip(ticks, ticks[1:]):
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
                if k == "walk" and ve > 1.0:
                    worst.append((ve, f"{Path(f).name} tick {b['tick']} slot {i}"))
    report = {"skipped_ticks_no_arena": dict(skipped), "buckets": {}}
    for k, d in sorted(errs.items()):
        report["buckets"][k] = {
            "n": len(d["pos"]),
            **{f"{m}_p{q}": round(float(np.percentile(d[m], q)), 4) for m in ("pos", "vel") for q in (50, 90, 99)},
        }
    report["worst_walk"] = [w for _, w in sorted(worst, reverse=True)[:10]]
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--json")
    args = ap.parse_args()
    files = args.files or sorted(glob.glob(str(REPO / "recordings/*.jsonl")))
    rep = run(files)
    print(f"{'bucket':10} {'n':>7} {'pos p50':>9} {'p90':>8} {'p99':>8} {'vel p50':>9} {'p90':>8} {'p99':>8}")
    for k, r in rep["buckets"].items():
        print(f"{k:10} {r['n']:>7} {r['pos_p50']:>9} {r['pos_p90']:>8} {r['pos_p99']:>8} {r['vel_p50']:>9} {r['vel_p90']:>8} {r['vel_p99']:>8}")
    print("skipped (no arena):", rep["skipped_ticks_no_arena"])
    for w in rep["worst_walk"][:5]:
        print("  worst walk:", w)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    sys.exit(main())
