#!/usr/bin/env python3
"""Free-running dash check: start the sim from a real recorded tick just before a dash,
feed the recorded inputs for N ticks WITHOUT re-syncing, and compare the dasher's speed
curve with the recording.

The one-step parity harness re-loads real state every tick, so it can't see errors that
build up over a whole move (e.g. a dash that ends abruptly). This catches those.

usage: python recorder/validate/dash_freerun.py [files...] [--n 20] [--max 30]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bfu_sim._sim_core import SimCore  # noqa: E402
from sim_core_parity import D, _resolve_optional_arena, facing_from_player, moving_wall_zones, in_zone  # noqa: E402
from training.bridge_obs import load_arena_dict, unity_pos_to_arena_pd, unity_vec_to_arena  # noqa: E402

FAR = 1000.0


def find_dash_starts(ticks: list[dict]) -> list[tuple[int, int]]:
    out = []
    for i in range(len(ticks) - 1):
        for p in ticks[i]["players"]:
            s = p["slot"]
            q = ticks[i + 1]["players"][s]
            if p["state"] == "Alive" and q["is_dashing"] and not p["is_dashing"] and p["push_timer"] == 0:
                out.append((i, s))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--n", type=int, default=20, help="ticks to free-run after the dash press")
    ap.add_argument("--max", type=int, default=40, help="max dashes to test")
    ap.add_argument("--show", type=int, default=4, help="print this many speed curves")
    args = ap.parse_args()
    files = args.files or sorted(glob.glob(str(REPO / "recordings/*.jsonl")))
    consts = (REPO / "data/game_constants.json").read_text()

    per_tick_err: list[list[float]] = [[] for _ in range(args.n)]
    end_pos_err = []
    shown = tested = 0
    for f in files:
        ticks = [json.loads(ln) for ln in open(f) if ln.strip()]
        arena = _resolve_optional_arena(str(ticks[0].get("scene", "")))
        if arena is None:
            continue
        ad = load_arena_dict(arena)
        zones = moving_wall_zones(ad)
        sim = SimCore(consts, json.dumps(ad), 0, 6, merged_dash_slash=False)
        for i, s in find_dash_starts(ticks):
            if tested >= args.max or i + args.n + 1 >= len(ticks):
                break
            seg = ticks[i : i + args.n + 1]
            # only clean dashes: nobody pushes/stuns the dasher during the window
            if any(t["players"][s]["push_timer"] > 0 or t["players"][s]["state"] != "Alive" for t in seg):
                continue
            a = ticks[i]
            sim.reset(0)
            sim.debug_clear_boomerangs()
            for p in a["players"]:
                j = p["slot"]
                if j == s:
                    x, y = unity_pos_to_arena_pd(p["pos"][0], p["pos"][1], ad, wu_per_pd=D)
                    vx, vy = unity_vec_to_arena(p["vel"][0], p["vel"][1], ad, scale=1.0 / D)
                    if in_zone(zones, x, y):
                        break
                    sim.debug_set_player_kinematics(j, x, y, vx, vy, facing_from_player(p, ad),
                                                    int(p.get("has_discs", 0)), True, int(p.get("has_discs", 0)) == 0)
                else:  # park everyone else far away so they can't interfere
                    sim.debug_set_player_kinematics(j, FAR + 3 * j, FAR, 0, 0, 0.0, 1, True, False)
            else:
                real, simv = [], []
                for k in range(args.n):
                    pb = ticks[i + k + 1]["players"][s]
                    inp = pb["inp"]
                    mx, my = unity_vec_to_arena(inp["mx"], inp["my"], ad, scale=1.0)
                    if k == 0:  # the dash press: aim the dash where the real one went
                        dd = pb.get("dash_dir") or [inp["mx"], inp["my"]]
                        mx, my = unity_vec_to_arena(dd[0], dd[1], ad, scale=1.0)
                    act = np.zeros((6, 5), dtype=np.float32)
                    act[s] = [mx, my, 0.0, 1.0 if k == 0 else 0.0, 0.0]
                    sim.step(act)
                    sp = sim.get_snapshot()["players"][s]
                    real.append(math.hypot(*pb["vel"]))
                    simv.append(math.hypot(sp["vx"], sp["vy"]) * D)
                    per_tick_err[k].append(simv[-1] - real[-1])
                pb = ticks[i + args.n]["players"][s]
                tx, ty = unity_pos_to_arena_pd(pb["pos"][0], pb["pos"][1], ad, wu_per_pd=D)
                end_pos_err.append(math.hypot(sp["x"] - tx, sp["y"] - ty) * D)
                tested += 1
                if shown < args.show:
                    shown += 1
                    print(f"{Path(f).name} t{a['tick']} slot {s} armed={a['players'][s].get('has_discs', 0)}")
                    print("  real:", [round(v, 1) for v in real])
                    print("  sim :", [round(v, 1) for v in simv])
    print(f"\n{tested} dashes, free-run {args.n} ticks. speed error sim-real (wu/s) per tick, median [p10, p90]:")
    for k, e in enumerate(per_tick_err):
        if e:
            e = sorted(e)
            print(f"  t+{k + 1:2d}: {e[len(e) // 2]:7.2f}  [{e[len(e) // 10]:7.2f}, {e[(9 * len(e)) // 10]:7.2f}]")
    if end_pos_err:
        e = sorted(end_pos_err)
        print(f"end position error after {args.n} ticks (wu): median {e[len(e) // 2]:.2f}  p90 {e[(9 * len(e)) // 10]:.2f}")


if __name__ == "__main__":
    main()
