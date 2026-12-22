#!/usr/bin/env python3
"""Free-running parity check: start the sim from a real recorded tick, feed the recorded
inputs for N ticks WITHOUT re-syncing, and compare the actor's speed (and, for pulls, the
disc's) with the recording.

The one-step harness (sim_core_parity.py) reloads real state every tick, so it can't see
errors that build up over a whole move. This catches those.

Kinds (start event -> what is followed):
  dash   dash press                       -> player speed
  slash  armed slash (lunge) press        -> player speed
  walk   clean walking stretch            -> player speed
  pull   start of a retrieve (throw held while unarmed) -> the player's thrown disc speed

Other players are parked far away so they can't interfere; windows where the followed
player is pushed, dies, or is near a LevelMaze moving wall are skipped.

usage: python recorder/validate/freerun.py --kind slash [files...] [--n 20] [--max 40]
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
from sim_core_parity import DISC_STATES, D, _resolve_optional_arena, facing_from_player, in_zone, moving_wall_zones, no_sim_books  # noqa: E402
from training.bridge_obs import load_arena_dict, unity_pos_to_arena_pd, unity_vec_to_arena  # noqa: E402

FAR = 1000.0


def starts(kind: str, ticks: list[dict], n: int) -> list[tuple[int, int]]:
    """(tick index a, slot) where the followed window begins."""
    out = []
    for i in range(len(ticks) - 1):
        for p in ticks[i]["players"]:
            s = p["slot"]
            q = ticks[i + 1]["players"][s]
            if p["state"] != "Alive" or p["push_timer"] > 0:
                continue
            if kind == "dash" and q["is_dashing"] and not p["is_dashing"]:
                out.append((i, s))
            elif kind == "slash" and q["is_attacking"] and not p["is_attacking"] and q.get("has_discs", 0) > 0:
                out.append((i, s))
            elif kind == "pull" and q["retrieve_charge"] > 0 and p["retrieve_charge"] == 0 and p.get("has_discs", 0) == 0:
                out.append((i, s))
            elif kind == "walk" and i % 30 == 0:
                window = ticks[i : i + n + 1]
                if len(window) == n + 1 and all(
                    not t["players"][s]["is_dashing"] and not t["players"][s]["is_lunging"]
                    and t["players"][s]["can_walk"] and math.hypot(t["players"][s]["inp"]["mx"], t["players"][s]["inp"]["my"]) > 0.3
                    for t in window
                ):
                    out.append((i, s))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--kind", choices=["dash", "slash", "walk", "pull"], default="dash")
    ap.add_argument("--n", type=int, default=20, help="ticks to free-run")
    ap.add_argument("--max", type=int, default=40, help="max windows to test")
    ap.add_argument("--show", type=int, default=3, help="print this many speed curves")
    args = ap.parse_args()
    files = args.files or sorted(glob.glob(str(REPO / "recordings/*.jsonl")))
    consts = (REPO / "data/game_constants.json").read_text()

    per_tick_err: list[list[float]] = [[] for _ in range(args.n)]
    end_pos_err = []
    shown = tested = 0
    for f in files:
        if tested >= args.max:
            break
        ticks = [json.loads(ln) for ln in open(f) if ln.strip()]
        arena = _resolve_optional_arena(str(ticks[0].get("scene", "")))
        if arena is None:
            continue
        ad = load_arena_dict(arena)
        zones = moving_wall_zones(ad)
        sim = SimCore(consts, json.dumps(ad), 0, 6, merged_dash_slash=False)  # real game: separate buttons
        no_sim_books(sim)
        for i, s in starts(args.kind, ticks, args.n):
            if tested >= args.max or i + args.n + 1 >= len(ticks):
                break
            seg = ticks[i : i + args.n + 1]
            if any(t["players"][s]["push_timer"] > 0 or t["players"][s]["state"] != "Alive" for t in seg[1:]):
                continue
            a = ticks[i]
            pa = a["players"][s]
            x, y = unity_pos_to_arena_pd(pa["pos"][0], pa["pos"][1], ad, wu_per_pd=D)
            if in_zone(zones, x, y):
                continue
            sim.reset(0)
            sim.debug_clear_boomerangs()
            for p in a["players"]:
                j = p["slot"]
                if j != s:
                    sim.debug_set_player_kinematics(j, FAR + 3 * j, FAR, 0, 0, 0.0, 1, True, False)
            vx, vy = unity_vec_to_arena(pa["vel"][0], pa["vel"][1], ad, scale=1.0 / D)
            held = int(pa.get("has_discs", 0))
            # Player.IsDisarmed is its own state (set when a disarm hit knocks your disc away), not
            # "holding no disc"; it switches the walk force 200 -> 230.
            disarmed = bool(pa.get("is_disarmed", False))
            sim.debug_set_player_kinematics(s, x, y, vx, vy, facing_from_player(pa, ad), held, True, disarmed)
            # Actor.lastInputMove: the lunge direction is taken from it, not from this tick's input
            if "last_input_move" in pa:
                lmx, lmy = unity_vec_to_arena(pa["last_input_move"][0], pa["last_input_move"][1], ad, scale=1.0)
                sim.debug_set_player_fields(s, {"last_input_move_x": lmx, "last_input_move_y": lmy})

            # pull: load the player's own discs and follow the first one
            follow_id = None
            if args.kind == "pull":
                slot = 0
                for dd in a.get("discs", []):
                    if dd.get("owner_id") != s or dd.get("movement") not in DISC_STATES:
                        continue
                    bx, by = unity_pos_to_arena_pd(dd["pos"][0], dd["pos"][1], ad, wu_per_pd=D)
                    bvx, bvy = unity_vec_to_arena(dd["vel"][0], dd["vel"][1], ad, scale=1.0 / D)
                    tdx, tdy = unity_vec_to_arena(dd["throw_dir"][0], dd["throw_dir"][1], ad, scale=1.0)
                    sim.debug_set_boomerang(slot, s, dd["movement"], {
                        "x": bx, "y": by, "vx": bvx, "vy": bvy, "throw_dir_x": tdx, "throw_dir_y": tdy,
                        "throw_timer": dd["throw_timer"], "throw_duration": dd["throw_dur"],
                        "return_timer": dd["return_timer"], "speed_limit": dd["speed_limit"] / D,
                        "aim_power": dd["aim_power"], "is_spinning": dd["is_spinning"],
                        "spin_angle_deg": dd["spin_angle"], "spin_timer": dd["spin_timer"],
                        "can_collide_with_owner": dd["can_collide_owner"],
                    })
                    if follow_id is None:
                        follow_id = (slot, int(dd["id"]))
                    slot += 1
                if follow_id is None:
                    continue

            real, simv = [], []
            ok = True
            for k in range(args.n):
                pb = ticks[i + k + 1]["players"][s]
                inp = pb["inp"]
                mx, my = unity_vec_to_arena(inp["mx"], inp["my"], ad, scale=1.0)
                dash = slash = 0.0
                if k == 0 and args.kind == "dash":
                    dash = 1.0
                    dd = pb.get("dash_dir") or [inp["mx"], inp["my"]]
                    mx, my = unity_vec_to_arena(dd[0], dd[1], ad, scale=1.0)
                if k == 0 and args.kind == "slash":
                    slash = 1.0
                    ld = pb.get("lunge_dir") or [inp["mx"], inp["my"]]
                    mx, my = unity_vec_to_arena(ld[0], ld[1], ad, scale=1.0)
                act = np.zeros((6, 5), dtype=np.float32)
                act[s] = [mx, my, float(inp.get("th", 0)), dash, slash]
                sim.step(act)
                snap = sim.get_snapshot()
                if args.kind == "pull":
                    rd = next((d for d in ticks[i + k + 1]["discs"] if int(d["id"]) == follow_id[1]), None)
                    sd = next((bb for bb in snap["boomerangs"] if int(bb["slot"]) == follow_id[0]), None)
                    if rd is None or sd is None:
                        ok = k > 0
                        break
                    real.append(math.hypot(*rd["vel"]))
                    simv.append(math.hypot(sd["vx"], sd["vy"]) * D)
                    end_ref = (rd["pos"], (sd["x"], sd["y"]))
                else:
                    sp = snap["players"][s]
                    real.append(math.hypot(*pb["vel"]))
                    simv.append(math.hypot(sp["vx"], sp["vy"]) * D)
                    end_ref = (pb["pos"], (sp["x"], sp["y"]))
                per_tick_err[k].append(simv[-1] - real[-1])
            if not ok or not real:
                continue
            tx, ty = unity_pos_to_arena_pd(end_ref[0][0], end_ref[0][1], ad, wu_per_pd=D)
            end_pos_err.append(math.hypot(end_ref[1][0] - tx, end_ref[1][1] - ty) * D)
            tested += 1
            if shown < args.show:
                shown += 1
                print(f"{Path(f).name} t{a['tick']} slot {s} armed={held}")
                print("  real:", [round(v, 1) for v in real])
                print("  sim :", [round(v, 1) for v in simv])
    print(f"\n{args.kind}: {tested} windows, free-run up to {args.n} ticks. speed error sim-real (wu/s), median [p10, p90]:")
    for k, e in enumerate(per_tick_err):
        if e:
            e = sorted(e)
            print(f"  t+{k + 1:2d}: {e[len(e) // 2]:7.2f}  [{e[len(e) // 10]:7.2f}, {e[(9 * len(e)) // 10]:7.2f}]  n={len(e)}")
    if end_pos_err:
        e = sorted(end_pos_err)
        print(f"end position error (wu): median {e[len(e) // 2]:.2f}  p90 {e[(9 * len(e)) // 10]:.2f}")


if __name__ == "__main__":
    main()
