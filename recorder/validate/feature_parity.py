"""Feature-tier one-tick parity: load the real state at tick t, step once with the recorded
inputs, and compare each player at t+1, bucketed by which mechanics were active for that player.

Tiers build on each other so each can be made exact before the next:
  walk        joystick only: no buttons, no wall contact, nobody / no disc nearby, no push/stun
  wall        as walk, but the real move was clipped by geometry (walking into / along walls)
  (later tiers: throw, throw+wall, recall, ... — anything else is reported as "other")

Usage: python feature_parity.py [--stride 1] [--tier walk] files...
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from trace_parity import (  # noqa: E402
    REPO, SimCore, action_for, apply_snap_aim, detect_homing_enabled, homing_setting, is_tap_throw, is_tap_repress, recording_powerups, no_sim_books, load_window_state, owner_slots,
    unity_vec_to_arena,
)
from sim_core_parity import D, _resolve_optional_arena, double_level, hold_input_on_death, recording_context  # noqa: E402
from training.bridge_obs import load_arena_dict, unity_pos_to_arena_pd  # noqa: E402
from bfu_sim.spawn_jitter import _dist_to_shape  # noqa: E402

NEAR_PD = 0.5 + 0.45  # player radius + a generous one-tick move: closer counts as "wall"


def geometry(ad: dict) -> tuple[list[dict], dict, list[dict]]:
    moving_idx = {mw["wall_index"] for mw in ad.get("moving_walls", [])}
    shapes = [w.get("shape", w) for i, w in enumerate(ad.get("solid_walls", [])) if i not in moving_idx]
    shapes += [p.get("shape", p) for p in ad.get("breakable_props", [])]
    shapes += [t["shape"] for t in ad.get("teleportals", [])]
    moving: list[dict] = []
    for mw in ad.get("moving_walls", []):  # the wall's shape at every stop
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
            moving.append(sh)
    return shapes, ad["bounds"], moving


def near_moving(x: float, y: float, geo) -> bool:
    return any(_dist_to_shape(x, y, sh) < NEAR_PD + 1.0 for sh in geo[2])


def near_geometry(x: float, y: float, geo) -> bool:
    shapes, b, _ = geo
    if min(x - b["min_x"], b["max_x"] - x, y - b["min_y"], b["max_y"] - y) < NEAR_PD:
        return True
    return any(_dist_to_shape(x, y, sh) < NEAR_PD for sh in shapes)

DT = 1.0 / 60.0
BUTTONS = ("a", "d", "tr", "th", "df", "af", "tf")
FLAGS = ("is_dashing", "is_lunging", "is_attacking", "is_disarming", "is_stunned", "is_aiming", "is_spawning")


THROW_BTNS = ("th", "tr", "tf")
OTHER_BTNS = ("a", "d", "df", "af")


def tier_of(pa: dict, pb: dict, tick_a: dict, tick_b: dict, ad: dict, geo) -> str | None:
    """Feature tier of one player's tick pa -> pb (real data), or None if not comparable.

    Base tier walk / wall / mwall (by geometry), optionally prefixed by the extra mechanic in
    play: throw (aiming, throw buttons, a throw this tick) or recall (retrieve charge)."""
    if pa["state"] != "Alive" or pb["state"] != "Alive":
        return None
    busy = any(pa.get(f) or pb.get(f) for f in FLAGS if f != "is_aiming")
    busy |= any(q["inp"].get(b) for q in (pa, pb) for b in OTHER_BTNS)
    busy |= float(pa.get("push_timer", 0) or 0) > 0 or float(pb.get("push_timer", 0) or 0) > 0
    busy |= (pb.get("has_discs") or 0) > (pa.get("has_discs") or 0)  # catch / pickup
    busy |= bool(pa.get("is_disarmed")) != bool(pb.get("is_disarmed"))  # a disc event changes walk speed
    busy |= bool(pa.get("is_out_of_bounds") or pb.get("is_out_of_bounds"))
    if busy:
        return "other"
    recall = float(pa.get("retrieve_charge", 0) or 0) > 0 or float(pb.get("retrieve_charge", 0) or 0) > 0
    throwish = (any(q["inp"].get(b) for q in (pa, pb) for b in THROW_BTNS)
                or bool(pa.get("is_aiming") or pb.get("is_aiming"))
                or (pb.get("has_discs") or 0) < (pa.get("has_discs") or 0))
    # neighbours: other players / discs close enough to interact this tick
    for q in tick_b["players"]:
        if q["slot"] != pb["slot"] and q["state"] == "Alive" and math.dist(q["pos"], pb["pos"]) < 2.5:
            return "other"
    for d in tick_a.get("discs", []) + tick_b.get("discs", []):
        if math.dist(d["pos"], pb["pos"]) < 4.0 and not ((recall or throwish)
                                                         and owner_slots(tick_b).get(int(d["owner_id"])) == pb["slot"]):
            return "other"
    step = np.subtract(pb["pos"], pa["pos"])
    if float(np.hypot(*step)) > 1.0:
        return "other"  # teleport / respawn
    # Unity moves transform by velocity*dt unless the cast clipped it
    free = np.multiply(pb["vel"], DT)
    clipped = float(np.hypot(*(step - free))) > 2e-4
    pts = [unity_pos_to_arena_pd(q["pos"][0], q["pos"][1], ad, wu_per_pd=D) for q in (pa, pb)]
    if any(near_moving(x, y, geo) for x, y in pts):
        base = "mwall"
    else:
        base = "wall" if clipped or any(near_geometry(x, y, geo) for x, y in pts) else "walk"
    prefix = "recall" if recall else "throw" if throwish else ""
    return base if not prefix else prefix if base == "walk" else f"{prefix}_{base}"


DISC_NEAR_PD = (0.5 + 0.8) / 1.7556  # disc cast radius + a fast one-tick move


def disc_tier(da: dict, db: dict, tick_a: dict, tick_b: dict, ad: dict, geo) -> str | None:
    """Feature tier of one disc's tick da -> db (same id, real data)."""
    oslot = owner_slots(tick_b).get(int(db["owner_id"]))
    owner = next((p for p in tick_b["players"] if p["slot"] == oslot), None)
    if da.get("just_deflected") or db.get("just_deflected"):
        return "other"
    for q in tick_a["players"] + tick_b["players"]:
        if q["state"] == "Alive" and math.dist(q["pos"], db["pos"]) < 3.5:
            return "other"  # catch / hit / shield / parry range
    for d in tick_a.get("discs", []) + tick_b.get("discs", []):
        if d["id"] != db["id"] and math.dist(d["pos"], db["pos"]) < 2.0:
            return "other"
    if float(np.hypot(*np.subtract(db["pos"], da["pos"]))) > 2.0:
        return "other"  # teleport
    if owner is not None and (float(owner.get("retrieve_charge", 0) or 0) > 0
                              or float(next(p for p in tick_a["players"] if p["slot"] == owner["slot"]).get("retrieve_charge", 0) or 0) > 0):
        return "d_recall"
    if da["movement"] != db["movement"]:
        return "d_trans"
    if db["movement"] in ("Free", "Dropped"):
        return "d_rest"
    if db["movement"] not in ("Throwing", "Returning"):
        return "other"
    step = np.subtract(db["pos"], da["pos"])
    clipped = float(np.hypot(*(step - np.multiply(db["vel"], DT)))) > 2e-4
    shapes, b, mv = geo
    for q in (da, db):
        x, y = unity_pos_to_arena_pd(q["pos"][0], q["pos"][1], ad, wu_per_pd=D)
        if any(_dist_to_shape(x, y, sh) < DISC_NEAR_PD + 1.0 for sh in mv):
            return "d_mwall"
    near = False
    for q in (da, db):
        x, y = unity_pos_to_arena_pd(q["pos"][0], q["pos"][1], ad, wu_per_pd=D)
        if min(x - b["min_x"], b["max_x"] - x, y - b["min_y"], b["max_y"] - y) < DISC_NEAR_PD or any(
                _dist_to_shape(x, y, sh) < DISC_NEAR_PD for sh in shapes):
            near = True
    return "d_wall" if clipped or near else "d_flight"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--tier", default=None, help="print worst cases for this tier")
    ap.add_argument("--show", type=int, default=12)
    ap.add_argument("--band", default=None, help="LO:HI wu: only show worst cases in this error band")
    ap.add_argument("--tol", type=float, default=1e-3, help="wu; a tick counts as exact below this")
    a = ap.parse_args()
    consts = (REPO / "data/game_constants.json").read_text()
    stats: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    for f in sorted(a.files):
        ticks = hold_input_on_death([json.loads(ln) for ln in open(f) if ln.strip()])
        ticks = [t for t in ticks if t.get("type", "tick") == "tick"]
        if len(ticks) < 3 or "interp_factor" not in ticks[1]:
            continue  # need step timing (Dec 15+ recordings)
        arena = _resolve_optional_arena(str(ticks[0].get("scene", "")))
        if arena is None:
            continue
        ad = load_arena_dict(arena)
        if double_level(ticks, ad):
            print(f"skip {Path(f).name}: stale second Level loaded (ghost moving walls)", file=sys.stderr)
            continue
        ctx = recording_context(ticks, ad)
        geo = geometry(ad)
        sim = SimCore(consts, json.dumps(ad), 0, 6, powerups_enabled=recording_powerups(ticks), merged_dash_slash=False)
        no_sim_books(sim)
        homing_setting(sim, ticks, ad, ctx)
        sim.debug_set_continue_after_done(True)
        sim.press_gate = False  # dash / attack are injected on the tick the recording accepted them
        for i in range(1, len(ticks) - 1, a.stride):
            pa_t, b_t = ticks[i], ticks[i + 1]
            if pa_t.get("game_state") != "Playing" or b_t["tick"] != pa_t["tick"] + 1:
                continue
            tiers = {}
            for pb in b_t["players"]:
                t_ = tier_of(pa_t["players"][pb["slot"]], pb, pa_t, b_t, ad, geo)
                if t_:
                    tiers[pb["slot"]] = t_
            dtiers = {}
            da_by = {d["id"]: d for d in pa_t.get("discs", [])}
            for db in b_t.get("discs", []):
                if db["id"] in da_by:
                    t_ = disc_tier(da_by[db["id"]], db, pa_t, b_t, ad, geo)
                    if t_ and t_ != "other":
                        dtiers[db["id"]] = t_
            oslots = owner_slots(b_t)
            launches = [d for d in b_t.get("discs", []) if d["id"] not in da_by
                        and str(tiers.get(oslots.get(int(d["owner_id"])), "other")).startswith("throw")]
            if (not tiers or all(v == "other" for v in tiers.values())) and not dtiers and not launches:
                continue
            loaded = load_window_state(sim, pa_t, ad, ticks, i, ctx)
            sim_of = {rid: slot_ + 1 for slot_, rid, _ in loaded}
            act = np.zeros((6, 5), dtype=np.float32)
            for pb in b_t["players"]:
                pa_p = pa_t["players"][pb["slot"]]
                act[pb["slot"]] = action_for(pa_p, pb, ad)
                if is_tap_throw(pa_p, pb):
                    sim.debug_set_player_fields(pb["slot"], {"prev_throw_hold": True, "tap_repress": is_tap_repress(pa_p, pb)})
                apply_snap_aim(sim, pa_p, pb, ad, ticks[i - 1]["players"][pb["slot"]], b_t.get("interp_factor"))
            sim.debug_set_step_timing(float(b_t["interp_factor"]),
                                      float(b_t["update_dt_sum"]) if "update_dt_sum" in b_t else -1.0)
            sim.step(act)
            snap = sim.get_snapshot()
            sb = {b_["id"]: b_ for b_ in snap["boomerangs"]}
            db_by = {d["id"]: d for d in b_t.get("discs", [])}
            for rid, t_ in dtiers.items():
                sd = sb.get(sim_of.get(rid))
                rb = db_by[rid]
                if sd is None:
                    stats[t_].append((99.0, 99.0, f"{Path(f).name} t{b_t['tick']} disc {rid} missing in sim"))
                    continue
                rx, ry = unity_pos_to_arena_pd(rb["pos"][0], rb["pos"][1], ad, wu_per_pd=D)
                rvx, rvy = unity_vec_to_arena(rb["vel"][0], rb["vel"][1], ad, scale=1.0 / D)
                ep = math.hypot(sd["x"] - rx, sd["y"] - ry) * D
                ev = math.hypot(sd["vx"] - rvx, sd["vy"] - rvy) * D
                stats[t_].append((ep, ev, f"{Path(f).name} t{b_t['tick']} disc {rid} {pa_t['discs'] and da_by[rid]['movement']}->{rb['movement']} sim={sd['state']}"))
            known = set(sim_of.values())
            for rb in launches:
                ow_ = oslots.get(int(rb["owner_id"]))
                cand = [b_ for b_ in snap["boomerangs"] if b_["id"] not in known and b_["owner_id"] == ow_]
                t_ = "d_launch"
                if not cand:
                    stats[t_].append((99.0, 99.0, f"{Path(f).name} t{b_t['tick']} disc {rb['id']} launch missing in sim"))
                    continue
                sd = cand[0]
                rx, ry = unity_pos_to_arena_pd(rb["pos"][0], rb["pos"][1], ad, wu_per_pd=D)
                rvx, rvy = unity_vec_to_arena(rb["vel"][0], rb["vel"][1], ad, scale=1.0 / D)
                stats[t_].append((math.hypot(sd["x"] - rx, sd["y"] - ry) * D, math.hypot(sd["vx"] - rvx, sd["vy"] - rvy) * D,
                                  f"{Path(f).name} t{b_t['tick']} disc {rb['id']} {rb.get('spawn_source')} slot {ow_} bot={b_t['players'][ow_].get('is_bot')} {'tap' if not pa_t['players'][ow_]['inp'].get('th') else 'held'}"))
            for slot, t_ in tiers.items():
                if t_ == "other":
                    continue
                pb = b_t["players"][slot]
                sp = snap["players"][slot]
                rx, ry = unity_pos_to_arena_pd(pb["pos"][0], pb["pos"][1], ad, wu_per_pd=D)
                rvx, rvy = unity_vec_to_arena(pb["vel"][0], pb["vel"][1], ad, scale=1.0 / D)
                ep = math.hypot(sp["x"] - rx, sp["y"] - ry) * D
                ev = math.hypot(sp["vx"] - rvx, sp["vy"] - rvy) * D
                stats[t_].append((ep, ev, f"{Path(f).name} t{b_t['tick']} slot{slot}"))
    for t_, xs in sorted(stats.items()):
        ep = sorted(x[0] for x in xs)
        ev = sorted(x[1] for x in xs)
        q = lambda v, p: v[min(len(v) - 1, int(len(v) * p))]  # noqa: E731
        bad = sum(1 for x in xs if x[0] > a.tol)
        print(f"{t_:6s} n={len(xs):6d} exact(<{a.tol}wu)={len(xs) - bad:6d} ({100 * (len(xs) - bad) / len(xs):.2f}%)  "
              f"pos p50={q(ep, .5):.5f} p99={q(ep, .99):.5f} max={ep[-1]:.4f}  vel p50={q(ev, .5):.5f} max={ev[-1]:.4f}")
        hist = [sum(1 for x in xs if lo < x[0] <= hi) for lo, hi in ((a.tol, 0.01), (0.01, 0.05), (0.05, 99))]
        print(f"        errors: {a.tol}-0.01wu {hist[0]}, 0.01-0.05 {hist[1]}, >0.05 {hist[2]}")
        if a.tier == t_:
            pick = sorted(xs, reverse=True)
            if a.band:
                lo, hi = (float(v) for v in a.band.split(":"))
                pick = [x for x in pick if lo < x[0] <= hi]
            for e in pick[: a.show]:
                print(f"    pos {e[0]:.4f} vel {e[1]:.4f}  {e[2]}")


if __name__ == "__main__":
    main()
