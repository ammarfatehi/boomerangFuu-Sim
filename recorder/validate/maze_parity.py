"""Free-run parity for switches, sliding walls and teleportals (LevelMaze and other switch maps).

Loads the real state at the start of each window (same loader as trace_parity.py), replays the
recorded inputs in sim_core and reports the FIRST tick where the sim disagrees with the game on:
  - sliding walls: position (> 0.05 wu) or state (Static / PreMoving / Moving)
  - switches: activation tick (cooldown jumping up), per switch
  - teleports: a player jumping > 1.5 wu in one tick in one world but not the other
  - deaths caused near switches/walls (squish), via alive mismatch

    python recorder/validate/maze_parity.py <recordings...> [--n 240] [--stride 120] [-v]
"""

from __future__ import annotations

import argparse
import json
import os
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from trace_parity import (  # noqa: E402
    REPO, SimCore, unity_vec_to_arena, action_for, adopt_bot_throws, apply_recorded_callback_order, apply_snap_aim,
    detect_homing_enabled, homing_setting, is_tap_throw, is_tap_repress, recording_powerups, no_sim_books, load_window_state, match_discs, owner_slots,
)
from sim_core_parity import estimate_keeper_time, estimate_interp_factors, interp_of, set_step_timing, D, _resolve_optional_arena, double_level, hold_input_on_death, recording_context  # noqa: E402
from training.bridge_obs import load_arena_dict, unity_pos_to_arena_pd  # noqa: E402
from training.live_geometry import wall_center  # noqa: E402
import movers_load  # noqa: E402
import powerup_load  # noqa: E402

WALL_TOL_WU = 0.05
JUMP_WU = 1.5


def real_walls(tick: dict, ad: dict) -> list[tuple[float, float, str]]:
    out = []
    for k, mo in enumerate(tick.get("moving_obstacles") or []):
        x, y = wall_center(ad, k, *unity_pos_to_arena_pd(mo["pos"][0], mo["pos"][1], ad, wu_per_pd=D))
        out.append((x, y, str(mo.get("state"))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--stride", type=int, default=120)
    ap.add_argument("-v", action="store_true", help="print every divergence")
    ap.add_argument("--all-levels", action="store_true", help="also run levels without moving walls/switches")
    ap.add_argument("--lunge", action="store_true", help="report sim facing vs recorded lunge_dir at every lunge start")
    ap.add_argument("--drift", type=float, default=0.0,
                    help="also stop at the first tick a player/disc is off by more than this many wu")
    ap.add_argument("--trace", default=None, help="SLOT:TICK0:TICK1 print real vs sim for one player")
    ap.add_argument("--steady", type=int, default=-1, metavar="N",
                    help="skip windows with more than N physics steps that didn't have exactly one rendered frame")
    ap.add_argument("--watch", default="", metavar="SLOT:FIELD:T0:T1", help="print one internal field, real vs sim, every tick")
    ap.add_argument("--fields", action="store_true", help="with --drift: also print the first tick an internal timer/flag disagreed")
    a = ap.parse_args()
    consts = (REPO / "data/game_constants.json").read_text()
    first = Counter()  # category of the first divergence per window
    counts = Counter()
    examples: dict[str, list[str]] = {}
    windows = clean = 0
    lunge_errs: list[float] = []
    shield_errs: list[float] = []
    for f in sorted(a.files):
        ticks = hold_input_on_death([json.loads(ln) for ln in open(f) if ln.strip()])
        estimate_interp_factors(ticks)
        estimate_keeper_time(ticks)
        ticks = [t for t in ticks if t.get("type", "tick") == "tick"]
        arena = _resolve_optional_arena(str(ticks[0].get("scene", ""))) if ticks else None
        if arena is None or (not a.all_levels and not ticks[0].get("moving_obstacles") and not ticks[0].get("switches")):
            continue
        ad = load_arena_dict(arena)
        if not movers_load.annotate(ticks, str(f), ad):
            print(f"skip {Path(f).name}: no full-state file for a level with spinning/moving/falling parts", file=sys.stderr)
            continue
        if double_level(ticks, ad):
            print(f"skip {Path(f).name}: stale second Level loaded (ghost moving walls)", file=sys.stderr)
            continue
        ctx = recording_context(ticks, ad)
        grant_i = next((j for j, t in enumerate(ticks) if any(int(p.get("has_discs", 0)) > 0 for p in t["players"])), 0)
        sim = SimCore(consts, json.dumps(ad), 0, 6, powerups_enabled=recording_powerups(ticks) or powerup_load.used(ticks), merged_dash_slash=False)
        no_sim_books(sim)
        homing_setting(sim, ticks, ad, ctx)
        sim.debug_set_continue_after_done(True)
        sim.clamp_move = False  # the game's bots push the stick past 1
        sim.press_gate = False  # dash / attack are injected on the tick the recording accepted them
        has_powers = powerup_load.used(ticks)
        ended: tuple[int, bool] | None = None  # tick index the last window reached, and whether it was clean
        for i in powerup_load.starts(ticks, range(max(grant_i, 0), len(ticks) - a.n - 1, a.stride), a.n):
            t0 = ticks[i]
            if t0.get("game_state") != "Playing" or not any(p["state"] == "Alive" for p in t0["players"]):
                continue
            if a.steady >= 0 and sum(t.get("update_count", 1) != 1 for t in ticks[i + 1 : i + a.n + 1]) > a.steady:
                continue
            if has_powers and not powerup_load.cells_known(ended, ticks, i):
                continue
            cells = sim.get_cells() if ended == (i, True) else []
            loaded = load_window_state(sim, t0, ad, ticks, i, ctx)
            disc_slots = {rid: slot for slot, rid, _ in loaded}
            movers_load.load(sim, t0, ad, disc_slots, ticks[i - 1] if i > 0 else None)
            if has_powers:
                powerup_load.load(sim, t0, loaded, cells)
                powerup_load.load_decoys(sim, t0, ticks[i - 1] if i > 0 else None, ad)
            snap = sim.get_snapshot()
            # sim wall j <-> recorded wall: nearest at window start
            rw0 = real_walls(t0, ad)
            mw = snap.get("moving_walls") or []
            pair = {}
            for j, w in enumerate(mw):
                if rw0:
                    pair[j] = min(range(len(rw0)), key=lambda q: math.hypot(rw0[q][0] - w["x"], rw0[q][1] - w["y"]))
            windows += 1
            found: list[tuple[str, str]] = []
            since: dict[str, tuple[int, str]] = {}  # "slotN field" -> (tick it first disagreed, real sim)
            errs: dict[str, tuple[float, float]] = {}  # position error (wu) of each player / disc last tick
            onset: dict[str, tuple[int, str]] = {}  # first tick that error moved by more than 0.003 wu
            prev_sim = {p["id"]: (p["x"], p["y"]) for p in snap["players"]}
            prev_cd_sim = list(snap.get("switch_cooldowns") or [])
            for k in range(a.n):
                pa, b = ticks[i + k], ticks[i + k + 1]
                act = np.zeros((6, 5), dtype=np.float32)
                for p in b["players"]:
                    pa_p = pa["players"][p["slot"]]
                    act[p["slot"]] = action_for(pa_p, p, ad)
                    if is_tap_throw(pa_p, p):
                        sim.debug_set_player_fields(p["slot"], {"prev_throw_hold": True, "tap_repress": is_tap_repress(pa_p, p)})
                    apply_snap_aim(sim, pa_p, p, ad, ticks[i + k - 1]["players"][p["slot"]] if i + k >= 1 else None,
                                   interp_of(b))
                for s_ in (b.get("_mv") or {}).get("late_af", ()):
                    sim.debug_set_player_fields(s_, {"late_attack": True})
                snap_pre = sim.get_snapshot()
                ids_before = {int(x["id"]) for x in snap_pre["boomerangs"]}
                movers_load.feed_stale_dirs(sim, pa, b, ad)
                set_step_timing(sim, pa, b)
                if "triggers" in b or "disc_fixed_order" in b:
                    pairs_pre, _ = match_discs(pa.get("discs", []), snap_pre["boomerangs"], ad, owner_slots(pa))
                    apply_recorded_callback_order(sim, b, {int(r["id"]): int(s["id"]) for r, s in pairs_pre}, ad)
                if has_powers:
                    powerup_load.feed(sim, pa, b, act)
                    powerup_load.feed_decoys(sim, ticks, i + k + 1, ad)
                sim.step(act)
                adopt_bot_throws(sim, pa, b, ids_before, ad)
                snap = sim.get_snapshot()
                if has_powers:
                    powerup_load.adopt_minis(sim, pa, b, snap["boomerangs"], lambda v: unity_vec_to_arena(v[0], v[1], ad, scale=1 / D))
                bad_movers = movers_load.compare(snap, b, ad) + (powerup_load.compare(snap, b, ad) if has_powers else [])
                if a.watch:
                    ws, wf, w0, w1 = a.watch.split(":")
                    if int(w0) <= b["tick"] <= int(w1) and (b.get("_mv") or {}).get("pf"):
                        rk, rs, _ = movers_load.PLAYER_FIELDS[wf]
                        rf = b["_mv"]["pf"][int(ws)] or {}
                        print(f"   w t{b['tick']} k{k + 1} {wf} real {float(rf.get(wf, float('nan'))) * rs:.6f} "
                              f"sim {float(sim.get_player_state(int(ws))[rk]):.6f} dt {b.get('update_dt_sum', 0):.6f} n{b.get('update_count')}")
                if a.fields:
                    now = {" ".join(x.split()[:2]): x.split(" ", 2)[2] for x in movers_load.field_diffs(sim, b)}
                    since = {q: since.get(q, (b["tick"], v)) for q, v in now.items() if "disarmsLeft" not in q}
                movers_load.sync_draws(sim, b)
                pdrift = 0.0
                pworst = None
                for p_ in b["players"]:
                    if p_["state"] in ("Alive", "Falling") and snap["players"][p_["slot"]]["alive"]:
                        rx_, ry_ = unity_pos_to_arena_pd(p_["pos"][0], p_["pos"][1], ad, wu_per_pd=D)
                        sp_ = snap["players"][p_["slot"]]
                        dd_ = math.hypot(sp_["x"] - rx_, sp_["y"] - ry_) * D
                        if dd_ > pdrift:
                            pdrift, pworst = dd_, p_
                prs, _ = match_discs(b.get("discs", []), snap["boomerangs"], ad, owner_slots(b))
                ddrift = max((math.hypot(*(np.subtract(unity_pos_to_arena_pd(r_["pos"][0], r_["pos"][1], ad, wu_per_pd=D),
                                                       (s_["x"], s_["y"])))) * D for r_, s_ in prs), default=0.0)
                if a.fields:
                    alive_ = [(f"slot{p_['slot']} pos", p_["pos"], snap["players"][p_["slot"]]) for p_ in b["players"]
                              if p_["state"] in ("Alive", "Falling") and snap["players"][p_["slot"]]["alive"]]
                    for q, rp_, s_ in alive_ + [(f"disc{r_['id']} pos", r_["pos"], s_) for r_, s_ in prs]:
                        ax_, ay_ = unity_pos_to_arena_pd(rp_[0], rp_[1], ad, wu_per_pd=D)
                        e_ = ((s_["x"] - ax_) * D, (s_["y"] - ay_) * D)
                        e0_ = errs.get(q, (0.0, 0.0))
                        if q not in onset and math.dist(e_, e0_) > 0.003:
                            onset[q] = (b["tick"], f"err {math.hypot(*e0_):.4f} -> {math.hypot(*e_):.4f} wu")
                        errs[q] = e_
                tag = (f"{Path(f).name} t{b['tick']} (k={k + 1}) [maxdrift player {pdrift:.2f} disc {ddrift:.2f} "
                       f"n={len(b.get('discs', []))}/{len(snap['boomerangs'])}]")
                if a.lunge:
                    for p_ in b["players"]:
                        pp_ = pa["players"][p_["slot"]]
                        sp_ = snap["players"][p_["slot"]]
                        if p_.get("is_lunging") and not pp_.get("is_lunging") and sp_["alive"] and p_.get("lunge_dir"):
                            lx_, ly_ = unity_vec_to_arena(p_["lunge_dir"][0], p_["lunge_dir"][1], ad, scale=1.0)
                            if math.hypot(lx_, ly_) > 1e-6:
                                da_ = math.degrees(abs((math.atan2(ly_, lx_) - sp_["facing"] + math.pi) % (2 * math.pi) - math.pi))
                                lunge_errs.append(da_)
                                if da_ > 1.0:
                                    q_ = pp_
                                    print(f"  [lunge] {tag} slot{p_['slot']} off {da_:.1f} deg bot={p_.get('is_bot')} "
                                          f"prev_lim={[round(v, 3) for v in (q_.get('last_input_move') or [])]} "
                                          f"lim={[round(v, 3) for v in (p_.get('last_input_move') or [])]} "
                                          f"inp_prev=({q_['inp'].get('mx', 0):.3f},{q_['inp'].get('my', 0):.3f}) "
                                          f"inp=({p_['inp'].get('mx', 0):.3f},{p_['inp'].get('my', 0):.3f}) "
                                          f"can_walk_prev={q_.get('can_walk')} a={p_['inp'].get('a')}/{p_['inp'].get('af')} "
                                          f"dash={p_.get('is_dashing')} stun_prev={q_.get('is_stunned')}")
                if a.lunge:
                    for p_ in b["players"]:
                        pp_ = pa["players"][p_["slot"]]
                        sp_ = snap["players"][p_["slot"]]
                        restart = float(p_.get("push_timer", 0) or 0) > float(pp_.get("push_timer", 0) or 0) + 1e-6
                        if restart and abs(float(p_.get("push_duration", 0) or 0) - 0.3) < 1e-4 and sp_["alive"]:
                            rvx_, rvy_ = unity_vec_to_arena(p_["vel"][0], p_["vel"][1], ad, scale=1.0)
                            da_ = math.degrees(abs((math.atan2(rvy_, rvx_) - math.atan2(sp_["vy"], sp_["vx"]) + math.pi) % (2 * math.pi) - math.pi))
                            shield_errs.append(da_)
                            if da_ > 0.5:
                                print(f"  [shield] {tag} slot{p_['slot']} vel dir off {da_:.2f} deg real |v| "
                                      f"{math.hypot(*p_['vel']) / D:.2f} sim |v| {math.hypot(sp_['vx'], sp_['vy']):.2f}")
                fdrift, fworst = 0.0, None
                if a.drift > 0:
                    for p_ in b["players"]:
                        sp_ = snap["players"][p_["slot"]]
                        if p_["state"] == "Alive" and sp_["alive"] and "up" in p_:
                            ux_, uy_ = unity_vec_to_arena(p_["up"][0], p_["up"][1], ad, scale=1.0)
                            da_ = abs((math.atan2(uy_, ux_) - sp_["facing"] + math.pi) % (2 * math.pi) - math.pi)
                            if math.degrees(da_) > fdrift:
                                fdrift, fworst = math.degrees(da_), p_
                if a.drift > 0 and fdrift > 2.0 and not (pdrift > a.drift or ddrift > a.drift):
                    q_ = fworst
                    found.append(("drift_facing", f"{tag} slot{q_['slot']} off {fdrift:.1f} deg dash={q_.get('is_dashing')}"
                                  f" lunge={q_.get('is_lunging')} atk={q_.get('is_attacking')} stun={q_.get('is_stunned')}"
                                  f" aim={q_.get('is_aiming')} bot={q_.get('is_bot')}"))
                    break
                if a.drift > 0 and (pdrift > a.drift or ddrift > a.drift):
                    what = "player" if pdrift > a.drift else "disc"
                    extra = ""
                    if pworst is not None and what == "player":
                        q_ = pworst
                        extra = (f" slot{q_['slot']} dash={q_.get('is_dashing')} lunge={q_.get('is_lunging')}"
                                 f" atk={q_.get('is_attacking')} stun={q_.get('is_stunned')} disc={q_.get('has_discs')}"
                                 f" walls={[m['state'][:3] for m in (b.get('moving_obstacles') or [])]}")
                    found.append((f"drift_{what}", f"{tag}{extra}"))
                    break
                found += [(c_, f"{tag} {m_}") for c_, m_ in bad_movers]
                # walls
                rw = real_walls(b, ad)
                for j, w in enumerate(snap.get("moving_walls") or []):
                    if j not in pair or pair[j] >= len(rw):
                        continue
                    rx, ry, rst = rw[pair[j]]
                    d = math.hypot(rx - w["x"], ry - w["y"]) * D
                    if rst != w.get("state"):
                        found.append(("wall_state", f"{tag} wall{j} real {rst} sim {w.get('state')} d={d:.2f}"))
                    elif d > WALL_TOL_WU:
                        found.append(("wall_pos", f"{tag} wall{j} {rst} off by {d:.3f} wu"))
                # switches: activation = cooldown rising
                rcd = [float(s.get("cooldown", 0)) for s in (b.get("switches") or [])]
                rcd_prev = [float(s.get("cooldown", 0)) for s in (pa.get("switches") or [])]
                scd = list(snap.get("switch_cooldowns") or [])
                for q in range(min(len(rcd), len(scd), len(rcd_prev), len(prev_cd_sim))):
                    r_on = rcd[q] > rcd_prev[q] + 1e-4
                    s_on = scd[q] > prev_cd_sim[q] + 1e-4
                    if r_on != s_on:
                        sw = (ad.get("switches") or [])[q] if q < len(ad.get("switches") or []) else None
                        info = ""
                        if sw:
                            cx, cy = sw["shape"]["cx"], sw["shape"]["cy"]
                            dists = []
                            for p in b["players"]:
                                if p["state"] != "Alive":
                                    continue
                                rx_, ry_ = unity_pos_to_arena_pd(p["pos"][0], p["pos"][1], ad, wu_per_pd=D)
                                sp_ = snap["players"][p["slot"]]
                                dists.append((math.hypot((rx_ - cx) * D, (ry_ - cy) * D), p["slot"],
                                              math.hypot((sp_["x"] - cx) * D, (sp_["y"] - cy) * D),
                                              math.hypot(sp_["x"] - rx_, sp_["y"] - ry_) * D))
                            if dists:
                                dd = min(dists)
                                info = f" | nearest slot{dd[1]} real {dd[0]:.2f} sim {dd[2]:.2f} wu from switch, drift {dd[3]:.2f}"
                            rdisc = min((math.hypot(unity_pos_to_arena_pd(x_["pos"][0], x_["pos"][1], ad, wu_per_pd=D)[0] * D - cx * D,
                                                    unity_pos_to_arena_pd(x_["pos"][0], x_["pos"][1], ad, wu_per_pd=D)[1] * D - cy * D)
                                         for x_ in (b.get("discs") or [])), default=99)
                            sdisc = min((math.hypot((x_["x"] - cx) * D, (x_["y"] - cy) * D) for x_ in snap["boomerangs"]), default=99)
                            info += f" | nearest disc real {rdisc:.2f} sim {sdisc:.2f} wu"
                        found.append(("switch", f"{tag} switch{q} {'real' if r_on else 'sim'}-only activation{info}"))
                prev_cd_sim = scd
                # teleports + alive
                for p in b["players"]:
                    s = p["slot"]
                    sp = snap["players"][s]
                    rpx, rpy = unity_pos_to_arena_pd(p["pos"][0], p["pos"][1], ad, wu_per_pd=D)
                    qx, qy = unity_pos_to_arena_pd(pa["players"][s]["pos"][0], pa["players"][s]["pos"][1], ad, wu_per_pd=D)
                    rj = math.hypot(rpx - qx, rpy - qy) * D > JUMP_WU and p["state"] == "Alive"
                    px, py = prev_sim.get(s, (sp["x"], sp["y"]))
                    sj = math.hypot(sp["x"] - px, sp["y"] - py) * D > JUMP_WU and sp["alive"]
                    if rj != sj:
                        dr = math.hypot(px - qx, py - qy) * D  # sim vs real before the jump
                        found.append(("teleport", f"{tag} slot{s} {'real' if rj else 'sim'}-only jump | real "
                                      f"({qx*D:.2f},{qy*D:.2f})->({rpx*D:.2f},{rpy*D:.2f}) sim ({px*D:.2f},{py*D:.2f})->"
                                      f"({sp['x']*D:.2f},{sp['y']*D:.2f}) drift {dr:.2f} wu"))
                    real_alive = p["state"] == "Alive"
                    if real_alive != (bool(sp["alive"]) and not sp.get("falling")) and pa["players"][s]["state"] == "Alive":
                        found.append(("death", f"{tag} slot{s} dies in {'sim' if real_alive else 'real'} only"))
                if a.trace:
                    ts, t0_, t1_ = (int(v) for v in a.trace.split(":"))
                    if t0_ <= b["tick"] <= t1_:
                        p = b["players"][ts]
                        rpx, rpy = unity_pos_to_arena_pd(p["pos"][0], p["pos"][1], ad, wu_per_pd=D)
                        sp = snap["players"][ts]
                        print(f"   t{b['tick']} real ({rpx:.3f},{rpy:.3f}) {p['state']} dash={p.get('is_dashing')} "
                              f"vel={p.get('vel')} | sim ({sp['x']:.3f},{sp['y']:.3f}) v=({sp['vx']:.2f},{sp['vy']:.2f}) "
                              f"dash={sp['dashing']} | real atk={p.get('is_attacking')} melee={p.get('melee_timer')} rot={p.get('rot_z')} "
                              f"inp={p.get('inp')} | sim slash={sp.get('slashing')} st={sp.get('slash_timer')} face={sp['facing']:.3f}"
                              f" swcd={[round(c_, 2) for c_ in snap.get('switch_cooldowns') or []]}"
                              f" real swcd={[round(float(x_['cooldown']), 2) for x_ in b.get('switches') or []]}")
                        if os.environ.get("MP_DUMP"):
                            print("      sim player:", {k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in sp.items()
                                                       if k_ not in ("x", "y", "vx", "vy")})
                            for bb_ in snap["boomerangs"]:
                                print("      sim disc:", {k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in bb_.items()
                                                         if k_ in ("id", "owner", "owner_id", "state", "x", "y", "vx", "vy")})
                prev_sim = {p["id"]: (p["x"], p["y"]) for p in snap["players"]}
                if found:
                    break  # first divergence only: after it the worlds differ anyway
            ended = (i + a.n, not found)
            if not found:
                clean += 1
                continue
            cat, msg = found[0]
            first[cat] += 1
            for c, m in found:
                counts[c] += 1
                examples.setdefault(c, []).append(m)
            if a.v:
                for c, m in found:
                    print(f"  [{c}] {m}")
                if a.fields:
                    for q, (t_, v_) in sorted(since.items(), key=lambda e: e[1][0])[:8]:
                        print(f"      since t{t_}: {q} real/sim {v_}")
                    for q, (t_, v_) in sorted(onset.items(), key=lambda e: e[1][0])[:4]:
                        print(f"      onset t{t_}: {q} {v_}")
    if shield_errs:
        se = sorted(shield_errs)
        print(f"shield hits {len(se)}: >0.5deg {sum(x > 0.5 for x in se)}, median {se[len(se)//2]:.3f}, max {se[-1]:.1f}")
    if lunge_errs:
        le = sorted(lunge_errs)
        print(f"lunge starts {len(le)}: >1deg {sum(x > 1 for x in le)}, median {le[len(le)//2]:.3f}, max {le[-1]:.1f}")
    print(f"windows {windows}, clean {clean} ({100 * clean / max(1, windows):.1f}%)")
    print("first divergence per window:", dict(first))
    for c, ms in examples.items():
        print(f"--- {c} ({len(ms)}), e.g.")
        for m in ms[:6]:
            print("   ", m)


if __name__ == "__main__":
    main()
