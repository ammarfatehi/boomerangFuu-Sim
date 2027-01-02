"""Row 227: where on a map does a switch squish somebody who stands still?   bfu run allen_bot/probes/squishmap.py [maze]
Both ways the walls can stand, every place within 2.5 of a stop of a moving wall, .25 apart: a switch is hit, and is he dead by the wall?"""
import sys

import numpy as np

STEP = .25


def one(job):
    arena, turned, pts = job
    from allen_bot.slashaudit import _new
    z = np.zeros(5, np.float32); out = []

    def hit(en, mi, k):
        s = mi["switches"][k]; x, y = s["x"] + .9 * s["up_x"], s["y"] + .9 * s["up_y"]
        en._sim.debug_set_player_pose(0, x, y, float(np.arctan2(s["y"] - y, s["x"] - x))); return np.array([-s["up_x"], -s["up_y"], 0, 0, 1], np.float32)
    for x, y in pts:
        en = _new(arena, 3); mi = en.get_map_info()
        for _ in range(90): en.step({"player_0": z, "player_1": z})
        if turned:
            a = hit(en, mi, 0)
            for t in range(140): en.step({"player_0": a if t < 2 else z, "player_1": z})
        a = hit(en, mi, 0); en._sim.debug_set_player_pose(1, x, y, 0.); dead = -1
        for t in range(40):
            en.step({"player_0": a if t < 2 else z, "player_1": z})
            if np.asarray(en._sim.get_tick_extra())[1, 7]: dead = t; break
            if len(en.agents) < 2: break
        out.append((turned, x, y, dead))
    return out


if __name__ == "__main__":
    from allen_bot.cores import CHECKS, crew
    from allen_bot.slashaudit import _new
    arena = (sys.argv[1:] or ["maze"])[0]; mi = _new(arena, 3).get_map_info()
    for i, m in enumerate(mi["moving_walls"]): print("wall", i, "stops", [(round(p["x"], 2), round(p["y"], 2)) for p in m["positions"]], {k: v for k, v in mi["solid_walls"][m["wall_index"]].items() if k != "vertices"})
    for s in mi["switches"]: print("switch", round(s["x"], 2), round(s["y"], 2), "faces", s["up_x"], s["up_y"], "moves", s["targets"])
    P = sorted({(round(p["x"] / STEP + i) * STEP, round(p["y"] / STEP + j) * STEP) for m in mi["moving_walls"] for p in m["positions"] for i in range(-10, 11) for j in range(-10, 11)})
    jobs = [(arena, t, P[k::16]) for t in (0, 1) for k in range(16)]
    with crew(*CHECKS).Pool(4) as p: R = [x for r in p.map(one, jobs, chunksize=1) for x in r]
    for t in (0, 1):
        D = [(x, y, d) for u, x, y, d in R if u == t and d >= 0]; print(f"walls {'turned' if t else 'as at the start'}: {len(D)} of {len(P)} places kill = {len(D) * STEP ** 2:.1f} square units; ticks until dead {min([d for *_, d in D], default=0)} to {max([d for *_, d in D], default=0)}")
        for i, m in enumerate(mi["moving_walls"]):
            g = m["positions"][1 - t]; E = [(x, y) for x, y, _ in D if min(range(len(mi["moving_walls"])), key=lambda j: (mi["moving_walls"][j]["positions"][1 - t]["x"] - x) ** 2 + (mi["moving_walls"][j]["positions"][1 - t]["y"] - y) ** 2) == i]
            if E: a = np.array(E); print("   wall", i, "goes to", round(g["x"], 2), round(g["y"], 2), ":", len(E), "places, x", a[:, 0].min(), a[:, 0].max(), "y", a[:, 1].min(), a[:, 1].max())
