"""Allen: "the opponent can always just react frame perfect and just dash away?" An unarmed enemy who stands still, open line; we slash or tap a throw. He does the best of
8 dashes, 8 walks and a slash, starting N ticks after our BUTTON goes down (1 = the first tick a perfect player can; 0 = the same tick, a lucky guess).
  python -m allen_bot.probes.frameperfect OUT.json MAP SPOTS"""
import json, sys, numpy as np
from collections import defaultdict
from bfu_sim._sim_core import SimCore
from training.bridge_obs import load_arena_dict, load_game_constants
C = json.dumps(load_game_constants()); z = np.zeros((6, 5), np.float32); T = 4; GAPS = (1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25); REACT = (0, 1, 2, 3, 4, 6)
SAVE = [("dash", k) for k in (4, 2, 6, 3, 5, 1, 7, 0)] + [("slash", 0)] + [("walk", k) for k in range(8)]  # dash k: k * 45 degrees from the line to us, 4 = straight away


def rot(u, k, n): t = 2 * np.pi * k / n; return np.array([u[0] * np.cos(t) - u[1] * np.sin(t), u[1] * np.cos(t) + u[0] * np.sin(t)])


def go(sim, me, u, gap, way, opt, react, cd):
    """(1 he dies / -1 we die / 0 neither / -2 he knocked the disc out of our hand first, ticks from our button to that)"""
    sim.reset(1)
    for _ in range(80): sim.step(z)
    him = me + u * gap; f = float(np.arctan2(u[1], u[0])); base = dict(vx=0., vy=0., vs_x=0., vs_y=0.)
    sim.set_player_state(0, dict(x=float(me[0]), y=float(me[1]), boomerangs_held=1, facing=f, **base)); sim.set_player_state(1, dict(x=float(him[0]), y=float(him[1]), boomerangs_held=0, facing=f + np.pi, **base))
    if cd: sim.set_player_state(1, dict(dash_cd=2.5))
    kind, k = opt; t0 = T + react
    for t in range(T + 45):
        a = z.copy()
        if way == "throw":
            if t <= T + 2: a[0, :2] = u
            if T <= t < T + 2: a[0, 2] = 1
        else:
            if t in (T - 1, T): a[0, :2] = u
            if T <= t < T + 2: a[0, 4] = 1
        if kind != "stand" and t >= t0:
            a[1, :2] = rot(-u, k, 8)
            if kind in ("dash", "slash") and t < t0 + 2: a[1, 3 if kind == "dash" else 4] = 1
        sim.step(a); p, q = sim.get_snapshot()["players"][:2]
        if not q["alive"]: return 1, t - T + 1
        if not p["alive"]: return -1, t - T + 1
    return 0, 0


if __name__ == "__main__":
    out, m, spots = sys.argv[1], sys.argv[2], int(sys.argv[3]); rng = np.random.default_rng(len(m)); R = defaultdict(list); W = defaultdict(int); tm = defaultdict(list)
    sim = SimCore(C, json.dumps(load_arena_dict(m)), 0, 2, False, False, obs_version=2); sim.reset(1); c = np.array([[p["x"], p["y"]] for p in sim.get_snapshot()["players"][:2]]).mean(0); got = 0
    for _ in range(400):
        if got >= spots: break
        me = c + rng.uniform(-8, 8, 2); u = rot(np.array([1., 0.]), rng.uniform(0, 16), 16)
        if go(sim, me, u, 6., "throw", ("stand", 0), 0, 0)[0] != 1: continue  # open line with room behind him
        got += 1
        for w in ("slash", "throw"):
            for g in GAPS:
                r, t = go(sim, me, u, g, w, ("stand", 0), 0, 0); R[f"{w}|stand|0|{g}"].append(r == 1)
                if r != 1: continue
                tm[f"{w}|{g}"].append(t)
                for cd in (0, 1):
                    for n in REACT:
                        ok = True
                        for o in SAVE:
                            if cd and o[0] == "dash": continue
                            if go(sim, me, u, g, w, o, n, cd)[0] != 1: ok = False; W[f"{w}|{cd}|{n}|{o[0]}{o[1] if o[0] == 'dash' else ''}"] += 1; break
                        R[f"{w}|{cd}|{n}|{g}"].append(ok)
    json.dump(dict(R=R, W=W, tm=tm, spots=got), open(out, "w")); print(m, got, "spots")
