"""D204 (Allen: "the nearest point on that kill circumference to us that isn't in the path of their dash"): he has no disc and dashes straight at us from GAP. Is there a place we can still get to,
walking or dashing any of 16 ways from tick REACT on, from which a slash kills him as his dash ends? Every way and every slash tick, worst case over what he does next (nothing, slash, dash).
  python -m allen_bot.probes.dodgespot OUT.json MAP SPOTS"""
import json, sys, numpy as np
from bfu_sim._sim_core import SimCore
from training.bridge_obs import load_arena_dict
from allen_bot.probes.frameperfect import C, go as shot, rot, z

GAPS = (2.5, 3.6, 4.5, 5.5); T = 4; REACT = (2, 4); SLASH = (6, 8, 10, 12, 14, 16, 18, 22, 26, 30)


def go(sim, me, u, gap, kind, k, react, s_at, then):
    """-> (he dies, hit and stunned, where we stood when we slashed: along his dash and beside it, how far from him then)"""
    sim.reset(1)
    for _ in range(80): sim.step(z)
    him = me + u * gap; f = float(np.arctan2(u[1], u[0])); base = dict(vx=0., vy=0., vs_x=0., vs_y=0.); stun, at = False, None
    sim.set_player_state(0, dict(x=float(me[0]), y=float(me[1]), boomerangs_held=1, facing=f, **base)); sim.set_player_state(1, dict(x=float(him[0]), y=float(him[1]), boomerangs_held=0, facing=f + np.pi, **base)); p, q = sim.get_snapshot()["players"][:2]
    for t in range(T + s_at + 8):
        a = z.copy(); n = t - T; d = np.array([q["x"] - p["x"], q["y"] - p["y"]]); d = d / max(np.hypot(*d), 1e-6)
        if n >= -1: a[1, :2] = -u
        if 0 <= n < 2: a[1, 3] = 1
        if n > 6 and then != "nothing" and not q["dashing"]:
            a[1, :2] = -d
            if n % 2: a[1, 4 if then == "slash" else 3] = 1
        if n >= react - 1:
            a[0, :2] = rot(u, k, 16)
            if kind == "dash" and react <= n < react + 2: a[0, 3] = 1
        if n >= s_at - 1:
            a[0, :2] = d
            if n == s_at: at = [float((np.array([p["x"], p["y"]]) - him) @ -u), float(np.abs((np.array([p["x"], p["y"]]) - him) @ rot(u, 1, 4))), float(np.hypot(q["x"] - p["x"], q["y"] - p["y"]))]
            if s_at <= n < s_at + 2: a[0, 4] = 1
        sim.step(a); p, q = sim.get_snapshot()["players"][:2]; stun |= bool(p["stunned"])
        if not q["alive"]: return 1, stun, at
        if not p["alive"] or sim.get_player_state(0)["boomerangs_held"] == 0: return 0, stun, at
    return 0, stun, at


if __name__ == "__main__":
    out, m, spots = sys.argv[1], sys.argv[2], int(sys.argv[3]); rng = np.random.default_rng(100 + len(m)); R = []
    sim = SimCore(C, json.dumps(load_arena_dict(m)), 0, 2, False, False, obs_version=2); sim.reset(1); c = np.array([[p["x"], p["y"]] for p in sim.get_snapshot()["players"][:2]]).mean(0); got = 0
    for _ in range(600):
        if got >= spots: break
        me = c + rng.uniform(-7, 7, 2); u = rot(np.array([1., 0.]), rng.uniform(0, 16), 16)
        if any(shot(sim, me, rot(u, i, 4), 6., "throw", ("stand", 0), 0, 0)[0] != 1 for i in range(4)): continue  # room on all four sides
        got += 1
        for g in GAPS:
            for react in REACT:
                for kind in ("walk", "dash"):
                    for k in range(16):
                        for s in SLASH:
                            if s <= react + 1: continue
                            ok = True
                            for th in ("nothing", "slash", "dash"):
                                r, stun, at = go(sim, me, u, g, kind, k, react, s, th)
                                if not r: ok = False; break
                            R.append((got, g, react, kind, k, s, int(ok), int(stun), at))
    json.dump(R, open(out, "w"), default=float); print(m, got, "spots")
