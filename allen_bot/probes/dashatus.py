"""D202 (Allen: "the moments where they dash at us. what's the counterplay there? can we like walk backwards and space them out to slash them?"), in the simulator.
He has no disc, stands GAP away and dashes straight at us at tick 0. From tick 2 (we see it, one decision) we stand, walk back, walk aside, dash back or dash aside, and slash or tap a throw at him at tick S.
Afterwards he does nothing, slashes, or dashes on as soon as he can.   python -m allen_bot.probes.dashatus OUT.json MAP SPOTS"""
import json, sys, numpy as np
from bfu_sim._sim_core import SimCore
from training.bridge_obs import load_arena_dict, load_game_constants
from allen_bot.probes.frameperfect import C, rot, z

GAPS = (2.5, 3.6, 4.5, 5., 5.5, 6., 7.); T = 4; SLASH = (2, 8, 10, 12, 14, 16, 18, 22, 28, 34, 38)
MOVES = ("stand", "walk back", "walk back aside", "walk aside", "walk in aside", "dash back", "dash aside")
TURN = {"walk back": 4, "walk back aside": 3, "walk aside": 2, "walk in aside": 1, "dash back": 4, "dash aside": 2}  # times 45 degrees from the line to him
THEN = ("nothing", "slash", "dash")


def go(sim, me, u, gap, move, s_at, then, log=None, throw=False):
    """-> (he dies, we die, disc knocked away, we were stunned, tick of his death)"""
    sim.reset(1)
    for _ in range(80): sim.step(z)
    him = me + u * gap; f = float(np.arctan2(u[1], u[0])); base = dict(vx=0., vy=0., vs_x=0., vs_y=0.); stun = False
    sim.set_player_state(0, dict(x=float(me[0]), y=float(me[1]), boomerangs_held=1, facing=f, **base)); sim.set_player_state(1, dict(x=float(him[0]), y=float(him[1]), boomerangs_held=0, facing=f + np.pi, **base)); p, q = sim.get_snapshot()["players"][:2]; was = 1
    for t in range(T + 60):
        a = z.copy(); k = t - T; d = np.array([q["x"] - p["x"], q["y"] - p["y"]]); d = d / max(np.hypot(*d), 1e-6)
        if k >= -1: a[1, :2] = -u
        if 0 <= k < 2: a[1, 3] = 1
        if k > 6 and then != "nothing" and not q["dashing"]:
            a[1, :2] = -d
            if k % 2: a[1, 4 if then == "slash" else 3] = 1
        if k >= 1 and move != "stand":
            a[0, :2] = rot(u, TURN[move], 8)
            if "dash" in move and 2 <= k < 4: a[0, 3] = 1
            if "dash" in move and k >= 4: a[0, :2] = 0
        if s_at is not None and k >= s_at - 1:
            a[0, :2] = d
            if s_at <= k < s_at + 2: a[0, 2 if throw else 4] = 1
        sim.step(a); p, q = sim.get_snapshot()["players"][:2]; stun |= bool(p["stunned"])
        if log is not None: log.append((k, round(float(np.hypot(q["x"] - p["x"], q["y"] - p["y"])), 2), int(q["dashing"]), int(q["stunned"]), int(p["stunned"]), round(q["dash_cd"], 2), round(float(np.hypot(q["vx"], q["vy"])), 1)))
        if not q["alive"]: return 1, 0, 0, stun, k
        if not p["alive"]: return 0, 1, 0, stun, k
        if sim.get_player_state(0)["boomerangs_held"] == 0 and not throw: return 0, 0, 1, stun, k
    return 0, 0, 0, stun, None


if __name__ == "__main__":
    if len(sys.argv) > 4: MOVES, GAPS, SLASH = tuple(x for x in MOVES if "walk" in x), (4., 4.5, 5., 5.25, 5.5, 6., 6.5), (10, 12, 14, 16, 18, 22)  # only the walks
    out, m, spots = sys.argv[1], sys.argv[2], int(sys.argv[3]); rng = np.random.default_rng(len(m)); R = []
    sim = SimCore(C, json.dumps(load_arena_dict(m)), 0, 2, False, False, obs_version=2); sim.reset(1); c = np.array([[p["x"], p["y"]] for p in sim.get_snapshot()["players"][:2]]).mean(0); got = 0
    from allen_bot.probes.frameperfect import go as shot
    for _ in range(400):
        if got >= spots: break
        me = c + rng.uniform(-7, 7, 2); u = rot(np.array([1., 0.]), rng.uniform(0, 16), 16)
        if any(shot(sim, me, v, 6., "throw", ("stand", 0), 0, 0)[0] != 1 for v in (u, -u, rot(u, 1, 4))): continue  # room in front, behind and at the side
        got += 1
        for g in GAPS:
            for mv in MOVES:
                for th in THEN:
                    R.append((g, mv, th, None, *go(sim, me, u, g, mv, None, th)))
                    for s in SLASH:
                        R.append((g, mv, th, s, *go(sim, me, u, g, mv, s, th))); R.append((g, mv, th, -s, *go(sim, me, u, g, mv, s, th, throw=True)))
        if got == 1:
            for g in (2., 3.6, 5.5): L = []; go(sim, me, u, g, "stand", None, "nothing", L); print(m, "gap", g, "(tick, distance, he dashes, he stunned, we stunned, his dash clock, his speed)", L[4:44:3])
    json.dump(R, open(out, "w")); print(m, got, "spots")
