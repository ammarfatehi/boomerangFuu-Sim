"""D237 (Allen: "Shouldn't it be learning that seat 1, it could dash in, but then seat 2, it couldn't dash in, or vice versa?"): the same fight twice, only the player numbers traded.
A and B stand GAP apart, facing each other, and each follows a plan; B starts LATE ticks after A. Played once with A as player 1 and once with A as player 2.
  python -m allen_bot.probes.seat OUT.json SPOTS SECONDS MAP..."""
import json, sys, time, numpy as np
from collections import defaultdict
from bfu_sim._sim_core import SimCore
from training.bridge_obs import load_arena_dict
from allen_bot.probes.frameperfect import C, rot, z

T, GAPS, LATE = 4, (2., 3., 4., 5., 6., 7.), (0, 1, 2, 3, 4, 6)
PLANS = {"slash": (None, 0), "dash": (0, None), "dash, slash early": (0, 3), "dash, slash late": (0, 7), "dash, slash at the end": (0, 12)}  # tick of the dash button, of the slash button


def go(sim, me, u, gap, a_plan, b_plan, late, armed, first):
    """first: A is player 1. -> (A dead, B dead, A stunned, B stunned, A lost the disc, B lost the disc)"""
    sim.reset(1)
    for _ in range(80): sim.step(z)
    A, B = (0, 1) if first else (1, 0); him = me + u * gap; f = float(np.arctan2(u[1], u[0])); base = dict(vx=0., vy=0., vs_x=0., vs_y=0.)
    sim.set_player_state(A, dict(x=float(me[0]), y=float(me[1]), boomerangs_held=armed[0], facing=f, **base)); sim.set_player_state(B, dict(x=float(him[0]), y=float(him[1]), boomerangs_held=armed[1], facing=f + np.pi, **base))
    r = [0] * 6
    for t in range(T + 40):
        a = z.copy()
        for w, to, plan, t0 in ((A, u, a_plan, T), (B, -u, b_plan, T + late)):
            if t >= t0 - 1: a[w, :2] = to
            for k, b in zip(plan, (3, 4)):
                if k is not None and t0 + k <= t < t0 + k + 2: a[w, b] = 1
        sim.step(a); s = sim.get_snapshot()["players"][:2]
        r[2] |= bool(s[A]["stunned"]); r[3] |= bool(s[B]["stunned"]); r[0], r[1] = int(not s[A]["alive"]), int(not s[B]["alive"])
        if r[0] or r[1]: break
        r[4] |= armed[0] and sim.get_player_state(A)["boomerangs_held"] == 0; r[5] |= armed[1] and sim.get_player_state(B)["boomerangs_held"] == 0
    return tuple(int(x) for x in r)


if __name__ == "__main__":
    out, spots, secs, R, t0 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), [], time.time()
    for m in sys.argv[4:]:
        rng = np.random.default_rng(len(m)); sim = SimCore(C, json.dumps(load_arena_dict(m)), 0, 2, False, False, obs_version=2); sim.reset(1); c = np.array([[p["x"], p["y"]] for p in sim.get_snapshot()["players"][:2]]).mean(0); got = 0; t1 = time.time()
        for _ in range(400):
            if got >= spots or time.time() - t1 > secs / len(sys.argv[4:]): break
            me = c + rng.uniform(-7, 7, 2); u = rot(np.array([1., 0.]), rng.uniform(0, 16), 16)
            if go(sim, me, u, 3., PLANS["slash"], (None, None), 0, (1, 0), True)[1] != 1: continue  # open ground between them
            got += 1
            for gap in GAPS:
                for pa in PLANS:
                    for pb in PLANS:
                        for late in LATE:
                            for armed in ((1, 1), (1, 0)):
                                if rng.random() < .25: R.append((m, gap, pa, pb, late, armed, go(sim, me, u, gap, PLANS[pa], PLANS[pb], late, armed, True), go(sim, me, u, gap, PLANS[pa], PLANS[pb], late, armed, False)))
        print(m, got, "spots", len(R), "fights", round(time.time() - t0), "s", flush=True)
    json.dump(R, open(out, "w"))
