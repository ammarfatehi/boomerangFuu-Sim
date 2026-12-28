"""D200 (Allen: "if they dash to escape our slash, we could throw right after?"): at an enemy without a disc, close by: throw, slash, or slash and then throw?
  python -m allen_bot.slashthrow run OUT.json NET.pt OPP SEED SECONDS      python -m allen_bot.slashthrow show OUT.json...
Whole rounds. We hold a disc, he does not, 1 to 5 away, open line, the stick aims, slash and throw both open: by lot the net's own choice, a throw at once, a slash, or a slash and
then a throw (aimed ahead of him) at the first decision it opens, standing until then if he is still alive; or no slash: standing until he has dashed (.5 s at most), then that throw. Not again in that match for 1.5 s."""
import json
import sys
import time

import numpy as np

ARMS = ("own choice", "throw", "slash", "slash, then throw", "his dash, then throw")
TAP = 25.6


def lead(e, v):
    """Angle from the line to him to where a tap meets him, if he goes on as now."""
    s = 0.0
    for _ in range(6):
        s = np.hypot(*(e + v * s)) / TAP
    q = e + v * min(s, 0.3)
    return np.arctan2(e[0] * q[1] - e[1] * q[0], e @ q)


def run(out, net, opp, seed, secs, N=32):
    import torch
    from allen_bot.aimbot import P_VEL
    from allen_bot.aimuse import fell
    from allen_bot.lstm import Runner
    from allen_bot.menu import KIND, MOVES, SLASH, STAND_I, THROW, stuck
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); go = Runner(p, N); rng = np.random.default_rng(seed); ang = np.array([a for _, a in MOVES]); gone, wait, live, done = np.zeros(N, bool), np.zeros(N, int), {}, []; hi = rng.choice((3.5, 5.0), N); t = rounds = 0; stop = time.time() + secs
    sl, th = (np.flatnonzero(KIND == k) for k in (SLASH, THROW)); near = lambda idx, x: idx[np.argmin(np.abs((ang[idx] - x + np.pi) % (2 * np.pi) - np.pi))]; s0, t0 = near(sl, 0.0), near(th, 0.0)
    with torch.no_grad():
        while time.time() < stop:
            t += 1; f = np.array(env.learner_obs()); o = np.nan_to_num(env.obs[:, 0].copy()); ai = env.get_arena_indices(); wh = env.arena_wh[ai]; e = o[:, 14:16] * wh; far = np.maximum(np.hypot(*e.T), 1e-3); u = e / far[:, None]; E = o[:, 14:]; v = E[:, 2:4] * P_VEL
            L = go.logits(torch.from_numpy(f)); l0 = L[0].numpy(); a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1); st = np.asarray(stuck(f)).astype(bool)
            m = env.alive[:, 0].astype(bool) & (t >= wait) & (o[:, 6] > .5) & (E[:, 4] > .5) & (E[:, 7] < .5) & (E[:, 10] < .5) & (E[:, 13] < .5) & ~st & (l0[:, t0] > -1e6) & (l0[:, s0] > -1e6) & (far > 1) & (far < hi)
            if m.any():
                r = np.flatnonzero(m); me = env.arena_centers[ai][r] + o[r, :2] * wh[r] * .5
                m[r[env.live.cast(r, *(x.astype(np.float32) for x in (me[:, 0], me[:, 1], u[r, 0], u[r, 1], far[r] - .5)), .35)[0]]] = False
            for j, s in live.items():
                k = t - s["t"]
                if E[j, 10] > .5 and s["dash"] is None: s["dash"] = k
                if k == 30: s["armed"] = bool(o[j, 6] > .5)
                if s["arm"] == 4 and s["dash"] is None and k <= 15:
                    if l0[j, STAND_I] > -1e6 and o[j, 6] > .5: a[j, 0] = STAND_I
                elif s["arm"] == 4 and s["dash"] is None: s["thrown"] = s["thrown"] or -2  # he did not dash: its own play goes on
                if (s["arm"] == 3 or s["arm"] == 4 and s["dash"] is not None) and s["he"] is None and s["we"] is None and s["thrown"] is None and k <= 30 and E[j, 4] > .5:
                    if o[j, 6] < .5: s["thrown"] = -1  # lost the disc
                    elif l0[j, th].max() > -1e6 and not st[j]: a[j, 0] = near(th[l0[j, th] > -1e6], lead(e[j], v[j])); s["thrown"], s["at"] = k, float(far[j])
                    elif l0[j, STAND_I] > -1e6: a[j, 0] = STAND_I
            for j in np.flatnonzero(m):
                arm = int(rng.integers(5)); wait[j] = t + 45; hi[j] = rng.choice((3.5, 5.0)); pid = int(np.clip(round(E[j, 14]), 0, 5))
                if arm: a[j, 0] = t0 if arm == 1 else STAND_I if arm == 4 else s0
                live[j] = dict(arm=arm, t=t, far=float(far[j]), cd=float(env.fe.opp_dash_cd[j, pid]) * .55, stun=bool(E[j, 12] > .5), kind=int(KIND[a[j, 0]]), dash=None, thrown=None, at=None, he=None, we=None, armed=None)
            env.step(a); go.reset(env.ended); infos = env.pop_infos(); d = fell(env, infos, gone); us = ~np.asarray(env.seat_alive)[:, 0].astype(bool); over = {x["env"]: x for x in infos}
            for j, s in list(live.items()):
                k = t - s["t"] + 1; x = over.get(j)
                if d[j] and s["he"] is None: s["he"] = k
                if (us[j] or (x and x["win"] <= 0)) and s["we"] is None: s["we"] = k
                if x or k >= 45: s["win"] = x and float(x["win"]); done.append(live.pop(j))
            for j in over: rounds += 1; wait[j] = 0
    json.dump(dict(opp=opp, net=net, rounds=rounds, done=done), open(out, "w")); print(opp[-20:], rounds, "rounds", len(done), "moments")


def show(files):
    D = [json.load(open(f)) for f in files]; A = [s for d in D for s in d["done"]]; n = sum(d["rounds"] for d in D); print(f"{n} rounds, {len(A)} moments, {len(A) / max(n, 1):.2f} a round")
    def row(name, g):
        if not g: return
        he = lambda T: np.mean([s["he"] is not None and s["he"] <= T and (s["we"] is None or s["he"] <= s["we"]) for s in g]); x = he(30)
        print(f"  {name:20s} n={len(g):3d}  he dies within .27 s {he(8):4.0%}, .5 s {he(15):4.0%}, 1 s {x:4.0%} +- {1.96 * (x * (1 - x) / len(g)) ** .5:3.0%}  we die within 1.5 s {np.mean([s['we'] is not None for s in g]):4.0%}  he dashes within .27 s {np.mean([s['dash'] is not None and s['dash'] <= 8 for s in g]):4.0%}")
    for lo, hi in ((1, 5), (1, 3), (3, 4), (4, 5)):
        print(f"{lo} to {hi} away")
        for k, name in enumerate(ARMS): row(name, [s for s in A if s["arm"] == k and lo <= s["far"] < hi])
    for arm in (3, 4):
        g = [s for s in A if s["arm"] == arm and (s["thrown"] or 0) > 0]; print(f"{ARMS[arm]}: the throw was needed {len(g)} times, {np.median([s['thrown'] for s in g]) / 30 if g else 0:.2f} s after the start at {np.median([s['at'] for s in g]) if g else 0:.1f} away, he died within .5 s of it {np.mean([s['he'] is not None and s['he'] - s['thrown'] <= 15 for s in g]) if g else 0:.0%}")
        g = [s for s in g if s["dash"] is not None and s["dash"] <= s["thrown"]]; print(f"   of these after he had dashed: {len(g)}, died {np.mean([s['he'] is not None and s['he'] - s['thrown'] <= 15 for s in g]) if g else 0:.0%}")


if __name__ == "__main__":
    a = sys.argv[1:]; show(a[1:]) if a[0] == "show" else run(*a[1:4], int(a[4]), float(a[5]))
