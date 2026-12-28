"""D202 (Allen: "the moments where they dash at us. what's the counterplay there? can we like walk backwards and space them out to slash them?"), in real rounds.
  python -m allen_bot.dashcounter run OUT.json NET.pt OPP SEED SECONDS      python -m allen_bot.dashcounter show OUT.json...
A moment: he has no disc and has just begun a dash at us (within 35 degrees), we hold ours and can move, open line, within 9. By lot: the net's own play; or stand, walk back, walk aside until his
dash is over and then slash if he is in reach; or dash aside and play on. The three with a slash also slash his disc away within 3.5. Until somebody dies, he has his disc back, or 1.5 s."""
import json
import sys
import time
from collections import Counter

import numpy as np

ARMS = ("own play", "stand, slash", "walk back, slash", "walk aside, slash", "dash aside, play on"); REACH = 4.2


def run(out, net, opp, seed, secs, N=32):
    import torch
    from allen_bot.aimbot import B_VEL, N_DISC, V2_DISC_OFF, V2_DISC_W
    from allen_bot.aimuse import fell
    from allen_bot.lstm import Runner
    from allen_bot.menu import DASH, KIND, MOVES, SLASH, STAND_I, WALK, stuck
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); go = Runner(p, N); rng = np.random.default_rng(seed); ang = np.array([a for _, a in MOVES]); seen = Counter(); gone, was, live, done = np.zeros(N, bool), np.ones(N, bool), {}, []; t = rounds = 0; stop = time.time() + secs
    I = {k: np.flatnonzero(KIND == k) for k in (WALK, DASH, SLASH)}; at = lambda k, x: I[k][np.argmin(np.abs((ang[I[k]] - x + np.pi) % (2 * np.pi) - np.pi))]
    with torch.no_grad():
        while time.time() < stop:
            t += 1; f = np.array(env.learner_obs()); o = np.nan_to_num(env.obs[:, 0].copy()); ai = env.get_arena_indices(); wh = env.arena_wh[ai]; E = o[:, 14:]; e = E[:, :2] * wh; far = np.maximum(np.hypot(*e.T), 1e-3); u = e / far[:, None]
            D = o[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(N, N_DISC, V2_DISC_W); st = np.asarray(stuck(f)).astype(bool); turn = lambda j, z: np.arctan2(u[j, 0] * z[1] - u[j, 1] * z[0], u[j] @ z)
            L = go.logits(torch.from_numpy(f)); l0 = L[0].numpy(); a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1); pid = np.clip(np.rint(E[:, 14]).astype(int), 0, 5)
            al = env.alive[:, 0].astype(bool) & (E[:, 4] > .5); mine, his, dash = o[:, 6] > .5, E[:, 7] > .5, al & (E[:, 10] > .5); v = E[:, 2:4]; cos = -(v * u).sum(1) / np.maximum(np.hypot(*v.T), 1e-6)
            new = dash & ~was & ~his & (cos > .82) & (far < 9) & (far > 1) & env.alive[:, 0].astype(bool); busy = (o[:, 9] > .5) | (o[:, 11] > .5) | st
            for j in np.flatnonzero(new): seen["all"] += 1; seen["we have no disc" if not mine[j] else "we are stunned" if o[j, 11] > .5 else "we are locked by our slash" if o[j, 10] > .5 else "we are locked by our dash" if busy[j] else "we are charging" if o[j, 7] > .5 else "we could act"] += 1
            z = al & mine & ~his & ~dash & (far < 9) & (far > 1); seen["(moments he could have)"] += int(z.sum()); seen["(of these, we are locked)"] += int((z & busy).sum())
            m = dash & ~was & mine & ~his & (cos > .82) & (far < 9) & (far > 1) & (o[:, 7] < .5) & (o[:, 9] < .5) & (o[:, 11] < .5) & ~st; was = dash.copy()
            if m.any():
                r = np.flatnonzero(m); me = env.arena_centers[ai][r] + o[r, :2] * wh[r] * .5
                m[r[env.live.cast(r, *(x.astype(np.float32) for x in (me[:, 0], me[:, 1], u[r, 0], u[r, 1], far[r] - .5)), .35)[0]]] = False
            for j in np.flatnonzero(m):
                if j in live: continue
                q = D[j]; h = (q[:, 6] > .5) & (q[:, 7] < .5); z = q[np.flatnonzero(h)[0], :2] * wh[j] if h.any() else -u[j]; side = -1.0 if turn(j, z) > 0 else 1.0  # aside: away from his disc
                live[j] = dict(arm=int(rng.integers(5)), t=t, far=float(far[j]), side=side, stun=False, slash=None, hot=False, end=None, k=None)
            for j, s in list(live.items()):
                k = t - s["t"]; s["stun"] |= bool(o[j, 11] > .5); end = None
                if al[j]: end = 2 if not mine[j] and s["arm"] in (1, 2, 3) else 3 if his[j] else 4 if k >= 45 else None
                if end is not None: s["end"], s["k"] = end, k; done.append(live.pop(j)); continue
                if not al[j] or not s["arm"] or k > 20: continue
                x = l0[j] > -1e6
                if s["arm"] == 4:
                    d = at(DASH, s["side"] * np.pi / 2)
                    if k == 0 and x[d]: a[j, 0] = d
                    continue
                q = D[j]; h = np.flatnonzero((q[:, 6] > .5) & (q[:, 7] < .5) & (q[:, 10] < .5)); dp, dv = q[h, :2] * wh[j], q[h, 2:4] * B_VEL; hot = (np.hypot(*dp.T) < 3.5) & ((dp * dv).sum(1) < -5) if len(h) else np.zeros(0, bool)
                s0 = at(SLASH, 0.0); w = {1: STAND_I, 2: at(WALK, np.pi), 3: at(WALK, s["side"] * np.pi / 2)}[s["arm"]]
                if hot.any() and x[at(SLASH, turn(j, dp[hot][0]))]: a[j, 0] = at(SLASH, turn(j, dp[hot][0])); s["hot"] = True
                elif not dash[j] and far[j] < (REACH if env.fe.opp_dash_cd[j, pid[j]] > .1 else 2.75) and x[s0]:
                    a[j, 0] = s0
                    if s["slash"] is None: s["slash"] = k
                elif x[w]: a[j, 0] = w
            env.step(a); go.reset(env.ended); infos = env.pop_infos(); d = fell(env, infos, gone); us = ~np.asarray(env.seat_alive)[:, 0].astype(bool); over = {x["env"]: x for x in infos}; rounds += len(infos)
            for j, s in list(live.items()):
                x = over.get(j)
                if d[j] or us[j] or x: s["end"], s["k"] = 0 if d[j] or (x and x["win"] > 0) else 1, t - s["t"] + 1; done.append(live.pop(j))
            for j in over: was[j] = True
    json.dump(dict(opp=opp, net=net, rounds=rounds, seen=seen, done=done), open(out, "w"), default=float); print(net.split("/")[-2], opp[-20:], rounds, "rounds", len(done), "moments")


def show(files):
    D = [json.load(open(f)) for f in files]; A = [s for d in D for s in d["done"]]; n = sum(d["rounds"] for d in D); x = np.array([s["far"] for s in A]); print(f"{n} rounds, {len(A) / max(n, 1):.2f} such dashes a round, begun from {np.percentile(x, 10):.1f} / {np.median(x):.1f} / {np.percentile(x, 90):.1f} away (10, 50, 90%), from 5.3 or more: {np.mean(x >= 5.3):.0%}")
    c = sum((Counter(d.get("seen", {})) for d in D), Counter()); print("  all his dashes at us without a disc:", {k: v if k == "all" else f"{v / max(c["all"], 1):.0%}" for k, v in c.items()})
    for lo, hi in ((0, 9), (0, 5.3), (5.3, 9)):
        for k, name in enumerate(ARMS):
            g = [s for s in A if s["arm"] == k and lo <= s["far"] < hi]
            if g: print(f"  {lo}-{hi} {name:20s} n={len(g):3d} | he dies {sum(s['end'] == 0 for s in g):3d} ({np.mean([s['end'] == 0 for s in g]):4.0%}), we die {sum(s['end'] == 1 for s in g):3d} ({np.mean([s['end'] == 1 for s in g]):4.0%}), lost our disc {np.mean([s['end'] == 2 for s in g]):4.0%} | we were stunned {np.mean([s['stun'] for s in g]):4.0%}, slashed after his dash {np.mean([s['slash'] is not None for s in g]):4.0%}, he dies when we did {np.mean([s['end'] == 0 for s in g if s['slash'] is not None] or [0]):4.0%}")


if __name__ == "__main__":
    a = sys.argv[1:]; show(a[1:]) if a[0] == "show" else run(*a[1:4], int(a[4]), float(a[5]))
