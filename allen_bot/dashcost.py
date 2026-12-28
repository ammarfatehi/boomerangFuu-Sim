"""D203 (Allen: "create some situations in training that we tend to fail on by dashing in, where the only fix is to do it properly"): against whom does a dash at an enemy without a disc cost anything?
  python -m allen_bot.dashcost run OUT.json NET.pt OPP SEED SECONDS [ARMS=0123]      python -m allen_bot.dashcost show OUT.json...
Whole rounds. A moment: he has no disc, we hold ours and are free to act, 3 to 7 away, open line. By lot, once a round: the net's own play; a dash at him, then its own play; no dash for 1 s (its own play otherwise);
or "properly" (D201: walk in, no slash while he dashes, slash his disc away within 3.5, slash him within 2.75) until he has his disc, ours is gone or 2 s.
Kept: who dies first within 2 s, who wins the round, and whether he recalls or can dash at that moment."""
import json
import sys
import time

import numpy as np

ARMS = ("own play", "dash at him", "no dash for 1 s", "properly")


def run(out, net, opp, seed, secs, arms="0123", N=32):
    import torch
    from allen_bot.aimbot import B_VEL, N_DISC, V2_DISC_OFF, V2_DISC_W
    from allen_bot.aimuse import fell
    from allen_bot.lstm import Runner
    from allen_bot.menu import DASH, KIND, MOVES, SLASH, STAND_I, stuck
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); go = Runner(p, N); rng = np.random.default_rng(seed); ang = np.array([a for _, a in MOVES]); gone, had, live, done = np.zeros(N, bool), np.zeros(N, bool), {}, []; t = rounds = wins = 0; stop = time.time() + secs
    ds = np.flatnonzero(KIND == DASH); d0 = ds[np.argmin(np.abs(ang[ds]))]; sl = np.flatnonzero(KIND == SLASH); aim = lambda x: sl[np.argmin(np.abs((ang[sl] - x + np.pi) % (2 * np.pi) - np.pi))]; s0 = aim(0.0)
    with torch.no_grad():
        while time.time() < stop:
            t += 1; f = np.array(env.learner_obs()); o = np.nan_to_num(env.obs[:, 0].copy()); ai = env.get_arena_indices(); wh = env.arena_wh[ai]; E = o[:, 14:]; e = E[:, :2] * wh; far = np.maximum(np.hypot(*e.T), 1e-3); u = e / far[:, None]; pid = np.clip(np.rint(E[:, 14]).astype(int), 0, 5); row = np.arange(N)
            L = go.logits(torch.from_numpy(f)); l0 = L[0].numpy().copy(); st = np.asarray(stuck(f)).astype(bool)
            m = env.alive[:, 0].astype(bool) & (E[:, 4] > .5) & (o[:, 6] > .5) & (E[:, 7] < .5) & (E[:, 10] < .5) & (E[:, 12] < .5) & (E[:, 13] < .5) & (o[:, 7] < .5) & (o[:, 9] < .5) & (o[:, 11] < .5) & ~st & (l0[:, d0] > -1e6) & (far > 3) & (far < 7) & ~had
            if m.any():
                r = np.flatnonzero(m); me = env.arena_centers[ai][r] + o[r, :2] * wh[r] * .5
                m[r[env.live.cast(r, *(x.astype(np.float32) for x in (me[:, 0], me[:, 1], u[r, 0], u[r, 1], far[r] - .5)), .35)[0]]] = False
            for j in np.flatnonzero(m):
                had[j] = True; live[j] = dict(arm=int(arms[rng.integers(len(arms))]), t=t, far=float(far[j]), rec=float(env.rec.opp_t[j, pid[j]]), cd=float(env.fe.opp_dash_cd[j, pid[j]]) * .55, dashed=False, stun=False, first=None, k=None)
            for j, s in live.items():
                if s["arm"] == 2 and t - s["t"] < 30: l0[j, ds] = -1e8
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in [torch.from_numpy(l0), *L[1:]]], -1)
            for j, s in live.items():
                if s["arm"] == 1 and s["t"] == t: a[j, 0] = d0
                if s["arm"] == 3 and not s.get("over"):
                    if t - s["t"] > 60 or E[j, 7] > .5 or o[j, 6] < .5 or not (env.alive[j, 0] and E[j, 4] > .5): s["over"] = True
                    else:
                        q = o[j, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(N_DISC, V2_DISC_W); q = q[(q[:, 6] > .5) & (q[:, 7] < .5) & (q[:, 10] < .5)]; dp, dv, x = q[:, :2] * wh[j], q[:, 2:4] * B_VEL, l0[j] > -1e6; hot = dp[(np.hypot(*dp.T) < 3.5) & ((dp * dv).sum(1) < -5)]
                        b = aim(np.arctan2(u[j, 0] * hot[0][1] - u[j, 1] * hot[0][0], u[j] @ hot[0])) if len(hot) else s0
                        if len(hot) and x[sl].any(): a[j, 0] = b if x[b] else sl[x[sl]][0]
                        elif far[j] < 2.75 and x[s0] and E[j, 10] < .5: a[j, 0] = s0
                        elif x[0]: a[j, 0] = 0  # walk straight at him
                        elif x[STAND_I]: a[j, 0] = STAND_I
                if t - s["t"] < 30: s["dashed"] |= bool(KIND[a[j, 0]] == DASH)
                s["stun"] |= bool(o[j, 11] > .5) and t - s["t"] < 30
            env.step(a); go.reset(env.ended); infos = env.pop_infos(); d = fell(env, infos, gone); us = ~np.asarray(env.seat_alive)[:, 0].astype(bool); over = {x["env"]: x for x in infos}; rounds += len(infos); wins += sum(x["win"] > 0 for x in infos)
            for j, s in list(live.items()):
                x = over.get(j)
                if s["first"] is None and (d[j] or us[j] or x): s["first"], s["k"] = 0 if d[j] or (x and x["win"] > 0) else 1, t - s["t"] + 1
                if x: s["win"] = float(x["win"]); done.append(live.pop(j))
            for j in over: had[j] = False
    json.dump(dict(opp=opp, net=net, rounds=rounds, wins=wins, done=done), open(out, "w"), default=float); print(opp[-20:], rounds, "rounds", len(done), "moments")


def show(files):
    D = [json.load(open(f)) for f in files]
    for opp in dict.fromkeys(d["opp"] for d in D):
        Q = [d for d in D if d["opp"] == opp]; A = [s for d in Q for s in d["done"]]; n = sum(d["rounds"] for d in Q); print(f"{opp[-26:]}: {n} rounds, we win {sum(d['wins'] for d in Q) / max(n, 1):.0%}; {len(A) / max(n, 1):.0%} of the rounds have such a moment, he recalls in {np.mean([s['rec'] >= .1 for s in A] or [0]):.0%} of them")
        for k, name in enumerate(ARMS):
            g = [s for s in A if s["arm"] == k]; y = lambda i: np.mean([s["first"] == i and s["k"] <= 60 for s in g])
            if g: w = np.mean([s["win"] for s in g]); print(f"   {name:16s} n={len(g):4d} | within 2 s he dies {y(0):4.0%}, we die {y(1):4.0%} | round won {w:4.0%} +- {1.96 * (w * (1 - w) / len(g)) ** .5:3.0%} | dashed {np.mean([s['dashed'] for s in g]):4.0%}, stunned within 1 s {np.mean([s['stun'] for s in g]):4.0%}")


if __name__ == "__main__":
    a = sys.argv[1:]; show(a[1:]) if a[0] == "show" else run(*a[1:4], int(a[4]), float(a[5]), *a[6:7])
