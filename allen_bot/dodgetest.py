"""D204: does walking to the dodge spot (dodge.py) beat the net's own play in real rounds?
  python -m allen_bot.dodgetest run OUT.json NET.pt OPP SEED SECONDS [ARMS=0123]      python -m allen_bot.dodgetest show OUT.json...
A moment, at most once a round: we hold our disc, are free to act, and a spot is there. By lot, for 2 s: own play; the spot (either X, the nearer one) while there is one, a slash as he is stuck
within 2.75, own play when there is none; the same but no dash of ours at all in that time; no dash of ours, else own play. 
Arms 4 to 6, from the moment he has begun a dash (X1 is known, a spot is there): own play; walk to the spot, slash him within 2.75 once the dash is over, slash his disc away; the same, but straight at him.
Arms 7 to 9, he has no disc, 3 to 7 away (D203): own play; "properly" (walk in, no slash while he dashes, slash his disc away, slash him); the same, but to the spot while he dashes or is stuck. Arm a: to the spot before his dash as well.
Kept: who dies first within 2 s, who wins the round."""
import json
import sys
import time

import numpy as np

ARMS = ("own play", "to the spot", "to the spot, no dash", "no dash", "own play", "spot + block", "straight in + block", "own play", "properly", "properly + spot", "properly + spot before too")


def look(env, o, wh, rows):
    """The spots of seat 0 of every match, from the raw view. -> ok, spot, clock, X, me, foe, cd"""
    from allen_bot.aimbot import P_VEL
    from allen_bot.dodge import spots
    N = len(rows); E = o[:, 14:]; me = env.arena_centers[env.get_arena_indices()] + o[:, :2] * wh * .5; foe = me + E[:, :2] * wh; pid = np.clip(np.rint(E[:, 14]).astype(int), 0, 5); cd = env.fe.opp_dash_cd[rows, pid]
    return (*spots(env.live, rows, me.astype(np.float32), o[:, 2:4] * P_VEL, foe.astype(np.float32), E[:, 2:4] * P_VEL, E[:, 5:7], E[:, 10] > .5, cd, E[:, 4] > .5), me, foe, cd)


def run(out, net, opp, seed, secs, arms="0123", N=32):
    import torch
    from allen_bot.aimbot import B_VEL, N_DISC, V2_DISC_OFF, V2_DISC_W
    from allen_bot.aimuse import fell
    from allen_bot.lstm import Runner
    from allen_bot.menu import DASH, KIND, MOVES, SLASH, STAND_I, stuck
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); go = Runner(p, N); rng = np.random.default_rng(seed); ang = np.array([a for _, a in MOVES]); gone, had, live, done = np.zeros(N, bool), np.zeros(N, bool), {}, []; t = rounds = wins = 0; row = np.arange(N); some = np.zeros(4); stop = time.time() + secs
    ds, sl = np.flatnonzero(KIND == DASH), np.flatnonzero(KIND == SLASH); near = lambda K, x: K[np.argmin(np.abs((ang[K] - x + np.pi) % (2 * np.pi) - np.pi))]; s0 = near(sl, 0.0); wk = np.arange(16)
    with torch.no_grad():
        while time.time() < stop:
            t += 1; f = np.array(env.learner_obs()); o = np.nan_to_num(env.obs[:, 0].copy()); wh = env.arena_wh[env.get_arena_indices()]; E = o[:, 14:]; e = E[:, :2] * wh; far = np.maximum(np.hypot(*e.T), 1e-3); u = e / far[:, None]
            L = go.logits(torch.from_numpy(f)); l0 = L[0].numpy().copy(); st = np.asarray(stuck(f)).astype(bool); ok, spot, clock, X, me, foe, cd = look(env, o, wh, row)
            base = env.alive[:, 0].astype(bool) & (E[:, 4] > .5); free = base & (o[:, 6] > .5) & (o[:, 7] < .5) & (o[:, 9] < .5) & (o[:, 11] < .5) & (E[:, 12] < .5) & (E[:, 13] < .5) & ~st; m = free & ok.any(1) if arms[0] in "0123" else free & ok[:, 0] & (cd > .05) if arms[0] in "456" else free & (E[:, 7] < .5) & (E[:, 10] < .5) & (far > 3) & (far < 7); some += [base.sum(), free.sum(), m.sum(), (m & (E[:, 7] < .5)).sum()]
            for j in np.flatnonzero(m & ~had):
                had[j] = True; live[j] = dict(arm=int(arms[rng.integers(len(arms))], 16), t=t, far=float(far[j]), his=bool(E[j, 7] > .5), busy=bool(cd[j] > .05), x1=bool(ok[j, 0]), dashed=False, stun=False, first=None, k=None, on=0)
            for j, s in live.items():
                if s["arm"] in (2, 3) and t - s["t"] < 60: l0[j, ds] = -1e8
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in [torch.from_numpy(l0), *L[1:]]], -1)
            for j, s in live.items():
                if t - s["t"] < 60:
                    x = l0[j] > -1e6
                    if s["arm"] in (1, 2) and base[j] and not st[j] and o[j, 6] > .5 and o[j, 7] < .5:
                        if cd[j] > .05 and E[j, 10] < .5 and far[j] < 2.75 and x[s0]: a[j, 0] = s0; s["on"] += 1
                        elif ok[j].any():
                            k = min(np.flatnonzero(ok[j]), key=lambda k: np.hypot(*(spot[j, k] - me[j]))); v = spot[j, k] - me[j]; w = near(wk, np.arctan2(u[j, 0] * v[1] - u[j, 1] * v[0], u[j] @ v)) if np.hypot(*v) > .2 else STAND_I
                            if x[w]: a[j, 0] = w; s["on"] += 1
                    if s["arm"] in (5, 6, 8, 9, 10) and base[j] and o[j, 6] > .5 and o[j, 7] < .5 and not (s["arm"] > 6 and E[j, 7] > .5) and not (s["arm"] < 7 and cd[j] <= .05):
                        q = o[j, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(N_DISC, V2_DISC_W); q = q[(q[:, 6] > .5) & (q[:, 7] < .5) & (q[:, 10] < .5)]; dp, dv = q[:, :2] * wh[j], q[:, 2:4] * B_VEL; hot = dp[(np.hypot(*dp.T) < 3.5) & ((dp * dv).sum(1) < -5)]; s["on"] += 1
                        w = 0 if x[0] else STAND_I
                        if s["arm"] in (5, 9) and cd[j] > .05 and ok[j, 0]: v = spot[j, 0] - me[j]; w = near(wk, np.arctan2(u[j, 0] * v[1] - u[j, 1] * v[0], u[j] @ v)) if np.hypot(*v) > .2 else STAND_I
                        if s["arm"] == 10 and ok[j].any(): k = min(np.flatnonzero(ok[j]), key=lambda k: np.hypot(*(spot[j, k] - me[j]))); v = spot[j, k] - me[j]; w = near(wk, np.arctan2(u[j, 0] * v[1] - u[j, 1] * v[0], u[j] @ v)) if np.hypot(*v) > .2 else STAND_I
                        if len(hot) and x[sl].any(): b = near(sl, np.arctan2(u[j, 0] * hot[0][1] - u[j, 1] * hot[0][0], u[j] @ hot[0])); w = b if x[b] else sl[x[sl]][0]
                        elif far[j] < 2.75 and E[j, 10] < .5 and x[s0]: w = s0
                        if x[w]: a[j, 0] = w
                    s["dashed"] |= bool(KIND[a[j, 0]] == DASH); s["stun"] |= bool(o[j, 11] > .5)
            env.step(a); go.reset(env.ended); infos = env.pop_infos(); d = fell(env, infos, gone); us = ~np.asarray(env.seat_alive)[:, 0].astype(bool); over = {x["env"]: x for x in infos}; rounds += len(infos); wins += sum(x["win"] > 0 for x in infos)
            for j, s in list(live.items()):
                x = over.get(j)
                if s["first"] is None and (d[j] or us[j] or x): s["first"], s["k"] = 0 if d[j] or (x and x["win"] > 0) else 1, t - s["t"] + 1
                if x: s["win"] = float(x["win"]); done.append(live.pop(j))
            for j in over: had[j] = False
    json.dump(dict(opp=opp, net=net, rounds=rounds, wins=wins, some=some.tolist(), done=done), open(out, "w"), default=float); print(opp[-20:], rounds, "rounds", len(done), "moments")


def show(files):
    D = [json.load(open(f)) for f in files]
    for opp in dict.fromkeys(d["opp"] for d in D):
        Q = [d for d in D if d["opp"] == opp]; A = [s for d in Q for s in d["done"]]; n = sum(d["rounds"] for d in Q); S = np.sum([d["some"] for d in Q], 0); print(f"{opp[-26:]}: {n} rounds, we win {sum(d['wins'] for d in Q) / max(n, 1):.0%}; {len(A) / max(n, 1):.0%} of the rounds have a moment; free to act {S[1] / S[0]:.0%} of the time, a spot in {S[2] / S[1]:.0%} of that")
        for lab, B in (("all", A), ("he has no disc", [s for s in A if not s["his"]]), ("he holds his disc", [s for s in A if s["his"]])):
            print("  " + lab)
            for k, name in enumerate(ARMS):
                g = [s for s in B if s["arm"] == k]; y = lambda i: np.mean([s["first"] == i and s["k"] <= 60 for s in g]); ci = lambda q: 1.96 * (q * (1 - q) / len(g)) ** .5
                if g: w = np.mean([s["win"] for s in g]); print(f"   {name:21s} n={len(g):4d} | within 2 s he dies {y(0):4.0%} +-{ci(y(0)):3.0%}, we die {y(1):4.0%} +-{ci(y(1)):3.0%} | round won {w:4.0%} +-{ci(w):3.0%} | dashed {np.mean([s['dashed'] for s in g]):4.0%}, stunned {np.mean([s['stun'] for s in g]):4.0%}, steered {np.mean([s['on'] for s in g]):.0f} decisions")


if __name__ == "__main__":
    a = sys.argv[1:]; show(a[1:]) if a[0] == "show" else run(*a[1:4], int(a[4]), float(a[5]), *a[6:7])
