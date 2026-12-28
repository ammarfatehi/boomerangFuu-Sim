"""D201 (Allen: "if he's recalling, we should be able to just walk up to him and slash and kill him ... only way we can go wrong here is by dashing up to him too close and he disarms us"):
what happens when the enemy recalls while we hold our disc?   python -m allen_bot.recallpunish run OUT.json NET.pt OPP SEED SECONDS [ARMS=0123]      python -m allen_bot.recallpunish show OUT.json...
Whole rounds. A moment starts when he has no disc and has been recalling for .1 s, we hold ours, open line, 2 to 14 away. By lot, until he dies, we die, we lose the disc, he has his
back, or 2 s: 0 the net's own play; 1 walk straight at him and slash within 2.75, no dash, no throw; 2 dash at him as soon as the dash is open, then slash; 3 as 1, but no slash while he dashes, and a slash at his disc when it comes within 3.5; 4 as 3, but it keeps 5.5 to 6.5 away, just out of his dash, steps back and aside when he dashes and slashes when that is over (dashes aside if he starts it from under 5.3). ARMS=0 = only watch the net."""
import json
import sys
import time
from collections import Counter

import numpy as np

ARMS, CLOSE = ("own play", "walk up, slash", "dash in, slash", "walk, wait, block", "space, bait, block"), 2.75
ENDS = ("he dies", "we die", "he knocks our disc away", "we threw", "he has his disc back", "nothing in 2 s", "both die")


def run(out, net, opp, seed, secs, arms="0123", N=32):
    import torch
    from allen_bot.aimbot import B_VEL, N_DISC, V2_DISC_OFF, V2_DISC_W
    from allen_bot.aimuse import fell
    from allen_bot.lstm import Runner
    from allen_bot.menu import DASH, KIND, MOVES, SLASH, STAND_I, THROW, WALK, stuck
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); go = Runner(p, N); rng = np.random.default_rng(seed); ang = np.array([a for _, a in MOVES]); gone, live, done = np.zeros(N, bool), {}, []; t = rounds = 0; stop = time.time() + secs; rec_t = seen = 0
    w0, d0, s0 = (np.flatnonzero((KIND == k) & (np.abs(ang) < 1e-6))[0] for k in (WALK, DASH, SLASH)); C = KIND == 5; slashes = np.flatnonzero(KIND == SLASH)
    with torch.no_grad():
        while time.time() < stop:
            t += 1; f = np.array(env.learner_obs()); o = np.nan_to_num(env.obs[:, 0].copy()); ai = env.get_arena_indices(); wh = env.arena_wh[ai]; E = o[:, 14:]; e = E[:, :2] * wh; far = np.maximum(np.hypot(*e.T), 1e-3); u = e / far[:, None]
            D = o[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(N, N_DISC, V2_DISC_W); st = np.asarray(stuck(f)).astype(bool)
            L = go.logits(torch.from_numpy(f)); l0 = L[0].numpy(); a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1); pid = np.clip(np.rint(E[:, 14]).astype(int), 0, 5); rec = env.rec.opp_t[np.arange(N), pid]
            al = env.alive[:, 0].astype(bool) & (E[:, 4] > .5); mine, his = o[:, 6] > .5, E[:, 7] > .5; seen += al.sum(); rec_t += (al & (rec > 0)).sum()
            m = al & mine & ~his & (rec >= .1) & (far > 2) & (far < 14) & (o[:, 7] < .5) & (o[:, 9] < .5) & (o[:, 11] < .5) & ~st
            if m.any():
                r = np.flatnonzero(m); me = env.arena_centers[ai][r] + o[r, :2] * wh[r] * .5
                m[r[env.live.cast(r, *(x.astype(np.float32) for x in (me[:, 0], me[:, 1], u[r, 0], u[r, 1], far[r] - .5)), .35)[0]]] = False
            for j in np.flatnonzero(m):
                if j in live: continue
                live[j] = dict(arm=int(arms[rng.integers(len(arms))]), t=t, far=float(far[j]), near=float(far[j]), threw=False, dashed=False, slash=None, dash_at=None, stop=None, stop_how=None, at=None, last=None, end=None, k=None)
            for j, s in list(live.items()):
                k = t - s["t"]; s["near"] = min(s["near"], float(far[j])) if al[j] else s["near"]; end = None
                if al[j]:
                    if not mine[j]: end = 3 if s["threw"] else 2
                    elif his[j]: end = 4
                    elif k >= 60: end = 5
                if al[j] and s["stop"] is None and not rec[j] > 0:  # he stops recalling: how, and how far away
                    v = E[j, 2:4]; s["stop"] = float(far[j]); s["stop_how"] = ("dash at us" if v @ u[j] < 0 else "dash away") if E[j, 10] > .5 else "slash" if E[j, 11] > .5 else "stunned" if E[j, 12] > .5 else "has it" if his[j] else "lets go"
                q = D[j]; h = (q[:, 6] > .5) & (q[:, 7] < .5) & (q[:, 10] < .5); s["last"] = [float(np.min(np.hypot(*(q[h, :2] * wh[j]).T))) if h.any() else 99.0, bool(E[j, 10] > .5), bool(o[j, 11] > .5), float(far[j])]
                if end is not None: s["end"], s["k"] = end, k; done.append(live.pop(j)); continue
                if al[j] and s["arm"]:
                    x = l0[j] > -1e6
                    q = D[j]; h = np.flatnonzero((q[:, 6] > .5) & (q[:, 7] < .5) & (q[:, 10] < .5)) if s["arm"] >= 3 else []; dp, dv = q[h, :2] * wh[j], q[h, 2:4] * B_VEL
                    hot = (np.hypot(*dp.T) < 3.5) & ((dp * dv).sum(1) < -5) if len(h) else np.zeros(0, bool); near = lambda z: slashes[np.argmin(np.abs((ang[slashes] - np.arctan2(u[j, 0] * z[1] - u[j, 1] * z[0], u[j] @ z) + np.pi) % (2 * np.pi) - np.pi))]
                    if hot.any() and l0[j, slashes].max() > -1e6: b = near(dp[hot][0]); a[j, 0] = b if x[b] else s0; s["block"] = True
                    elif far[j] < CLOSE and x[s0] and not (s["arm"] >= 3 and E[j, 10] > .5): a[j, 0] = s0
                    elif s["arm"] == 4:
                        dash = E[j, 10] > .5; z = dp[0] if len(h) else -u[j]; side = -1.0 if u[j, 0] * z[1] - u[j, 1] * z[0] > 0 else 1.0; pick = lambda kk, x_: (lambda ix: ix[np.argmin(np.abs((ang[ix] - x_ + np.pi) % (2 * np.pi) - np.pi))])(np.flatnonzero(KIND == kk))
                        if dash and not s.get("was"): s["from"] = float(far[j]); s["bait"] = s.get("bait", 0) + 1
                        first, s["was"] = dash and not s.get("was"), dash
                        w = pick(WALK, side * 3 * np.pi / 4) if dash else pick(WALK, np.pi) if far[j] < 5.5 else w0 if far[j] > 6.5 else STAND_I
                        if first and far[j] < 5.3 and x[pick(DASH, side * np.pi / 2)]: a[j, 0] = pick(DASH, side * np.pi / 2)
                        elif not dash and far[j] < 4.2 and env.fe.opp_dash_cd[j, pid[j]] > .1 and x[s0]: a[j, 0] = s0; s["late"] = True
                        elif x[w]: a[j, 0] = w
                    elif s["arm"] == 2 and not s["dashed"] and x[d0]: a[j, 0] = d0
                    elif x[w0]: a[j, 0] = w0
                    elif x[STAND_I]: a[j, 0] = STAND_I
            for j, s in live.items():
                k = KIND[a[j, 0]]
                if k == SLASH and s["slash"] is None: s["slash"] = float(far[j]); s["slash_t"] = t; s["at"] = "dashing" if E[j, 10] > .5 else "stunned" if E[j, 12] > .5 else "slashing" if E[j, 11] > .5 else "recalling" if rec[j] > 0 else "free"; s["cd"] = float(env.fe.opp_dash_cd[j, pid[j]]) * .55; s["stuck"] = bool(st[j])
                if k == DASH and not s["dashed"]: s["dashed"], s["dash_at"] = True, float(far[j])
                if k == THROW or C[a[j, 0]]: s["threw"] = True
            env.step(a); go.reset(env.ended); infos = env.pop_infos(); d = fell(env, infos, gone); us = ~np.asarray(env.seat_alive)[:, 0].astype(bool); over = {x["env"]: x for x in infos}; rounds += len(infos)
            for j, s in list(live.items()):
                x = over.get(j); we = us[j] or (x is not None and x["win"] <= 0 and not (d[j] and not x["draw"]))
                if d[j] or we or x: s["end"], s["k"] = 6 if d[j] and we else 0 if d[j] or (x and x["win"] > 0) else 1, t - s["t"] + 1; done.append(live.pop(j))
    json.dump(dict(opp=opp, net=net, rounds=rounds, seen=int(seen), rec=int(rec_t), done=done), open(out, "w"), default=float); print(net.split("/")[-2], opp[-20:], rounds, "rounds", len(done), "moments")


def show(files):
    D = [json.load(open(f)) for f in files]
    for net in dict.fromkeys(d["net"] for d in D):
        Q = [d for d in D if d["net"] == net]; A = [s for d in Q for s in d["done"]]; n = sum(d["rounds"] for d in Q); print(f"\n{'/'.join(net.split('/')[-2:])} against {Q[0]['opp'][-16:]}: {n} rounds, he recalls {sum(d['rec'] for d in Q) / max(sum(d['seen'] for d in Q), 1):.0%} of the time, {len(A) / max(n, 1):.2f} such moments a round")
        for lo, hi in ((2, 14), (2, 5), (5, 9), (9, 14)):
            for k, name in enumerate(ARMS):
                g = [s for s in A if s["arm"] == k and lo <= s["far"] < hi]
                if g: print(f"  {lo:2d}-{hi:<2d} {name:15s} n={len(g):4d} | " + ", ".join(f"{e} {np.mean([s['end'] == i for s in g]):.0%}" for i, e in enumerate(ENDS)) + f" | dashed {np.mean([s['dashed'] for s in g]):.0%}, slashed {np.mean([s['slash'] is not None for s in g]):.0%} (within {CLOSE}: {np.mean([(s['slash'] or 99) <= CLOSE for s in g]):.0%}), closest {np.median([s['near'] for s in g]):.1f}")
        for k in range(len(ARMS)):
            g = [s for s in A if s["arm"] == k]
            if not g: continue
            c = Counter(s["stop_how"] for s in g); h = [s for s in g if s["end"] == 1]
            print(f"     {ARMS[k]}: his recall ends by", ", ".join(f"{a} {b / len(g):.0%} ({np.median([s['stop'] for s in g if s['stop_how'] == a]):.1f} away)" for a, b in c.most_common(6) if a), f"| of our {len(h)} deaths his disc was within 4 in {sum(s['last'][0] < 4 for s in h)}, we were stunned in {sum(s['last'][2] for s in h)}")
            for st in ("recalling", "free", "dashing", "stunned", "slashing"):
                h = [s for s in g if s["slash"] is not None and s["slash"] <= CLOSE and s["at"] == st]
                if h: print(f"          we slash within {CLOSE} while he is {st}: n={len(h)}, he is dead within .13 s {np.mean([s['end'] in (0, 6) and s['t'] + s['k'] - s['slash_t'] <= 4 for s in h]):.0%}, could not turn {np.mean([s['stuck'] for s in h]):.0%}")
        g = [s for s in A if s["arm"] == 0]
        for lab, h in (("own play, dashed", [s for s in g if s["dashed"]]), ("own play, no dash", [s for s in g if not s["dashed"]])):
            if h: print(f"        {lab:18s} n={len(h):4d} | " + ", ".join(f"{e} {np.mean([s['end'] == i for s in h]):.0%}" for i, e in enumerate(ENDS)))


if __name__ == "__main__":
    a = sys.argv[1:]; show(a[1:]) if a[0] == "show" else run(*a[1:4], int(a[4]), float(a[5]), *(a[6:7]))
