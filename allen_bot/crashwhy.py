"""D194: does a practice bot kill the way Self-play A does (D157)? FLD=.. python -m allen_bot.crashwhy PROCS OUT.json NET.pt[,NET.pt] OPP,OPP ...   SET=Rusher:near=3;far=10 tries other numbers
Crash = both begin to be stunned within 3 decisions, close together. Counted by where HIS disc is then: in the hand, going out or lying, coming back.
Per opponent: win rate, his throws and his recalls, crashes a round, how often we are dead within 1 s of each kind, how many deaths are his disc / with us stunned."""
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

STUN_ME, STUN_HIM = 11, 14 + 12  # raw observation (v2)


def go(a):
    net, opp, steps, N = a
    import torch
    from allen_bot.aimbot import N_DISC, V2_DISC_OFF, V2_DISC_W, V2_ENEMY_OFF
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    if os.environ.get("SET"):  # Rusher:near=3;far=10 -> try other numbers for a script
        from allen_bot import fighters
        c, q = os.environ["SET"].split(":"); c = getattr(fighters, c); c.P = {**c.P, **{k: (float(v),) + c.P[k][1:] for k, v in (x.split("=") for x in q.split(";"))}}
    torch.set_num_threads(1); torch.manual_seed(5); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, 33); run = Runner(p, N); W = []; kinds = ("hand", "out", "back"); C = {k: [0, 0] for k in kinds}; open_ = []; n = deaths = by_disc = stunned = away = 0
    me0 = him0 = np.zeros(N, bool); lm = lh = np.full(N, -99); last = np.full(N, -99); was = np.zeros(N, bool); near = np.full(N, -99); st_at = np.full(N, -99); rec = 0
    with torch.no_grad():
        for t in range(steps):
            raw = env.obs[:, 0].copy(); live = env.alive[:, 0] & raw.any(1); me, him = raw[:, STUN_ME] > .5, raw[:, STUN_HIM] > .5
            d = raw[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(N, N_DISC, V2_DISC_W); his = (d[:, :, 6] > .5) & (d[:, :, 7] < .5) & (d[:, :, 10] < .5); back = (his & (d[:, :, 9] > .5)).any(1); out = (d[:, :, 6] > .5) & (d[:, :, 7] < .5)
            wh = env.arena_wh[env.get_arena_indices()]; dist = np.hypot(raw[:, V2_ENEMY_OFF] * wh[:, 0], raw[:, V2_ENEMY_OFF + 1] * wh[:, 1])
            lm, lh = np.where(me & ~me0, t, lm), np.where(him & ~him0, t, lh); new = live & (np.abs(lm - lh) <= 3) & (np.maximum(lm, lh) == t) & (dist < 6) & (t - last > 10)
            for i in np.flatnonzero(new): k = "back" if back[i] else "out" if out[i].any() else "hand"; C[k][0] += 1; last[i] = t; open_.append((i, t, k))
            near = np.where((his & (np.hypot(d[:, :, 0] * wh[:, :1], d[:, :, 1] * wh[:, 1:]) < 3.5)).any(1), t, near); st_at = np.where(me, t, st_at); away += (live & out.any(1)).sum(); rec += (live & back).sum()
            L = run.logits(torch.from_numpy(np.array(env.learner_obs()))); env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); n += live.sum(); me0, him0 = me, him; end = env.ended; run.reset(end)
            for x in env.pop_infos():
                i, w = x["env"], .5 if x["draw"] else float(x["win"]); W.append(w)
                if w == 0:
                    deaths += 1; by_disc += t - near[i] <= 3; stunned += t - st_at[i] <= 2
                    for j, s, k in open_:
                        if j == i and t - s <= 30: C[k][1] += 1; break
            open_ = [o for o in open_ if t - o[1] <= 30 and not end[o[0]]]; lm, lh, last, near, st_at = (np.where(end, -99, x) for x in (lm, lh, last, near, st_at)); me0 = me0 & ~end; him0 = him0 & ~end
    r = max(len(W), 1); return dict(net=net.split("/")[-2] + "/" + net.split("/")[-1][:-3], opp=opp[-30:], win=float(np.mean(W)) if W else 0, n=len(W), crashes={k: (v[0] / r, v[1] / max(v[0], 1), v[0]) for k, v in C.items()}, disc=by_disc / max(deaths, 1), stunned=stunned / max(deaths, 1), away=float(away / n), back=float(rec / n))


if __name__ == "__main__":
    procs, out, nets, opps = int(sys.argv[1]), sys.argv[2], sys.argv[3].split(","), sys.argv[4].split(","); R = []
    with get_context("spawn").Pool(procs) as P:
        for r in P.imap_unordered(go, [(a, o, int(sys.argv[5]) if len(sys.argv) > 5 else 900, 64) for o in opps for a in nets]):
            R.append(r); c = r["crashes"]; print(f"{r['net'][-14:]:14s} {r['opp'][-18:]:18s} we win {r['win']:.2f} ({r['n']}) | his disc out {r['away']:.0%}, coming back {r['back']:.0%} | crashes a round, dead within 1 s: " + ", ".join(f"{k} {c[k][0]:.2f} {c[k][1]:.0%}" for k in c) + f" | deaths with his disc near {r['disc']:.0%}, stunned {r['stunned']:.0%}", flush=True); json.dump(R, open(out, "w"))
    print("CRASHDONE")
