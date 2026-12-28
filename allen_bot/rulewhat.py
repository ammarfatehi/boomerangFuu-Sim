"""D196: what if our net always did X in one kind of moment? Whole rounds, one rule switched on, everything else the net's own play. A test of what the net gets wrong, not a way to play.
  python -m allen_bot.rulewhat PROCS ROUNDS NET.pt OPP,OPP RULE,RULE [SEEDS=1,2,3]      (FLD, ALLEN_ARENAS as for the exam)
Sandwich: he has no disc in hand, his is out on the other side of us (120 degrees or more away from him), he is within 6.
  own | nodash: no dash in a sandwich | away, side: walk away / off the line between him and his disc | dashside: dash off the line if ready, else walk off it |
  slash: stand, and slash when he is within 3 | nodashout: no dash at all while his disc is out | slam: after our dash has stunned him and our disc is out, recall until it is back (1 s at most)
  combo: the whole of Self-play A's combo: armed, he within 5 and our dash ready: throw at him; then dash at him; then recall until the disc is back (1.2 s at most)
  throw3, throw4, throw6: tap a throw straight at him when we are armed and he is not, he does not dash, open line, he is 2.5 to 3 / 4 / 6 away (nothing saves him if he reacts .05 / .1 / .2 s late)
  throwcool: the same up to 8 away, but only while his dash is on cooldown (then only a parry saves him)      Counted: own throws and those of the rule, and how often he is dead within .7 s
  punish, punish35: slash at him whenever we are armed and he is not, he does not dash, he is within 2.5 (3.5) and the slash is ready (D196: within 2.5 he is dead .02 s later, whatever he does)
Also counted: how often a round is in a sandwich, how often we dash there, crashes (both stunned within .1 s) a round."""
import os
import sys
from multiprocessing import get_context

import numpy as np

NEAR = 6.0


def go(job):
    net, opp, rule, seed, rounds, N = job
    import torch
    from allen_bot.aimbot import N_DISC, V2_DISC_OFF, V2_DISC_W
    from allen_bot.lstm import Runner
    from allen_bot.menu import DASH, KIND, RECALL_I, SLASH, STAND, THROW, WALK
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); run = Runner(p, N); W, L = [], []; n = np.zeros(6); w, d, s, st = (int(np.nonzero(KIND == k)[0][0]) for k in (WALK, DASH, SLASH, STAND)); dash = torch.from_numpy(KIND == DASH)
    since, hold, me0, him0, lm, lh = (np.full(N, 99), np.zeros(N, int), np.zeros(N, bool), np.zeros(N, bool), np.full(N, -99), np.full(N, -99)); t = 0; i = np.arange(N); step = np.zeros(N, int); left_ = np.zeros(N, int); th = int(np.nonzero(KIND == THROW)[0][0]); z = np.zeros(3); sure0 = np.zeros(N, bool); combos = 0; his_dash = np.full(N, 99); hd0 = np.zeros(N, bool); T = {k: [0, 0] for k in ('own', 'rule')}; shots = []
    with torch.no_grad():
        while len(W) < rounds and t < 6000:
            t += 1; o = np.nan_to_num(env.obs[:, 0].copy()); wh = env.arena_wh[env.get_arena_indices()]; alive = env.alive[:, 0].astype(bool)
            D = o[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(N, N_DISC, V2_DISC_W); his = (D[:, :, 6] > .5) & (D[:, :, 7] < .5); mine = ((D[:, :, 6] > .5) & (D[:, :, 7] > .5)).any(1)
            e, q = o[:, 14:16] * wh, D[i, his.argmax(1), :2] * wh; far = np.hypot(*e.T); c = (e * q).sum(1) / np.maximum(far * np.hypot(*q.T), 1e-6); left = e[:, 0] * q[:, 1] - e[:, 1] * q[:, 0] <= 0
            out = alive & his.any(1) & (o[:, 14 + 7] < .5); sand = out & (c < -.5) & (far < NEAR)
            me, him = o[:, 11] > .5, o[:, 14 + 12] > .5; lm, lh = np.where(me & ~me0, t, lm), np.where(him & ~him0, t, lh); crash = alive & (abs(lm - lh) <= 3) & (np.maximum(lm, lh) == t); since = np.where(o[:, 9] > .5, 0, since + 1)
            logits = run.logits(torch.from_numpy(np.array(env.learner_obs()))); X = logits[0].clone(); open_ = X.numpy() > -1e6
            if rule in ("nodash", "nodashout"): m = torch.from_numpy(sand if rule == "nodash" else out); X[m[:, None] & dash[None]] = -1e9
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in [X] + list(logits[1:])], -1); f = np.full(N, -1)
            if rule == "away": f[sand] = w + 8
            if rule in ("side", "dashside"): f = np.where(sand, np.where(left, w + 4, w + 12), f)
            if rule == "dashside": k = np.where(left, d + 2, d + 6); f = np.where(sand & open_[i, k], k, f)
            if rule == "slash": f = np.where(sand, np.where((far < 3) & open_[:, s], s, st), f)
            if rule == "slam": hold = np.where(alive & him & (since < 8) & mine & (o[:, 6] < .5), 30, np.maximum(hold - 1, 0)); hold[(o[:, 6] > .5) | ~alive] = 0; f = np.where(hold > 0, RECALL_I, f)
            sure = alive & (o[:, 6] > .5) & (o[:, 14 + 7] < .5) & (o[:, 14 + 10] < .5) & (o[:, 14 + 13] < .5) & open_[:, s] & (far < (3.5 if rule == 'punish35' else 2.5)); z += [sure.sum(), (sure & (KIND[a[:, 0]] == SLASH)).sum(), (sure & ~sure0).sum()]; sure0 = sure
            if rule.startswith('punish'): f = np.where(sure, s, f)
            if rule == "combo":  # step 1: thrown, 2: dashed, recalling
                left_ -= 1; step[(left_ < 0) | ~alive | ((step == 2) & (o[:, 6] > .5))] = 0
                new = (step == 0) & alive & open_[:, th] & open_[:, d] & (far < 5); f[new] = th; step[new], left_[new] = 1, 20
                go_ = (step == 1) & ~new & (o[:, 6] < .5) & open_[:, d]; f[go_] = d; step[go_], left_[go_] = 2, 45
                f[(step == 2) & ~go_] = RECALL_I; combos += new.sum()
            hd = o[:, 14 + 10] > .5; his_dash = np.where(hd & ~hd0, 0, his_dash + 1); hd0 = hd; chance = alive & (o[:, 6] > .5) & (o[:, 14 + 7] < .5) & (o[:, 14 + 10] < .5) & (o[:, 14 + 13] < .5) & open_[:, th]
            if rule.startswith("throw"):
                top = 8. if rule == "throwcool" else float(rule[5:]); m = chance & (far > 2.5) & (far < top)
                if rule == "throwcool": m &= his_dash / 30 + far / 25 < .55  # it is there before he can dash again (.55 s from the start of the last one)
                if m.any():
                    r = np.flatnonzero(m); u = e[r] / far[r, None]; me_ = env.arena_centers[env.get_arena_indices()][r] + o[r, :2] * wh[r] * .5
                    m[r[env.live.cast(r, *(x.astype(np.float32) for x in (me_[:, 0], me_[:, 1], u[:, 0], u[:, 1], far[r] - .5)), .35)[0]]] = False
                f = np.where(m, th, f)
            ok = f >= 0; ok &= open_[i, np.maximum(f, 0)]; a[ok, 0] = f[ok]
            thrown = alive & (KIND[a[:, 0]] == THROW) & (o[:, 6] > .5)
            for j in np.flatnonzero(thrown): k = 'rule' if f[j] == th and rule.startswith('throw') else 'own'; T[k][0] += 1; shots.append((j, t, k))
            n += [alive.sum(), sand.sum(), (sand & (KIND[a[:, 0]] == DASH)).sum(), crash.sum(), ok.sum(), out.sum()]; env.step(a); end = env.ended; run.reset(end); me0, him0 = me & ~end, him & ~end; lm, lh, since, hold = np.where(end, -99, lm), np.where(end, -99, lh), np.where(end, 99, since), np.where(end, 0, hold)
            shots = [q for q in shots if t - q[1] <= 21]
            for x in env.pop_infos():
                if x['win'] > 0 and not x['draw']:
                    for j, t0, k in shots[::-1]:
                        if j == x['env'] and t - t0 <= 21: T[k][1] += 1; break
                W.append(.5 if x["draw"] else float(x["win"])); L.append(x["ticks"] / 60)
    return net, opp, rule, W, np.r_[n, z, T['own'], T['rule']], L


if __name__ == "__main__":
    a = sys.argv[1:]; seeds = [int(x) for x in os.environ.get("SEEDS", "1,2,3").split(",")]; R = {}
    with get_context("spawn").Pool(int(a[0])) as P:
        for net, opp, rule, W, n, L in P.imap_unordered(go, [(a[2], o, r, 100 + s, int(a[1]) // len(seeds), 32) for s in seeds for o in a[3].split(",") for r in a[4].split(",")]):
            x = R.setdefault((opp, rule), [[], np.zeros(13), []]); x[0] += W; x[1] += n; x[2] += L; v = np.array(x[0]); m = len(v)
            print(f"{opp.split('/')[-2] if '/' in opp else opp:12s} {rule:9s} win {v.mean():.3f} +- {1.96 * v.std() / m ** .5:.3f} (n={m}) | a round: sandwich {x[1][1] / m / 30:.2f} s, dashes in it {x[1][2] / m:.2f}, crashes {x[1][3] / m:.2f}, forced {x[1][4] / m / 30:.2f} s, his disc out {x[1][5] / max(x[1][0], 1):.0%}, length {np.mean(x[2]):.1f} s | sure kills open {x[1][8] / m:.2f} times a round, own slash in {x[1][7] / max(x[1][6], 1):.0%} of those decisions | throws a round, killing: own {x[1][9] / m:.2f}, {x[1][10] / max(x[1][9], 1):.0%}; by the rule {x[1][11] / m:.2f}, {x[1][12] / max(x[1][11], 1):.0%}", flush=True)
    print("RULESDONE")
