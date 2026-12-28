"""D190: why does he hardly throw and never recall (Allen)?   FLD=.. python -m allen_bot.throwwhy PROCS OUT.json NET.pt[,NET.pt] OPP,OPP HABIT,HABIT ...
HABIT  own      as he is
       throwN   every throw's score up by N (odds x e^N): he throws where he already half thinks of it
       recall   unarmed with a disc of his that can come: hold the button until it is back, but let go when the enemy is within 4 or a disc comes at him
       both     throw2 and recall
Same seeds for every habit. Win rate, throws and recalls a minute, kills and deaths by cause."""
import json
import sys
from collections import Counter
from multiprocessing import get_context

import numpy as np


def go(a):
    net, opp, habit, steps, N = a
    import torch
    from allen_bot.aimbot import N_DISC, V2_DISC_OFF, V2_DISC_W, V2_ENEMY_OFF
    from allen_bot.lstm import Runner
    from allen_bot.menu import KIND, THROW
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(5); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, 21); run = Runner(p, N); thr = torch.tensor(KIND == THROW); up = float(habit[5:]) if habit.startswith("throw") else 2. if habit == "both" else 0.; rec = habit in ("recall", "both")
    W, n, starts, thrown, was, odds_t, odds_r = [], 0, 0, 0, np.zeros(N, bool), [], []; wh = 32.
    with torch.no_grad():
        for _ in range(steps):
            L = run.logits(torch.from_numpy(np.array(env.learner_obs()))); z = L[0]; raw = env.obs[:, 0]; live = env.alive[:, 0] & raw.any(1); P = torch.softmax(z, -1).numpy()
            can_t, can_r = (z[:, 33] > -1e6).numpy() & live, (z[:, 52] > -1e6).numpy() & live; odds_t += P[can_t][:, KIND == THROW].sum(1).tolist(); odds_r += P[can_r][:, 52].tolist()
            if up: z = z + up * thr
            act = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in (z, *L[1:])], -1)
            if rec:
                e = np.hypot(raw[:, V2_ENEMY_OFF], raw[:, V2_ENEMY_OFF + 1]) * wh; d = raw[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(N, N_DISC, V2_DISC_W)
                bad = (d[:, :, 6] > .5) & (d[:, :, 7] < .5) & (d[:, :, 10] < .5) & (np.hypot(d[:, :, 0], d[:, :, 1]) * wh < 5); act[can_r & (e > 4) & ~bad.any(1), 0] = 52
            r = can_r & (act[:, 0] == 52); starts += (r & ~was).sum(); was = r; n += live.sum()
            env.step(act); run.reset(env.ended)
            for i in env.pop_infos(): W.append(.5 if i["draw"] else float(i["win"])); thrown += i["throws"]
    m = n / 1800; q = lambda x: float(np.mean(x)) if len(x) else 0.
    return dict(net=net.split("/")[-2] + "/" + net.split("/")[-1][:-3], opp=opp[-24:], habit=habit, win=q(W), n=len(W), throws=thrown / m, recalls=float(starts / m), p_throw=q(odds_t), p_recall=q(odds_r))


if __name__ == "__main__":
    procs, out, nets, opps, habits = int(sys.argv[1]), sys.argv[2], *(x.split(",") for x in sys.argv[3:6])
    J = [(a, o, h, 900, 64) for a in nets for o in opps for h in habits]; R = []
    with get_context("spawn").Pool(procs) as P:
        for r in P.imap(go, J):
            R.append(r); print(f"{r['net'][-22:]:22s} {r['opp'][-12:]:12s} {r['habit']:7s} win {r['win']:.2f} ({r['n']}) | throws {r['throws']:5.1f} recalls {r['recalls']:5.1f} a minute | odds when open: throw {r['p_throw']:.2%}, recall {r['p_recall']:.3%}", flush=True); json.dump(R, open(out, "w"))
    print("WHYDONE")
