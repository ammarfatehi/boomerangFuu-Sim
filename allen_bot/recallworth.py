"""D297: does a net call its boomerang back with the button, and does that win rounds?
Every net plays every opponent twice from the same starts: as it is, and with recall taken away from it (`blocked`).
   python -m allen_bot.recallworth PROCS NAME=NET.pt,NAME=NET.pt OPP.pt,OPP.pt [ROUNDS=96 a pair] [OUT.json]
recall %  = share of the time with its boomerang out in which it holds recall (as in playstyle.py);  pulls % = in which the button really pulled (nothing moves before .22 s)
unarmed % = share of the time without a boomerang in hand;  worth = points won more than with recall blocked, a draw half, with the 95% interval from the matches"""
import json
import os
import sys
from pathlib import Path

import numpy as np

EACH = 12  # matches side by side for one opponent: the six maps from both sides


def play(job, most=10 ** 9):
    name, net, opps, seed, K, blocked = job
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot.aimbot import N_DISC, V2_DISC_OFF, V2_DISC_W
    from allen_bot.env import PULLS
    from allen_bot.lstm import Runner
    from allen_bot.menu import KIND, RECALL, RECALL_I
    from allen_bot.preflight import _duel
    N = EACH * len(opps); env, p = _duel(net, opps, N, seed, each=EACH); run = Runner(p, N)
    c = dict.fromkeys(("t", "out", "rec", "pull", "unarmed", "holds", "throws", "pull_unpressed", "held_no_pull"), 0); won, n, held, was = np.zeros(N), np.zeros(N, int), np.zeros(N, int), None
    with torch.no_grad():
        while (n < K).any() and most > 0:
            most -= 1; on = n < K; o = np.nan_to_num(env.obs[:, 0]); D = o[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(N, N_DISC, V2_DISC_W); out = ((D[:, :, 6] > .5) & (D[:, :, 7] > .5)).any(1); armed = o[:, 6] > .5
            x = run.logits(torch.from_numpy(np.array(env.learner_obs())))
            if blocked: x[0][:, RECALL_I] = -1e8
            a = np.stack([torch.multinomial(torch.softmax(y, -1), 1)[:, 0].numpy() for y in x], -1); rec = KIND[a[:, 0]] == RECALL
            held = np.where(rec, held + 1, 0); env.step(a); run.reset(env.ended); go = on & ~env.ended
            pull = env.vec.get_clocks()[:, 0, 3] > PULLS
            c["t"] += go.sum(); c["out"] += (go & out).sum(); c["rec"] += (go & out & rec).sum(); c["pull"] += (go & out & pull).sum(); c["unarmed"] += (go & ~armed).sum(); c["holds"] += (go & (held == 8)).sum()
            if was is not None: c["throws"] += (go & was & ~armed & out).sum()
            c["pull_unpressed"] += (go & pull & ~rec).sum(); c["held_no_pull"] += (go & (held >= 9) & out & ~pull).sum()
            held[env.ended] = 0; was = armed & ~env.ended
            for i in env.pop_infos():
                e = i["env"]
                if n[e] < K: n[e] += 1; won[e] += i["win"] + .5 * i["draw"] * (not i["win"])
    return name, blocked, seed, won / K, {k: int(v) for k, v in c.items()}


def main():
    from allen_bot.boxes import MAPS
    os.environ.setdefault("ALLEN_ARENAS", MAPS); os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1")
    from multiprocessing import get_context
    procs, nets, opps, rounds = int(sys.argv[1]), dict(x.split("=") for x in sys.argv[2].split(",")), [os.path.expanduser(x) for x in sys.argv[3].split(",")], int(sys.argv[4]) if len(sys.argv) > 4 else 96
    parts = max(1, rounds // (EACH * 4)); jobs = [(a, os.path.expanduser(f), opps, 500 + s, 4, b) for s in range(parts) for a, f in nets.items() for b in (False, True)]; R = {}
    with get_context("spawn").Pool(procs) as P:
        for name, b, seed, w, c in P.imap_unordered(play, jobs): R[name, b, seed] = w, c
    print(f"{parts * EACH * 4} rounds a pair, against {', '.join(Path(x).stem for x in opps)}\n{'':10s}{'recall %':>9s}{'pulls %':>9s}{'unarmed %':>11s}{'holds/min':>11s}{'throws/min':>12s}{'points':>8s}{'blocked':>9s}   worth"); res = {}
    for a in nets:
        S = {b: np.concatenate([R[a, b, 500 + s][0] for s in range(parts)]) for b in (False, True)}; c = {k: sum(R[a, False, 500 + s][1][k] for s in range(parts)) for k in R[a, False, 500][1]}; d = 100 * (S[False] - S[True]); e = 1.96 * d.std(ddof=1) / len(d) ** .5; m = c["t"] / 1800
        r = dict(recall=100 * c["rec"] / max(c["out"], 1), pulls=100 * c["pull"] / max(c["out"], 1), unarmed=100 * c["unarmed"] / c["t"], holds=c["holds"] / m, throws=c["throws"] / m, points=100 * S[False].mean(), blocked=100 * S[True].mean(), worth=d.mean(), pm=e, counts=c, by_opp={Path(o).stem: round(float(d.reshape(parts, len(opps), EACH)[:, i].mean()), 1) for i, o in enumerate(opps)}); res[a] = r
        print(f"{a:10s}{r['recall']:9.1f}{r['pulls']:9.1f}{r['unarmed']:11.1f}{r['holds']:11.1f}{r['throws']:12.1f}{r['points']:8.1f}{r['blocked']:9.1f}   {r['worth']:+.1f} +- {e:.1f}   pulled without the button {c['pull_unpressed']}, held .3 s without a pull {c['held_no_pull']} of {c['rec']}")
    if len(nets) > 1:
        k = len(nets); print(f"{'together':10s}{'':68s}   {sum(r['worth'] for r in res.values()) / k:+.1f} +- {sum(r['pm'] ** 2 for r in res.values()) ** .5 / k:.1f}")  # the nets were trained apart, their errors are independent
    if len(sys.argv) > 5: json.dump(res, open(sys.argv[5], "w"), indent=1)


if __name__ == "__main__":
    main()
