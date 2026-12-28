"""D177: is the place he chooses worth anything? The same net plays with its own choices, with random ones and always towards the enemy.

  python -m allen_bot.goaluse NET.pt ROUNDS OPP...      prints wins, how he spends his choices and whether he goes there; last line PASS or FAIL
  EACH=1 python -m allen_bot.goaluse NET.pt ROUNDS OPP...   wins when he is always sent to one place, and how well he follows there
PASS: his own choices win at least .03 more than random ones and than always the enemy, on average over the opponents, and he does walk where he said
(pay above .15). Random alone is not enough: a net that obeys more loses more when sent to random places."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

from allen_bot.goals import GOALS, N_GOALS


def play(net, opp, how, rounds, N=64, seed=9, follow=None, rate=1 / 15):
    """how: "own", "random" (a new place as often as he changes his mind himself: rate) or the name of a place"""
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False); env, p = _duel(net, opp, N, seed); run = Runner(p, N); W, pay, share, ch = [], [], np.zeros(N_GOALS), [0, 0]; g = np.random.default_rng(seed); quota = -(-rounds // N); done = np.zeros(N, int)
    with torch.no_grad():
        for _ in range(60000):
            L = run.logits(torch.from_numpy(np.array(env.learner_obs()))); a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1); ask, ok, live, had = env.goals.ask, env.goals.ok, env.alive[:, 0].copy(), env.goals.seen.copy()
            if how == "random": a[:, 1] = np.where(ask | (g.random(N) < rate), (g.random((N, N_GOALS)) * (ok & (np.arange(N_GOALS) != had[:, None]))).argmax(1), had)
            if how in GOALS: a[:, 1] = np.where(ok[:, GOALS.index(how)], GOALS.index(how), ok.argmax(1))
            cur = np.maximum(had, 0); far = env.goals.dist[np.arange(N), cur] > 3
            share += np.bincount(a[live, 1], minlength=N_GOALS); ch[0] += int((a[:, 1] != had)[live & ~ask].sum()); ch[1] += int((live & ~ask).sum()); env.step(a); pay.append(env.walk_pay[live]); run.reset(env.ended)
            if follow is not None: k = live & far & ~ask & ~env.ended; np.add.at(follow, cur[k], np.stack([env.walk_pay[k], np.ones(k.sum())], -1))
            for i in env.pop_infos():  # the same number of rounds from every match: short ones would count too often
                if done[i["env"]] < quota: W.append(i["win"]); done[i["env"]] += 1
            if (done >= quota).all(): break
    return np.array(W, float), float(np.concatenate(pay).mean()), share / max(share.sum(), 1), ch[0] / max(ch[1], 1)


def each(net, rounds, opps):
    torch.set_num_threads(1)
    for o in opps:
        rate = 1 / 15
        for h in ("own", "random", *GOALS):
            f = np.zeros((N_GOALS, 2)); w, _, sh, c_ = play(net, o, h, rounds, follow=f, rate=rate); rate = c_ if h == "own" else rate
            print(f"{o[-24:]} | {h}: wins {w.mean():.3f} (+-{1.96 * .5 / len(w) ** .5:.3f}) | follows when over 3 away: " + ", ".join(f"{g} {x / max(n, 1):.2f} ({c:.0%})" for g, (x, n), c in zip(GOALS, f, sh) if c > .02), flush=True)


def main(net, rounds, opps):
    torch.set_num_threads(1); D, E, P = [], [], []
    for o in opps:
        r = {"own": play(net, o, "own", rounds)}; r |= {h: play(net, o, h, rounds, rate=r["own"][3]) for h in ("random", "enemy")}; w = {h: v[0].mean() for h, v in r.items()}; D.append(w["own"] - w["random"]); E.append(w["own"] - w["enemy"]); P.append(r["own"][1])
        print(f"{o[-30:]}: wins own {w['own']:.3f}, random {w['random']:.3f}, always the enemy {w['enemy']:.3f} (+-{1.96 * .5 / len(r['own'][0]) ** .5:.3f}) | goes there {r['own'][1]:.2f} | changes his mind every {1 / 30 / max(r['own'][3], 1e-4):.1f} s | " + ", ".join(f"{g} {x:.0%}" for g, x in zip(GOALS, r["own"][2])), flush=True)
    print(f"{'PASS' if min(np.mean(D), np.mean(E)) >= .03 and np.mean(P) > .15 else 'FAIL'}: own choices {np.mean(D):+.3f} over random ones, {np.mean(E):+.3f} over always the enemy, goes there {np.mean(P):.2f}")


if __name__ == "__main__":
    (each if os.environ.get("EACH") else main)(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
