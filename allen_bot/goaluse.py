"""D177: is the place he chooses worth anything? The same net plays with its own choices, with random ones and always towards the enemy.

  python -m allen_bot.goaluse NET.pt ROUNDS OPP...      prints wins, how he spends his choices and whether he goes there; last line PASS or FAIL
PASS: his own choices win at least .03 more than random ones on average over the opponents, and he does walk where he said (pay above .15)."""
from __future__ import annotations

import sys

import numpy as np
import torch

from allen_bot.goals import ENEMY, GOALS, N_GOALS


def play(net, opp, how, rounds, N=64, seed=9):
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False); env, p = _duel(net, opp, N, seed); run = Runner(p, N); W, pay, share = [], [], np.zeros(N_GOALS); g = np.random.default_rng(seed); quota = -(-rounds // N); done = np.zeros(N, int)
    with torch.no_grad():
        for _ in range(60000):
            L = run.logits(torch.from_numpy(np.array(env.learner_obs()))); a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1); ask, ok, live = env.goals.ask, env.goals.ok, env.alive[:, 0].copy()
            if how == "random": a[:, 1] = (g.random((N, N_GOALS)) * ok).argmax(1)
            if how == "enemy": a[:, 1] = np.where(ok[:, ENEMY], ENEMY, ok.argmax(1))
            share += np.bincount(a[ask & live, 1], minlength=N_GOALS); env.step(a); pay.append(env.walk_pay[live]); run.reset(env.ended)
            for i in env.pop_infos():  # the same number of rounds from every match: short ones would count too often
                if done[i["env"]] < quota: W.append(i["win"]); done[i["env"]] += 1
            if (done >= quota).all(): break
    return np.array(W, float), float(np.concatenate(pay).mean()), share / max(share.sum(), 1)


def main(net, rounds, opps):
    torch.set_num_threads(1); D, P = [], []
    for o in opps:
        r = {h: play(net, o, h, rounds) for h in ("own", "random", "enemy")}; w = {h: v[0].mean() for h, v in r.items()}; D.append(w["own"] - w["random"]); P.append(r["own"][1])
        print(f"{o[-30:]}: wins own {w['own']:.3f}, random {w['random']:.3f}, always the enemy {w['enemy']:.3f} (+-{1.96 * .5 / len(r['own'][0]) ** .5:.3f}) | goes there {r['own'][1]:.2f} | " + ", ".join(f"{g} {x:.0%}" for g, x in zip(GOALS, r["own"][2])), flush=True)
    print(f"{'PASS' if np.mean(D) >= .03 and np.mean(P) > .15 else 'FAIL'}: own choices {np.mean(D):+.3f} over random ones, goes there {np.mean(P):.2f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
