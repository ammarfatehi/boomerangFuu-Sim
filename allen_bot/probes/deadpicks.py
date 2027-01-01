"""Row 220: how often does a net pick a move that changes nothing, or that does the same as another direction? choices.py counts what is on offer; this counts what is picked, and how likely the net was to do so.
   python -m allen_bot.probes.deadpicks NET.pt [NET.pt ..]      a line per net and kind of move; same simulator trick as choices.look: the moment is played again with every open move"""
import sys

import numpy as np
import torch

from allen_bot import choices as C
from allen_bot.lstm import Runner
from allen_bot.menu import KIND
from allen_bot.preflight import _duel

NAMES = ("walk", "stand", "dash", "slash", "throw", "charge", "recall")


def one(net: str, foe: str, N: int = 32, looks: int = 120, seed: int = 5) -> None:
    torch.set_num_threads(1); torch.manual_seed(seed)
    env, p = _duel(net, foe, N, seed, flip=0); run = Runner(p, N)
    got = []
    for t in range(looks * 5):
        with torch.no_grad(): L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
        q = torch.softmax(L[0], -1).numpy(); a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)
        if t % 5 == 0:
            ok, dead, double, f = C.look(env, bool(p.lock), bool(p.aim))
            r = np.flatnonzero(ok.any(1)); got.append((a[r, 0], dead[r, a[r, 0]], double[r, a[r, 0]], ok[r].sum(1), (ok & ~dead)[r].sum(1), (q * dead)[r].sum(1), (q * double)[r].sum(1), f[r, 12] > 0.5))
        env.step(a); env.pop_infos(); run.reset(env.ended)
    m, dead, double, n_ok, n_live, pd, pb, fall = map(np.concatenate, zip(*got)); k = KIND[m]
    print(f"{net.split('/')[-1]:14} against {foe}: {len(m)} moments, {n_ok.mean():.1f} moves open; the pick changes nothing {dead.mean():.1%} (chance given to such moves {pd.mean():.1%}), same as another direction {double.mean():.1%} ({pb.mean():.1%})")
    print("     " + " | ".join(f"{NAMES[i]} {np.mean(k == i):.0%} of picks, {dead[k == i].mean():.0%} dead, {double[k == i].mean():.0%} double" for i in range(7) if (k == i).any()) + f" | dead dashes made while he falls: {(dead & fall & (k == 2)).sum()} of {(dead & (k == 2)).sum()}; looks while he falls: {fall.mean():.1%}", flush=True)


if __name__ == "__main__":
    for net in sys.argv[2:]:
        one(net, sys.argv[1])
