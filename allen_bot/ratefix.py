"""D186: which lesson makes the best of rated moments? Offline, on moments that were not learned from: how much better are the tries he now prefers?
The held-out ratings have their own luck, so luck cannot help a lesson here:  gain = sum over the tries of (new odds - old odds) x rating.

  python -m allen_bot.ratefix NET.pt TRAIN.npz,.. TEST.npz,..      PLACES=1: the places (second output)
lessons:  exp   towards old odds x exp(rating / T), cross entropy (the first trial: luck lifts rare moves)
          log   the same, but as a distance between log odds: luck averages out
          pg    more of what was rated better, less of the rest (GRPO's way, linear in the rating)"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch

from allen_bot.policy import AllenPolicy


def among(z, m, ok):
    return torch.log_softmax(z.gather(1, m.clamp(min=0)).masked_fill(~ok, -1e9), 1)


def lesson(kind, z, old, m, ok, q, T):
    lp, n = among(z, m, ok), ok.sum(1, keepdim=True)
    if kind == "log":
        d = (z - old).gather(1, m.clamp(min=0)); a = q - (q * ok).sum(1, keepdim=True) / n; e = torch.where(ok, d - a / T, 0.); e = torch.where(ok, e - e.sum(1, keepdim=True) / n, 0.)
        return (e * e).sum(1).mean() / 2
    l0 = among(old, m, ok); a = q - (l0.exp() * q * ok).sum(1, keepdim=True)
    if kind == "exp":
        g = torch.softmax((l0 + a / T).masked_fill(~ok, -1e9), 1); return (g * (g.clamp(min=1e-9).log() - lp).masked_fill(~ok, 0.)).sum(1).mean()
    return -(lp.exp() * a * ok).sum(1).mean() / T


def main(net, train, test, place=False, rounds=(1, 2, 4, 8), mb=256):
    torch.set_num_threads(int(os.environ.get("THREADS", 4))); torch.manual_seed(0)
    def load(fs):
        D = [np.load(f) for f in fs]; g = lambda k: torch.from_numpy(np.concatenate([d[k] for d in D])); m = g("m"); return g("o"), g("st").transpose(0, 1), m, m >= 0, torch.where(m >= 0, g("q").float(), 0.)
    A, B = load(train), load(test); p0 = AllenPolicy.from_checkpoint(net, obs_dim=A[0].shape[1], actor_only=True).eval(); c = int(place)
    run = lambda p, o, st: torch.cat([p.step(o[i:i + 2048], st[:, i:i + 2048])[0][c] for i in range(0, len(o), 2048)])
    with torch.no_grad(): zA, zB = run(p0, *A[:2]), run(p0, *B[:2])
    def gain(z, D, z0):
        _, _, m, ok, q = D; new, old = among(z, m, ok).exp(), among(z0, m, ok).exp(); g = ((new - old) * q).sum(1); full = torch.log_softmax(z, 1); o_ = torch.log_softmax(z0, 1)
        return g.mean().item(), 1.96 * g.std().item() / len(g) ** .5, (full.exp() * (full - o_).clamp(-30, 30)).sum(1).mean().item(), -(full.exp() * full.clamp(min=-50)).sum(1).mean().item()
    n = len(A[2]); print(f"{n} moments to learn from, {len(B[2])} to test on; spread of his choice {gain(zB, B, zB)[3]:.3f}\nlesson, passes: gain on held-out moments (+- 95%) | how far he moved (KL) | spread of his choice | gain on the learned ones")
    for kind, T, lr in [x.split(":") for x in os.environ.get("LESSONS", "exp:.25:3e-4 exp:.5:3e-4 log:.25:3e-4 log:.5:3e-4 log:1:3e-4 pg:.25:3e-4").split()]:
        p = copy.deepcopy(p0); opt = torch.optim.Adam(p.actor_parameters(), float(lr)); torch.manual_seed(1)
        for r in range(1, max(rounds) + 1):
            for i in torch.randperm(n).split(mb):
                z = p.step(A[0][i], A[1][:, i])[0][c]; l = lesson(kind, z, zA[i], A[2][i], A[3][i], A[4][i], float(T)); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(p.actor_parameters(), .5); opt.step()
            if r in rounds:
                with torch.no_grad(): t, a = gain(run(p, *B[:2]), B, zB), gain(run(p, *A[:2]), A, zA)
                print(f"{kind} T {T} lr {lr}, {r}: {t[0]:+.4f} +- {t[1]:.4f} | {t[2]:.3f} | {t[3]:.3f} | {a[0]:+.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","), bool(os.environ.get("PLACES")))
