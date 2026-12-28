"""How much a net throws and calls its boomerang back (menu nets, memory included; Allen: "how much does our bot try recalling").
FLD=~/bfu-field python -m allen_bot.recalluse NET.pt OPP ...      one process per opponent"""
import os
import sys
from multiprocessing import get_context

import numpy as np


def go(a):
    net, opp, steps, N = a
    import torch
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    from allen_bot.recall import RecallTracker
    torch.set_num_threads(1); torch.manual_seed(5); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N); run, tr, wh = Runner(p, N), RecallTracker(N, 1 / 30), np.full((N, 2), 32, np.float32)
    n = dict(alive=0, unarmed=0, could=0, picked=0, throws=0, starts=0, pulls=0, back_pull=0, back_walk=0, rec_time=0); odds, W, was_hand, was_rec, cho = [], [], np.ones(N, bool), np.zeros(N, np.float32), np.zeros(N, bool)
    with torch.no_grad():
        for _ in range(steps):
            L = run.logits(torch.from_numpy(np.array(env.learner_obs()))); z = L[0]; act = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)
            hand, live = env.obs[:, 0, 6] > .5, env.alive[:, 0] & env.obs[:, 0].any(1)  # all zero = waiting for the next round; can = (z[:, 52] > -1e7).numpy() & live & ~hand; pick = can & (act[:, 0] == 52)
            n["alive"] += live.sum(); n["unarmed"] += (live & ~hand).sum(); n["could"] += can.sum(); n["picked"] += pick.sum(); n["starts"] += (pick & ~cho).sum(); cho = pick
            odds += torch.softmax(z, -1)[:, 52].numpy()[can].tolist()
            env.step(act); end = np.array(env.ended); run.reset(env.ended); tr.reset(end); tr.update(env.obs[:, 0], env.throw_held, wh, env.alive[:, 0])
            now = env.obs[:, 0, 6] > .5; ok = live & env.alive[:, 0] & ~end; got = ok & now & ~hand; n["back_pull"] += (got & (was_rec > 0)).sum(); n["back_walk"] += (got & ~(was_rec > 0)).sum()
            n["pulls"] += ((tr.t_rec > .22) & ~(was_rec > .22)).sum(); n["rec_time"] += (tr.t_rec > .22).sum(); was_rec = tr.t_rec.copy()
            for i in env.pop_infos(): W.append(i["win"]); n["throws"] += i["throws"]
    m = n["alive"] / 1800; o = np.array(odds)
    return f"{opp[-22:]:22s} win {np.mean(W):.2f} ({len(W)}) | a minute: throws {n['throws'] / m:.1f}, recalls begun {n['starts'] / m:.1f}, long enough to pull {n['pulls'] / m:.1f} | recalling {n['rec_time'] / n['alive']:.1%} of the time | unarmed {n['unarmed'] / n['alive']:.0%} | when he could recall ({n['could']} decisions) he does {n['picked'] / max(n['could'], 1):.1%}, odds under 1 in 1,000 in {(o < .001).mean():.0%} | got it back: pulled {n['back_pull']}, picked up {n['back_walk']}"


if __name__ == "__main__":
    J = [(sys.argv[1], o, int(os.environ.get("STEPS", 900)), 64) for o in sys.argv[2:]]
    with get_context("spawn").Pool(min(len(J), 5)) as P:
        for r in P.imap(go, J): print(r, flush=True)
