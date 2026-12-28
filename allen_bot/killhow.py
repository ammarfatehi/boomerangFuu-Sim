"""D196: how does each side get its kills? For every round that ends by a kill: what kills (returning disc, thrown disc, slash, edge or water), and whether in the
last second the killer dashed and the victim was stunned (the slam). FLD, ALLEN_ARENAS as for the exam.   python -m allen_bot.killhow PROCS NET.pt,NET.pt OPP,OPP [STEPS=900]"""
import sys
from collections import Counter
from multiprocessing import get_context

import numpy as np

HOW = ("returning disc", "thrown disc", "slash", "edge or water", "pushed into a disc")


def go(job):
    net, opp, seed, steps, N = job
    import torch
    from allen_bot.aimbot import N_DISC, V2_DISC_OFF, V2_DISC_W
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); run = Runner(p, N); H = []; C = {"we": Counter(), "he": Counter()}; rounds = wins = 0
    with torch.no_grad():
        for _ in range(steps):
            o = np.nan_to_num(env.obs[:, 0].copy()); D = o[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(N, N_DISC, V2_DISC_W)
            there, mine, back, lies = D[:, :, 6] > .5, D[:, :, 7] > .5, D[:, :, 9] > .5, D[:, :, 10] > .5; s = {}
            for who, own, dash, stun in (("we", mine, o[:, 9], o[:, 14 + 12]), ("he", ~mine, o[:, 14 + 10], o[:, 11])):
                d = there & own; s[who] = np.stack([(d & back).any(1), (d & ~back & ~lies).any(1), d.any(1), dash > .5, stun > .5], 1)  # stun: of the other one
            H.append(s); H = H[-30:]; L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
            env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run.reset(env.ended)
            for x in env.pop_infos():
                rounds += 1; wins += x["win"] if not x["draw"] else .5
                if x["draw"] or x["ticks"] < 90 or len(H) < 30: continue
                who = "we" if x["win"] > 0 else "he"; h = np.stack([q[who][x["env"]] for q in H]); c = C[who]; c["n"] += 1
                how = "edge or water" if who == "he" and x["zone_deaths"] > 0 else "returning disc" if h[-3:, 0].any() else "thrown disc" if h[-3:, 1].any() else "pushed into a disc" if h[-1, 2] else "slash"
                c[how] += 1; c[how, "slam"] += h[:, 3].any() and h[:, 4].any()
    return net, opp, rounds, wins, C


if __name__ == "__main__":
    procs, nets, opps = int(sys.argv[1]), sys.argv[2].split(","), sys.argv[3].split(","); steps = int(sys.argv[4]) if len(sys.argv) > 4 else 900
    print("share of the kills (in brackets: of those, with a slam in the last second). Our kills by an edge or water count as slash or disc.")
    with get_context("spawn").Pool(procs) as P:
        for net, opp, n, w, C in P.imap_unordered(go, [(a, o, 71, steps, 48) for a in nets for o in opps]):
            print(f"{'/'.join(net.split('/')[-2:])[:-3]:22s} {opp[-16:]:16s} win {w / max(n, 1):.2f} ({n})")
            for who in ("we", "he"): c = C[who]; m = max(c["n"], 1); print(f"   {who} kill {c['n']:4d}: " + " | ".join(f"{k} {c[k] / m:.0%} ({c[k, 'slam'] / max(c[k], 1):.0%})" for k in HOW), flush=True)
