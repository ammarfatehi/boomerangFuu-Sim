"""D133: are styled opponents new to a net, and which styles beat it? python -m allen_bot.stylecheck NET.pt PROCS OPP [OPP ..]   (OPP may be style:x.pt)"""
import sys
from multiprocessing import get_context

import numpy as np


def go(a):
    net, opp, seed = a
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot import preflight as F
    env, p = F._duel(net, opp, 96)
    env.pool.seed = seed
    W, S, c = [], [], np.zeros(4)
    s1 = env.opp_seats[0]
    with torch.no_grad():
        for _ in range(900):
            P = [torch.softmax(x, -1) for x in p.actor_logits(torch.from_numpy(np.array(env.learner_obs())))]
            env.step(np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1))
            st = env.pool.styles
            c += [env.seat_alive[:, s1].sum(), 0, 0, 0]
            for i in env.pop_infos():
                W.append((i["win"], i["draw"], i["ticks"] / 60))
                if st is not None:
                    S.append([st.p[k][i["env"] * 5 + s1 - 1] for k in st.p])
    return net, opp, W, S


if __name__ == "__main__":
    from allen_bot.styles import FIELDS
    net, pr, opps = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    G = {}
    with get_context("spawn").Pool(pr) as P:
        for n, o, W, S in P.imap(go, [(net, o, 11 + 100 * k) for o in opps for k in range(2)]):
            g = G.setdefault(o, ([], []))
            g[0].extend(W)
            g[1].extend(S)
    al_w, al_s = [], []
    for o, (W, S) in G.items():
        W = np.array(W)
        print(f"{o:42s} net wins {W[:, 0].mean():.2f} draws {W[:, 1].mean():.2f} n{len(W)} rounds of {W[:, 2].mean():.1f} s", flush=True)
        if S:
            al_w.append(W[:, 0])
            al_s.append(np.array(S))
    if al_s:
        w, s = np.concatenate(al_w), np.concatenate(al_s)
        print("the net's win rate by style, low / middle / high third of each knob (0 = off, own row):")
        for j, k in enumerate(FIELDS):
            v, on = s[:, j], s[:, j] > 0
            q = np.quantile(v[on], [1 / 3, 2 / 3]) if on.sum() > 30 else [0, 0]
            f = lambda m: f"{w[m].mean():.2f}" if m.sum() > 10 else " -  "
            print(f"  {k:8s} off {f(~on)} | {f(on & (v <= q[0]))} {f(on & (v > q[0]) & (v <= q[1]))} {f(on & (v > q[1]))}")
