# D133: how do opponents behave and how does a net do against them? stbeh.py NET PROCS NAME=ckpt ...
import sys, numpy as np
from multiprocessing import get_context
def go(a):
    net, name, spec, seed = a
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot import preflight as F
    env, p = F._duel(net, spec, 96); s1 = env.opp_seats[0]; c = np.zeros(8); W = [[] for _ in range(96)]; T = []
    prev = env.obs[:, s1].copy(); wh0 = None
    with torch.no_grad():
        for _ in range(1200):
            P = [torch.softmax(x, -1) for x in p.actor_logits(torch.from_numpy(np.array(env.learner_obs())))]
            env.step(np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1))
            o = env.obs[:, s1]; al = env.seat_alive[:, s1] & env.alive[:, 0] & ~env.ended; wh = env.arena_wh[env.get_arena_indices()] / 2
            d = np.linalg.norm((o[:, :2] - env.obs[:, 0, :2]) * wh, axis=-1)
            c += [al.sum(), ((prev[:, 6] > .5) & (o[:, 6] < .5) & al).sum(), ((prev[:, 10] < .5) & (o[:, 10] > .5) & al).sum(), ((env._opp_dash_cd[:, s1] > .5) & al).sum(), d[al].sum(), (o[al, 6] > .5).sum(), (d[al] < 5).sum(), 0]
            prev = o.copy()
            for i in env.pop_infos(): W[i["env"]].append(i["win"]); T.append(i["ticks"] / 60)
    # first 3 rounds of every match: no bias to short rounds
    return name, c, [x for w in W for x in w[:3]], T
if __name__ == "__main__":
    net, pr = sys.argv[1], int(sys.argv[2]); S = [x.split("=") for x in sys.argv[3:]]; G = {}
    with get_context("spawn").Pool(pr) as P:
        for n, c, W, T in P.imap(go, [(net, n, s, 5 + 10 * k) for n, s in S for k in range(2)]):
            g = G.setdefault(n, [np.zeros(8), [], []]); g[0] += c; g[1] += W; g[2] += T
    for n, (c, W, T) in G.items():
        m = 1800 / c[0]
        print(f"{n:10s} we win {np.mean(W):.2f} (n{len(W)}) | a minute: throws {c[1] * m:5.1f} slashes {c[2] * m:5.1f} | distance {c[4] / c[0]:4.1f}, closer than 5 {c[6] / c[0]:.0%}, holds its disc {c[5] / c[0]:.0%} | rounds {np.mean(T):.1f} s", flush=True)
