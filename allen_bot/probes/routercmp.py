"""D328: how far is a router from another one?   python -m allen_bot.probes.routercmp NET.pt FOE.pt,FOE.pt.. SECONDS A.npz|now B.npz [C.npz ..]
   Matches are led by A; at every decision the others are asked too: how often would they pick another place, and which ones they like more."""
import os
import sys

import numpy as np


def main(net: str, foes: list, seconds: int, files: list) -> None:
    import torch
    torch.set_num_threads(1); torch.manual_seed(7); torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot import goals as G
    from allen_bot.autorouter import FILE, SHARP, AutoRouter
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    N = 8 * len(foes); env, p = _duel(net, foes, N, 7, each=8); run = Runner(p, N); R = [AutoRouter(FILE if f == "now" else os.path.expanduser(f)) for f in files]; V, Q = [[] for _ in R], []
    class Ear:
        def pick(self, x, q):
            for v, r in zip(V, R): v.append(r.rate(x, q) * SHARP)
            Q.append(np.array(q)); return G.block(V[0][-1], q, np).argmax(1)
    env.navigator.router = Ear()
    for t in range(seconds * 30):
        with torch.no_grad(): L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
        env.step(np.stack([torch.multinomial(torch.softmax(y, -1), 1)[:, 0].numpy() for y in L], -1)); run.reset(env.ended); env.pop_infos()
    q = np.concatenate(Q); free = q.copy(); free[:, 4 * G.N_GOALS:5 * G.N_GOALS] = 0; V = [np.concatenate(v) for v in V]; ok = q[:, :4 * G.N_GOALS:4] > .5
    for f, v in zip(files, V):
        a, b = G.block(v, q, np), G.block(v, free, np); to, like = a.argmax(1), b.argmax(1); w = np.where(ok, v, np.nan); s = np.sort(np.where(ok, v, -1e9), 1)
        if f == files[0]: to0, like0, w0 = to, like, w
        d = (w - np.nanmean(w, 1, keepdims=True)) - (w0 - np.nanmean(w0, 1, keepdims=True))
        print(f"{f:32s} picks another place in {np.mean(to != to0):.1%}, likes another best in {np.mean(like != like0):.1%}; ratings moved by {np.sqrt(np.nanmean(d ** 2)):.2f} (they differ by {np.nanmean(np.nanstd(w, 1)):.2f} among themselves, best ahead by {np.median(s[:, -1] - s[:, -2]):.2f})")
        print("    likes best: " + " ".join(f"{g} {np.mean(like == k):.0%}" for k, g in enumerate(G.GOALS) if (like == k).any()))
        print("    against the first: " + " ".join(f"{g} {np.nanmean(d[:, k]):+.1f}" for k, g in enumerate(G.GOALS) if ok[:, k].any()))


if __name__ == "__main__":
    os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed"); os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1")
    main(os.path.expanduser(sys.argv[1]), [os.path.expanduser(f) for f in sys.argv[2].split(",")], int(sys.argv[3]), sys.argv[4:])
