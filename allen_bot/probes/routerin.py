"""Row 239 (Allen: "make sure that this router is bug free, especially with the inputs"): what the auto router reads in real play, held against the game.
   python -m allen_bot.probes.routerin NET.pt FOE.pt,FOE.pt.. SECONDS
   1 the answers of its prediction net: how far its inputs lie from what it was taught on   2 per place: how far the way and the distance jump in a decision, and how often a place comes and goes
   3 his own boomerang and the enemy: do the place's distance and direction agree with the simulator"""
import os
import sys

import numpy as np

EACH = 12


def main(net: str, foes: list, seconds: int) -> None:
    import torch
    torch.set_num_threads(2); torch.manual_seed(7); torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot import goals as G
    from allen_bot.autorouter import READS, AutoRouter
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    N = EACH * len(foes); env, p = _duel(net, foes, N, 7, each=EACH); run = Runner(p, N); ask = []; rate = AutoRouter.rate
    class Ear(AutoRouter):
        def pick(self, x, q): ask.append((np.array(x[:, :READS]), np.array(q))); return super().pick(x, q)
    env.navigator.router = Ear(); X = np.full((N, READS), np.nan, np.float32); P = np.full((N, G.GOAL_W), np.nan, np.float32); V = np.full((N, 13), np.nan); keep = []
    J = {k: [] for k in range(13)}; T = {k: [] for k in range(13)}; C = np.zeros(13); E = np.zeros(13); A = np.zeros(13); dv = []; same = []
    for t in range(seconds * 30):
        on = env.alive.reshape(-1).copy()
        with torch.no_grad(): L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
        ask.clear(); env.step(np.stack([torch.multinomial(torch.softmax(y, -1), 1)[:, 0].numpy() for y in L], -1)); run.reset(env.ended)
        on = np.nonzero(env.alive.reshape(-1))[0]; x, q = ask[-1]; assert len(x) == len(on), (len(x), len(on)); v = rate(env.navigator.router, x, q); old = np.isfinite(P[on, 0]) & ~np.asarray(env.ended)[on]
        if t % 15 == 0: keep.append(x)
        a, b = P[on].reshape(len(on), -1)[:, :52].reshape(-1, 13, 4), q[:, :52].reshape(-1, 13, 4); E += (b[..., 0] > .5).sum(0); A += old.sum()
        for g in range(13):
            k = old & (a[:, g, 0] > .5) & (b[:, g, 0] > .5); C[g] += (old & ((a[:, g, 0] > .5) != (b[:, g, 0] > .5))).sum(); J[g] += (20 * np.abs(a[k, g, 3] - b[k, g, 3])).tolist(); T[g] += (a[k, g, 1:3] * b[k, g, 1:3]).sum(-1).tolist()
        both = old[:, None] & (a[..., 0] > .5) & (b[..., 0] > .5); dv += np.abs(v - V[on])[both].tolist()
        P[:], X[:], V[:] = np.nan, np.nan, np.nan; P[on], X[on], V[on] = q, x, v; env.pop_infos()
    b = env.navigator.router.b; K = np.concatenate(keep); print(f"{len(K)} inputs kept; a rating moves by {np.mean(dv):.3f} in a decision (half: {np.median(dv):.3f}, one in ten: {np.quantile(dv, .9):.3f})")
    print("place        there   comes/goes a s   distance jumps: half, 1 in 10, 1 in 100      the way turns by more than 45 degrees")
    for g in [g for g in range(13) if J[g]]: print(f"{G.GOALS[g]:11s} {E[g] / A[g]:5.0%} {30 * C[g] / A[g]:10.2f}          {np.median(J[g]):.2f}  {np.quantile(J[g], .9):.2f}  {np.quantile(J[g], .99):.2f}         {np.mean(np.array(T[g]) < .7):.1%}")
    np.savez(os.path.expanduser("~/routerin.npz"), x=K[::3].astype(np.float32))
    print("saved ~/routerin.npz")


if __name__ == "__main__":
    os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed"); os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1")
    main(os.path.expanduser(sys.argv[1]), [os.path.expanduser(f) for f in sys.argv[2].split(",")], int(sys.argv[3]))
