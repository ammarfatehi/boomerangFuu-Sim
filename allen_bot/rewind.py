"""D186 (Allen: "score the advantage directly by rewinding the simulator", "shouldn't the main net just be the move rater?")
Stop N running duels, copy the process once per try (os.fork: simulator, both bots, their memories), make another move in each copy, play on for a
moment, and let the judge of the training (the critic) say what the place it led to is worth:  rating = what was earned on the way + judge at the end.
All tries of a moment have the same dice, other dice than the real round will have. The simulator needs BFU_SERIAL=1 (no helper threads in a copy).

  BFU_SERIAL=1 python -m allen_bot.rewind check OUT.npz NET.pt OPP SEED [PAUSES=2]    do the best-rated moves really win more? NET.pt with its critic
  python -m allen_bot.rewind show OUT.npz ..."""
from __future__ import annotations

import mmap
import os
import sys
import time

import numpy as np
import torch

from allen_bot.menu import KIND, MOVES, N_MOVES

HOLD = np.array([{"walk": 4, "stand": 4, "charge": 4, "recall": 4}.get(k, 1) for k, _ in MOVES])  # decisions a move is kept up, then the net plays (as D163)
TRIES, LIKELY = 8, 3


def shared(shape, dtype=np.float32) -> np.ndarray:
    """An array that copies of this process write into."""
    return np.frombuffer(mmap.mmap(-1, max(int(np.prod(shape)) * np.dtype(dtype).itemsize, 1)), dtype).reshape(shape)


def tries(logits: np.ndarray, rng, k: int = TRIES, likely: int = LIKELY) -> np.ndarray:
    """(n, moves) -> (n, k): the net's likeliest open moves, then other open ones at random; -1 where there are no more."""
    ok = logits > -1e6
    key = np.where(ok, rng.random(logits.shape), -1.0)
    top = np.argsort(-np.where(ok, logits, -np.inf), 1)[:, :likely]
    np.put_along_axis(key, top, np.where(np.take_along_axis(ok, top, 1), 3.0 - np.arange(likely) * .1, -1.0), 1)
    m = np.argsort(-key, 1)[:, :k]
    return np.where(np.take_along_axis(key, m, 1) >= 0, m, -1)


def dice(env, seed: int) -> None:
    torch.manual_seed(seed); env.pool.rng = np.random.default_rng(seed + 5)


@torch.no_grad()
def play_on(env, run, L, move, steps, gamma, marks=(), see=None):
    """In a copy: move (n,) first (-1 = the net's own choice), then the net. -> earned (n,), over (n,), won (n,; nan = not over). see(i, earned, over): at marks"""
    n = len(move); earned, over, won, g = np.zeros(n, np.float32), np.zeros(n, bool), np.full(n, np.nan), 1.0; i = np.arange(n)
    for t in range(steps):
        a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)
        f = (move >= 0) & (t < HOLD[move]) & ~over; f &= L[0].numpy()[i, move] > -1e6; a[f, 0] = move[f]
        r = env.step(a)[1]; earned += np.where(over, 0, g * r); g *= gamma
        for x in env.pop_infos():
            if np.isnan(won[x["env"]]): won[x["env"]] = .5 if x["draw"] else float(x["win"])
        over |= env.ended; run.reset(env.ended)
        if t + 1 in marks: see(marks.index(t + 1), earned, over)
        if t + 1 == steps or over.all():
            for j, m in enumerate(marks):
                if m > t + 1: see(j, earned, over)
            break
        L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
    return earned, over, won


def copies(jobs, at_once: int = 1) -> None:
    """Each job in a copy of this process; they leave their results in shared arrays."""
    left = []
    def wait():
        assert os.waitpid(left.pop(0), 0)[1] == 0, "a copy failed"
    for job in jobs:
        pid = os.fork()
        if not pid:
            try:
                job(); os._exit(0)
            except BaseException:
                import traceback; traceback.print_exc(); sys.stderr.flush()
            finally:
                os._exit(1)
        left.append(pid)
        if len(left) >= at_once: wait()
    while left: wait()


AT = (15, 30, 60)


def check(out, net, opp, seed, pauses=2, N=64, rounds=8, long=240):
    """For each horizon of AT: the best-rated of TRIES moves against the net's own play, both played out with fresh dice."""
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    from allen_bot.policy import AllenPolicy
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    env, p = _duel(net, opp, N, seed); P = env.privileged_obs(); sd = torch.load(net, map_location="cpu", weights_only=True)
    full = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, critic_priv_dim=P.shape[-1]).eval(); assert any(k.startswith("critic_enc.") for k in sd), "no critic in this file"
    run, rng, R, D, gamma = Runner(p, N), np.random.default_rng(seed), [], np.array(env.learner_obs()).shape[-1], .998
    for pause in range(pauses):
        with torch.no_grad():
            for _ in range(75):
                L = run.logits(torch.from_numpy(np.array(env.learner_obs()))); env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run.reset(env.ended); env.pop_infos()
            L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
        live = env.alive[:, 0].copy(); lg = L[0].numpy().copy(); M = np.concatenate([np.full((N, 1), -1), tries(lg, rng)], 1); K = M.shape[1]; t0 = time.time()
        o, q, e, ov = shared((K, 3, N, D)), shared((K, 3, N, P.shape[-1])), shared((K, 3, N)), shared((K, 3, N), np.bool_)
        def rate(k):
            def see(i, earned, over): o[k, i], q[k, i], e[k, i], ov[k, i] = env.learner_obs(), env.privileged_obs(), earned, over
            dice(env, 1000 * pause + 7); play_on(env, run, L, M[:, k], max(AT), gamma, AT, see)
        copies([lambda k=k: rate(k) for k in range(K)])
        with torch.no_grad(): V = torch.cat([full.get_value(torch.from_numpy(o[k].reshape(3 * N, D).copy()), priv=torch.from_numpy(q[k].reshape(3 * N, -1).copy())) for k in range(K)]).numpy().reshape(K, 3, N)
        Q = e + np.where(ov, 0, V * gamma ** np.array(AT)[None, :, None]); Q[:, :, :] = np.where((M.T[:, None] < 0) & (np.arange(K) > 0)[:, None, None], np.nan, Q); t1 = time.time()
        pick = np.stack([M[np.arange(N), 1 + np.nanargmax(Q[1:, i], 0)] for i in range(3)]); W = shared((rounds, 4, N))
        def out_(r, j): dice(env, 50000 + 1000 * pause + r); w = play_on(env, run, L, np.full(N, -1) if j == 0 else pick[j - 1], long, gamma)[2]; W[r, j] = np.where(np.isnan(w), .5, w)
        copies([lambda r=r, j=j: out_(r, j) for r in range(rounds) for j in range(4)])
        R.append(dict(Q=Q.transpose(2, 0, 1)[live], M=M[live], W=np.array(W).transpose(2, 0, 1)[live], pick=pick.T[live], p=torch.softmax(L[0], -1).numpy()[np.arange(N)[:, None], pick.T][live]))
        np.savez(out, **{k: np.concatenate([r[k] for r in R]) for k in R[0]}); print(f"{opp[-26:]} pause {pause}: {live.sum()} moments, rated in {t1 - t0:.0f} s, played out in {time.time() - t1:.0f} s", flush=True)


def show(files):
    ci = lambda v: 1.96 * np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    D = [(f, np.load(f)) for f in files]
    print("opponent | moments | own play wins | looked ahead: gain of the best-rated move, everywhere / where it promises .1 more than own play (share of moments)")
    for name, S in [(os.path.basename(f), [d]) for f, d in D] + [("ALL", [d for _, d in D])]:
        W, Q, pk = (np.concatenate([d[k] for d in S]) for k in ("W", "Q", "pick")); w = W.mean(1); s = f"{name} | {len(w)} | {w[:, 0].mean():.3f}"
        for i, h in enumerate(AT):
            g = w[:, 1 + i] - w[:, 0]; b = np.nanmax(Q[:, 1:, i], 1) - Q[:, 0, i] > .1; s += f" | {h / 30:.1f} s: {g.mean():+.3f} +- {ci(g):.3f} / {g[b].mean():+.3f} +- {ci(g[b]):.3f} ({b.mean():.0%})"
        print(s)
    for i, h in enumerate(AT): print(f"{h / 30:.1f} s picks:", {k: int((KIND[pk[:, i]] == j).sum()) for j, k in enumerate(("walk", "stand", "dash", "slash", "throw", "charge", "recall"))})


if __name__ == "__main__":
    a = sys.argv[1:]
    show(a[1:]) if a[0] == "show" else check(*a[1:4], int(a[4]), *map(int, a[5:]))
