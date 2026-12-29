"""Did it learn the trick? Fresh, normal rounds (no random starts) against the frozen net, the same measure for every bot: throws before a clash by the game's own count, and the kills by setups.py.
  python -m allen_bot.clipscore PROCS FROZEN.pt STEPS SEEDS NAME=NET.pt ..."""
import sys

import numpy as np

from allen_bot.clipgroups import CAUSE, CH, TICKS, frame

N, T = 32, ("throw", "clash", "throw_clash")


def play(job):
    name, net, frozen, seed, steps = job
    import torch
    from allen_bot.env import game_log
    from allen_bot.fastnet import attach_all
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    from allen_bot.situations import Situations
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, "past:" + frozen, N, seed); attach_all(env, p); run = Runner(p, N); buf = np.zeros((N, TICKS, len(CH)), np.float32); age = np.zeros(N, int); clips, cause, n = [], [], np.zeros(6)  # rounds, wins, kills, then T
    S = Situations(N, env.arena_wh, env.arena_centers, env.arena_walls); S.t0 = env.combat_delay_s

    def each_tick(stats, obs2, alive2, alive_now, live, wh, fin):
        a = env.get_arena_indices(); k = (stats[:, 0, 0] > 0) & live; n[2] += k.sum(); x = S.terms(obs2, a, list(T), k, stats[:, 0, 8] > 0, log=game_log(stats, env.vec.get_tick_extra())); ok = alive_now[:, 0] & live & ~fin
        for j, t in enumerate(T): n[3 + j] += (np.asarray(x[t]) * ok).sum()
        S.reset(fin)
        for e in np.flatnonzero(k & (age >= TICKS)): clips.append(buf[e].copy()); cause.append(next((c for c, j in CAUSE.items() if stats[e, 1, j] > 0), "?"))
        buf[:, :-1] = buf[:, 1:]; buf[:, -1] = frame(obs2, env.arena_wh[a]); age[:] = np.where(fin, 0, age + live)
        return np.zeros((N, env.L), np.float32)
    env.bias = {"time": 0.0}; env._bias_pay = each_tick
    with torch.no_grad():
        for _ in range(steps):
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(env.learner_obs())))], -1); env.step(a); run.reset(env.ended)
            for x in env.pop_infos(): n[0] += 1; n[1] += x["win"]
    return name, n, np.array(clips, np.float32).reshape(-1, TICKS, len(CH)), np.array(cause, "U16")


if __name__ == "__main__":
    from multiprocessing import get_context

    from allen_bot.setups import name_setups
    a = sys.argv[1:]; nets = [x.split("=") for x in a[4:]]
    with get_context("spawn").Pool(int(a[0])) as P: R = P.map(play, [(n, f, a[1], int(s), int(a[2])) for n, f in nets for s in a[3].split(",")], chunksize=1)
    for name, _ in nets:
        r = [x for x in R if x[0] == name]; n = sum(x[1] for x in r); X = np.concatenate([x[2] for x in r]); c = np.concatenate([x[3] for x in r]); w = n[1] / max(n[0], 1); m = max(len(X), 1)
        L = [(k, v.sum()) for k, v in name_setups(X, c)[0]] if len(X) else []; t = dict(L).get("throw, then clash", 0); q = t / m
        print(f"{name:10s} {n[0]:5.0f} rounds, wins {w:4.0%} +-{(w * (1 - w) / max(n[0], 1)) ** .5:3.0%} | per 100 rounds: throws {100 * n[3] / max(n[0], 1):4.0f}, clashes {100 * n[4] / max(n[0], 1):4.0f}, throws before a clash {100 * n[5] / max(n[0], 1):4.0f} | kills by the trick {t} of {len(X)} = {q:4.0%} +-{(q * (1 - q) / m) ** .5:3.0%} | most: " + ", ".join(f"{k} {v / m:.0%}" for k, v in sorted(L, key=lambda x: -x[1])[:4]), flush=True)
