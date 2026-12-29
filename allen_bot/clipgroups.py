"""Allen: "let's try using the autoencoder method. See if it actually does work to create these groups."   Recording: the last 1.5 s before every kill of the frozen net, 60 ticks a second.
  python -m allen_bot.clipgroups PROCS FROZEN.pt OUT.npz STEPS NAME=NET.pt ...        (sorting them: clipnet.py)
clips also carry the cause of death as the game counts it (CAUSE) and how near water or another hazard each player is (`_edge`).
CH per player: x, y, dash, slash, stun, charge, armed; per player's flying disc: there, x, y, comes back. Places in the arena's own units."""
import os
import sys

import numpy as np

N, TICKS = 32, 90
CH = [f"{w}_{k}" for w in ("me", "he") for k in ("x", "y", "dash", "slash", "stun", "charge", "armed")] + [f"{w}disc_{k}" for w in ("me", "he") for k in ("fly", "x", "y", "back")] + ["me_edge", "he_edge"]
HAZARD, SUDDEN, BOOM, SLASH, BLAST = 3, 4, 5, 6, 7  # columns of get_tick_stats: deaths by cause
CAUSE = {"hazard": HAZARD, "sudden death": SUDDEN, "boomerang": BOOM, "slash": SLASH, "explosion": BLAST}


def frame(obs, wh):
    from allen_bot.aimbot import N_DISC, V2_DISC_OFF, V2_DISC_W, V2_RAY_OFF
    n = len(obs); out = np.zeros((n, len(CH)), np.float32); i = np.arange(n)
    for s in (0, 1):
        o = obs[:, s]; p = o[:, :2] * wh * .5; out[:, 7 * s:7 * s + 2] = p; out[:, 7 * s + 2:7 * s + 7] = o[:, [9, 10, 11, 7, 6]] > .5
        D = o[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(n, N_DISC, V2_DISC_W); fly = (D[..., 6] > .5) & (D[..., 7] > .5) & (D[..., 10] < .5) & (np.hypot(D[..., 2], D[..., 3]) > 0); k = fly.argmax(1); g = fly.any(1); out[:, 22 + s] = o[:, V2_RAY_OFF + 1:V2_RAY_OFF + 32:2].min(1) * np.hypot(*wh.T)
        q = p + D[i, k, :2] * wh; out[:, 14 + 4 * s:18 + 4 * s] = np.where(g[:, None], np.stack([g, q[:, 0], q[:, 1], D[i, k, 9] > .5], 1), 0)
    return out


def play(job):
    name, net, frozen, seed, steps = job
    import torch
    from allen_bot.fastnet import attach_all
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, "past:" + frozen, N, seed); attach_all(env, p); run = Runner(p, N); buf = np.zeros((N, TICKS, len(CH)), np.float32); age = np.zeros(N, int); clips, arena, cause, rounds, wins = [], [], [], [0], [0]

    def each_tick(stats, obs2, alive2, alive_now, live, wh, fin):
        a = env.get_arena_indices()
        for e in np.flatnonzero((stats[:, 0, 0] > 0) & live & (age >= TICKS)): clips.append(buf[e].copy()); arena.append(int(a[e])); cause.append(next((c for c, j in CAUSE.items() if stats[e, 1, j] > 0), "?"))
        buf[:, :-1] = buf[:, 1:]; buf[:, -1] = frame(obs2, env.arena_wh[a]); age[:] = np.where(fin, 0, age + live)
        return np.zeros((N, env.L), np.float32)
    env.bias = {"time": 0.0}; env._bias_pay = each_tick
    with torch.no_grad():
        for _ in range(steps):
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(env.learner_obs())))], -1); env.step(a); run.reset(env.ended)
            for x in env.pop_infos(): rounds[0] += 1; wins[0] += x["win"]
    return name, np.array(clips, np.float32).reshape(-1, TICKS, len(CH)), np.array(arena, int), rounds[0], wins[0], np.array(cause, "U16")


if __name__ == "__main__":
    from multiprocessing import get_context
    procs, frozen, out, steps = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]); nets = [x.split("=") for x in sys.argv[5:]]
    with get_context("spawn").Pool(procs) as P: R = P.map(play, [(n, f, frozen, s, steps) for n, f in nets for s in map(int, os.environ.get("SEEDS", "51 52 53 54").split())], chunksize=1)
    np.savez_compressed(out, name=np.concatenate([[r[0]] * len(r[1]) for r in R]), X=np.concatenate([r[1] for r in R]), arena=np.concatenate([r[2] for r in R]), ch=np.array(CH), cause=np.concatenate([r[5] for r in R]))
    for n, _ in nets: r = [x for x in R if x[0] == n]; t = sum(x[3] for x in r); print(f"{n:7s} {t:5d} rounds, wins {100 * sum(x[4] for x in r) / max(t, 1):3.0f}%, {sum(len(x[1]) for x in r):5d} clips")
