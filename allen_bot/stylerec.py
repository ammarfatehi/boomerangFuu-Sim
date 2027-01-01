"""D294 (rec.py of D242, now with today's nets): records how bots play, for the file of playstyles that --opp-style reads (style_file.py).
    python -m allen_bot.stylerec PROCS CONTROL.pt DIR SEED NAME=SPEC ...        SPEC as in --pool-ckpts; rival:ammar for a submitted bot (only to tell a finished net about it, never to train)
Every bot plays CONTROL, 48 matches of 30 s, half of them as the game's first player -> DIR/NAME_SEED.npz: 30 looks a second (clipgroups.frame), throws, dashes and slashes of both from the simulator, kills.
The environment must be that of the training (ALLEN_ARENAS and so on): `settings`."""
import os
import sys
import time

import numpy as np

N, STEPS = 48, 900


def settings() -> None:
    os.environ.update(ALLEN_MENU_OPEN="0", ALLEN_BIAS_DIR="1", ALLEN_RUST_BOTS="1", ALLEN_ARENAS="rooms,maze,enclosed,square,temple,pinball", OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")


def play(job) -> str:
    name, spec, ctrl, folder, seed, steps = job
    try:
        return f"{name:12s} {_play(name, spec, ctrl, folder, seed, steps)}"
    except Exception as e:
        return f"{name} FAILED {e!r}"[:400]


def _play(name, spec, ctrl, folder, seed, steps) -> str:
    import torch
    from allen_bot.clipgroups import CAUSE, frame
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    t0 = time.time(); torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(ctrl, spec, N, seed); run = Runner(p, N)
    if not spec.startswith("rival:"):  # as they play in training (--dash-right); the submitted ones as they were handed in
        from allen_bot.dashright import DashRight
        env.dash_right = DashRight(N, 6); [env.dash_right.reset(e) for e in range(N)]
    rnd, nxt, FR, RN, AR, EV, K, W = np.arange(N), [N], [], [], [], [], [], []
    acc, buf, tick = np.zeros((N, 2, 3), np.int16), [], [0]

    def each_tick(stats, obs2, alive2, alive_now, live, wh, fin):
        ar = env.get_arena_indices()
        for s in (0, 1):  # who killed (0 = the control, 1 = the bot), and how: the column of CAUSE, which style_file.py counts by
            for e in np.flatnonzero((stats[:, s, 0] > 0) & live):
                K.append((len(FR), e, rnd[e], s, next((j for j in CAUSE.values() if stats[e, 1 - s, j] > 0), 0)))
        acc[:] += (stats[:, :2, [12, 13, 14]] * live[:, None, None]).astype(np.int16)
        f = frame(obs2, env.arena_wh[ar]).astype(np.float32); buf.append(f)
        if tick[0] % 2 == 1:
            g = f.copy(); fl = [2, 3, 4, 5, 9, 10, 11, 12]; g[:, fl] = np.maximum(buf[0][:, fl], f[:, fl])
            FR.append(g.astype(np.float16)); RN.append(np.where(live, rnd, -1)); AR.append(ar.copy()); EV.append(acc.copy()); acc[:] = 0; buf.clear()
        tick[0] += 1
        for e in np.flatnonzero(fin):
            rnd[e] = nxt[0]; nxt[0] += 1
        return np.zeros((N, env.L), np.float32)
    env.bias = {"time": 0.0}; env._bias_pay = each_tick
    with torch.no_grad():
        for _ in range(steps):
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(env.learner_obs())))], -1)
            env.step(a); run.reset(env.ended)
            W.extend((x["win"], x["ticks"]) for x in env.pop_infos())
    f = f"{folder}/{name}_{seed}"
    np.savez_compressed(f + ".part.npz", fr=np.array(FR), rn=np.array(RN), arena=np.array(AR, np.int8), ev=np.array(EV, np.int8), kills=np.array(K, int).reshape(-1, 5), wins=np.array(W, float), flip=env.seat_flip)
    os.replace(f + ".part.npz", f + ".npz")
    ev, live = np.array(EV).sum((0, 1)), (np.array(RN) >= 0).sum() / 1800
    return f"{len(W)} rounds, wins {1 - np.mean([w[0] for w in W]):.0%}; a minute: throws {ev[1, 0] / live:.0f} dashes {ev[1, 1] / live:.0f} slashes {ev[1, 2] / live:.0f} ({time.time() - t0:.0f} s)"


def main(a: list[str]) -> int:
    from multiprocessing import get_context
    settings(); procs, ctrl, folder, seed = int(a[0]), a[1], a[2], int(a[3]); steps = int(os.environ.get("STEPS", STEPS)); os.makedirs(folder, exist_ok=True)
    jobs = [(*x.split("=", 1), ctrl, folder, seed, steps) for x in a[4:]]
    bad = 0
    with get_context("spawn").Pool(procs, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(play, [j for j in jobs if not os.path.exists(f"{folder}/{j[0]}_{seed}.npz")], chunksize=1):
            bad += "FAILED" in r; print(r, flush=True)
    print(f"RECORDED {len(jobs) - bad} of {len(jobs)}", flush=True)
    return bad > 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
