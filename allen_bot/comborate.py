"""D196: is Self-play A's combo (slam into the enemy, and pull the disc back while he is stunned) worth it for our bot?
  BFU_SERIAL=1 python -m allen_bot.comborate run OUT.npz NET.pt OPP SEED [PAUSES=4]     python -m allen_bot.comborate show OUT.npz...
Real rounds, stopped at two kinds of moment and played on from there, 6 times each with other dice:
  before  no disc in hand, ours is out, a dash is ready and the enemy is within 5:  own play | dash at him, then own play | dash at him, then recall for up to 1 s | recall for 1 s
  after   our dash has just stunned him and recall is open:                         own play | recall for up to .5 s | recall for up to 1 s"""
import os
import sys
import time

import numpy as np
import torch

ROUNDS, LONG, NEAR = 6, 240, 5.0
WAYS = {"before": ("own play", "dash", "dash + recall", "recall"), "after": ("own play", "recall .5 s", "recall 1 s")}


def plan(kind, way, t, open_, done):
    """-> (n,) forced move or -1. done (n,): decisions of recall so far"""
    from allen_bot.menu import DASH, KIND, RECALL_I, STAND
    ahead, stand = int(np.nonzero(KIND == DASH)[0][0]), int(np.nonzero(KIND == STAND)[0][0]); m = np.full(len(open_), -1)
    if way == "own play": return m
    if "dash" in way and t == 0: m[:] = ahead; return m
    if "recall" not in way: return m
    top = 15 if ".5" in way else 30; r = open_[:, RECALL_I] & (done < top); m[r] = RECALL_I; done += r
    m[~r & (t < 10) & (done == 0) & (way == "dash + recall")] = stand  # until the dash is over
    return m


@torch.no_grad()
def play(env, run, L, kind, way, seed):
    from allen_bot import rewind as R
    R.dice(env, seed); n = env.N; won, over, done, i = np.full(n, np.nan), np.zeros(n, bool), np.zeros(n, int), np.arange(n)
    for t in range(LONG):
        a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1); o = L[0].numpy() > -1e6
        m = plan(kind, way, t, o, done); f = (m >= 0) & ~over; f &= o[i, m]; a[f, 0] = m[f]; env.step(a)
        for x in env.pop_infos():
            if np.isnan(won[x["env"]]): won[x["env"]] = .5 if x["draw"] else float(x["win"])
        over |= env.ended; run.reset(env.ended)
        if over.all(): break
        L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
    return np.where(np.isnan(won), .5, won)


@torch.no_grad()
def run(out, net, opp, seed, pauses=4, N=128):
    from allen_bot import rewind as R
    from allen_bot.aimbot import N_DISC, V2_DISC_OFF, V2_DISC_W
    from allen_bot.lstm import Runner
    from allen_bot.menu import DASH, KIND, RECALL_I
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    env, p = _duel(net, opp, N, seed); go = Runner(p, N); look = lambda: torch.from_numpy(np.array(env.learner_obs())); ahead = int(np.nonzero(KIND == DASH)[0][0]); res = {}
    for pause in range(pauses):
        for kind in WAYS:
            was, since = np.zeros(N, bool), np.full(N, 99); L = go.logits(look())
            for t in range(900):
                o = np.nan_to_num(env.obs[:, 0].copy()); open_ = L[0].numpy() > -1e6; alive = env.alive[:, 0].astype(bool)
                D = o[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(N, N_DISC, V2_DISC_W); away = np.hypot(*(o[:, 14:16] * env.arena_wh[env.get_arena_indices()]).T)
                since = np.where(o[:, 9] > .5, 0, since + 1); stun = o[:, STUN] > .5; near = away < NEAR
                if kind == "before": ok = alive & (o[:, 6] < .5) & open_[:, ahead] & open_[:, RECALL_I] & near & ~stun
                else: ok = alive & stun & (since < 8) & open_[:, RECALL_I]
                if t > 60 and ok.sum() >= max(16 - t // 60, 2): break
                env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); go.reset(env.ended); env.pop_infos(); L = go.logits(look())
            t0 = time.time(); ways = WAYS[kind]; W = R.shared((len(ways), ROUNDS, N))
            def one(k, r): W[k, r] = play(env, go, L, kind, ways[k], 50000 + 1000 * pause + r)
            R.copies([lambda k=k, r=r: one(k, r) for r in range(ROUNDS) for k in range(len(ways))])
            res.setdefault(kind, []).append(np.array(W).transpose(2, 0, 1)[ok]); print(f"{opp[-20:]} {kind} pause {pause}: {ok.sum()} moments after {t} decisions, {time.time() - t0:.0f} s", flush=True)
            np.savez(out, **{k: np.concatenate(v) for k, v in res.items()})


def show(files):
    ci = lambda v: 1.96 * np.std(v, ddof=1) / len(v) ** .5 if len(v) > 1 else float("nan")
    for name, S in [(os.path.basename(f), [np.load(f)]) for f in files] + ([("ALL", [np.load(f) for f in files])] if len(files) > 1 else []):
        for kind, ways in WAYS.items():
            w = np.concatenate([d[kind] for d in S if kind in d]).mean(2); print(f"{name} {kind}: {len(w)} moments, own play wins {w[:, 0].mean():.3f} | " + " | ".join(f"{x} {(w[:, k] - w[:, 0]).mean():+.3f} +- {ci(w[:, k] - w[:, 0]):.3f}" for k, x in enumerate(ways) if k))


STUN = 14 + 12
if __name__ == "__main__":
    a = sys.argv[1:]; show(a[1:]) if a[0] == "show" else run(*a[1:4], int(a[4]), *map(int, a[5:]))
