"""D193: how long must a try hold a recall for the rewinder to see what it is worth?
  BFU_SERIAL=1 python -m allen_bot.recallrate run OUT.npz NET_WITH_CRITIC.pt OPP SEED [PAUSES=4]     python -m allen_bot.recallrate show OUT.npz...
Real moments in which recall is open. Tries: own play, recall held for 4 (as the rewinder does), 15, 30, 45 decisions or until the disc is back or the
button is closed to him. Rated as in the training (one set of dice, 1 s and 2 s ahead, then the critic), then played out to the end with other dice."""
import os
import sys
import time

import numpy as np
import torch

HOLDS, AT, ROUNDS, LONG = (0, 4, 15, 30, 45), (30, 60), 6, 240


def run(out, net, opp, seed, pauses=4, N=128, want=14):
    from allen_bot import rewind as R
    from allen_bot.lstm import Runner
    from allen_bot.menu import RECALL_I
    from allen_bot.policy import AllenPolicy
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    env, p = _duel(net, opp, N, seed); P = env.privileged_obs(); full = AllenPolicy.from_checkpoint(net, obs_dim=env.obs_dim, critic_priv_dim=P.shape[-1]).eval()
    run_, look, res = Runner(p, N), lambda: torch.from_numpy(np.array(env.learner_obs())), []; K = len(HOLDS)
    for pause in range(pauses):
        with torch.no_grad():
            for t in range(900):
                L = run_.logits(look()); ok = (L[0].numpy()[:, RECALL_I] > -1e6) & env.alive[:, 0]
                if t > 60 and ok.sum() >= max(want - t // 90, 3): break
                env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run_.reset(env.ended); env.pop_infos()
        t0 = time.time(); Q, W = R.shared((K, len(AT), N)), R.shared((K, ROUNDS, N))
        def move(k): R.HOLD[RECALL_I] = HOLDS[k]; return np.where(ok & (HOLDS[k] > 0), RECALL_I, -1)
        def rate(k):
            def see(i, earned, over):
                with torch.no_grad(): v = full.get_value(look(), priv=torch.from_numpy(np.array(env.privileged_obs()))).numpy()
                Q[k, i] = earned + np.where(over, 0, v * .998 ** AT[i])
            R.dice(env, 1000 * pause + 7); R.play_on(env, run_, L, move(k), max(AT), .998, AT, see)
        def real(k, r): R.dice(env, 50000 + 1000 * pause + r); w = R.play_on(env, run_, L, move(k), LONG, .998)[2]; W[k, r] = np.where(np.isnan(w), .5, w)
        R.copies([lambda k=k: rate(k) for k in range(K)] + [lambda k=k, r=r: real(k, r) for r in range(ROUNDS) for k in range(K)])
        res.append(dict(Q=np.array(Q).transpose(2, 0, 1)[ok], W=np.array(W).transpose(2, 0, 1)[ok], p=torch.softmax(L[0], -1).numpy()[ok, RECALL_I]))
        np.savez(out, **{k: np.concatenate([r[k] for r in res]) for k in res[0]}); print(f"{opp[-20:]} pause {pause}: {ok.sum()} moments after {t} decisions, {time.time() - t0:.0f} s", flush=True)
        with torch.no_grad():  # on to other rounds
            for _ in range(90): env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run_.reset(env.ended); env.pop_infos(); L = run_.logits(look())


def show(files):
    D = [np.load(f) for f in files]; ci = lambda v: 1.96 * np.std(v, ddof=1) / len(v) ** .5 if len(v) > 1 else float("nan")
    for name, S in [(os.path.basename(f), [d]) for f, d in zip(files, D)] + [("ALL", D)]:
        Q, W = (np.concatenate([d[k] for d in S]) for k in "QW"); w = W.mean(2); print(f"{name}: {len(w)} moments, own play wins {w[:, 0].mean():.3f}")
        for k in range(1, len(HOLDS)):
            g = w[:, k] - w[:, 0]; s = f"  hold {HOLDS[k] / 30:.2f} s: wins {g.mean():+.3f} +- {ci(g):.3f}"
            for i, h in enumerate(AT):
                q = Q[:, k, i] - Q[:, 0, i]; b = q > .1; s += f" | rated {h // 30} s ahead: {q.mean():+.3f}, agrees with real wins r {np.corrcoef(q, g)[0, 1]:+.2f}, where rated .1 better ({b.mean():.0%}) {g[b].mean() if b.any() else 0:+.3f} +- {ci(g[b]):.3f}"
            print(s)


if __name__ == "__main__":
    a = sys.argv[1:]; show(a[1:]) if a[0] == "show" else run(*a[1:4], int(a[4]), *map(int, a[5:]))
