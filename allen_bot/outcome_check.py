"""D161, before any training run: which further questions about the next moments could teach a net something it does not know yet?
  python -m allen_bot.outcome_check collect net.pt OPP out.npz [steps]     python -m allen_bot.outcome_check lag|fit SECONDS data.npz ...
"If I slash now, do I kill?" is asked for the very move he took (53 outputs, only that one is graded), so the angle counts too."""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

from allen_bot.foresee import facts
from allen_bot.menu import DASH, KIND, N_MOVES, SLASH, THROW

torch.set_num_threads(1)
RANDOM = float(os.environ.get("RANDOM_MOVES", "0"))
H, SLASH_W, THROW_W = 15, 8, 14  # decisions: half a second; how long a slash or a throw may take to count as the one that killed
BY_MOVE = (("slash now: I kill", SLASH, "kill"), ("throw now: I kill", THROW, "kill"), ("slash now: I die in 1/2 s", SLASH, "die"),
           ("throw now: I die in 1/2 s", THROW, "die"), ("dash now: I die in 1/2 s", DASH, "die"))
STATE = ("his slash kills me in 1/2 s", "his disc kills me in 1/2 s", "the map kills me in 1/2 s", "he has a disc in 1/2 s", "I have a disc in 1/2 s")
KS, KD, DS, DD, DM = range(5)  # events of a decision: I kill by slash, by disc; I die by his slash, a disc, anything else


def collect(net, opp, out, steps=1300, seed=77, N=48):
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(int(seed))
    env, p = _duel(net, opp, N, seed=int(seed))
    ev, tick = np.zeros((N, 5), np.float32), env._tick

    def counted(*a, **k):
        r = tick(*a, **k); s = r[6]
        him, me = s[:, 1], s[:, 0]
        mine = me[:, 0] > 0
        ev[:, KS] += mine & (him[:, 6] > 0); ev[:, KD] += mine & (him[:, 5] > 0)
        ev[:, DS] += me[:, 6] > 0; ev[:, DD] += me[:, 5] > 0; ev[:, DM] += (me[:, 2] > 0) & (me[:, 5] + me[:, 6] == 0)
        return r
    env._tick = counted
    run, fresh, hid = Runner(p, N), np.ones(N, bool), {}
    p.actor_heads[0].register_forward_hook(lambda m, i, o: hid.__setitem__("h", i[0]))
    F, X, L, A, E, C = [], [], [], [], [], []
    with torch.no_grad():
        for _ in range(int(steps)):
            o, v = np.array(env.learner_obs()), np.array(env.privileged_obs())
            P = run.logits(torch.from_numpy(o))
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in P], -1)
            if RANDOM:  # now and then any move that is open, so that moves he never makes get graded too
                i = torch.rand(N) < RANDOM; a[i.numpy(), 0] = torch.multinomial((P[0][i] > -1e6).float(), 1)[:, 0].numpy() if i.any() else 0
            ev[:] = 0
            _, r, _, _, mask = env.step(a)
            F.append(facts(o[None], v[None], r[None], env.died[:, 0][None], mask[None], fresh[None])[0])
            C.append(env.obs[:, [1, 0], 6].astype(np.float32))  # he / I hold a disc
            X.append(np.concatenate([o[:, :150], o[:, 326:400], o[:, 2522:]], -1).astype(np.float16)); L.append(hid["h"].numpy().astype(np.float16))
            A.append(a[:, 0].astype(np.int16)); E.append(ev.copy())
            fresh = env.ended.copy(); run.reset(fresh); env.pop_infos()
    f, e, c = np.stack(F), np.stack(E), np.stack(C)
    np.savez(out, f=f, x=np.stack(X), h=np.stack(L), a=np.stack(A), e=e, c=c)
    print(opp[-24:], f.shape[:2], "rounds", int(f[..., 11].sum()), "events", dict(zip(("slash kills", "disc kills", "by slash", "by disc", "by map"), e.sum((0, 1)).astype(int).tolist())),
          "I die, two ways", int(e[..., 2:].sum()), int(f[..., 8].sum()), "I kill, two ways", int(e[..., :2].sum()), int(f[..., 9].sum()), flush=True)


def answers(d):
    """-> by move (T, B, 5) yes, ok; state (T, B, 5) yes, ok. ok = this row is a fair question."""
    f, a, e, c = d["f"], d["a"], d["e"], d["c"]
    R, B = a.shape; T = R - max(H, THROW_W) - 1
    live, rnd, kind = (f[..., 10] > .5) & (f[..., 12] > .5), np.cumsum(f[..., 11] > .5, 0), KIND[a]
    within = lambda ev, w: np.maximum.reduce([(ev[j:j + T] > 0) & (rnd[j:j + T] == rnd[:T]) for j in range(w)])
    die = within(e[..., 2:].sum(-1), H)

    def kills(k, ev, w):  # until he makes the same kind of move again
        yes, going = np.zeros((T, B), bool), np.ones((T, B), bool)
        for j in range(w):
            same = rnd[j:j + T] == rnd[:T]
            if j: going &= ~(kind[j:j + T] == k) | ~same
            yes |= going & same & (ev[j:j + T] > 0)
        return yes
    kill = {SLASH: kills(SLASH, e[..., KS], SLASH_W), THROW: kills(THROW, e[..., KD], THROW_W)}
    y = np.stack([kill[k] if what == "kill" else die for _, k, what in BY_MOVE], -1)
    ok = np.stack([live[:T] & (kind[:T] == k) for _, k, _ in BY_MOVE], -1)
    end = live[H:H + T] & (rnd[H:H + T] == rnd[:T])
    s = np.stack([within(e[..., DS], H), within(e[..., DD], H), within(e[..., DM], H), c[H:H + T, :, 0] > .5, c[H:H + T, :, 1] > .5], -1)
    so = np.stack([live[:T]] * 3 + [live[:T] & end] * 2, -1)
    return y, ok, s, so


def lag(files):
    for name, k, col in (("slash", SLASH, KS), ("throw", THROW, KD)):
        G = []
        for p in files:
            d = np.load(p); kind, rnd = KIND[d["a"]], np.cumsum(d["f"][..., 11] > .5, 0)
            for t, b in zip(*np.nonzero(d["e"][..., col] > 0)):
                q = [j for j in range(0, min(t + 1, 90)) if rnd[t - j, b] == rnd[t, b] and kind[t - j, b] == k]
                G.append(q[0] if q else 99)
        G = np.array(G); print(name, "kills", len(G), "decisions since the last one:", {w: round(float((G < w).mean()), 3) for w in (1, 2, 4, 8, 12, 15, 20, 30, 45, 90)}, flush=True)


def auc(p, y):
    r = np.empty(len(p)); r[np.argsort(p, kind="stable")] = np.arange(len(p)); n = y.sum()
    return (r[y].mean() - (n - 1) / 2) / max(len(y) - n, 1) if 0 < n < len(y) else np.nan


def fit(seconds, files):
    import time
    torch.manual_seed(0); rng = np.random.default_rng(0)
    D = [np.load(p) for p in files]; Q = [answers(d) for d in D]; T = Q[0][0].shape[0]; B = D[0]["a"].shape[1]
    te = np.zeros((T, B), bool); te[:, B * 3 // 4:] = True
    cat = lambda g: np.concatenate([g(i).reshape(T * B, -1) for i in range(len(D))])
    h, x, a = cat(lambda i: D[i]["h"][:T]).astype(np.float32), cat(lambda i: D[i]["x"][:T]), cat(lambda i: D[i]["a"][:T])[:, 0].astype(np.int64)
    y, ok, s, so = (cat(lambda i: Q[i][j]) for j in range(4)); te = np.tile(te.reshape(-1), len(D)); who = np.repeat(np.arange(len(D)), T * B)
    y, ok = np.concatenate([y, s], 1), np.concatenate([ok, so], 1); names = [n for n, _, _ in BY_MOVE] + list(STATE); nb = len(BY_MOVE)
    full = np.concatenate([x.astype(np.float32), h], 1); del x
    out, res = 2 * N_MOVES + len(STATE), {}
    col = lambda q, i: torch.from_numpy(a[i] + (N_MOVES if BY_MOVE[q][2] == "die" else 0)) if q < nb else torch.full((len(i),), 2 * N_MOVES + q - nb)
    TR, TE = [np.nonzero(ok[:, q] & ~te)[0] for q in range(len(names))], [np.nonzero(ok[:, q] & te)[0] for q in range(len(names))]
    TE = [i if len(i) < 40000 else rng.choice(i, 40000, False) for i in TE]
    for kind, X in (("brain", h), ("sees", full)):
        mu, sd = X[::37].mean(0), X[::37].std(0) + .05; Z = lambda i: torch.from_numpy(((X[i] - mu) / sd).clip(-8, 8))
        net = nn.Linear(X.shape[1], out) if kind == "brain" else nn.Sequential(nn.Linear(X.shape[1], 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, out))
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.01); best = [(9., None)] * len(names); t0 = time.time(); n = 0
        while time.time() - t0 < seconds:
            I = [rng.choice(i, min(256, len(i))) for i in TR]; pred = net.train()(Z(np.concatenate(I))); k = 0; l = 0.
            for q, i in enumerate(I):
                l = l + nn.functional.binary_cross_entropy_with_logits(pred[k:k + len(i)].gather(1, col(q, i)[:, None])[:, 0], torch.from_numpy(y[i, q].astype(np.float32))); k += len(i)
            opt.zero_grad(); l.backward(); opt.step(); n += 1
            if n % 150 == 0:
                net.eval()
                with torch.no_grad():
                    for q, i in enumerate(TE):  # each question keeps its own best moment
                        z = net(Z(i)).gather(1, col(q, i)[:, None])[:, 0]; v = float(nn.functional.binary_cross_entropy_with_logits(z, torch.from_numpy(y[i, q].astype(np.float32))))
                        if v < best[q][0]: best[q] = (v, auc(z.numpy(), y[i, q]))
        res[kind] = best
    print(f"{'question':28} {'asked':>6} {'yes':>5} | loss: how often  brain  sees | ranks right: brain sees")
    for q, i in enumerate(TE):
        r = np.array([y[j, q].mean() if len(j := TR[q][who[TR[q]] == w]) else .5 for w in range(len(D))]).clip(1e-3, 1 - 1e-3)[who[i]]
        base = -np.where(y[i, q], np.log(r), np.log(1 - r)).mean(); b, v = res["brain"][q], res["sees"][q]
        print(f"{names[q]:28} {len(i):6} {y[i, q].mean():5.3f} |          {base:.3f}  {b[0]:.3f}  {v[0]:.3f} |               {b[1]:.2f}  {v[1]:.2f}", flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    collect(*sys.argv[2:7]) if c == "collect" else lag(sys.argv[2:]) if c == "lag" else fit(float(sys.argv[2]), sys.argv[3:])
