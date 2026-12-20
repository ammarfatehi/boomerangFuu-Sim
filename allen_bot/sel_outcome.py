"""Train the selector's end-of-round outcome model: P(we died on the last tick | our last two obs).

Usage: python -m allen_bot.sel_outcome OUT.npz DATA1.npz [DATA2.npz ...]   (data from sel_eval.py)
Uses only final ticks with exactly one opponent left (the only case the selector cannot read from the obs) and
no timeout. Reports a leave-one-file-out style check (hold out every file whose name contains HOLD, default
'aimbot,d64') plus the in-sample accuracy, then trains on everything and writes a numpy MLP.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn as nn

from allen_bot.selector import outcome_feats

_SIZES: dict = {}


def arena_size(a: str):
    if a not in _SIZES:
        from bfu_sim.env import BoomerangFuEnv
        env = BoomerangFuEnv(arena_id=a, active_players=2)
        env.reset(seed=0, options={"arena_id": a, "active_players": 2})
        _SIZES[a] = np.asarray(env.get_map_info()["size"], np.float32)
    return _SIZES[a]


def load(files):
    X, Y, G = [], [], []
    for gi, f in enumerate(files):
        z = np.load(f)
        if "arena" not in z.files:
            print("skip (no arena)", f)
            continue
        for p, l, d, t, ar in zip(z["prev"], z["last"], z["died"], z["ticks"], z["arena"]):
            if int(round(float(l[276]))) != 2 or t >= 5395:
                continue
            X.append(outcome_feats(p, l, arena_size(str(ar))))
            Y.append(float(d))
            G.append(gi)
    return np.stack(X), np.array(Y, np.float32), np.array(G)


def fit(X, Y, epochs=300, hid=32, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-3
    # swap augmentation: the opponent's view is the same exchange with blocks swapped and the label flipped
    n = (X.shape[1] - 5) // 2
    Xs = np.concatenate([X[:, n:2 * n], X[:, :n], X[:, 2 * n:]], 1)
    XA = np.concatenate([X, Xs])
    YA = np.concatenate([Y, 1 - Y])
    mu, sd = XA.mean(0), XA.std(0) + 1e-3
    xt = torch.tensor((XA - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(YA)
    net = nn.Sequential(nn.Linear(X.shape[1], hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    for ep in range(epochs):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 512):
            b = perm[i:i + 512]
            loss = nn.functional.binary_cross_entropy_with_logits(net(xt[b]).squeeze(-1), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    W = {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32)}
    lin = [m for m in net if isinstance(m, nn.Linear)]
    for i, m in enumerate(lin):
        W[f"W{i}"] = m.weight.detach().numpy().T.copy()
        W[f"b{i}"] = m.bias.detach().numpy().copy()
    return W


def predict(W, X):
    from allen_bot.selector import OutcomeModel
    om = OutcomeModel.__new__(OutcomeModel)
    om.w, om.ok = W, True
    n = (X.shape[1] - 5) // 2
    out = []
    for x in X:
        z = (x - W["mu"]) / W["sd"]
        zs = np.concatenate([z[n:2 * n], z[:n], z[2 * n:]])
        out.append(0.5 * (om._f(z) + 1 - om._f(zs)))
    return np.array(out)


if __name__ == "__main__":
    out, files = sys.argv[1], sys.argv[2:]
    X, Y, G = load(files)
    print(f"samples {len(Y)}  died-rate {Y.mean():.3f}  feats {X.shape[1]}", flush=True)
    hold = [h for h in os.environ.get("HOLD", "aimbot,d64").split(",") if h]
    te = np.array([any(h in os.path.basename(files[g]) for h in hold) for g in G])
    if te.any() and (~te).any():
        W = fit(X[~te], Y[~te])
        p = predict(W, X[te])
        acc = float(np.mean((p >= 0.5) == (Y[te] > 0.5)))
        conf = np.abs(p - 0.5) > 0.4
        print(f"held-out ({','.join(hold)}): n {te.sum()} acc {acc:.3f}  confident {conf.mean():.2f} "
              f"acc|confident {np.mean((p[conf] >= 0.5) == (Y[te][conf] > 0.5)):.3f} brier {np.mean((p - Y[te]) ** 2):.3f}")
        for g in sorted(set(G[te])):
            m = G[te] == g
            print(f"   {os.path.basename(files[g])}: n {m.sum()} acc {np.mean((p[m] >= 0.5) == (Y[te][m] > 0.5)):.3f}")
    W = fit(X, Y)
    p = predict(W, X)
    print(f"in-sample acc {np.mean((p >= 0.5) == (Y > 0.5)):.3f}", flush=True)
    np.savez(out, **W)
    print("saved", out)
