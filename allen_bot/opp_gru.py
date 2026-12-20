"""Phase 2: recurrent opponent model for the selector (duels).

A GRU reads the opponent's behaviour stream (selector.BehaviourStream windows, 0.5 s each) across the rounds of a
match and predicts, for each expert, P(that expert wins the round). It never sees round outcomes: it only says
"against an opponent that behaves like this, expert e tends to win"; the bandit keeps the direct evidence.

Sequence per match: for every round, a separator step (flag = 1, no expert) whose output is the pre-round
prediction used for the choice, then that round's windows with the played expert one-hot. Every output is
supervised with the round's outcome for the expert actually played (masked multi-head BCE; win 1, draw 0.5).

Train:  python -m allen_bot.opp_gru train OUT.npz DATA1.npz [...]   (sel_eval out files recorded with record=True)
Eval:   python -m allen_bot.opp_gru eval MODEL.npz DATA.npz [...]   (pre-round log-loss / pick quality)
"""
from __future__ import annotations

import json
import sys

import numpy as np

from allen_bot.selector import BW_DIM, EXPERTS

IN_DIM = BW_DIM + len(EXPERTS) + 1


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class OppGRU:
    """numpy GRU cell (PyTorch gate layout r, z, n) + linear head -> P(win) per expert."""

    def __init__(self, path):
        with np.load(path) as w:
            self.w = {k: w[k].astype(np.float32) for k in w.files}
        self.H = self.w["w_hh"].shape[1]
        self.reset()

    def reset(self):
        self.h = np.zeros(self.H, np.float32)

    def step(self, x: np.ndarray) -> None:
        w = self.w
        x = (np.asarray(x, np.float32) - w["mu"]) / w["sd"]
        gi = w["w_ih"] @ x + w["b_ih"]
        gh = w["w_hh"] @ self.h + w["b_hh"]
        H = self.H
        r = _sig(gi[:H] + gh[:H])
        z = _sig(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        self.h = ((1 - z) * n + z * self.h).astype(np.float32)

    def probs(self) -> np.ndarray:
        return _sig(self.w["head_w"] @ self.h + self.w["head_b"])

    @staticmethod
    def window_input(win, expert_idx: int | None):
        x = np.zeros(IN_DIM, np.float32)
        x[:BW_DIM] = win
        if expert_idx is not None:
            x[BW_DIM + expert_idx] = 1.0
        return x

    @staticmethod
    def sep_input():
        x = np.zeros(IN_DIM, np.float32)
        x[-1] = 1.0
        return x


def load_matches(files):
    """-> list of matches; a match = list of rounds (expert index, windows [T, BW_DIM], target)."""
    out = []
    for f in files:
        z = np.load(f)
        for m in json.loads(str(z["rounds"])):
            rr = []
            for x in m:
                if x.get("bw") is None or x.get("choice") not in EXPERTS:
                    rr = None
                    break
                tgt = 0.5 if x["draw"] else float(x["win"])
                rr.append((EXPERTS.index(x["choice"]), np.asarray(x["bw"], np.float32).reshape(-1, BW_DIM), tgt))
            if rr:
                out.append(rr)
    return out


def to_seq(match):
    X, E, Y, S = [], [], [], []  # inputs, expert idx, target, is-separator
    for e, W, y in match:
        X.append(OppGRU.sep_input()); E.append(e); Y.append(y); S.append(1)
        for w in W:
            X.append(OppGRU.window_input(w, e)); E.append(e); Y.append(y); S.append(0)
    return np.stack(X), np.array(E), np.array(Y, np.float32), np.array(S)


def train(out, files, hid=32, epochs=40, seed=0, sep_weight=4.0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    M = load_matches(files)
    seqs = [to_seq(m) for m in M]
    allx = np.concatenate([s[0] for s in seqs])
    mu, sd = allx.mean(0), allx.std(0) + 1e-3
    mu[BW_DIM:], sd[BW_DIM:] = 0.0, 1.0  # keep one-hots / flag raw
    print(f"matches {len(M)} rounds {sum(len(m) for m in M)} steps {len(allx)}", flush=True)
    gru = nn.GRU(IN_DIM, hid, batch_first=True)
    head = nn.Linear(hid, len(EXPERTS))
    opt = torch.optim.Adam(list(gru.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-5)
    T = max(len(s[0]) for s in seqs)

    def batch(idx):
        B = len(idx)
        X = np.zeros((B, T, IN_DIM), np.float32)
        E = np.zeros((B, T), np.int64)
        Y = np.zeros((B, T), np.float32)
        Wt = np.zeros((B, T), np.float32)
        for b, i in enumerate(idx):
            x, e, y, s = seqs[i]
            n = len(x)
            X[b, :n] = (x - mu) / sd
            E[b, :n], Y[b, :n] = e, y
            Wt[b, :n] = np.where(s == 1, sep_weight, 1.0)
        return [torch.tensor(a) for a in (X, E, Y, Wt)]

    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        perm = rng.permutation(len(seqs))
        tot = 0.0
        for i in range(0, len(perm), 32):
            X, E, Y, Wt = batch(perm[i:i + 32])
            h, _ = gru(X)
            lg = head(h).gather(-1, E.unsqueeze(-1)).squeeze(-1)
            loss = (nn.functional.binary_cross_entropy_with_logits(lg, Y, reduction="none") * Wt).sum() / Wt.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"epoch {ep} loss {tot / max(1, len(perm) // 32):.4f}", flush=True)
    W = {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
         "w_ih": gru.weight_ih_l0.detach().numpy(), "w_hh": gru.weight_hh_l0.detach().numpy(),
         "b_ih": gru.bias_ih_l0.detach().numpy(), "b_hh": gru.bias_hh_l0.detach().numpy(),
         "head_w": head.weight.detach().numpy(), "head_b": head.bias.detach().numpy()}
    np.savez(out, **W)
    print("saved", out)


def evaluate(model, files):
    """Pre-round predictions on held-out matches: log-loss of the played expert, by round index."""
    g = OppGRU(model)
    M = load_matches(files)
    ll = {}
    for m in M:
        g.reset()
        for j, (e, W, y) in enumerate(m):
            g.step(OppGRU.sep_input())
            p = float(np.clip(g.probs()[e], 1e-4, 1 - 1e-4))
            ll.setdefault(min(j, 3), []).append(-(y * np.log(p) + (1 - y) * np.log(1 - p)))
            for w in W:
                g.step(OppGRU.window_input(w, e))
    for j in sorted(ll):
        print(f"round {j + 1}{'+' if j == 3 else ''}: n {len(ll[j])} pre-round logloss {np.mean(ll[j]):.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3:])
    else:
        evaluate(sys.argv[2], sys.argv[3:])
