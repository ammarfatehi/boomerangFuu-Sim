"""allen-bot tournament agent: pure-numpy forward of the trained LSTM policy (no torch at play time).

Contract (training/README.md on main): class with act(obs: (179,) float32) -> (5,) float32 and reset().
Export weights once:  python -m allen_bot.submission export runs/v1/best.pt allen_bot/weights.npz
Validate:             python scripts/validate_agent.py --agent allen_bot/submission.py:AllenBot --with-env
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

# Tiny matrices: BLAS threading only adds overhead/contention. Must be set before numpy loads BLAS.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

N_DIRS = 16
DIRS = np.concatenate([np.stack([np.cos(np.arange(N_DIRS) * 2 * np.pi / N_DIRS),
                                 np.sin(np.arange(N_DIRS) * 2 * np.pi / N_DIRS)], 1), np.zeros((1, 2))]).astype(np.float32)
NVEC = (17, 2, 2, 2)
DEFAULT_WEIGHTS = Path(__file__).with_name("weights.npz")


def _gelu_exact(x):
    return 0.5 * x * (1.0 + _erf(x * 0.7071067811865476))  # python float: np.sqrt(2.0) is a float64 scalar and upcasts (NumPy 2)


def _erf(x):
    # Abramowitz-Stegun 7.1.26, max abs error 1.5e-7: matches torch's exact GELU closely enough
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


class AllenBot:
    def __init__(self, weights_path: str | Path = DEFAULT_WEIGHTS, frame_skip: int = 2, greedy: bool = False, seed: int = 0):
        w = np.load(weights_path)
        raw = {k: w[k].astype(np.float32) for k in w.files}
        # pre-transpose every Linear to a contiguous (in, out) matrix once, instead of a strided .T view per call
        self.w = {}
        for k, v in raw.items():
            self.w[k] = np.ascontiguousarray(v.T) if k.endswith(".weight") and v.ndim == 2 else v
        # fuse the LSTM's two matmuls: [x, h] @ [W_ih; W_hh]^T + (b_ih + b_hh)
        self.W_lstm = np.ascontiguousarray(np.concatenate([raw["lstm.weight_ih_l0"], raw["lstm.weight_hh_l0"]], 1).T)
        self.b_lstm = raw["lstm.bias_ih_l0"] + raw["lstm.bias_hh_l0"]
        self.H = raw["lstm.weight_hh_l0"].shape[1]
        self.frame_skip = int(frame_skip)
        self.greedy = greedy
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        # re-seed per episode: stochastic play within a round, but bit-identical replays (validator determinism check)
        self.rng = np.random.default_rng(self.seed)
        self.h = np.zeros(self.H, np.float32)
        self.c = np.zeros(self.H, np.float32)
        self.tick = 0
        self.last = np.zeros(5, np.float32)

    # --- layers
    def _lin(self, name, x):
        return x @ self.w[name + ".weight"] + self.w[name + ".bias"]

    def _entity(self, prefix, x, exists):
        h = _gelu_exact(self._lin(prefix + ".net.0", x))
        h = _gelu_exact(self._lin(prefix + ".net.2", h)) * exists[:, None]
        cnt = max(exists.sum(), 1.0)
        mean = h.sum(0) / cnt
        mx = np.where(exists[:, None] > 0, h, -1e4).max(0) if exists.any() else np.zeros(h.shape[1], np.float32)
        return np.concatenate([mean, mx]), h

    def _encode(self, obs):
        opp = obs[15:50].reshape(5, 7)
        disc = obs[50:134].reshape(12, 7)
        opp_e = (opp[:, 4] > 0.5).astype(np.float32)
        disc_e = (np.abs(disc[:, 0:4]).sum(1) > 0).astype(np.float32)
        opp_pool, opp_h = self._entity("policy.opp_enc", opp, opp_e)
        disc_pool, disc_h = self._entity("policy.disc_enc", disc, disc_e)
        me = _gelu_exact(self._lin("policy.self_enc.0", np.concatenate([obs[0:15], obs[146:179]])))
        x = np.concatenate([me, opp_pool, disc_pool, opp_h[:2].reshape(-1), disc_h[:3].reshape(-1)])
        x = _gelu_exact(self._lin("policy.trunk.0", x))
        return _gelu_exact(self._lin("policy.trunk.2", x)).astype(np.float32, copy=False)

    def _lstm(self, x):
        g = np.concatenate([x, self.h]) @ self.W_lstm + self.b_lstm
        i, f, gg, o = np.split(g, 4)
        sig = lambda z: 0.5 * (1.0 + np.tanh(0.5 * z))  # == logistic, but no exp overflow
        self.c = sig(f) * self.c + sig(i) * np.tanh(gg)
        self.h = sig(o) * np.tanh(self.c)
        return self.h

    def logits(self, obs):
        hid = self._lstm(self._encode(obs))
        return [self._lin(f"policy.actor.{k}", hid) for k in range(len(NVEC))]

    def _decide(self, obs):
        out = []
        for logits, n in zip(self.logits(obs), NVEC):
            if self.greedy:
                out.append(int(np.argmax(logits)))
            else:
                p = np.exp(logits - logits.max())
                cdf = np.cumsum(p)
                # inverse-CDF sample: ~50x faster than rng.choice(p=...) for tiny distributions
                out.append(min(int(np.searchsorted(cdf, self.rng.random() * cdf[-1], side="right")), n - 1))
        a = np.zeros(5, np.float32)
        a[0:2] = DIRS[out[0]]
        a[2:5] = out[1:4]
        return a

    def act(self, obs: np.ndarray) -> np.ndarray:
        obs = np.nan_to_num(np.asarray(obs, np.float32).reshape(-1), nan=0.0, posinf=2.0, neginf=-2.0)
        if self.tick % self.frame_skip == 0:
            self.last = self._decide(obs)
        self.tick += 1
        return self.last.copy()


def export(ckpt: str, out: str) -> None:
    import torch
    sd = torch.load(ckpt, map_location="cpu")
    np.savez(out, **{k: v.numpy() for k, v in sd.items() if not k.startswith("cell.")})
    print(f"wrote {out} ({len(sd)} tensors)")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3])
