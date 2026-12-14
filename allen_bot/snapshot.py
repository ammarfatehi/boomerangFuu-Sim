"""Frozen past-policy opponents (self-play pool) for AllenVecEnv.

Each opponent seat assigned to the pool gets a snapshot index when its match is (re)drawn. Inference is batched per
snapshot; every (env, seat) keeps its own LSTM state, reset at match end. Snapshots are sampled with a recency bias
(newer = stronger, more relevant) but old ones stay to prevent forgetting.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from allen_bot.env import decode_actions
from allen_bot.policy import HIDDEN


class SnapshotPool:
    def __init__(self, policy_template, device, max_size: int = 8, recency: float = 2.0, seed: int = 0):
        self.template = policy_template
        self.device = device
        self.max_size = max_size
        self.recency = recency
        self.nets: list[torch.nn.Module] = []
        self.rng = np.random.default_rng(seed)
        self.h = self.c = None

    def __len__(self):
        return len(self.nets)

    def add(self, state_dict) -> None:
        net = copy.deepcopy(self.template)
        net.load_state_dict(state_dict)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.nets.append(net)
        if len(self.nets) > self.max_size:
            self.nets.pop(1)  # keep the oldest as an anchor, drop the 2nd oldest

    def sample_index(self) -> int:
        n = len(self.nets)
        w = np.arange(1, n + 1, dtype=np.float64) ** self.recency
        return int(self.rng.choice(n, p=w / w.sum()))

    def ensure_state(self, N: int) -> None:
        if self.h is None or self.h.shape[0] != N:
            self.h = torch.zeros(N, 6, HIDDEN, device=self.device)
            self.c = torch.zeros(N, 6, HIDDEN, device=self.device)

    def reset_env(self, e: int) -> None:
        if self.h is not None:
            self.h[e].zero_()
            self.c[e].zero_()

    @torch.no_grad()
    def act(self, obs: np.ndarray, e_idx: np.ndarray, s_idx: np.ndarray, snap_idx: np.ndarray) -> np.ndarray:
        """obs (K, 179) for seats (e_idx, s_idx) driven by snapshots snap_idx -> (K, 5) sim actions (greedy)."""
        out = np.zeros((len(obs), 5), np.float32)
        for k in np.unique(snap_idx):
            m = snap_idx == k
            ei, si = torch.as_tensor(e_idx[m]), torch.as_tensor(s_idx[m])
            st = {"lstm_h": self.h[ei, si], "lstm_c": self.c[ei, si]}
            logits, _ = self.nets[k].forward_eval(torch.as_tensor(obs[m], device=self.device), st)
            self.h[ei, si], self.c[ei, si] = st["lstm_h"], st["lstm_c"]
            a = torch.stack([lg.argmax(-1) for lg in logits], -1).cpu().numpy()
            out[m] = decode_actions(a)
        return out
