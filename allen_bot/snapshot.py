"""Frozen past-policy opponents (self-play pool) for AllenVecEnv (D36).

Snapshot seats run the same feature pipeline as the learner: the pool owns a FeatureExtractor over every
opponent seat (N * (6 - L) rows), refreshed once per decision while any seat is snapshot-driven. A seat's
history is reset when its match is redrawn. Snapshots are sampled with a recency bias; the oldest is kept
as an anchor against forgetting. Actions are greedy.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from allen_bot.env import decode_actions
from allen_bot.features import FeatureExtractor


class SnapshotPool:
    def __init__(self, policy_template, device, max_size: int = 8, recency: float = 2.0, seed: int = 0):
        self.template = policy_template
        self.device = device
        self.max_size = max_size
        self.recency = recency
        self.nets: list[torch.nn.Module] = []
        self.rng = np.random.default_rng(seed)
        self.fe: FeatureExtractor | None = None
        self._pending: set[int] = set()
        self.fixed_weights: list[float] | None = None  # PFSP: per-net sampling weights (league)

    def __len__(self):
        return len(self.nets)

    def add(self, state_dict) -> None:
        net = copy.deepcopy(self.template)
        net.load_state_dict(state_dict)
        self.add_net(net)

    def add_net(self, net) -> None:
        """D50: add an already-built net (pool members may differ in width/depth from the learner)."""
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.nets.append(net)
        if len(self.nets) > self.max_size:
            self.nets.pop(1)  # keep the oldest as an anchor, drop the 2nd oldest

    def sample_index(self) -> int:
        n = len(self.nets)
        if self.fixed_weights is not None and len(self.fixed_weights) == n:
            w = np.asarray(self.fixed_weights, dtype=np.float64) + 1e-6
            return int(self.rng.choice(n, p=w / w.sum()))
        w = np.arange(1, n + 1, dtype=np.float64) ** self.recency
        return int(self.rng.choice(n, p=w / w.sum()))

    def ensure_state(self, N: int) -> None:  # kept for the env's call sites
        pass

    def reset_env(self, e: int) -> None:
        self._pending.add(int(e))

    @torch.no_grad()
    def act_env(self, env) -> np.ndarray:
        """Greedy (N, 6, 5) sim actions for every snapshot-driven seat of `env` (other rows are zeros)."""
        N, L = env.N, env.L
        K = 6 - L
        if self.fe is None or self.fe.M != N * K:
            self.fe = FeatureExtractor(num_agents=N * K, frame_skip=env.frame_skip,
                                       oob=bool(env.fe is not None and env.fe.oob))
            self._pending = set(range(N))
        reset = np.zeros((N, K), dtype=bool)
        for e in self._pending:
            reset[e] = True
        self._pending.clear()
        snap = env.is_snap[:, L:]
        ai = np.repeat(env.get_arena_indices(), K, axis=0)
        raw = env.obs[:, L:].reshape(-1, env.raw_obs_dim)
        feat = self.fe.transform(
            raw,
            env.arena_wh[ai],
            alive_mask=snap.reshape(-1),
            reset_mask=reset.reshape(-1),
            arena_walls=env.arena_walls,
            arena_indices=ai,
            arena_centers=env.arena_centers[ai],
            oob_side=env.oob_side[:, L:].reshape(N * K, -1),
        )
        if getattr(env, "mapgrid", None) is not None:  # D51
            feat = np.concatenate([feat, env.grid_for(L, 6, snap.reshape(-1))], -1)
        if getattr(env, "zonenav", None) is not None and getattr(env, "path_feats", False):  # D58
            feat = np.concatenate([feat, env.path_for(L, 6, snap.reshape(-1))[0]], -1)
        out = np.zeros((N, 6, 5), np.float32)
        sub = np.zeros((N * K, 5), np.float32)
        rows = np.nonzero(snap.reshape(-1))[0]
        idx = env.snap_idx[:, L:].reshape(-1)[rows]
        for k in np.unique(idx):
            r = rows[idx == k]
            logits = self.nets[k].actor_logits(torch.as_tensor(feat[r], device=self.device))
            a = torch.stack([lg.argmax(-1) for lg in logits], -1).cpu().numpy()
            sub[r] = decode_actions(a)
        out[:, L:] = sub.reshape(N, K, 5)
        return out
