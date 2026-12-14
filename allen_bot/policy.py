"""allen-bot policy network (private policy branch, obs v2 MLP + 4-frame stack + engineered features).

Supports:
  - Stacked + engineered feature layout from `allen_bot.features` (`obs_dim == TOTAL_FEAT_DIM`, default)
  - Raw obs v2 layout (`obs_dim == 269`) for ablations/tests

No LSTM (D25): 4-frame stack + ID-aligned opponent/disc history + engineered features make the
policy pure feed-forward MLP with shared per-entity encoders (opponents, discs) + masked mean/max
pooling + nearest-slot embeddings -> trunk MLP(256->256).

Actor and critic use separate encoders/trunks so extra critic epochs never perturb actor logits,
and to prepare cleanly for the privileged critic (step 5).
Heads: MultiDiscrete [17, 2, 2, 2] logits + scalar value.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

from allen_bot.env import ACTION_NVEC, OBS_DIM_V2
from allen_bot.features import (
    DISC_FEAT_DIM,
    DISC_SLICE_END,
    DISC_SLICE_START,
    OPP_FEAT_DIM,
    OPP_SLICE_END,
    OPP_SLICE_START,
    SELF_ENV_DIM,
    TOTAL_FEAT_DIM,
)

N_OPP, OPP_RAW_W, OPP_RAW_FEAT_W = 5, 15, 14
N_DISC, DISC_RAW_W, DISC_RAW_FEAT_W = 12, 12, 10
SELF_RAW_W = 13
ENV_RAW_W = 36
EMB = 64
HIDDEN = 256
NEAR_OPP, NEAR_DISC = 2, 3


def layer(i: int, o: int, std: float = 2.0 ** 0.5) -> nn.Linear:
    lin = nn.Linear(i, o)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.zeros_(lin.bias)
    return lin


class EntityEncoder(nn.Module):
    def __init__(self, in_dim: int, emb: int = EMB):
        super().__init__()
        self.net = nn.Sequential(layer(in_dim, emb), nn.GELU(), layer(emb, emb), nn.GELU())

    def forward(self, x: torch.Tensor, exists: torch.Tensor):
        """x (B, K, in), exists (B, K) bool -> pooled (B, 2*emb), per-slot (B, K, emb)."""
        h = self.net(x) * exists.unsqueeze(-1)
        cnt = exists.sum(1, keepdim=True).clamp(min=1)
        mean = h.sum(1) / cnt
        mx = h.masked_fill(~exists.unsqueeze(-1), -1e4).max(1).values
        mx = torch.where(exists.any(1, keepdim=True), mx, torch.zeros_like(mx))
        return torch.cat([mean, mx], -1), h


class ObsV2Encoder(nn.Module):
    """Entity-MLP encoder supporting both stacked engineered features (default) and raw obs v2 (269)."""

    def __init__(self, hidden: int = HIDDEN, emb: int = EMB, obs_dim: int = TOTAL_FEAT_DIM):
        super().__init__()
        self.obs_dim = obs_dim
        self.is_raw_v2 = obs_dim == OBS_DIM_V2
        if self.is_raw_v2:
            self_in = SELF_RAW_W + ENV_RAW_W
            opp_in = OPP_RAW_FEAT_W
            disc_in = DISC_RAW_FEAT_W
        else:
            if obs_dim != TOTAL_FEAT_DIM:
                raise ValueError(f"Unsupported obs_dim={obs_dim}; expected {TOTAL_FEAT_DIM} or {OBS_DIM_V2}")
            self_in = SELF_ENV_DIM
            opp_in = OPP_FEAT_DIM
            disc_in = DISC_FEAT_DIM

        self.opp_enc = EntityEncoder(opp_in, emb)
        self.disc_enc = EntityEncoder(disc_in, emb)
        self.self_enc = nn.Sequential(layer(self_in, 128), nn.GELU())
        trunk_in = 128 + 2 * emb * 2 + emb * (NEAR_OPP + NEAR_DISC)
        self.trunk = nn.Sequential(layer(trunk_in, hidden), nn.GELU(), layer(hidden, hidden), nn.GELU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = obs.float()
        B = obs.shape[0]
        if self.is_raw_v2:
            me_env = torch.cat([obs[:, 0:13], obs[:, 233:268], obs[:, 268:269] * (1.0 / 6.0)], dim=-1)
            opp_raw = obs[:, 14:89].reshape(B, N_OPP, OPP_RAW_W)
            opp_exists = opp_raw[:, :, 4] > 0.5
            opp = opp_raw[:, :, 0:14]

            disc_raw = obs[:, 89:233].reshape(B, N_DISC, DISC_RAW_W)
            disc_exists = disc_raw[:, :, 6] > 0.5
            disc = torch.cat([disc_raw[:, :, 0:8], disc_raw[:, :, 9:11]], dim=-1)
        else:
            me_env = obs[:, :SELF_ENV_DIM]
            opp = obs[:, OPP_SLICE_START:OPP_SLICE_END].reshape(B, N_OPP, OPP_FEAT_DIM)
            opp_exists = opp[:, :, 4] > 0.5
            disc = obs[:, DISC_SLICE_START:DISC_SLICE_END].reshape(B, N_DISC, DISC_FEAT_DIM)
            disc_exists = disc[:, :, 6] > 0.5

        opp_pool, opp_h = self.opp_enc(opp, opp_exists)
        disc_pool, disc_h = self.disc_enc(disc, disc_exists)
        near = torch.cat([opp_h[:, :NEAR_OPP].reshape(B, -1), disc_h[:, :NEAR_DISC].reshape(B, -1)], dim=-1)
        x = torch.cat([self.self_enc(me_env), opp_pool, disc_pool, near], dim=-1)
        return self.trunk(x)


class AllenPolicy(nn.Module):
    def __init__(self, hidden: int = HIDDEN, obs_dim: int = TOTAL_FEAT_DIM):
        super().__init__()
        self.hidden_size = hidden
        self.obs_dim = obs_dim
        self.actor_enc = ObsV2Encoder(hidden, obs_dim=obs_dim)
        self.actor_heads = nn.ModuleList([layer(hidden, n, std=0.01) for n in ACTION_NVEC])
        self.critic_enc = ObsV2Encoder(hidden, obs_dim=obs_dim)
        self.critic_head = layer(hidden, 1, std=1.0)

    def actor_parameters(self):
        return list(self.actor_enc.parameters()) + list(self.actor_heads.parameters())

    def critic_parameters(self):
        return list(self.critic_enc.parameters()) + list(self.critic_head.parameters())

    def actor_logits(self, obs: torch.Tensor) -> list[torch.Tensor]:
        h = self.actor_enc(obs)
        return [head(h) for head in self.actor_heads]

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self.critic_enc(obs)).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        greedy: bool = False,
    ):
        logits = self.actor_logits(obs)
        dists = [Categorical(logits=lg) for lg in logits]
        if action is None:
            if greedy:
                action = torch.stack([lg.argmax(dim=-1) for lg in logits], dim=-1)
            else:
                action = torch.stack([d.sample() for d in dists], dim=-1)
        log_prob = sum(d.log_prob(action[:, i]) for i, d in enumerate(dists))
        entropy = sum(d.entropy() for d in dists)
        value = self.get_value(obs)
        return action, log_prob, entropy, value

    def forward(self, obs: torch.Tensor):
        return self.actor_logits(obs), self.get_value(obs)
