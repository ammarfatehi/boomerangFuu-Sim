"""allen-bot policy network (private policy branch). See ARCHITECTURE.md for the rationale.

obs (179) -> split into entity groups:
    self      [0:15]    15
    opponents [15:50]   5 x 7   (sorted nearest first, zero-padded when dead)
    discs     [50:134]  12 x 7  (sorted nearest first, zero-padded)
    books     [134:146] ignored (power-ups off)
    env       [146:179] 16 rays x (wall, hazard) + zone
Opponents / discs go through a SHARED per-entity MLP (same weights for every slot), then
masked max+mean pooling (permutation-invariant summary) PLUS the raw embeddings of the nearest
2 opponents / 3 discs (the slots that matter most right now).
-> trunk MLP -> [LSTM added by pufferlib.models.LSTMWrapper] -> heads.
Heads: MultiDiscrete [17, 2, 2, 2] logits + value.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from allen_bot.env import ACTION_NVEC

N_OPP, OPP_W, N_DISC, DISC_W = 5, 7, 12, 7
EMB = 64
HIDDEN = 256
NEAR_OPP, NEAR_DISC = 2, 3


def layer(i, o, std=2 ** 0.5):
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


class AllenPolicy(nn.Module):
    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.hidden_size = hidden
        self.opp_enc = EntityEncoder(OPP_W)
        self.disc_enc = EntityEncoder(DISC_W)
        self.self_enc = nn.Sequential(layer(15 + 33, 128), nn.GELU())
        trunk_in = 128 + 2 * EMB * 2 + EMB * (NEAR_OPP + NEAR_DISC)
        self.trunk = nn.Sequential(layer(trunk_in, hidden), nn.GELU(), layer(hidden, hidden), nn.GELU())
        self.actor = nn.ModuleList([layer(hidden, n, std=0.01) for n in ACTION_NVEC])
        self.critic = layer(hidden, 1, std=1.0)

    # --- encoder shared by rollout and training
    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        me = obs[:, 0:15]
        opp = obs[:, 15:50].reshape(B, N_OPP, OPP_W)
        disc = obs[:, 50:134].reshape(B, N_DISC, DISC_W)
        env = obs[:, 146:179]
        opp_exists = opp[:, :, 4] > 0.5
        disc_exists = (disc[:, :, 0:4] != 0).any(-1)
        opp_pool, opp_h = self.opp_enc(opp, opp_exists)
        disc_pool, disc_h = self.disc_enc(disc, disc_exists)
        near = torch.cat([opp_h[:, :NEAR_OPP].reshape(B, -1), disc_h[:, :NEAR_DISC].reshape(B, -1)], -1)
        x = torch.cat([self.self_enc(torch.cat([me, env], -1)), opp_pool, disc_pool, near], -1)
        return self.trunk(x)

    # --- PufferLib LSTMWrapper interface
    is_continuous = False

    def encode_observations(self, obs: torch.Tensor, state=None) -> torch.Tensor:
        return self.encode(obs.float())

    def decode_actions(self, hidden: torch.Tensor):
        return [head(hidden) for head in self.actor], self.critic(hidden)

    def forward_eval(self, obs, state=None):
        return self.decode_actions(self.encode_observations(obs, state))

    def forward(self, obs, state=None):
        return self.forward_eval(obs, state)

    def initial_state(self, batch: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(1, batch, self.hidden_size, device=device)
        return z, z.clone()
