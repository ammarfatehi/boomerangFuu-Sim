"""Speed 17: an opponent is built without sorting out weights that its file overwrites. Nothing else may change: neither the net nor any dice thrown after it."""
import pytest
import torch
import torch.nn as nn

from allen_bot import policy as P
from allen_bot.features import TOTAL_FEAT_DIM_PATH
from allen_bot.recall import REC_W
from allen_bot.policy import AllenPolicy

KINDS = [dict(), dict(hidden=128, lstm=128, menu=True, true=True, rel=True), dict(hidden=64, attn=32, norm=True), dict(hidden=128, lstm=64, menu=True, two_step=True, true=True)]


@pytest.mark.parametrize("kind", KINDS, ids=lambda k: "-".join(map(str, k)) or "plain")
def test_a_loaded_opponent_and_the_dice_after_it_are_the_same(kind, monkeypatch):
    dim = TOTAL_FEAT_DIM_PATH + REC_W * bool(kind.get("menu"))
    sd = {k: v.clone() for k, v in AllenPolicy(obs_dim=dim, **kind).state_dict().items()}
    slow = []

    def load():
        torch.manual_seed(5)
        p = AllenPolicy.from_checkpoint(sd, obs_dim=dim, actor_only=True)
        return p.actor_state_dict(), torch.rand(4), torch.get_rng_state()
    real = nn.init.orthogonal_
    monkeypatch.setattr(nn.init, "orthogonal_", lambda *a, **k: slow.append(1) or real(*a, **k))
    new, dice, state = load()
    assert not slow and P._loaded_next is False
    monkeypatch.setattr(P, "orthogonal", lambda w, std=1.0: nn.init.orthogonal_(w, std))  # as it was
    old, dice0, state0 = load()
    assert slow and torch.equal(dice, dice0) and torch.equal(state, state0)
    assert new.keys() == old.keys() and all(torch.equal(new[k], old[k]) and torch.equal(new[k], sd[k]) for k in new)


def test_a_net_that_is_trained_still_starts_orthogonal():
    """A net from nothing, and the critic that a file does not have."""
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH, hidden=64)
    q = AllenPolicy.from_checkpoint(p.actor_state_dict(), obs_dim=TOTAL_FEAT_DIM_PATH)
    for net in (p, q):
        w = net.critic_enc.trunk[2].weight if hasattr(net.critic_enc.trunk, "__getitem__") else next(m.weight for m in net.critic_enc.trunk.modules() if isinstance(m, nn.Linear) and m.in_features == m.out_features)
        g = w @ w.T
        assert torch.allclose(g, g[0, 0] * torch.eye(len(g)), atol=1e-4)
