"""D235: residual blocks behind the trunk (policy.Res). A trained net that gets them plays and values as before, can learn with them, and every way of playing it says the same or refuses."""
import copy

import pytest
import torch

from allen_bot import fastnet
from allen_bot.policy import AllenPolicy, arch_from_state_dict
from allen_bot.test_widen import nets, play
from allen_bot.widen import add_res


def grown(n=2):
    a, _, obs, priv = nets(); sd = a.state_dict(); w = add_res(sd, n)
    b = AllenPolicy.from_checkpoint(w, obs_dim=obs, critic_priv_dim=priv).eval(); b.load_state_dict(w, strict=True)
    return a, b, obs, priv


def loud(p, seed=1):
    torch.manual_seed(seed)
    with torch.no_grad():
        for e in (p.actor_enc, p.critic_enc):
            for r in e.res: torch.nn.init.normal_(r.b.weight, std=.05); r.norm.weight.add_(torch.randn_like(r.norm.weight) * .2); r.norm.bias.add_(torch.randn_like(r.norm.bias) * .2)
    return p


def test_new_blocks_change_nothing():
    a, b, obs, priv = grown(); X, P = torch.randn(12, 6, obs), torch.randn(6, priv)
    assert arch_from_state_dict(b.state_dict())["res"] == 2 and len(b.actor_enc.res) == len(b.critic_enc.res) == 2
    with torch.no_grad():
        assert torch.equal(play(a, X, 16), play(b, X, 16)) and torch.equal(a.get_value(X[0], P), b.get_value(X[0], P))  # to the bit: x + 0
    with pytest.raises(ValueError): add_res(b.state_dict(), 1)


def test_an_actor_alone_gets_actor_blocks():
    a, _, obs, _ = grown(); w = add_res(a.actor_state_dict(), 1); assert not any(k.startswith("critic") for k in w)
    assert len(AllenPolicy.from_checkpoint(w, obs_dim=obs, actor_only=True).actor_enc.res) == 1


def test_all_of_a_block_learns():
    _, b, obs, priv = grown(); X, P = torch.randn(5, 6, obs), torch.randn(6, priv); was = copy.deepcopy(b.state_dict())
    o = torch.optim.Adam([*b.actor_parameters(), *b.critic_parameters()], 1e-3)
    for _ in range(3):
        o.zero_grad(); L = play(b, X, 16); (L[L > -1e6].pow(2).mean() + b.get_value(X[0], P).pow(2).mean()).backward(); o.step()
    now = b.state_dict(); r = [k for k in now if ".res." in k]; assert len(r) == 2 * 2 * 6 and all(not torch.equal(was[k], now[k]) for k in r)


def test_loud_blocks_matter():
    a, b, obs, _ = grown(); X = torch.randn(4, 6, obs); loud(b)
    with torch.no_grad(): A, B = play(a, X, 16), play(b, X, 16); f = A > -1e6; assert (A - B)[f].abs().max() > .01


def test_an_older_simulator_refuses_them(monkeypatch):
    """A Rust net from before the blocks: such a net stays on torch instead of playing without them. The new one: test_fastnet.py."""
    if not fastnet.available(): pytest.skip("simulator without AllenNet")
    import bfu_sim._sim_core as S
    monkeypatch.setattr(S, "AllenNet", type("Old", (), {})); _, b, _, _ = grown(); assert fastnet.attach(b).fast is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")  # on the CPU torch cannot do it for any of our nets
def test_answered_together_on_the_card():
    from allen_bot.cardplay import Together, _kind
    _, b, obs, _ = grown(); c = loud(copy.deepcopy(b)); loud(b, 2); assert _kind(b) == _kind(c)
    a, _, _, _ = grown(); assert _kind(a) != _kind(b)
    t = Together([0, 1], [b.cuda(), c.cuda()], 4); assert t.one is not None  # its own check against one by one passed
