"""D228: the bigger net plays and values exactly like the small one, and all of it can learn."""
import torch

from allen_bot.policy import AllenPolicy, arch_from_state_dict
from allen_bot.widen import widen


def nets(priv=239):
    torch.manual_seed(3); obs = 2561; a = AllenPolicy(obs_dim=obs, critic_priv_dim=priv, menu=True, rel=True, true=True, lock=True, lstm=16, hidden=32)
    with torch.no_grad():  # a net that has been trained: nothing is zero any more
        for p in a.parameters(): p.add_(torch.randn_like(p) * .02)
    sd = a.state_dict(); w = widen(sd, 80, 48); b = AllenPolicy.from_checkpoint(w, obs_dim=obs, critic_priv_dim=priv); b.load_state_dict(w, strict=True); return a.eval(), b.eval(), obs, priv


def play(p, X, w):
    s, out = torch.zeros(2, X.shape[1], w), []
    for x in X:
        x_, s = p.actor_enc.core(p.actor_enc(x)[None], s); out.append(torch.cat([h.flatten(1) for h in p.heads(x_[0], x)], 1))
    return torch.stack(out)


def test_the_same_moves_and_values():
    a, b, obs, priv = nets(); X, P = torch.randn(12, 6, obs), torch.randn(6, priv); assert arch_from_state_dict(b.state_dict())["hidden"] == 80 and b.lstm == 48
    with torch.no_grad():
        A, B = play(a, X, 16), play(b, X, 48); f = A > -1e6
        assert torch.equal(f, B > -1e6) and (A - B)[f].abs().max() < 1e-4 and A[f].std() > .01
        assert (a.get_value(X[0], P) - b.get_value(X[0], P)).abs().max() < 1e-4


def test_the_new_units_get_used():
    a, b, obs, _ = nets(); X = torch.randn(5, 6, obs); o = torch.optim.Adam(b.actor_parameters(), 1e-3)
    for _ in range(3): o.zero_grad(); L = play(b, X, 48); L[L > -1e6].pow(2).mean().backward(); o.step()
    h, l = b.actor_heads[0].weight, b.actor_enc.core.lstm.weight_ih_l0
    assert h[:, 32:].abs().max() > 0 and l[:16, 32:].abs().max() > 0 and b.actor_enc.core.out.weight[:, 16:].abs().max() > 0
