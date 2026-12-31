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


def test_a_net_with_its_own_router_is_told_new_things_without_playing_otherwise():
    """D243: the router reads the same inputs with weights of its own: they start at 0 too."""
    from allen_bot import features as F
    from allen_bot.goals import GOAL_W
    from allen_bot.widen import add_seat, add_shield
    torch.manual_seed(4); obs = 2561 + GOAL_W; a = AllenPolicy(obs_dim=obs, menu=True, rel=True, true=True, lock=True, lstm=16, hidden=32, goals=True, router=True, router_lstm=8).eval(); sd = a.state_dict()
    his = [F.OPP_SLICE_START + F.OPP_SHIELD + k * F.OPP_FEAT_DIM for k in range(F.N_ENEMY)]; X = torch.rand(6, obs); r = "actor_enc.router.enc."
    assert sd[r + "self_enc.0.weight"][:, [F.SEAT_AT, F.MY_SHIELD_AT]].abs().min() > 0 and sd[r + "opp_enc.net.0.weight"][:, F.OPP_SHIELD].abs().max() > 0
    for teach, at in ((add_seat, [F.SEAT_AT]), (add_shield, [F.MY_SHIELD_AT] + his)):
        w = teach(sd); b = AllenPolicy.from_checkpoint(w, obs_dim=obs).eval(); b.load_state_dict(w, strict=True); old = X.clone(); old[:, at] = 0; new = X.clone(); new[:, at] = 1
        with torch.no_grad(): x, y = a.actor_enc.router.enc(old), b.actor_enc.router.enc(new)
        assert torch.equal(x, y) and x.std() > 0


def test_a_critic_that_shares_the_actors_picture_is_known_again():
    """D243: also when the actor makes inputs of its own (--rel-inputs): it was read as 'none', and a fresh critic took its place without a word."""
    from allen_bot.policy import critic_grid_of
    from allen_bot.recall import GOAL_W
    for rel in (False, True):
        for mode in ("small", "own", "actor", "none"):
            for goals in (False, True):
                p = AllenPolicy(obs_dim=2561 + GOAL_W * goals, critic_priv_dim=239, critic_grid=mode, menu=True, rel=rel, true=True, lstm=16, hidden=32, goals=goals); assert critic_grid_of(p.state_dict()) == mode, (rel, mode, goals)


def test_a_menu_net_that_holds_its_moves_is_no_pool_opponent():
    import pytest
    from allen_bot.snapshot import SnapshotPool
    p = AllenPolicy(obs_dim=2561, menu=True, rel=True, true=True, lstm=16, hidden=32); pool = SnapshotPool(None, "cpu", seed=1); pool.add_net(p); p.set_options(4, False)
    with pytest.raises(NotImplementedError, match="move-hold"): pool.add_net(p)


def test_a_pool_net_plays_without_the_forced_presses_of_its_training():
    from allen_bot.snapshot import SnapshotPool
    p = AllenPolicy(obs_dim=2561, menu=True, rel=True, true=True, lstm=16, hidden=32); p.set_options(press_min=.1); assert p.press_c > 0
    pool = SnapshotPool(None, "cpu", seed=1); pool.add_net(p); assert p.press_c == 0 and float(p.actor_enc.press_min) == 0
