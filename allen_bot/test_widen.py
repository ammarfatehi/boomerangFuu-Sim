"""D228: the bigger net plays and values exactly like the small one, and all of it can learn."""
import pytest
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


def _rule():
    b = torch.full((13,), -5.); b[0], b[1] = 0., 1.  # the enemy, or its own disc when there is one to fetch
    return {"kind": "own", "router": {"head.weight": torch.zeros(13, 24), "head.bias": b}, "net": "x"}


@pytest.mark.parametrize("more", [{}, {"seat": True, "push": True, "edge": True, "clock": True, "map": True}, {"seer": 24, "edge": True}, {"two_step": True, "res": 1}])
def test_a_finished_net_gets_a_router_and_plays_as_before(more):
    """D283: whatever the places say, the moves, the memory and the values are the same; the router names what its rule says; then training finds the arrow."""
    from allen_bot import fastnet
    from allen_bot.goals import GOAL_W, N_GOALS
    from allen_bot.widen import add_router
    from allen_bot import standard as S
    torch.manual_seed(5); obs, kw = 2561, dict(critic_priv_dim=239); a = AllenPolicy(obs_dim=obs, menu=True, rel=True, true=True, lock=True, lstm=16, hidden=32, **kw, **more)
    with torch.no_grad():
        for p in a.parameters(): p.add_(torch.randn_like(p) * .02)
        if "seer" in more: s = a.actor_enc.seer; s.sd.fill_(1.); [getattr(s, n).normal_(0, .1) for n in ("w0", "b0", "w1", "b1", "w2", "b2")]
    sd = a.eval().state_dict(); w = add_router(sd, _rule()); b = AllenPolicy.from_checkpoint(w, obs_dim=obs + GOAL_W, critic_priv_dim=239).eval(); b.load_state_dict(w, strict=True)
    assert b.router and b.goals and b.mem_w == a.mem_w and set(sd) <= set(w)
    X, P, there = torch.randn(9, 6, obs), torch.randn(6, 239), torch.randn(9, 6, GOAL_W); there[..., 0:4 * N_GOALS:4] = (torch.rand(9, 6, N_GOALS) < .5).float(); there[..., 0] = 1; there[..., 4 * N_GOALS:5 * N_GOALS] = 0
    for fast in (False, True):
        s = t = torch.zeros(2, 6, 16)
        if fast:
            fastnet.MOST, most = 1 << 30, fastnet.MOST; fastnet.attach(a), fastnet.attach(b); fastnet.MOST = most; assert b.fast is not None and b.fast.router is None
        with torch.no_grad():
            for x, g in zip(X, there):
                y = torch.cat([x, g], 1); A, s = a.step(x, s); B, t = b.step(y, t)
                assert len(A) == len(B) and torch.allclose(A[0], B[0], atol=1e-4, rtol=0) and all(torch.allclose(u, v, atol=1e-4, rtol=0) for u, v in zip(A[2:], B[2:])) and torch.allclose(s, t, atol=1e-5)
                assert (B[1].argmax(1) == (g[:, 4] > .5).long()).all() and torch.softmax(B[1], 1).max(1).values.min() > .99
            assert (a.get_value(X[0], P) - b.get_value(torch.cat([X[0], there[0]], 1), P)).abs().max() < 1e-5
    b.fast = None; o = torch.optim.Adam(b.actor_parameters(), 1e-3); rule = {k: v.clone() for k, v in b.state_dict().items() if ".router." in k}; y = torch.cat([X[0], there[0]], 1)
    for _ in range(2): o.zero_grad(); L = b.step(y, torch.zeros(2, 6, 16))[0][0]; L[L > -1e6].pow(2).mean().backward(); o.step()
    k = "actor_enc.trunk.0.weight"; new = (b.state_dict()[k] != w[k]) & (w[k] == 0); assert new.any(0).sum() >= GOAL_W // 2 and all(torch.equal(v, b.state_dict()[n]) for n, v in rule.items())
    c = S.taught(w); assert not S.missing(c); AllenPolicy.from_checkpoint(c, obs_dim=obs + GOAL_W, critic_priv_dim=239).load_state_dict(c, strict=True)  # and the standard inputs still fit in, in either order


def test_who_cannot_get_a_router():
    from allen_bot.widen import add_router
    torch.manual_seed(5); mk = lambda **k: AllenPolicy(**{**dict(obs_dim=2561, menu=True, rel=True, true=True, lstm=16, hidden=32), **k}).state_dict(); w = add_router(mk(), _rule())
    looks = _rule(); looks["router"]["head.weight"][3, 3] = 1.
    for sd, rule, why in ((w, _rule(), "already"), (mk(keep=True), _rule(), "--hold"), (mk(lstm=0), _rule(), "LSTM"), (mk(), looks, "fixed rule"), (mk(), {**_rule(), "kind": "inside"}, "fixed rule")):
        with pytest.raises(ValueError, match=why): add_router(sd, rule)


def test_a_critic_that_shares_the_actors_picture_is_known_again():
    """D243: also when the actor makes inputs of its own (--rel-inputs): it was read as 'none', and a fresh critic took its place without a word."""
    from allen_bot.policy import critic_grid_of
    from allen_bot.recall import GOAL_W
    for rel in (False, True):
        for mode in ("small", "own", "actor", "none"):
            for goals in (False, True):
                p = AllenPolicy(obs_dim=2561 + GOAL_W * goals, critic_priv_dim=239, critic_grid=mode, menu=True, rel=rel, true=True, lstm=16, hidden=32, goals=goals); assert critic_grid_of(p.state_dict()) == mode, (rel, mode, goals)


def test_a_menu_net_that_holds_its_moves_is_no_pool_opponent():
    from allen_bot.snapshot import SnapshotPool
    p = AllenPolicy(obs_dim=2561, menu=True, rel=True, true=True, lstm=16, hidden=32); pool = SnapshotPool(None, "cpu", seed=1); pool.add_net(p); p.set_options(4, False)
    with pytest.raises(NotImplementedError, match="move-hold"): pool.add_net(p)


def test_a_pool_net_plays_without_the_forced_presses_of_its_training():
    from allen_bot.snapshot import SnapshotPool
    p = AllenPolicy(obs_dim=2561, menu=True, rel=True, true=True, lstm=16, hidden=32); p.set_options(press_min=.1); assert p.press_c > 0
    pool = SnapshotPool(None, "cpu", seed=1); pool.add_net(p); assert p.press_c == 0 and float(p.actor_enc.press_min) == 0
