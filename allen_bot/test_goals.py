"""D177: a chosen place to walk to, the route there, and the pay for getting closer."""
import numpy as np
import pytest
import torch

from allen_bot import goals as G
from allen_bot.recall import DASH_W, GOAL_W, REC_W, split_rec
from allen_bot.test_menu import _env


@pytest.fixture(scope="module")
def env():
    import os
    os.environ["ALLEN_ARENAS"] = "rooms,maze,enclosed,square,temple,pinball"
    return _env(24, 3, true_inputs=True, goals=True)


def _walk(env, choice, T=400, head=None):
    """Every seat walks along the given route directions with the 16 walks of the menu. choice(t, obs) -> places."""
    env.reset(3); log = []
    for t in range(T):
        o = env.learner_obs()[:, -GOAL_W:]; g = choice(t, o); a = np.zeros((env.N, 4), np.int64); a[:, 1] = g
        now = np.where(env.goals.ask, g, env.goals.goal); i = np.arange(env.N); d = o[i[:, None], 4 * now[:, None] + [1, 2]] if head is None else head(i)
        a[:, 0] = np.round(np.arctan2(d[:, 1], d[:, 0]) / (np.pi / 8)).astype(int) % 16; before, ask, ok = env.goals.dist[i, now].copy(), env.goals.ask.copy(), env.goals.ok[i, now].copy(); env.step(a)
        log.append((now, before, ask, ok, env.walk_pay.copy(), env.ended.copy(), env.goals.dist[i, now].copy()))
    return [np.array(x) for x in zip(*log)]


def test_he_gets_there_and_is_paid_for_it(env):
    for g in (G.CENTER, G.AWAY, G.COVER, G.SHOT):
        now, before, ask, ok, pay, ended, after = _walk(env, lambda t, o: np.where(o[:, 4 * g] > .5, g, G.CENTER))
        m = (now == g) & ok & ~ended & (before > 2); away = m & (g != G.AWAY)
        print(G.GOALS[g], "decisions", m.sum(), "pay %.2f" % pay[m].mean())
        assert m.sum() > 50 and pay[m].mean() > .6
        assert abs(pay).max() <= 1 and (pay[ended] == 0).all()
    now, before, *_ = _walk(env, lambda t, o: np.full(env.N, G.CENTER)); assert np.median(before[60:]) < 2.5, "he never arrives"


def test_walking_the_other_way_costs(env):
    head = lambda i: -env.learner_obs()[:, -GOAL_W:][i, 4 * G.CENTER + 1:4 * G.CENTER + 3]
    now, before, ask, ok, pay, ended, _ = _walk(env, lambda t, o: np.full(env.N, G.CENTER), 60, head); assert pay[(before > 3) & ~ended].mean() < -.2


def test_going_back_and_forth_pays_nothing(env):
    """With one place, coming and going cancel out."""
    n = {"t": 0}
    def head(i):
        d = env.learner_obs()[:, -GOAL_W:][i, 4 * G.CENTER + 1:4 * G.CENTER + 3]; n["t"] += 1; return d if (n["t"] // 10) % 2 else -d
    now, before, ask, ok, pay, ended, _ = _walk(env, lambda t, o: np.full(env.N, G.CENTER), 200, head); print("mean pay", pay.mean()); assert abs(pay.mean()) < .12


def test_asked_every_half_second_and_when_the_place_is_gone(env):
    now, before, ask, ok, pay, ended, _ = _walk(env, lambda t, o: np.where(o[:, 4 * G.COVER] > .5, G.COVER, G.CENTER), 200)
    for e in range(env.N):
        w = 0
        for t in range(1, 200):
            w = 0 if ask[t, e] else w + 1; assert w < G.HOLD
            if not ask[t, e]: assert now[t, e] == now[t - 1, e]
    assert .06 < ask.mean() < .2 and ask[1:][ended[:-1]].all()


def test_only_places_there_are():
    g = np.random.default_rng(0); o = np.zeros((300, GOAL_W), np.float32); o[:, 0:24:4] = g.random((300, 6)) < .5; o[:, 8] = 1; ask = g.random(300) < .5; o[:, G.CHOOSE] = ask; cur = g.integers(0, 6, 300); o[~ask, 24 + cur[~ask]] = 1
    l = g.normal(0, 1, (300, 6)).astype(np.float32); b = G.block(l, o, np); assert np.array_equal(b, G.block(torch.from_numpy(l), torch.from_numpy(o), torch).numpy())
    d = torch.distributions.Categorical(logits=torch.from_numpy(b)); a = d.sample().numpy(); i = np.arange(300); assert (o[i, 4 * a] > .5)[ask].all() and (a[~ask] == cur[~ask]).all()
    assert d.log_prob(torch.from_numpy(a))[~ask].abs().max() == 0 and d.entropy()[~ask].abs().max() < 1e-5


def test_the_scorer_is_not_paid_for_walking():
    """Same kills and deaths, any walking pay: the place's output gets the same push, the moves do not."""
    from allen_bot.policy import AllenPolicy
    from allen_bot.train_ppo import make_actor_opt, ppo_update
    from allen_bot.features import TOTAL_FEAT_DIM_PATH as P
    out = []
    for w in (0., 1.):
        torch.manual_seed(1); p = AllenPolicy(obs_dim=P + REC_W + GOAL_W, menu=True, rel=True, goals=True); T, B = 4, 64; o = torch.randn(T, B, P + REC_W + GOAL_W) * .1; o[..., -GOAL_W:] = 0; o[..., -GOAL_W:-GOAL_W + 24:4] = 1; o[..., -GOAL_W + G.CHOOSE] = 1
        f = o.reshape(T * B, -1)
        with torch.no_grad(): d = [torch.distributions.Categorical(logits=x) for x in p.actor_logits(f)]; a = torch.stack([x.sample() for x in d], -1); lp = [x.log_prob(a[:, i]) for i, x in enumerate(d)]
        old = {k: v.clone() for k, v in p.actor_heads.state_dict().items()}; grads = []; opt = torch.optim.SGD(p.actor_parameters(), 1.0); opt.step = lambda *x, **k: grads.append([h.weight.grad.clone() for h in p.actor_heads])
        g = torch.Generator().manual_seed(5); adv, walk = torch.randn(T, B, generator=g), torch.randn(T, B, generator=g); torch.manual_seed(2)
        ppo_update(p, opt, torch.optim.Adam(p.critic_parameters(), 0.), o, a.reshape(T, B, -1), sum(lp).reshape(T, B), adv, torch.zeros(T, B), torch.ones(T, B, dtype=torch.bool), update_epochs=1, critic_extra_epochs=0, minibatch_size=T * B, max_grad_norm=1e9, goals=(lp[1].reshape(T, B), walk, w, 1.0)); out.append(grads[0])
    assert torch.allclose(out[0][1], out[1][1], atol=1e-6) and not torch.allclose(out[0][0], out[1][0], atol=1e-3)


def test_widths():
    from allen_bot.features import TOTAL_FEAT_DIM_PATH as P
    from allen_bot.memory import split_memory
    for x in (0, DASH_W, GOAL_W, DASH_W + GOAL_W): assert split_rec(split_memory(P + REC_W + x)[0]) == (P, True)
