"""D312, --unlike: paid for playing like none of the older bots and like no mix of them."""
import math

import numpy as np
import pytest
import torch

from allen_bot.menu import _CD, KIND, MOVES, N_MOVES
from allen_bot.test_teachers import _menu_net, _rolls
from allen_bot.unlike import EPS, KINDS, Unlike, kind_of, kinds, WINDOW, led_to, odds, spread


def test_every_move_has_its_kind_and_directions_do_not_count():
    names = ("walk", "stand", "dash", "slash", "throw", "charge", "recall")
    got = kind_of(torch.arange(N_MOVES))
    assert [KINDS[g][0].replace("move", "walk") for g in got.tolist()] == [k.replace("stand", "walk") for k, _ in MOVES]
    assert len(names) == KIND.max() + 1
    x = torch.randn(5, N_MOVES)
    turned = x.clone()
    turned[:, :16] = x[:, :16].roll(3, -1)
    turned[:, 33:51] = x[:, 33:51].flip(-1)
    torch.testing.assert_close(kinds(x), kinds(turned))


def test_closed_kinds_get_nothing_and_the_rest_adds_up():
    x = torch.randn(4, N_MOVES)
    x[:, 25:51] = -1e8  # no slash, no throw
    p = kinds(x).exp()
    torch.testing.assert_close(p.sum(-1), torch.ones(4))
    assert (p[:, 2:4] < 1e-6).all() and (p[:, [0, 1, 4, 5]] >= EPS / 4 - 1e-6).all()
    x[:, 1:] = -1e8  # one move open: nobody can differ
    assert kinds(x)[:, 0].abs().max() < 1e-5


def _play(p, T, B, g):
    """p (T, B, K) probabilities -> what was chosen"""
    return torch.multinomial(p.reshape(-1, p.shape[-1]), 1, generator=g).reshape(T, B)


def _bots(N, T, B, g):
    return torch.log_softmax(torch.randn(N, T, B, 6, generator=g) * 1.5, -1)


def test_it_is_one_bot_drawn_at_the_start_of_the_round():
    """Against the sum written out: p_mix(all he did) = mean over the old bots of p(all he did), round by round, over the edges of the rollouts."""
    g = torch.Generator().manual_seed(0)
    N, T, B = 3, 24, 7
    old, new = _bots(N, T, B, g), _bots(1, T, B, g)[0]
    chose, fresh, on = _play(new.exp(), T, B, g), torch.rand(T, B, generator=g) < 0.12, torch.ones(T, B, dtype=torch.bool)
    fresh[0] = True
    got, s = [], None
    for i in range(0, T, 8):
        r, s, who = odds(new[i:i + 8], old[:, i:i + 8], chose[i:i + 8], fresh[i:i + 8], on[i:i + 8], s)
        torch.testing.assert_close(who.sum(0), torch.ones(8, B))
        got.append(r)
    got = torch.cat(got)
    for b in range(B):
        starts = [*fresh[:, b].nonzero().flatten().tolist(), T]
        for lo, hi in zip(starts, starts[1:]):
            t = torch.arange(lo, hi)
            mine = new[t, b, chose[t, b]].sum()
            mix = torch.logsumexp(torch.stack([old[i, t, b, chose[t, b]].sum() for i in range(N)]), 0) - math.log(N)
            assert abs(float(got[lo:hi, b].sum() - (mine - mix))) < 1e-4


@pytest.mark.parametrize("who", ["copy", "mix", "other"])
def test_only_a_new_way_pays(who):
    g = torch.Generator().manual_seed(1)
    N, T, B = 4, 120, 400
    old, fresh, on = _bots(N, T, B, g), torch.zeros(T, B, dtype=torch.bool), torch.ones(T, B, dtype=torch.bool)
    fresh[0] = True
    pick = torch.zeros(B, dtype=torch.long) if who == "copy" else torch.randint(0, N, (B,), generator=g)
    new = old[pick, :, torch.arange(B)].transpose(0, 1) if who != "other" else _bots(1, T, B, g)[0]
    r, _, near = odds(new, old, _play(new.exp(), T, B, g), fresh, on, None)
    per_round = float(r.sum(0).mean())
    if who == "other":
        want = float(torch.stack([(new.exp() * (new - o)).sum(-1).sum(0) for o in old]).min(0).values.mean())
        assert per_round > 50 and abs(per_round - want) < 0.05 * want  # the KL to the nearest one
    else:
        assert per_round <= math.log(N) + 0.05  # a round of an old bot, whichever it is: never more than this
        assert float(near[pick, -1, torch.arange(B)].mean()) > 0.99  # and it knows who it is


def test_rollouts(tmp_path, monkeypatch):
    """The whole way with nets: itself gets nothing, another one does; dead rows are not paid; the mean goes out; off is off."""
    a, b, c = (_menu_net(i) for i in (1, 2, 3))
    with torch.no_grad():
        for i, x in enumerate((a, b, c)):  # one walks, one dashes, one slashes more than the others
            x.actor_heads[0].bias[[0, 17, 25][i]:[17, 25, 33][i]] += 1.5
    for n, x in zip("ab", (a, b)):
        torch.save(x.state_dict(), tmp_path / f"{n}.pt")
    from allen_bot.teachers import listen
    monkeypatch.setattr("allen_bot.unlike.taught", lambda sd: sd)  # these little nets have none of today's inputs; what teaching does to a real one: test_standard.py
    far = {}
    for name, me in (("a", a), ("c", c)):
        u, mem, g, got = Unlike([str(tmp_path / "a.pt"), str(tmp_path / "b.pt")], a.obs_dim, "cpu", 0.5), None, torch.Generator().manual_seed(0), []
        for obs, fresh, _, mask in _rolls(a, 6):
            obs = obs * 0.45  # no switch is on: not charging, not stunned
            obs[..., [_CD, _CD + 1]] = 0.0  # ready to dash and to slash
            (head, *_), mem = listen(me, obs, fresh, mem)
            move = torch.multinomial(head.softmax(-1), 1, generator=g).reshape(mask.shape)
            pay = u.pay(obs, fresh, head, move, mask)
            assert pay.shape == mask.shape and (pay[~mask] == 0).all() and torch.isfinite(pay).all()
            got.append(u.stats["unlike/far"])
        far[name] = np.mean(got)
        assert abs(sum(v for k, v in u.stats.items() if "near_" in k) - 1) < 1e-4
        u.coef = 0.0
        assert (u.pay(obs, fresh, head, move, mask) == 0).all()
    assert abs(far["a"]) < 0.15 and far["c"] > 0.3, far


def test_the_spread_takes_who_is_furthest_from_all_that_are_in():
    at = np.array([0.0, 0.1, 5.0, 5.2, 9.0, 20.0])
    D = np.abs(at[:, None] - at)
    assert spread(D, 4, 0, np.array([True] * 5 + [False])) == [0, 4, 2, 3]  # 20 may not; 5.2 is .2 from one that is in, .1 is .1


def test_a_kill_counts_what_began_just_before_it():
    """Against the sum written out; over the edges of the rollouts; holding is one thing, walking none, another round nothing."""
    g = torch.Generator().manual_seed(3)
    T, B = 160, 40
    far, chose = torch.randn(T, B, generator=g), torch.randint(0, 6, (T // 4, B), generator=g).repeat_interleave(4, 0)
    fresh, kill = torch.rand(T, B, generator=g) < 0.02, torch.rand(T, B, generator=g) < 0.05
    fresh[0] = True
    got, past = [], None
    for i in range(0, T, 16):
        x, past = led_to(far[i:i + 16], chose[i:i + 16], fresh[i:i + 16], kill[i:i + 16], past)
        got.append(x)
    got = torch.cat(got)
    for b in range(B):
        start = 0
        for t in range(T):
            start = t if fresh[t, b] else start
            want = sum(float(far[i, b]) for i in range(max(start, t - WINDOW + 1), t + 1) if chose[i, b] > 0 and (i == start or chose[i, b] != chose[i - 1, b]))
            assert abs(float(got[t, b]) - (want if kill[t, b] else 0.0)) < 1e-4
    held, _ = led_to(torch.full((40, 1), 5.0), torch.full((40, 1), 5), torch.zeros(40, 1, dtype=torch.bool), torch.arange(40)[:, None] == 39, None)
    assert float(held.sum()) == 5.0  # 40 decisions with the recall button down
