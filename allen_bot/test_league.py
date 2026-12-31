"""D156: opponents with the corrected inputs, a rotating few out of a big pool, and pay that gives practice opponents a style."""
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from allen_bot.policy import AllenPolicy
from allen_bot.snapshot import SnapshotPool, pool_member
from allen_bot.submission_v2 import AllenBotV2, export
from allen_bot.test_menu import _env
from allen_bot.test_submission_inputs import _map_state

MAPS = "rooms,maze,enclosed,square,temple,pinball"


@pytest.mark.parametrize("learner_true", [True, False])
def test_opponents_with_corrected_inputs_press_what_the_match_bot_would(monkeypatch, learner_true):
    """Two in the pool: one with the corrected inputs, one with the old ones."""
    monkeypatch.setenv("ALLEN_ARENAS", MAPS)
    env = _env(true_inputs=learner_true)
    pool, bots = SnapshotPool(None, "cpu", seed=1), []
    with tempfile.TemporaryDirectory() as td:
        for j, true in enumerate((True, False)):
            torch.manual_seed(3 + j)
            net = AllenPolicy(obs_dim=env.obs_dim, menu=True, rel=True, true=true)
            with torch.no_grad():
                net.actor_heads[0].weight.mul_(150.0)
            pt, npz = Path(td) / f"{j}.pt", Path(td) / f"{j}.npz"
            torch.save(net.state_dict(), pt)
            export(str(pt), str(npz))
            pool.add_net(pool_member(str(pt), obs_dim=env.obs_dim, device="cpu"))
            bots.append([AllenBotV2(weights_path=npz) for _ in range(env.N)])
    assert [bool(n.true) for n in pool.nets] == [True, False]
    pool.fixed_weights = [1.0, 1.0]
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(env.N):
        env._draw_opponents(e)
    sent, tick = [], env._tick
    monkeypatch.setattr(env, "_tick", lambda a5, *r: (sent.append(env.snap_act[:, 1].copy()), tick(a5, *r))[1])
    rng = np.random.default_rng(0)
    fresh, rows, bad, moves = np.ones(env.N, bool), [0, 0], [0, 0], set()
    for _ in range(500):
        dyn = tuple(np.asarray(x) for x in env.vec.get_map_dynamic())
        who, two = env.snap_idx[:, 1].copy(), {}
        for e in range(env.N):
            b = bots[who[e]][e]
            if fresh[e]:
                b.reset()
                b.on_round_start(env.arena_infos[int(env.get_arena_indices()[e])])
            if env.seat_alive[e, 1]:
                b.observe_map(_map_state(env, e, dyn))
                two[e] = [b.act(env.raw277[e, 1]) for _ in range(2)]
        sent.clear()
        env.step(np.stack([rng.integers(0, 53, env.N)] + [np.zeros(env.N, int)] * 3, -1))
        fresh = np.zeros(env.N, bool)
        for i in env.pop_infos():
            fresh[i["env"]] = True
        for e, b in two.items():
            if fresh[e]:
                continue
            rows[who[e]] += 1
            moves.add(tuple(np.round(sent[0][e], 2)))
            bad[who[e]] += not all(np.allclose(b[k], sent[k][e], atol=1e-3) for k in range(2))
    print(f"decisions (corrected, old) {rows}, different {bad}, {len(moves)} different buttons")
    assert min(rows) > 1000 and len(moves) >= 8 and all(b <= r * 0.002 for b, r in zip(bad, rows))


def test_only_a_few_of_a_big_pool_play_at_a_time():
    pool = SnapshotPool(None, "cpu", seed=2)
    pool.nets, pool.fixed_weights, pool.active, pool.active_rounds = [None] * 40, [1.0] * 39 + [0.0], 6, 100
    blocks = [{pool.sample_index() for _ in range(100)} for _ in range(60)]
    assert all(len(b) == 6 for b in blocks)
    assert set().union(*blocks) == set(range(39))
    pool.by_time, pool.avg_ticks = True, [100.0] * 20 + [1000.0] * 20  # shares of time: short rounds are drawn more often
    n = np.bincount([pool.sample_index() for _ in range(20000)], minlength=40)
    assert n[:20].sum() > 5 * n[20:].sum()


def test_kills_up_close_pay_by_how_the_disc_flew(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", MAPS)
    e = _env(N=8, seed=5, bias=dict(back_close=100.0, out_close=1.0)); on, fin = np.ones(8, bool), np.zeros(8, bool); wh = np.full((8, 2), 20.0, np.float32)
    obs = np.zeros_like(e.obs); obs[:, 1, 0] = .4  # 4 units apart, no disc in the air
    stats = np.zeros((8, 2, 32), np.float32); stats[:, 0, 0] = 1; stats[:, 1, 5] = 1; stats[6, 0, 0] = 0; stats[7, 1, 5] = 0  # 6: no kill, 7: not by a disc
    e._apart[:, 0] = [2, 3.5, 4.75, 6, 9, 2, 2, 2]; e._was_back[:, 0] = [1, 0, 1, 1, 0, 0, 1, 1]
    pay = e._bias_pay(stats, obs, np.ones((8, 2), bool), np.ones((8, 1), bool), on, wh, fin)[:, 0]
    np.testing.assert_allclose(pay, [100, 1, 50, 0, 0, 1, 0, 0], atol=1e-4)
    np.testing.assert_allclose(e._apart, 4.0, atol=1e-5); assert not e._was_back.any()  # what the next tick will look back at


def test_the_bias_pays_what_happened_and_nothing_else(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", MAPS)
    kw = dict(N=32, seed=5)
    pay = dict(back_kill=5000.0, combo=1000.0, disc_kill=100.0, slash_kill=10.0, throw=1.0, dash=0.01)
    a, b = _env(**kw), _env(bias=pay, **kw)
    a.shaping_scale = b.shaping_scale = 0.0
    seen, tick = [], b._tick
    monkeypatch.setattr(b, "_tick", lambda *r: (seen.append(tick(*r)), seen[-1])[1])
    rng, extra, want, n = np.random.default_rng(1), 0.0, 0.0, dict(disc=0, slash=0, throw=0, dash=0, combo=0, back=0)
    stunned, back = np.zeros((2, 32), bool)  # one tick ago: the enemy was stunned, our disc was flying back
    for _ in range(1500):
        act = np.stack([rng.integers(0, 53, 32)] + [np.zeros(32, int)] * 3, -1)
        alive = b.alive[:, 0].copy()
        seen.clear()
        ra, rb = a.step(act)[1], b.step(act)[1]
        got = rb - ra
        w, live = np.zeros(32), np.ones(32, bool)
        for o in seen:
            st, done = o[6], o[3] | o[4]
            kill = (st[:, 0, 0] > 0) & live
            dk, sk = kill & (st[:, 1, 5] > 0), kill & (st[:, 1, 6] > 0)
            w += 5000.0 * (dk & back) + 1000.0 * (dk & stunned) + 100.0 * dk + 10.0 * sk + (1.0 * st[:, 0, 12] + 0.01 * st[:, 0, 13]) * (alive & live)
            n["disc"] += dk.sum(); n["slash"] += sk.sum(); n["throw"] += (st[:, 0, 12] * (alive & live)).sum(); n["dash"] += (st[:, 0, 13] * (alive & live)).sum()
            n["combo"] += (dk & stunned).sum()
            stunned = np.where(live, o[0][:, 1, 11] > 0.5, stunned)
            n["back"] += (dk & back).sum()
            disc = o[0][:, 0, 89:89 + 144].reshape(32, 12, 12)
            back = np.where(live, ((disc[..., 6] > 0.5) & (disc[..., 7] > 0.5) & (disc[..., 9] > 0.5)).any(1), back)
            alive = alive & o[2][:, 0]
            live = live & ~done
        assert np.allclose(got, w, atol=1e-3), (np.nonzero(~np.isclose(got, w, atol=1e-3)), got, w)
    print(n)
    assert n["disc"] > n["combo"] > 0 and n["back"] > 0 and n["slash"] > 0 and n["throw"] > 50 and n["dash"] > 50
    with pytest.raises(ValueError):
        _env(bias={"dahs": 1.0})


def test_the_variety_check_tells_strength_from_rock_paper_scissors():
    from allen_bot.leaguecheck import odd, strength_only
    rng, n = np.random.default_rng(3), np.full((6, 6), 256.0)
    np.fill_diagonal(n, 0)
    r = np.array([-1.0, -0.6, -0.1, 0.2, 0.6, 0.9])
    fair = 1 / (1 + np.exp(-(r[:, None] - r[None])))
    var = fair * (1 - fair) / 256
    iu = np.triu_indices(6, 1)

    def seen(p):
        s = p.copy()
        s[iu] += rng.normal(size=15) * np.sqrt(var[iu])
        s.T[iu] = 1 - s[iu]
        return s
    assert np.abs(strength_only(fair, n) - fair).max() < 1e-3
    chance = [odd(seen(fair), var, n, rng, draws=500)[1] for _ in range(20)]
    assert np.mean(np.array(chance) < 0.01) <= 0.1 and 0.2 < np.mean(chance) < 0.8
    rps = fair.copy()
    for i, j in ((0, 1), (1, 2), (2, 0)):
        rps[i, j], rps[j, i] = rps[i, j] + 0.15, rps[j, i] - 0.15
    assert odd(seen(rps), var, n, rng, draws=500)[1] < 0.01
