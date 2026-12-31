"""D264: where each dash lands and how near a drop it comes: right on the maps, true in play, and the same in training, as a pool opponent, in the quick exam and in a match."""
import numpy as np
import pytest
import torch

from allen_bot.edges import EDGE_AT, EDGE_W, edge_numbers
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_edge
from allen_bot.test_shield import KW
from allen_bot.test_widen import nets, play
from allen_bot.widen import add_edge

HERE = slice(EDGE_AT, EDGE_AT + EDGE_W)


def test_on_the_maps(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square"); from allen_bot.env import AllenVecEnv; from allen_bot.livemap import LiveMap
    I = AllenVecEnv(num_envs=2, **KW).arena_infos; w = LiveMap(I, 2).sync(np.arange(2), LiveMap(I, 2).home, np.zeros((2, 1)))
    def ask(a, me, foe, lo=None, hi=None, border=False):
        c, h = np.array([I[a]["center"]], np.float32), np.array([I[a]["size"]], np.float32) / 2; p = lambda x: c + np.array([x], np.float32); go = lo is not None
        x = edge_numbers(w, np.array([a]), p(me), p(foe), np.ones(1, bool), p(lo) if go else c - h, p(hi) if go else c + h, np.array([border or go]), np.array([go]))[0]; return x[:8], x[8:]
    land, way = ask(0, (-6.5, 0), (-9, 0)); assert way[0] == 1 and land[4] < .5 and way[4] < 1 and way[0] > way[4]  # Rooms, the pool (x -13.3 to -7) is where the enemy is; behind me it is not
    land, way = ask(0, (-4, -6), (4, -6)); assert land.max() < .6  # nothing near
    land, way = ask(1, (-9, -9.5), (0, 0)); assert (way == 1).any() and way.min() < 1  # Square: a cliff behind me
    land, way = ask(1, (0, 3), (2, 3), (-9, -9), (3, 12)); a, b = ask(1, (0, 3), (2, 3)); assert way[0] == 1 and b[0] < 1 and land[0] > a[0]  # the zone shrinks: over its border too
    assert (np.concatenate(ask(1, (0, 3), (2, 3))) <= 1).all()


def test_a_taught_net_plays_as_before_until_it_learns():
    a, _, obs, priv = nets(); sd = a.state_dict(); w = add_edge(sd); assert ckpt_has_edge(w) and arch_from_state_dict(w)["edge"] and not ckpt_has_edge(sd)
    b = AllenPolicy.from_checkpoint(w, obs_dim=obs, critic_priv_dim=priv).eval(); b.load_state_dict(w, strict=True); X = torch.randn(8, 6, obs); Y = X.clone(); Y[..., HERE] = 1
    with torch.no_grad(): assert torch.equal(play(a, X, 16), play(b, X, 16)) and torch.equal(play(b, X, 16), play(b, Y, 16)) or torch.allclose(play(a, X, 16), play(b, X, 16), atol=1e-5)
    L = play(b, Y, 16); L[L > -1e6].pow(2).mean().backward(); assert b.actor_enc.trunk[0].weight.grad[:, -EDGE_W:].abs().max(0).values.min() > 0
    with pytest.raises(ValueError): add_edge(w)


def test_training_and_the_pool_are_told_the_same(monkeypatch):
    """Two in the same place hear the same: each seat's numbers, worked out as the learner's and as the pool's."""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square,maze"); from allen_bot.env import AllenVecEnv; from allen_bot.snapshot import SnapshotPool
    envs = [AllenVecEnv(num_envs=32, edge_input=t, **KW) for t in (True, False)]; env = envs[0]; arch = dict(obs_dim=env.obs_dim, menu=True, rel=True, true=True, lstm=16)
    torch.manual_seed(1); told = AllenPolicy(edge=True, **arch); plain = AllenPolicy(**arch)
    for e in envs:
        torch.manual_seed(5); e.pool, e.snapshot_prob = SnapshotPool(None, "cpu", seed=1), 1.; e.pool.add_net(told); e.pool.add_net(plain)
        for i in range(32): e._draw_opponents(i)
        e._refresh_features(np.ones(e.num_agents, bool))
    heard, was = [], env.pool._true_inputs
    def listen(env_, feat, own, base, raw, ai, tru, *a): was(env_, feat, own, base, raw, ai, tru, *a); heard.append((feat.copy(), env_.snap_idx[:, 1].copy(), tru.copy(), raw.copy()))
    env.pool._true_inputs = listen; seen = 0; r = np.random.default_rng(0); keep = np.delete(np.arange(env.obs_dim), np.arange(EDGE_AT, EDGE_AT + EDGE_W)); n = 0
    from allen_bot.edges import put_edges
    from allen_bot.livemap import LiveMap
    for t in range(400):
        o = env.learner_obs().copy(); np.testing.assert_array_equal(o[:, keep], envs[1].learner_obs()[:, keep]); seen += (o[:, HERE] > 0).sum(0)
        x = np.stack([r.integers(0, 53, 32)] + [np.zeros(32, np.int64)] * 3, -1); side, ai = env.oob_side[:, 1:2].reshape(32, -1).copy(), env.get_arena_indices().copy(); mw, _, pb = (np.array(q) for q in env.vec.get_map_dynamic())
        for e in envs: torch.manual_seed(t); e.step(x); e.pop_infos()
        f, who, tru, raw = heard[-1]; k = np.nonzero(tru & (who == 0))[0]; assert (f[tru & (who == 1)][:, HERE] == 0).all()
        g = f[k].copy(); g[:, HERE] = 7; put_edges(g, raw[k], side[k], LiveMap(env.arena_infos, 32).sync(ai, mw, pb), k, env.arena_wh[ai[k]], env.arena_centers[ai[k]], env.free_border[ai[k]]) if t % 40 == 0 else None
        if t % 40 == 0: np.testing.assert_allclose(g[:, HERE], f[k][:, HERE], atol=.13); n += len(k)
    assert n > 50 and (seen > 50).all(), (n, seen)
    with pytest.raises(ValueError): AllenVecEnv(num_envs=4, edge_input=True, **{**KW, "menu": False})


def test_the_quick_exam_and_a_match_see_the_same(tmp_path):
    from allen_bot import field_eval, quickexam as Q, submission_v2 as S
    from allen_bot.test_quickexam import FULL, RECIPE
    from bfu_sim.scoring import DeathMatchScore
    from tournament.backends import SimBackend
    who = {}
    for name, seed, edge in (("a", 1, True), ("b", 2, True), ("deaf", 1, False)):
        torch.manual_seed(seed); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, "edge": edge}).eval()
        with torch.no_grad():
            torch.nn.init.normal_(p.actor_enc.core.out.weight, std=.1)
            if edge: p.actor_enc.trunk[0].weight[:, -EDGE_W:].normal_(std=2.)
            torch.manual_seed(seed + 9)
            for h in p.actor_heads: h.weight.normal_(std=.3)
        torch.save(p.state_dict(), tmp_path / f"{name}.pt"); S.export(str(tmp_path / f"{name}.pt"), str(tmp_path / f"{name}.npz")); who[name] = ("net", str(tmp_path / f"{name}.npz"), False)
    be = SimBackend(record_replays=False); bots = {(s, x): field_eval._make(who[x][1], 0, False) for s in (0, 1) for x in who}; got = {}
    for me in ("a", "deaf"):
        jobs = [(me, "b", k, 4000 + 7 * k) for k in range(12)]; it = iter(jobs); got[me] = {j[2]: (w, t) for j, w, _, t in Q.Table(who, 5, False).play(lambda: next(it, None))}
        for a, b, k, seed in jobs[:6] if me == "a" else jobs[:2]:
            pair = [bots[0, a], bots[1, b]]; pair[0].seed, pair[1].seed = seed, seed + 101; r = be.play_round(pair if k % 2 == 0 else pair[::-1], Q.MAPS[(k // 2) % 6], seed, scorer=DeathMatchScore(2, 1000))
            assert got[me][k] == (r.winner_seat, r.ticks), (me, k)
    assert got["a"] != got["deaf"]  # it listens
