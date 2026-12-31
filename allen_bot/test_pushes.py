"""D262: who is thrown into water or over the border if we clash, the same in training, as a pool opponent, in the quick exam and in a match; and the pay for such kills."""
import numpy as np
import pytest
import torch

from allen_bot import features as F
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_push
from allen_bot.pushes import PUSH_AT, THE_OTHER, danger, free_border, push_numbers
from allen_bot.test_shield import KW
from allen_bot.test_widen import nets, play
from allen_bot.widen import add_push


@pytest.fixture
def two_maps(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square")
    from allen_bot.env import AllenVecEnv
    from allen_bot.livemap import LiveMap
    I = AllenVecEnv(num_envs=2, **KW).arena_infos

    def ask(a, me, foe, border=None, lo=None, hi=None):
        """places from the middle of map a -> the eight numbers"""
        w = LiveMap(I, 1); w.ai[:] = a; w.st = w.st; mw = np.zeros((1, w.n_mw, 2), np.float32); w.ai[:] = -1; w.sync(np.array([a]), w.home[[a]] if len(w.home) else mw, np.zeros((1, w.n_pr)))
        c, h = np.array([I[a]["center"]], np.float32), np.array([I[a]["size"]], np.float32) / 2; p = lambda x: c + np.array([x], np.float32)
        return push_numbers(w, np.zeros(1, int), p(me), p(foe), np.ones(1, bool), c - h if lo is None else p(lo), c + h if hi is None else p(hi), np.array([not free_border(I)[a] if border is None else border]))[0].round(2).tolist()
    return ask


def test_where_a_clash_would_throw_us(two_maps):
    ask = two_maps; assert danger(np.array([0, 3, 6, 9.])).tolist() == [1, .5, 0, 0]
    # Rooms: a pool from x -13.2 to -7.5, y -2.2 to 2
    x = ask(0, (-4, 0), (-6.5, 0)); assert x[1] > .3 and x[3:] == [0] * 5; y = ask(0, (-6.5, 0), (-4, 0)); assert [y[i] for i in THE_OTHER] == x  # him, then me, with the back to it
    assert ask(0, (1, 0), (-1, 0)) == [0] * 8  # too far for a clash to reach
    up, down = ask(0, (-6, 4), (-8.5, 4)), ask(0, (-6, -4), (-8.5, -4)); assert up[1] == down[1] == 0 and up[0] > .1 and up[2] == 0 and down[2] > .1 and down[0] == 0  # he flies to -x: the pool below him is on his left, above him on his right
    # Square: outside is a cliff, so the border itself says nothing until the zone shrinks; then it is a border like any other
    x = ask(1, (-9, -8), (-9, -10.5)); assert x[1] > .3 and x[6:] == [0, 0]; assert ask(1, (11, 3), (13.5, 3))[1] == 0  # a post stands there
    x = ask(1, (0, 3), (2, 3), True, (-9, -9), (4, 12)); assert x[6] > .3 and x[7] == 0; y = ask(1, (2, 3), (0, 3), True, (-9, -9), (4, 12)); assert [y[i] for i in THE_OTHER][6:] == x[6:]
    y = ask(1, (0, 3), (2, 3), True, (-9, -9), (5, 12)); assert 0 < y[6] < x[6]  # further away
    assert ask(1, (0, 3), (6, 3), True, (-9, -9), (2, 12))[6] == 1  # he stands outside already


def test_a_wall_in_between_saves_him(two_maps, monkeypatch):
    from allen_bot.livemap import LiveMap
    ask = two_maps; R = np.random.default_rng(0); at = [(f, f - 2 * np.array([np.cos(a), np.sin(a)])) for f, a in ((R.uniform((-15, -13), (15, 13)), R.uniform(0, 6.283)) for _ in range(400))]
    real = np.array([sum(ask(0, m, f)[:3]) for f, m in at]); cast = LiveMap.cast; monkeypatch.setattr(LiveMap, "cast", lambda s, r, *a: (np.zeros(len(r), bool), *cast(s, r, *a)[1:])); open_ = np.array([sum(ask(0, m, f)[:3]) for f, m in at])
    assert (real <= open_).all() and (real > 0).sum() > 15 and ((real == 0) & (open_ > 0)).sum() > 3


def test_a_taught_net_plays_as_before_until_it_learns():
    a, _, obs, priv = nets(); sd = a.state_dict(); w = add_push(sd); assert ckpt_has_push(w) and arch_from_state_dict(w)["push"] and not ckpt_has_push(sd)
    b = AllenPolicy.from_checkpoint(w, obs_dim=obs, critic_priv_dim=priv).eval(); b.load_state_dict(w, strict=True)
    X, P = torch.randn(8, 6, obs), torch.randn(6, priv); X[..., PUSH_AT] = 0; Y = X.clone(); Y[..., PUSH_AT] = 1
    with torch.no_grad(): assert torch.equal(play(a, X, 16), play(b, X, 16)) and torch.equal(play(b, X, 16), play(b, Y, 16)) and torch.equal(a.get_value(X[0], P), b.get_value(Y[0], P))
    L = play(b, Y, 16); (L[L > -1e6].pow(2).mean() + b.get_value(Y[0], P).pow(2).mean()).backward()
    assert all(e.self_enc[0].weight.grad[:, PUSH_AT].abs().max(0).values.min() > 0 for e in (b.actor_enc, b.critic_enc))
    with pytest.raises(ValueError): add_push(w)


def test_training_and_the_pool_are_told_the_same(monkeypatch):
    """The clash is halfway between us, so what my enemy hears is what I hear with the sides changed. And nothing else changes."""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square,maze")
    from allen_bot.env import AllenVecEnv
    from allen_bot.snapshot import SnapshotPool
    envs = [AllenVecEnv(num_envs=48, push_input=t, **KW) for t in (True, False)]; env = envs[0]
    arch = dict(obs_dim=env.obs_dim, menu=True, rel=True, true=True, lstm=16); torch.manual_seed(1); told = AllenPolicy(push=True, **arch); plain = AllenPolicy(**arch)
    for e in envs:
        torch.manual_seed(5); e.pool, e.snapshot_prob = SnapshotPool(None, "cpu", seed=1), 1.; e.pool.add_net(told); e.pool.add_net(plain)
        for i in range(48): e._draw_opponents(i)
        e._refresh_features(np.ones(e.num_agents, bool))
    heard, was = [], env.pool._true_inputs
    def listen(env_, feat, own, base, raw, ai, tru, *a): was(env_, feat, own, base, raw, ai, tru, *a); heard.append((feat[:, PUSH_AT].copy(), env_.snap_idx[:, 1].copy(), tru.copy()))
    env.pool._true_inputs = listen; seen = np.zeros(8); same = off = 0; r = np.random.default_rng(0); keep = np.delete(np.arange(env.obs_dim), PUSH_AT)
    for t in range(700):
        o = env.learner_obs().copy(); both = env.alive[:, :2].all(1) & (np.abs(env.obs[:, :2, :2]) < 1.45).all((1, 2))  # further outside, one is told no true place of one's own
        np.testing.assert_array_equal(o[:, keep], envs[1].learner_obs()[:, keep]); seen += (o[:, PUSH_AT] > 0).sum(0)
        x = np.stack([r.integers(0, 53, 48)] + [np.zeros(48, np.int64)] * 3, -1)
        for e in envs: torch.manual_seed(t); e.step(x); e.pop_infos()
        v, who, tru = heard[-1]; ok = tru & (who == 0) & both; same += ok.sum(); w = np.abs(v[ok] - o[ok][:, PUSH_AT][:, THE_OTHER]); assert w.max(initial=0) < .1; off += (w > 1e-4).any(1).sum()  # a place told to him and to me differs in the last digit: now and then one step
    assert same > 1000 and off < .02 * same and (seen > 20).all(), (same, seen)
    for bad in (dict(true_inputs=False), dict(menu=False), dict(ready_inputs=True)):
        with pytest.raises(ValueError): AllenVecEnv(num_envs=4, push_input=True, **{**KW, **bad})


def test_the_quick_exam_and_a_match_see_the_same(tmp_path):
    from allen_bot import field_eval, quickexam as Q, submission_v2 as S
    from allen_bot.test_quickexam import FULL, RECIPE
    from bfu_sim.scoring import DeathMatchScore
    from tournament.backends import SimBackend
    who = {}
    for name, seed, push in (("a", 1, True), ("b", 2, True), ("deaf", 1, False)):
        torch.manual_seed(seed); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, "push": push}).eval()
        with torch.no_grad():
            torch.nn.init.normal_(p.actor_enc.core.out.weight, std=.1); p.actor_enc.self_enc[0].weight[:, PUSH_AT].normal_(std=2.)
            for h in p.actor_heads: h.weight.normal_(std=.3)
        torch.save(p.state_dict(), tmp_path / f"{name}.pt"); S.export(str(tmp_path / f"{name}.pt"), str(tmp_path / f"{name}.npz")); who[name] = ("net", str(tmp_path / f"{name}.npz"), False)
    be = SimBackend(record_replays=False); bots = {(s, x): field_eval._make(who[x][1], 0, False) for s in (0, 1) for x in who}; got = {}
    for me in ("a", "deaf"):
        jobs = [(me, "b", k, 4000 + 7 * k) for k in range(12)]; it = iter(jobs); got[me] = {j[2]: (w, t) for j, w, _, t in Q.Table(who, 5, False).play(lambda: next(it, None))}
        for a, b, k, seed in jobs[:6] if me == "a" else jobs[:2]:
            pair = [bots[0, a], bots[1, b]]; pair[0].seed, pair[1].seed = seed, seed + 101; r = be.play_round(pair if k % 2 == 0 else pair[::-1], Q.MAPS[(k // 2) % 6], seed, scorer=DeathMatchScore(2, 1000))
            assert got[me][k] == (r.winner_seat, r.ticks), (me, k)
    assert got["a"] != got["deaf"]  # it listens


def test_only_a_fall_or_the_border_pays(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square"); from allen_bot.env import AllenVecEnv
    e = AllenVecEnv(num_envs=7, bias=dict(fall_kill=1.0), **KW); on, fin = np.ones(7, bool), np.zeros(7, bool); wh = np.full((7, 2), 20.0, np.float32); obs = np.zeros_like(e.obs); e._oob_side_next = np.zeros_like(e.oob_side)
    obs[:, 1, 12] = [1, 0, 0, 1, 1, 0, 0]; e._oob_side_next[:, 1, 5] = [0, 1, 0, 0, 0, 1, 0]; stats = np.zeros((7, 6, 32), np.float32); up = np.ones((7, 6), bool)
    assert e._bias_pay(stats, obs, up, np.ones((7, 1), bool), on, wh, fin).sum() == 0  # nobody died yet
    stats[:, 0, 0] = 1; stats[:, 1, 3] = 1; stats[3, 0, 0] = 0; stats[4, 1, 3], stats[4, 1, 5] = 0, 1; stats[5, 1, 3], stats[5, 1, 4] = 0, 1; stats[6, 1, 3], stats[6, 0, 3] = 0, 1
    # fell, outside, crushed by a gate, fell but not my kill, falling when my disc hit him, the zone, I died of it
    assert e._bias_pay(stats, np.zeros_like(obs), up, np.ones((7, 1), bool), on, wh, ~fin)[:, 0].tolist() == [1, 1, 0, 0, 0, 0, 0] and not e._off.any()


def test_every_new_net_is_told(tmp_path):
    from allen_bot.policy import ckpt_has_push
    from allen_bot.pushdefault import told
    ok = ["--true-inputs", "--menu"]; a, _ = told(ok + ["--seed", "1"], str(tmp_path)); assert a[-1] == "--push-input" and told(a, str(tmp_path))[0] == a
    for x in (["--menu"], ["--true-inputs"], ok + ["--ready-inputs"], ok + ["--no-history"]): b, say = told(list(x), str(tmp_path)); assert b == x and "NOT" in say
    sd = nets()[0].state_dict(); old = tmp_path / "old.pt"; torch.save(sd, old)
    b, _ = told(ok + ["--init", str(old), "--seed", "1"], str(tmp_path)); new = b[b.index("--init") + 1]; assert b[-1] == "--push-input" and new != str(old) and ckpt_has_push(torch.load(new, weights_only=True)) and not ckpt_has_push(torch.load(old, weights_only=True))
    c, _ = told(ok + ["--init", new], str(tmp_path)); assert c[c.index("--init") + 1] == new
