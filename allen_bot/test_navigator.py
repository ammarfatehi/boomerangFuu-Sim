"""D286: one auto router, one navigator, one input: the router in the repo is the one that was tested, a bot hears only the way, and the same way in training, as a pool opponent, in the quick exam and in a match."""
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from allen_bot import goals as G
from allen_bot.autorouter import FILE, READS, SHARP, AutoRouter, the_router
from allen_bot.edges import EDGE_W
from allen_bot.navigator import NAV_AT, NAV_W, Navigator
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_nav
from allen_bot.recall import GOAL_W
from allen_bot.test_shield import KW
from allen_bot.test_widen import nets, play
from allen_bot.widen import add_nav

HERE = slice(NAV_AT, NAV_AT + NAV_W)


def looks(monkeypatch, n=32, steps=60, **kw):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square,maze"); from allen_bot.env import AllenVecEnv
    env = AllenVecEnv(num_envs=n, nav_input=True, **{**KW, **kw}); r = np.random.default_rng(0)
    for t in range(steps):
        yield env, env.learner_obs().copy()
        env.step(np.stack([r.integers(0, 53, n)] + [np.zeros(n, np.int64)] * 3, -1)); env.pop_infos()


def test_there_is_one_router_and_nobody_carries_a_copy():
    assert FILE.exists() and the_router() is the_router()
    files = subprocess.run(["git", "ls-files", "*.npz"], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.split()
    assert not files or [f for f in files if "router" in f] == [FILE.name]
    sd = add_nav(nets()[0].state_dict()); assert not [k for k in sd if "router" in k or "goals" in k]


def test_numpy_and_rust_and_torch_rate_the_same(monkeypatch):
    """the router in Rust, in numpy (a tournament without our code) and as torch had it"""
    from allen_bot import fastbot
    fast = the_router(); slow = AutoRouter(); slow.net = None; seen, places = [], []
    for env, o in looks(monkeypatch, 8, 12):
        seen.append(o); g = env.navigator.goals; p = np.zeros((8, GOAL_W), np.float32); p[:, :4 * G.N_GOALS] = np.random.default_rng(1).random((8, 4 * G.N_GOALS)); p[:, 0] = 1; places.append(p)
    a, b = np.concatenate(seen), np.concatenate(places); x, y = fast.rate(a, b), slow.rate(a, b); np.testing.assert_allclose(x, y, atol=2e-4); assert x.shape == (len(a), G.N_GOALS) and x.std() > 1e-3
    p = AllenPolicy(obs_dim=READS + GOAL_W, menu=True, true=True, lock=True, rel="actor_enc.rel" in fast.b.w, goals=True, router=True, lstm=16, hidden=fast.b.w["actor_heads.0.bias"].shape[0] and fast.b._lin and len(fast.b.w[fast.b._trunk[-1] + ".bias"]), seer=len(fast.b.w["actor_enc.seer.b0"]) if fast.b.seer else 0).actor_enc.router.eval()
    raw = np.load(FILE); p.enc.load_state_dict({k[10:]: torch.from_numpy(raw[k]) for k in raw.files if k.startswith("actor_enc.")}); p.head.load_state_dict({k: torch.from_numpy(raw["actor_heads.0." + k]) for k in ("weight", "bias")})
    with torch.no_grad(): np.testing.assert_allclose(x, p.head(p.enc(torch.from_numpy(np.concatenate([a[:, :READS], b], 1)))).numpy(), atol=2e-4)
    assert fastbot.available() == (fast.net is not None)


def test_a_bot_hears_the_way_to_the_place_the_router_names_and_not_which_it_is(monkeypatch):
    """Every place in turn from a router that always says that one: the seven numbers are those of goals.py for it, and he is paid for walking there."""
    class Says:
        def pick(self, seen, places): self.places = places.copy(); there = places[:, 4 * self.k] > .5; return np.where(there, self.k, G.CENTER)
    s = Says(); s.k = 0; n = np.zeros(G.N_GOALS, int); paid = []
    monkeypatch.setattr("allen_bot.navigator.the_router", lambda: s)
    for t, (env, o) in enumerate(looks(monkeypatch, 24, 130)):
        on = env.alive.reshape(-1); at = env.navigator.goals.goal[on]; h = o[on][:, HERE]; each = s.places[:, :4 * G.N_GOALS].reshape(-1, G.N_GOALS, 4)[np.arange(on.sum()), at]
        np.testing.assert_array_equal(h[:, :4], each); np.testing.assert_array_equal(h[:, 6], s.places[np.arange(on.sum()), G.FIT + at]); assert (h[:, 0] == 1).all() and set(np.unique(h[:, 4:6])) <= {0, 1}
        n += np.bincount(at, minlength=G.N_GOALS); assert (np.abs(np.hypot(h[:, 1], h[:, 2])) < 1.01).all(); paid.append(env.walk_pay.copy()); s.k = t // 10
    assert (n > 0).sum() >= G.N_GOALS - 2 and np.abs(paid).max() > .2 and np.abs(paid).max() <= 1, n


def test_who_follows_the_way_gets_there(monkeypatch):
    """Walking where the input points brings him nearer, and that is what is paid"""
    from allen_bot.menu import KIND
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square,maze"); from allen_bot.env import AllenVecEnv
    pay = {}
    for follow in (True, False):
        env = AllenVecEnv(num_envs=32, nav_input=True, **KW); r = np.random.default_rng(2); got = []
        for t in range(150):
            h = env.learner_obs()[:, HERE]; a = np.round(np.arctan2(h[:, 2], h[:, 1]) / (2 * np.pi / 16)).astype(int) % 16 if follow else r.integers(0, 16, 32)
            on = env.alive.reshape(-1).copy(); env.step(np.stack([a] + [np.zeros(32, np.int64)] * 3, -1)); env.pop_infos(); got += env.walk_pay[on].tolist()
        pay[follow] = np.mean(got)
    assert pay[True] > .3 and pay[True] > 3 * abs(pay[False]), pay


def test_a_taught_net_plays_as_before_until_it_learns():
    a, _, obs, priv = nets(); sd = a.state_dict(); w = add_nav(sd); assert ckpt_has_nav(w) and arch_from_state_dict(w)["nav"] and not ckpt_has_nav(sd)
    b = AllenPolicy.from_checkpoint(w, obs_dim=obs, critic_priv_dim=priv).eval(); b.load_state_dict(w, strict=True); X = torch.randn(8, 6, obs); X[..., NAV_AT - 1 - EDGE_W] = 0; Y = X.clone(); Y[..., HERE] = 1  # he is not there, as in a duel
    with torch.no_grad(): assert torch.allclose(play(a, X, 16), play(b, X, 16), atol=1e-5) and torch.equal(play(b, X, 16), play(b, Y, 16))
    L = play(b, Y, 16); L[L > -1e6].pow(2).mean().backward(); assert b.actor_enc.trunk[0].weight.grad[:, -NAV_W:].abs().max(0).values.min() > 0
    with pytest.raises(ValueError): add_nav(w)


def test_training_and_the_pool_are_told_the_same(monkeypatch):
    """The pool's opponents hear what a navigator of their own, asked beside it, says for the same inputs; whoever has no such input gets 0; and nothing else changes for anybody."""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square,maze"); from allen_bot.env import AllenVecEnv; from allen_bot.snapshot import SnapshotPool
    envs = [AllenVecEnv(num_envs=32, nav_input=t, **KW) for t in (True, False)]; env = envs[0]; arch = dict(obs_dim=env.obs_dim, menu=True, rel=True, true=True, lstm=16)
    torch.manual_seed(1); told = AllenPolicy(nav=True, **arch); plain = AllenPolicy(**arch)
    for e in envs:
        torch.manual_seed(5); e.pool, e.snapshot_prob = SnapshotPool(None, "cpu", seed=1), 1.; e.pool.add_net(told); e.pool.add_net(plain)
        for i in range(32): e._draw_opponents(i)
        e._refresh_features(np.ones(e.num_agents, bool))
    heard, was, beside = [], env.pool._true_inputs, Navigator(env.arena_infos, 32)
    def listen(env_, feat, own, base, raw, ai, tru, reset, *a):
        first = env.pool.nav is None; was(env_, feat, own, base, raw, ai, tru, reset, *a); who = env_.snap_idx[:, 1].copy(); g = feat.copy(); g[:, HERE] = 0
        beside.put(g, tru & (who == 0), ai, env.arena_wh[ai], env.arena_centers[ai], env.oob_side[:, 1:2].reshape(32, -1), [np.array(x) for x in env.vec.get_map_dynamic()], np.ones(32, bool) if first else reset, env.pool.live_map)
        heard.append((feat.copy(), g, who, tru.copy()))
    env.pool._true_inputs = listen; r = np.random.default_rng(0); keep = np.delete(np.arange(env.obs_dim), np.arange(NAV_AT, NAV_AT + NAV_W)); n = 0
    for t in range(250):
        np.testing.assert_array_equal(env.learner_obs()[:, keep], envs[1].learner_obs()[:, keep])
        x = np.stack([r.integers(0, 53, 32)] + [np.zeros(32, np.int64)] * 3, -1)
        for e in envs: torch.manual_seed(t); e.step(x); e.pop_infos()
        f, g, who, tru = heard[-1]; assert (f[tru & (who == 1)][:, HERE] == 0).all(); k = tru & (who == 0); np.testing.assert_array_equal(f[k], g[k]); assert (f[k][:, NAV_AT] == 1).all(); n += k.sum()
    assert n > 500
    for bad in ({"menu": False}, {"goals": True}):
        with pytest.raises(ValueError): AllenVecEnv(num_envs=4, nav_input=True, **{**KW, **bad})


def test_the_quick_exam_and_a_match_see_the_same(tmp_path):
    from allen_bot import field_eval, quickexam as Q, submission_v2 as S
    from allen_bot.test_quickexam import FULL, RECIPE
    from bfu_sim.scoring import DeathMatchScore
    from tournament.backends import SimBackend
    who = {}
    for name, seed, nav in (("a", 1, True), ("b", 2, True), ("deaf", 1, False)):
        torch.manual_seed(seed); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, "nav": nav}).eval()
        with torch.no_grad():
            torch.nn.init.normal_(p.actor_enc.core.out.weight, std=.1)
            if nav: p.actor_enc.trunk[0].weight[:, -NAV_W:].normal_(std=2.)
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


def test_a_match_makes_the_navigators_tables_before_the_first_decision(tmp_path, monkeypatch):
    """The Rust part takes up to 148 ms: at the start of the round, not in a decision (fastbot.Fast.round)"""
    from allen_bot import field_eval, goals as G, navigator as N, submission_v2 as S
    from allen_bot.test_quickexam import FULL, RECIPE
    from bfu_sim.scoring import DeathMatchScore
    from tournament.backends import SimBackend
    torch.manual_seed(1); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, "nav": True, "route": True}).eval(); torch.save(p.state_dict(), tmp_path / "a.pt"); S.export(str(tmp_path / "a.pt"), str(tmp_path / "a.npz"))
    ready, put = [], N.Navigator.put; monkeypatch.setenv("ALLEN_BOT_NUMPY", "0")
    monkeypatch.setattr(G, "_tables", {}); monkeypatch.setattr(N.Navigator, "put", lambda self, *a: (ready.append(hasattr(self.goals.t[0], "_core")), put(self, *a))[1])
    SimBackend(record_replays=False).play_round([field_eval._make(str(tmp_path / "a.npz"), s, False) for s in (0, 1)], "rooms", 5, scorer=DeathMatchScore(2, 60))
    assert ready and all(ready)


def test_the_checks_know_the_input_and_see_who_listens(tmp_path, monkeypatch):
    from allen_bot.preflight import GROUPS, input_use, parse_train
    from allen_bot.standard import INPUTS
    from allen_bot.test_quickexam import FULL, RECIPE
    assert "--nav-input" in INPUTS and parse_train(["--nav-input"])["inputs"] == ["--nav-input"] and "--nav-input" in GROUPS
    use = []; monkeypatch.setenv("ALLEN_ARENAS", "rooms")
    for std in (0.0, 3.0):
        torch.manual_seed(1); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, "nav": True}).eval()
        with torch.no_grad(): p.actor_enc.trunk[0].weight[:, -NAV_W:].normal_(std=std) if std else p.actor_enc.trunk[0].weight[:, -NAV_W:].zero_()
        torch.save(p.state_dict(), tmp_path / "a.pt"); use.append(input_use(str(tmp_path / "a.pt"), "--nav-input", N=8, steps=40))
    assert use[0] == 0 < use[1]
