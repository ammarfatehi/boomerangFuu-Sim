"""D87: a restored moment is the same game: replaying the same buttons gives the same round, bit for bit."""
import copy

import numpy as np
import pytest
import torch

from allen_bot.env import AllenVecEnv
from allen_bot.policy import AllenPolicy
from allen_bot.snapshot import SnapshotPool, pool_member


@pytest.fixture(autouse=True)
def _maps(monkeypatch):
    # the event maps: on many of the other 73 a random player dies within a second or two and there is little to replay
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")


def _env(opp, n=12, seed=5, **kw):
    env = AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, seed=seed, obs_version=2, frame_skip=2, oob_feats=True,
                      grid_feats=True, path_feats=True, **kw)
    torch.manual_seed(0)
    net = AllenPolicy(obs_dim=env.obs_dim).eval()
    pool = SnapshotPool(copy.deepcopy(net), "cpu", seed=1)
    pool.add_net(net if opp == "net" else pool_member(opp, obs_dim=env.obs_dim, device="cpu"))
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(n):
        env._draw_opponents(e)
    return env


def _acts(rng, n):
    return np.stack([rng.integers(0, 17, n), rng.integers(0, 2, n), rng.random(n) < 0.1, rng.random(n) < 0.3], -1).astype(np.int64)


NOW = dict(recall_feats=True, true_inputs=True, seat_flip=0.5)  # D199: the inputs and seats of today's recipe


@pytest.mark.parametrize("opp,kw", [("mickbot", {}), ("juker", {}), ("net", {}), ("mickbot", NOW), ("juker", NOW), ("aimbot:1.0", NOW), ("net", NOW)])
def test_restored_moment_replays_bit_for_bit(opp, kw):
    from allen_bot.midstart import MidStarts

    n, T0, T = 12, 90, 80
    env = _env(opp, n, mid_starts=1e-9, **kw)
    ms: MidStarts = env.mid
    rng = np.random.default_rng(0)
    for _ in range(T0):
        env.step(_acts(rng, n))
    # `snapshot()` belongs right before the feature refresh: catch it there
    got = {}
    orig = env._refresh_features

    def hook(reset_mask=None):
        if "s" not in got:
            got["s"] = ms.snapshot()
        return orig(reset_mask=reset_mask)

    env._refresh_features = hook
    env.step(_acts(rng, n))
    env._refresh_features = orig
    acts, first, first_priv = [_acts(rng, n) for _ in range(T)], env.learner_obs().copy(), env.privileged_obs().copy()
    dice = lambda: [(b.reset(), setattr(b, "rng", np.random.default_rng(3))) for b in env.aimbots]  # the aimed thrower's noise is one stream for all matches: same dice, same order
    dice()
    ref, done, over = [], [], ~env.alive[:, 0]  # already dead at the snapshot: that round is as good as over
    for a in acts:
        o, r, term, _, mask = env.step(a)
        over |= term
        ref.append((o.copy(), env.privileged_obs().copy(), r.copy(), term.copy(), mask.copy(), over.copy()))
        done.append(env.ended.any())
    # shuffle: env e continues from the moment of env perm[e]; also dirty the state in between
    for _ in range(25):
        env.step(_acts(rng, n))
    perm = rng.permutation(n)
    if kw:  # only into a match played from the same seat
        for side in (False, True):
            i = np.nonzero(env.seat_flip == side)[0]
            perm[i] = rng.permutation(i)
    if opp.startswith("aimbot"):
        perm = np.arange(n)
    cuts = [ms._cut(got["s"], int(p)) for p in perm]
    env.ep_ret[:] = 0
    for e in range(n):
        ms.restore(e, cuts[e])
    env._refresh_features(reset_mask=np.zeros(n, bool))
    np.testing.assert_array_equal(env.learner_obs(), first[perm])
    k = 0; dice()
    for t, (a, (o, p, r, term, mask, ov)) in enumerate(zip(acts, ref)):
        if opp.startswith("aimbot") and any(done[:t]):
            break  # the round after that is another one, and draws other dice for everybody
        o2, r2, term2, _, mask2 = env.step(a[perm])
        live = ~ov[perm]  # up to the end of that round; the next round is a new one on purpose
        np.testing.assert_array_equal(o2[live], o[perm][live])
        np.testing.assert_allclose(r2[live], r[perm][live], atol=1e-6)
        np.testing.assert_array_equal(mask2[live], mask[perm][live])
        k += int(live.sum())
    assert k > (100 if opp.startswith("aimbot") else n * T * 0.5), "most rounds ended too early to prove much"


def test_moments_are_collected_and_used():
    env = _env("mickbot", 24, mid_starts=0.7)
    rng = np.random.default_rng(1)
    infos = []
    for _ in range(1600):
        obs, r, *_ = env.step(_acts(rng, 24))
        assert np.isfinite(obs).all() and np.isfinite(r).all()
        infos += env.pop_infos()
    mid = [i for i in infos if i["mid"]]
    full = [i for i in infos if not i["mid"]]
    assert len(mid) > 30 and len(full) > 10
    assert {i["mid"] for i in mid} >= {"death"}
    assert not [i for i in mid if i["start_tick"] <= 0]
    assert not [i for i in full if i["start_tick"] != 0]
    d = [m for m in env.mid.buf["death"]]
    assert all(m["uses"] < 12 and not (m["uses"] >= 4 and m["wins"] in (0, m["uses"])) for m in d)
    assert np.mean([i["ticks"] - i["start_tick"] for i in mid]) < np.mean([i["ticks"] for i in full])


def test_todays_recipe_starts_from_the_same_seat_only():
    env = _env("juker", 24, mid_starts=0.7, mid_mix=(1.0, 0.0, 0.0), mid_lag=(1.0, 4.0), mid_temp=2.0, mid_temp_lag=4.0, **NOW)
    rng, n, hot = np.random.default_rng(1), 0, 0
    for _ in range(1500):
        env.step(_acts(rng, 24)); hot += int((env.decision_temp() == 2.0).sum())
        for e, m in enumerate(env.mid.cur):
            if m is not None:
                n += 1; assert m["flip"] == bool(env.seat_flip[e])
    lags = [m["lag"] for m in env.mid.buf["death"]]
    assert n > 200 and hot > 200 and min(lags) >= 1.0 - 1e-6 and {m["flip"] for m in env.mid.buf["death"]} == {False, True}


def test_off_by_default_changes_nothing():
    a, b = _env("mickbot", 8), _env("mickbot", 8, mid_starts=1e-12)
    r1, r2 = np.random.default_rng(2), np.random.default_rng(2)
    for _ in range(300):
        x, y = a.step(_acts(r1, 8)), b.step(_acts(r2, 8))
        for u, v in zip(x, y):
            np.testing.assert_array_equal(u, v)


def test_temperature_is_applied_where_asked_and_stays_on_policy():
    """Hot rows are sampled, scored and updated at the same temperature: with unchanged weights the update sees zero KL."""
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.train_ppo import ppo_update

    kw = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True,
              mid_starts=0.9, mid_mix=(1.0, 0.0, 0.0), mid_lag=(0.5, 1.2), mid_temp=2.0)
    T, env = 300, ParallelAllenEnv(workers=2, num_envs=24, seed=5, **kw)
    try:
        torch.manual_seed(0)
        pol = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim).eval()
        with torch.no_grad():
            for h in pol.actor_heads:
                h.weight.mul_(60.0)  # a peaked policy, so a wrong temperature shows
        env.setup_rollouts(T)
        for _ in range(3):
            roll, _t = env.rollout(pol.actor_state_dict())
        hot = roll["temp"] == 2.0
        assert set(np.unique(roll["temp"])) == {1.0, 2.0} and 0.005 < hot.mean() < 0.7, hot.mean()
        f = {k: torch.from_numpy(np.array(roll[k][:T])) for k in ("obs", "priv", "act", "temp", "mask")}
        B = env.num_agents
        flat = lambda x: x.reshape((T * B,) + tuple(x.shape[2:]))
        with torch.no_grad():
            _, lp, _, v = pol.get_action_and_value(flat(f["obs"]), action=flat(f["act"]), priv=flat(f["priv"]), temp=flat(f["temp"]))
        opts = lambda: (torch.optim.SGD(pol.actor_parameters(), lr=0.0), torch.optim.SGD(pol.critic_parameters(), lr=0.0))
        run = lambda t: ppo_update(pol, *opts(), f["obs"], f["act"], lp.reshape(T, B), torch.randn(T, B), v.reshape(T, B), f["mask"],
                                   b_priv=f["priv"], update_epochs=1, critic_extra_epochs=0, b_temp=t)["approx_kl"]
        assert abs(run(f["temp"])) < 1e-6
        assert run(None) > 1e-4, "ignoring the temperature must show up as KL"
    finally:
        env.close()


def test_forced_presses_only_before_a_replayed_death_and_on_policy():
    """D118: a net that never dashes or slashes does so in the marked decisions only, at about the forced chance, and the
    update scores them the same way (unchanged weights: zero KL)."""
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.train_ppo import ppo_update

    kw = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True,
              mid_starts=0.9, mid_mix=(1.0, 0.0, 0.0), mid_lag=(0.5, 1.2), mid_press=0.1)
    T, env = 300, ParallelAllenEnv(workers=2, num_envs=24, seed=5, **kw)
    try:
        torch.manual_seed(0)
        pol = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim).eval()
        with torch.no_grad():
            for k in (2, 3):
                pol.actor_heads[k].bias.copy_(torch.tensor([30.0, -30.0]))
        env.setup_rollouts(T)
        for _ in range(3):
            roll, _t = env.rollout(pol.actor_state_dict())
        f = {k: torch.from_numpy(np.array(roll[k][:T])) for k in ("obs", "priv", "act", "press", "mask")}
        hot, act = roll["press"][:T] > 0, np.array(roll["act"][:T])
        assert set(np.unique(roll["press"])) == {0.0, np.float32(0.1)} and 0.005 < hot.mean() < 0.7, hot.mean()
        assert act[~hot][:, 2:].sum() == 0
        assert 0.05 < act[hot][:, 2:].mean() < 0.15, act[hot][:, 2:].mean()
        B = env.num_agents
        flat = lambda x: x.reshape((T * B,) + tuple(x.shape[2:]))
        with torch.no_grad():
            _, lp, _, v = pol.get_action_and_value(flat(f["obs"]), action=flat(f["act"]), priv=flat(f["priv"]), press=flat(f["press"]))
        opts = lambda: (torch.optim.SGD(pol.actor_parameters(), lr=0.0), torch.optim.SGD(pol.critic_parameters(), lr=0.0))
        run = lambda p: ppo_update(pol, *opts(), f["obs"], f["act"], lp.reshape(T, B), torch.randn(T, B), v.reshape(T, B), f["mask"],
                                   b_priv=f["priv"], update_epochs=1, critic_extra_epochs=0, b_press=p)["approx_kl"]
        assert abs(run(f["press"])) < 1e-6
        assert run(None) > 1e-4, "ignoring the forced presses must show up as KL"
    finally:
        env.close()


def test_death_starts_respect_the_lag_window():
    env = _env("mickbot", 24, mid_starts=0.5, mid_lag=(1.0, 2.0))
    rng = np.random.default_rng(1)
    lags = []
    for _ in range(1200):
        env.step(_acts(rng, 24))
        lags += [m["lag"] for m in env.mid.buf["death"]]
    assert len(lags) > 50 and min(lags) >= 1.0 - 1e-6 and max(lags) <= 2.0 + 0.11
    assert (env.decision_temp() == 1.0).all(), "no temperature unless asked for"


def test_drills_can_be_switched_on_and_off():
    env = _env("mickbot", 24, mid_starts=0.8)
    rng, seen = np.random.default_rng(1), []
    for share in (0.0, 0.8, 0.0):
        env.set_mid_share(share)
        for _ in range(150):  # rounds that started before the switch finish first
            env.step(_acts(rng, 24))
        env.pop_infos()
        started = 0
        for _ in range(500):
            env.step(_acts(rng, 24))
            started += sum(bool(i["mid"]) for i in env.pop_infos())
        seen.append(started)
    assert seen[0] == 0 and seen[1] > 10 and seen[2] <= 2, seen


def test_a_net_with_memory_learns_from_these_starts_on_policy():
    """D199: menu + LSTM. A round that starts midway starts with an empty memory, in the worker and in the update; hot rows are scored at the temperature they
    were drawn with. Unchanged weights: zero KL, and leaving out the temperature shows."""
    from allen_bot.lstm import Replay
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.train_ppo import joint_logp_entropy, ppo_update

    kw = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, menu=True, **NOW,
              mid_starts=0.9, mid_mix=(1.0, 0.0, 0.0), mid_lag=(1.0, 4.0), mid_temp=2.0, mid_temp_lag=4.0)
    T, env = 16, ParallelAllenEnv(workers=2, num_envs=24, seed=5, **kw)
    try:
        torch.manual_seed(0)
        pol = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, menu=True, rel=True, true=True, lstm=32).eval()
        with torch.no_grad():
            pol.actor_heads[0].weight.mul_(60.0)
        env.setup_rollouts(T, pol.mem_w); rnn, B, hot, mid = Replay(pol, T, 48), env.num_agents, 0.0, 0
        for i in range(90):
            roll, _t = env.rollout(pol.actor_state_dict()); f = {k: torch.from_numpy(np.array(roll[k][:T])) for k in ("obs", "priv", "act", "temp", "mask")}
            rnn.add(f["obs"], roll["fresh"], torch.from_numpy(np.array(roll["state"][..., :pol.lstm]))); mid += sum(bool(x["mid"]) for x in env.pop_infos())
        hot = (f["temp"] == 2.0).float().mean().item(); flat = lambda x: x.reshape((T * B,) + tuple(x.shape[2:])); assert mid > 20 and hot > 0.05
        lp = joint_logp_entropy([torch.distributions.Categorical(logits=x / flat(f["temp"])[:, None]) for x in rnn.behaviour()], flat(f["act"]))[0]
        with torch.no_grad(): v = pol.get_value(flat(f["obs"]), priv=flat(f["priv"]))
        opts = lambda: (torch.optim.SGD(pol.actor_parameters(), lr=0.0), torch.optim.SGD(pol.critic_parameters(), lr=0.0))
        run = lambda t: ppo_update(pol, *opts(), f["obs"], f["act"], lp.reshape(T, B), torch.randn(T, B), v.reshape(T, B), f["mask"], b_priv=f["priv"], update_epochs=1,
                                   critic_extra_epochs=0, b_temp=t, rnn=rnn)["approx_kl"]
        a, b = run(f["temp"]), run(None); print("KL", a, b, "hot", hot, "rounds", mid); assert abs(a) < 1e-6 and b > 5e-5
    finally:
        env.close()


def test_the_enemy_of_the_moment_comes_back_too(monkeypatch):
    """Everything the draw of an enemy sets is put back with a saved moment, also which member of the pool it is (D243: rounds were counted for another one)."""
    from allen_bot.snapshot import pool_member
    from allen_bot.test_maptruth import pool_env
    e = pool_env(monkeypatch, True, n=12, nets=tuple(pool_member(x) for x in ("mickbot", "juker", "aimbot:1.0")), mid_starts=.3, seed=5)
    for t in range(12): e.step(np.zeros((12, 4), np.int64)); e.pop_infos()
    rows = lambda: {k: v.copy() for k, v in vars(e).items() if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == 12 and k != "start_tick"}
    was, snap, moved = rows(), e.mid.snapshot(), set()
    for i in range(12):
        for _ in range(6): e._draw_opponents(i)
        moved |= {k for k, v in rows().items() if not np.array_equal(v[i], was[k][i], equal_nan=v.dtype.kind == "f")}
        e.mid.restore(i, e.mid._cut(snap, i)); now = rows()
        for k in was: np.testing.assert_array_equal(now[k][i], was[k][i], err_msg=k)
    assert "script_idx" in moved, moved


def _until_restored(env, look, steps=900, need=8):
    """Plays on; look(e, m) right after a saved moment m was put into match e. -> how many were"""
    ms, n, real = env.mid, [0], env.mid.restore

    def restore(e, m):
        real(e, m); n[0] += 1; look(e, m)
    ms.restore = restore; rng = np.random.default_rng(1)
    for _ in range(steps):
        env.step(_acts(rng, env.N)); env.pop_infos()
        if n[0] >= need: break
    assert n[0] >= need, n


def test_what_the_extra_pay_remembers_comes_back_too():
    """--bias looks back (how long ago his last swing was, what was paid so far): in a match played on from a saved moment that is the moment's own."""
    env = _env("mickbot", 12, mid_starts=0.6, bias={"grid": 1, "kill@after_his": .2, "throw@lull": .1, "dash": -.01, "time": .02, "cap": .5}); ms, truth = env.mid, {}
    assert env.events is not None; snap, cut = ms.snapshot, ms._cut
    state = lambda: {"since": {k: v.copy() for k, v in env.events.since.items()}, "when": {k: v.copy() for k, v in (env.events.when or {}).items()}, "t": env.events.t.copy(), "his": env.events.his.copy(), "my": env.events.my.copy(), "was": env.events.was.copy(), "paid": {k: v.copy() for k, v in env._paid.items()}}

    def snapshot():
        s = snap(); truth[id(s["sim"])] = state(); s["TRUE"] = truth[id(s["sim"])]; return s

    def _cut(s, e):
        m = cut(s, e); m["TRUE"] = {k: {q: x[e].copy() for q, x in v.items()} if isinstance(v, dict) else v[e].copy() for k, v in s["TRUE"].items()}; return m
    ms.snapshot, ms._cut = snapshot, _cut; seen = []

    def look(e, m):
        now = state()
        for k, v in m["TRUE"].items():
            if isinstance(v, dict): assert all(np.array_equal(now[k][q][e], x) for q, x in v.items()), k
            else: assert np.array_equal(now[k][e], v), k
        seen.append(float(m["TRUE"]["t"]))
    _until_restored(env, look); assert max(seen) > 1.0 and "time" in env._paid


def test_an_enemy_with_a_style_keeps_it(tmp_path):
    torch.manual_seed(1); probe = _env("mickbot", 2); p = AllenPolicy(obs_dim=probe.obs_dim); torch.save(p.state_dict(), tmp_path / "s.pt")
    env = _env(f"style:{tmp_path / 's.pt'}", 12, mid_starts=0.6); ms = env.mid; snap, cut = ms.snapshot, ms._cut

    def snapshot():
        s = snap(); st = env.pool.styles; s["TRUE"] = None if st is None else ({k: v.copy() for k, v in st.p.items()}, st.t.copy(), st.late.copy()); return s

    def _cut(s, e):
        m = cut(s, e); m["TRUE"] = None if s["TRUE"] is None else ({k: v[e].copy() for k, v in s["TRUE"][0].items()}, int(s["TRUE"][1][e]), s["TRUE"][2][:, e].copy()); return m
    ms.snapshot, ms._cut = snapshot, _cut; due = {}

    def look(e, m):
        st = env.pool.styles; p, t, late = m["TRUE"]; assert all(st.p[k][e] == v for k, v in p.items()) and st.t[e] == t and np.array_equal(st.late[:, e], late); due[e] = ms.t, p
    _until_restored(env, look); had = {e: p for e, (at, p) in due.items() if at == ms.t}; assert had; env.step(_acts(np.random.default_rng(0), 12))
    for e, p in had.items():
        if not env.ended[e] and env.alive[e, 0]: assert all(env.pool.styles.p[k][e] == v for k, v in p.items())  # and the next decision draws no new one


def test_a_submitted_bot_is_not_copied():
    from types import SimpleNamespace as NS
    env = _env("mickbot", 4, mid_starts=0.5); env.pool.nets.append(NS(kind="r_somebody", spec="r_somebody:1"))
    with pytest.raises(ValueError, match="submitted"): env.mid.snapshot()


def test_how_long_a_round_was_counts_from_its_own_start():
    """The pool shares out the time (by_time) by the length of the rounds: one that began midway is as long as what was played of it."""
    env = _env("mickbot", 12, mid_starts=.6, mid_mix=(1, 0, 0)); told, real = [], []; env.pool.note_ticks = lambda k, n: told.append(int(n)); n, late = np.zeros(12, int), 0; rng = np.random.default_rng(3)
    for _ in range(900):
        env.step(_acts(rng, 12)); n += 2
        for i in env.pop_infos():
            e = i["env"]; real.append(i["ticks"] - i["start_tick"]); late += i["start_tick"] > 0; assert abs(int(n[e]) - real[-1]) <= 90, (i, n[e]); n[e] = 0
    assert late > 10 and told == real


def test_no_moment_comes_from_the_very_start_of_a_round():
    """The copy made as a round begins still has the memories of the round before; every moment used has those of its own round (D243)."""
    from allen_bot import features as F
    env = _env("mickbot", 12, mid_starts=.6, mid_mix=(1, 0, 0), mid_lag=(.05, 30.)); rng = np.random.default_rng(3); put, seen = env.mid.restore, []

    def restore(e, m): put(e, m); seen.append((env.start_tick[e], env.priv.round_tick[e], env.fe.round_t[e] * F.MAX_ROUND_S))
    env.mid.restore = restore
    for _ in range(1500): env.step(_acts(rng, 12)); env.pop_infos()
    at, mine, t = np.array(seen, float).T; assert len(at) > 30 and at.min() > 0 and np.array_equal(at, mine) and (np.abs(at / 60 - t) < .05).all()


@pytest.mark.parametrize("rust", (True, False))
def test_a_new_round_starts_with_nobody_recalling(rust, monkeypatch):
    """The scripted bot that pulls its disc back (aimbot:..:recall): whether it did in its last tick belongs to that round."""
    monkeypatch.setenv("ALLEN_FAST_TICK", "1" if rust else "0"); env = _env("aimbot:1.0:recall", 24); rng = np.random.default_rng(3); over = did = 0; assert (env.fast_tick is not None) == rust
    for _ in range(1500):
        did += int(env._aim_rec.sum()); env.step(_acts(rng, env.N)); env.pop_infos(); over += int(env.ended.sum()); assert not env._aim_rec[env.ended].any()
    assert over > 20 and did > 100, (over, did)


@pytest.mark.parametrize("rust", (True, False))
def test_a_moment_in_the_middle_of_a_dash_comes_back(rust, monkeypatch):
    """D243, round 4: what the last look expected of a dash was not in the saved moment, so the time and place where it ends were wrong for three looks."""
    monkeypatch.setenv("ALLEN_FAST_INPUTS", "1" if rust else "0"); n = 24; env = _env("mickbot", n, mid_starts=1e-9, recall_feats=True, true_inputs=True, menu=True); ms, r, seen, orig = env.mid, np.random.default_rng(1), 0, env._refresh_features
    act = lambda: np.stack([np.where(r.random(n) < .4, r.integers(16, 53, n), r.integers(0, 16, n))] + [np.zeros(n, np.int64)] * 3, -1)
    for k in range(12):
        for _ in range(17): env.step(act())
        got = {}
        def hook(reset_mask=None): got["s"] = ms.snapshot(); return orig(reset_mask=reset_mask)
        env._refresh_features = hook; env.step(act()); env._refresh_features = orig; first, up = np.array(env.learner_obs()), env.alive[:, 0] & ~env.ended  # a round that begins in this very look is never taken
        hidden = got["s"]["fe"]["fix.dashes.g_has"].any(1) & up
        for _ in range(9): env.step(act())
        cuts = [ms._cut(got["s"], e) for e in range(n)]
        for e in range(n): ms.restore(e, cuts[e])
        orig(reset_mask=np.zeros(n, bool)); np.testing.assert_array_equal(np.array(env.learner_obs())[up], first[up]); seen += int(hidden.sum())
    assert seen > 30, seen
