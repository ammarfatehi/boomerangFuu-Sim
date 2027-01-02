"""--menu with --move-hold N: a chosen walk goes on for N decisions, an attack goes through at any time (menu.walk_on, menu.walked_on)."""
import json

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from allen_bot.lstm import Replay, Runner
from allen_bot.menu import GO, KIND, MENU_NVEC, N_MOVES, STAND, STAND_I, WALK, walk_on
from allen_bot.movehold import MoveHold
from allen_bot.policy import AllenPolicy, joint_logp_entropy
from allen_bot import submission_v2 as S
from allen_bot.submission_v2 import AllenBotV2, export

KW = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, recall_feats=True, menu=True, true_inputs=True)
MAPS = "rooms,maze,enclosed"


def net(env, hold: int, seed: int = 0, **k):
    torch.manual_seed(seed)
    p = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, menu=True, rel=True, true=True, lock=True, lstm=32, **k).eval()
    with torch.no_grad():
        p.actor_heads[0].weight.normal_(0, .15)
        p.actor_enc.core.out.weight.normal_(0, .1)
    p.set_options(move_hold=hold)
    return p


def by_the_words(moves, is_open, N):
    """The rule once more, one seat, a loop over its decisions: (N decisions, moves), is_open (T, 53)."""
    out, free, walk, more = [], [], None, 0
    for m, o in zip(moves, is_open):
        on = walk is not None and more > 0 and o[walk] and o[:16].any()
        free.append(not on)
        if KIND[m] not in (WALK, STAND):
            walk = None
        elif on:
            m, more = walk, more - 1
        else:
            walk, more = (m, N - 1) if o[:16].any() else (None, 0)
        out.append(m)
    return out, free


@pytest.mark.parametrize("N", [2, 4, 8])
def test_the_rule(N):
    rng, T, M = np.random.default_rng(N), 400, 24
    is_open = np.ones((T, M, N_MOVES), bool)
    for t, m in zip(*np.nonzero(rng.random((T, M)) < 0.05)):  # now and then walking is closed for a while: after a dash (standing stays open), or all of it
        is_open[t:t + rng.integers(1, 12), m, :STAND_I + int(rng.random() < 0.3)] = False
    logits = np.where(is_open, rng.normal(size=is_open.shape), -1e8).astype(np.float32)
    logits[..., GO:] -= 1.0
    moves = np.array([[Categorical(logits=torch.from_numpy(logits[t])).sample().numpy()] for t in range(T)])[:, 0]
    h = MoveHold(M, N, menu=True)
    got = [h.apply(moves[t], logits=logits[t]) for t in range(T)]
    for m in range(M):
        out, free = by_the_words(moves[:, m], is_open[:, m], N)
        assert [int(g[0][m]) for g in got] == out and [bool(g[1][m]) for g in got] == free
    f = np.array([g[1] for g in got])
    assert 0.1 < f.mean() < 0.9 and (KIND[moves[~f]] > STAND).any(), "some walks go on and some are cut short"


def test_the_first_move_of_a_round_is_free_and_one_decision_changes_nothing():
    z = np.zeros((2, N_MOVES), np.float32)
    h = MoveHold(2, 4, menu=True)
    h.apply(np.array([3, 3]), logits=z)
    h.reset(np.array([True, False]))
    d, free = h.apply(np.array([9, 9]), logits=z)
    assert d.tolist() == [9, 3] and free.tolist() == [True, False]
    h = MoveHold(2, 1, menu=True)
    for k in range(5):
        d, free = h.apply(np.array([k, 30 + k]), logits=z)
        assert d.tolist() == [k, 30 + k] and free.all()


def test_log_prob_is_that_of_a_menu_with_one_walk_and_the_entropy_of_all():
    torch.manual_seed(0)
    lg = torch.randn(400, N_MOVES, dtype=torch.float64) * 3
    lg = lg.masked_fill(torch.rand_like(lg) < 0.4, -1e8)
    lg[:, 0], lg[:, 40] = 0.3, 0.1
    lg[:20, GO:] = -1e8  # no attack open
    lg[20:40, :GO] = -1e8  # no walk open
    lg.requires_grad_(True)
    free = torch.rand(400) < 0.5
    one = Categorical(logits=torch.cat([torch.logsumexp(lg[:, :GO], -1, keepdim=True), lg[:, GO:]], -1))
    rest = [Categorical(logits=torch.zeros(400, n, dtype=torch.float64)) for n in MENU_NVEC[1:]]
    full = Categorical(logits=lg)
    a = full.sample()
    lp, en = joint_logp_entropy([full, *rest], torch.stack([a, *(torch.zeros_like(a),) * 3], -1), free)
    assert torch.allclose(lp, torch.where(free, full.log_prob(a), one.log_prob((a - GO + 1).clamp_min(0))))
    assert torch.allclose(en, full.entropy())  # D253: the bonus for staying random is paid at every decision
    (lp.sum() + en.sum()).backward()
    assert torch.isfinite(lg.grad).all()


def test_a_stun_ends_it_standing_too():
    """The real blocking: stunned he can do nothing but stand, and afterwards he is free to pick again."""
    from allen_bot.menu import N_MOVES as n, block_np
    for first in (3, STAND_I):
        h, z = MoveHold(1, 8, menu=True), np.zeros((1, n), np.float32)
        f = np.zeros((2, 2561), np.float32)
        f[:, 6] = 1  # armed
        f[1, 11] = 1  # stunned
        calm, stun = (block_np(z, f[i:i + 1], True) for i in (0, 1))
        assert (calm[0, :16] > -1e6).all() and not (stun[0, :16] > -1e6).any() and stun[0, STAND_I] > -1e6
        got = [h.apply(np.array([m]), logits=l) for m, l in ((first, calm), (9, calm), (STAND_I, stun), (9, calm), (5, calm))]
        assert [int(d[0]) for d, _ in got] == [first, first, STAND_I, 9, 9] and [bool(x[0]) for _, x in got] == [True, False, True, True, False]


def test_older_code_refuses_such_a_net(tmp_path, monkeypatch):
    """Code from before D253 knows move_hold, and would hold the attacks too: the mark walk_hold is what it does not know."""
    from allen_bot.env import AllenVecEnv
    env = AllenVecEnv(num_envs=2, seed=1, **KW)
    plain, sd = net(env, 1).state_dict(), net(env, 8).state_dict()
    assert set(sd) - set(plain) == {"actor_enc.walk_hold"}, "a net that does not hold is as it was"
    torch.save(sd, tmp_path / "a.pt"); export(str(tmp_path / "a.pt"), str(tmp_path / "a.npz"))
    AllenBotV2(weights_path=tmp_path / "a.npz")
    with monkeypatch.context() as m:
        m.setattr(S, "KNOWN", S.KNOWN - {"walk_hold"})
        with pytest.raises(ValueError, match="walk_hold"):
            AllenBotV2(weights_path=tmp_path / "a.npz")
    with pytest.raises(RuntimeError, match="nexpected|walk_hold"):
        AllenPolicy(obs_dim=env.obs_dim, menu=True, rel=True, true=True, lock=True, lstm=32).load_actor_state_dict(sd)
    bare = {k: v for k, v in sd.items() if k != "actor_enc.walk_hold"}
    with pytest.raises(RuntimeError, match="walk_hold"):
        AllenPolicy.from_checkpoint(bare, obs_dim=env.obs_dim, actor_only=True)
    torch.save(bare, tmp_path / "b.pt")
    np.savez(tmp_path / "b.npz", **{k: v.numpy() for k, v in bare.items() if k.startswith(("actor_enc.", "actor_heads."))})
    with pytest.raises(ValueError, match="walk_hold"):
        AllenBotV2(weights_path=tmp_path / "b.npz")
    q = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, actor_only=True)
    assert q.hold == 8 and set(q.actor_state_dict()) == {k for k in sd if k.startswith("actor_")}


def test_the_net_that_plays_the_gate_for_a_run_from_scratch_loads(tmp_path):
    """Without --init an older net plays the gate before the run, dressed with the run's switches: it had the mark even when it had no menu, and no bot could load it."""
    from allen_bot.env import AllenVecEnv
    from allen_bot.preflight import dressed
    env = AllenVecEnv(num_envs=2, seed=1, **KW)
    for menu in (False, True):
        sd = AllenPolicy(obs_dim=env.obs_dim, menu=menu, rel=menu, true=True, lock=menu, lstm=32).state_dict()
        out, odd = dressed(sd, ["--menu", "--rel-inputs", "--true-inputs", "--stick-lock", "--lstm", "32", "--move-hold", "8"])
        assert ("actor_enc.walk_hold" in out) == menu and odd == ([] if menu else ["--menu", "--rel-inputs", "--stick-lock"])
        assert AllenPolicy.from_checkpoint(out, obs_dim=env.obs_dim, actor_only=True).hold == 8, "the training side of the gate"
        torch.save(out, tmp_path / "a.pt"); export(str(tmp_path / "a.pt"), str(tmp_path / "a.npz"))
        assert AllenBotV2(weights_path=tmp_path / "a.npz").move_hold == 8


def test_the_watcher_beside_a_held_run_plays_its_net_as_it_was_trained(tmp_path, monkeypatch):
    """At 2M the watcher plays the run's own net. It refused a held one, ended there, and the run went on unwatched."""
    from allen_bot import movehold, preflight
    env, p = preflight._duel(*_saved(tmp_path, 8), 4)
    seen, was = [], movehold.MoveHold.apply
    monkeypatch.setattr(movehold.MoveHold, "apply", lambda self, d, *a, **k: seen.append(self.hold) or was(self, d, *a, **k))
    preflight._play(env, p, 40)
    assert seen == [8] * 40 and 0 <= preflight.locked_share(_saved(tmp_path, 8)[0], N=4, steps=20) <= 1


def _saved(tmp_path, hold):
    from allen_bot.env import AllenVecEnv
    torch.save(net(AllenVecEnv(num_envs=2, seed=1, **KW), hold).state_dict(), tmp_path / "w.pt")
    return str(tmp_path / "w.pt"), "mickbot"


def test_nothing_plays_such_a_net_without_holding():
    from allen_bot.env import AllenVecEnv
    env = AllenVecEnv(num_envs=2, seed=1, **KW)
    p = net(env, 4)
    with pytest.raises(NotImplementedError, match="move-hold"):
        Runner(p, 2)
    Runner(p, 2, holds=True)


@pytest.mark.parametrize("sets", [1, 2])
def test_rollouts_hold_walks_and_the_update_starts_where_they_were_played(monkeypatch, sets):
    """Workers, memory, replay and PPO together: with unchanged weights the ratio is 1 everywhere; taking held walks for choices of their own shows at once."""
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.train_ppo import ppo_update
    monkeypatch.setenv("ALLEN_ARENAS", MAPS)
    T, env = 32, ParallelAllenEnv(workers=2, num_envs=16, seed=5, **KW)
    try:
        p = net(env, 4)
        env.setup_rollouts(T, 32)
        rep = Replay(p, T, 2 * T)
        ends, cut, on, stood = 0, 0, 0, 0
        seat, left, walk = np.arange(env.num_agents), np.zeros(env.num_agents, int), np.zeros(env.num_agents, int)
        for _ in range(8):  # 5 were too few for the counts below: with 5 of 8 seeds under 200
            roll, _ = env.rollout(p.actor_state_dict())
            f = {k: torch.from_numpy(np.array(roll[k][:T])) for k in ("obs", "priv", "act", "decided", "mask")}
            a, free, fresh = roll["act"][..., 0], roll["decided"], roll["fresh"]
            held = ~free[1:] & (a[1:] < GO)
            assert (a[1:][held] == a[:-1][held]).all() and not (fresh & ~free).any(), "a held walk is the walk before; a round starts free"
            cut += int((~free & (a >= GO)).sum()); on += int(held.sum()); ends += int(fresh.sum())
            rep.add(f["obs"], roll["fresh"], torch.from_numpy(np.array(roll["state"])))
            is_open = (rep.behaviour()[0] > -1e6).reshape(T, -1, N_MOVES).numpy()
            for t in range(T):  # what every seat should be doing, from its moves and from what was open
                left[fresh[t]] = 0
                go = (left > 0) & is_open[t, seat, walk] & is_open[t, :, :16].any(-1)
                assert (free[t] == ~go).all(), t
                new = ~go & (a[t] < GO) & is_open[t, :, :16].any(-1)
                stood += int((~go & (a[t] == STAND_I) & ~new).sum())
                left = np.where(new, 3, np.where(go & (a[t] < GO), left - 1, 0))
                walk = np.where(a[t] < GO, a[t], walk)
        assert stood > 5, "standing where he could not walk holds nothing"
        assert on > 200 and cut > 20 and ends > 5, (on, cut, ends)
        runs = np.diff(np.flatnonzero(np.concatenate([free[:, 0], [True]])))
        assert runs.max() <= 4
        B = env.num_agents
        flat = lambda x: x.reshape((T * B,) + tuple(x.shape[2:]))
        d = [Categorical(logits=x) for x in rep.behaviour()]
        with torch.no_grad():
            lp = joint_logp_entropy(d, flat(f["act"]), flat(f["decided"]))[0].reshape(T, B)
        opts = (torch.optim.SGD(p.actor_parameters(), lr=0.0), torch.optim.SGD(p.critic_parameters(), lr=0.0))
        run = lambda dec: ppo_update(p, *opts, f["obs"], f["act"], lp, torch.randn(T, B), torch.zeros(T, B), f["mask"], b_priv=f["priv"], update_epochs=1,
                                     critic_extra_epochs=0, minibatch_size=256, rnn=rep, b_decided=dec)["approx_kl"]
        assert abs(run(f["decided"])) < 1e-5 and abs(run(None)) > 1e-2
    finally:
        env.close()


@pytest.mark.parametrize("greedy", [False, True])
def test_the_match_bot_holds_as_the_workers_do(tmp_path, monkeypatch, greedy):
    from allen_bot.env import AllenVecEnv
    monkeypatch.setenv("ALLEN_ARENAS", MAPS)
    env = AllenVecEnv(num_envs=2, seed=1, **KW)
    p = net(env, 4)
    torch.save(p.state_dict(), tmp_path / "a.pt")
    export(str(tmp_path / "a.pt"), str(tmp_path / "a.npz"))
    q = AllenPolicy.from_checkpoint(str(tmp_path / "a.pt"), obs_dim=env.obs_dim, actor_only=True)
    bot = AllenBotV2(weights_path=tmp_path / "a.npz", greedy=greedy, seed=3)
    assert q.hold == bot.move_hold == 4
    rng, h = np.random.default_rng(0), MoveHold(1, 4, menu=True)
    dice, made, want = np.random.default_rng(3), [], []
    real = S.decode_menu
    monkeypatch.setattr(S, "decode_menu", lambda move, *a: made.append(int(move[0])) or real(move, *a))  # what it really does
    for t in range(300):
        z = rng.normal(size=N_MOVES).astype(np.float32); z[GO:] -= 1.5
        if t % 50 > 42:
            z[:16] = -1e8
        bot.logits = lambda obs, z=z: [z.copy(), *(np.zeros(1, np.float32),) * 3]
        bot._charging = np.zeros(1, bool)
        bot._decide(np.zeros(277, np.float32))
        cdf = np.cumsum(np.exp(z - z.max()))
        m = int(z.argmax()) if greedy else min(int(np.searchsorted(cdf, dice.random() * cdf[-1], side="right")), N_MOVES - 1)
        [dice.random() for _ in range(0 if greedy else 3)]
        want.append(int(h.apply(np.array([m]), logits=z[None])[0][0]))
    assert made == want and len(set(made)) > 10
    bot.reset()
    assert bot._hold_left == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_real_run_holds_from_the_first_update_to_the_saved_net(tmp_path, monkeypatch, device):
    """train_ppo's own command line; on a graphics card with the nets on it and the learning step recorded."""
    import inspect, sys
    from allen_bot import graphed, train_ppo
    from allen_bot.speedtest import launch
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    n = 5 if device == "cpu" else 9
    argv = launch("K2", str(tmp_path), 8, 214, ["--save-play", "none", "--device", device, "--overlap", "--move-hold", "4"], 2, n * 16 * 8)
    i, j = argv.index("--pool-ckpts"), argv.index("--pool-weights")
    argv = argv[:i] + ["--pool-ckpts", "mickbot", "juker"] + argv[j:j + 3] + argv[j + 8:]
    argv[argv.index("--lstm-context") + 1] = "32"
    monkeypatch.setattr(sys, "argv", ["train_ppo", *argv])
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze"), monkeypatch.setenv("ALLEN_RUST_BOTS", "1")
    seen, loads, real, load = [], [], train_ppo.ppo_update, graphed.Steps.load

    def spy(policy, *a, **k):
        act, free = a[3][..., 0], k["b_decided"]
        held = ~free[1:] & (act[1:] < GO)
        assert (act[1:][held] == act[:-1][held]).all()
        if not seen:  # the first rollout was played by the net that learns from it
            said = [Categorical(logits=x) for x in k["rnn"].behaviour()]
            want = joint_logp_entropy(said, a[3].reshape(-1, 4), free.reshape(-1))[0].reshape(a[4].shape)
            assert torch.allclose(a[4], want, atol=1e-4) and torch.allclose(k["b_logp_now"], want, atol=1e-4)
        out = real(policy, *a, **k)
        seen.append((float(held.float().mean()), out["approx_kl"]))
        return out
    monkeypatch.setattr(train_ppo, "ppo_update", spy)
    free_of = lambda a, k: inspect.signature(load).bind(None, *a, **k).arguments.get("free")  # by name: the list of arguments grows
    monkeypatch.setattr(graphed.Steps, "load", lambda self, *a, **k: loads.append(free_of(a, k) is not None) or load(self, *a, **k))
    train_ppo.main()
    rec = [json.loads(x) for x in open(tmp_path / "metrics.jsonl")]
    assert len(rec) == len(seen) == n and max(s[0] for s in seen) > 0.05 and all(0 <= s[1] < 0.2 for s in seen)
    assert (len(loads) > 0 and all(loads)) == (device == "cuda")
    assert float(torch.load(tmp_path / "final.pt", weights_only=True)["actor_enc.move_hold"]) == 4
