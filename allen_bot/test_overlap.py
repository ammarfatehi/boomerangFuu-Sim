"""--overlap: the workers play the next rollout while the net learns from the last one. What is played, what is learned from and what steers the learning rate."""
import copy
import json
import sys

import numpy as np
import pytest
import torch

from allen_bot import train_ppo
from allen_bot.lstm import Replay, Runner
from allen_bot.policy import AllenPolicy
from allen_bot.test_lstm import Toy, _loud

KW = dict(workers=2, num_envs=6, seed=5, learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True)


def nets(env, n):
    out = []
    for i in range(n):
        torch.manual_seed(i)
        out.append(_loud(AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, lstm=32)).eval().actor_state_dict())
    return out


def test_the_same_play_as_one_after_the_other_and_nobody_writes_into_what_is_read():
    from allen_bot.parallel_env import ParallelAllenEnv
    got = []
    for overlap in (False, True):
        env = ParallelAllenEnv(**KW)
        try:
            env.setup_rollouts(16, 32, sets=2 if overlap else 1)
            sd, rolls = nets(env, 5), []
            if overlap:
                env.start_rollout(sd[0])
            for i in range(5):
                env.shaping_scale = 1.0 - 0.1 * max(i - 1, 0) if overlap and i else 1.0 - 0.1 * i if not overlap else 1.0
                if not overlap:
                    roll, _ = env.rollout(sd[i])
                    rolls.append(({k: v.copy() for k, v in roll.items()}, env.current_alive().copy(), env.pop_infos()))
                    continue
                roll, _ = env.finish_rollout()
                env.shaping_scale = 1.0 - 0.1 * (i + 1)
                if i < 4:
                    env.start_rollout(sd[i + 1])
                    with pytest.raises(RuntimeError):
                        env.start_rollout(sd[0])
                    with pytest.raises(RuntimeError):
                        env.reset(0)
                before = {k: v.copy() for k, v in roll.items()}
                rolls.append((before, env.current_alive().copy(), env.pop_infos()))
                if i < 4:
                    assert all(c.poll(60) for c in env.conns)  # they have finished the next one
                assert all(np.array_equal(roll[k], before[k]) for k in roll), "the rollout being learned from was written to"
            got.append(rolls)
        finally:
            env.close()
    for (a, al, ia), (b, bl, ib) in zip(*got):
        assert all(np.array_equal(a[k], b[k]) for k in a) and np.array_equal(al, bl) and ia == ib
    assert not np.array_equal(got[0][0][0]["act"], got[0][1][0]["act"])


def test_the_scored_net_is_the_one_that_played():
    torch.manual_seed(1); np.random.seed(1)
    T, B, D = 16, 20, 5
    learner = _loud(Toy(D, 12))
    rep, rng, fresh, state = Replay(learner, T, 32), np.random.default_rng(2), np.ones(B, bool), torch.zeros(2, B, 12)
    rep.player = copy.deepcopy(learner)
    for r in range(6):
        with torch.no_grad():
            for w in learner.parameters():  # an update since that rollout began
                w.add_(0.05 * torch.randn_like(w))
        run, now = Runner(rep.player, B), Runner(learner, B)
        run.state, now.state = state.clone(), state.clone()
        obs, fr, st, played, today = torch.randn(T, B, D), np.zeros((T, B), bool), state.clone(), [], []
        for t in range(T):
            fr[t] = fresh
            with torch.no_grad():
                played.append(run.logits(obs[t])[0]), today.append(now.logits(obs[t])[0])
            fresh = rng.random(B) < 0.05
            run.reset(fresh), now.reset(fresh)
        state = run.state.clone()
        rep.add(obs, fr, st)
        assert torch.allclose(rep.behaviour()[0], torch.cat(played), atol=1e-5)
        assert torch.allclose(rep.today()[0], torch.cat(today), atol=1e-5)
        assert not torch.allclose(rep.today()[0], rep.behaviour()[0], atol=1e-3)
        rep.player.load_state_dict(learner.state_dict())


def train(tmp, monkeypatch, *extra, updates=4):
    from allen_bot.speedtest import launch
    argv = launch("K2", str(tmp), 8, 214, ["--save-play", "none", "--device", "cpu", *extra], 2, updates * 16 * 8)
    i, j = argv.index("--pool-ckpts"), argv.index("--pool-weights")
    argv = argv[:i] + ["--pool-ckpts", "mickbot", "juker"] + argv[j:j + 3] + argv[j + 8:]  # scripted opponents only: no files needed
    argv[argv.index("--lstm-context") + 1] = "32"
    monkeypatch.setattr(sys, "argv", ["train_ppo", *argv])
    for k in ("ALLEN_ARENAS", "ALLEN_RUST_BOTS"):
        monkeypatch.setenv(k, {"ALLEN_ARENAS": "rooms,maze", "ALLEN_RUST_BOTS": "1"}[k])
    seen = []
    real = train_ppo.ppo_update

    def spy(policy, *a, **k):
        seen.append((a[4].clone(), None if k["b_logp_now"] is None else k["b_logp_now"].clone()))  # b_logp
        out = real(policy, *a, **k)
        seen[-1] += (out["approx_kl"],)
        return out
    monkeypatch.setattr(train_ppo, "ppo_update", spy)
    train_ppo.main()
    return seen, [json.loads(x) for x in open(tmp / "metrics.jsonl")], torch.load(tmp / "final.pt", weights_only=True)


def test_a_real_run(tmp_path, monkeypatch):
    seen, rec, _ = train(tmp_path, monkeypatch, "--overlap", updates=5)
    assert len(rec) == 5 and rec[-1]["step"] == 5 * 16 * 8 and all("wait_s" in r for r in rec)
    gaps = [float((a - b).abs().max()) for a, b, _ in seen]
    assert gaps[0] == 0 and min(gaps[1:]) > 1e-6  # the first rollout is played by today's net, every later one by the net before the last update
    assert all(0 <= k < 0.2 for *_, k in seen)


def test_without_the_flag_nothing_is_new(tmp_path, monkeypatch):
    seen, rec, _ = train(tmp_path, monkeypatch, updates=2)
    assert all(b is None for _, b, _ in seen) and "wait_s" not in rec[0]
