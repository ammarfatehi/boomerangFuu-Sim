"""D142: past versions of the net in training as opponents."""
import copy
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from allen_bot.policy import AllenPolicy
from allen_bot.snapshot import SnapshotPool, pick_selves, pool_member, self_net
from allen_bot.submission_v2 import AllenBotV2, export
from allen_bot.test_menu import _env
from allen_bot.test_submission_inputs import _map_state


def _net(env, menu, seed=3, lstm=0):
    torch.manual_seed(seed)
    net = AllenPolicy(obs_dim=env.obs_dim, menu=menu, rel=menu, lstm=lstm)
    with torch.no_grad():
        if lstm:
            net.actor_enc.core.out.weight.normal_(0, 0.5)  # a memory that matters
        for h in net.actor_heads:
            h.weight.mul_(150.0)
    return net


@pytest.mark.parametrize("menu,lstm", [(True, 0), (False, 0), (True, 32)])
def test_the_opponent_presses_what_the_match_bot_would(monkeypatch, menu, lstm):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
    env = _env()
    net = _net(env, menu, lstm=lstm)
    with tempfile.TemporaryDirectory() as td:
        pt, npz = Path(td) / "a.pt", Path(td) / "a.npz"
        torch.save(net.state_dict(), pt)
        export(str(pt), str(npz))
        opp = pool_member(str(pt), obs_dim=env.obs_dim, device="cpu")
        bots = [AllenBotV2(weights_path=npz) for _ in range(env.N)]
    assert opp.obs_dim == env.obs_dim
    pool = SnapshotPool(None, "cpu", seed=1)
    pool.add_net(opp)
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(env.N):
        env._draw_opponents(e)
    sent, tick = [], env._tick
    monkeypatch.setattr(env, "_tick", lambda a5, *r: (sent.append(env.snap_act[:, 1].copy()), tick(a5, *r))[1])
    rng = np.random.default_rng(0)
    fresh, rows, bad, moves = np.ones(env.N, bool), 0, 0, set()
    for _ in range(500):
        dyn = tuple(np.asarray(x) for x in env.vec.get_map_dynamic())
        two = {}
        for e in range(env.N):
            if fresh[e]:
                bots[e].reset()
                bots[e].on_round_start(env.arena_infos[int(env.get_arena_indices()[e])])
            if env.seat_alive[e, 1]:
                bots[e].observe_map(_map_state(env, e, dyn))
                two[e] = [bots[e].act(env.raw277[e, 1]) for _ in range(2)]
        sent.clear()
        env.step(np.stack([rng.integers(0, 53, env.N)] + [np.zeros(env.N, int)] * 3, -1))
        fresh = np.zeros(env.N, bool)
        for i in env.pop_infos():
            fresh[i["env"]] = True
        for e, b in two.items():
            if fresh[e]:
                continue
            rows += 1
            moves.add(tuple(np.round(sent[0][e], 2)))
            bad += not all(np.allclose(b[k], sent[k][e], atol=1e-3) for k in range(2))
    print(f"{rows} decisions, {bad} different, {len(moves)} different buttons")
    assert rows > 3000 and len(moves) >= 8 and bad <= rows * 0.002


def test_which_versions_play():
    assert pick_selves(1, 8) == [0] * 8
    assert pick_selves(21, 8) == [20, 19, 18, 17, 0, 5, 11, 16]
    for n in range(1, 40):
        assert all(0 <= i < n for i in pick_selves(n, 8))


def test_an_even_fight_and_new_weights_arrive(monkeypatch):
    """The net against itself wins half; workers play the versions they were given."""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.train_ppo import _weights
    kw = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True,
              bias_dir=True, recall_feats=True, menu=True)
    env = ParallelAllenEnv(workers=2, num_envs=32, seed=7, **kw)
    try:
        a = AllenPolicy(obs_dim=env.obs_dim, menu=True, rel=True)
        still = copy.deepcopy(a)
        with torch.no_grad():
            still.actor_heads[0].bias[16] = 1e4  # "stand", always (unless it charges)
        pool = SnapshotPool(None, "cpu", seed=1)
        pool.add_net(self_net(_weights(a), env.obs_dim))
        env.set_pool(pool, {"ckpts": ["self"], "weights": [1.0], "prob": 1.0, "max_size": 8, "self_sd": _weights(a)})
        env.setup_rollouts(64)

        def rounds(n):
            I = []
            while len(I) < n:
                env.rollout(a.actor_state_dict())
                I += env.pop_infos()
            return float(np.mean([i["win"] for i in I])), float(np.mean([i.get("draw", 0.0) for i in I])), len(I)
        w, d, n = rounds(700)
        print(f"against itself: win {w:.3f} draw {d:.3f} of {n}")
        assert abs(w + d / 2 - 0.5) < 0.07
        env.set_selves({0: _weights(still)})
        rounds(64)
        w2, d2, n = rounds(300)
        print(f"against one that stands still: win {w2:.3f} draw {d2:.3f} of {n}")
        assert abs(w2 - w) > 0.08
    finally:
        env.close()
