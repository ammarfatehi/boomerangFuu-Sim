"""D86: the submission builds the same network inputs from the harness's obs as the training env does.

`test_submission_v2.py` only covers the network math on 269-float obs, so it missed that the submission scaled the
sudden-death zone differently from training. This compares every one of the 2,522 inputs over live rounds,
including sudden death, gates, crates and switches.
"""
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from allen_bot.policy import AllenPolicy
from allen_bot.submission_v2 import AllenBotV2, export


def _map_state(env, e: int, dyn) -> dict:
    a = int(env.get_arena_indices()[e])
    mi = env.arena_infos[a]
    mw, sw, pb = (x[e] for x in dyn)
    return {"moving_walls": [{"wall_index": m["wall_index"], "x": float(mw[i, 0]), "y": float(mw[i, 1])}
                             for i, m in enumerate(mi.get("moving_walls", []))],
            "switch_cooldowns": [float(x) for x in sw[:len(mi.get("switches", []))]],
            "broken_prop_ids": [p["id"] for i, p in enumerate(mi.get("breakable_props", [])) if pb[i] > 0.5]}


@pytest.mark.parametrize("memory", [0, 16])  # D91: with and without the past frames
def test_all_inputs_match_training_env(monkeypatch, memory):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
    from allen_bot.env import AllenVecEnv

    N = 12
    env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=21, obs_version=2, frame_skip=2, oob_feats=True,
                      grid_feats=True, path_feats=True, bias_dir=True, sd_curriculum=(0.7, 1.0, 5.0), memory=memory)
    with tempfile.TemporaryDirectory() as td:
        pt, npz = Path(td) / "a.pt", Path(td) / "a.npz"
        torch.save(AllenPolicy(obs_dim=env.obs_dim, attn=int(memory > 0)).state_dict(), pt)
        export(str(pt), str(npz))
        bots = [AllenBotV2(weights_path=npz) for _ in range(N)]
    assert (bots[0].memory is not None) == bool(memory) and env.obs_dim == 2522 + memory * 49
    seen: dict = {}

    def grab(self, feat):
        seen["f"] = np.asarray(feat, np.float32).copy()
        return [np.zeros(n, np.float32) for n in (17, 2, 2, 2)]

    monkeypatch.setattr(AllenBotV2, "logits_from_features", grab)
    rng = np.random.default_rng(4)
    obs = env.learner_obs()
    fresh = np.ones(N, bool)
    rows = sd_rows = 0
    worst = np.zeros(env.obs_dim, np.float32)
    n_bad = np.zeros(env.obs_dim, np.int64)
    for _ in range(700):
        dyn = tuple(np.asarray(x) for x in env.vec.get_map_dynamic())
        for e in range(N):
            if fresh[e]:
                bots[e].on_round_start(env.arena_infos[int(env.get_arena_indices()[e])])
            if not env.alive[e, 0]:
                continue
            bots[e].observe_map(_map_state(env, e, dyn))
            bots[e].logits(env.raw277[e, 0])
            d = np.abs(seen["f"] - np.clip(obs[e], -1e9, 1e9))
            worst, n_bad = np.maximum(worst, d), n_bad + (d > 1e-3)
            rows += 1
            sd_rows += bool(env.raw277[e, 0, 275] > 0.5 or env.raw277[e, 0, 273] - env.raw277[e, 0, 271] < 1.99)
        a = np.stack([rng.integers(0, 17, N), rng.integers(0, 2, N), rng.random(N) < 0.1, rng.random(N) < 0.3], -1).astype(np.int64)
        obs, _, _, _, _ = env.step(a)
        fresh = np.zeros(N, bool)
        for i in env.pop_infos():
            fresh[i["env"]] = True
    bad = np.nonzero(n_bad > rows * 0.002)[0]
    print(f"rows {rows}, in sudden death {sd_rows}, inputs off by > 1e-3: {[(int(i), int(n_bad[i]), round(float(worst[i]), 3)) for i in np.nonzero(n_bad)[0]][:20]}")
    assert sd_rows > 300, "sudden death was not covered"
    assert len(bad) == 0, [(int(i), int(n_bad[i]), float(worst[i])) for i in bad]
