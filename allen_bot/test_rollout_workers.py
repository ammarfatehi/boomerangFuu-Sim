"""D84: rollouts collected inside worker processes are well-formed and continuous across calls."""
import numpy as np
import torch

from allen_bot.parallel_env import ParallelAllenEnv
from allen_bot.policy import AllenPolicy


def test_rollout_buffers_are_continuous_and_scored_consistently():
    T = 24
    env = ParallelAllenEnv(workers=2, num_envs=6, seed=5, learner_seats=1, active_players=2, obs_version=2,
                           frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True)
    try:
        torch.manual_seed(0)
        pol = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim)
        pol.eval()
        env.setup_rollouts(T)
        roll, _ = env.rollout(pol.actor_state_dict())
        B = env.num_agents
        assert roll["obs"].shape == (T + 1, B, env.obs_dim) and roll["priv"].shape == (T + 1, B, env.priv_dim)
        assert np.isfinite(roll["obs"]).all() and np.isfinite(roll["rew"]).all()
        assert roll["mask"][0].all(), "every learner is alive at the start"
        assert (roll["act"] >= 0).all() and (roll["act"][..., 0] <= 16).all() and (roll["act"][..., 1:] <= 1).all()
        assert (roll["obs"][:T][~roll["mask"]] == 0).all(), "dead rows carry zero observations"
        # the worker sampled from the same weights the parent scores with: no action may be impossible
        with torch.no_grad():
            _, logp, _, _ = pol.get_action_and_value(torch.from_numpy(roll["obs"][:T].reshape(T * B, -1)),
                                                     action=torch.from_numpy(roll["act"].reshape(T * B, -1)),
                                                     priv=torch.from_numpy(roll["priv"][:T].reshape(T * B, -1)))
        assert torch.isfinite(logp).all() and float(logp.mean()) > -8.0
        last_obs, last_priv = roll["obs"][T].copy(), roll["priv"][T].copy()
        roll2, _ = env.rollout(pol.actor_state_dict())
        assert np.array_equal(roll2["obs"][0], last_obs) and np.array_equal(roll2["priv"][0], last_priv)
        assert np.array_equal(roll2["alive"][0], env.current_alive())
    finally:
        env.close()
