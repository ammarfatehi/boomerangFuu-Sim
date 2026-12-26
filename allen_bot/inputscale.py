"""D152 (Allen: "are we making sure to normalize all inputs"): mean and spread of every input of the first layers, measured once in real play.

    python -m allen_bot.inputscale NET.pt OUT.npz [--ready-inputs --kill-input]     (the flags of the training run it is for)

NET.pt plays four kinds of opponent (sampled); the inputs are written down, not learned from. train_ppo.py --input-scales OUT.npz uses them."""
from __future__ import annotations

import sys

import numpy as np
import torch

from allen_bot.env import AllenVecEnv
from allen_bot.policy import AllenPolicy, arch_from_state_dict, measure_input_scales


def main(net: str, out: str, flags: list[str]) -> None:
    torch.manual_seed(0)
    sd = torch.load(net, map_location="cpu", weights_only=True)
    kw = dict(true_inputs=True, ready_inputs="--ready-inputs" in flags, kill_input="--kill-input" in flags, fight_inputs="--fight-inputs" in flags)
    batches = []
    for seat, seed in ((2, 1), (2, 2)):  # it plays itself: both seats are learners, so both sides of every fight are seen
        env = AllenVecEnv(num_envs=48, learner_seats=seat, active_players=2, seed=seed, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True,
                          path_feats=True, recall_feats=True, menu=True, **kw)
        pol = AllenPolicy(obs_dim=env.obs_dim, **arch_from_state_dict(sd))
        pol.load_actor_state_dict(sd)
        for t in range(500):
            obs = torch.from_numpy(np.array(env.learner_obs()))
            if t % 5 == 0:
                on = torch.from_numpy(np.array(env.alive[:, :seat]).reshape(-1))
                batches.append((obs[on], torch.from_numpy(np.array(env.privileged_obs()))[on]))
            with torch.no_grad():
                a = torch.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0] for x in pol.actor_logits(obs)], -1)
            env.step(a.numpy())
            env.pop_infos()
    ref = AllenPolicy(obs_dim=batches[0][0].shape[1], critic_priv_dim=batches[0][1].shape[1], **{**arch_from_state_dict(sd), "scale": False})
    z = measure_input_scales(ref, batches)
    np.savez(out, **z)
    for k in z:
        if k.endswith("in_sd"):
            s = z[k]
            print(f"{k:32} {len(s):4} inputs, spread 5/50/95%: {np.percentile(s, [5, 50, 95]).round(2)}, at the floor {(s < 0.1001).sum()}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
