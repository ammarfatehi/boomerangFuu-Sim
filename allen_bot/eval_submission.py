"""Play the shipped numpy AllenBot (one instance per match, its own action-repeat) 1 vs 5 in the sim."""
import json, sys
import numpy as np
from allen_bot.env import AllenVecEnv
from allen_bot.submission import AllenBot

def run(opp, mix, envs=48, ticks=4600):
    env = AllenVecEnv(num_envs=envs, learner_seats=1, opp_mix=mix, aimbot_skill=(1.0, 1.0), seed=4242, frame_skip=1, obs_version=1)
    env.shaping_scale = 0.0
    bots = [AllenBot() for _ in range(envs)]
    for _ in range(ticks):
        obs = env.learner_obs()
        a5 = np.stack([b.act(o) for b, o in zip(bots, obs)])
        # feed float actions straight to the sim: bypass MultiDiscrete decoding
        env._decode_override = a5
        prev_alive = env.alive.copy()
        env.step(np.zeros((envs, 4), np.int64))
        for e in np.nonzero(env.alive[:, 0] & ~prev_alive[:, 0])[0]:  # match restarted -> fresh bot state
            bots[e].reset()
    inf = env.pop_infos()
    return {"opp": opp, "episodes": len(inf), "win_per_seat": float(np.mean([i["win"] for i in inf])),
            "kills_per_seat": float(np.mean([i["kills"] for i in inf]))}

if __name__ == "__main__":
    for opp, mix in (("aimbot", (1, 0, 0)), ("chaser", (0, 1, 0))):
        print(json.dumps(run(opp, mix)), flush=True)
