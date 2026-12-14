"""Aimbot played through OUR action interface (16 dirs + frame-skip), 1 seat vs 5, same protocol as evaluate_vs.
Answers: is the BC ceiling limited by the action discretization / decision rate?"""
import json, sys
import numpy as np
from allen_bot.aimbot import AimBot
from allen_bot.bc import discretize
from allen_bot.env import AllenVecEnv

import os
FIXED = os.environ.get("FIXED_WH")  # e.g. "37,33": teacher sees a constant arena size (what the student can observe)
for fs in ((2,) if FIXED else (1, 2)):
    for opp, mix in (("aimbot", (1, 0, 0)), ("chaser", (0, 1, 0))):
        env = AllenVecEnv(num_envs=48, learner_seats=1, opp_mix=mix, aimbot_skill=(1.0, 1.0), seed=1234, frame_skip=fs)
        bot = AimBot(skill=1.0, seed=5)
        for _ in range(4600 // fs):
            wh = env.arena_wh[np.asarray(env.vec.get_arena_indices())]
            if FIXED:
                wh = np.tile(np.array([float(x) for x in FIXED.split(',')], np.float32), (len(wh), 1))
            env.step(discretize(bot.act(env.learner_obs(), wh)))
        inf = env.pop_infos()
        print(json.dumps({"fixed_wh": FIXED, "frame_skip": fs, "opp": opp, "episodes": len(inf), "win_per_seat": float(np.mean([i["win"] for i in inf])),
                          "kills_per_seat": float(np.mean([i["kills"] for i in inf]))}), flush=True)
