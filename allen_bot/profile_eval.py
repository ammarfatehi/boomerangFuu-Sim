"""Time evaluate_vs on a fresh policy."""
import time, sys
import torch
from allen_bot.train_puffer import PufferAllenEnv, make_policy, evaluate_vs
dev = "cuda"
env = PufferAllenEnv(num_envs=4, learner_seats=1)
pol = make_policy(env, dev)
for threads in (int(a) for a in sys.argv[1:] or ["16", "1"]):
    torch.set_num_threads(threads)
    t = time.time(); r = evaluate_vs(pol, dev, "chaser", envs=48, ticks=300); dt = time.time() - t
    print(f"threads={threads}: {dt / 300 * 1e3:.1f} ms/tick", r)
