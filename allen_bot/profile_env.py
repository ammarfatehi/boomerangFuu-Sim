"""Time the pieces of one AllenVecEnv tick (sim step, aimbot, reward)."""
import time

import numpy as np

from allen_bot import env as E
from allen_bot.reward import reward as R

envs = int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 128
env = E.AllenVecEnv(num_envs=envs, learner_seats=3)
rng = np.random.default_rng(0)
T = {"total": 0.0, "aimbot": 0.0, "sim": 0.0, "reward": 0.0}
orig_act = [b.act for b in env.aimbots]
for b, f in zip(env.aimbots, orig_act):
    def wrap(o, w, f=f):
        t = time.perf_counter(); r = f(o, w); T["aimbot"] += time.perf_counter() - t; return r
    b.act = wrap
orig_step = env.vec.step
class V:
    pass
def sim_step(a, bt):
    t = time.perf_counter(); r = orig_step(a, bt); T["sim"] += time.perf_counter() - t; return r
E_vec = env.vec
orig_reward = E.reward
def rw(*a, **k):
    t = time.perf_counter(); r = orig_reward(*a, **k); T["reward"] += time.perf_counter() - t; return r
E.reward = rw
class Proxy:
    def __getattr__(self, n): return getattr(E_vec, n)
    def step(self, a, bt): return sim_step(a, bt)
env.vec = Proxy()
n = 300
for _ in range(n):
    a = np.stack([rng.integers(0, k, env.num_agents) for k in E.ACTION_NVEC], 1)
    t = time.perf_counter(); env.step(a); T["total"] += time.perf_counter() - t
print({k: f"{v / n * 1e3:.2f} ms/tick" for k, v in T.items()}, f"-> {env.num_agents * n / T['total']:,.0f} agent-steps/s")
