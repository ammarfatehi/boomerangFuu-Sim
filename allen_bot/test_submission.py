"""Check numpy submission == torch policy (logits over a real rollout), and time act()."""
import sys, time
import numpy as np, torch
from allen_bot.train_puffer import PufferAllenEnv, make_policy
from allen_bot.submission import AllenBot, export
from allen_bot.env import AllenVecEnv

ckpt = sys.argv[1]
export(ckpt, "/tmp/w.npz")
env = PufferAllenEnv(num_envs=1, learner_seats=1)
pol = make_policy(env, "cpu"); pol.load_state_dict(torch.load(ckpt, map_location="cpu")); pol.eval()
bot = AllenBot("/tmp/w.npz")
venv = AllenVecEnv(num_envs=1, learner_seats=1, frame_skip=1)
obs = venv.reset(); h = torch.zeros(1, 256); c = torch.zeros(1, 256); worst = 0.0; times = []
for t in range(600):
    st = {"lstm_h": h, "lstm_c": c}
    with torch.no_grad():
        tl, _ = pol.forward_eval(torch.as_tensor(obs), st)
    h, c = st["lstm_h"], st["lstm_c"]
    t0 = time.perf_counter(); nl = bot.logits(obs[0]); times.append(time.perf_counter() - t0)
    worst = max(worst, max(float(np.abs(a.numpy()[0] - b).max()) for a, b in zip(tl, nl)))
    obs, *_ = venv.step(np.stack([np.argmax(x.numpy(), 1) for x in tl], 1))
print(f"max |logit diff| = {worst:.2e}; numpy act: mean {np.mean(times)*1e3:.3f} ms, p95 {np.percentile(times,95)*1e3:.3f} ms")
