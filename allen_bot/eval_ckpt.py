"""Evaluate a checkpoint 1-vs-5, sampled and greedy.  python -m allen_bot.eval_ckpt runs/bc2/bc.pt"""
import json, sys
import torch
from allen_bot.train_puffer import PufferAllenEnv, evaluate_vs, make_policy

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)
pol = make_policy(PufferAllenEnv(num_envs=1, learner_seats=1), dev)
pol.load_state_dict(torch.load(sys.argv[1], map_location=dev)); pol.eval()
for greedy in (False, True):
    for opp in ("aimbot", "chaser"):
        print(json.dumps({"ckpt": sys.argv[1], "greedy": greedy, "opp": opp, **evaluate_vs(pol, dev, opp, envs=48, greedy=greedy)}), flush=True)
