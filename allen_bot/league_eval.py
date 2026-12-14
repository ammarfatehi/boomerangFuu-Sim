"""Compare checkpoints with large evals (1 seat vs 5). python -m allen_bot.league_eval ckpt1 ckpt2 ... [--envs 128]"""
import argparse, json
import numpy as np, torch
from allen_bot.train_puffer import PufferAllenEnv, evaluate_vs, make_policy

ap = argparse.ArgumentParser(); ap.add_argument("ckpts", nargs="+"); ap.add_argument("--envs", type=int, default=128)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(2)
pol = make_policy(PufferAllenEnv(num_envs=1, learner_seats=1), dev)
for ck in args.ckpts:
    pol.load_state_dict(torch.load(ck, map_location=dev)); pol.eval()
    row = {"ckpt": ck}
    for opp in ("aimbot", "chaser"):
        for greedy in (False, True):
            r = evaluate_vs(pol, dev, opp, envs=args.envs, greedy=greedy, seed=777)
            w, n = r["win_per_seat"], r["episodes"]
            row[f"{opp}{'_g' if greedy else ''}"] = f"{w*100:.1f}% +-{196*np.sqrt(max(w*(1-w),1e-9)/max(n,1)):.1f} (n={n}, k/seat {r['kills_per_seat']:.2f})"
    print(json.dumps(row), flush=True)
