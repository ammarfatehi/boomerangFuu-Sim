"""D51: greedy survival rate on held-out solo map-interaction scenarios (gate / boxes / open).

    python -m allen_bot.scenario_eval --ckpts runs/league/r5/M/final.pt runs/d51/scn/final.pt --episodes 300
Held-out layouts: scenario seed 7 (training uses seed 0).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from allen_bot.env import AllenVecEnv
from allen_bot.features import TOTAL_FEAT_DIM_GRID  # noqa: F401
from allen_bot.policy import ckpt_has_path
from allen_bot.policy import AllenPolicy
from allen_bot.scenarios import scenario_jsons


@torch.no_grad()
def scenario_eval(ckpt: str, episodes: int = 300, envs: int = 64, seed: int = 7) -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    jsons = scenario_jsons(60, seed=seed)
    metas = [json.loads(j)["_meta"] for j in jsons]
    kinds = [m["kind"] for m in metas]
    tsides = [m.get("tside", "front") for m in metas]  # D53
    env = AllenVecEnv(num_envs=envs, learner_seats=1, active_players=1, seed=seed, oob_feats=True, grid_feats=True,
                      path_feats=ckpt_has_path(ckpt), arena_jsons=jsons)
    env.shaping_scale = 0.0
    pol = AllenPolicy.from_checkpoint(ckpt, obs_dim=env.obs_dim, device=dev, actor_only=True).eval()
    obs = env.reset(seed)
    res: dict[str, list[float]] = {"gate": [], "boxes": [], "open": []}
    by_side: dict[str, list[float]] = {"front": [], "side": [], "behind": []}
    n, steps = 0, 0
    while n < episodes and steps < 100_000:
        lg = pol.actor_logits(torch.as_tensor(obs, device=dev))
        obs, *_ = env.step(torch.stack([x.argmax(-1) for x in lg], -1).cpu().numpy())
        steps += 1
        for inf in env.pop_infos():
            res[kinds[inf["arena"]]].append(float(inf["win"]))
            by_side[tsides[inf["arena"]]].append(float(inf["win"]))
            n += 1
    out = {k: f"{100 * np.mean(v):.1f}% (n={len(v)})" for k, v in res.items() if v}
    out.update({f"safe_{k}": f"{100 * np.mean(v):.1f}%" for k, v in by_side.items() if v})
    out["all"] = f"{100 * np.mean(sum(res.values(), [])):.1f}%"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=300)
    args = ap.parse_args()
    for ck in args.ckpts:
        print(json.dumps({"ckpt": ck, **scenario_eval(ck, args.episodes)}), flush=True)


if __name__ == "__main__":
    main()
