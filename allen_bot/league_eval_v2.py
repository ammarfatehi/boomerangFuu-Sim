"""Large-n league evaluation (n >= 150 per opponent, 95% CI) for v2 checkpoints and end-to-end numpy submissions.

Usage:
  # Rank v2 PyTorch checkpoints (1 learner seat vs 5 opponents)
  python -m allen_bot.league_eval_v2 --ckpts runs/ppo_v2/ckpt_20M.pt runs/ppo_v2/best.pt --min-episodes 200

  # Head-to-head end-to-end numpy submission comparison: shipped v1 (v3@32M) vs new v2
  python -m allen_bot.league_eval_v2 --compare-submissions --weights-v2 allen_bot/weights_v2.npz --min-episodes 200
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from allen_bot.env import AllenVecEnv
from allen_bot.gate import fair


def ci95(p: float, n: int) -> float:
    """95% normal-approx half-width (percent points when multiplied by 100)."""
    if n <= 0:
        return 0.0
    from allen_bot.gate import _ci
    return _ci(p, n)


def fmt_stat(res: dict) -> str:
    w, n, k = res["win_per_seat"], res["episodes"], res["kills_per_seat"]
    return f"{w * 100:.1f}% +/- {ci95(w, n) * 100:.1f}% (n={n}, k/seat {k:.2f})"


def eval_v2_ckpt(
    ckpt: str,
    opponent: str,
    *,
    greedy: bool,
    envs: int = 96,
    min_episodes: int = 200,
    seed: int = 777,
    frame_skip: int = 2,
    device: str = "auto",
) -> dict:
    import torch
    from allen_bot.policy import AllenPolicy, HIDDEN

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    sd = torch.load(ckpt, map_location=dev, weights_only=True)
    from allen_bot.features import TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_OOB
    from allen_bot.policy import ckpt_has_grid, ckpt_obs_dim
    from allen_bot.features import TOTAL_FEAT_DIM_PATH
    grid = ckpt_has_grid(sd)
    odim = ckpt_obs_dim(sd)
    pol = AllenPolicy.from_checkpoint(sd, obs_dim=odim, device=dev, actor_only=True)  # D48 pad, D50 size
    pol.eval()

    mix = {"aimbot": (1, 0, 0), "chaser": (0, 1, 0), "spammer": (0, 0, 1)}[opponent]
    env = AllenVecEnv(
        num_envs=envs,
        learner_seats=1,
        opp_mix=mix,
        aimbot_skill=(1.0, 1.0),
        seed=seed,
        frame_skip=frame_skip,
        obs_version=2,
        use_features=True,
        grid_feats=grid,
        path_feats=(odim == TOTAL_FEAT_DIM_PATH),
        oob_feats=True,  # D48: old 770 ckpts are zero-padded on load, so this is exact for them
    )
    env.shaping_scale = 0.0
    obs = env.reset()
    infos: list[dict] = []
    max_decisions = 25000 // frame_skip
    with torch.no_grad():
        for _ in range(max_decisions):
            logits = pol.actor_logits(torch.as_tensor(obs, dtype=torch.float32, device=dev))
            if greedy:
                act = torch.stack([lg.argmax(dim=-1) for lg in logits], dim=-1)
            else:
                act = torch.stack([torch.distributions.Categorical(logits=lg).sample() for lg in logits], dim=-1)
            obs, *_ = env.step(act.cpu().numpy())
            infos.extend(env.pop_infos())
            if fair(infos, envs, -(-min_episodes // envs)) is not None:
                break
    infos = fair(infos, envs) or infos

    w = float(np.mean([i["win"] for i in infos])) if infos else 0.0
    k = float(np.mean([i["kills"] for i in infos])) if infos else 0.0
    return {
        "episodes": len(infos),
        "win_per_seat": w,
        "ci95": ci95(w, len(infos)),
        "kills_per_seat": k,
        "deaths": float(np.mean([i.get("deaths", 0.0) for i in infos])) if infos else 0.0,
        "zone_deaths": float(np.mean([i.get("zone_deaths", 0.0) for i in infos])) if infos else 0.0,
        "reached_sd": float(np.mean([i.get("reached_sd", 0.0) for i in infos])) if infos else 0.0,
    }


def eval_submission_bot(
    bot_factory,
    *,
    obs_version: int,
    opponent: str,
    envs: int = 64,
    min_episodes: int = 200,
    seed: int = 4242,
) -> dict:
    """End-to-end eval of a pure-numpy submission class (one instance per match, own frame_skip)."""
    if obs_version >= 2:  # it was given 269 of the 277 numbers and no map state: half blind (D243)
        raise ValueError("a v2 bot reads the zone and the map, which this old measurement does not give: use field_eval or quickexam")
    mix = {"aimbot": (1, 0, 0), "chaser": (0, 1, 0), "spammer": (0, 0, 1)}[opponent]
    env = AllenVecEnv(
        num_envs=envs,
        learner_seats=1,
        opp_mix=mix,
        aimbot_skill=(1.0, 1.0),
        seed=seed,
        frame_skip=1,
        obs_version=obs_version,
        use_features=False,
    )
    env.shaping_scale = 0.0
    bots = [bot_factory(seed + i) for i in range(envs)]
    ai = env.get_arena_indices()
    for e, b in enumerate(bots):
        b.reset()
        hook = getattr(b, "on_round_start", None)
        if callable(hook):
            hook(env.arena_infos[int(ai[e])])

    infos: list[dict] = []
    max_ticks = 30000
    for _ in range(max_ticks):
        obs = env.learner_obs()
        a5 = np.stack([b.act(o) for b, o in zip(bots, obs)], axis=0)
        env._decode_override = a5
        prev_alive = env.alive[:, 0].copy()
        _obs2, _rew, term, _trunc, _mask = env.step(np.zeros((envs, 4), dtype=np.int64))
        cur_alive = env.alive[:, 0]
        restarted = (cur_alive & ~prev_alive) | (term & cur_alive)
        if restarted.any():
            ai = env.get_arena_indices()
            for e in np.nonzero(restarted)[0]:
                bots[e].reset()
                hook = getattr(bots[e], "on_round_start", None)
                if callable(hook):
                    hook(env.arena_infos[int(ai[e])])
        infos.extend(env.pop_infos())
        if fair(infos, envs, -(-min_episodes // envs)) is not None:
            break
    infos = fair(infos, envs) or infos

    w = float(np.mean([i["win"] for i in infos])) if infos else 0.0
    k = float(np.mean([i["kills"] for i in infos])) if infos else 0.0
    return {
        "episodes": len(infos),
        "win_per_seat": w,
        "ci95": ci95(w, len(infos)),
        "kills_per_seat": k,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=[])
    ap.add_argument("--compare-submissions", action="store_true")
    ap.add_argument("--weights-v1", default="allen_bot/weights.npz")
    ap.add_argument("--weights-v2", default="allen_bot/weights_v2.npz")
    ap.add_argument("--opponents", nargs="+", default=["aimbot", "chaser"])
    ap.add_argument("--envs", type=int, default=96)
    ap.add_argument("--sub-envs", type=int, default=64)
    ap.add_argument("--min-episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", default=None, help="Optional JSON file to write structured results")
    args = ap.parse_args()

    results: dict = {"ckpts": [], "submissions": []}
    t0 = time.time()

    if args.ckpts:
        import torch

        torch.set_num_threads(2)
        for ck in args.ckpts:
            row: dict = {"ckpt": ck, "metrics": {}}
            pretty = {"ckpt": ck}
            for opp in args.opponents:
                for greedy in (False, True):
                    r = eval_v2_ckpt(
                        ck, opp, greedy=greedy, envs=args.envs, min_episodes=args.min_episodes, seed=args.seed
                    )
                    tag = f"{opp}{'_g' if greedy else ''}"
                    row["metrics"][tag] = r
                    pretty[tag] = fmt_stat(r) + (f", zone_death {r['zone_deaths']:.3f}, death {r['deaths']:.3f}, sd {r['reached_sd']:.2f}" if "zone_deaths" in r else "")
            results["ckpts"].append(row)
            print(json.dumps(pretty), flush=True)

    if args.compare_submissions:
        from allen_bot.submission import AllenBot
        from allen_bot.submission_v2 import AllenBotV2

        entries = [
            ("shipped_v1_greedy", 1, lambda s: AllenBot(weights_path=args.weights_v1, greedy=True, seed=s)),
            ("new_v2_greedy", 2, lambda s: AllenBotV2(weights_path=args.weights_v2, greedy=True, seed=s)),
            ("new_v2_sampled", 2, lambda s: AllenBotV2(weights_path=args.weights_v2, greedy=False, seed=s)),
        ]
        for name, ver, factory in entries:
            row = {"agent": name, "obs_version": ver, "metrics": {}}
            pretty = {"agent": name}
            for opp in args.opponents:
                r = eval_submission_bot(
                    factory,
                    obs_version=ver,
                    opponent=opp,
                    envs=args.sub_envs,
                    min_episodes=args.min_episodes,
                    seed=args.seed,
                )
                row["metrics"][opp] = r
                pretty[opp] = fmt_stat(r)
            results["submissions"].append(row)
            print(json.dumps(pretty), flush=True)

    results["elapsed_s"] = round(time.time() - t0, 1)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"Eval finished in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
