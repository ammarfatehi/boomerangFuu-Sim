"""Train allen-bot with PufferLib 3.0 PPO (run inside WSL2; PufferLib won't build on Windows).

python -m allen_bot.train_puffer --total 50_000_000 --envs 128 --out runs/v1
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import pufferlib
import pufferlib.models
import pufferlib.pufferl as pufferl
import pufferlib.spaces
from gymnasium import spaces

from allen_bot.env import ACTION_NVEC, OBS_DIM, AllenVecEnv
from allen_bot.gate import fair
from allen_bot.policy import AllenPolicy, HIDDEN
from allen_bot.reward import RewardCfg


class PufferAllenEnv(pufferlib.PufferEnv):
    def __init__(self, **env_kw):
        self.inner = AllenVecEnv(**env_kw)
        self.single_observation_space = spaces.Box(-2.0, 2.0, (OBS_DIM,), np.float32)
        self.single_action_space = spaces.MultiDiscrete(list(ACTION_NVEC))
        self.num_agents = self.inner.num_agents
        self.agents_per_batch = self.num_agents  # PuffeRL reads this name for LSTM state slots
        super().__init__()

    def reset(self, seed=None):
        self.observations[:] = self.inner.reset(seed)
        return self.observations, []

    def step(self, actions):
        obs, rew, term, trunc, mask = self.inner.step(actions)
        self.observations[:] = obs
        self.rewards[:] = rew
        # Dead rows (mask False): PuffeRL 3.0 ignores masks, so mark them terminal every tick. Their reward
        # is 0 and obs is 0, so advantage -> 0 and they don't leak returns across the death boundary.
        self.terminals[:] = term | ~mask
        self.truncations[:] = trunc
        self.masks[:] = True
        return self.observations, self.rewards, self.terminals, self.truncations, self.inner.pop_infos()

    def close(self):
        pass


def make_policy(env, device):
    base = AllenPolicy(HIDDEN)
    return pufferlib.models.LSTMWrapper(env, base, input_size=HIDDEN, hidden_size=HIDDEN).to(device)


@torch.no_grad()
def evaluate_vs(policy, device, opponent: str, learner_seats: int = 1, envs: int = 64, ticks: int = 4600, seed: int = 1234,
                frame_skip: int = 2, greedy: bool = False):
    """Learner (sampling) in `learner_seats` seats vs a fixed opponent type. Returns per-seat win rate etc."""
    mix = {"aimbot": (1, 0, 0), "chaser": (0, 1, 0), "spammer": (0, 0, 1)}[opponent]
    env = AllenVecEnv(num_envs=envs, learner_seats=learner_seats, opp_mix=mix, aimbot_skill=(1.0, 1.0), seed=seed,
                      frame_skip=frame_skip)
    env.shaping_scale = 0.0
    n = env.num_agents
    h = torch.zeros(n, HIDDEN, device=device)
    c = torch.zeros(n, HIDDEN, device=device)
    obs = env.reset()
    infos, t = [], 0
    while t < ticks // frame_skip or (fair(infos, envs) is None and t < 4 * ticks):  # every match counts with as many rounds as the others
        t += 1
        state = {"lstm_h": h, "lstm_c": c}
        logits, _ = policy.forward_eval(torch.as_tensor(obs, device=device), state)
        if greedy:
            act = torch.stack([lg.argmax(-1) for lg in logits], -1)
        else:
            act, _, _ = pufferlib.pytorch.sample_logits(logits)
        h, c = state["lstm_h"], state["lstm_c"]
        obs, *_ = env.step(act.cpu().numpy())
        infos += env.pop_infos()
        new = torch.as_tensor(np.repeat(env.ended, learner_seats), device=device)
        h[new], c[new] = 0.0, 0.0  # a new round starts without the memory of the last one
    infos = fair(infos, envs) or infos
    if not infos:
        return {"episodes": 0}
    wins = np.mean([i["win"] for i in infos])
    return {
        "episodes": len(infos),
        "win_per_seat": float(wins / learner_seats),  # chance level = 1/6
        "kills_per_seat": float(np.mean([i["kills"] for i in infos]) / learner_seats),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=50_000_000)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--learner-seats", type=int, default=3)
    ap.add_argument("--opp-mix", type=float, nargs=3, default=(0.6, 0.2, 0.2))
    ap.add_argument("--skill", type=float, nargs=2, default=(0.3, 1.0))
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--frame-skip", type=int, default=2)
    ap.add_argument("--shaping-anneal", type=float, default=0.6, help="fraction of training over which shaping -> 0")
    ap.add_argument("--shaping-floor", type=float, default=0.0,
                    help="never anneal shaping below this (potential-based shaping keeps the optimal policy, so a floor is safe)")
    ap.add_argument("--snapshot-prob", type=float, default=0.0, help="chance an opponent seat is a frozen past policy")
    ap.add_argument("--snapshot-every-steps", type=int, default=4_000_000)
    ap.add_argument("--eval-every-steps", type=int, default=5_000_000)
    ap.add_argument("--eval-envs", type=int, default=48)
    ap.add_argument("--out", default="runs/v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="checkpoint to warm-start from")
    ap.add_argument("--critic-warmup-epochs", type=int, default=0,
                    help="after --init: for this many epochs only the value head keeps its updates (protects a BC actor from a random critic)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)  # tiny per-tick tensors: more threads only adds contention (7.3 -> 4.8 ms/tick)

    env = PufferAllenEnv(num_envs=args.envs, learner_seats=args.learner_seats, opp_mix=tuple(args.opp_mix),
                         aimbot_skill=tuple(args.skill), seed=args.seed,
                         reward_cfg=RewardCfg(gamma=args.gamma), frame_skip=args.frame_skip)
    policy = make_policy(env, device)
    if args.init:
        policy.load_state_dict(torch.load(args.init, map_location=device))
    pool = None
    if args.snapshot_prob > 0:
        from allen_bot.snapshot import SnapshotPool
        pool = SnapshotPool(make_policy(env, device), device, seed=args.seed)
        pool.add(policy.state_dict())
        env.inner.pool, env.inner.snapshot_prob = pool, args.snapshot_prob
    next_snap = args.snapshot_every_steps

    config = dict(
        seed=args.seed, torch_deterministic=False, cpu_offload=False, device=device, optimizer="adam",
        anneal_lr=True, precision="float32", total_timesteps=args.total, learning_rate=args.lr,
        gamma=args.gamma, gae_lambda=0.95, update_epochs=2, clip_coef=0.2, vf_coef=0.5, vf_clip_coef=0.2,
        max_grad_norm=0.5, ent_coef=args.ent, adam_beta1=0.9, adam_beta2=0.999, adam_eps=1e-8,
        data_dir=str(out / "ckpt"), checkpoint_interval=200, batch_size="auto",
        minibatch_size=max(64, (env.num_agents * 64) // 4 // 64 * 64), use_rnn=True,
        max_minibatch_size=32768, bptt_horizon=64, compile=False, compile_mode="default", compile_fullgraph=False,
        vtrace_rho_clip=1.0, vtrace_c_clip=1.0, prio_alpha=0.0, prio_beta0=1.0, env="allen_bot",
    )
    pufferl.PuffeRL.print_dashboard = lambda *a, **k: None  # we log to jsonl instead
    trainer = pufferl.PuffeRL(config, env, policy)
    log = open(out / "metrics.jsonl", "a")
    t0 = time.time()
    best = -1.0
    next_eval = args.eval_every_steps
    recent: list[dict] = []  # rolling training-episode stats (episodes are ~70 epochs long)
    while trainer.global_step < args.total:
        frac = trainer.global_step / args.total
        env.inner.shaping_scale = max(args.shaping_floor, 1.0 - frac / max(args.shaping_anneal, 1e-6))
        stats = trainer.evaluate()
        for i in range(len(stats.get("win", []))):
            recent.append({k: stats[k][i] for k in ("win", "learner_return", "kills") if k in stats and i < len(stats[k])})
        recent = recent[-400:]
        rec = {f"train/{k}": float(np.mean([r[k] for r in recent if k in r])) for k in ("win", "learner_return", "kills")} if recent else {}
        rec["train/episodes_window"] = len(recent)
        frozen = None
        if trainer.epoch < args.critic_warmup_epochs:
            frozen = {k: v.detach().clone() for k, v in policy.state_dict().items() if "critic" not in k}
        trainer.train()
        if frozen is not None:
            policy.load_state_dict(frozen, strict=False)
        rec.update({f"loss/{k}": v for k, v in trainer.losses.items()})
        if pool is not None and trainer.global_step >= next_snap:
            pool.add({k: v.detach().clone() for k, v in policy.state_dict().items()})
            next_snap += args.snapshot_every_steps
            rec["pool_size"] = len(pool)
        rec.update(step=trainer.global_step, epoch=trainer.epoch, sps=trainer.global_step / (time.time() - t0),
                   shaping=env.inner.shaping_scale, time=time.time() - t0)
        if trainer.global_step >= next_eval or trainer.global_step >= args.total:
            next_eval += args.eval_every_steps
            policy.eval()
            for opp in ("aimbot", "chaser"):
                for greedy in (False, True):
                    r = evaluate_vs(policy, device, opp, envs=args.eval_envs, frame_skip=args.frame_skip, greedy=greedy)
                    tag = f"eval_{opp}" + ("_greedy" if greedy else "")
                    rec.update({f"{tag}/{k}": v for k, v in r.items()})
            policy.train()
            score = max(rec.get("eval_aimbot/win_per_seat", 0.0), rec.get("eval_aimbot_greedy/win_per_seat", 0.0)) \
                + 0.5 * max(rec.get("eval_chaser/win_per_seat", 0.0), rec.get("eval_chaser_greedy/win_per_seat", 0.0))
            torch.save(policy.state_dict(), out / "latest.pt")
            if score > best:
                best = score
                torch.save(policy.state_dict(), out / "best.pt")
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    torch.save(policy.state_dict(), out / "final.pt")
    trainer.utilization.stop()  # PuffeRL starts a GPU-usage thread that otherwise keeps the process alive
    log.close()
    os._exit(0)


if __name__ == "__main__":
    main()
