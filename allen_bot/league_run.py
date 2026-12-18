"""League v1 orchestrator (D45): AlphaStar-lite league with PFSP, run unattended overnight.

Each round r (main M_{r-1} -> M_r):
  1. Exploiters, trained in parallel, all 1v1 from M_{r-1}'s weights:
       EA_r  main-exploiter, score-aligned reward, vs frozen M_{r-1}
       EB_r  main-exploiter, "patient" style (death -0.5),  vs frozen M_{r-1}
       LE_r  league-exploiter (r >= 2), vs ALL past mains, PFSP-weighted
  2. PFSP weights: duel M_{r-1} vs every pool member; weight = max(0.05, (1 - p_main_win)^2).
  3. Main M_r: 6-player FFA from M_{r-1}; 50% of opponent seats from the weighted pool, rest scripted bots.
  4. Eval: league_eval_v2 (vs bots, M_r vs M_{r-1}) + duel M_r vs this round's exploiters.
Results append to runs/league/summary.jsonl. Shipping is decided by a human/agent afterwards.

    python -m allen_bot.league_run --rounds 3 --start-main runs/ppo_v2_ft5/final.pt --round1-ea runs/league_expl1/final.pt
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
CRITIC = "runs/shared_critic_v2_r2.pt"  # D50: --critic (wide net needs its own bundle)
EXTRA_TRAIN: list[str] = []  # --extra-train args appended to every train_ppo run (e.g. D47 --sd-curriculum)
SCORE_REWARD = ["death=-0.15", "unarmed_death=-0.05", "throw_cost=0", "kill=0.333"]
PATIENT_REWARD = ["death=-0.5", "unarmed_death=-0.15", "throw_cost=0", "kill=0.333"]
COMMON = ["--lr", "1.5e-4", "--shaping-anneal", "0.0001", "--shaping-floor", "0.1", "--gamma", "0.998",
          "--frame-skip", "2", "--privileged-critic", "--snapshot-every", "1000000000000", "--snapshot-max", "64"]


def log(msg: str) -> None:
    print(f"[league {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _default_envs_scale() -> float:
    try:
        kb = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1])
        return 0.75 if kb <= 13 * 1024 * 1024 else 0.5
    except (OSError, StopIteration, ValueError):
        return 0.5


def _pool_ok(ck: str) -> bool:
    """D54: scenario-only checkpoints (runs/*/scn/...) are weak fighters; keep them out of opponent pools."""
    return "/scn/" not in ck


def train_cmd(out: str, init: str, pool: list[str], weights: list[float] | None, reward: list[str], total: int,
              duel: bool, critic_init: str, critic_out: str, ent: float) -> list[str]:
    cmd = [PY, "-m", "allen_bot.train_ppo", "--total", str(total), "--out", out, "--init", init,
           "--snapshot-prob", "1.0" if duel else "0.5", "--pool-ckpts", *pool, "--reward", *reward,
           "--ent", str(ent), "--critic-init", critic_init, "--critic-out", critic_out,
           "--critic-warmup-updates", "20", "--save-every-steps", "5000000", *COMMON]
    cmd += EXTRA_TRAIN
    if weights:
        cmd += ["--pool-weights", *[f"{w:.4f}" for w in weights], "--pool-live"]  # D66: weights then track live
    else:
        cmd += ["--allow-unweighted-pool"]  # single-opponent / exploiter pools are uniform on purpose
    # ALLEN_ENVS_SCALE (1 = full) shrinks parallel games to keep RAM down on a shared PC. Default 0.75 when WSL
    # has a memory cap (<= 13 GB visible, so Windows stays usable), else 0.5.
    scale = float(os.environ.get("ALLEN_ENVS_SCALE", str(_default_envs_scale())))
    if duel:
        cmd += ["--active-players", "2", "--learner-seats", "1", "--envs", str(max(32, int(384 * scale)))]
    else:
        cmd += ["--active-players", "6", "--learner-seats", "3", "--envs", str(max(32, int(128 * scale)))]
    return cmd


def run_parallel(jobs: dict[str, list[str]], logdir: Path) -> None:
    procs = {}
    for name, cmd in jobs.items():
        fh = open(logdir / f"{name}.log", "w")
        log(f"start {name}")
        procs[name] = (subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT), fh)
    for name, (p, fh) in procs.items():
        rc = p.wait()
        fh.close()
        log(f"done {name} rc={rc}")
        if rc != 0:
            raise RuntimeError(f"{name} failed (rc={rc}); see {logdir / (name + '.log')}")


def duel(a: str, b: str, episodes: int) -> dict:
    from allen_bot.duel_eval import duel as _duel

    r = _duel(a, b, episodes=episodes, envs=128)
    r["p"] = float(r["a_win"].split("%")[0]) / 100.0
    return r


def main() -> None:
    global CRITIC
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--start-main", default="runs/ppo_v2_ft5/final.pt")
    ap.add_argument("--round1-ea", default=None, help="Already-trained round-1 main-exploiter (skips EA_1)")
    ap.add_argument("--expl-steps", type=int, default=5_000_000)  # D47: was 10M
    ap.add_argument("--main-steps", type=int, default=10_000_000)  # D47: was 20M
    ap.add_argument("--duel-episodes", type=int, default=200)
    ap.add_argument("--root", default="runs/league")
    ap.add_argument("--start-round", type=int, default=1)
    ap.add_argument("--extra-reward", nargs="*", default=[], help="KEY=VAL appended to every run's reward (e.g. D46 nav)")
    ap.add_argument("--extra-train", default="", help="extra train_ppo args, one string (e.g. '--sd-curriculum 0.3 0 20')")
    ap.add_argument("--refresh-scenarios", type=int, default=0,
                    help="D56: after each main, N-scenario refresher (with rehearsal to the main) becomes the new main")
    ap.add_argument("--refresh-steps", type=int, default=2_000_000)
    ap.add_argument("--refresh-critic", default="runs/shared_critic_grid_d53.pt")
    ap.add_argument("--critic", default=CRITIC, help="Shared long-lived critic bundle (D50: per net size)")
    args = ap.parse_args()
    EXTRA_TRAIN.extend(args.extra_train.split())
    CRITIC = args.critic
    global SCORE_REWARD, PATIENT_REWARD
    SCORE_REWARD = SCORE_REWARD + list(args.extra_reward)
    PATIENT_REWARD = PATIENT_REWARD + list(args.extra_reward)
    log(f"rewards: score={SCORE_REWARD} patient={PATIENT_REWARD}")

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "mains": [args.start_main], "exploiters": []}

    last_round = args.start_round + args.rounds - 1
    first_round = max(args.start_round, state.get("next_round", args.start_round))
    if first_round > args.start_round:
        log(f"resume: rounds before {first_round} already done (state.json)")
    # Crash-safe: rerunning the same command continues. Finished train jobs (final.pt) are skipped and
    # half-done ones continue from resume.pt inside train_ppo.
    for r in range(first_round, last_round + 1):
        main_prev = state["mains"][-1]
        rd = root / f"r{r}"
        rd.mkdir(exist_ok=True)
        log(f"=== round {r}: main {main_prev} ===")

        # 1. exploiters (parallel)
        jobs: dict[str, list[str]] = {}
        new_expl: list[str] = []
        if r == 1 and args.round1_ea:
            new_expl.append(args.round1_ea)
        else:
            jobs["EA"] = train_cmd(str(rd / "EA"), main_prev, [main_prev], None, SCORE_REWARD, args.expl_steps,
                                   True, CRITIC, str(rd / "critic_EA.pt"), 0.003)
            new_expl.append(str(rd / "EA" / "final.pt"))
        jobs["EB"] = train_cmd(str(rd / "EB"), main_prev, [main_prev], None, PATIENT_REWARD, args.expl_steps,
                               True, CRITIC, str(rd / "critic_EB.pt"), 0.003)
        new_expl.append(str(rd / "EB" / "final.pt"))
        if len(state["mains"]) >= 2:
            mains = [m for m in state["mains"] if _pool_ok(m) or m == main_prev]
            mw = [max(0.05, (1.0 - duel(main_prev, m, args.duel_episodes)["p"]) ** 2) if m != main_prev else 1.0
                  for m in mains]
            jobs["LE"] = train_cmd(str(rd / "LE"), main_prev, mains, mw, SCORE_REWARD, args.expl_steps,
                                   True, CRITIC, str(rd / "critic_LE.pt"), 0.003)
            new_expl.append(str(rd / "LE" / "final.pt"))
        run_parallel(jobs, rd)
        for ck in new_expl:  # e.g. round-1 EA trained by a separate process
            while not Path(ck).exists():
                log(f"waiting for {ck}")
                time.sleep(60)
        state["exploiters"] += new_expl

        # 2. PFSP weights for the main's pool
        pool = [ck for ck in state["exploiters"] + state["mains"] if _pool_ok(ck)]
        pfsp = []
        for ck in pool:
            d = duel(main_prev, ck, args.duel_episodes)
            w = max(0.05, (1.0 - d["p"]) ** 2)
            pfsp.append({"ckpt": ck, "main_win": d["a_win"], "weight": round(w, 4)})
            log(f"pfsp {ck}: main wins {d['a_win']} -> w {w:.3f}")
        (rd / "pfsp.json").write_text(json.dumps(pfsp, indent=2))

        # 3. main
        main_out = rd / "M"
        run_parallel({"M": train_cmd(str(main_out), main_prev, pool, [p["weight"] for p in pfsp], SCORE_REWARD,
                                     args.main_steps, False, CRITIC,
                                     CRITIC, 0.001)}, rd)
        new_main = str(main_out / "final.pt")
        if args.refresh_scenarios:  # D56: re-learn rooms without forgetting the main's fighting
            ms = rd / "MS"
            env_n = "128"
            cmd = [PY, "-m", "allen_bot.train_ppo", "--total", str(args.refresh_steps), "--out", str(ms),
                   "--init", new_main, "--scenarios", str(args.refresh_scenarios), "--active-players", "1",
                   "--learner-seats", "1", "--envs", env_n, "--grid-feats", "--privileged-critic",
                   "--no-critic-opt-load", "--critic-warmup-updates", "20",
                   "--reward", "death=-0.15", "unarmed_death=-0.05", "throw_cost=0", "kill=0.333",
                   "--shaping-anneal", "0.0001", "--shaping-floor", "0.1", "--lr", "3e-4", "--ent", "0.003", "--rehearse", "init", "--rehearse-states", "60000",
                   "--rehearse-coef", "1.0", "--critic-init", args.refresh_critic,
                   "--critic-out", args.refresh_critic]
            log(f"refresh: {' '.join(cmd)}")
            subprocess.run(cmd, check=True, stdout=open(rd / "MS.log", "a"), stderr=subprocess.STDOUT)
            new_main = str(ms / "final.pt")

        # 4. eval
        subprocess.run([PY, "-m", "allen_bot.league_eval_v2", "--ckpts", main_prev, new_main, "--min-episodes", "200",
                        "--out", str(rd / "league_eval.json")], check=False,
                       stdout=open(rd / "league_eval.log", "w"), stderr=subprocess.STDOUT)
        duels = [duel(new_main, e, args.duel_episodes) for e in new_expl]
        duels_prev = [duel(main_prev, e, args.duel_episodes) for e in new_expl]
        head2head = duel(new_main, main_prev, args.duel_episodes)
        row = {"round": r, "main_prev": main_prev, "main": new_main, "exploiters": new_expl,
               "prev_vs_expl": [d["a_win"] for d in duels_prev], "new_vs_expl": [d["a_win"] for d in duels],
               "new_vs_prev_1v1": head2head["a_win"], "pfsp": pfsp}
        with open(root / "summary.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        log(f"round {r} summary: {json.dumps(row)}")

        state["mains"].append(new_main)
        state["next_round"] = r + 1
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(state_path)


if __name__ == "__main__":
    main()
