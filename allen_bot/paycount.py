"""What would a practice bot's pay (--bias) bring a round, and to whom? To be asked before a bot is trained with it (rule from D250, D268, D280): the nets that have the asked style must get clearly more than
those that do not, a net that has learned nothing yet must get something for it now and then, and standing still or dashing about must not pay.
   python -m allen_bot.paycount PROCS "ARM: box_slash_close_open=0.9 pace_few=1 ..." ["ARM2: ..."] --nets NET.pt [NET.pt ..] [--kill .1 --death -.15] [--steps 900] [--envs 32]
A row: pay a round = kills x --kill + deaths x --death + what the training's own _bias_pay gave (pace_now adds up to nothing over a round and is left out), and the share of the kills the style pay counted."""
import argparse
import os
from pathlib import Path

import numpy as np

FOES = ("PC_s55", "ALW_1", "SA_118", "GP_far")


def play(job) -> dict:
    net, arm, bias, foes, steps, n = job
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(5)
    from allen_bot import env as E
    from allen_bot import preflight as F
    from allen_bot.lstm import Runner
    N, old = n * len(foes), E.AllenVecEnv.__init__

    def init(self, *a, **k):
        old(self, *a, **{**k, "bias": dict(bias)})
    E.AllenVecEnv.__init__ = init
    try:
        env, p = F._duel(net, foes, N, 5, each=n)
    finally:
        E.AllenVecEnv.__init__ = old
    run, real = Runner(p, N), env._bias_pay
    q = dict(net=net, arm=arm, kills=0, deaths=0, style=0.0, ticks=0, dashes=0, rounds=0)

    def spy(stats, obs2, up, alive_now, live, wh, fin):
        pay = real(stats, obs2, up, alive_now, live, wh, fin)
        q["style"] += float(pay[:, 0].sum())
        q["kills"] += int(((stats[:, 0, 0] > 0) & live).sum())
        q["dashes"] += int(((stats[:, 0, 13] > 0) & live).sum())
        q["ticks"] += int(live.sum())
        return pay
    env._bias_pay = spy
    with torch.no_grad():
        for _ in range(steps):
            env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(env.learner_obs())))], -1))
            run.reset(env.ended)
            for x in env.pop_infos():
                q["rounds"] += 1
                q["deaths"] += int(not x["win"] and not x["draw"])
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("procs", type=int); ap.add_argument("arms", nargs="+"); ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--kill", type=float, default=0.1); ap.add_argument("--death", type=float, default=-0.15); ap.add_argument("--steps", type=int, default=900); ap.add_argument("--envs", type=int, default=32)
    a = ap.parse_args()
    from allen_bot.boxes import MAPS
    from allen_bot.cores import CHECKS, crew
    os.environ.setdefault("ALLEN_ARENAS", MAPS); os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1")
    foes = [f"past:{Path.home()}/.bfu/league/{f}.pt" for f in FOES]
    arms = {x.partition(":")[0]: {k: float(v) for k, v in (y.split("=") for y in x.partition(":")[2].split())} for x in a.arms}
    jobs = [(os.path.expanduser(n), arm, b, foes, a.steps, a.envs) for arm, b in arms.items() for n in a.nets]
    with crew(*CHECKS).Pool(min(a.procs, len(jobs))) as p:
        R = p.map(play, jobs, chunksize=1)
    print(f"{'asked':14s} {'net':28s} pay a round | of it style  kills  deaths | style pay a kill | dashes a minute  seconds a round  rounds")
    for q in R:
        n = max(q["rounds"], 1); k, d, s = q["kills"] / n, q["deaths"] / n, q["style"] / n
        print(f"{q['arm']:14s} {(Path(q['net']).parent.name + '/' + Path(q['net']).stem)[-28:]:28s} {k * a.kill + d * a.death + s:+10.3f}  | {s:10.3f} {k:6.2f} {d:7.2f} | {s / max(k, 1e-9):16.2f} | "
              f"{q['dashes'] / max(q['ticks'] / 3600, 1e-9):15.0f} {q['ticks'] / 60 / n:16.1f} {q['rounds']:7d}")


if __name__ == "__main__":
    main()
