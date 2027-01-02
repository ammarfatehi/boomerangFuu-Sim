"""Row 227: does a bot squish, and does it do it on purpose? On Maze alone, against the four foes of boxes.py, each bot with its own dice.
   bfu run allen_bot/probes/squishes.py NET.pt [NET.pt ..] [--steps 2400]     (the bots it came from first)
A row: enemies squished per 100 rounds; switches hit a round; of the switches hit, how many squished him: a bot that only hits more switches by accident keeps that share, one that does it on purpose raises it."""
import argparse
import os
from pathlib import Path

import numpy as np

FOES = ("PC_s55", "ALW_1", "SA_118", "GP_far")


def play(job) -> dict:
    net, steps, n, seed = job
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed)
    from allen_bot import env as E
    from allen_bot import preflight as F
    from allen_bot.lstm import Runner
    N, old = n * len(FOES), E.AllenVecEnv.__init__

    def init(self, *a, **k):
        old(self, *a, **{**k, "bias": dict(box_squish_far_open=1.0, box_squish_close_open=1.0)})
    E.AllenVecEnv.__init__ = init
    try:
        env, p = F._duel(net, [f"past:{Path.home()}/.bfu/league/{f}.pt" for f in FOES], N, seed, each=n)
    finally:
        E.AllenVecEnv.__init__ = old
    run, real = Runner(p, N), env._bias_pay
    q = dict(net=net, seed=seed, rounds=0, won=0., kills=0, flat=0, me=0, hits=0, pay=0.)

    def spy(stats, obs2, up, alive_now, live, wh, fin):
        pay = real(stats, obs2, up, alive_now, live, wh, fin); x = env.vec.get_tick_extra(); kill = (stats[:, 0, 0] > 0) & live
        q["pay"] += float(pay.sum()); q["kills"] += int(kill.sum()); q["flat"] += int((kill & (x[:, 1, 7] > 0)).sum()); q["me"] += int(((x[:, 0, 7] > 0) & live).sum()); q["hits"] += int((x[:, 0, 2] * live).sum())
        return pay
    env._bias_pay = spy
    with torch.no_grad():
        for _ in range(steps):
            env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(env.learner_obs())))], -1)); run.reset(env.ended)
            for x in env.pop_infos():
                q["rounds"] += 1; q["won"] += bool(x["win"]) + .5 * bool(x["draw"])
    return q


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+"); ap.add_argument("--maps", default="maze", help="maze~1,maze~2,maze~3: every round starts at a doorway (eval_bots.at_the_door)"); ap.add_argument("--steps", type=int, default=2400); ap.add_argument("--envs", type=int, default=32); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--seeds", type=int, nargs="+", default=[5])
    a = ap.parse_args(); os.environ.update(ALLEN_ARENAS=a.maps); os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1")
    from allen_bot.cores import CHECKS, crew
    nets = [os.path.expanduser(n) for n in a.nets]; jobs = [(n, a.steps, a.envs, s) for s in a.seeds for n in nets]
    with crew(*CHECKS).Pool(min(a.procs, len(jobs))) as p: R = p.map(play, jobs, chunksize=1)
    print(f"{'net':28s} rounds  wins | squished him, of 100 rounds | share of its kills | was squished | switches hit a round | hits that squished him | pay a round at 1")
    for n in nets:
        q = {k: sum(r[k] for r in R if r["net"] == n) for k in ("rounds", "won", "kills", "flat", "me", "hits", "pay")}; m = max(q["rounds"], 1)
        print(f"{(Path(n).parent.name + '/' + Path(n).stem)[-28:]:28s} {m:6d} {100 * q['won'] / m:4.0f}% | {100 * q['flat'] / m:13.1f} +- {100 * q['flat'] ** .5 / m:.1f}       | {100 * q['flat'] / max(q['kills'], 1):17.1f}% | {100 * q['me'] / m:12.1f} | {q['hits'] / m:20.2f} | {100 * q['flat'] / max(q['hits'], 1):21.1f}% | {q['pay'] / m:.3f}")


if __name__ == "__main__":
    main()
