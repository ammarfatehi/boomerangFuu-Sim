"""Allen, on 20270102_025111 maze r5: "the bot thought it was able to slash me, but I was next to a corner". Does a bot know that a wall is between us when it slashes?
   bfu run allen_bot/probes/corner.py NET.pt [NET.pt ..]
Every look at which it may slash and he is within 3 units: the line from body to body is open, or cut by a wall; cut at a corner = open again if one of us stood .6 to the side; else deep.
chance = what the net gives all its slashes together; kills = he is dead within .27 s of a slash pressed there."""
import argparse
import os
from pathlib import Path

import numpy as np

FOES = ("PC_s55", "ALW_1", "SA_118", "GP_far")
BANDS = ((0, 1.6), (1.6, 2.2), (2.2, 3.0))


def play(job):
    net, steps, n, seed, maps = job
    os.environ["ALLEN_ARENAS"] = maps
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed)
    from allen_bot import preflight as F
    from allen_bot.livemap import LiveMap
    from allen_bot.lstm import Runner
    from allen_bot.menu import MOVES
    from bfu_sim.env import BoomerangFuEnv
    N = n * len(FOES); env, p = F._duel(net, [f"past:{Path.home()}/.bfu/league/{f}.pt" for f in FOES], N, seed, each=n)
    infos = []
    for a in env.vec.arena_ids:
        e = BoomerangFuEnv(arena_id=a, active_players=2, powerups_enabled=False); e.reset(seed=1); infos.append(e.get_map_info())
    lm = LiveMap(infos, N); half = np.array([[m["size"][0] / 2, m["size"][1] / 2] for m in infos]); mid = np.array([m["center"] for m in infos])
    run = Runner(p, N); sl = np.array([k == "slash" for k, _ in MOVES]); R, late = [], []

    def cut(w, a, b):
        d = b - a; L = np.hypot(*d.T).clip(1e-3); u = d / L[:, None]; f = lambda x: x.astype(np.float32)
        return lm.cast(w, f(a[:, 0]), f(a[:, 1]), f(u[:, 0]), f(u[:, 1]), f(L), .01)[0]
    with torch.no_grad():
        for t in range(steps):
            pr = torch.softmax(run.logits(torch.from_numpy(np.array(env.learner_obs())))[0], -1); act = torch.multinomial(pr, 1)[:, 0].numpy(); ps = pr.numpy()[:, sl].sum(-1)
            o = np.asarray(env.vec.get_observations()); ai = np.asarray(env.vec.get_arena_indices()); alive = np.asarray(env.vec.get_alive())[:, :2].all(1)
            mw, _, pb = (np.asarray(x) for x in env.vec.get_map_dynamic()); lm.sync(ai, mw, pb)
            a, b = (o[:, s, :2] * half[ai] + mid[ai] for s in (0, 1)); d = np.hypot(*(a - b).T)
            w = np.nonzero(alive & (d < 3.) & (ps > 0))[0]
            if w.size:
                c = cut(w, a[w], b[w]); u = (b[w] - a[w]) / d[w, None].clip(1e-3); s = np.stack([-u[:, 1], u[:, 0]], -1) * .6
                free = np.any([~cut(w, a[w] + k * s, b[w]) | ~cut(w, a[w], b[w] + k * s) for k in (1, -1)], 0)
                R += [[len(late), d[i], 0 if not c[j] else 1 if free[j] else 2, ps[i], sl[act[i]], 0, ai[i]] for j, i in enumerate(w)]; late += [(t, i) for i in w]
            env.step(act[:, None]); run.reset(env.ended); env.pop_infos()
            DIED.setdefault(t, set()).update(np.nonzero(died(env))[0].tolist())
    R = np.array(R, float)
    for r, (t, i) in zip(R, late): r[5] = any(i in DIED.get(q, ()) for q in range(t, t + 8))
    return net, R


DIED: dict = {}
LAST = {}


def died(env):
    """the learner's kills in the step just played"""
    return LAST["kill"]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+"); ap.add_argument("--maps", default="maze,rooms,enclosed"); ap.add_argument("--steps", type=int, default=2400); ap.add_argument("--envs", type=int, default=24)
    ap.add_argument("--procs", type=int, default=6); ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6]); a = ap.parse_args()
    os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1"); os.environ["ALLEN_ARENAS"] = a.maps
    from allen_bot.cores import CHECKS, crew
    jobs = [(os.path.expanduser(n), a.steps, a.envs, s, a.maps) for s in a.seeds for n in a.nets]
    with crew(*CHECKS).Pool(min(a.procs, len(jobs))) as p: out = p.map(one, jobs, chunksize=1)
    for n in dict.fromkeys(j[0] for j in jobs):
        R = np.concatenate([r for m, r in out if m == n]); S = R[R[:, 4] > 0]
        print(f"\n{Path(n).stem}: {len(S)} slashes within 3 units, {100 * (S[:, 2] > 0).mean():.1f}% of them with a wall between us ({100 * (S[:, 2] == 1).mean():.1f}% at a corner)")
        print(f"{'distance':10s}" + "".join(f"| {x:38s}" for x in ("line open", "cut at a corner", "cut, deep"))); print(" " * 10 + "| looks   chance  slashes  they kill     " * 3)
        for lo, hi in BANDS:
            row = f"{lo:.1f}-{hi:.1f}   "
            for k in range(3):
                q = R[(R[:, 1] >= lo) & (R[:, 1] < hi) & (R[:, 2] == k)]; s = q[q[:, 4] > 0]
                row += f"| {len(q):6d} {100 * q[:, 3].mean() if len(q) else 0:6.1f}% {len(s):7d} {100 * s[:, 5].mean() if len(s) else 0:8.1f}%      "
            print(row)


def one(job):
    from allen_bot import env as E
    DIED.clear()
    old = E.AllenVecEnv.__init__

    def init(self, *a, **k):
        old(self, *a, **{**k, "bias": dict(box_squish_far_open=1.0)})
        real = self._bias_pay

        def spy(stats, obs2, up, alive_now, live, wh, fin):
            LAST["kill"] = (stats[:, 0, 0] > 0) & live
            return real(stats, obs2, up, alive_now, live, wh, fin)
        self._bias_pay = spy
    E.AllenVecEnv.__init__ = init
    try:
        return play(job)
    finally:
        E.AllenVecEnv.__init__ = old


if __name__ == "__main__":
    main()
