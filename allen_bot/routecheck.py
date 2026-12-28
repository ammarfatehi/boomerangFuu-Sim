"""D182: does the route work in the game? A script that only follows it walks to places all over the map; the enemy stands still.
For trips where a jump, a lever or a crate should save 3 units or more, against the same script on a route that only walks.
  python -m allen_bot.routecheck ARENA [SECONDS]"""
from __future__ import annotations

import os
import sys
import time

import numpy as np


class Still:
    """The simulator with every seat but the first letting go of the pad."""
    def __init__(self, vec): self._v = vec
    def __getattr__(self, k): return getattr(self._v, k)
    def step(self, acts, *a, **k):
        x = np.array(acts, copy=True); x.reshape(x.shape[0], -1, 5)[:, 1:] = 0; return self._v.step(x, *a, **k)


def run(arena: str, secs: float, N: int = 48, seed: int = 5, walk_only: bool = False, gain: float = 3.0, steps: int = 0):
    os.environ["ALLEN_ARENAS"] = arena
    from allen_bot.env import AllenVecEnv
    from allen_bot.menu import KIND, DASH, READY, SLASH, STAND_I, _CD, stuck
    from allen_bot.routes import CRATE_, JUMP, LEVER, Gates, Routes
    env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=seed, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, bias_dir=True, recall_feats=True, menu=True, true_inputs=True)
    env.vec = Still(env.vec); mi = env.arena_infos[0]; R, W = Routes(mi), Routes(mi, walk_only=True); use = W if walk_only else R
    D0, S0 = int(np.argmax(KIND == DASH)), int(np.argmax(KIND == SLASH)); g = np.random.default_rng(seed); wh, ctr = env.arena_wh[0], env.arena_centers[0]
    to, left, best = np.full(N, -1), np.zeros(N, int), np.zeros(N); trips, tries = [], {JUMP: [], LEVER: [], CRATE_: []}; pend = [None] * N; t0 = time.time()

    def look():
        f = env._feat_obs; mw, sw, pb = (np.asarray(x) for x in env.vec.get_map_dynamic()); me = ctr + f[:, :2] * wh * .5; e = env.obs[:, 0, :]; from allen_bot.aimbot import V2_ENEMY_OFF as V
        return f, mw, sw, pb, me, e[:, V:V + 2] * wh, env.alive[:, 0].copy()
    env.reset(seed); f, mw, sw, pb, me, foe, alive = look(); t = 0; G, new, lost = Gates(N), np.ones(N, bool), []
    while t < steps if steps else time.time() - t0 < secs:  # a trip that fails takes 600 decisions to count: on a busy PC so many do not fit in a few seconds
        c = G.update(R, np.arange(N), mw, sw, new); i = R.cell(c, me); cw = W.cfg_of(mw); iw = W.cell(cw, me); a = np.zeros((N, 4), np.int64)
        for n in range(N):
            if not alive[n]: to[n] = -1; pend[n] = None; continue
            if pend[n] is not None:  # did the last jump, lever or crate work
                k, when, was = pend[n]
                done = {JUMP: lambda: np.linalg.norm(me[n] - was) < 1.8, LEVER: lambda: c[n] != was, CRATE_: lambda: pb[n].sum() > was}[k]()
                if done or t - when > 24: tries[k].append(done); pend[n] = None
            if to[n] >= 0:
                left[n] -= 1; d = np.linalg.norm(R.cells[to[n]] - me[n])
                if left[n] <= 0 and d >= 1.0: lost.append((*me[n].round(1), *R.cells[to[n]].round(1), int(c[n])))
                if d < 1.0 or left[n] <= 0: trips.append((d < 1.0, 600 - left[n], best[n])); to[n] = -1
            if to[n] < 0:
                far = W.D[cw[n], iw[n]]; far = np.where(np.isfinite(far), far, 60.0); save = far - R.D[c[n], i[n]] if len(far) == R.n else np.zeros(R.n)
                ks = np.nonzero(np.isfinite(R.D[c[n], i[n]]) & (save >= gain) & (R.D[c[n], i[n]] > 4))[0]
                if not len(ks): a[n, 0] = STAND_I; ks = np.nonzero(np.isfinite(R.D[c[n], i[n]]) & (R.D[c[n], i[n]] > 6))[0]; best[n] = 0
                else: best[n] = 1
                to[n], left[n] = g.choice(ks), 600
            r, cc, ii = (use, cw[n], iw[n]) if walk_only else (R, c[n], i[n]); k, p = r.kind[cc, ii, to[n]], r.cells[r.way[cc, ii, to[n]]]
            if r.way[cc, ii, to[n]] == to[n] or ii == to[n]: p = R.cells[to[n]]
            if k == LEVER: p = r.levers[r.lever[cc, ii]][0]
            elif r.crate_ahead(me[n:n + 1], p[None], pb[n:n + 1])[0]: k = CRATE_
            v = p - me[n]; w = np.arctan2(v[1], v[0]) - np.arctan2(foe[n, 1], foe[n, 0]); a[n, 0] = int(np.round(w / (np.pi / 8))) % 16
            if stuck(f[n:n + 1])[0]: continue
            if k == JUMP and f[n, _CD] < READY: a[n, 0] = D0 + int(np.round(w / (np.pi / 4))) % 8; pend[n] = pend[n] or (k, t, p.copy())
            if k in (LEVER, CRATE_) and f[n, _CD + 1] <= 0: a[n, 0] = S0 + int(np.round(w / (np.pi / 4))) % 8; pend[n] = pend[n] or (k, t, c[n] if k == LEVER else pb[n].sum())
        env.step(a); new = env.ended.copy(); f, mw, sw, pb, me, foe, alive = look(); t += 1
    x = np.array(trips, float).reshape(-1, 3); out = []
    for b, name in ((1, "shortcut trips"), (0, "other trips")):
        y = x[x[:, 2] == b]
        if len(y): out.append(f"{name}: {len(y)}, arrived {y[:, 0].mean():.0%}, {np.where(y[:, 0] > 0, y[:, 1], 600).mean() / 30:.1f} s")
    return f"{arena:9}{'walk only' if walk_only else 'new route':10} " + " | ".join(out) + " | " + ", ".join(f"{n} {np.mean(tries[k]):.0%} of {len(tries[k])}" for k, n in ((JUMP, "jumps"), (LEVER, "levers"), (CRATE_, "crates")) if tries[k]) + f" | {t} decisions" + (f"\n   stuck at (x, y, to x, y, gates): {[tuple(map(float, l)) for l in lost[:6]]}" if lost and not walk_only else "")


if __name__ == "__main__":
    print(run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 40, walk_only="--walk" in sys.argv), flush=True)
