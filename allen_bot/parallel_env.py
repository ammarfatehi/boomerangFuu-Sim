"""D67: AllenVecEnv split across worker processes (collection was ~93% of a PPO update, on one core).

`ParallelAllenEnv(workers=K, num_envs=N, **kw)` runs K subprocesses, each with an AllenVecEnv of N/K games, and
exposes the subset of the AllenVecEnv API that train_ppo's rollout loop uses: obs_dim, priv_dim, num_agents, cfg,
reset, step, privileged_obs, current_alive, pop_infos, shaping_scale (settable) and set_pool.

Snapshot opponents: each worker builds its own CPU copy of the pool from the checkpoint list. Live PFSP: workers send
(games, wins) per pool net with every step; the parent applies them to its master pool and pushes the master p_win
back to every worker once per update (`sync_pool`), so all workers sample from the same live weights.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from typing import Any

import numpy as np


def _worker(conn, kw: dict, seed: int) -> None:
    nt = int(os.environ.get("ALLEN_WORKER_THREADS", "2"))  # opponent nets run on CPU in each worker
    os.environ["OMP_NUM_THREADS"] = str(nt)
    import torch

    torch.set_num_threads(nt)
    from allen_bot.env import AllenVecEnv

    env = AllenVecEnv(seed=seed, **kw)
    deltas: dict[int, list[float]] = {}
    pool = None
    while True:
        try:
            cmd, arg = conn.recv()
        except (EOFError, OSError):  # parent exited
            return
        if cmd == "step":
            obs, r, term, trunc, mask = env.step(arg)
            infos = env.pop_infos()
            priv = env.privileged_obs() if env.priv_dim and arg is not None else None
            d, deltas = deltas, {}
            conn.send((obs, r, term, trunc, mask, priv, env.current_alive(), infos, d))
        elif cmd == "reset":
            conn.send((env.reset(arg), env.privileged_obs(), env.current_alive()))
        elif cmd == "shaping":
            env.shaping_scale = float(arg)
            conn.send(None)
        elif cmd == "pool":
            from allen_bot.policy import AllenPolicy
            from allen_bot.snapshot import SnapshotPool

            spec = arg
            _nets = [c for c in spec["ckpts"] if not c.startswith("aimbot:") and c not in ("mickbot", "juker")
                     and not c.startswith("commit:")]  # scripted
            # an all-scripted pool still needs a net template (shape only): the --init checkpoint
            tmpl = AllenPolicy.from_checkpoint(_nets[0] if _nets else (spec.get("tmpl_ckpt") or spec["state"]), obs_dim=env.obs_dim,
                                               device="cpu", actor_only=True)
            pool = SnapshotPool(tmpl, "cpu", max_size=spec["max_size"], seed=seed)
            if spec["ckpts"]:
                for ck in spec["ckpts"]:
                    from allen_bot.snapshot import pool_member
                    pool.add_net(pool_member(ck, obs_dim=env.obs_dim, device="cpu"))
            else:
                pool.add_net(tmpl)
            if spec.get("weights"):
                pool.fixed_weights = list(spec["weights"])
            if spec.get("live"):
                pool.enable_live(spec.get("p_win"), window=spec.get("window", 200.0))

                def _rec(idx: int, win: float, _d=deltas) -> None:  # parent owns the running win rates
                    c = deltas.setdefault(idx, [0.0, 0.0])
                    c[0] += 1.0
                    c[1] += float(win)

                pool.record = _rec
            env.pool, env.snapshot_prob = pool, float(spec["prob"])
            for e in range(env.N):
                env._draw_opponents(e)
            conn.send(None)
        elif cmd == "p_win":
            if pool is not None and pool.live:
                pool.p_win = list(arg)
            conn.send(None)
        elif cmd == "attr":
            conn.send(getattr(env, arg))
        elif cmd == "close":
            conn.close()
            return


class ParallelAllenEnv:
    def __init__(self, workers: int, num_envs: int, seed: int = 0, worker_players: list[int] | None = None,
                 worker_envs: list[int] | None = None, **kw: Any) -> None:
        """D72: worker_players / worker_envs give each worker its own player count (mixed 1v1 / small FFA / 6p)."""
        if worker_players:
            workers = len(worker_players)
        self.K = workers
        if worker_envs:
            assert len(worker_envs) == workers, "one env count per worker"
            self.sizes = list(map(int, worker_envs))
        else:
            self.sizes = [num_envs // workers + (1 if i < num_envs % workers else 0) for i in range(workers)]
        self.players = list(map(int, worker_players)) if worker_players else None
        self.offs = np.concatenate([[0], np.cumsum(self.sizes)]).astype(int)
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(workers):
            a, b = ctx.Pipe()
            wkw = dict(kw, num_envs=self.sizes[i])
            if self.players:
                wkw["active_players"] = self.players[i]
            p = ctx.Process(target=_worker, args=(b, wkw, seed + 1000 * i), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.obs_dim = self._attr0("obs_dim")
        self.priv_dim = self._attr0("priv_dim")
        self.cfg = self._attr0("cfg")
        self.L = self._attr0("L")
        self.num_agents = int(self.offs[-1]) * self.L
        self._shaping = self._attr0("shaping_scale")
        self._priv = None
        self._alive = None
        self._infos: list[dict] = []
        self.master_pool = None

    def _attr0(self, name: str):
        self.conns[0].send(("attr", name))
        return self.conns[0].recv()

    def _all(self, cmd: str, arg=None) -> list:
        for c in self.conns:
            c.send((cmd, arg))
        return [c.recv() for c in self.conns]

    @property
    def shaping_scale(self) -> float:
        return self._shaping

    @shaping_scale.setter
    def shaping_scale(self, v: float) -> None:
        self._shaping = float(v)
        self._all("shaping", v)

    def set_pool(self, master_pool, spec: dict) -> None:
        """spec: ckpts, weights, live, p_win, window, prob, max_size (state used when ckpts is empty)."""
        self.master_pool = master_pool
        self._all("pool", spec)

    def sync_pool(self) -> None:
        if self.master_pool is not None and getattr(self.master_pool, "live", False):
            self._all("p_win", list(self.master_pool.p_win))

    def reset(self, seed: int | None = None) -> np.ndarray:
        out = self._all("reset", seed)
        self._priv = np.concatenate([o[1] for o in out])
        self._alive = np.concatenate([o[2] for o in out])
        return np.concatenate([o[0] for o in out])

    def step(self, actions: np.ndarray):
        a = np.asarray(actions)
        for i, c in enumerate(self.conns):
            c.send(("step", a[self.offs[i] * self.L:self.offs[i + 1] * self.L]))
        res = [c.recv() for c in self.conns]
        for i, r in enumerate(res):
            for inf in r[7]:
                if "env" in inf:
                    inf["env"] += int(self.offs[i])
            self._infos.extend(r[7])
            if self.master_pool is not None and r[8]:
                for idx, (g, w) in r[8].items():
                    for k in range(int(g)):  # replay as individual games (wins first: order is irrelevant over a batch)
                        self.master_pool.record(int(idx), 1.0 if k < w else 0.0)
        self._priv = np.concatenate([r[5] for r in res]) if res[0][5] is not None else None
        self._alive = np.concatenate([r[6] for r in res])
        return tuple(np.concatenate([r[j] for r in res]) for j in range(5))

    def privileged_obs(self) -> np.ndarray:
        return self._priv

    def current_alive(self) -> np.ndarray:
        return self._alive

    def pop_infos(self) -> list[dict]:
        out, self._infos = self._infos, []
        return out

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
