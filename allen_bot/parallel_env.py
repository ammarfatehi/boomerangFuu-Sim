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

from allen_bot.cores import crew
from allen_bot.memory import split_memory
from allen_bot.recall import REC_W, split_rec


def _worker(conn, kw: dict, seed: int) -> None:
    nt = int(os.environ.get("ALLEN_WORKER_THREADS", "2"))  # opponent nets run on CPU in each worker
    os.environ["OMP_NUM_THREADS"] = str(nt)
    import time

    import torch

    torch.set_num_threads(nt)
    torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot.cardplay import OURS, let_go, light, trim
    from allen_bot.cores import first
    from allen_bot.env import AllenVecEnv
    from allen_bot.fastnet import attach

    first()  # Speed 10
    np.random.seed()  # copies of one process (cores.crew) would all throw the same dice
    env = AllenVecEnv(seed=seed, **kw)
    if env.navigator is not None:
        from allen_bot.fastnet import router_too
        router_too()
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
            from allen_bot.snapshot import SnapshotPool, bare

            spec = arg
            base = split_rec(split_memory(env.obs_dim)[0])[0]
            _nets = [c for c in spec["ckpts"] if not c.startswith(("aimbot:", "fighter:", "rival:")) and c not in ("mickbot", "juker", "jukers", "self")
                     and not c.startswith("commit:")]  # scripted
            # an all-scripted pool still needs a net template (shape only): the --init checkpoint
            _src = bare(_nets[0]) if _nets else (spec.get("tmpl_ckpt") or spec.get("state"))
            if _src is not None and spec["ckpts"]:  # D146, D156: the shape of that net, which may have the recall inputs
                from allen_bot.policy import ckpt_has_rec
                base += REC_W * ckpt_has_rec(torch.load(_src, map_location="cpu", weights_only=True) if isinstance(_src, str) else _src)
            tmpl = AllenPolicy.from_checkpoint(_src, obs_dim=base, device="cpu", actor_only=True) if _src is not None \
                else AllenPolicy(obs_dim=base)  # scripted opponents only, trained from scratch: shapes are all it gives
            pool = SnapshotPool(tmpl, "cpu", max_size=spec["max_size"], seed=seed)
            if spec["ckpts"]:
                for ck in spec["ckpts"]:
                    from allen_bot.snapshot import pool_member, self_net
                    pool.add_net(self_net(spec["self_sd"], env.obs_dim) if ck == "self" else pool_member(ck, obs_dim=env.obs_dim, device="cpu"))
                    if spec.get("card") and ck != "self":  # cardplay.py will play it. One after the other: never all of them in memory
                        let_go(pool.nets[-1])
            else:
                pool.add_net(tmpl)
            if spec.get("weights"):
                pool.fixed_weights = list(spec["weights"])
            pool.ramp_start = int(spec.get("ramp") or 0)  # D94: each worker moves its own ramp
            pool.active = int(spec.get("active") or 0)  # D156: each worker plays its own few
            pool.by_time = bool(spec.get("by_time"))  # D93: each worker tracks its own round lengths
            if spec.get("ticks"):  # a run that carries on
                pool.avg_ticks, pool.n_timed = map(list, spec["ticks"])
            if spec.get("live"):
                pool.enable_live(spec.get("p_win"), window=spec.get("window", 200.0), keep=spec.get("keep"), keep_as=spec.get("keep_as"), split=spec.get("split"), groups=spec.get("groups"), family=spec.get("family"))
                pool.slip = list(spec.get("slip") or pool.slip)

                def _rec(idx: int, win: float, _d=deltas) -> None:  # parent owns the running win rates
                    c = deltas.setdefault(idx, [0.0, 0.0])
                    c[0] += 1.0
                    c[1] += float(win)

                pool.record = _rec
            for n, ck in zip(pool.nets, spec["ckpts"] or ["self"]):
                if isinstance(n, torch.nn.Module) and not getattr(n, "gone", False):
                    attach(n)
                    if ck != "self":  # an older version of ours gets new weights on the way (set_selves)
                        light(n)
            trim()
            env.pool, env.snapshot_prob = pool, float(spec["prob"])
            for e in range(env.N):
                env._draw_opponents(e)
            conn.send(None)
        elif cmd == "p_win":
            if pool is not None and pool.live:
                pool.p_win, pool.slip = map(list, arg)  # D303: the parent sees all games, it says who slips
            conn.send(None)
        elif cmd == "selves":  # D142: {pool index: weights}
            for i, sd in arg.items():
                pool.nets[i].load_actor_state_dict({k: torch.from_numpy(v) for k, v in sd.items()})
                attach(pool.nets[i])
            conn.send(None)
        elif cmd == "mid_share":
            env.set_mid_share(arg)
            conn.send(None)
        elif cmd == "attr":
            conn.send(getattr(env, arg))
        elif cmd == "shm":  # D84: attach the shared rollout buffers; this worker owns rows [lo, hi)
            from multiprocessing import shared_memory
            lo, hi = arg["rows"]
            shm_keep = [[shared_memory.SharedMemory(name=n) for n, _, _ in bufs.values()] for bufs in arg["bufs"]]
            rolls = [{k: np.ndarray(shape, dtype=dt, buffer=m.buf)[(slice(None),) * (2 if k == "r_state" else 1) + (slice(lo, hi),)]
                      for (k, (_, shape, dt)), m in zip(bufs.items(), keep)} for bufs, keep in zip(arg["bufs"], shm_keep)]
            roll = rolls[0]
            roll_obs = env.reset(None)
            roll_priv = env.privileged_obs() if env.priv_dim else None
            actor = None
            hold = None
            fresh = np.ones(env.num_agents, bool)  # D158: the next row is the first of a round
            torch.manual_seed(seed)
            conn.send(None)
        elif cmd == "card":  # cardplay.py: the trainer's graphics card answers for the nets; this worker owns agents [lo, hi) and opponents' seats [a, b)
            from multiprocessing import shared_memory
            (lo, hi), (a, b) = arg["rows"]
            card_keep = {k: shared_memory.SharedMemory(name=n) for k, (n, _, _) in arg["bufs"].items()}
            box = {k: np.ndarray(shape, dtype=dt, buffer=card_keep[k].buf)[slice(lo, hi) if k in OURS else slice(a, b)] for k, (_, shape, dt) in arg["bufs"].items()}
            box_nets, box_w = set(arg["nets"]), arg["widths"]
            for k in box_nets:
                let_go(pool.nets[k])
            trim()
            conn.send(None)
        elif cmd == "rollout":  # D84: run T decisions with a local copy of the actor; results go to shared memory
            from allen_bot.lstm import Runner
            from allen_bot.movehold import MoveHold
            from allen_bot.navigator import nav_of
            from allen_bot.policy import AllenPolicy, draw, force_press
            by_card = arg.get("card", False)
            sd = {k: torch.from_numpy(v) for k, v in arg["actor"].items()}
            roll = rolls[arg["buf"]]
            if by_card:  # no net here: no memory of its own either
                if hold is None:
                    AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, device="cpu", actor_only=True)  # throws dice as it is made: the same moves with and without the card
                    hold = MoveHold(env.num_agents, *arg["hold"])
            elif actor is None:
                actor = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, device="cpu", actor_only=True)
                actor.eval()
                hold = MoveHold(env.num_agents, actor.hold, actor.menu)
                run = Runner(actor, env.num_agents, holds=True)
            else:
                actor.load_actor_state_dict(sd)
            if not by_card:
                attach(actor)
            if "shaping" in arg:
                env.shaping_scale = float(arg["shaping"])
            T = roll["act"].shape[0]
            t_inf, asked = 0.0, False
            early = by_card and box_nets and env.fe is not None and os.environ.get("ALLEN_CARD_EARLY", "1") != "0"  # Speed 41
            def ask():
                if env.pool is not None:
                    env.pool.ask_card(env, box, box_nets)
                else:
                    box["net"][:] = -1
                if box_nets:
                    conn.send_bytes(b"f")
            if not by_card and actor.lstm:
                roll["state"][:] = run.state.numpy()
            with torch.no_grad():
                for t in range(T):
                    roll["obs"][t], roll["fresh"][t] = roll_obs, fresh
                    if roll_priv is not None:
                        roll["priv"][t] = roll_priv
                    if by_card:
                        if not asked:
                            ask()
                        if "spots" in box:
                            env.navigator.ask(box["spots"])
                        conn.send_bytes(b"?")
                        if box_nets:
                            _t = time.perf_counter()
                            conn.recv_bytes()  # what the opponents' nets say; ours follows
                            t_inf += time.perf_counter() - _t
                        if env.pool is not None:
                            env.pool.act_ahead(env)
                    _t = time.perf_counter()
                    temp = env.decision_temp()
                    roll["temp"][t] = temp
                    press = roll["press"][t] = env.decision_press()
                    roll["opp"][t] = env.enemy_index()
                    if by_card:
                        conn.recv_bytes()
                        if "spots" in box:  # the place the auto router picked, and the way there: the card has put the same into its copy of the inputs
                            nav_of(roll["obs"][t])[:] = nav_of(env.navigator.told(box["pick"], env._feat_obs))
                        lg = list(torch.from_numpy(box["say"]).split(box_w, -1))
                    else:
                        lg = run.logits(torch.from_numpy(roll_obs), torch.from_numpy(roll_priv) if actor.oracle_actor else None)
                    if (temp != 1.0).any():
                        lg = [x / torch.from_numpy(temp)[:, None] for x in lg]
                    if press.any():
                        lg = force_press(lg, torch.from_numpy(press))
                    a = draw(lg)
                    a[:, 0], roll["decided"][t] = hold.apply(a[:, 0], logits=lg[0].numpy())
                    t_inf += time.perf_counter() - _t
                    roll["act"][t] = a
                    env.pick_later = by_card and "spots" in box and t + 1 < T  # the last inputs of a rollout are complete: PPO reads them, and the card answers them only in the next one
                    asked = bool(early) and t + 1 < T  # after the last one the trainer learns first: then nobody listens
                    env.ask_foes = ask if asked else None
                    roll_obs, r, term, _trunc, mask = env.step(a)
                    if roll_priv is not None:
                        roll_priv = env.privileged_obs()
                    roll["rew"][t], roll["term"][t], roll["mask"][t] = r, term, mask
                    roll["died"][t] = env.died.reshape(-1)
                    roll["walk"][t], roll["end"][t] = env.walk_pay, np.repeat(env.ended, env.L)
                    fresh = np.repeat(env.ended, env.L)
                    hold.reset(fresh)
                    if not by_card:
                        run.reset(fresh)
            roll["obs"][T] = roll_obs
            if roll_priv is not None:
                roll["priv"][T] = roll_priv
            roll["alive"][0] = env.current_alive()
            d, deltas = deltas, {}
            conn.send((env.pop_infos(), d, t_inf))
        elif cmd == "rewind":  # D186
            from allen_bot.rewind import rate_now
            rate_now(env, run, roll_obs, roll, *arg)
            conn.send(None)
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
        ctx = crew("torch", "allen_bot.train_ppo", "allen_bot.env", "allen_bot.cardplay", "allen_bot.fastnet", "allen_bot.policy", "allen_bot.snapshot")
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
        self.card = None  # cardplay.py
        self._busy, self._later = False, []  # a rollout is under way (--overlap); what was set meanwhile, for when it is over

    def _attr0(self, name: str):
        self.conns[0].send(("attr", name))
        return self.conns[0].recv()

    def _all(self, cmd: str, arg=None) -> list:
        if self._busy:
            if cmd not in ("shaping", "mid_share", "selves", "p_win"):
                raise RuntimeError(f"{cmd!r} while the workers are playing")
            self._later.append((cmd, arg))
            return []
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

    def set_mid_share(self, share: float) -> None:
        if share != getattr(self, "_mid_share", None):
            self._mid_share = share
            self._all("mid_share", share)

    def set_pool(self, master_pool, spec: dict) -> None:
        """spec: ckpts, weights, live, p_win, window, prob, max_size (state used when ckpts is empty)."""
        self.master_pool = master_pool
        self._members = [] if master_pool is None else [(k, n) for k, n in enumerate(master_pool.nets) if hasattr(n, "actor_heads") and (list(spec["ckpts"] or []) + ["self"] * k)[k] != "self"]
        self._all("pool", spec)

    def sync_pool(self) -> None:
        if self.master_pool is not None and getattr(self.master_pool, "live", False):
            self._all("p_win", (list(self.master_pool.p_win), list(self.master_pool.slip)))

    def set_selves(self, sds: dict[int, dict]) -> None:
        self._all("selves", sds)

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

    # ---- D84: whole rollouts collected inside the workers (no per-step round trip to the parent) ----
    def setup_rollouts(self, T: int, lstm: int = 0, rewind: bool = False, sets: int = 1) -> None:
        """sets=2: the workers fill one set of buffers while the other is learned from."""
        from multiprocessing import shared_memory

        B = self.num_agents
        spec = {"obs": ((T + 1, B, self.obs_dim), np.float32), "act": ((T, B, 4), np.int64),
                "rew": ((T, B), np.float32), "temp": ((T, B), np.float32), "press": ((T, B), np.float32), "decided": ((T, B), np.bool_), "opp": ((T, B), np.int16),
                "term": ((T, B), np.bool_), "mask": ((T, B), np.bool_), "fresh": ((T, B), np.bool_), "died": ((T, B), np.bool_), "walk": ((T, B), np.float32), "end": ((T, B), np.bool_),
                "alive": ((1, B), np.bool_)}
        if lstm:
            spec["state"] = ((2, B, lstm), np.float32)  # D158: memory at the start of the rollout
        if self.priv_dim:
            spec["priv"] = ((T + 1, B, self.priv_dim), np.float32)
        if rewind:  # D186
            from allen_bot.rewind import buffers
            if not lstm or not self.priv_dim or os.environ.get("BFU_SERIAL") != "1":
                raise SystemExit("--rewind needs --lstm, the privileged critic and BFU_SERIAL=1 (a copy of the process has no helper threads)")
            spec |= buffers(B, self.obs_dim, self.priv_dim, lstm)
        self._shm, self.rolls, bufs = [], [{} for _ in range(sets)], [{} for _ in range(sets)]
        for k, (shape, dt) in spec.items():
            for i in range(sets):
                m = shared_memory.SharedMemory(create=True, size=max(1, int(np.prod(shape)) * np.dtype(dt).itemsize))
                self._shm.append(m)
                self.rolls[i][k] = np.ndarray(shape, dtype=dt, buffer=m.buf)
                bufs[i][k] = (m.name, shape, np.dtype(dt).str)
        self.roll, self._next = self.rolls[0], 0
        for i, c in enumerate(self.conns):
            c.send(("shm", {"bufs": bufs, "rows": (int(self.offs[i]) * self.L, int(self.offs[i + 1]) * self.L)}))
        for c in self.conns:
            c.recv()

    def play_on_card(self, policy) -> None:
        """cardplay.py: from now on the nets of a rollout run where `policy` is, in this process. After set_pool and setup_rollouts."""
        from multiprocessing import shared_memory

        from allen_bot.cardplay import Cards, buffers, foes_too, widths
        per = max(1, (self.players[0] if self.players else self._attr0("active_players")) - self.L)
        if self.players and len(set(self.players)) > 1:
            raise ValueError("the workers' matches have different numbers of players")
        nets = dict(getattr(self, "_members", [])) if foes_too() else {}
        box, bufs = {}, {}
        for k, (shape, dt) in buffers(policy, nets, self.num_agents, int(self.offs[-1]) * per).items():
            m = shared_memory.SharedMemory(create=True, size=max(1, int(np.prod(shape)) * np.dtype(dt).itemsize))
            self._shm.append(m)
            box[k], bufs[k] = np.ndarray(shape, dtype=dt, buffer=m.buf), (m.name, shape, np.dtype(dt).str)
        for i, c in enumerate(self.conns):
            lo, hi = int(self.offs[i]), int(self.offs[i + 1])
            c.send(("card", {"bufs": bufs, "rows": ((lo * self.L, hi * self.L), (lo * per, hi * per)), "nets": list(nets), "widths": widths(policy)}))
        for c in self.conns:
            c.recv()
        n = min(self.K, int(os.environ.get("ALLEN_CARD_GROUPS", 2 if self.K >= 4 else 1)))
        cut = [self.K * i // n for i in range(n + 1)]
        part = lambda a, b, k: slice(int(self.offs[a]) * k, int(self.offs[b]) * k)
        self.card = Cards(policy, nets, box, [(range(a, b), part(a, b, self.L), part(a, b, per)) for a, b in zip(cut, cut[1:])])
        for r in self.rolls:
            self.card.reads.add(r["obs"])

    def rollout(self, actor_sd: dict) -> tuple[dict, float]:
        """Every worker plays T decisions with these actor weights. Returns (buffers, mean inference s per worker);
        episode infos are queued for pop_infos()."""
        self.start_rollout(actor_sd)
        return self.finish_rollout()

    def start_rollout(self, actor_sd: dict) -> None:
        if self._busy:
            raise RuntimeError("the workers are still playing")
        later, self._later = self._later, []
        for cmd, x in later:
            self._all(cmd, x)
        arg = {"actor": {} if self.card and self.card.seen is not None else {k: v.detach().cpu().numpy() for k, v in actor_sd.items()}, "shaping": self._shaping, "buf": self._next}
        if self.card:
            arg |= {"card": True, "hold": (self.card.p.hold, self.card.p.menu)}
        for c in self.conns:
            c.send(("rollout", arg))
        self._busy = True

    def finish_rollout(self) -> tuple[dict, float]:
        """Waits for the rollout that was started. Its buffers stay as they are until the one after the next starts (with two sets)."""
        infos: list[dict] = []
        t_inf = 0.0
        if self.card:
            self.card.serve(self.conns, self.rolls[self._next])
        for i, c in enumerate(self.conns):
            inf, d, ti = c.recv()
            for x in inf:
                if "env" in x:
                    x["env"] += int(self.offs[i])
            infos.extend(inf)
            t_inf += ti
            if self.master_pool is not None and d:
                for idx, (g, w) in d.items():
                    for k in range(int(g)):
                        self.master_pool.record(int(idx), 1.0 if k < w else 0.0)
        self._busy = False
        self.roll, self._next = self.rolls[self._next], (self._next + 1) % len(self.rolls)
        self._infos.extend(infos)
        self._alive = self.roll["alive"][0].copy()
        return self.roll, t_inf / len(self.conns)

    def rewind(self, seed: int, gamma: float) -> dict:
        """D186: every worker tries other moves from where its games are now; the games themselves do not notice."""
        for i, c in enumerate(self.conns):
            c.send(("rewind", (seed + 1000 * i, gamma)))
        for c in self.conns:
            c.recv()
        return self.roll

    def current_alive(self) -> np.ndarray:
        return self._alive

    def pop_infos(self) -> list[dict]:
        out, self._infos = self._infos, []
        return out

    def close(self) -> None:
        if self.card:
            self.card.let_go()
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for m in getattr(self, "_shm", []):
            try:
                m.close()
                m.unlink()
            except Exception:
                pass
        self._shm = []
