"""Speed work: the real rollout worker in this process, timed piece by piece, or hashed to prove that a change changes nothing.
  python -m allen_bot.speedtest time KIND [--envs 64] [--n 6] [--warm 3] [--net NET.pt]     ms per decision of each piece (one worker, one core)
  python -m allen_bot.speedtest hash KIND [--n 40] [--out FILE.json]                        digests of all a worker hands over, per rollout
  python -m allen_bot.speedtest prof KIND ...                                               cProfile, to find the lines
KIND: K2 (the recipe, tsq.sh), AL, LP, OC (--goals). The command line is the one of tsq.sh and xs.sh; train_ppo parses it and builds the worker."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path

X = str(Path.home() / "src/bfu-train")
KINDS = {"K2": [], "AL": ["--aim-lock"], "TH": ["--two-step", "--hold"], "OC": ["--goals"],
         "LP": "--mid-starts 0.3 --mid-from-win 0.85 0.95 --mid-mix 1 0 0 --mid-lag 1 4 --mid-temp 2 --mid-temp-lag 4".split()}


def launch(kind: str, out: str, envs: int, seed: int, extra=(), workers: int = 2, total: int = 20_000_000) -> list[str]:
    """tsq.sh KINDS=kind -> xs.sh -> these arguments of train_ppo."""
    return (f"--total {total} --out {out} --no-resume --path-feats --reward kill=1.0 win=0 death=-0.15 unarmed_death=0 throw_cost=0 parry=0 w_armed=0 w_aim=0 "
            f"w_danger=0 w_nav={0 if kind == 'OC' else 0.1} --ent 0.003 --lr 3e-4 --target-kl 0.01 --gamma 0.998 --frame-skip 2 --privileged-critic --snapshot-prob 1.0 "
            f"--pool-ckpts mickbot juker {X}/runs/xs/ns_s2/final.pt {X}/runs/xs/hot_s1/final.pt {X}/runs/xs/mid_s1/final.pt {X}/ckpt/d73.pt aimbot:1.0 "
            f"--pool-weights 2 2 0.5 0.5 0.5 2 2 --snapshot-every 1000000000000 --active-players 2 --learner-seats 1 --envs {envs} --workers {workers} --num-steps 16 "
            f"--minibatch-size 1024 --update-epochs 2 --critic-extra-epochs 0 --save-every-steps 1000000 --eval-every-steps 1000000000 --seed {seed} --pool-by-time "
            f"--recall-feats --menu --rel-inputs --true-inputs --stick-lock --shaping-anneal 0.3 --lstm 128 --lstm-context 240 --foresee 0.05").split() + KINDS[kind] + list(extra)


class Timers:
    """Own time of the wrapped functions: what one calls that is wrapped too is counted there, not here."""

    def __init__(self):
        self.t, self.n, self.stack = defaultdict(float), defaultdict(int), []

    def wrap(self, owner, name: str, label: str) -> None:
        f = getattr(owner, name)

        def g(*a, **k):
            self.stack.append(0.0)
            t = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                dt = time.perf_counter() - t
                self.t[label] += dt - self.stack.pop()
                self.n[label] += 1
                if self.stack:
                    self.stack[-1] += dt
        setattr(owner, name, g)

    def clear(self):
        self.t.clear(), self.n.clear()


def pieces(tm: Timers) -> None:
    import allen_bot.env as E
    from allen_bot import dashpath, features, lstm, snapshot
    from allen_bot.livemap import LiveMap
    from allen_bot.mick_pool import MickDriver
    from allen_bot.nav import NavTable
    from allen_bot.privileged import PrivilegedTracker
    from allen_bot.recall import RecallTracker
    from allen_bot.policy import AllenPolicy
    A = E.AllenVecEnv
    tm.wrap(A, "step", "env.step, the rest"), tm.wrap(A, "_tick", "tick, the rest (with the simulator)"), tm.wrap(MickDriver, "act_into", "scripted Mick and Juker")
    tm.wrap(E.AimBot, "act", "aimbot"), tm.wrap(snapshot.SnapshotPool, "act_env", "opponent nets: running them"), tm.wrap(A, "_refresh_features", "inputs: rest")
    tm.wrap(features.FeatureExtractor, "transform", "inputs: features.py"), tm.wrap(A, "grid_for", "inputs: map picture (Rust)"), tm.wrap(A, "path_for", "inputs: route (Rust)")
    tm.wrap(LiveMap, "sync", "inputs: livemap"), tm.wrap(RecallTracker, "update", "inputs: recall"), tm.wrap(A, "privileged_obs", "critic inputs")
    tm.wrap(PrivilegedTracker, "on_tick", "critic inputs"), tm.wrap(NavTable, "path_dist", "reward: way to the enemy"), tm.wrap(lstm.Runner, "logits", "our net")
    from allen_bot import inputfix
    tm.wrap(inputfix.ObsFix, "update", "inputs: inputfix.ObsFix"), tm.wrap(dashpath.Dashes, "update", "inputs: dashpath.Dashes")
    for n in ("rollout_dash", "rollout_discs", "rollout_steered"):
        for m in (features, inputfix):
            if hasattr(m, n):
                tm.wrap(m, n, f"inputs: {n}")
    from allen_bot import goals, dashahead
    tm.wrap(goals.Goals, "refresh", "inputs: goals"), tm.wrap(dashahead, "reach", "inputs: dashahead.reach")


class Watch:
    """The worker's end of the pipe: sees when a rollout begins and ends."""

    def __init__(self, conn, on, off):
        self.c, self.on, self.off, self.busy = conn, on, off, False

    def recv(self):
        m = self.c.recv()
        if m[0] == "rollout":
            self.busy = True
            self.on()
        return m

    def send(self, x):
        if self.busy:
            self.busy = False
            self.off()
        self.c.send(x)

    def close(self):
        self.c.close()


def run(kind: str, envs: int, seed: int, job, on=lambda: None, off=lambda: None, extra=()) -> None:
    """Everything up to the first rollout as train_ppo does it, then job(env, actor weights) instead of training."""
    import multiprocessing as mp

    from allen_bot import parallel_env as P
    from allen_bot import train_ppo

    class Ctx:
        Pipe = staticmethod(mp.Pipe)

        @staticmethod
        def Process(target, args, daemon):
            c, kw, sd = args
            return threading.Thread(target=target, args=(Watch(c, on, off), kw, sd), daemon=True)

    class One(P.ParallelAllenEnv):
        def __init__(self, workers, num_envs, **k):
            super().__init__(workers=1, num_envs=num_envs, **k)

        def rollout(self, sd):
            job(self, sd, super().rollout)
            raise KeyboardInterrupt  # not caught by anything on the way out

    keep, P.ParallelAllenEnv = P.ParallelAllenEnv, One
    get, P.mp = P.mp, type("M", (), {"get_context": staticmethod(lambda _: Ctx)})
    argv, tmp = sys.argv, tempfile.mkdtemp()
    sys.argv = ["train_ppo", *launch(kind, tmp, envs, seed, ["--device", "cpu", "--save-play", "none", *extra])]
    say, sys.stdout = sys.stdout, open(os.devnull, "w")
    say2 = lambda *a: print(*a, file=say, flush=True)
    run.say = say2
    try:
        train_ppo.main()
    except KeyboardInterrupt:
        pass
    finally:
        sys.argv, P.ParallelAllenEnv, P.mp, sys.stdout = argv, keep, get, say


def weights(path, sd):
    import torch
    if not path:
        return sd
    full = torch.load(path, map_location="cpu", weights_only=True)
    out = {k: full[k] if k in full and full[k].shape == v.shape else v for k, v in sd.items()}
    run.say(f"net {path}: {sum(k in full and full[k].shape == v.shape for k, v in sd.items())} of {len(sd)} tensors")
    return out


def digest(env, infos) -> dict:
    d = {k: hashlib.sha1(v.tobytes()).hexdigest()[:12] for k, v in env.roll.items()}
    d["infos"] = hashlib.sha1(json.dumps(infos, sort_keys=True).encode()).hexdigest()[:12]
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("time", "hash", "prof")), ap.add_argument("kind", choices=KINDS)
    ap.add_argument("--envs", type=int, default=64), ap.add_argument("--n", type=int, default=6), ap.add_argument("--warm", type=int, default=4)
    ap.add_argument("--net", default=None), ap.add_argument("--seed", type=int, default=214), ap.add_argument("--out", default=None), ap.add_argument("--raw", action="store_true", help="time: no timers inside, the whole only")
    a = ap.parse_args()
    for k, v in dict(ALLEN_BIAS_DIR="1", ALLEN_RUST_BOTS="1", ALLEN_WORKER_THREADS="1", ALLEN_MENU_OPEN="0", ALLEN_ARENAS="rooms,maze,enclosed,square,temple,pinball").items():
        os.environ.setdefault(k, v)
    tm, spent, prof = Timers(), [], None
    if a.what == "time" and not a.raw:
        pieces(tm)
    if a.what == "prof":
        import cProfile
        prof = cProfile.Profile()
    state = {"on": False, "t": 0.0, "cpu": 0.0}

    def on():
        state["t"], state["cpu"] = time.perf_counter(), time.thread_time()
        if prof and state["on"]:
            prof.enable()

    def off():
        if prof and state["on"]:
            prof.disable()
        spent.append((time.perf_counter() - state["t"], time.thread_time() - state["cpu"]))

    def job(env, sd, rollout):
        sd = weights(a.net, sd)
        if a.kind == "LP":  # in a run it waits for a high win rate
            env.set_mid_share(0.3)
        if a.what == "hash":
            res = []
            for _ in range(a.n):
                _, _ = rollout(sd)
                res.append(digest(env, env.pop_infos()))
            games = sum(1 for r in res if r["infos"] != res[0]["infos"])
            run.say(f"{a.kind} {a.envs} envs, {a.n} rollouts, {env.num_agents * 16 * a.n} decisions, rollouts with a finished round: {games}")
            run.say("all " + hashlib.sha1(json.dumps(res, sort_keys=True).encode()).hexdigest()[:16])
            if a.out:
                Path(a.out).write_text(json.dumps(res))
            return
        for _ in range(a.warm):
            rollout(sd)
        spent.clear(), tm.clear()
        state["on"] = True
        for _ in range(a.n):
            rollout(sd)
        if prof:
            import io
            import pstats
            for key in ("tottime", "cumtime"):
                text = io.StringIO()
                pstats.Stats(prof, stream=text).strip_dirs().sort_stats(key).print_stats(40)
                run.say(text.getvalue())
        dec = a.n * 16
        w, c = sum(x[0] for x in spent) / dec * 1e3, sum(x[1] for x in spent) / dec * 1e3
        run.say(f"{a.kind}, {a.envs} envs: {w:.1f} ms per decision (this thread on a core {c:.1f}), {a.envs / w * 1e3:.0f} decisions a second; best rollout {min(x[0] for x in spent) / 16 * 1e3:.1f}, worst {max(x[0] for x in spent) / 16 * 1e3:.1f}")
        for k, v in sorted(tm.t.items(), key=lambda kv: -kv[1]):
            run.say(f"  {v / dec * 1e3:7.2f} ms {v / dec * 1e5 / w:5.1f}%  {tm.n[k] / dec:5.1f}x  {k}")
        run.say(f"  {w - sum(tm.t.values()) / dec * 1e3:7.2f} ms         sampling, copying to shared memory")

    run(a.kind, a.envs, a.seed, job, on, off)
    os._exit(0)


if __name__ == "__main__":
    main()
