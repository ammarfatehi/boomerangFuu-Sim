"""Speed work: the real rollout worker in this process, timed piece by piece, or hashed to prove that a change changes nothing.
  python -m allen_bot.speedtest time KIND [--envs 64] [--n 6] [--warm 3] [--net NET.pt]     ms per decision of each piece (one worker, one core)
  python -m allen_bot.speedtest hash KIND [--n 40] [--out FILE.json]                        digests of all a worker hands over, per rollout
  python -m allen_bot.speedtest prof KIND ...                                               cProfile, to find the lines
  python -m allen_bot.speedtest record KIND --net NET.pt --out ROLLS [--envs 384] [--n 4]   real rollouts to a file, for the next one
  python -m allen_bot.speedtest whole KIND --net NET.pt --envs 384 [--copies 2] [--workers 6] [--n 20] [--warm 10]    real training runs side by side, worker processes and all
  python -m allen_bot.speedtest learn KIND --net NET.pt --rolls ROLLS [--n 6] [--warm 16]    the learning step alone on those (GPU): seconds, and a hash of the weights
KIND: K2 (the recipe of the former tsq.sh), AL, LP, OC (--goals). The command line is the one of that and xs.sh; train_ppo parses it and builds the worker."""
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
_PRACTICE = ("--pool-ckpts past:nets/K2_s5.pt --pool-weights 1 --wild-starts 0.8 --shaping-anneal 0.7 --shaping-floor 0 "  # as rwq.sh: a copy of our best net against the frozen one
             "--reward kill=1.0 win=0 death=-0.5 unarmed_death=0 throw_cost=0 parry=0 w_armed=0 w_aim=0 w_danger=0 w_nav=0").split()
PAYS = {"P0": "", "PC": "--bias look=.4 cap=.4 fade=1", "PR": "--bias throw_clash=.4 cap=.4 fade=1 grid=1",  # nothing, learned from clips (ALLEN_CLIP_REWARD), the hand-written rule
        "PG": "--bias kill@wall@after_whiff=.3 whiff@back_wall=.2 closing@his_empty=.1 bounce@near=.15 slash@after_his=-.1 stun@edge=.2 cap=.3 fade=1 grid=1"}  # like a bot of the random-pay sweeps
KINDS = {"K2": [], "AL": ["--aim-lock"], "TH": ["--two-step", "--hold"], "OC": ["--goals"],
         **{k: [*_PRACTICE, *b.split()] for k, b in PAYS.items()},
         "LP": "--mid-starts 0.3 --mid-from-win 0.85 0.95 --mid-mix 1 0 0 --mid-lag 1 4 --mid-temp 2 --mid-temp-lag 4".split()}


EXTRA: list[str] = []  # --more: arguments of train_ppo to try


def launch(kind: str, out: str, envs: int, seed: int, extra=(), workers: int = 2, total: int = 20_000_000) -> list[str]:
    """the former tsq.sh with KINDS=kind -> xs.sh -> these arguments of train_ppo."""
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
    tm.wrap(Watch, "recv_bytes", "waiting for the card"), tm.wrap(snapshot.SnapshotPool, "ask_card", "opponent nets: the question")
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

    def send_bytes(self, b):
        self.c.send_bytes(b)

    def recv_bytes(self):
        """--card: the wait for the graphics card."""
        return self.c.recv_bytes()

    def close(self):
        self.c.close()


CARD = [False]  # --card: the nets where a run on the PC has them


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
    sys.argv = ["train_ppo", *launch(kind, tmp, envs, seed, ["--device", "cuda" if CARD[0] else "cpu", "--save-play", "none", *extra, *EXTRA])]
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


def learn(kind: str, net: str, rolls: str, n: int, warm: int, envs: int, seed: int, pieces_: bool, profile: bool, exact: bool) -> None:
    """train_ppo with recorded rollouts in place of the workers: everything else is the real loop."""
    import pickle

    import numpy as np
    import torch

    from allen_bot import parallel_env as P
    from allen_bot import train_ppo
    d = pickle.load(open(rolls, "rb"))

    class Played:
        card = None

        def __init__(self, **k):
            self.__dict__.update(d["env"])
            self.shaping_scale, self.k, self.ends = 1.0, 0, []

        def set_pool(self, *a): pass
        def sync_pool(self): pass
        def set_mid_share(self, x): pass
        def setup_rollouts(self, *a): pass
        def reset(self, seed=None): return d["rolls"][0]["obs"][0]
        def privileged_obs(self): return d["rolls"][0]["priv"][0]
        def current_alive(self): return d["rolls"][self.k % len(d["rolls"])]["alive"][0]
        def pop_infos(self): return []
        def close(self): pass
        def play_on_card(self, *a):  # nobody plays here, but the trainer finds what a card has
            from types import SimpleNamespace
            self.card = SimpleNamespace(meanwhile=None, seen=None)

        def start_rollout(self, sd): pass
        def finish_rollout(self): return self.rollout(None)

        def rollout(self, sd):
            self.k += 1
            if self.card:
                self.card.seen = torch.from_numpy(d["rolls"][self.k % len(d["rolls"])]["obs"][:16]).cuda()
                for _ in range(16 if self.card.meanwhile else 0):
                    self.card.meanwhile()
            return d["rolls"][self.k % len(d["rolls"])], 0.0
    P.ParallelAllenEnv = Played
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "", lambda: None)
    B = d["env"]["num_agents"]
    tmp = tempfile.mkdtemp()
    sys.argv = ["train_ppo", *launch(kind, tmp, B, seed, ["--save-play", "none", "--init", net, *EXTRA], total=(n + warm) * 16 * B)]
    if exact:  # CUDA does not repeat its own bits otherwise; slower
        torch.use_deterministic_algorithms(True)
    if pieces_:
        from allen_bot import lstm, policy, foresee
        tm = Timers()
        for o, m, l in ((lstm.Replay, "add", "add: encoder over the rollout, plans"), (lstm.Replay, "behaviour", "behaviour: LSTM once, for the log-probs"), (lstm.Replay, "_run", "update: LSTM (_run)"), (lstm.Replay, "logits", "update: encoder, heads"),
                        (lstm.Replay, "batches", "update: drawing batches"), (policy.AllenPolicy, "get_value", "critic forward"), (torch.Tensor, "backward", "backward (both)"), (torch.optim.Adam, "step", "Adam"),
                        (torch.nn.utils, "clip_grad_norm_", "clip grads"), (foresee, "facts", "facts for foresee"), (train_ppo, "compute_masked_gae", "GAE"), (train_ppo, "ppo_update", "update: the rest")):
            f = getattr(o, m)
            setattr(o, m, (lambda f: lambda *a, **k: (sync(), f(*a, **k), sync())[1])(f))
            tm.wrap(o, m, l)
    t = []
    log = open(os.devnull, "w")
    say, sys.stdout = sys.stdout, log
    real = json.dumps
    prof = None
    if profile:
        import cProfile
        prof = cProfile.Profile()
    up = train_ppo.ppo_update
    count = [0]

    def counted(*a, **k):
        count[0] += 1
        if count[0] == warm and pieces_:
            r = up(*a, **k)
            tm.clear()
            return r
        if prof and count[0] == warm + 1:
            prof.enable()
        return up(*a, **k)
    train_ppo.ppo_update = counted
    train_ppo.main()
    if prof:
        prof.disable()
    sys.stdout = say
    rec = [json.loads(x) for x in open(tmp + "/metrics.jsonl")]
    t = [(r["collect_s"], r["update_s"]) for r in rec[warm:]]
    sd = torch.load(tmp + "/final.pt", map_location="cpu", weights_only=True)
    h = hashlib.sha1(b"".join(sd[k].numpy().tobytes() for k in sorted(sd))).hexdigest()[:16]
    c, u = np.median([x[0] for x in t]), np.median([x[1] for x in t])
    print(f"{kind}, {B} envs, {n} updates: scoring the rollout {c * 1e3:.0f} ms + update {u * 1e3:.0f} ms = {(c + u) * 1e3:.0f} (median; best {min(sum(x) for x in t) * 1e3:.0f}); weights {h}")
    print("  last losses", {k[5:]: v for k, v in rec[-1].items() if k in ("loss/pg_loss", "loss/v_loss", "loss/entropy", "loss/approx_kl", "loss/actor_epochs", "loss/foresee")})
    if pieces_:
        for k, v in sorted(tm.t.items(), key=lambda kv: -kv[1]):
            print(f"  {v / n * 1e3:8.1f} ms {tm.n[k] / n:6.1f}x  {k}")
    if prof:
        import io
        import pstats
        text = io.StringIO()
        pstats.Stats(prof, stream=text).strip_dirs().sort_stats("tottime").print_stats(45)
        print(text.getvalue())


def whole(kind: str, net: str | None, n: int, warm: int, envs: int, workers: int, copies: int, seed: int) -> None:
    """The real thing: train_ppo with its worker processes, `copies` of it side by side, started as xs.sh does. Seconds per update after `warm` of them, and a
    hash of the weights at the end (the Mac repeats itself to the bit; the PC's CUDA does not)."""
    import subprocess

    import numpy as np
    import torch
    env = dict(os.environ, OMP_NUM_THREADS="2")
    dirs = [tempfile.mkdtemp() for _ in range(copies)]
    ps = [subprocess.Popen([sys.executable, "-m", "allen_bot.train_ppo", *launch(kind, d, envs, seed + i, ["--save-play", "none", *(["--init", net] if net else []), *EXTRA], workers, (n + warm) * 16 * envs)],
                           env=env, stdout=open(d + "/log", "w"), stderr=subprocess.STDOUT) for i, d in enumerate(dirs)]
    each = []
    for p, d in zip(ps, dirs):
        if p.wait():
            sys.exit(open(d + "/log").read()[-2000:])
        rec = [json.loads(x) for x in open(d + "/metrics.jsonl")][warm:]
        c, u = (np.array([r[k] for r in rec]) for k in ("collect_s", "update_s"))
        sd = torch.load(d + "/final.pt", map_location="cpu", weights_only=True)
        h = hashlib.sha1(b"".join(sd[k].numpy().tobytes() for k in sorted(sd))).hexdigest()[:12]
        each.append((np.median(c + u), np.median(c), np.median(u), h))
    t, c, u = (float(np.mean([e[i] for e in each])) for i in range(3))
    print(f"{kind} x{copies}, {workers} workers, {envs} envs: {t:.2f} s an update (play {c:.2f}, learn {u:.2f}) = {16 * envs / t:.0f} decisions/s each, {16 * envs / t * copies:.0f} in all; 20M in {20e6 / (16 * envs / t) / 60:.0f} min; "
          f"weights {' '.join(e[3] for e in each)}", flush=True)


def digest(env, infos) -> dict:
    d = {k: hashlib.sha1(v.tobytes()).hexdigest()[:12] for k, v in env.roll.items()}
    d["infos"] = hashlib.sha1(json.dumps(infos, sort_keys=True).encode()).hexdigest()[:12]
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("time", "hash", "prof", "record", "learn", "whole")), ap.add_argument("kind", choices=KINDS)
    ap.add_argument("--envs", type=int, default=64), ap.add_argument("--n", type=int, default=6), ap.add_argument("--warm", type=int, default=4)
    ap.add_argument("--net", default=None), ap.add_argument("--seed", type=int, default=214), ap.add_argument("--out", default=None), ap.add_argument("--raw", action="store_true", help="time: no timers inside, the whole only")
    ap.add_argument("--more", default="", help="more arguments for train_ppo, as one string"), ap.add_argument("--copies", type=int, default=1), ap.add_argument("--workers", type=int, default=6), ap.add_argument("--rolls", default=None), ap.add_argument("--cprof", action="store_true"), ap.add_argument("--exact", action="store_true", help="learn: with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    ap.add_argument("--card", action="store_true", help="time, prof, hash: the nets on the graphics card, as in a run (give the net with --more '--init NET.pt')")
    a = ap.parse_args()
    CARD[0] = a.card
    for k, v in dict(ALLEN_BIAS_DIR="1", ALLEN_RUST_BOTS="1", ALLEN_WORKER_THREADS="1", ALLEN_MENU_OPEN="0", ALLEN_ARENAS="rooms,maze,enclosed,square,temple,pinball").items():
        os.environ.setdefault(k, v)
    EXTRA[:] = a.more.split()
    if a.what == "whole":
        return whole(a.kind, a.net, a.n, a.warm, a.envs, a.workers, a.copies, a.seed)
    if a.what == "learn":
        learn(a.kind, a.net, a.rolls, a.n, a.warm, a.envs, a.seed, not a.raw and not a.cprof, a.cprof, a.exact)
        sys.stdout.flush()
        os._exit(0)
    tm, spent, prof = Timers(), [], None
    if a.what == "time" and not a.raw:
        pieces(tm)
    if a.what == "prof":
        import cProfile
        prof = cProfile.Profile()
    state = {"on": False, "t": 0.0, "cpu": 0.0}

    def on():
        state["t"], state["cpu"], state["all"] = time.perf_counter(), time.thread_time(), time.process_time()
        if prof and state["on"]:
            prof.enable()

    def off():
        if prof and state["on"]:
            prof.disable()
        spent.append((time.perf_counter() - state["t"], time.thread_time() - state["cpu"], time.process_time() - state["all"]))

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
        if a.what == "record":
            import pickle
            for _ in range(a.warm):
                rollout(sd)
            rolls = []
            for _ in range(a.n):
                rollout(sd)
                rolls.append({k: v.copy() for k, v in env.roll.items()})
            pickle.dump({"env": {k: getattr(env, k) for k in ("obs_dim", "priv_dim", "num_agents", "L", "cfg")}, "rolls": rolls}, open(a.out, "wb"), protocol=5)
            run.say("recorded", a.out, len(rolls), "rollouts of", env.num_agents)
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
        run.say(f"{a.kind}, {a.envs} envs: {w:.1f} ms per decision (this thread on a core {c:.1f}, all threads {sum(x[2] for x in spent) / dec * 1e3:.1f}), {a.envs / w * 1e3:.0f} decisions a second; best rollout {min(x[0] for x in spent) / 16 * 1e3:.1f}, worst {max(x[0] for x in spent) / 16 * 1e3:.1f}")
        for k, v in sorted(tm.t.items(), key=lambda kv: -kv[1]):
            run.say(f"  {v / dec * 1e3:7.2f} ms {v / dec * 1e5 / w:5.1f}%  {tm.n[k] / dec:5.1f}x  {k}")
        run.say(f"  {w - sum(tm.t.values()) / dec * 1e3:7.2f} ms         sampling, copying to shared memory")

    run(a.kind, a.envs, a.seed, job, on, off)
    os._exit(0)


if __name__ == "__main__":
    main()
