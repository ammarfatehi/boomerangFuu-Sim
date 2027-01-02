"""D328, row 239 (Allen: "because we added the new options to the auto router, I think we have to retrain it", "let's add a bunch of steps"): the auto router learns by playing.

Finished bots do the moving and stay as they are; the router picks the place on every decision, and only it learns (PPO), from who kills whom. Before (D187) it learned from 34,000 moments of a bot that could not move
in 64% of them and had its boomerang on the ground in 3.5%.

  python -m allen_bot.routertrain OUT_DIR MILLIONS WALKERS FOES [PROCS=8] [--from ROUTER.npz] [--envs 48] [--seed 1]
     WALKERS, FOES: nets, comma apart (WALKERS walk where the navigator leads, --nav-input). FOES: FILE or FILE=WEIGHT. Goes on from OUT_DIR/state.pt if it is there
  OUT_DIR/now.npz the router now; OUT_DIR/router_10M.npz ... one every million or --every; they go where auto_router.npz is (autorouter.FILE, ALLEN_ROUTER=FILE to try one)

  a worker   plays AllenVecEnv with one walker against a mix of enemies. The opponents' navigator keeps the router in use (auto_router.npz)
  the judge  (critic) sees what the router sees, and who plays; thrown away afterwards. It learns while the workers play the next lesson: they wait for the router alone
  the pay    +.5 for a kill, -.5 for a death: in a duel that is the round"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

GAMMA, LAM, T = 0.997, 0.97, 128  # decisions, 30 a second: a third of the pay counts after 12 s; lessons look about a second ahead and then ask the judge
CLIP, KL, MB, EPOCHS = 0.2, 0.01, 4096, 2


class Draw:
    """Sits where the navigator has its router: picks by chance, by the odds the ratings stand for, and keeps what it saw"""

    def __init__(self, file: str, seed: int):
        from allen_bot.autorouter import AutoRouter
        self.make, self.g, self.last = AutoRouter, np.random.default_rng(seed), None
        self.load(file)

    def load(self, file: str) -> None:
        self.r = self.make(file)

    def pick(self, seen, places):
        from allen_bot.autorouter import READS, SHARP
        from allen_bot.goals import block
        v = block(self.r.rate(seen, places) * SHARP, places, np).astype(np.float64); v -= v.max(1, keepdims=True); p = np.exp(v); p /= p.sum(1, keepdims=True)
        to = (p.cumsum(1) > self.g.random((len(p), 1))).argmax(1)  # a place that is not there has no odds
        self.last = np.concatenate([seen[:, :READS], places], 1).astype(np.float16), to, np.log(np.maximum(p[np.arange(len(p)), to], 1e-12)).astype(np.float32)
        return to


def worker(pipe, k: int, walker: str, foes: list, weights: list, envs: int, seed: int, file: str, room) -> None:
    try:
        play(pipe, k, walker, foes, weights, envs, seed, file, room)
    except (EOFError, KeyboardInterrupt, BrokenPipeError):
        pass


def play(pipe, k, walker, foes, weights, N, seed, file, room) -> None:
    """room: memory that the trainer sees too, for what the router saw: 33 MB a lesson, too much to send"""
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot.autorouter import READS
    from allen_bot.goals import GOAL_W
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    from allen_bot.reward import RewardCfg
    from allen_bot.train_ppo import late_pay
    env, p = _duel(walker, [f"past:{f}" for f in foes], N, seed, each=N);  # past: they draw their moves, as in matches
    dice = np.random.default_rng(seed + 1); w = np.array(weights, float) / sum(weights)  # each=N: a list of enemies; who plays is drawn below
    env._sample = lambda e: int(dice.choice(len(foes), p=w))
    zero = {f: 0.0 for f, v in vars(RewardCfg()).items() if isinstance(v, float) and f not in ("gamma", "nav_free", "nav_cap", "idle_far", "idle_speed")}
    env.cfg = RewardCfg(**{**zero, "kill": 0.5, "death": -0.5, "gamma": GAMMA}); env.shaping_scale = 0.0
    mine = Draw(file, seed + 2); env.navigator.router = mine; run = Runner(p, N)
    for e in range(N): env._draw_opponents(e)
    env._refresh_features(np.ones(N, bool))
    X, seat = seen(room, N), env.opp_seats[0]
    while True:
        new = pipe.recv()
        if new is None: return
        mine.load(new)  # the place of the coming decision was picked already, with the odds it had then: those are what is written down
        A, P, R, E, M, F, W = np.zeros((T, N), np.int8), np.zeros((T, N), np.float32), np.zeros((T, N), np.float32), np.zeros((T, N), bool), np.zeros((T, N), bool), np.zeros((T, N), np.int16), []
        for t in range(T + 1):
            on = np.nonzero(env.alive.reshape(-1))[0]; x, to, lp = mine.last
            if len(x) != len(on): raise RuntimeError(f"the router was asked for {len(x)} players and {len(on)} are alive")
            X[t] = 0; X[t, on] = x
            if t == T: break  # only for the judge: this decision is the first of the next lesson
            A[t, on], P[t, on], M[t, on] = to, lp, True; F[t] = np.where(env.is_snap[:, seat], env.snap_idx[:, seat], env.script_idx[:, seat])
            with torch.no_grad():
                L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
            _, r, end, _, _ = env.step(np.stack([torch.multinomial(torch.softmax(y, -1), 1)[:, 0].numpy() for y in L], -1)); run.reset(env.ended)
            R[t], E[t] = r, end
            W += [(float(i["win"]) + .5 * float(i["draw"]) * (not i["win"])) for i in env.pop_infos()]
        pipe.send((A, P, late_pay(R, M), E, M, F, W,  # a kill after his own death goes to his last decision, so both dead is worth nothing
                    env.alive.reshape(-1).copy()))


def seen(room, N: int) -> np.ndarray:
    """what the router saw in a worker's lesson (T + 1, N, inputs), in the memory both look at"""
    return np.frombuffer(room, np.float16).reshape(T + 1, N, -1)


class Judge:
    """value of a moment for the router's player; who plays is told apart from the rest"""

    def __new__(cls, r, who: int):
        import copy

        import torch.nn as nn

        class J(nn.Module):
            def __init__(self):
                super().__init__(); self.enc = copy.deepcopy(r.enc); w = r.head.in_features; self.who = nn.Embedding(who, w); self.out = nn.Sequential(nn.Linear(w, 256), nn.GELU(), nn.Linear(256, 1)); nn.init.zeros_(self.who.weight)
            def forward(self, x, who): return self.out(self.enc(x) + self.who(who))[:, 0]
        return J()


def torch_router(file: str, device):
    """the router as a net that can learn; its head says odds (ratings x SHARP)"""
    import torch

    from allen_bot.autorouter import SHARP, CardRouter
    r = CardRouter(device, file).r
    with torch.no_grad(): r.head.weight.mul_(SHARP); r.head.bias.mul_(SHARP)
    seer = {id(p) for p in r.enc.seer.parameters()} if hasattr(r.enc, "seer") else set()
    for p in r.parameters(): p.requires_grad_(id(p) not in seer and p.is_floating_point())
    return r


def write(r, like: str, out: str) -> None:
    """back into the file of a router, every number that was there"""
    from allen_bot.autorouter import SHARP
    z = dict(np.load(like)); e = "actor_enc."; sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in r.state_dict().items()}
    for k in z:
        if k.startswith(e) and "enc." + k[len(e):] in sd: z[k] = sd["enc." + k[len(e):]].reshape(z[k].shape)
    z["actor_heads.0.weight"], z["actor_heads.0.bias"] = sd["head.weight"] / SHARP, sd["head.bias"] / SHARP
    tmp = out + ".tmp.npz"; np.savez(tmp, **z); os.replace(tmp, out)


def logits(r, x):
    from allen_bot.goals import block
    import torch
    return block(r.head(r.enc(x)), x, torch)


def worth(rew, v, end, on):
    """(T, B) the pay and v (T + 1, B) the judge's values -> how much better each pick was than thought, and what the judge should have said"""
    from allen_bot.train_ppo import compute_masked_gae
    return compute_masked_gae(rewards=rew, values=v[:-1], terminals=end, masks=on, next_value=v[-1], gamma=GAMMA, gae_lambda=LAM)


def pull(d, ad):
    """d: how much likelier the pick is now than when it was made (log), ad: how good it was -> the loss (PPO): no gain from going further than CLIP, always a way back"""
    import torch
    q = d.exp(); return torch.max(-ad * q, -ad * q.clamp(1 - CLIP, 1 + CLIP)).mean()


def main() -> None:
    import torch

    from allen_bot.autorouter import FILE, READS
    from allen_bot.goals import GOAL_W, GOALS, spread
    from allen_bot.train_ppo import adapt_lr_for_kl
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("millions", type=float); ap.add_argument("walkers"); ap.add_argument("foes"); ap.add_argument("procs", type=int, nargs="?", default=8)
    ap.add_argument("--from", dest="start", default=str(FILE)); ap.add_argument("--envs", type=int, default=48); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--every", type=float, default=5.0); ap.add_argument("--ent", type=float, default=0.003); ap.add_argument("--soft", type=float, default=1.0, help="how sure of itself the router is at the start: 1 as in the file, 0 without an opinion, so that it tries everything"); ap.add_argument("--warm", type=int, default=10, help="lessons in which only the judge learns")
    ap.add_argument("--device", default=""); a = ap.parse_args(); out = Path(os.path.expanduser(a.out)); out.mkdir(parents=True, exist_ok=True); now = str(out / "now.npz")
    full = lambda s: [os.path.expanduser(x) for x in s.split(",")]; walkers = full(a.walkers); foes = [x.partition("=")[0] for x in full(a.foes)]; weights = [float(x.partition("=")[2] or 1) for x in full(a.foes)]
    for x in walkers:
        if "actor_enc.nav_input" not in torch.load(x, map_location="cpu", weights_only=True): raise SystemExit(f"{x} does not walk where the navigator leads")
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")); torch.manual_seed(a.seed); torch.distributions.Distribution.set_default_validate_args(False)
    r = torch_router(a.start, dev); J = Judge(r, len(walkers) * len(foes)).to(dev)
    with torch.no_grad(): r.head.weight.mul_(a.soft); r.head.bias.mul_(a.soft)
    learn = [p for p in r.parameters() if p.requires_grad]; judge = [p for p in J.parameters() if p.requires_grad]
    opt, jopt = torch.optim.Adam(learn, 3e-5, eps=1e-5), torch.optim.Adam(judge, 5e-4, eps=1e-5); steps = n = 0; t0 = time.time()
    if (out / "state.pt").exists():
        s = torch.load(out / "state.pt", map_location=dev, weights_only=True); r.load_state_dict(s["r"]); J.load_state_dict(s["J"]); opt.load_state_dict(s["opt"]); jopt.load_state_dict(s["jopt"]); steps, n = s["steps"], s["n"]; print(f"goes on from {steps / 1e6:.2f}M", flush=True)
    os.environ["RAYON_NUM_THREADS"] = "2"  # the simulator of a worker. A thread a core (120 on the laptop) is no faster there when it is quiet, and takes two to three times as long beside other jobs
    write(r, a.start, now); ctx = get_context("spawn"); W, rooms, rest = [], [], None
    for k in range(a.procs):
        here, there = ctx.Pipe(); room = ctx.RawArray("H", (T + 1) * a.envs * (READS + GOAL_W)); rooms.append(seen(room, a.envs))
        q = ctx.Process(target=worker, args=(there, k, walkers[k % len(walkers)], foes, weights, a.envs, 1000 * a.seed + k + 7919 * n, now, room), daemon=True); q.start(); W.append((here, q))
    def judged(i, fx, fw, fr):
        loss = 0.5 * (J(fx[i].float(), fw[i]) - fr[i]).pow(2).mean(); jopt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(judge, 1.0); jopt.step()
    in_turns = os.environ.get("ALLEN_JUDGE_IN_TURNS") == "1"  # he and the router batch by batch while the workers wait, as it was: for the test that it is the same
    log = open(out / "log.jsonl", "a"); wins: list = []; mark = steps
    while steps < a.millions * 1e6:
        for c, _ in W: c.send(now)
        if rest: rest()  # the judge's part of the last lesson
        got = []
        for k, (c, q) in enumerate(W):
            while not c.poll(5):
                if not q.is_alive(): raise SystemExit(f"worker {k} died")
            got.append(c.recv())
        X = np.concatenate(rooms, 1); A, P, R, E, M, F = (np.concatenate([g[i] for g in got], 1) for i in range(6)); wins = (wins + [x for g in got for x in g[6]])[-4000:]
        B = X.shape[1]; who = torch.from_numpy(F.astype(np.int64) + len(foes) * np.repeat([k % len(walkers) for k in range(a.procs)], a.envs)[None]).to(dev); last = np.concatenate([g[7] for g in got])
        x = torch.from_numpy(X).to(dev); act, lp, rew, end, on = (torch.from_numpy(y).to(dev) for y in (A.astype(np.int64), P, R, E, M)); who_ = torch.cat([who, who[-1:]])
        with torch.no_grad():
            v = torch.cat([J(x.reshape(-1, x.shape[-1])[i:i + 8192].float(), who_.reshape(-1)[i:i + 8192]) for i in range(0, (T + 1) * B, 8192)]).reshape(T + 1, B)
            adv, ret = worth(rew, v, end, on)
        ok = on.reshape(-1).nonzero()[:, 0]; fx, fa, fl, fr, fw = x[:T].reshape(T * B, -1), act.reshape(-1), lp.reshape(-1), ret.reshape(-1), who.reshape(-1); ad = adv.reshape(-1); ad = (ad - ad[ok].mean()) / (ad[ok].std() + 1e-8)
        ev = float(1 - (ret - v[:T])[on].var() / ret[on].var().clamp(min=1e-8)); kls, ents, off, turns = [], [], [], []
        for _ in range(EPOCHS):
            turns.append([i for i in ok[torch.randperm(len(ok), device=dev)].split(MB) if len(i) >= MB // 2])
            for i in turns[-1]:
                if in_turns: judged(i, fx, fw, fr)
                if n < a.warm: continue
                o = fx[i].float(); lo = logits(r, o); lg = torch.log_softmax(lo, -1); d = lg.gather(1, fa[i, None])[:, 0] - fl[i]; ent = spread(lo, o).mean()  # variety among places, not changing his mind
                l = pull(d, ad[i]) - a.ent * ent; opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(learn, 0.5); opt.step()
                kls.append(((d.exp() - 1) - d).mean().detach()); ents.append(ent.detach())
                if len(kls) == 1: off.append(float(d.detach().abs().mean()))  # before anything moved: the net here says what the worker's said
            if kls and float(torch.stack(kls[-max(1, len(ok) // MB):]).mean()) > 2.5 * KL: break
        kl = float(torch.stack(kls).mean()) if kls else 0.0; g = opt.param_groups[0]
        if kls: g["lr"] = adapt_lr_for_kl(g["lr"], kl, KL, lr_min=1e-6, lr_max=1e-3, factor=1.5)
        n_ = int(M.sum()); steps += n_; n += 1; write(r, a.start, now); k = M[1:] & M[:-1] & ~E[:-1]; z = dict(steps=steps, win=round(float(np.mean(wins)), 4) if wins else None, ev=round(ev, 3), kl=round(kl, 4), lr=g["lr"], ent=round(float(torch.stack(ents).mean()), 3) if ents else None, off=round(off[0], 4) if off else None,
            changes=round(30 * float((A[1:] != A[:-1])[k].mean()), 2), places={GOALS[i]: round(float(c), 3) for i, c in enumerate(np.bincount(A[M], minlength=13) / M.sum())}, sps=round((steps - mark) / (time.time() - t0)))
        log.write(json.dumps(z) + "\n"); log.flush()
        if n % 10 == 1: print(json.dumps({k: v for k, v in z.items() if k != "places"}), flush=True)
        if int(steps / (a.every * 1e6)) > int((steps - n_) / (a.every * 1e6)) or steps >= a.millions * 1e6:
            write(r, a.start, str(out / f"router_{round(steps / 1e6)}M.npz"))
        def rest(fx=fx, fw=fw, fr=fr, turns=turns):
            """the judge learns from the same rows in the same order, as often as the router did; its loss and his have nothing in common. And every million or so all is saved"""
            for i in () if in_turns else (i for t in turns for i in t): judged(i, fx, fw, fr)
            if n % 20 == 0 or steps >= a.millions * 1e6:
                torch.save(dict(r=r.state_dict(), J=J.state_dict(), opt=opt.state_dict(), jopt=jopt.state_dict(), steps=steps, n=n), out / "state.tmp"); os.replace(out / "state.tmp", out / "state.pt")
    if rest: rest()
    for c, _ in W: c.send(None)
    print("TRAINED", steps, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed"); os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1"); os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    main()
