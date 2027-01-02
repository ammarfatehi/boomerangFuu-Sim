"""D312 (--unlike A.pt B.pt ...): a practice bot is paid for playing like none of the older bots, and like no mix of them.

Allen, 2027-01-01, on PSD-PSRO ("Policy Space Diversity for Non-Transitive Games", arXiv 2306.16884): "Let's try this paper out."
There a new bot gets its wins plus lambda * its distance to the nearest point of the hull of the bots so far (all ways to draw one of
them for a round), as KL between what they say in the situations the new bot gets into. Here:

- The older bots listen to the rounds of the new one, each with a memory of its own, and say what they would do. They never play.
- Only the kind of move counts (KINDS), not the direction: else walking a little askew would pay. Walking and standing are one kind.
- Nearest point: one bot drawn at the start of the round, all equally likely, and weighed by how well it has foretold this round so far. That is a
  point of the hull, and in a whole round at most log(number of bots) further away than the nearest single bot.
- Pay of a decision = coef * (log p_new(kind he chose) - log p_old(the same)). Its mean is the KL. Less the running mean of all decisions, so
  that a long round pays no more than a short one.

**That pay made bots that hold a button and lose** (10 and 25% won against 73): it comes 30 times a second, a kill once. So --unlike-kills: only a
kill pays, coef * how unlike the old ones he got there, 0 to 1 (`led_to`).
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from allen_bot import graphed
from allen_bot.policy import AllenPolicy
from allen_bot.standard import taught
from allen_bot.teachers import listen

KINDS = (("move", 0, 17), ("dash", 17, 25), ("slash", 25, 33), ("throw", 33, 51), ("charge", 51, 52), ("recall", 52, 53))  # columns of menu.MOVES
EPS = 0.02  # this share of everybody's choices is spread over the kinds that are open: nobody is ever infinitely far away


def kinds(logits: torch.Tensor) -> torch.Tensor:
    """(..., 53) what a menu net says -> (..., kinds) log-probabilities. A kind that is closed stays near log 0."""
    lp = torch.log_softmax(logits.float(), -1)
    k = torch.stack([torch.logsumexp(lp[..., a:b], -1) for _, a, b in KINDS], -1)
    there = k > -1e6  # blocked moves have -1e8
    even = torch.where(there, -torch.log(there.sum(-1, keepdim=True).float()), -1e8)
    return torch.logaddexp(k + math.log(1 - EPS), even + math.log(EPS))


def kind_of(move: torch.Tensor) -> torch.Tensor:
    return torch.bucketize(move, torch.tensor([b for _, _, b in KINDS], device=move.device), right=True)


def odds(new: torch.Tensor, old: torch.Tensor, chose: torch.Tensor, fresh: torch.Tensor, on: torch.Tensor, so_far: torch.Tensor | None):
    """new (T, B, kinds), old (N, T, B, kinds), chose (T, B) kinds, fresh (T, B) first row of a round, on (T, B) rows that count, so_far (N, B) from the rollout before
    -> (T, B) log p_new - log p_mix of what he chose, so_far, (N, T, B) who of the old ones it could be."""
    N, T, B = old.shape[:3]
    mine = new.gather(-1, chose[..., None])[..., 0]
    theirs = old.gather(-1, chose[None, ..., None].expand(N, T, B, 1))[..., 0]
    s = torch.zeros(N, B, device=new.device) if so_far is None else so_far
    out, who = torch.zeros(T, B, device=new.device), torch.zeros(N, T, B, device=new.device)
    for t in range(T):
        s = torch.where(fresh[t], 0.0, s)
        w = torch.log_softmax(s, 0)
        who[:, t] = w.exp()
        out[t] = mine[t] - torch.logsumexp(w + theirs[:, t], 0)
        s = s + torch.where(on[t], theirs[:, t], 0.0)
        s = s - s.max(0).values
    return out * on, s, who


WINDOW = 45  # decisions before a kill that count: 1.5 s
USUAL, FULL = 4.0, 12.0  # nats: up to here a kill is nothing special (practice bots from scratch and flag3g 4.3 to 4.8, 1 kill in 10 above 10), from here on as unlike as can be


def led_to(far: torch.Tensor, chose: torch.Tensor, fresh: torch.Tensor, kill: torch.Tensor, past: dict | None) -> tuple[torch.Tensor, dict]:
    """far, chose (T, B) from odds(), fresh (T, B), kill (T, B) rows with a kill, past: from the rollout before -> (T, B) nats at every kill, else 0.
    Counted: every dash, slash, throw, charge and recall that begins in the WINDOW before the kill, in the same round, once, by how unlike the old ones it was. Holding a button is one."""
    T, B = far.shape
    if past is None:
        past = dict(buf=torch.zeros(WINDOW, B, device=far.device), last=torch.zeros(B, dtype=torch.long, device=far.device))
    buf, last, out = past["buf"], past["last"], torch.zeros_like(far)
    for t in range(T):
        buf, last = torch.where(fresh[t], 0.0, buf), torch.where(fresh[t], 0, last)
        begins = (chose[t] != last) & (chose[t] > 0)
        buf = torch.cat([buf[1:], torch.where(begins, far[t], 0.0)[None]])
        last = chose[t]
        out[t] = torch.where(kill[t], buf.sum(0), 0.0)
    return out, dict(buf=buf, last=last)


class Unlike:
    def __init__(self, ckpts: list[str], obs_dim: int, device, coef: float, kills: bool = False) -> None:
        self.nets, self.names, self.coef = [], [str(c).rsplit("/", 1)[-1][:-3] for c in ckpts], float(coef)
        for c in ckpts:
            net = AllenPolicy.from_checkpoint(taught(torch.load(os.path.expanduser(c), map_location="cpu", weights_only=True)), obs_dim=obs_dim, device=device, actor_only=True).eval()
            if not (net.lstm and net.menu) or net.router or net.goals or net.hold > 1 or net.oracle_actor or net.arch.get("label") or net.toggle:
                raise SystemExit(f"--unlike {c}: needs a plain menu net with a memory")
            self.nets.append(net.requires_grad_(False))
        self.state, self.so_far, self.mean, self._told = [None] * len(ckpts), None, None, ([], None)
        self.kills, self.past = kills, None
        self._count = self._both
        if graphed.wanted(device):  # two loops over the decisions of a rollout: one recorded list of jobs for the card instead of 400 single ones
            self._count = graphed.Taped(self._both)
        print(f"paid {coef} for {'kills' if kills else 'playing'} unlike {', '.join(self.names)}", flush=True)

    def _both(self, new, old, chose, first, on, so_far, kill, buf, last):
        """odds() and, where kills pay, led_to()"""
        far, so_far, who = odds(new, old, chose, first, on, so_far)
        nats, past = led_to(far, chose, first, kill & on, dict(buf=buf, last=last)) if self.kills else (far, dict(buf=buf, last=last))
        return far, so_far, who, nats, past["buf"], past["last"]

    @torch.no_grad()
    def pay(self, obs: torch.Tensor, fresh: np.ndarray, said: torch.Tensor, move: torch.Tensor, mask: torch.Tensor, kill: torch.Tensor | None = None, heard: torch.Tensor | None = None) -> torch.Tensor:
        """The next rollout in line: obs (T, B, D), fresh (T, B), said (T*B, 53) what the net in training said, move (T, B) what it chose, mask (T, B), kill (T, B) rows in which he kills -> (T, B) pay
        heard (old bots, T, B, 53): what the old bots would have said, if they listened while it was played (cardplay.Ears)"""
        (T, B), on, dev = mask.shape, mask.bool(), mask.device
        if heard is None:
            heard = []
            for i, net in enumerate(self.nets):
                heads, self.state[i] = listen(net, obs, fresh, self.state[i])
                heard.append(heads[0].reshape(T, B, -1))
            heard = torch.stack(heard)
        if self.so_far is None:
            self.so_far = torch.zeros(len(self.nets), B, device=dev)
            self.past = torch.zeros(WINDOW, B, device=dev), torch.zeros(B, dtype=torch.long, device=dev)
        kill = torch.zeros_like(on) if kill is None else kill
        chose, first = kind_of(move), torch.as_tensor(np.asarray(fresh, bool), device=dev)
        far, self.so_far, who, nats, *self.past = self._count(kinds(said).reshape(T, B, -1), kinds(heard), chose, first, on, self.so_far, kill, *self.past)
        n = on.sum().clamp_min(1)
        now = far.sum() / n
        self.mean = now if self.mean is None else self.mean + 0.02 * (now - self.mean)
        stats = {"unlike/far": now, "unlike/spread": ((far - now) ** 2 * on).sum().div(n).sqrt(), **{f"unlike/near_{a}": x for a, x in zip(self.names, (who * on).sum((1, 2)) / n)},
                 **{f"unlike/does_{k[0]}": x for k, x in zip(KINDS, torch.stack([((chose == i) & on).sum() for i in range(len(KINDS))]) / n)}}
        if self.kills:
            n, share = (kill & on).sum(), ((nats - USUAL) / (FULL - USUAL)).clamp(0, 1)
            stats |= {"unlike/kill_nats": nats.sum() / n, "unlike/kill_share": share.sum() / n, "unlike/kill_full": (share >= 1).sum() / n}  # not a number: nobody killed
        self._told = list(stats), torch.stack([x.float() for x in stats.values()])
        return self.coef * share if self.kills else self.coef * (far - self.mean) * on

    @property
    def stats(self) -> dict[str, float]:
        """For the log, of the last rollout. In one piece: every number fetched by itself is a wait for the card"""
        names, x = self._told
        return {k: v for k, v in zip(names, x.tolist() if names else []) if v == v}


def played(job) -> tuple:
    """(net, foes, matches with each, decisions, seed) -> what the net saw (T, B, inputs), first rows, rows that count, what it said as kinds"""
    net, foes, n, steps, seed = job
    from allen_bot import preflight as F
    from allen_bot.cardplay import light
    from allen_bot.lstm import Runner
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    N = n * len(foes)
    env, p = F._duel(net, foes, N, seed, each=n)
    for x in env.pool.nets:
        light(x)
    run, seen, fresh, said, on, new = Runner(p, N), [], [], [], [], np.ones(N, bool)
    with torch.no_grad():
        for _ in range(steps):
            o = torch.from_numpy(np.array(env.learner_obs()))
            heads = run.logits(o)
            seen.append(o), fresh.append(new), said.append(heads[0]), on.append(torch.from_numpy(np.array(env.current_alive(), dtype=bool)))
            env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in heads], -1))
            new = np.array(env.ended, dtype=bool)
            run.reset(new)
        env.pop_infos()
    return net, torch.stack(seen).numpy(), np.stack(fresh), torch.stack(on).numpy(), kinds(torch.stack(said)).numpy()


@torch.no_grad()
def heard(every: dict, seen, fresh, on, mine, dev) -> list[float]:
    """-> the KL of a net that played to each of the others, who listen on the card"""
    seen, on, mine = (torch.as_tensor(x, device=dev) for x in (seen, on, mine))
    return [float((mine.exp() * (mine - kinds(listen(q, seen, fresh, None)[0][0]).reshape(mine.shape))).sum(-1)[on].mean()) for q in every.values()]


def spread(D: np.ndarray, n: int, first: int, may: np.ndarray) -> list[int]:
    """D[i, j]: how far i plays from j. `first`, then again and again the one that is furthest from the nearest of those that are in."""
    S, took = np.minimum(D, D.T), [first]
    while len(took) < n:
        gap = np.where(may, S[:, took].min(1), -np.inf)
        gap[took] = -np.inf
        took.append(int(gap.argmax()))
    return took


if __name__ == "__main__":
    import json
    import sys
    import tempfile
    import time
    from pathlib import Path
    from allen_bot.cores import CHECKS, crew
    out, procs, n, steps, foes, *names = sys.argv[1:]  # OUT.json PROCS MATCHES DECISIONS A,B,C,D [BOT ...] [: BOT ...]   those after the colon only listen   (bfu run allen_bot/unlike.py ...)
    for k, v in dict(ALLEN_KEPT="1", ALLEN_RUST_BOTS="1", ALLEN_MENU_OPEN="0", OMP_NUM_THREADS="1", ALLEN_ARENAS="rooms,maze,enclosed").items():
        os.environ.setdefault(k, v)
    os.nice(19)  # the trainings come first
    at, t = Path.home() / ".bfu/league", time.time()
    plays = names.index(":") if ":" in names else len(names)
    names = [x for x in names if x != ":"] or [f.stem for f in sorted(at.glob("*.pt"))]
    now = Path(tempfile.mkdtemp())  # all of them with today's inputs: they play as before (standard.py), and can listen to each other
    who = {Path(x).stem if "/" in x else x: os.path.expanduser(x) if "/" in x else at / f"{x}.pt" for x in [*names, *foes.split(",")]}  # a name with a / in it is a file
    names = [Path(x).stem if "/" in x else x for x in names]
    for x, f in who.items():
        torch.save(taught(torch.load(f, map_location="cpu", weights_only=True)), now / f"{x}.pt")
    every, done = [str(now / f"{x}.pt") for x in names], {}
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    with crew(*CHECKS).Pool(int(procs), maxtasksperchild=4) as pool:
        nets = {}
        for net, seen, fresh, on, mine in pool.imap_unordered(played, [(f, [f"past:{now}/{x}.pt" for x in foes.split(",")], int(n), int(steps), 7 + i) for i, f in enumerate(every[:plays or None])], chunksize=1):
            nets = nets or {f: AllenPolicy.from_checkpoint(f, obs_dim=seen.shape[-1], device=dev, actor_only=True).eval() for f in every}
            done[Path(net).stem] = dict(far=heard(nets, seen, fresh, on, mine, dev), does=np.exp(mine)[on].mean(0).tolist())
            if len(done) in (1, int(procs), plays) or len(done) % 10 == 0:
                print(f"{len(done)} of {len(names)} bots, {time.time() - t:.0f} s", flush=True)
    Path(os.path.expanduser(out)).write_text(json.dumps(dict(names=names, kinds=[k[0] for k in KINDS], bots=done)))
