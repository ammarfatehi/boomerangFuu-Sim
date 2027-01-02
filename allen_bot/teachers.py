"""D102: a fresh net learns from its own wins while it is pulled towards our best nets, and the pull fades out.

Kickstarting (Schmitt et al. 2018) with one teacher per opponent. The student plays every round itself; on the positions it
reaches, the loss gets `coef * KL(teacher || student)`, where the teacher is the net listed for the enemy of that round.
`coef` falls in a straight line to 0 at `until` (share of the run); from there on it is plain PPO, so it can pass its teachers.
D123: with `floor` the pull stops falling there and stays to the end: without it four of four nets got worse the moment it was gone.
The student is never told who it plays or which teacher is speaking, and the saved net is an ordinary one.
"""
from __future__ import annotations

import numpy as np
import torch

from allen_bot.policy import ACTION_NVEC, AllenPolicy


def parse(specs: list[str], n_pool: int) -> list[tuple[str, list[int]]]:
    """["a.pt@0,5", "b.pt@1"] -> [("a.pt", [0, 5]), ("b.pt", [1])]; every pool member needs exactly one teacher."""
    out, seen = [], []
    for s in specs:
        ck, at, ks = s.rpartition("@")
        if not at or not ck:
            raise SystemExit(f"--teach {s}: write CKPT@pool numbers, e.g. best.pt@0,2")
        out.append((ck, [int(k) for k in ks.split(",")]))
        seen += out[-1][1]
    if sorted(seen) != list(range(n_pool)):
        raise SystemExit(f"--teach: every pool member 0..{n_pool - 1} needs exactly one teacher, got {sorted(seen)}")
    return out


SEEN = ("true", "ready", "kill", "fight", "seat", "clock", "shield", "push", "edge", "map", "way", "route", "nav", "index", "change")  # switches that change the numbers a net is shown (policy.arch)


def same_inputs(net, arch: dict, what: str) -> None:
    """An older net that says what it would do reads the inputs of the net in training: with another switch it would be shown numbers it never learned (D243)."""
    odd = [k for k in SEEN if bool(net.arch.get(k)) != bool(arch.get(k))]
    if odd:
        raise SystemExit(f"{what}: it was trained with other inputs than this run ({', '.join(odd)}); make it fit with python -m allen_bot.widen OUT.pt IN.pt SWITCH")


class Teachers:
    def __init__(self, specs: list[str], n_pool: int, obs_dim: int, device, coef: float = 1.0, until: float = 0.5, floor: float = 0.0) -> None:
        self.coef, self.until, self.floor = float(coef), float(until), float(floor)
        self.nets, self.who = [], torch.full((n_pool,), -1, dtype=torch.long, device=device)
        for i, (ck, ks) in enumerate(parse(specs, n_pool)):
            net = AllenPolicy.from_checkpoint(ck, obs_dim=obs_dim, device=device, actor_only=True).eval()
            if net.hold > 1 or net.oracle_actor or net.arch.get("label") or net.toggle:
                raise SystemExit(f"--teach {ck}: held movement, hidden state, a throw toggle or an opponent label can't be taught to a plain net")
            for p in net.parameters():
                p.requires_grad_(False)
            self.nets.append(net)
            self.who[ks] = i
            print(f"teacher {ck} for pool members {ks}", flush=True)

    def coef_at(self, frac: float) -> float:
        return max(self.floor, self.coef * max(0.0, 1.0 - frac / self.until) if self.until > 0 else 0.0)

    @torch.no_grad()
    def targets(self, obs: torch.Tensor, opp: torch.Tensor, mask: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
        """obs (T, B, D), opp / mask (T, B) -> (T, B, sum of heads) log-probabilities of each row's teacher (0 where mask is off)."""
        o, k, m = obs.reshape(-1, obs.shape[-1]), opp.reshape(-1).long(), mask.reshape(-1)
        out = torch.zeros((o.shape[0], sum(ACTION_NVEC)), device=obs.device)
        if bool((k[m] < 0).any()):
            raise RuntimeError("a round against an enemy that is not in the pool has no teacher")
        who = torch.where(m, self.who[k.clamp_min(0)], torch.full_like(k, -1))
        for i, net in enumerate(self.nets):
            rows = torch.nonzero(who == i).flatten()
            for s in range(0, len(rows), chunk):
                r = rows[s:s + chunk]
                out[r] = torch.cat([torch.log_softmax(lg, -1) for lg in net.actor_logits(o[r])], -1)
        return out.reshape(*mask.shape, -1)


@torch.no_grad()
def listen(net, obs: torch.Tensor, fresh: np.ndarray, state: torch.Tensor | None) -> tuple[list[torch.Tensor], torch.Tensor]:
    """A net with a memory listens to rounds that another one plays, as if it played them (lstm.Runner): obs (T, B, D), fresh (T, B) first row of a round,
    its memory from the rollout before (None: none yet) -> what it would say (T*B, n) head by head, its memory now."""
    (T, B), core = obs.shape[:2], net.actor_enc.core
    f = obs.reshape(T * B, -1)
    x = torch.cat([net.actor_enc(f[i:i + 16384]) for i in range(0, T * B, 16384)]).reshape(T, B, -1)
    s = torch.zeros(2, B, net.lstm, device=obs.device) if state is None else state
    go_on = torch.as_tensor(~np.asarray(fresh, bool), device=obs.device).to(torch.float32)[:, None, :, None]
    said = []
    for t in range(T):
        y, s = core(x[t:t + 1], s * go_on[t])
        said.append(y)
    return net.heads(torch.cat(said).reshape(T * B, -1), f), s


OFF = -1e8  # log-probability of everything in a row without a pull: weight exp(OFF) = 0


class OldSelf:
    """D249 (--pull-to CKPT): a net with a memory stays near an older one, only in rounds against the first `first` members of the pool.

    The older net listens to the same rounds with a memory of its own, carried over the whole round as a player's is (lstm.Runner), and
    says what it would do now; the loss gets coef * KL(older || net), teach_kl's mean over all rows, those without a pull count 0.
    """

    def __init__(self, ckpt: str | dict, first: int, obs_dim: int, device, coef: float = 0.2) -> None:
        net = AllenPolicy.from_checkpoint(ckpt, obs_dim=obs_dim, device=device, actor_only=True).eval()
        if not (net.lstm and net.menu) or net.router or net.goals or net.hold > 1 or net.oracle_actor or net.arch.get("label") or net.toggle:
            raise SystemExit(f"--pull-to {ckpt}: needs a plain menu net with a memory")
        if first < 1:
            raise SystemExit("--pull-first: at least one pool member")
        for p in net.parameters():
            p.requires_grad_(False)
        self.net, self.first, self.coef, self.state = net, int(first), float(coef), None
        print(f"pull {coef} towards {'a net in memory' if isinstance(ckpt, dict) else ckpt} in rounds against pool members 0 to {first - 1}", flush=True)

    @torch.no_grad()
    def targets(self, obs: torch.Tensor, fresh: np.ndarray, opp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The next rollout in line: obs (T, B, D), fresh (T, B) first row of a round, opp / mask (T, B) -> (T, B, sum of heads) log-probabilities, OFF where nothing pulls."""
        heads, self.state = listen(self.net, obs, fresh, self.state)
        out = torch.cat([torch.log_softmax(lg, -1) for lg in heads], -1).reshape(*mask.shape, -1)
        on = mask & (opp >= 0) & (opp < self.first)
        return out.masked_fill(~on[..., None], OFF)


def teach_kl(logits: list[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    """Mean over rows of KL(teacher || student), summed over the buttons."""
    lp = torch.cat([torch.log_softmax(lg, -1) for lg in logits], -1)
    return (target.exp() * (target - lp)).sum(-1).mean()
