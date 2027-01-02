"""The critic learns on the processor, beside the actor on the graphics chip (Speed 44, the laptop).

With two big trainings the laptop's chip is busy all the time and its processor for a third. The critic is a small net: what it does takes more than a quarter of the chip's time all the same (205 of 710 ms an
update), and nobody reads it until the next rollout is scored. So it lives on the processor here, and one thread takes its steps while the actor learns and the next rollout is played. Which rows a step learns from is drawn as ever, before it, and the two nets
share no weights, so it is the same learning; only the last digits are the processor's.

torch is slow at two things there: the gradient of GELU (one number at a time) and small pictures. `Gelu` and `Pictures` are the same sums in a few large steps, 4 to 7 times as fast; a step of 1,024 rows
takes 25 instead of 60 ms with them. ALLEN_CRITIC_BESIDE=0: the critic stays on the chip."""
from __future__ import annotations

import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F

R2, RP = 2 ** -0.5, 0.3989422804014327  # 1 / sqrt(2), 1 / sqrt(2 pi)
THREADS = 4  # for the values of a rollout: this training's workers have nothing to do then


class _Gelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        below = torch.erf(x * R2).add_(1).mul_(0.5)  # the share of the bell curve below x
        ctx.save_for_backward(x, below)
        return x * below

    @staticmethod
    def backward(ctx, g):
        x, below = ctx.saved_tensors
        return (x * x).mul_(-0.5).exp_().mul_(RP).mul_(x).add_(below).mul_(g)


class Gelu(nn.Module):
    """nn.GELU"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _Gelu.apply(x) if torch.is_grad_enabled() and x.requires_grad else F.gelu(x)


def windows(C: int, side: int, stride: int) -> torch.Tensor:
    """For every place of the layer after C pictures of side x side the 9 * C numbers it looks at (3 x 3, one row of zeros around), in the order of its weights; C * side * side: the zero"""
    A = (side + stride - 1) // stride
    r, q, c, k = torch.meshgrid(torch.arange(A), torch.arange(A), torch.arange(C), torch.arange(9), indexing="ij")
    y, x = r * stride + k // 3 - 1, q * stride + k % 3 - 1
    at = (c * side + y) * side + x
    return torch.where((y >= 0) & (y < side) & (x >= 0) & (x < side), at, C * side * side).reshape(A * A, C * 9)


class _Pictures(torch.autograd.Function):
    """Two layers of 3 x 3 with a ReLU behind each. x: (rows, C * side * side), wants no gradient -> (rows, O * K * K)"""

    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2, i1, i2):
        N, M, O = len(x), len(b1), len(b2)
        X = F.pad(x, (0, 1)).index_select(1, i1.reshape(-1)).reshape(-1, i1.shape[1])
        a = torch.addmm(b1, X, w1.reshape(M, -1).t()).clamp_min_(0)  # (rows * places, M)
        Y = F.pad(a.reshape(N, -1, M).transpose(1, 2).reshape(N, -1), (0, 1)).index_select(1, i2.reshape(-1)).reshape(-1, i2.shape[1])
        y = torch.addmm(b2, Y, w2.reshape(O, -1).t()).clamp_min_(0)
        ctx.save_for_backward(X, a, Y, y, w1, w2, i1, i2)
        return y.reshape(N, -1, O).transpose(1, 2).reshape(N, -1)

    @staticmethod
    def backward(ctx, g):
        X, a, Y, y, w1, w2, i1, i2 = ctx.saved_tensors
        N, M, O = len(g), len(w1), len(w2)
        d = g.reshape(N, O, -1).transpose(1, 2).reshape(-1, O) * (y > 0)
        m = g.new_zeros(N, M * len(i1) + 1).index_add_(1, i2.reshape(-1), (d @ w2.reshape(O, -1)).reshape(N, -1))[:, :-1]
        e = m.reshape(N, M, -1).transpose(1, 2).reshape(-1, M) * (a > 0)
        return None, (e.t() @ X).reshape(w1.shape), e.sum(0), (d.t() @ Y).reshape(w2.shape), d.sum(0), None, None


class Pictures(nn.Module):
    """A net of two such layers (policy.GridEncoder's `near` and `far`) with its very weights: (rows, C, side, side) -> (rows, O, K, K)"""

    def __init__(self, net: nn.Sequential):
        super().__init__()
        self.net, self.at = [net], {}  # in a list: the weights belong to the other one

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, _, b, _ = self.net[0]
        side = x.shape[-1]
        if side not in self.at:
            A = (side + a.stride[0] - 1) // a.stride[0]
            self.at[side] = windows(a.in_channels, side, a.stride[0]), windows(a.out_channels, A, b.stride[0]), (A + b.stride[0] - 1) // b.stride[0]
        i1, i2, K = self.at[side]
        return _Pictures.apply(x.reshape(len(x), -1), a.weight, a.bias, b.weight, b.bias, i1, i2).reshape(len(x), -1, K, K)


def wanted(device, policy) -> bool:
    """On Apple's chip, for a critic that shares nothing with the actor"""
    return (torch.device(device).type == "mps" and os.environ.get("ALLEN_CRITIC_BESIDE", "1") != "0" and policy.critic_priv_dim > 0 and policy.critic_grid != "actor"
            and not getattr(policy, "oracle_actor", False))


class Critic:
    """The critic of `policy`, moved to the processor, and all that is asked of it in training."""

    def __init__(self, policy, opt: torch.optim.Optimizer, rows: int, obs_dim: int, norm: float):
        """opt: its optimizer, with what it remembers so far -> self.opt. rows: of a rollout. norm: the longest gradient"""
        self.p, self.norm = policy, norm
        had = opt.state_dict()
        policy.critic_enc.to("cpu"), policy.critic_head.to("cpu")
        g = opt.param_groups[0]
        self.opt = torch.optim.Adam(policy.critic_parameters(), lr=g["lr"], betas=g["betas"], eps=g["eps"], fused=True)
        self.opt.load_state_dict(had)
        quick(policy.critic_enc)
        self.obs, self.priv, self.ret = torch.zeros(rows, obs_dim), torch.zeros(rows, policy.critic_priv_dim), None
        self.crew = ThreadPoolExecutor(THREADS, "values", initializer=_alone)

    def look(self, obs: torch.Tensor, priv: torch.Tensor, last_obs: torch.Tensor, last_priv: torch.Tensor) -> None:
        """Begins with a finished rollout (T, B, ..) and the moment after it (B, ..); `values` has the answers. Keeps a copy of the rollout: the workers write over theirs later."""
        T, B = obs.shape[:2]
        o, q, out = obs.reshape(T * B, -1), priv.reshape(T * B, -1), torch.empty(T * B)

        def part(a: int, b: int) -> None:
            self.obs[a:b], self.priv[a:b] = o[a:b], q[a:b]
            out[a:b] = self._say(self.obs[a:b], self.priv[a:b])
        n = 512
        todo = [self.crew.submit(part, i, min(i + n, T * B)) for i in range(0, T * B, n)]
        after = [self.crew.submit(self._say, last_obs[i:i + n], last_priv[i:i + n]) for i in range(0, B, n)]
        self.asked = todo, out.reshape(T, B), after

    def values(self) -> tuple[torch.Tensor, torch.Tensor]:
        """What the critic says to the rollout (T, B) and to the moment after it (B,)"""
        todo, out, after = self.asked
        for f in todo:
            f.result()
        return out, torch.cat([f.result() for f in after])

    @torch.no_grad()
    def _say(self, obs: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        return self.p.get_value(obs, priv=priv)

    def step(self, rows: torch.Tensor) -> torch.Tensor:
        """One step of learning from these rows of the rollout -> the loss. As train_ppo.ppo_update's critic_step"""
        loss = 0.5 * ((self.p.get_value(self.obs[rows], priv=self.priv[rows]) - self.ret[rows]) ** 2).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.p.critic_parameters(), self.norm)
        self.opt.step()
        return loss.detach()

    def explained(self, rows: torch.Tensor) -> float:
        """How much of the returns it foresees (1: all)"""
        ret, n = self.ret[rows], 512
        var = ret.var()
        says = torch.cat([f.result() for f in [self.crew.submit(lambda r: self._say(self.obs[r], self.priv[r]), r) for r in rows.split(n)]])
        return float(1.0 - (ret - says).var() / (var + 1e-8)) if var > 1e-8 else 0.0


class Steps:
    """The steps of one update, in a thread: it takes every one that is `append`ed, in that order. Stands in for graphed.Later."""

    def __init__(self, critic: Critic, ret: torch.Tensor):
        """ret: the returns of all rows of the rollout"""
        critic.ret = ret
        self.critic, self.todo, self.losses, self.failed, self.end = critic, queue.SimpleQueue(), [], None, None
        self.thread = threading.Thread(target=self._run, name="critic", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        _alone()
        while (rows := self.todo.get()) is not None:
            if self.failed is None:
                try:
                    self.losses.append(self.critic.step(rows))
                except BaseException as e:  # raised where somebody reads it: in `finish`
                    self.failed = e

    def append(self, rows: torch.Tensor) -> None:
        self.todo.put(rows)

    def one(self) -> bool:
        """Nothing is left to do for whoever asks: the thread does it"""
        return False

    def finish(self) -> dict[str, float]:
        """Waits for the last step -> the numbers for the log"""
        self.todo.put(None)
        self.thread.join()
        if self.failed is not None:
            raise self.failed
        return self.end(self.losses)


def _alone() -> None:
    """A thread that does its sums itself, on a fast core"""
    from allen_bot.cores import first
    first()
    torch.set_num_threads(1)


def quick(enc: nn.Module) -> None:
    """The slow parts of an encoder that lives on the processor, in place. Its weights and their names stay."""
    for m in list(enc.modules()):
        for name, sub in list(m.named_children()):
            if type(sub) is nn.GELU and sub.approximate == "none":
                setattr(m, name, Gelu())
    from allen_bot.policy import GridEncoder
    for m in enc.modules():
        if isinstance(m, GridEncoder):
            m.quick = [Pictures(m.near), Pictures(m.far)]  # a plain list: no part of the net
