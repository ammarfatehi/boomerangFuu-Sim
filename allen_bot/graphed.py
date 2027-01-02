"""The learning step as CUDA graphs: the card gets one recorded list of jobs instead of 600 single ones a step.

Why (2026-12-28, RTX 3080): an update was 7,500 jobs of 2 microseconds, 80 ms of work for the card, and 460 ms because one Python thread hands them out one by one.
What: the first time a step of some size comes it runs as always, the second time it is recorded, from then on replayed. The same mathematics on the same rows in the
same order; Adam counts its steps on the card (capturable), so the last bits differ. What the recording cannot do (--rewind, --teach, ...)
and every other device goes the old way in train_ppo.ppo_update. ALLEN_GRAPHS=0 = the old way always.
"""
from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn

MOST = 8  # recordings of the actor's step: one for each number of LSTM sequences (whole 16s), a rare size beyond these runs unrecorded


def wanted(device) -> bool:
    return torch.device(device).type == "cuda" and os.environ.get("ALLEN_GRAPHS", "1") != "0"


def fused(params) -> dict:
    """For torch.optim.Adam: all weights in a few jobs for the graphics card instead of ten for each of them. The same sums, other last digits."""
    kind = next(iter(params)).device.type
    return {"fused": True} if kind in ("cuda", "mps") and os.environ.get("ALLEN_FUSED_ADAM", "1") != "0" else {}


def go() -> None:
    """The card starts now on what it was given. Under Windows, WSL included, the driver collects commands and sends them off when somebody waits for the result: work that was handed over
    "meanwhile" began only when its time was up (Speed 41). Asking is enough, nobody waits here"""
    torch.cuda.current_stream().query()


def set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for g in opt.param_groups:
        if isinstance(g["lr"], torch.Tensor):
            g["lr"].fill_(lr)  # a recording reads this very tensor
        else:
            g["lr"] = lr


def _ready(opt: torch.optim.Optimizer) -> None:
    """Adam that keeps its step count and learning rate on the card."""
    for g in opt.param_groups:
        dev = g["params"][0].device
        g["capturable"], g["fused"] = True, bool(fused(g["params"]))
        g["foreach"] = not g["fused"]
        g["lr"] = torch.tensor(float(g["lr"]), dtype=torch.float32, device=dev)
        for p in g["params"]:
            if "step" in opt.state.get(p, {}):
                opt.state[p]["step"] = torch.as_tensor(opt.state[p]["step"], dtype=torch.float32).to(dev).clone()


class Taped:
    """A function of tensors, without gradient, as one recording: called with other sizes it records again. It reads weights where they are."""

    def __init__(self, fn):
        self.fn, self.key = fn, None

    @torch.no_grad()
    def __call__(self, *x: torch.Tensor):
        key = tuple((tuple(a.shape), a.dtype) for a in x)
        if key != self.key:
            self.key, self.x, self.g = key, [a.clone() for a in x], torch.cuda.CUDAGraph()
            self.fn(*self.x)  # the first time libraries set themselves up
            torch.cuda.synchronize()
            with torch.cuda.graph(self.g):
                self.out = self.fn(*self.x)
        for a, b in zip(self.x, x):
            a.copy_(b)
        self.g.replay()
        return tuple(o.clone() for o in self.out)


class Later:
    """The critic's steps of an update, taken on the graphics card while the workers play the next rollout: nobody reads the critic until that one is scored. Which rows each
    step learns from was drawn before the first, and the actor shares no weights with the critic, so the numbers are the same as one after the other."""

    def __init__(self, step, jobs: list, end):
        """step(job) -> its loss; end(losses) -> the numbers for the log"""
        self.step, self.jobs, self.end, self.losses = step, jobs, end, []

    def one(self) -> bool:
        """The next step, if there is one."""
        if self.jobs:
            with torch.enable_grad():
                self.losses.append(self.step(self.jobs.pop(0)))
            if self.losses[-1].is_cuda:
                go()
        return bool(self.jobs)

    def finish(self) -> dict[str, float]:
        """What is left, then the numbers for the log."""
        while self.jobs:
            self.one()
        return self.end(self.losses)


class Steps:
    """The two kinds of steps of an update, on buffers that never move."""

    def __init__(self, policy, actor_opt, critic_opt, rnn, *, clip_coef: float, ent_coef: float, max_grad_norm: float, button_ent: float, pull: float = 0.0, places: float | None = None):
        self.pull = pull  # D249: weight of staying near an older net
        self.places = places  # D177, --goals: how many times ent_coef for the choice of the place; None = no places
        self.p, self.ao, self.co, self.rnn = policy, actor_opt, critic_opt, rnn
        self.clip, self.ent, self.norm, self.button_ent = clip_coef, ent_coef, max_grad_norm, button_ent
        self.fix: dict[str, torch.Tensor] = {}
        self._forget()
        for o in (actor_opt, critic_opt, *([rnn.head_opt] if rnn.coef else [])):
            _ready(o)
        rnn.aux = None  # see _actor
        self.replay = copy.copy(rnn)  # the same code as ever, looking at the buffers here

    @staticmethod
    def fits(rnn) -> bool:
        """Only once the replay reaches back as far as it ever will: before that its sizes change with every rollout."""
        return len(rnn.past) == rnn.keep + 1 and rnn.full["x"] is not None and (not rnn.coef or rnn.truth is not None)

    def _forget(self) -> None:
        self.done: dict = {}  # size -> (inputs, recording, outputs) or, seen once, None
        self.pool = torch.cuda.graph_pool_handle()  # torch closes one for good with its last recording

    def _put(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """x into its buffer; a buffer that has to change its size takes the recordings with it."""
        if name not in self.fix or self.fix[name].shape != x.shape or self.fix[name].dtype != x.dtype:
            self.fix[name] = x.detach().clone()
            self._forget()
        else:
            self.fix[name].copy_(x)
        return self.fix[name]

    def _here(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Something of the run's that stays where it is: used there, without a copy. If it did move, the recordings go."""
        was = self.fix.get(name)
        if was is None or (was.data_ptr(), was.shape) != (x.data_ptr(), x.shape):
            self._forget()
        self.fix[name] = x
        return x

    @torch.no_grad()
    def load(self, obs, priv, act, logp, now, adv, ret, temp, old=None, free=None, goals=None) -> None:
        """What this update learns from, (T, B, ...) each; temp may be None. old: teachers.OldSelf.targets, with a pull. free: False where a walk was under way (--move-hold).
        goals: with places, as ppo_update has them."""
        assert (old is not None) == (self.pull > 0) and (goals is not None) == (self.places is not None)
        g_logp, g_walk = (goals[0], goals[1] * goals[2]) if goals is not None else (None, None)
        flat = lambda x: x.reshape((-1,) + tuple(x.shape[2:]))
        had = "temp" in self.fix
        if had != (temp is not None):
            self.fix.pop("temp", None), self._forget()
        r, me, T = self.replay, self.rnn, self.rnn.T
        self._here("obs", flat(me.obs))  # the same rows as obs, which add() was given
        for k, v in dict(priv=priv, act=act, logp=logp, now=now, adv=adv, ret=ret, temp=temp, old=old, free=free, g_logp=g_logp, g_walk=g_walk).items():
            if v is not None:
                self._put(k, flat(v))
        r.obs = self.fix["obs"].reshape(obs.shape)
        r.full = dict(me.full, x=self._here("x", me.full["x"]), state=self._put("state", me.full["state"]))
        r.truth = None
        if me.truth is not None:
            r.old_obs, r.old_x = self._here("old_obs", me.old_obs), self._here("old_x", me.old_x)
            r.truth = [self._put(f"truth{i}", a) for i, a in enumerate(me.truth)]

    def _run(self, kind: str, fn, given: dict[str, torch.Tensor]) -> torch.Tensor:
        key = (kind,) + tuple((k, tuple(v.shape)) for k, v in given.items())
        if key not in self.done:
            if len(self.done) <= MOST:
                self.done[key] = None  # the recording has to come second: the first time libraries and Adam still set themselves up
            return fn(**given)
        if self.done[key] is None:
            fixed = {k: v.clone() for k, v in given.items()}
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):  # records, does not run
                out = fn(**fixed)
            for o in (self.ao, self.co, *([self.rnn.head_opt] if self.rnn.coef else [])):
                o.zero_grad(set_to_none=True)  # those live in the recording's memory
            self.done[key] = fixed, g, out
            torch.cuda.empty_cache()  # what the steps before this one needed unrecorded: torch would keep it for nothing, 1 GB (Speed 40)
        fixed, g, out = self.done[key]
        for k, v in given.items():
            fixed[k].copy_(v)
        g.replay()
        go()
        return out.clone()  # the next recording may use the same memory

    def critic(self, rows: torch.Tensor, size: int) -> torch.Tensor:
        """One step on these rows; fewer than `size` are filled up with rows that count nothing."""
        n = rows.numel()
        w = torch.ones(size, device=rows.device)
        if n < size:
            w[n:] = 0.0
            rows = torch.cat([rows, rows.new_zeros(size - n)])
        return self._run("critic", self._critic, dict(rows=rows, w=w / n))

    def _critic(self, rows, w):
        f = self.fix
        val = self.p.get_value(f["obs"][rows], priv=f["priv"][rows])
        loss = 0.5 * ((val - f["ret"][rows]) ** 2 * w).sum()
        self.co.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.p.critic_parameters(), self.norm)
        self.co.step()
        return loss.detach()

    def actor(self, cut: dict[str, torch.Tensor]) -> torch.Tensor:
        """One step on a batch of `Replay.prepare` -> (policy loss, entropy, KL, share clipped, the questions of foresee.py ..., with a pull its KL, with places their entropy)."""
        return self._run("actor", self._actor, cut)

    def _actor(self, **cut):
        from allen_bot.policy import joint_logp_entropy
        f, r = self.fix, self.replay
        T, B = r.obs.shape[:2]
        rows = (torch.arange(T, device=cut["seats"].device)[:, None] * B + cut["seats"][None]).reshape(-1)[cut["picks"]]
        said = logits = r.logits(cut)
        if "temp" in f:
            logits = [lg / f["temp"][rows][:, None] for lg in logits]
        dists = [torch.distributions.Categorical(logits=lg) for lg in logits]
        logp, entropy = joint_logp_entropy(dists, f["act"][rows], f["free"][rows] if "free" in f else None, self.button_ent)
        ratio = (logp - f["logp"][rows]).exp()
        with torch.no_grad():
            moved = logp - f["now"][rows]
            kl = ((moved.exp() - 1.0) - moved).mean()
            clipped = ((ratio - 1.0).abs() > self.clip).float().mean()
        adv = f["adv"][rows]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip)).mean()
        ent = entropy.mean()
        if self.places is not None:  # the moves are paid for the walk too, the place only by kills and deaths; the same lines as in ppo_update
            from allen_bot.goals import spread
            place = dists[1].log_prob(f["act"][rows][:, 1]) - f["g_logp"][rows]
            clip = lambda lr, a: torch.max(-a * lr.exp(), -a * torch.clamp(lr.exp(), 1.0 - self.clip, 1.0 + self.clip))
            g_ent = spread(dists[1].logits, f["obs"][rows]).mean()
            pg = clip(logp - f["logp"][rows] - place, adv + f["g_walk"][rows]).mean() + clip(place, adv).mean()
            ent = dists[0].entropy().mean() + g_ent * self.places
        loss = pg - self.ent * ent
        if self.pull:  # worked out here and not earlier: the gradients add up in the order of ppo_update, else the last bits differ
            from allen_bot.teachers import teach_kl
            away = teach_kl(said, f["old"][rows])
            loss = loss + self.pull * away
        self.ao.zero_grad(set_to_none=True)
        if r.aux is not None:
            self.rnn.head_opt.zero_grad(set_to_none=True)
            loss = loss + r.aux_loss()
        loss.backward()
        nn.utils.clip_grad_norm_(self.p.actor_parameters(), self.norm)
        self.ao.step()
        if r.aux is not None:
            self.rnn.head_opt.step()
        out = torch.stack([pg, ent, kl, clipped]).detach()
        out = out if r.aux is None else torch.cat([out, r.aux.detach()])
        out = torch.cat([out, away.detach()[None]]) if self.pull else out
        out = torch.cat([out, g_ent.detach()[None]]) if self.places is not None else out
        r.aux = None  # it holds on to the backward pass, and a recording may not start while one is alive
        return out
