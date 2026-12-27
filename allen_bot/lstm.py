"""D158: an LSTM in the actor (--lstm W).

Where it sits: trunk output x -> LSTM -> a linear layer that starts at zero -> added to x -> the action heads. So an untrained LSTM
changes nothing, and the net can always act on what it sees now. The critic stays as it was: it already sees the hidden state of the sim.

Training. Workers carry each seat's state over the whole round and start it at zero when a round starts. A rollout is only 16 decisions
(half a second), so learning through that window alone could not teach anything that takes longer. The update therefore replays the last
`context` decisions of the same round first: their trunk outputs are the ones saved when they were played, the gradient runs back through
the LSTM over all of them. The log-probs PPO compares with are the ones of the state the worker really had.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from allen_bot import foresee as Q

HOLD = 256  # decisions, 8.5 seconds


class Core(nn.Module):
    def __init__(self, hidden: int, w: int):
        super().__init__()
        self.w = w
        self.lstm, self.out = nn.LSTM(hidden, w), nn.Linear(w, hidden)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        nn.init.xavier_uniform_(self.lstm.weight_ih_l0)
        for b in (self.lstm.bias_ih_l0, self.lstm.bias_hh_l0):
            nn.init.zeros_(b)
        with torch.no_grad():  # Tallec & Ollivier 2018: cells that start out holding their memory for 1 to HOLD decisions. The usual
            f = torch.log(torch.rand(w) * (HOLD - 2) + 1)  # forget bias of 1 keeps 73% a decision, nothing after a third of a second,
            self.lstm.bias_ih_l0[w:2 * w], self.lstm.bias_ih_l0[:w] = f, -f  # and then no gradient ever finds what was worth keeping
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, state: torch.Tensor):
        """x (L, n, hidden), state (2, n, w) -> same shapes; state is (h, c)."""
        y, (h, c) = self.lstm(x, (state[:1].contiguous(), state[1:].contiguous()))
        return x + self.out(y), torch.cat([h, c])


class Runner:
    """Plays a net one decision at a time and keeps its memory. Nets without an LSTM go through unchanged."""

    def __init__(self, policy, n: int):
        self.p = policy
        self.state = torch.zeros(2, n, policy.lstm) if policy.lstm else None

    def logits(self, obs: torch.Tensor, priv: torch.Tensor | None = None, peek: bool = False) -> list[torch.Tensor]:
        """peek: answer without moving the memory on."""
        if self.state is None:
            return self.p.actor_logits(obs, priv)
        x, s = self.p.actor_enc.core(self.p.actor_enc(obs)[None], self.state)
        if not peek:
            self.state = s
        return self.p.heads(x[0], obs)

    def reset(self, ended) -> None:
        if self.state is not None:
            self.state[:, torch.as_tensor(np.asarray(ended), dtype=torch.bool)] = 0.0


class Replay:
    """The parent's side: the last rounds' trunk outputs per seat, and the sequences one PPO update learns from."""

    def __init__(self, policy, T: int, context: int, foresee: float = 0.0, more: bool = False):
        if context % T:
            raise ValueError(f"--lstm-context {context} must be a multiple of --num-steps {T}")
        self.p, self.T, self.keep = policy, T, context // T
        self.past: list[tuple] = []  # (trunk outputs, fresh, state at its start) of earlier rollouts, oldest first
        self.obs = self.old_obs = self.facts = self.truth = self.aux = None
        self.coef = foresee  # D159: weight of guessing what happens next (foresee.py)
        if foresee:
            if context < T:
                raise ValueError("--foresee asks about the rollout before this one: --lstm-context must hold it")
            dev = next(policy.actor_enc.parameters()).device
            self.head = nn.Linear(policy.actor_enc.core.out.out_features, Q.N_YES + Q.N_XY + (Q.N_MORE if more else 0)).to(dev)  # not part of the policy: never saved with it
            self.more = more  # D161: the facts come from more_facts
            self.head_opt = torch.optim.Adam(self.head.parameters(), 1e-3)

    @torch.no_grad()
    def add(self, obs: torch.Tensor, fresh: np.ndarray, state: torch.Tensor, facts: np.ndarray | None = None) -> None:
        """A finished rollout. obs (T, B, D), fresh (T, B): this row is the first of a round, state (2, B, w) at row 0; facts: foresee.py."""
        T, B = fresh.shape
        f = obs.reshape(T * B, -1)
        x = torch.cat([self.p.actor_enc(f[i:i + 16384]) for i in range(0, T * B, 16384)]).reshape(T, B, -1)
        self.past.append((x, fresh.copy(), state.clone()))
        self.past = self.past[-(self.keep + 1):]
        self.truth = None
        if self.coef:  # the answers for the rollout before this one are known now
            if self.facts is not None:
                both = np.concatenate([self.facts, facts[:Q.H]])
                self.truth = [torch.as_tensor(a.astype(np.float32), device=obs.device) for a in Q.answers(both) + (Q.more_answers(both) if self.more else ())]
                self.old_obs = self.obs
            self.facts = facts.copy()
            obs = obs.clone()  # the caller reuses its buffer
        self.obs = obs
        self.new = self._plan([self.past[-1]], T)
        self.full = self._plan(self.past, T if self.truth is None else 2 * T)

    @torch.no_grad()
    def behaviour(self) -> list[torch.Tensor]:
        """Logits of every row (T*B, n) as the worker had them."""
        T, B = self.past[-1][1].shape
        x = self._run(self.new, np.arange(B), self.past[-1][0])
        return self.p.heads(x.reshape(T * B, -1), self.obs.reshape(T * B, -1))

    def _plan(self, rolls: list[tuple], rows: int) -> dict:
        """Cut the last `rows` rows into sequences that never cross the start of a round. A seat's first one begins at the start of its
        round, or as far back as `rolls` go, with the state it had there; the others begin inside those rows, at zero."""
        fresh = np.concatenate([r[1] for r in rolls])
        R, B = fresh.shape
        W = R - rows
        row = np.arange(R)[:, None]
        begin = np.maximum.accumulate(np.where(fresh, row, -1), 0)[W:]  # (rows, B): where the round of each row began, -1 = before all this
        return dict(x=torch.cat([r[0] for r in rolls])[:W] if W else None, state=rolls[0][2], begin=begin, W=W, R=R)

    def _run(self, plan: dict, seats: np.ndarray, now: torch.Tensor) -> torch.Tensor:
        """now (rows, len(seats), h): trunk outputs of the rows the plan is for, with gradient in training -> after the LSTM, same shape."""
        T, n, dev = len(now), len(seats), now.device
        bg = plan["begin"][:, seats]
        x = now if plan["x"] is None else torch.cat([plan["x"][:, torch.as_tensor(seats, device=dev)], now])
        ids: dict[tuple[int, int], int] = {}
        seq = np.zeros((T, n), np.int64)
        for i in range(n):
            for b in np.unique(bg[:, i]):
                seq[bg[:, i] == b, i] = ids.setdefault((i, int(b)), len(ids))
        who, b0 = np.array([k[0] for k in ids]), np.array([k[1] for k in ids])
        m = -(-len(ids) // 16) * 16  # few different sizes: a new one costs the Mac's GPU a compile
        who, b0 = np.pad(who, (0, m - len(who))), np.pad(b0, (0, m - len(b0)))
        start = np.maximum(b0, 0)
        L = plan["R"]
        at = np.minimum(start[None] + np.arange(L)[:, None], L - 1)
        t = lambda a: torch.as_tensor(a, device=dev)
        s0 = plan["state"][:, t(seats[who])] * t((b0 < 0).astype(np.float32))[None, :, None]
        y, _ = self.p.actor_enc.core(x[t(at), t(who)[None].expand(L, m)], s0)
        pos = plan["W"] + np.arange(T)[:, None] - start[seq]
        return y[t(pos), t(seq)]

    def aux_loss(self) -> torch.Tensor:
        """Every question counts the same: its loss next to that of the best constant answer."""
        return self.coef * self.aux.mean()

    def batches(self, active: np.ndarray, rows: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Seats in random order, `rows` rows at a time, and which rows count: (seats, picks into T*len(seats)). Dead rows are left out;
        drawn again from the live ones so that every batch has the same size (new sizes are slow on the Mac's GPU)."""
        T, B = active.shape
        k = max(1, min(B, rows // T))
        order, out = np.random.permutation(B), []
        for i in range(0, B, k):
            s = order[i:i + k]
            live = np.nonzero(active[:, s].reshape(-1))[0]
            if len(live) >= 2:
                out.append((s, np.concatenate([live, np.random.choice(live, T * len(s) - len(live))])))
        return out

    def logits(self, seats: np.ndarray, picks: np.ndarray) -> list[torch.Tensor]:
        """Logits of those rows with the net as it is now, gradient on."""
        T, n = self.T, len(seats)
        who = torch.as_tensor(seats, device=self.obs.device)
        o = self.obs[:, who].reshape(T * n, -1)
        if self.truth is None:
            self.aux = None
            x = self._run(self.full, seats, self.p.actor_enc(o).reshape(T, n, -1)).reshape(T * n, -1)
        else:  # half of the rollout before goes through the encoder again and answers the questions
            half = torch.as_tensor(np.random.permutation(T * n)[:T * n // 2], device=o.device)
            e = self.p.actor_enc(torch.cat([o, self.old_obs[:, who].reshape(T * n, -1)[half]]))
            old = self.past[-2][0][:, who].reshape(T * n, -1).index_put((half,), e[T * n:])
            y = self._run(self.full, seats, torch.cat([old, e[:T * n]]).reshape(2 * T, n, -1)).reshape(2 * T * n, -1)
            self.aux = Q.loss(self.head(y[half]), *[a[:, who].reshape(T * n, -1)[half] for a in self.truth])
            x = y[T * n:]
        i = torch.as_tensor(picks, device=o.device)
        return self.p.heads(x[i], o[i])
