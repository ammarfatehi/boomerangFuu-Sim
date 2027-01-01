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

from allen_bot import foresee as Q, metal_lstm

HOLD = 256  # decisions, 8.5 seconds


class Core(nn.Module):
    def __init__(self, hidden: int, w: int):
        super().__init__()
        self.w = w
        self.lstm, self.out = nn.LSTM(hidden, w), nn.Linear(w, hidden)
        from allen_bot.policy import orthogonal
        orthogonal(self.lstm.weight_hh_l0)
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

    def __init__(self, policy, n: int, holds: bool = False):
        """holds: the caller holds a walk as the net was trained to (movehold.MoveHold)."""
        if getattr(policy, "hold", 1) > 1 and not holds:
            raise NotImplementedError("this net was trained with --move-hold, and what plays it here would not hold its walks")
        self.p = policy
        self.state = torch.zeros(2, n, policy.mem_w) if policy.lstm else None

    def logits(self, obs: torch.Tensor, priv: torch.Tensor | None = None, peek: bool = False) -> list[torch.Tensor]:
        """peek: answer without moving the memory on."""
        if self.state is None:
            return self.p.actor_logits(obs, priv)
        out, s = self.p.step(obs, self.state)
        if not peek:
            self.state = s
        return out

    def reset(self, ended) -> None:
        if self.state is not None:
            self.state[:, torch.as_tensor(np.asarray(ended), dtype=torch.bool)] = 0.0


def _push(all_: torch.Tensor | None, new: torch.Tensor, n: int, had: int) -> tuple:
    """new (T, ...) goes behind the `had` rollouts in all_, which has room for n of them and never moves; when it is full, the oldest goes -> all_, the one before new, new itself.
    (Every rollout lay on the card three times before Speed 40.)"""
    T = len(new)
    if all_ is None:
        all_ = new.new_empty(n * T, *new.shape[1:])
    at = [all_[k * T:(k + 1) * T] for k in range(n)]
    if had == n:
        for a, b in zip(at, at[1:]):
            a.copy_(b)
    k = min(had, n - 1)
    at[k].copy_(new)
    return all_, at[k - 1] if k else None, at[k]


class Replay:
    """The parent's side: the last rounds' trunk outputs per seat, and the sequences one PPO update learns from."""

    def __init__(self, policy, T: int, context: int, foresee: float = 0.0, more: bool = False):
        if context % T:
            raise ValueError(f"--lstm-context {context} must be a multiple of --num-steps {T}")
        self.p, self.T, self.keep = policy, T, context // T
        self.player = policy  # the net that played what `add` is given: with --overlap a copy, one update older than the one that learns
        self.past: list[tuple] = []  # (fresh, state at its start) of the last rollouts, oldest first
        self.x = self.last_x = self.old_x = None  # their trunk outputs, one after the other in one piece that stays where it is; the last one's and the one's before
        self.look = self.obs = self.old_obs = self.facts = self.truth = self.aux = None  # look: what the last one saw, with --foresee the last two
        dev = next(policy.actor_enc.parameters()).device
        self.packed = metal_lstm.available(dev, policy.actor_enc.core.w)  # the LSTM in programs of our own, over the rows that count
        self.sizes = (32, 2) if dev.type == "cuda" and self.packed else (16, 1)  # sequences in whole 32s, rows in whole 2,048s: every other size is a recording of its own there (graphed.py)
        self.coef = foresee  # D159: weight of guessing what happens next (foresee.py)
        if foresee:
            if context < T:
                raise ValueError("--foresee asks about the rollout before this one: --lstm-context must hold it")
            dev = next(policy.actor_enc.parameters()).device
            self.head = nn.Linear(policy.actor_enc.core.out.out_features, Q.N_YES + Q.N_XY + (Q.N_MORE if more else 0)).to(dev)  # not part of the policy: never saved with it
            self.more = more  # D161: the facts come from more_facts
            from allen_bot.graphed import fused
            self.head_opt = torch.optim.Adam(self.head.parameters(), 1e-3, **fused(self.head.parameters()))

    @torch.no_grad()
    def add(self, obs: torch.Tensor, fresh: np.ndarray, state: torch.Tensor, facts: np.ndarray | None = None, x: torch.Tensor | None = None) -> None:
        """A finished rollout. obs (T, B, D), fresh (T, B): this row is the first of a round, state (2, B, w) at row 0; facts: foresee.py.
        x (T, B, hidden): the trunk outputs, where the net that played still has them (cardplay.py)."""
        T, B = fresh.shape
        f = obs.reshape(T * B, -1)
        x = x if x is not None else torch.cat([self.player.actor_enc(f[i:i + 16384]) for i in range(0, T * B, 16384)]).reshape(T, B, -1)
        had = len(self.past)
        self.x, self.old_x, self.last_x = _push(self.x, x, self.keep + 1, had)
        self.past = [*self.past, (fresh.copy(), state.clone())][-(self.keep + 1):]
        self.truth = None
        if self.coef:  # the answers for the rollout before this one are known now
            if self.facts is not None:
                both = np.concatenate([self.facts, facts[:Q.H]])
                self.truth = [torch.as_tensor(a.astype(np.float32), device=obs.device) for a in Q.answers(both) + (Q.more_answers(both) if self.more else ())]
            self.facts = facts.copy()
        n = 2 if self.coef else 1
        self.look, self.old_obs, self.obs = _push(self.look, obs, n, min(n, had))  # a copy: the caller reuses its buffer, or has another one each time
        self.new = self._plan([self.past[-1]], T)
        self.full = self._plan(self.past, T if self.truth is None else 2 * T)

    @torch.no_grad()
    def behaviour(self) -> list[torch.Tensor]:
        """Logits of every row (T*B, n) as the worker had them."""
        return self._whole(self.player, self.last_x)

    @torch.no_grad()
    def today(self) -> list[torch.Tensor]:
        """--overlap: what the net that learns says to the same rows, before this update."""
        T, B = self.past[-1][0].shape
        f = self.obs.reshape(T * B, -1)
        return self._whole(self.p, torch.cat([self.p.actor_enc(f[i:i + 16384]) for i in range(0, T * B, 16384)]).reshape(T, B, -1))

    def _whole(self, net, x: torch.Tensor) -> list[torch.Tensor]:
        T, B = self.past[-1][0].shape
        x = self._run(self.new, self._sent([self._cut(self.new, np.arange(B), self.packed, self.sizes)])[0], x, net)
        return net.heads(x.reshape(T * B, -1), self.obs.reshape(T * B, -1))

    def _plan(self, rolls: list[tuple], rows: int) -> dict:
        """Cut the last `rows` rows into sequences that never cross the start of a round. A seat's first one begins at the start of its
        round, or as far back as `rolls` go, with the state it had there; the others begin inside those rows, at zero."""
        fresh = np.concatenate([r[0] for r in rolls])
        R, B = fresh.shape
        W = R - rows
        row = np.arange(R)[:, None]
        begin = np.maximum.accumulate(np.where(fresh, row, -1), 0)[W:]  # (rows, B): where the round of each row began, -1 = before all this
        return dict(x=self.x[:W] if W else None, state=rolls[0][1], begin=begin, W=W, R=R)

    @staticmethod
    def _cut(plan: dict, seats: np.ndarray, packed: bool = False, sizes: tuple[int, int] = (16, 1)) -> dict[str, np.ndarray]:
        """Which rows of these seats go into which sequence of the LSTM (all whole numbers). packed: for metal_lstm.run. sizes: how evenly the sequences and, in 1,024s, the rows are made up."""
        bg = plan["begin"][:, seats]
        T, n = bg.shape
        first = np.ones((T, n), bool)  # where a round begins, seat by seat and down the rows: one sequence each
        first[1:] = bg[1:] != bg[:-1]
        seq = (np.cumsum(first.T.reshape(-1)) - 1).reshape(n, T).T
        who = np.nonzero(first.T)[0]
        b0 = bg.T[first.T]
        m = -(-len(who) // sizes[0]) * sizes[0]  # few different sizes: a new one costs the Mac's GPU a compile
        who, b0 = np.pad(who, (0, m - len(who))), np.pad(b0, (0, m - len(b0)))
        start, L = np.maximum(b0, 0), plan["R"]
        cut = dict(seats=seats, who=who, seat=seats[who], early=b0 < 0, seq=seq, pos=plan["W"] + np.arange(T)[:, None] - start[seq])
        if not packed:
            return cut | dict(at=np.minimum(start[None] + np.arange(L)[:, None], L - 1))
        need = np.zeros(len(who), np.int64)  # time steps up to the last row anybody asks for
        np.maximum.at(need, seq.reshape(-1), cut["pos"].reshape(-1) + 1)
        lay = metal_lstm.layout(need, 1024 * (sizes[1] if n > 32 else 1))
        o = lay["order"]
        row, w = start[lay["who"]] + lay["step"], who[lay["who"]]
        rows = np.minimum(row, plan["W"] - 1) * plan["begin"].shape[1] + seats[w] if plan["W"] else row * n + w  # of plan["x"], where there is one; `_run` lays the rows of now over it
        return dict(seats=seats, seat=cut["seat"][o], early=cut["early"][o], rows=rows, runs=lay["seq"], prev=metal_lstm.before(lay),
                    out=lay["first"][seq] + cut["pos"])

    def _sent(self, parts: list[dict[str, np.ndarray]]) -> list[dict[str, torch.Tensor]]:
        """Whole numbers to the GPU, all in one go: every transfer waits until the GPU has done all it was given before (on the Mac over half of an update)."""
        flat = [(p, k, np.asarray(a)) for p, d in enumerate(parts) for k, a in d.items()]
        whole = torch.as_tensor(np.concatenate([a.astype(np.int64).reshape(-1) for _, _, a in flat]), device=next(self.p.actor_enc.parameters()).device)
        out: list[dict[str, torch.Tensor]] = [{} for _ in parts]
        for (p, k, a), t in zip(flat, whole.split([a.size for _, _, a in flat])):
            out[p][k] = t.reshape(a.shape)
        return out

    def _run(self, plan: dict, cut: dict[str, torch.Tensor], now: torch.Tensor, net=None) -> torch.Tensor:
        """now (rows, seats of the cut, h): trunk outputs of the rows the plan is for, with gradient in training -> after the LSTM, same shape."""
        s0 = plan["state"][:, cut["seat"]] * cut["early"].to(torch.float32)[None, :, None]
        if "rows" in cut:
            core = (net or self.p).actor_enc.core
            with torch.no_grad():
                x = (now if plan["x"] is None else plan["x"]).reshape(-1, now.shape[-1])[cut["rows"]]
                if plan["x"] is not None:
                    x[cut["out"].reshape(-1)] = now.reshape(-1, now.shape[-1])
            h = metal_lstm.run(core.lstm, x, s0[0], s0[1], cut["runs"], cut["prev"], now, cut["out"], plan["R"])
            return now + core.out(h[cut["out"]])
        x = now if plan["x"] is None else torch.cat([plan["x"][:, cut["seats"]], now])
        y, _ = (net or self.p).actor_enc.core(x[cut["at"], cut["who"][None].expand(cut["at"].shape)], s0)
        return y[cut["pos"], cut["seq"]]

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

    def prepare(self, batches: list[tuple[np.ndarray, np.ndarray]]) -> list[dict[str, torch.Tensor]]:
        """What `logits` needs for these batches, drawn and sent before the first one."""
        return self._sent([dict(self._cut(self.full, s, self.packed, self.sizes), picks=picks, **({} if self.truth is None else {"half": np.random.permutation(self.T * len(s))[:self.T * len(s) // 2]}))
                           for s, picks in batches])

    def logits(self, cut, picks: np.ndarray | None = None) -> list[torch.Tensor]:
        """Logits of a batch's rows with the net as it is now, gradient on. cut: one of `prepare`; or the seats of a batch and its picks."""
        if picks is not None:
            cut = self.prepare([(cut, picks)])[0]
        who, i = cut["seats"], cut["picks"]
        T, n = self.T, len(who)
        o = self.obs[:, who].reshape(T * n, -1)
        if self.truth is None:
            self.aux = None
            x = self._run(self.full, cut, self.p.actor_enc(o).reshape(T, n, -1)).reshape(T * n, -1)
        else:  # half of the rollout before goes through the encoder again and answers the questions
            half = cut["half"]
            e = self.p.actor_enc(torch.cat([o, self.old_obs[:, who].reshape(T * n, -1)[half]]))
            old = self.old_x[:, who].reshape(T * n, -1).index_put((half,), e[T * n:])
            y = self._run(self.full, cut, torch.cat([old, e[:T * n]]).reshape(2 * T, n, -1)).reshape(2 * T * n, -1)
            self.aux = Q.loss(self.head(y[half]), *[a[:, who].reshape(T * n, -1)[half] for a in self.truth])
            x = y[T * n:]
        return self.p.heads(x[i], o[i])
