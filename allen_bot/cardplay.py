"""The nets of a rollout on the graphics card: all workers' matches in one go, once per decision.

Why (2026-12-28, 5800X + RTX 3080): with six workers at once the nets were half of a worker's time (8.5 of 17 ms a decision), and more workers did not help: they share
one chip. The card answers all 384 matches, the opponents' nets included, in under 3 ms, and while the workers play it has nothing else to do.
How: the workers write what the nets have to know into shared memory (`SnapshotPool.ask_card` for the opponents) and say so on their pipe; the trainer answers all of
them with one recorded list of jobs (a CUDA graph). It reads the weights where the learning step changes them, so nothing is handed to the workers any more. Moves are
drawn by the workers with the same dice as before. The card rounds in its own way, so a logit differs in the sixth digit (`test_cardplay.py`).
Not with --overlap (then the card learns while the workers play), --rewind, an oracle actor or a router of its own. ALLEN_CARD_PLAY=0: the workers' own nets."""
from __future__ import annotations

import os

import numpy as np
import torch

ROOM = 16  # opponents' rows come in steps of this


def wanted(device) -> bool:
    return torch.device(device).type == "cuda" and os.environ.get("ALLEN_CARD_PLAY", "1") != "0"


def widths(net) -> list[int]:
    return [h.out_features for h in net.actor_heads]


def buffers(policy, nets: dict, agents: int, seats: int) -> dict:
    """What goes through shared memory, name -> (shape, type). seats: opponents' seats of all matches"""
    m = {"say": ((agents, sum(widths(policy))), np.float32), "net": ((seats,), np.int16), "new": ((seats,), np.bool_)}
    if nets:
        m |= {"x": ((seats, max(n.obs_dim for n in nets.values())), np.float32), "opp": ((seats, max(sum(widths(n)) for n in nets.values())), np.float32)}
    return m


class Card:
    def __init__(self, policy, nets: dict, box: dict[str, np.ndarray]):
        """nets: {place in the pool: net on the card}; box: the arrays of `buffers`"""
        self.p, self.nets, self.box = policy, nets, box
        self.dev = next(iter(policy.actor_parameters())).device
        n, d = box["say"].shape[0], policy.obs_dim
        gpu = lambda *s, **k: torch.zeros(*s, device=self.dev, **k)
        self.x, self.fresh = gpu(n, d), gpu(n, dtype=torch.bool)
        self.state = gpu(2, n, policy.mem_w) if policy.lstm else None
        self.pin = torch.zeros(n, d).pin_memory()
        self.room = {k: ROOM for k in nets}  # rows of each opponent's net in the recording
        seats = len(box["net"])
        self.mem = {k: gpu(2, seats + 1, m.mem_w) for k, m in nets.items() if getattr(m, "lstm", 0)}  # one seat more, for rows nobody asked about
        self.new = gpu(seats + 1, dtype=torch.bool)
        self.seen: torch.Tensor | None = None  # (T, B, inputs) of the last rollout, on the card already
        self.graph = None

    def _say(self) -> torch.Tensor:
        if self.state is None:
            out = [torch.cat(self.p.actor_logits(self.x), -1).reshape(-1)]
        else:
            lg, new = self.p.step(self.x, self.state.masked_fill(self.fresh[None, :, None], 0.0))
            self.state.copy_(new)
            out = [torch.cat(lg, -1).reshape(-1)]
        at = 0
        for k, net in self.nets.items():
            n = self.room[k]
            x, who = self.ox[at:at + n, :net.obs_dim], self.who[at:at + n]
            at += n
            if k in self.mem:
                m = self.mem[k]
                m.masked_fill_(self.new[None, :, None], 0.0)
                lg, new = net.step(x, m[:, who])
                m[:, who] = new
            else:
                lg = net.actor_logits(x)
            out.append(torch.cat(lg, -1).reshape(-1))
        return torch.cat([o.float() for o in out])

    def _record(self) -> None:
        """Again whenever an opponent needs more room. What the net remembers does not notice."""
        n = max(1, sum(self.room.values()))
        d = self.box["x"].shape[1] if self.nets else 1
        self.graph = None
        self.opin, self.whopin = torch.zeros(n, d).pin_memory(), torch.zeros(n, dtype=torch.long).pin_memory()
        self.ox, self.who = torch.zeros(n, d, device=self.dev), torch.zeros(n, dtype=torch.long, device=self.dev)
        kept = [s for s in (self.state, *self.mem.values()) if s is not None]
        was = [s.clone() for s in kept]
        for _ in range(2):
            self._say()  # the first time libraries set themselves up
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.out = self._say()
        for s, w in zip(kept, was):
            s.copy_(w)
        self.graph, self.back = g, torch.zeros(self.out.shape).pin_memory()

    @torch.no_grad()
    def answer(self, obs: np.ndarray, fresh: np.ndarray) -> None:
        """One decision: obs (agents, inputs), fresh (agents,) -> box["say"], box["opp"]"""
        b = self.box
        rows = {k: np.flatnonzero(b["net"] == k) for k in self.nets}
        short = [k for k, r in rows.items() if len(r) > self.room[k]]
        for k in short:
            self.room[k] = -(-(len(rows[k]) * 5 // 4) // ROOM) * ROOM
        if short or self.graph is None:
            self._record()
        self.pin.copy_(torch.from_numpy(obs))
        self.x.copy_(self.pin, non_blocking=True)
        self.fresh.copy_(torch.from_numpy(fresh))
        at, ox = 0, self.opin.numpy()
        self.whopin.fill_(len(b["net"]))
        for k, r in rows.items():
            np.take(b["x"], r, 0, out=ox[at:at + len(r)], mode="clip")
            self.whopin[at:at + len(r)] = torch.from_numpy(r)
            at += self.room[k]
        if at:
            self.ox.copy_(self.opin, non_blocking=True)
        if self.mem:
            self.who.copy_(self.whopin, non_blocking=True)
            self.new[:-1].copy_(torch.from_numpy(b["new"]))
        self.graph.replay()
        self.back.copy_(self.out, non_blocking=True)
        torch.cuda.synchronize()
        out = self.back.numpy()
        i = b["say"].size
        b["say"][:] = out[:i].reshape(b["say"].shape)
        for k, r in rows.items():
            w = sum(widths(self.nets[k]))
            b["opp"][r, :w] = out[i:i + len(r) * w].reshape(-1, w)
            i += self.room[k] * w

    @torch.no_grad()
    def serve(self, conns, roll: dict) -> None:
        """Answers the workers through a whole rollout."""
        T = roll["act"].shape[0]
        if self.seen is None:
            self.seen = torch.zeros(T, *self.x.shape, device=self.dev)
        for t in range(T):
            for c in conns:
                c.recv_bytes()  # its questions are there
            fresh = roll["fresh"][t]
            if t == 0 and self.state is not None:
                roll["state"][:] = self.state.masked_fill(torch.from_numpy(fresh).to(self.dev)[None, :, None], 0.0).cpu().numpy()
            self.answer(roll["obs"][t], fresh)
            for c in conns:
                c.send_bytes(b"!")
            self.seen[t].copy_(self.x)
