"""The nets of a rollout on the graphics card: all workers' matches in one go, once per decision.

Why (2026-12-28, 5800X + RTX 3080): with six workers at once the nets were half of a worker's time (8.5 of 17 ms a decision), and more workers did not help: they share
one chip. The card answers all 384 matches, the opponents' nets included, in under 3 ms, and while the workers play it has nothing else to do.
How: the workers write what the nets have to know into shared memory (`SnapshotPool.ask_card` for the opponents) and say so on their pipe; the trainer answers all of
them with one recorded list of jobs (a CUDA graph). It reads the weights where the learning step changes them, so nothing is handed to the workers any more. Moves are
drawn by the workers with the same dice as before. The card rounds in its own way, so a logit differs in the sixth digit (`test_cardplay.py`).
Opponents' nets of one kind are answered together (`Together`): a league run has two dozen, and one after another they were the longest part of an update.
A decision is two questions (Speed 41). The opponents' inputs are ready first, and their nets are most of the card's work: it starts on them (`Card.begin`) while the workers still prepare our own inputs.
Each half has a line of its own on the card (a CUDA stream): neither waits for the other group's, nor for the critic's learning in between. ALLEN_CARD_EARLY=0: both questions one right after the other.
Not with --overlap (then the card learns while the workers play), --rewind or an oracle actor. ALLEN_CARD_PLAY=0: the workers' own nets."""
from __future__ import annotations

import copy
import os
import sys
from multiprocessing.connection import wait

import numpy as np
import torch
import torch.nn.functional as F

from allen_bot.graphed import go
from allen_bot.menu import MENU_NVEC
from allen_bot.policy import single

OURS = {"say", "spots", "pick"}  # the arrays of `buffers` with a row per agent; the others have one per opponents' seat
ROOM = 4  # opponents' rows come in steps of this. 16 until Speed 18: a league of 78 nets got 1,248 rows for 170 seats that asked
# These say what a net was told, not what it does with it: the workers write its inputs, and its sums are the same with and without the mark (AllenPolicy, ObsV2Encoder.forward)
MARKS = {"true": "true_inputs", "ready": "ready_inputs", "kill": "kill_input", "fight": "fight_inputs", "seat": "seat_input", "clock": "dash_clock", "map": "map_truth", "push": "push_input",
         "shield": "shield_input"}


def wanted(device) -> bool:
    return torch.device(device).type == "cuda" and os.environ.get("ALLEN_CARD_PLAY", "1") != "0"


def plays(args, policy, device) -> bool:
    """Whether a run with these arguments (train_ppo) has the card play for its workers. Known before the pool is made: the workers then keep no weights of the opponents."""
    return wanted(device) and bool(args.rollout_workers) and args.workers > 1 and not (args.overlap or args.rewind or policy.oracle_actor)


def foes_too() -> bool:
    """ALLEN_CARD_FOES=0: the workers play the opponents' nets themselves (fastnet.py), while the card answers for ours."""
    return os.environ.get("ALLEN_CARD_FOES", "1") != "0"


def let_go(net, only: str = "") -> None:
    """An opponent in a worker whose moves come from the card: how it plays (its rules, its widths) stays, its weights go. They were 10 MB a net and worker (the weights, their
    twin in Rust, a critic nobody asks), 2.6 GB for a league of 46. Asked all the same, such a net raises an error.
    only: the weights whose name begins like this; the net still plays."""
    if isinstance(net, torch.nn.Module):
        if not only:
            net.fast, net.gone = None, True
        for k, p in net.named_parameters():
            if k.startswith(only):
                p.data = torch.empty(0)


def light(net) -> None:
    """A net that plays through its twin in Rust: its own weights go, 7 MB each with the critic (Speed 24). Not those that are used beside the twin, and not where torch plays many rows"""
    if isinstance(net, torch.nn.Module) and getattr(net, "fast", None) is not None and net.fast.most >= 1 << 30:
        for k, p in net.named_parameters():
            if not any(x in k for x in ("seer", "style_gate", "throw_toggle")):
                p.data = torch.empty(0)


def trim() -> None:
    """What was let go goes back to the machine, not only to this process (Linux; elsewhere the system does as it likes)."""
    if sys.platform == "linux":
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def widths(net) -> list[int]:
    """How many numbers each output of the net hands out. With --two-step the first layer has more (it says the kind and the way apart, menu.two_step makes the 53 moves of them);
    with --opp-style it holds several heads, and the rules mix them into the 53 moves (stylein.mix_heads)."""
    w = [h.out_features for h in net.actor_heads]
    return [MENU_NVEC[0]] + w[1:] if getattr(net, "two_step", False) or getattr(net, "style", 0) else w


def led(net) -> bool:
    """Speed 37: does the auto router pick places for this net, and can the card do it? ALLEN_CARD_ROUTER=0: the workers do"""
    from allen_bot.autorouter import READS
    return hasattr(getattr(net, "actor_enc", None), "nav_input") and net.obs_dim >= READS and os.environ.get("ALLEN_CARD_ROUTER", "1") != "0"


def buffers(policy, nets: dict, agents: int, seats: int) -> dict:
    """What goes through shared memory, name -> (shape, type). seats: opponents' seats of all matches"""
    m = {"say": ((agents, sum(widths(policy))), np.float32), "net": ((seats,), np.int16), "new": ((seats,), np.bool_)}
    if nets:
        m |= {"x": ((seats, max(n.obs_dim for n in nets.values())), np.float32), "opp": ((seats, max(sum(widths(n)) for n in nets.values())), np.float32)}
    for on, a, b, n in ((led(policy), "spots", "pick", agents), (any(map(led, nets.values())), "foe_spots", "foe_pick", seats)):
        if on:  # what there is to choose from (navigator.Navigator.ask), and what the auto router chose
            from allen_bot.navigator import SPOTS_W
            m |= {a: ((n, SPOTS_W), np.float32), b: ((n,), np.int16)}
    return m


class _Cell(torch.nn.Module):
    """One step of an nn.LSTM with its weights, in plain sums: those can be batched over nets."""

    def __init__(self, lstm):
        super().__init__()
        for k, v in lstm.named_parameters():
            self.register_parameter(k, torch.nn.Parameter(v.detach().clone(), requires_grad=False))

    def forward(self, x, state):
        (h,), (c,) = state
        i, f, g, o = (F.linear(x[0], self.weight_ih_l0, self.bias_ih_l0) + F.linear(h, self.weight_hh_l0, self.bias_hh_l0)).chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h[None], (h[None], c[None])


class _Say(torch.nn.Module):
    """A net as one call: inputs (and memory) -> all its logits side by side (and memory)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, mem=None):
        if mem is None:
            return torch.cat([single(o) for o in self.net.actor_logits(x)], -1)
        lg, new = self.net.step(x, mem)
        return torch.cat([single(o) for o in lg], -1), new


def _kind(net) -> tuple:
    """Nets of one kind do the same sums with other weights."""
    bare = lambda v: {k: x for k, x in v.items() if k not in MARKS} if isinstance(v, dict) else v
    plain = lambda m: sorted((k, repr(bare(v))) for k, v in vars(m).items()
                             if isinstance(v, (bool, int, float, str, tuple, dict)) and not k.startswith("_") and k not in ("draws", "styled", "where", "gift", "training", *MARKS))
    return (tuple((k, tuple(v.shape), str(v.dtype)) for k, v in net.actor_state_dict().items() if k.split(".")[-1] not in MARKS.values()),
            repr([(n, type(m).__name__, plain(m)) for n, m in net.named_modules() if not n.startswith("critic")]))


class Together:
    """Opponents' nets of one kind, answered in one go: 20 nets take little longer than one (2026-12-29: 24 nets 11.3 -> 2.6 ms on the 3080)."""

    def __init__(self, keys: list[int], nets: list, seats: int, made: dict | None = None, same: bool = False):
        """made: what another group of workers put together already, by its keys: the weights lie on the card once. same: all of them read the same rows (Ears)"""
        self.same = same
        self.keys, self.nets, self.mem_w = keys, nets, nets[0].mem_w if getattr(nets[0], "lstm", 0) else 0
        self.dim, self.w, self.room, self.dev = nets[0].obs_dim, sum(widths(nets[0])), ROOM, next(iter(nets[0].actor_parameters())).device
        self.mem = torch.zeros(2, len(keys), seats + 1, self.mem_w, device=self.dev) if self.mem_w else None  # one seat more, for rows nobody asked about
        self.which = torch.arange(len(keys), device=self.dev)[:, None]
        self.one = None
        made = {} if made is None else made
        if len(keys) > 1:
            if tuple(keys) not in made:
                self._stack()
                made[tuple(keys)] = self.one
            self.one = made[tuple(keys)]

    def _stack(self) -> None:
        from torch.func import functional_call, stack_module_state, vmap
        twins = []
        for n in self.nets:
            critic = {k: n._modules.pop(k) for k in ("critic_enc", "critic_head") if k in n._modules}  # not needed here
            t = copy.deepcopy(n)
            n._modules.update(critic)
            for k in MARKS.values():
                t.actor_enc._buffers.pop(k, None)
            if self.mem_w:
                t.actor_enc.core.lstm = _Cell(t.actor_enc.core.lstm)
            twins.append(_Say(t.eval()))
        def stacked(twins):
            par, buf = stack_module_state(twins)
            par, base = {k: v.detach() for k, v in par.items()}, copy.deepcopy(twins[0])
            call = lambda p, b, *z: functional_call(base, (p, b), z)
            return (lambda x, m: vmap(call, in_dims=(0, 0, None if self.same else 0, 1), out_dims=(0, 1))(par, buf, x, m)) if self.mem_w else (lambda x: vmap(call)(par, buf, x))
        g = torch.Generator(self.dev).manual_seed(0)  # dice of its own: the run's are not touched
        x = torch.rand(*([] if self.same else [len(self.keys)]), 8, self.dim, device=self.dev, generator=g)
        z = (x, torch.randn(2, len(self.keys), 8, self.mem_w, device=self.dev, generator=g) * .1) if self.mem_w else (x,)
        both = lambda a: a if self.mem_w else (a,)
        gap = lambda got, want: max(float(torch.nan_to_num((a - b).abs() / (1 + b.abs()), nan=9e9).max()) for a, b in zip(both(got), both(want)))
        try:
            with torch.no_grad():
                one = stacked(twins)
                off = gap(one(*z), self._each(*z))
                # Single precision rounds: a league of 20 was off by 1.1e-3 in one number of one net, the limit was 1e-3, and all 20 went one by one: 6.6 ms instead of 1 (Speed 29).
                # So the sums are compared in double, eight nets at a time, and far more sharply
                sure, double = 0.0, self.dev.type != "mps"  # Apple's card has no double: there the old limit
                for i in range(0, len(twins) if double else 0, 8):
                    some, zz = [t.double() for t in twins[i:i + 8]], [(a[:, i:i + 8] if k else a if self.same else a[i:i + 8]).double() for k, a in enumerate(z)]
                    want = [t(*((zz[0] if self.same else zz[0][j], zz[1][:, j]) if self.mem_w else (zz[0][j],))) for j, t in enumerate(some)]
                    want = (torch.stack([a for a, _ in want]), torch.stack([b for _, b in want], 1)) if self.mem_w else torch.stack(want)
                    sure = max(sure, gap(stacked(some)(*zz), want))
            if off <= (2e-2 if double else 1e-3) and sure <= 1e-6:
                self.one = one
            else:
                print(f"cardplay: {len(self.keys)} nets one by one: together they are off by {off:.1e}, in double precision by {sure:.1e}", flush=True)
        except Exception as e:  # something in the net does not go through vmap
            print(f"cardplay: {len(self.keys)} nets one by one ({type(e).__name__}: {str(e)[:100]})", flush=True)

    def _each(self, x, mem=None):
        if mem is None:
            return torch.stack([_Say(n)(x[i]) for i, n in enumerate(self.nets)])
        r = [_Say(n)(x if self.same else x[i], mem[:, i]) for i, n in enumerate(self.nets)]
        return torch.stack([a for a, _ in r]), torch.stack([b for _, b in r], 1)

    def hear(self, x: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        """same: x (seats, inputs), new (seats,) where a round begins -> what each net would say (nets, seats, logits)"""
        out, mem = (self.one or self._each)(x[:, :self.dim], self.mem[:, :, :-1].masked_fill(new[None, None, :, None], 0.0))
        self.mem[:, :, :-1] = mem
        return out

    def say(self, x: torch.Tensor, who: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        """x (nets * room, inputs), who: the seat of each row, new: seats where a round began -> logits, row by row"""
        x, who, f = x[:, :self.dim].reshape(len(self.keys), self.room, -1), who.view(len(self.keys), self.room), self.one or self._each
        if self.mem is None:
            return f(x).reshape(-1)
        self.mem.masked_fill_(new[None, None, :, None], 0.0)
        out, self.mem[:, self.which, who] = f(x, self.mem[:, self.which, who])
        return out.reshape(-1)


def tape(say, kept: list) -> tuple:
    """A recording of say() -> (it, what it says). kept: what the nets remember, which does not notice"""
    was = [m.clone() for m in kept]
    for _ in range(2):
        say()  # the first time libraries set themselves up
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = say()
    for m, w in zip(kept, was):
        m.copy_(w)
    torch.cuda.synchronize()  # it is played in another line
    torch.cuda.empty_cache()  # the recording before this one: torch keeps its memory and can use it for nothing (Speed 38)
    return g, out


class Ears:
    """Older nets listen to our rounds while they are played, each with a memory of its own, and say what they would do (unlike.py). Speed 42: they heard the whole rollout
    afterwards, with all workers standing still: a fifth of the training. Our inputs are on the card already, and between two answers it has time."""

    def __init__(self, nets: list, agents: int, dim: int, made: dict):
        self.nets, self.dev, kinds = nets, next(iter(nets[0].actor_parameters())).device, {}
        for k, m in enumerate(nets):
            kinds.setdefault(_kind(m), []).append(k)
        self.sets = [Together(ks, [nets[k] for k in ks], agents, made, same=True) for ks in kinds.values()]
        self.x, self.new = torch.zeros(agents, dim, device=self.dev), torch.zeros(agents, dtype=torch.bool, device=self.dev)
        self.line, self.graph = torch.cuda.Stream(self.dev), None

    def _say(self) -> torch.Tensor:
        out = [None] * len(self.nets)
        for s in self.sets:
            for k, lg in zip(s.keys, s.hear(self.x, self.new)):
                out[k] = lg[:, :MENU_NVEC[0]].float()
        return torch.stack(out)

    def hear(self, x: torch.Tensor, fresh: torch.Tensor, line, to: torch.Tensor) -> None:
        """One decision: x (agents, inputs), fresh (agents,), written in `line` and left alone until the rollout is over -> to (nets, agents, moves). Nobody waits"""
        if self.graph is None:
            self.graph, self.out = tape(self._say, [s.mem for s in self.sets])
        self.line.wait_stream(line)
        with torch.cuda.stream(self.line):
            self.x.copy_(x), self.new.copy_(fresh)
            self.graph.replay()
            to.copy_(self.out)
            go()


class Reads:
    """Lets the card fetch arrays from the memory where the workers wrote them. Otherwise the trainer copies each into memory that the card can reach: 2 x 2 MB per decision, 4.6 ms each on a
    busy PC, for torch shares a copy among two threads and waits for the later one (Speed 12). Where the driver refuses, numpy copies, alone."""

    def __init__(self):
        self.at: list[tuple[int, int]] = []

    def add(self, a: np.ndarray) -> bool:
        if a.nbytes and os.environ.get("ALLEN_CARD_READS", "1") != "0":
            try:
                if int(torch.cuda.cudart().cudaHostRegister(a.ctypes.data, a.nbytes, 0)) == 0:
                    self.at.append((a.ctypes.data, a.nbytes))
            except (AssertionError, AttributeError, RuntimeError):
                pass
        return self.has(a)

    def has(self, a: np.ndarray) -> bool:
        p = a.ctypes.data
        return a.flags.c_contiguous and any(lo <= p and p + a.nbytes <= lo + n for lo, n in self.at)

    def let_go(self) -> None:
        """Before the memory goes back to the system."""
        for p, _ in self.at:
            torch.cuda.cudart().cudaHostUnregister(p)
        self.at = []


class Card:
    reads = Reads()  # none: everything is copied

    def __init__(self, policy, nets: dict, box: dict[str, np.ndarray], made: dict | None = None):
        """nets: {place in the pool: net on the card}; box: the arrays of `buffers`; made: see Together"""
        self.p, self.nets, self.box = policy, nets, box
        self.dev = next(iter(policy.actor_parameters())).device
        n, d = box["say"].shape[0], policy.obs_dim
        gpu = lambda *s, **k: torch.zeros(*s, device=self.dev, **k)
        self.x, self.fresh = gpu(n, d), gpu(n, dtype=torch.bool)
        self.state = gpu(2, n, policy.mem_w) if policy.lstm else None
        self.pin = torch.zeros(n, d).pin_memory()
        self.seats = len(box["net"])
        kinds: dict = {}
        for k, m in nets.items():
            kinds.setdefault(_kind(m) if os.environ.get("ALLEN_CARD_TOGETHER", "1") != "0" else k, []).append(k)
        self.sets = [Together(ks, [nets[k] for k in ks], self.seats, made) for ks in kinds.values()]
        self.new = gpu(self.seats + 1, dtype=torch.bool)
        self.freshpin, self.newpin = (torch.zeros(k, dtype=torch.bool).pin_memory() for k in (n, self.seats))  # from other memory a copy waits for the card: 1.3 ms each
        if nets:
            self.ox, self.opin = gpu(self.seats + 1, box["x"].shape[1]), torch.zeros(self.seats, box["x"].shape[1]).pin_memory()
        self.spots, self.router = {}, None
        for k, x in (("spots", self.x), ("foe_spots", self.ox[:-1] if nets else None)):
            if k in box:
                self.spots[k] = gpu(*box[k].shape), torch.zeros(box[k].shape).pin_memory(), x
        if self.spots:
            from allen_bot.autorouter import CardRouter
            self.router = CardRouter(self.dev)
        self.graph = self.foe_graph = None  # two recordings: our net, and the opponents' nets
        self.begun = None  # the opponents' seats that asked and their rows: the card is at work on them
        lanes = int(os.environ.get("ALLEN_CARD_LANES", 8)) if self.dev.type == "cuda" and len(self.sets) > 1 else 0
        self.lanes = [torch.cuda.Stream(self.dev) for _ in range(min(len(self.sets), lanes))]
        self.mine, self.theirs = torch.cuda.Stream(self.dev, priority=-1), torch.cuda.Stream(self.dev)  # the workers wait for ours: first in line

    def after(self) -> None:
        """What the trainer gave the card so far (learning, new weights) comes before the next answers"""
        for s in (self.mine, self.theirs):
            s.wait_stream(torch.cuda.default_stream(self.dev))

    def _send(self, a: np.ndarray, pin: torch.Tensor, to: torch.Tensor) -> None:
        """a -> to, on the card. `a` has to stay as it is until the card is done."""
        if self.reads.has(a):
            to.copy_(torch.from_numpy(a), non_blocking=True)
        else:
            np.copyto(pin.numpy(), a)
            to.copy_(pin, non_blocking=True)

    @property
    def room(self) -> dict[int, int]:
        """Rows of each opponent's net in the recording."""
        return {k: s.room for s in self.sets for k in s.keys}

    def _pick(self, k: str) -> torch.Tensor:
        """The auto router picks a place for every row that asked, and the way there goes into the inputs before the nets read them (as Navigator.put does in a worker). k: our spots or the opponents'"""
        from allen_bot.autorouter import READS
        from allen_bot.goals import GOAL_W
        from allen_bot.navigator import NAV_AT, NAV_W, lead
        s, _, x = self.spots[k]
        to, nav = self.router.pick(x[:, :READS], s[:, :GOAL_W]), x[:, NAV_AT:NAV_AT + NAV_W]
        nav.copy_(torch.where(s[:, -1:] > 0.5, lead(s, to), nav))
        return to

    def _foes(self) -> torch.Tensor:
        """The opponents' nets, each kind in a lane of its own: they are small, and one after the other leaves most of the card idle (Speed 38)"""
        to = self._pick("foe_spots") if "foe_spots" in self.spots else None
        at, out, main = 0, [], torch.cuda.current_stream(self.dev) if self.lanes else None
        for i, s in enumerate(self.sets):
            n = len(s.keys) * s.room
            who, at = self.who[at:at + n], at + n
            if main is None:
                out.append(s.say(self.ox[who], who, self.new))
                continue
            lane = self.lanes[i % len(self.lanes)]
            lane.wait_stream(main)
            with torch.cuda.stream(lane):
                out.append(s.say(self.ox[who], who, self.new))
        for lane in self.lanes:
            main.wait_stream(lane)
        return torch.cat([o.float() for o in (*out, *([] if to is None else [to]))])

    def _say(self) -> torch.Tensor:
        """Our net"""
        to = self._pick("spots") if "spots" in self.spots else None
        if self.state is None:
            out = [torch.cat(self.p.actor_logits(self.x), -1).reshape(-1)]
        else:
            self.e = self.p.actor_enc(self.x)
            lg, new = self.p.step(self.x, self.state.masked_fill(self.fresh[None, :, None], 0.0), self.e)
            self.state.copy_(new)
            out = [torch.cat(lg, -1).reshape(-1)]
        return torch.cat([o.float() for o in (*out, *([] if to is None else [to]))])

    def _record_foes(self) -> None:
        """Again whenever one of them needs more room"""
        n, at = sum(len(s.keys) * s.room for s in self.sets), 0
        self.first = np.zeros(max(self.nets, default=0) + 1, np.int64)  # a net's first row
        for s in self.sets:
            for k in s.keys:
                self.first[k] = at
                at += s.room
        self.foe_graph = None
        self.whopin, self.who = torch.full((n,), self.seats).pin_memory(), torch.full((n,), self.seats, device=self.dev)
        self.foe_graph, self.foe_out = tape(self._foes, [s.mem for s in self.sets if s.mem is not None])
        self.foe_back = torch.zeros(self.foe_out.shape).pin_memory()

    @torch.no_grad()
    def begin(self) -> None:
        """The opponents' half of a decision: the card starts on it, and nobody waits. The workers leave their half of the box alone until the answer is there"""
        if not self.sets:
            return
        b, short = self.box, False
        seat = np.flatnonzero(b["net"] >= 0)  # the seats that ask, net by net
        net = b["net"][seat].astype(np.int64)
        order = np.argsort(net, kind="stable")
        seat, net = seat[order], net[order]
        rows = np.bincount(net, minlength=max(self.nets, default=0) + 1)
        for s in self.sets:
            most = int(rows[s.keys].max())
            if most > s.room:
                s.room, short = -(-(most * 5 // 4) // ROOM) * ROOM, True
        if short or self.foe_graph is None:
            self._record_foes()
        row = self.first[net] + np.arange(len(net)) - (np.cumsum(rows) - rows)[net]
        who = self.whopin.numpy()
        who[:] = self.seats
        who[row] = seat
        self.newpin.numpy()[:] = b["new"]
        with torch.cuda.stream(self.theirs):
            self.who.copy_(self.whopin, non_blocking=True)
            self._send(b["x"], self.opin, self.ox[:-1])
            self.new[:-1].copy_(self.newpin, non_blocking=True)
            if "foe_spots" in self.spots:
                self._send(b["foe_spots"], self.spots["foe_spots"][1], self.spots["foe_spots"][0])
            self.foe_graph.replay()
            self.foe_back.copy_(self.foe_out, non_blocking=True)
            self.begun = seat, row, self.theirs.record_event()
            go()

    def _foes_said(self) -> None:
        """Waits for what begin() started -> box["opp"]"""
        (seat, row, there), self.begun = self.begun, None
        there.synchronize()
        b, out, i, at = self.box, self.foe_back.numpy(), 0, 0
        for s in self.sets:
            n = len(s.keys) * s.room
            mine = (row >= at) & (row < at + n)
            b["opp"][seat[mine], :s.w] = out[i:i + n * s.w].reshape(n, s.w)[row[mine] - at]
            at, i = at + n, i + n * s.w
        if "foe_spots" in self.spots:
            b["foe_pick"][:] = out[i:i + len(b["foe_pick"])]

    @torch.no_grad()
    def answer(self, obs: np.ndarray, fresh: np.ndarray, ready=None) -> None:
        """One decision: obs (agents, inputs), fresh (agents,) -> box["say"], box["opp"]. ready: called when box["opp"] is there, which is sooner"""
        b = self.box
        if self.begun is None:
            self.begin()
        if self.graph is None:
            self.graph, self.out = tape(self._say, [] if self.state is None else [self.state])
            self.back = torch.zeros(self.out.shape).pin_memory()
        self.freshpin.numpy()[:] = fresh
        with torch.cuda.stream(self.mine):
            self._send(obs, self.pin, self.x)
            self.fresh.copy_(self.freshpin, non_blocking=True)
            if "spots" in self.spots:
                self._send(b["spots"], self.spots["spots"][1], self.spots["spots"][0])
            self.graph.replay()
            self.back.copy_(self.out, non_blocking=True)
        there = self.mine.record_event()
        if self.begun is not None:
            self._foes_said()
        if ready is not None:
            ready()
        there.synchronize()
        out, i = self.back.numpy(), b["say"].size
        b["say"][:] = out[:i].reshape(b["say"].shape)
        if "spots" in self.spots:
            b["pick"][:] = out[i:i + len(b["pick"])]


class Cards:
    """The workers in groups that take turns: while the card answers one, the others play. Every group has its own `Card`: its matches, its recording, its memory."""

    def __init__(self, policy, nets: dict, box: dict[str, np.ndarray], groups: list[tuple[range, slice, slice]]):
        """groups: (its workers, their agents, their opponents' seats). The weights of `nets` are let go as far as nobody asks for them any more"""
        self.p, made = policy, {}
        self.parts = [(Card(policy, nets, {k: v[agents if k in OURS else seats] for k, v in box.items()}, made), list(workers), agents) for workers, agents, seats in groups]
        self.reads = Reads()
        for card, _, _ in self.parts:
            card.reads = self.reads
        for s in self.parts[0][0].sets:  # the critics, and every net that now answers together with others: 500 MB of the card for 25 wide ones (Speed 40)
            for net in s.nets:
                let_go(net) if s.one is not None else let_go(net, "critic")
        for k in ("x", "spots", "foe_spots"):
            if k in box:
                self.reads.add(box[k])
        self.seen: torch.Tensor | None = None  # (T, B, inputs) of the last rollout, on the card already
        self.enc = self.said = None  # (T, B, ...) what the trunk and what the whole net made of it: PPO needs both again
        self.meanwhile = None  # called whenever no group waits for an answer: work for the card that can wait (graphed.Later)
        self.ears, self.heard = [], None  # older nets that listen, and what they would have said in the last rollout (nets, T, B, moves)

    def listen(self, nets: list) -> None:
        """From the next rollout on these nets hear all that ours sees. They have to read the same inputs; they keep no weights of their own."""
        made = {}
        self.ears = [Ears(nets, len(c.x), c.x.shape[1], made) for c, _, _ in self.parts]
        for s in self.ears[0].sets:
            for net in s.nets:
                let_go(net) if s.one is not None else let_go(net, "critic")

    def let_go(self) -> None:
        self.reads.let_go()

    @torch.no_grad()
    def played(self) -> list[torch.Tensor]:
        """What the main net said to every row of the last rollout, for PPO. Where a router of its own picked the place, the main net says the same to all places (policy.rules)"""
        out = list(self.said.reshape(-1, self.said.shape[-1]).split(widths(self.p), -1))
        if self.p.router:
            from allen_bot.goals import block
            out[1] = block(torch.zeros_like(out[1]), self.seen.reshape(len(out[1]), -1), torch)
        return out

    @torch.no_grad()
    def serve(self, conns, roll: dict) -> None:
        """Answers the workers through a whole rollout."""
        T, B = roll["act"].shape[:2]
        one = self.parts[0][0]
        if self.seen is None:
            empty = lambda w: torch.zeros(T, B, w, device=one.dev)
            self.seen = empty(one.x.shape[1])
            if one.state is not None:
                self.enc, self.said = empty(self.p.hidden_size), empty(one.box["say"].shape[1])
            if self.ears:
                self.heard, self.new = torch.zeros(len(self.ears[0].nets), T, B, MENU_NVEC[0], device=one.dev), torch.zeros(T, B, dtype=torch.bool, device=one.dev)
        at, whose, two = [0] * len(self.parts), {}, bool(one.sets)  # two: the opponents' question comes by itself, before ours
        missing = [{b"f": set(w) if two else set(), b"?": set(w)} for _, w, _ in self.parts]
        for g, (_, workers, _) in enumerate(self.parts):
            whose.update({conns[w]: (g, w) for w in workers})
        for card, _, _ in self.parts:
            card.after()
        room = True  # for one piece of other work after every answer: more would queue up before the next one
        while whose:
            ready = wait(list(whose), 0 if self.meanwhile and room else None)
            if not ready:
                room = False
                if not self.meanwhile():
                    self.meanwhile = None
                continue
            for c in ready:
                g, w = whose[c]
                missing[g][c.recv_bytes()].discard(w)  # its question is there: what its opponents see (f), what we see (?)
            for g, (card, workers, mine) in enumerate(self.parts):
                if at[g] == T:
                    continue
                if two and card.begun is None and not missing[g][b"f"]:
                    card.begin()
                if missing[g][b"?"]:
                    continue
                t, fresh = at[g], roll["fresh"][at[g], mine]
                if t == 0 and card.state is not None:
                    roll["state"][:, mine] = card.state.masked_fill(torch.from_numpy(fresh).to(card.dev)[None, :, None], 0.0).cpu().numpy()
                card.answer(roll["obs"][t, mine], fresh, (lambda: [conns[w].send_bytes(b"f") for w in workers]) if two else None)
                room = True
                at[g], missing[g] = t + 1, {b"f": set(workers) if two else set(), b"?": set(workers)}
                for w in workers:
                    if t + 1 == T:
                        del whose[conns[w]]  # what it says next is the end of its rollout
                    conns[w].send_bytes(b"!")
                with torch.cuda.stream(card.mine):
                    self.seen[t, mine] = card.x
                    if self.enc is not None:
                        self.enc[t, mine] = card.e
                        self.said[t, mine] = card.out[:card.box["say"].size].view(card.box["say"].shape)
                    if self.ears:
                        self.new[t, mine] = card.fresh
                if self.ears:
                    self.ears[g].hear(self.seen[t, mine], self.new[t, mine], card.mine, self.heard[:, t, mine])
        for line in (*(c.mine for c, _, _ in self.parts), *(e.line for e in self.ears)):  # the trainer learns from those
            torch.cuda.default_stream(one.dev).wait_stream(line)
