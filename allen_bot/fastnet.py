"""The actor net in Rust (`sim_core/src/allen_net.rs`) for the CPU side of training: rollout workers and the nets they play against. torch needs as long to start
the layers of a net as to work out 30 rows, and an opponent gets about 4. Same answers as torch to rounding (1e-5 in a logit, `test_fastnet.py`), not the same bits:
the parent works out the log-probs of what was played on its GPU anyway, which rounds in its own way too. ALLEN_FAST_NET=0: torch. A net with a part that is not
ported stays on torch. An auto router of its own (router.py) is a second one of these beside the first (Speed 13)."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn as nn

MOST = 8 if sys.platform == "darwin" else 1 << 30  # rows: above this torch is faster on a Mac whose simulator cannot use Apple's matrix unit yet (`AllenNet.blas`)
BLAS = int(os.environ.get("ALLEN_NET_BLAS", "8"))  # Mac: rows from which on the dense layers use it; 0: never


def router_too() -> None:
    """In a rollout worker on a Mac: Apple's matrix unit for the auto router as well, which is asked for all matches at once. Not in exams: there an answer must not depend on how many ask"""
    from allen_bot.autorouter import the_router
    from allen_bot.rustcore import core
    if BLAS and os.environ.get("ALLEN_ROUTER_BLAS", "1") != "0" and available() and the_router().net is not None and hasattr(core().AllenNet, "blas") and "pictures" in (core().AllenNet.blas.__text_signature__ or ""):
        the_router().net.blas(BLAS, True)


def available() -> bool:
    if os.environ.get("ALLEN_FAST_NET", "1") == "0":
        return False
    try:
        from bfu_sim import _sim_core
    except Exception:
        return False
    return hasattr(_sim_core, "AllenNet")


def _mat(m) -> tuple:
    if type(m) not in (nn.Linear, nn.Conv2d):
        raise NotImplementedError(type(m).__name__)
    return tuple(np.ascontiguousarray(p.detach().numpy(), np.float32) for p in (m.weight, m.bias))


def _act(m, kind) -> None:
    if type(m) is not kind or (kind is nn.GELU and m.approximate != "none"):
        raise NotImplementedError(repr(m))


class FastNet:
    """Reads the weights once: build a new one after they change."""

    def __init__(self, p, router: bool = False) -> None:
        """router: the auto router of p instead of p itself"""
        from allen_bot import features as F
        from allen_bot.mapgrid import FAR_N, NEAR_N
        from allen_bot.recall import REC_DISC, REC_ME, REC_OPP
        from bfu_sim._sim_core import AllenNet
        e, core_, heads = (p.actor_enc.router.enc, getattr(p.actor_enc.router, "core", None), [p.actor_enc.router.head]) if router else (p.actor_enc, getattr(p.actor_enc, "core", None), p.actor_heads)
        odd = [k for k, on in dict(oracle=p.oracle_actor, attn=e.attn is not None, label=e.label_in is not None, memory=e.mem,
                                                                                                   no_grid=not (e.grid and e.path and e.oob), masked=getattr(e, "masked", False), res=e.res is not None and not hasattr(AllenNet, "RES")).items() if on]
        if odd:
            raise NotImplementedError(", ".join(odd))
        self.rel, self.aim, rec, self.style = hasattr(e, "rel"), hasattr(e, "aim_lock"), bool(e.rec), hasattr(e, "style_gate"); self.edge, self.nav = hasattr(e, "edge_input"), hasattr(e, "nav_input"); self.index = hasattr(e, "map_input"); self.change = hasattr(e, "change_input"); self.dash, self.goals = hasattr(e, "dash_ahead"), hasattr(e, "goals")
        self.seer = getattr(e, "seer", None)  # stays on torch: three small layers. style: its columns are inputs of the trunk; the heads are mixed in policy.rules
        ent = lambda s: (_mat(s.net[0]), _mat(s.net[2]))
        pic = lambda c, fc, n: (_mat(c[0]), _mat(c[2]), _mat(fc[0]), n)
        for s in (e.self_enc[1], *e.opp_enc.net[1::2], *e.disc_enc.net[1::2], *e.trunk[1::2]):
            _act(s, nn.GELU)
        g = e.grid_enc
        for s in (*g.near[1::2], *g.far[1::2], g.near_fc[1], g.far_fc[1]):
            _act(s, nn.ReLU)
        for a, b in ((g.near[0], g.near[2]), (g.far[0], g.far[2])):
            if (a.stride, b.stride, a.padding, b.padding) != ((1, 1), (2, 2), (1, 1), (1, 1)):
                raise NotImplementedError("another picture net")
        core = None
        if core_ is not None:
            t = core_.lstm
            core = tuple((np.ascontiguousarray(w.detach().numpy()), np.ascontiguousarray(b.detach().numpy())) for w, b in ((t.weight_ih_l0, t.bias_ih_l0), (t.weight_hh_l0, t.bias_hh_l0))) + (_mat(core_.out),)
        res = [(*(np.ascontiguousarray(p.detach().numpy()) for p in (r.norm.weight, r.norm.bias)), _mat(r.a), _mat(r.b)) for r in e.res or []]  # D235
        self.most = MOST
        self.widths = [h.out_features for h in heads]
        self.n_extra = int(e.trunk[0].in_features) - (e.self_enc[0].out_features + 9 * e.opp_enc.net[2].out_features + g.out_dim + F.PATH_DIM)
        self.core = AllenNet([F.SELF_ENV_DIM, F.OPP_SLICE_START, F.OPP_FEAT_DIM, F.DISC_SLICE_START, F.DISC_FEAT_DIM, F.OOB_SELF_START, F.OOB_SELF_W, F.OOB_OPP_START, F.OOB_OPP_W, F.GRID_START,
                              F.PATH_START, F.PATH_DIM, *((F.TOTAL_FEAT_DIM_PATH, REC_ME, REC_OPP, REC_DISC) if rec else (0, 0, 0, 0))],
                             _mat(e.self_enc[0]), ent(e.opp_enc), ent(e.disc_enc), pic(g.near, g.near_fc, NEAR_N), pic(g.far, g.far_fc, FAR_N), [_mat(m) for m in e.trunk[0::2]], core,
                             [_mat(m) for m in heads], self.n_extra, *([res] if res else []))
        if BLAS and hasattr(AllenNet, "blas") and self.core.blas(BLAS):
            self.most = 1 << 30
        self.mem = p.lstm if not router else p.actor_enc.router.lstm
        self.router = FastNet(p, router=True) if p.router and not router else None

    def run(self, obs: torch.Tensor, state: torch.Tensor | None = None, said: torch.Tensor | None = None) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        """What the heads say, before the rules of the menu; and the new memory. With a router its places come after the heads. said: the prediction net's answer, if it is there already"""
        if self.router is not None:
            said = self.seer(obs.float()) if self.seer is not None else None
            out, s = self._run(obs, state[..., :self.mem], said)
            place, r = self.router._run(obs, state[..., self.mem:] if self.router.mem else None, said)
            return out + place, s if r is None else torch.cat([s, r], -1)
        return self._run(obs, state, said)

    def extras(self, o: np.ndarray, said=None) -> np.ndarray:
        """What the trunk is told beside the inputs themselves, worked out from them; the same for every net with these parts"""
        from allen_bot.menu import _torch_atan2, aim_inputs, rel_inputs_np
        from allen_bot.edges import edges_of
        from allen_bot.navigator import nav_of
        from allen_bot.mapindex import index_of
        from allen_bot.mapchange import change_of
        from allen_bot.stylein import style_of
        from allen_bot.recall import DASH_W, GOAL_W, REC_W
        from allen_bot.features import TOTAL_FEAT_DIM_PATH as P
        # in the order of ObsV2Encoder.forward
        x = ([rel_inputs_np(o, _torch_atan2)] if self.rel else []) + ([aim_inputs(o, np).astype(np.float32)] if self.aim else []) + ([o[:, P + REC_W:P + REC_W + DASH_W]] if self.dash else []) + ([o[:, -GOAL_W:]] if self.goals else [])
        x += ([(self.seer(torch.from_numpy(o)) if said is None else said).numpy()] if self.seer is not None else []) + ([style_of(o)] if self.style else []) + ([edges_of(o)] if self.edge else []) + ([nav_of(o)] if self.nav else []) + ([index_of(o)] if self.index else []) + ([change_of(o)] if self.change else [])
        return np.concatenate(x, -1) if x else np.zeros((len(o), 0), np.float32)

    def _run(self, obs, state, said):
        o = np.ascontiguousarray(obs.numpy(), np.float32)
        out, s = self.core.run(o, self.extras(o, said), None if state is None else np.ascontiguousarray(state.numpy()))
        return list(torch.from_numpy(out).split(self.widths, -1)), None if s is None else torch.from_numpy(s)


def company(p) -> tuple | None:
    """Nets for which this is the same can be asked side by side: all but the sums themselves is done once for all of them (`together`). None: this one is asked alone."""
    f = getattr(p, "fast", None)
    if f is None or not p.menu or f.router is not None or f.seer is not None or f.style or f.most < 1 << 30 or p.actor_heads[0]._forward_hooks:
        return None
    return tuple(f.widths), f.rel, f.aim, f.dash, f.goals, f.edge, f.nav, f.index, f.change, bool(p.lock), bool(p.no_slash), bool(p.aim), bool(p.two_step), bool(p.keep), float(p.press_c), bool(p.goals), p.obs_dim


@torch.no_grad()
def together(nets: list, o: np.ndarray, ends: list[int], mem: list, seat: np.ndarray) -> np.ndarray:
    """Nets of one `company`, each with its own rows of o (the n-th up to ends[n]) -> their logits side by side, rules applied. mem: what each remembers, (2, seats, cells) or
    None, moved on in place.
    One after the other every net prepared its one or two rows alone, which took as long as the sums (Speed 28)."""
    f = nets[0].fast
    x, out, s = f.extras(o), np.empty((len(o), sum(f.widths)), np.float32), 0
    for n, e, m in zip(nets, ends, mem):
        q = seat[s:e]
        out[s:e], new = n.fast.core.run(o[s:e], x[s:e], None if m is None else np.ascontiguousarray(m[:, q]))
        if m is not None:
            m[:, q] = new
        s = e
    return torch.cat(nets[0].rules(list(torch.from_numpy(out).split(f.widths, -1)), torch.from_numpy(o)), -1).numpy()


def attach(p):
    """Give a net on the CPU its Rust twin, or none. Call it again whenever its weights have changed."""
    p.fast = None
    if available() and next(p.actor_enc.parameters()).device.type == "cpu":
        try:
            p.fast = FastNet(p)
        except NotImplementedError as why:
            if not getattr(p, "_slow_said", False):
                p._slow_said = True
                print(f"fastnet: a net stays on torch ({why})", flush=True)
    return p


def attach_all(env, p) -> None:
    """Both sides of a duel that a script plays out of training: the net under test and its opponents"""
    for x in (p, *getattr(env.pool, "nets", [])):
        if hasattr(x, "actor_enc"):
            attach(x)
