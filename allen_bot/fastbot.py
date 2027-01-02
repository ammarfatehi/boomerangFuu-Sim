"""The match bot (submission_v2.py) on our compiled code: the inputs and the net in Rust, one decision at a time, as training and the exam have them for many (fastpath.py,
fastinputs.py, fastfeat.py, allen_net.rs). On by itself wherever rustcore.py finds that code: 7 to 10 ms a decision before, under 1 now (bottest.py measures it, test_fastbot.py
compares). The inputs are the same bits as in numpy, the net's answers the same to rounding (1e-5). Without compiled code (a tournament that takes none) or with
ALLEN_BOT_NUMPY=1 everything is numpy: the reference, which the gate and the tests ask for because it shares nothing with the code training uses."""
from __future__ import annotations

import os

import numpy as np

from allen_bot import fastfeat, fastinputs, fastpath
from allen_bot.rustcore import core

F32 = np.float32
_ONE = np.zeros(1, np.int64)


def available() -> bool:
    return os.environ.get("ALLEN_BOT_NUMPY", "0") != "1" and fastpath.available() and fastinputs.available() and fastfeat.available() and hasattr(core(), "AllenNet")


def allen_net(b, own: bool = False):
    """The Rust net from the arrays of a match bot, without torch (for a net trained in torch: fastnet.FastNet). own: its auto router's (D185), which has a memory only if it was given one"""
    from allen_bot import features as F
    from allen_bot.mapgrid import FAR_N, NEAR_N
    from allen_bot.recall import REC_DISC, REC_ME, REC_OPP
    if b.rec is None:
        REC_ME = REC_OPP = REC_DISC = 0
    c = lambda x: np.ascontiguousarray(x, F32)
    w, core_, heads, res = (b._own[0], "actor_enc.core.out.weight" in b._own[0], ["actor_enc.head"], ()) if own else (b.w, b.core, [f"actor_heads.{k}" for k in range(4)], b.res)
    raw = lambda k: w[k + ".weight"].T if w[k + ".weight"].ndim == 2 and not k.endswith("lstm") else w[k + ".weight"]  # the match bot keeps them turned round
    mat = lambda k: (c(raw(k)), c(w[k + ".bias"]))
    e = "actor_enc."
    pic = lambda s, n: (mat(f"{e}grid_enc.{s}.0"), mat(f"{e}grid_enc.{s}.2"), mat(f"{e}grid_enc.{s}_fc.0"), n)
    lstm = tuple((c(w[f"{e}core.lstm.weight_{k}_l0"]), c(w[f"{e}core.lstm.bias_{k}_l0"])) for k in ("ih", "hh")) + (mat(e + "core.out"),) if core_ else None
    me, opp, disc = mat(e + "self_enc.0"), [mat(f"{e}opp_enc.net.{k}") for k in (0, 2)], [mat(f"{e}disc_enc.net.{k}") for k in (0, 2)]
    near, far, trunk = pic("near", NEAR_N), pic("far", FAR_N), [mat(k) for k in b._trunk]
    extra = trunk[0][0].shape[1] - (me[0].shape[0] + 9 * opp[1][0].shape[0] + near[2][0].shape[0] + far[2][0].shape[0] + F.PATH_DIM)
    return core().AllenNet([F.SELF_ENV_DIM, F.OPP_SLICE_START, F.OPP_FEAT_DIM, F.DISC_SLICE_START, F.DISC_FEAT_DIM, F.OOB_SELF_START, F.OOB_SELF_W, F.OOB_OPP_START, F.OOB_OPP_W, F.GRID_START,
                            F.PATH_START, F.PATH_DIM, F.TOTAL_FEAT_DIM_PATH, REC_ME, REC_OPP, REC_DISC], me, tuple(opp), tuple(disc), near, far, trunk, lstm,
                           [mat(k) for k in heads], int(extra), *([[(c(w[p + "norm.weight"]), c(w[p + "norm.bias"]), mat(p + "a"), mat(p + "b")) for p in res]] if res else []))


def odd_parts(b, inputs: bool = False) -> list[str]:
    """What this net has that allen_net.rs has not. inputs: and what the exam does not work out for many matches at once (quickexam.py)"""
    odd = [k for k in ("toggle", "memory", "attn", "trunk_norm", *(("dash_ahead", "goals_on", "seer", "_own") if inputs else ())) if not (getattr(b, k) is None or isinstance(getattr(b, k), (bool, int)) and not getattr(b, k))]
    return odd + (["residual blocks: older simulator"] if b.res and not hasattr(core().AllenNet, "RES") else [])


def extras(b, seen: np.ndarray, said: np.ndarray | None = None) -> np.ndarray:
    """What goes into the trunk beside the encoders, from inputs (R, ..). said: the prediction net's answers, if they are there already"""
    from allen_bot.menu import aim_inputs, rel_inputs_np
    x = ([rel_inputs_np(seen)] if b.rel else []) + ([aim_inputs(seen, np).astype(F32)] if "actor_enc.aim_lock" in b.w else [])
    if b.dash_ahead or b.goals_on:
        from allen_bot.features import TOTAL_FEAT_DIM_PATH as P
        from allen_bot.recall import DASH_W, GOAL_W, REC_W
        x += ([seen[:, P + REC_W:P + REC_W + DASH_W]] if b.dash_ahead else []) + ([seen[:, -GOAL_W:]] if b.goals_on else [])
    if b.seer is not None:
        x.append((b._ask(seen[0])[None] if len(seen) == 1 else ask_many(b, seen)).astype(F32) if said is None else said)
    if "actor_enc.style_gate.weight" in b.w:  # D255
        from allen_bot.stylein import style_of
        x.append(np.ascontiguousarray(style_of(seen), F32))
    if "actor_enc.edge_input" in b.w:  # D264
        from allen_bot.edges import edges_of
        x.append(np.ascontiguousarray(edges_of(seen), F32))
    if "actor_enc.nav_input" in b.w:  # D286
        from allen_bot.navigator import nav_of
        x.append(np.ascontiguousarray(nav_of(seen), F32))
    if "actor_enc.map_input" in b.w:  # D308
        from allen_bot.mapindex import index_of
        x.append(np.ascontiguousarray(index_of(seen), F32))
    if "actor_enc.change_input" in b.w:  # row 228
        from allen_bot.mapchange import change_of
        x.append(np.ascontiguousarray(change_of(seen), F32))
    return np.concatenate(x, -1) if x else np.zeros((len(seen), 0), F32)


def ask_many(b, seen: np.ndarray) -> np.ndarray:
    """AllenBotV2._ask for many rows at once (quickexam.py)"""
    from allen_bot.features import TOTAL_FEAT_DIM_PATH as P
    from allen_bot.recall import REC_W
    from allen_bot.submission_v2 import _gelu_exact
    s = b.seer
    y = np.clip((np.concatenate([seen[:, 0:150], seen[:, 326:400], seen[:, P:P + REC_W]], -1) - s["mu"]) / s["sd"], -8, 8)
    for k in "012":
        y = y @ s["w" + k].T + s["b" + k]
        y = _gelu_exact(y) if k != "2" else y
    return np.concatenate([1 / (1 + np.exp(-y[:, :5])), np.clip(y[:, 5:13], -4, 4), 1 / (1 + np.exp(-y[:, 13:]))], -1)


class Fast:
    """The `fast` of one AllenBotV2."""

    def __init__(self, b) -> None:
        self.maps, self.seen = None, {}
        self.net = allen_net(b) if b.menu and b.grid and b.oob and b.path_w == 5 and b.rec is not None and b.fe.fix is not None and not odd_parts(b) else None
        self.cuts = np.cumsum([b.w[f"actor_heads.{k}.bias"].shape[0] for k in range(4)])[:-1]
        self.n = b.w["actor_enc.core.out.weight"].shape[0] if b.core else 0
        self.router = allen_net(b, own=True) if self.net is not None and b._own else None
        self.rn = b._own[0]["actor_enc.core.out.weight"].shape[0] if b._own and "actor_enc.core.out.weight" in b._own[0] else 0

    def round(self, b, key) -> None:
        """At the start of a round, after everything was reset."""
        live = b._live
        if live is not None:
            if live.fast is None:
                fastpath.attach(live)
            b.fe.fast = None
            fastinputs.attach(b.fe, b.rec, live)
            if "actor_enc.edge_input" in b.w:
                live.fast.edge(live)  # now, and not during the first decision
            if live.fast is not None and getattr(b._zonenav, "ways", None) is not None:  # Speed 22: the same for the arrow and the navigator
                bare = b._zonenav.ways.no_pots(live)
                b._zonenav.ways.rust(live)
                if b.goals_on and b._goals.body:
                    b._goals.t[0]._rust(bare)
                if b._nav is not None:
                    b._nav.goals.t[0]._rust(bare)
        self.maps = self.seen.get(key)
        if self.maps is None and b._mapgrid is not None and isinstance(b._zonenav, fastfeat.FastZoneNav):
            self.maps = fastfeat.make(b._mapgrid, b._zonenav), b._zonenav  # the first knows the second only weakly
            if key is not None:
                self.seen[key] = self.maps

    def grid(self, raw, mw, sw, pb) -> np.ndarray:
        c = np.ascontiguousarray
        return self.maps[0].grid(_ONE, c(raw[None], F32), c(mw[None], F32), c(sw[None], F32), c(pb[None], F32))[0]

    def heads(self, b, feat: np.ndarray) -> list[np.ndarray]:
        """What the heads say, before the rules of the menu; moves the bot's memory on, as `_encode_features` and `_remember` do."""
        f = np.ascontiguousarray(feat[None], F32)
        state = None
        if b.core:
            state = np.zeros((2, 1, self.n), F32) if b._hc is None else np.ascontiguousarray(b._hc, F32).reshape(2, 1, -1)
        out, new = self.net.run(f, extras(b, f), state)
        if new is not None:
            b._hc = new
        return np.split(out[0], self.cuts)

    def place(self, b, feat: np.ndarray) -> np.ndarray:
        """What the auto router says to the places, as `AllenBotV2._place`."""
        f = np.ascontiguousarray(feat[None], F32)
        state = None
        if self.rn:
            state = np.zeros((2, 1, self.rn), F32) if b._hc_place is None else np.ascontiguousarray(b._hc_place, F32).reshape(2, 1, -1)
        out, new = self.router.run(f, extras(b, f), state)
        if new is not None:
            b._hc_place = new
        return out[0]


def attach(b):
    return Fast(b) if available() else None
