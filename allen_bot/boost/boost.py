"""This copy of the bot for the game on this PC: the inputs in Rust, as the training and the exam have them (fastpath.py, fastinputs.py, fastfeat.py), one
decision at a time. The inputs are the same bits as
in numpy, the net's answers the same to rounding (ALLEN_BOT_NUMPY_NET=1: numpy's net). numpy stays the fallback: ALLEN_BOT_NUMPY=1, or no _sim_core.pyd here."""
from __future__ import annotations

import os

import numpy as np


def available() -> bool:
    from allen_bot import fastfeat, fastinputs, fastpath
    return os.environ.get("ALLEN_BOT_NUMPY", "0") != "1" and fastpath.available() and fastinputs.available() and fastfeat.available()


class Maps:
    """The Rust grid and routes of one map."""

    def __init__(self, bot, nav) -> None:
        from allen_bot import fastfeat
        self.core, self.nav = fastfeat.make(bot._mapgrid, nav), nav

    def grid(self, raw, mw, sw, pb):
        f = lambda x: np.ascontiguousarray(x, np.float32)
        return self.core.grid(np.zeros(1, np.int64), f(raw)[None], f(mw)[None], f(sw)[None], f(pb)[None])[0]


def zonenav(map_info):
    from allen_bot.fastfeat import FastZoneNav
    return FastZoneNav([map_info], cache_size=4096)


def attach(bot, key) -> None:
    """At the start of a round, after everything was reset."""
    from allen_bot import fastinputs, fastpath
    if bot._live is not None and bot._live.fast is None:
        fastpath.attach(bot._live)
    if bot._live is not None:
        bot.fe.fast = None
        fastinputs.attach(bot.fe, bot.rec, bot._live)
    bot._maps = bot._maps_cache.get(key)
    if bot._maps is None and bot._mapgrid is not None and bot._zonenav is not None:
        bot._maps = Maps(bot, bot._zonenav)
        if key is not None:
            bot._maps_cache[key] = bot._maps


def _net(b):
    """`fastnet.FastNet` from the arrays of a match bot, without torch (as quickexam._net). Same answers to rounding, not the same bits."""
    from allen_bot import features as F
    from allen_bot.mapgrid import FAR_N, NEAR_N
    from allen_bot.recall import REC_DISC, REC_ME, REC_OPP
    from allen_bot._sim_core import AllenNet
    c = lambda x: np.ascontiguousarray(x, np.float32)
    raw = lambda k: b.w[k + ".weight"].T if b.w[k + ".weight"].ndim == 2 and not k.endswith("lstm") else b.w[k + ".weight"]  # the match bot keeps them turned round
    mat = lambda k: (c(raw(k)), c(b.w[k + ".bias"]))
    e = "actor_enc."
    pic = lambda s, n: (mat(f"{e}grid_enc.{s}.0"), mat(f"{e}grid_enc.{s}.2"), mat(f"{e}grid_enc.{s}_fc.0"), n)
    core = tuple((c(b.w[f"{e}core.lstm.weight_{k}_l0"]), c(b.w[f"{e}core.lstm.bias_{k}_l0"])) for k in ("ih", "hh")) + (mat(e + "core.out"),) if b.core else None
    me, opp, disc = mat(e + "self_enc.0"), [mat(f"{e}opp_enc.net.{k}") for k in (0, 2)], [mat(f"{e}disc_enc.net.{k}") for k in (0, 2)]
    near, far, trunk = pic("near", NEAR_N), pic("far", FAR_N), [mat(k) for k in b._trunk]
    extra = trunk[0][0].shape[1] - (me[0].shape[0] + 9 * opp[1][0].shape[0] + near[2][0].shape[0] + far[2][0].shape[0] + F.PATH_DIM)
    return AllenNet([F.SELF_ENV_DIM, F.OPP_SLICE_START, F.OPP_FEAT_DIM, F.DISC_SLICE_START, F.DISC_FEAT_DIM, F.OOB_SELF_START, F.OOB_SELF_W, F.OOB_OPP_START, F.OOB_OPP_W, F.GRID_START,
                     F.PATH_START, F.PATH_DIM, F.TOTAL_FEAT_DIM_PATH, REC_ME, REC_OPP, REC_DISC], me, tuple(opp), tuple(disc), near, far, trunk, core,
                    [mat(f"actor_heads.{k}") for k in range(4)], int(extra), *([[(c(b.w[p + "norm.weight"]), c(b.w[p + "norm.bias"]), mat(p + "a"), mat(p + "b")) for p in b.res]] if getattr(b, 'res', None) else []))


def net(b):
    odd = [k for k in ("dash_ahead", "goals_on", "seer", "toggle", "memory", "attn", "_own", "trunk_norm") if getattr(b, k, None) not in (None, False, 0)]
    if odd or os.environ.get("ALLEN_BOT_NUMPY_NET", "0") == "1" or not (b.menu and b.grid and b.oob and b.path_w == 5 and b.rec is not None and b.fe.fix is not None):
        return None
    return _net(b)


def heads(b, feat) -> list[np.ndarray]:
    """What the heads say, before the rules of the menu; moves the bot's memory on, as `_encode_features` and `_remember` do."""
    from allen_bot.submission_v2 import aim_inputs, rel_inputs_np
    f = np.ascontiguousarray(feat[None], np.float32)
    x = ([rel_inputs_np(f)] if b.rel else []) + ([aim_inputs(f, np).astype(np.float32)] if "actor_enc.aim_lock" in b.w else [])
    state = None
    if b.core:
        n = b.w["actor_enc.core.out.weight"].shape[0]
        state = np.ascontiguousarray(np.stack(b._hc) if b._hc is not None else np.zeros((2, n), np.float32), np.float32)[:, None]
    out, new = b._fastnet.run(f, np.concatenate(x, -1) if x else np.zeros((1, 0), np.float32), state)
    if new is not None:
        b._hc = (new[0, 0], new[1, 0])
    return np.split(out[0], np.cumsum([b.w[f"actor_heads.{k}.bias"].shape[0] for k in range(4)])[:-1])
