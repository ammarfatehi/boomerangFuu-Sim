"""Rust-backed inputs for training (`sim_core/src/allen_inputs.rs`): all of `FeatureExtractor.transform` in one call, with ObsFix, Dashes and RecallTracker.
The numpy code stays the reference and what the match bot runs; `test_fastinputs.py` holds the two to the same bits. The state stays in the numpy arrays of
those objects and Rust changes it in place, so mid-round starts, resets and whoever looks at it go on working: nobody may put a new array in their place.
ALLEN_FAST_INPUTS=0 (this) or ALLEN_FAST_FEATS=0 (all Rust inputs) runs numpy in training too."""
from __future__ import annotations

import os

import numpy as np

F = np.float32


def available() -> bool:
    if "0" in (os.environ.get("ALLEN_FAST_FEATS", "1"), os.environ.get("ALLEN_FAST_PATH", "1"), os.environ.get("ALLEN_FAST_INPUTS", "1")):
        return False
    try:
        from bfu_sim import _sim_core
    except Exception:
        return False
    return hasattr(_sim_core, "AllenInputs")


def _tables() -> dict[str, np.ndarray]:
    from allen_bot import physics as P
    return dict(free_v=P._FREE_V_LUT, free_s=P._FREE_S_LUT, post_free_v=P._POST_FREE_V_LUT, post_free_s=P._POST_FREE_S_LUT, throw_v=P._THROW_V_LUT, throw_s=P._THROW_S_LUT,
                post_throw_v=P._POST_THROW_V_LUT, post_throw_s=P._POST_THROW_S_LUT, dash_t=P._DASH_LUT_T, dash_v=P._DASH_LUT_V, dash_s=P._DASH_LUT_CUM_S)


class Fast:
    """The `fast` of one FeatureExtractor."""
    __slots__ = ("core", "with_rec")  # no __dict__: midstart looks for arrays there

    def __init__(self, fe, rec, live, walls) -> None:
        from bfu_sim._sim_core import AllenInputs
        fix = fe.fix
        self.with_rec = rec is not None
        if fix is not None:
            self.core = AllenInputs(fe.M, fe.dt_dec, fe.oob, vars(fe), _tables(), fix=vars(fix), dashes=vars(fix.dashes), rec=None if rec is None else vars(rec), path=live.fast.core)
        else:
            from allen_bot.physics import _get_stack
            self.core = AllenInputs(fe.M, fe.dt_dec, fe.oob, vars(fe), _tables(), stack=vars(_get_stack(walls)))

    def transform(self, fe, obs, wh, alive, ai, centers, side, recall, held) -> np.ndarray:
        """What FeatureExtractor.transform returns and leaves behind."""
        c, M = np.ascontiguousarray, fe.M
        if fe.fix is None:  # as in FeatureExtractor.transform: without the corrected inputs the tracker is updated on its own
            recall = held = None
        if (recall is not None) != self.with_rec:
            raise ValueError("fastinputs: attached with a RecallTracker, called without it (or the other way round)")
        alive = np.ones(M, bool) if alive is None else c(alive, bool)
        side = np.zeros((M, 11), F) if side is None else c(side, F).reshape(M, 11)
        out, more = self.core.transform(obs, c(wh, F).reshape(M, 2), alive, c(ai, np.int64), c(centers, F).reshape(M, 2), side, None if held is None else c(held, bool))
        fe.raw = obs
        if more is not None:
            fe.raw, rec, fe.can_slash, fe.can_throw = more
            if rec is not None:
                fe.rec_out = rec
        return out


def attach(fe, rec=None, live=None, walls=None):
    """fe: a FeatureExtractor used in training, with what its transform will be given: the RecallTracker and the LiveMap (fix), or the list of walls by map."""
    ok = fe is not None and available() and not (fe.ready or fe.want_kill or fe.fight) and round(fe.dt_dec * 60) == 2
    if ok and (live is not None and live.fast is not None if fe.fix is not None else isinstance(walls, list)):
        fe.fast = Fast(fe, rec, live, walls)
    return fe


class FastRecall:
    """The `fast` of a RecallTracker that is updated on its own."""
    __slots__ = ("core",)

    def __init__(self, rec) -> None:
        from bfu_sim._sim_core import AllenRecall
        self.core = AllenRecall(rec.M, rec.dt, vars(rec))

    def update(self, raw, held, wh, alive) -> np.ndarray:
        c = np.ascontiguousarray
        return self.core.update(c(raw, F), c(held, bool), c(wh, F), np.ones(len(raw), bool) if alive is None else c(alive, bool))


def attach_recall(rec):
    if available():
        rec.fast = FastRecall(rec)
    return rec
