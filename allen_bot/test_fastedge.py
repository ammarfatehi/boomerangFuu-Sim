"""Speed 9: the inputs about falling (pushes.py, edges.py) in Rust are the same bits as in numpy, on every map, with gates moved, pots broken and the zone shrunk."""
import numpy as np
import pytest

from allen_bot import fastpath
from allen_bot.edges import edge_numbers
from allen_bot.livemap import LiveMap
from allen_bot.pushes import push_numbers
from allen_bot.quickexam import MAPS

pytestmark = pytest.mark.skipif(not (fastpath.available() and hasattr(fastpath.core(), "AllenEdge")), reason="no Rust simulator with AllenEdge")


def infos():
    from bfu_sim.env import BoomerangFuEnv
    from training.map_info import build_map_info
    e = BoomerangFuEnv(arena_id=MAPS[0], active_players=2, powerups_enabled=False)
    return [build_map_info(e._arenas_dict[m], e._constants_dict) for m in MAPS]


def questions(I, M: int, seed: int):
    """M situations: anywhere on (and a little off) a map, enemies near and far, one in five without one"""
    r = np.random.default_rng(seed); f = np.float32; ai = r.integers(0, len(I), M)
    c, h = np.array([i["center"] for i in I], f)[ai], np.array([i["size"] for i in I], f)[ai] / 2
    me = (c + h * r.uniform(-1.05, 1.05, (M, 2)).astype(f)).astype(f); g = r.normal(size=(M, 2)); g *= r.uniform(0.0, 9.0, (M, 1)) / np.linalg.norm(g, axis=1, keepdims=True)
    foe = (me + g.astype(f)).astype(f); foe[::97] = me[::97]  # on the same spot
    begun = r.random(M) < .4; k = np.where(begun[:, None], r.uniform(.2, 1, (M, 2)), 1).astype(f); lo, hi = c - h * k, c + h * k[:, ::-1]
    return ai, me, foe, r.random(M) > .2, lo, hi, begun | (r.random(M) < .5), begun, r


def two(I, M: int, ai, r):
    """The same maps for both: gates pushed about, some pots gone"""
    a, b = LiveMap(I, M), fastpath.attach(LiveMap(I, M)); mw = a.home[ai] + r.uniform(-2, 2, (M, a.n_mw, 2)).astype(np.float32) * (r.random((M, 1, 1)) < .5); pb = (r.random((M, a.n_pr)) < .3).astype(np.float32)
    assert a.fast is None and b.fast is not None and b.fast.falls
    return a.sync(ai, mw, pb), b.sync(ai, mw, pb)


@pytest.mark.parametrize("seed", range(4))
def test_the_same_bits(seed):
    I, M = infos(), 3000; ai, me, foe, there, lo, hi, border, begun, r = questions(I, M, seed); a, b = two(I, M, ai, r); rows = np.arange(M)
    x, y = (push_numbers(w, rows, me, foe, there, lo, hi, border) for w in (a, b)); assert x.dtype == y.dtype and np.array_equal(x, y), np.argwhere(x != y)[:5]
    assert ((x[:, :6] > 0).sum(0) > 40).all() and ((x[:, 6:] > 0).sum(0) > 100).all()  # it was about something
    x, y = (edge_numbers(w, rows, me, foe, there, lo, hi, border, begun) for w in (a, b)); assert x.dtype == y.dtype and np.array_equal(x, y), np.argwhere(x != y)[:5]
    assert (x[:, :8] == 1).sum() > 100 and (x == 0).sum() > 300 and ((x > 0) & (x < 1)).sum() > 3000


def test_some_rows_and_none():
    """As the pool asks: only some rows of a map, in any order; and nobody at all"""
    I, M = infos(), 200; ai, me, foe, there, lo, hi, border, begun, r = questions(I, M, 9); a, b = two(I, M, ai, r); q = r.permutation(M)[:37]
    for w in (a, b):
        for ask, more in ((push_numbers, ()), (edge_numbers, (begun,))):
            whole, part = (ask(w, k, *(x[k] for x in (me, foe, there, lo, hi, border, *more))) for k in (np.arange(M), q)); np.testing.assert_allclose(whole[q], part, atol=1e-7); assert ask(w, q[:0], *(x[q[:0]] for x in (me, foe, there, lo, hi, border, *more))).shape == (0, whole.shape[1])
            assert (ask is not push_numbers) or (ask(w, q, me[q], foe[q], np.zeros(37, bool), lo[q], hi[q], border[q]) == 0).all()
