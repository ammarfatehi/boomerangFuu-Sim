"""D133: opponents with a new style every round."""
import numpy as np

from allen_bot.styles import FIELDS, N_DIRS, Styles


def _still(m, **kw):
    s = Styles(m, seed=1)
    s.draw(np.arange(m))
    for k in FIELDS:
        s.p[k][:] = kw.get(k, 0.0)
    return s


def _run(s, a, me, foe, armed, n):
    r = np.arange(s.m)
    return np.stack([s.apply(r, a, me, foe, armed, np.ones(s.m, bool)) for _ in range(n)])


M = 64
ME, FOE = np.zeros((M, 2)), np.tile([6.0, 0.0], (M, 1))
A = np.random.default_rng(0).integers(0, [17, 2, 2, 2], (M, 4))
YES = np.ones(M, bool)


def test_no_style_changes_nothing():
    assert (_run(_still(M), A, ME, FOE, YES, 40) == A).all()


def test_late_hands_do_the_same_later():
    s, r = _still(M, delay=3), np.arange(M)
    seq = [np.random.default_rng(i).integers(0, [17, 2, 2, 2], (M, 4)) for i in range(20)]
    out = [s.apply(r, x, ME, FOE, YES, YES) for x in seq]
    assert (out[0] == [N_DIRS, 0, 0, 0]).all() and all((out[i] == seq[i - 3]).all() for i in range(3, 20))


def test_a_throw_is_held_aimed_and_let_go():
    s = _still(M, thr=1.0, thr_far=20, charge=5)
    x = _run(s, np.tile([4, 0, 1, 1], (M, 1)), ME, FOE, YES, 6)
    assert (x[:5, :, 1] == 1).all() and (x[5, :, 1] == 0).all()  # five decisions down, then released
    assert (x[5, :, 0] == 0).all() and (x[:, :, 2:] == 0).all()  # towards the enemy (+x), nothing else pressed
    assert (_run(_still(M, thr=1.0, thr_far=5), A, ME, FOE, YES, 10) == A).all()  # too far away: leaves the net alone


def test_distance_slash_dash_and_never():
    n = lambda **k: _run(_still(M, **k), np.tile([4, 1, 1, 1], (M, 1)), ME, FOE, YES, 8)
    assert (n(band=2, band_w=1)[..., 0] == 0).all() and (n(band=12, band_w=1)[..., 0] == 8).all()
    assert set(np.unique(n(band=6, band_w=1)[..., 0])) == {4, 12}
    assert (n(no_thr=1)[..., 1] == 0).all() and (n(no_sl=1)[..., 3] == 0).all() and (n(no_da=1)[..., 2] == 0).all()
    s = n(sl=1, sl_far=7)
    assert (s[..., 3] == 1).all() and (s[..., 0] == 0).all()
    d = _run(_still(M, da=1, da_near=1, da_far=9, da_ang=np.pi), np.tile([4, 0, 0, 0], (M, 1)), ME, FOE, YES, 3)
    assert (d[..., 2] == 1).all() and (d[..., 0] == 8).all()


def test_rounds_get_new_styles_and_only_their_own():
    s = Styles(M, seed=3)
    s.draw(np.arange(M))
    before = {k: v.copy() for k, v in s.p.items()}
    s.draw(np.arange(10))
    assert all((s.p[k][10:] == before[k][10:]).all() for k in FIELDS)
    assert (s.p["band"][:10] != before["band"][:10]).all() and len(np.unique(s.p["band"])) == M
    t = Styles(M, seed=3)
    t.draw(np.arange(M))
    assert all((t.p[k] == before[k]).all() for k in FIELDS)  # same seed, same styles
