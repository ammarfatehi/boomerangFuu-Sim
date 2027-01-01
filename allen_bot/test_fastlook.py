"""Speed 33 (allen_look.rs): LiveMap.sync, MapTruth.rays and clocks.settle in Rust give the bits of the numpy code, in moments made up so that every rule happens and in real play."""
import copy
import types

import numpy as np
import pytest

from allen_bot import aimbot as A, clocks as C, features as F
from allen_bot.fastpath import attach
from allen_bot.livemap import FIELDS, LiveMap
from allen_bot.maptruth import RAYS, MapTruth
from allen_bot.rustcore import core
from allen_bot.test_discway import spots, world
from allen_bot.test_fastways import MAPS, same

F32 = np.float32


def moving(rng, L, ai):
    """Gates on their way and broken pots, as get_map_dynamic says them: with room for more than these maps have"""
    n = len(ai); mw = np.zeros((n, L.n_mw + 1, 2), F32); mw[:, :L.n_mw] = L.home[ai] + np.where(rng.random((n, 1, 1)) < .5, 0, rng.normal(0, 2, (n, L.n_mw, 2))).astype(F32)
    return mw, (rng.random((n, L.n_pr + 2)) < .3).astype(F32)


def test_the_map_as_it_stands(monkeypatch):
    n = 150; I, _, L = world(monkeypatch, ",".join(MAPS), n); rng = np.random.default_rng(0); slow = LiveMap(I, n); assert L.fast.sync is not None, "build the simulator of this branch"; done = 0
    for a, b in ((L, slow), (attach(LiveMap(I, n).only(slow.tmpl.seg_len > 0, slow.tmpl.cir_r > 0)), LiveMap(I, n).only(slow.tmpl.seg_len > 0, slow.tmpl.cir_r > 0))):
        ai = rng.integers(0, len(I), n); mw, pb = moving(rng, L, ai)
        for _ in range(12):
            r = rng.random(n) < .3; ai = np.where(r, rng.integers(0, len(I), n), ai); m2, p2 = moving(rng, L, ai); r |= rng.random(n) < .2; mw[r], pb[r] = m2[r], p2[r]; a.sync(ai, mw, pb), b.sync(ai, mw, pb); done += int(r.sum())
            for f in FIELDS: same(getattr(a.st, f), getattr(b.st, f), err_msg=f)
            for f in ("ai", "mw", "pb"): same(getattr(a, f), getattr(b, f), err_msg=f)
    assert done > 500
    with pytest.raises(ValueError): L.sync(ai[:-1], mw[:-1], pb[:-1])


def test_rays_as_they_should_be(monkeypatch):
    n = 400; I, nav, L = world(monkeypatch, ",".join(MAPS), n); rng = np.random.default_rng(1); fast, slow = MapTruth(I, n, fast=True), MapTruth(I, n); assert fast.rust is not None and slow.rust is None; changed = np.zeros(2, int); dry = 0
    for k in range(8):
        ai = rng.integers(0, len(I), n); raw = np.zeros((n, A.V2_OBS_DIM), F32); mw, pb = moving(rng, L, ai); p = np.concatenate([spots(rng, nav, a, n)[None] for a in range(len(I))])[ai, np.arange(n)]
        raw[:, :2] = (p - slow.mid[ai]) / slow.half[ai]; out = rng.random(n) < .3; raw[out, :2] = rng.uniform(-1.15, 1.15, (out.sum(), 2)); raw[:, RAYS] = rng.choice([0, .05, .2, .6, 1], (n, 32)); raw[rng.random(n) < .05, RAYS] = 0
        on = None if k % 2 else rng.random(n) < .8; a, b = (t.rays(ai, raw, mw, pb, on) for t in (fast, slow)); same(a, b); changed += [(a != raw[:, RAYS])[:, j::2].sum() for j in (0, 1)]; dry += int((a[slow.wet[ai], 1::2] > 0).sum())
    assert changed.min() > 3000 and dry > 1000, (changed, dry)


def moment(rng, n):
    """A FeatureExtractor before and after its transform, and the observations: made up, with everybody close together and busy, so that the rare things happen"""
    fe = F.FeatureExtractor(num_agents=n, frame_skip=2, fix=True); fix, yes = fe.fix, lambda p, *s: rng.random((n, *s)) < p
    def fill(o, names, far):
        for k in names:
            v = getattr(o, k)
            v[...] = rng.random(v.shape) < .5 if v.dtype == bool else rng.uniform(0, far, v.shape) if v.dtype == F32 else rng.integers(-1, 6, v.shape)
    fill(fe, ("self_dash_cd", "self_slash_cd", "opp_dash_cd", "opp_slash_cd", "self_dash_elap", "opp_dash_elap", "self_slash_elap", "opp_slash_elap", "prev_self_dash", "prev_self_slash", "opp_prev_dash", "opp_prev_slash", "disc_prev_present", "disc_prev_owner"), 1.0)
    fe.initialized[:], fe.opp_hist_valid[:], fe.opp_armed[:] = yes(.95), yes(.9, 6), yes(.7, 6); fe.self_slash_cd[yes(.4)] = fe.opp_slash_cd[yes(.4, 6)] = fe.self_dash_cd[yes(.4)] = fe.opp_dash_cd[yes(.4, 6)] = 0
    def speed(*s): a = rng.uniform(0, 2 * np.pi, (n, *s)); return np.stack([np.cos(a), np.sin(a)], -1) * rng.choice([0, 3., 6, 12, 23], (n, *s, 1)) / A.P_VEL
    wh = rng.uniform(25, 60, (n, 2)).astype(F32); raw = np.zeros((n, A.V2_OBS_DIM), F32); raw[:, :2] = rng.uniform(-1, 1, (n, 2)); me = rng.integers(0, 6, n); raw[:, 13] = me; a = rng.uniform(0, 7, n)
    raw[:, 2:4], raw[:, 4], raw[:, 5] = speed(), np.cos(a), np.sin(a); raw[:, 6], raw[:, 7], raw[:, 8], raw[:, 9], raw[:, 10], raw[:, 11] = yes(.8), yes(.3), rng.random(n), yes(.4), yes(.5), yes(.4)
    fe.self_hist[:, 0, :2] = raw[:, :2] - rng.normal(0, .01, (n, 2)); fe.self_hist[:, 0, 2:4] = np.where(yes(.4, 1), -raw[:, 2:4], speed()); fe.self_hist[:, 0, 6] = yes(.7)
    near = lambda *s: rng.normal(0, 1.6, (n, *s, 2)) / wh.reshape(n, *[1] * len(s), 2)
    e = raw[:, A.V2_ENEMY_OFF:A.V2_ENEMY_OFF + 75].reshape(n, 5, 15); other = np.argsort(np.where(np.arange(6) == me[:, None], 9, rng.random((n, 6))), 1)[:, :5]; a = rng.uniform(0, 7, (n, 5))
    e[..., :2], e[..., 2:4], e[..., 4], e[..., 5], e[..., 6], e[..., 7], e[..., 8], e[..., 9], e[..., 10], e[..., 11], e[..., 12], e[..., 14] = near(5), speed(5), yes(.7, 5), np.cos(a), np.sin(a), yes(.8, 5), yes(.3, 5), rng.random((n, 5)), yes(.4, 5), yes(.5, 5), yes(.4, 5), np.where(yes(.02, 5), me[:, None], other)
    i = np.arange(n)[:, None]; fe.opp_hist[i, other, 1, :2] = e[..., :2] + np.where(yes(.5, 5, 1), near(5) * .1, speed(5) * A.P_VEL / 23 / wh[:, None]); fe.opp_hist[i, other, 1, 2:4] = np.where(yes(.4, 5, 1), -e[..., 2:4] * rng.choice([.5, 1, 3], (n, 5, 1)), speed(5))
    q, s = np.nonzero(yes(.05, 5)); p, u = other[q, s], rng.uniform(0, 7, len(q)); u = np.stack([np.cos(u), np.sin(u)], -1)  # who dashes and swings between two looks: rare unless asked for
    e[q, s, 2:4], e[q, s, 4], e[q, s, 7], e[q, s, 10], e[q, s, 11], e[q, s, 12], e[q, s, 14] = u * 23 / A.P_VEL, 1, 1, 0, 1, 0, p  # there, armed, no dash, a slash, no stun
    fe.opp_hist[q, p, 1, :2] = e[q, s, :2] - u * rng.uniform(.8, 1.2, (len(q), 1)) / wh[q]; fe.opp_prev_dash[q, p] = fe.opp_prev_slash[q, p] = False; fe.opp_hist_valid[q, p], fe.opp_dash_cd[q, p] = True, 0; busy = q, p
    fix.tag[:] = rng.permuted(np.tile(np.arange(12) / 12, (n, 1)), axis=1); fix.own[:], fix.phase[:], fix.stun[:], fix.parried[:], fix.since[:] = rng.integers(0, 6, (n, 12)), rng.integers(0, int(C.BACK) + 1, (n, 12)), yes(.3, 6), yes(.1, 6), rng.uniform(0, 30, (n, 6)); v = speed(12) * A.P_VEL * 1.1; fix.vel[:] = v
    fix.stun[busy] = False
    d = raw[:, A.V2_DISC_OFF:A.V2_DISC_OFF + 144].reshape(n, 12, 12); to = np.argsort(rng.random((n, 12)), 1); d[..., 11], d[..., 8] = fix.tag[i, to], np.where(yes(.1, 12), 3, fix.own[i, to]); d[..., 6], d[..., 9], d[..., 10] = yes(.6, 12), yes(.2, 12), yes(.2, 12)
    d[..., :2], d[..., 2:4] = near(12), np.where(yes(.6, 12, 1), -v[i, to] * rng.uniform(.9, 1.5, (n, 12, 1)), v[i, to]) / A.B_VEL; fe.disc_prev_tag[:] = np.where(yes(.5, 12), fix.tag, rng.random((n, 12)) + 2); fe.disc_hist[:, :, 0, :2] = near(12); fe.disc_hist[:, :, 0, 2:4] = speed(12)
    fe.rammed[:], fe.aimed[:] = np.where(yes(.3, 6), rng.uniform(0, .1, (n, 6)), 0), np.where(yes(.5, 6), 1 + rng.random((n, 6)), 0)
    return fe, raw, wh


def test_the_clocks(monkeypatch):
    """All four clocks of everybody, what is kept for the next look, and every rule of clocks.py often enough"""
    assert (A.V2_ENEMY_OFF, A.V2_ENEMY_W, A.N_ENEMY, A.V2_DISC_OFF, A.V2_DISC_W, A.N_DISC) == (14, 15, 5, 89, 12, 12) and [C.MINE, C.HIS] == [[0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 7, 8], [0, 1, 2, 3, 5, 6, 7, 10, 11, 12, 8, 9]]  # as in allen_look.rs
    assert [C.NUMBERS[k] for k in ("dash_cd", "dash_dur", "slash_cd", "slash_dur")] == [F.DASH_CD_S, F.DASH_DUR_S, F.SLASH_CD_S, F.SLASH_DUR_S]
    rng, n, at = np.random.default_rng(2), 3000, (F.MY_DASH_AT, F.OPP_SLICE_START + F.OPP_BASE_W + F.OPP_ENG_W, F.OPP_FEAT_DIM); hits = np.zeros((2, 4), int); parried = 0
    for _ in range(4):
        fe, raw, wh = moment(rng, n); after, _, _ = moment(rng, n); two = []; on = rng.random(n) < .9; out0 = rng.random((n, fe.total_dim)).astype(F32); changes = {k: np.where(rng.random(n).reshape(-1, *[1] * (getattr(fe, k).ndim - 1)) < .3, getattr(after, k), getattr(fe, k)) for k in C.KEPT if not k.startswith("disc")}
        for rust in (True, False):
            monkeypatch.setattr(C, "RUST", rust); x, out = copy.deepcopy(fe), out0.copy(); was = C.before(x); assert isinstance(was, dict) != rust
            for k, v in changes.items(): getattr(x, k)[:] = v  # what the transform does in between
            x.fix.tag[:], x.fix.vel[:] = after.fix.tag, after.fix.vel; C.settle(x, out, raw, wh, on, was, at); two.append((out, x))
        (a, x), (b, y) = two; same(a, b); changed = b != out0; hits[0] += changed[:, at[0]:at[0] + 4].sum(0); hits[1] += sum(changed[:, at[1] + s * at[2]:at[1] + s * at[2] + 4].sum(0) for s in range(5)); parried += int(((y.fix.since == 0) & (fe.fix.since != 0)).sum())
        for p, q in ((x, y), (x.fix, y.fix)):
            for k, v in vars(q).items():
                if isinstance(v, np.ndarray): same(getattr(p, k), v, err_msg=k)
        assert not (x.aimed == fe.aimed).all() and not (x.rammed == fe.rammed).all()
    assert hits.min() > 20 and parried > 1000, (hits, parried)


def test_each_rule_of_the_clocks_happened():
    """.. and not only some of them: numpy's own steps, counted in the same made-up moments"""
    rng = np.random.default_rng(2); seen = {}
    import ast, inspect, textwrap
    src = textwrap.dedent(inspect.getsource(C.settle)).replace("    put(both", "    told_to(dict(blade=blade, disc=disc, hidden=hidden, water=water & old_enough & dash0, both=both, cut=cut, ram=ram, tap=tap))\n    put(both", 1); ns = dict(vars(C), told_to=lambda d: [seen.__setitem__(k, seen.get(k, 0) + int(v.sum())) for k, v in d.items()]); ast.parse(src); exec(src, ns)
    for _ in range(4):
        fe, raw, wh = moment(rng, 3000); ns["settle"](fe, np.zeros((3000, fe.total_dim), F32), raw, wh, np.ones(3000, bool), {k: getattr(fe, k).copy() for k in C.KEPT} | {"fix_" + k: getattr(fe.fix, k).copy() for k in C.KEPT_FIX}, (F.MY_DASH_AT, F.OPP_SLICE_START + F.OPP_BASE_W + F.OPP_ENG_W, F.OPP_FEAT_DIM))
    assert min(seen.values()) > 20 and len(seen) == 8, seen


def test_switched_off_or_missing_it_is_numpy(monkeypatch):
    n = 8; I, _, L = world(monkeypatch, "rooms", n); monkeypatch.setenv("ALLEN_FAST_LOOK", "0"); assert attach(LiveMap(I, n)).fast.sync is None and MapTruth(I, n, fast=True).rust is None
    fe = F.FeatureExtractor(num_agents=n, frame_skip=2, fix=True); monkeypatch.setattr(C, "RUST", True); assert isinstance(C.before(fe), dict); monkeypatch.delenv("ALLEN_FAST_LOOK"); assert not isinstance(C.before(fe), dict)
    from allen_bot import rustcore
    Old = types.SimpleNamespace(**{k: getattr(core(), k) for k in ("AllenPath", "AllenEdge")}); monkeypatch.setattr(rustcore, "core", lambda: Old); assert isinstance(C.before(fe), dict)


def test_which_nets_have_it():
    """Asked once, and again when the nets of the pool change"""
    from allen_bot.snapshot import SnapshotPool
    N = types.SimpleNamespace; p = SnapshotPool(None, "cpu", seed=1); p.nets = [N(true=True, arch=dict(way=1)), N(arch=None), N(menu=True)]; assert p.which("true").tolist() == [True, False, False] and p.which("way", arch=True).tolist() == [True, False, False] and p.which("menu").tolist() == [False, False, True]
    assert p.which("true") is p.which("true"); p.nets.append(N(true=True)); assert p.which("true").tolist() == [True, False, False, True]; p.nets.pop(0); assert p.which("way", arch=True).tolist() == [False] * 3
