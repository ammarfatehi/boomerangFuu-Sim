"""The pay learned from clips: what a round can bring, what counts as a fake, and that a new round begins empty."""
import os

import numpy as np
import pytest

from allen_bot import clipreward as cr
from allen_bot.clipgroups import CH


@pytest.fixture
def look(tmp_path, monkeypatch):
    np.savez(tmp_path / "guesser.npz", m=np.zeros(1), s=np.ones(1)); belief = {"p": np.zeros(3)}
    monkeypatch.setattr(cr, "frame", lambda obs, wh: np.zeros((len(obs), len(CH)), np.float32)); monkeypatch.setattr(cr, "EVERY", 1); monkeypatch.setattr(cr, "guess", lambda P, X: belief["p"][:len(X)])
    c = cr.ClipReward(tmp_path, 3); no = np.zeros(3, bool)
    def step(p, killed=no, fin=no, wild=no, live=~no): belief["p"] = np.asarray(p, float); return c.tick(np.zeros((3, 1)), np.ones((3, 2)), np.asarray(killed), np.asarray(live), np.asarray(fin), np.asarray(wild))
    for _ in range(cr.W): assert (step([1, 1, 1]) == 0).all()  # nothing before it has seen a whole window
    return c, step


def test_pays_only_what_is_new(look):
    c, step = look; a = [step([p] * 3)[0] for p in (.3, .725, .6, .95, 1., .2, 1.)]
    np.testing.assert_allclose(a, [0, .5, 0, .5, 0, 0, 0], atol=1e-6)


def test_new_round_and_random_play(look):
    c, step = look; assert step([1, 1, 1], wild=[True, False, False]).tolist() == [0, 1, 1]
    assert step([1, 1, 1]).tolist() == [0, 0, 0]  # what random play left behind earns nothing after the handover either
    step([0, 0, 0], fin=[True, False, False]); assert c.best.tolist() == [0, 1, 1] and c.age[0] == 0


def test_fakes(look):
    c, step = look; no = [False] * 3; step([1, 1, .2])
    step([0, 0, 0], killed=[True, False, False])
    for _ in range(cr.LEAD + 2): step([0, 0, 0])
    assert len(c.fakes) == 1  # the first one brought a kill, the third never looked right


def test_guess_learns_and_saves(tmp_path):
    rng = np.random.default_rng(0); X = rng.normal(0, 1, (400, cr.W, len(CH))).astype(np.float32); X[:200, 30:, CH.index("he_stun")] = 1; X[200:, 30:, CH.index("he_stun")] = 0
    P = cr.train(X[:150], X[200:350], epochs=30); p = cr.guess(P, np.concatenate([X[150:200], X[350:]])); assert cr.auc(p, np.arange(100) < 50) > .95


@pytest.mark.skipif(not hasattr(__import__("bfu_sim._sim_core", fromlist=["x"]), "AllenClip"), reason="_sim_core built without AllenClip")
def test_rust_sees_the_same_clips_and_believes_the_same(tmp_path, monkeypatch):
    """Real play, a guesser that believes in half of it: the same frames and windows to the bit, the same pay but for rounding, the same fakes."""
    from allen_bot.clipnet import turned
    from allen_bot.test_wildstart import _env, _kw
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball"); n = 24; rng = np.random.default_rng(5); w = [rng.normal(0, .12, x).astype(np.float32) for x in ((720, 128), (128, 64), (64, 1))]
    np.savez(tmp_path / "guesser.npz", m=np.zeros(720, np.float32), s=np.full(720, 3, np.float32), **{f"w{i}": x for i, x in enumerate(w)}, **{f"b{i}": rng.normal(0, .1, x.shape[1]).astype(np.float32) for i, x in enumerate(w)})
    monkeypatch.setenv("ALLEN_FAST_CLIP", "0"); a = cr.ClipReward(tmp_path, n); monkeypatch.setenv("ALLEN_FAST_CLIP", "1"); b = cr.ClipReward(tmp_path, n); assert a.core is None and b.core is not None
    seen = dict(paid=0, full=0, kills=0, rounds=0); env = _env("mickbot", n, bias={"time": 1.0}, **{**_kw(), "wild_starts": .6}); m = np.zeros((n, 4), np.int64)

    def pay(stats, obs, up, alive_now, live, wh, fin):
        killed = ((stats[:, 0, 0] > 0) | (rng.random(n) < .004)) & live; wild = env.wild.left > 0; x, y = (c.tick(obs, wh, killed, live, fin, wild) for c in (a, b)); np.testing.assert_allclose(x, y, atol=2e-5)
        buf, age, best, wait = b.core.state(); assert buf.tobytes() == a.buf.tobytes() and age == a.age.tolist() and wait == a.wait.tolist(); np.testing.assert_allclose(best, a.best, atol=2e-5)
        seen["paid"] += (x > 0).sum(); seen["full"] += (a.best == 1).sum(); seen["kills"] += killed.sum(); seen["rounds"] += fin.sum(); return np.zeros((n, 1), np.float32)
    env._bias_pay = pay
    first = a.P
    for t in range(500):
        if t == 200:  # refit has learned something new: both have to go on with it, with what they had paid already
            np.savez(tmp_path / "new.npz", **{**first, **{f"w{i}": rng.normal(0, .12, x.shape).astype(np.float32) for i, x in enumerate(w)}}); os.replace(tmp_path / "new.npz", tmp_path / "guesser.npz")
        new = rng.random(n) < .3; m[new, 0] = rng.integers(0, 53, new.sum()); env.step(m.copy())
        if t % 100 == 99: f, v = b.core.shown(a.buf); assert f.tobytes() == turned(a.buf)[0].reshape(n, -1).tobytes(); np.testing.assert_allclose(v, cr.worth(cr.guess(a.P, a.buf)), atol=2e-5)
    assert a.seen == b.seen and (a.P["w0"] != first["w0"]).all()
    assert len(a.fakes) == len(b.fakes) > 5 and all((x == y).all() for x, y in zip(a.fakes, b.fakes)); print(seen, len(a.fakes)); assert min(seen.values()) > 5
