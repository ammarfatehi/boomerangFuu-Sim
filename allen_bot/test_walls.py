"""D263: the pay for kills made from behind a wall with an opening close by."""
import numpy as np
import pytest

from allen_bot import walltab as W


def _room(walls):
    """an empty room of 10 x 10 with straight walls (x0, y0, x1, y1)"""
    a = np.array([w[:2] for w in walls], np.float32); return dict(wh=[10.0, 10.0], center=[0.0, 0.0], solid_walls=[], lethal_hazards=[]), a, np.array([w[2:] for w in walls], np.float32) - a


def _table(walls):
    i, a, e = _room(walls); t = W.WallTable.__new__(W.WallTable); m = W.Map(i, a, e); t.T, t.x0, t.n = [W.build(i, a, e, "cpu")], np.array([m.x0]), np.array([m.cells]); return t


BORDER = [(-5, -5, 5, -5), (5, -5, 5, 5), (5, 5, -5, 5), (-5, 5, -5, -5)]


def test_how_far_to_the_opening():
    t = _table([*BORDER, (0, -5, 0, 2)]); at = lambda kind, p, q: float(t.walk(kind, [0], np.array([p], np.float32), np.array([q], np.float32))[0])  # one wall from the bottom, open above 2
    assert at("slash", (1.2, -3), (3.2, -3)) == 0 and at("throw", (1.2, -3), (4.2, 3)) == 0  # nothing between
    assert at("slash", (1.2, -3), (4.4, 1)) > 1  # nothing between, but too far for a slash
    near, deep = at("slash", (-.7, 1), (.7, 1)), at("slash", (-.7, -4), (.7, -4)); assert 1 < near < 2.6 and 10 < deep < 11.5  # by hand: up 1.5 to see him past the end of the wall; up 6.5, across 1 and 3.2 down until he is in reach
    assert at("throw", (-.7, -4), (.7, -4)) > at("throw", (-.7, -4), (4, 3)) + 1  # a clear throw at someone out in the open comes sooner
    shut = _table([*BORDER, (0, -5, 0, 5)]); assert shut.walk("slash", [0], np.array([[-.7, 0]], np.float32), np.array([[.7, 0]], np.float32))[0] == 12  # no way at all


class _Fake:
    def __init__(self, *a): pass

    def walk(self, kind, arena, p, q): return np.full(len(p), self.far, np.float32)


@pytest.fixture
def sand(monkeypatch):
    monkeypatch.setattr(W, "WallTable", _Fake); w = type("w", (), dict(seg_a=np.array([[0.0, -50.0]]), seg_dir=np.array([[0.0, 1.0]]), seg_len=np.array([100.0]))); return W.Sandwich(3, [None], [None], [w])  # one long wall at x = 0


def test_what_a_look_counts(sand):
    one = lambda walk, me, he: (setattr(sand.tab, "far", walk), sand.look(np.zeros(1, int), np.array([[me, 0]], np.float32), np.array([[he, 0]], np.float32))[0].tolist())[1]
    assert one(3, -1, 2) == [1, 1, 1] and one(3, 1, 2) == [0, 0, 0]  # a wall between, or none
    assert one(5, -1, 2) == [.5, .75, 1] and one(8, -1, 2) == [0, 0, 1]  # the way round: a slash fades out at 6, a throw at 8
    np.testing.assert_allclose(one(3, -3, 2), .5, atol=1e-5); assert one(3, -4.5, .6) == [0, 0, 0] and one(3, -.6, 9) == [1, 1, 1]  # I must be near it, he need not


def test_one_second_of_the_last_two_is_enough(sand):
    live = np.array([True, True, False])
    for i in range(100): sand.add(np.ones((3, 3), np.float32) * np.array([[i < 55], [i >= 70], [True]]), live)
    np.testing.assert_allclose(sand.share()[:, 0], [.5, 1, 0]); assert sand.last().tolist() == [False, True, False]  # 15 of the last 60 looks, 30, a round that was not on
    sand.reset(np.array([False, True, False])); assert sand.share()[:, 0].tolist() == [.5, 0, 0]


def test_the_env_pays_the_right_kill(monkeypatch):
    monkeypatch.setattr(W, "WallTable", _Fake); monkeypatch.setenv("ALLEN_ARENAS", "rooms,square"); from allen_bot.env import AllenVecEnv
    b = dict(wall_slash=100.0, wall_far=10.0, wall_close=1.0); e = AllenVecEnv(num_envs=9, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, bias=b); on, fin = np.ones(9, bool), np.zeros(9, bool); wh = np.full((9, 2), 20.0, np.float32); up = np.ones((9, 6), bool)
    e.sand.ring[:] = 0; e.sand.ring[:, :15] = [1, .5, 1]; e.sand.i = 20; e.sand.ring[6, 19, 2] = 1e-6; e._apart[:, 0] = [3, 5, 6, 3.5, 3.5, 9, 9, 3, 3]; e._was_back[:, 0] = [0, 0, 0, 0, 1, 0, 0, 0, 0]
    stats = np.zeros((9, 6, 32), np.float32); stats[:, 0, 0] = 1; stats[0, 1, 6] = 1; stats[1:7, 1, 5] = 1; stats[7, 1, 3] = 1; stats[8, 0, 0], stats[8, 1, 6] = 0, 1
    # slash; disc from 5, 6, 3.5; the disc was coming back; from 9; from 9 with a wall still between; the map; not my kill
    np.testing.assert_allclose(e._bias_pay(stats, np.zeros_like(e.obs), up, np.ones((9, 1), bool), on, wh, fin)[:, 0], [50, .25 * (5 + .4), 2.5, .25, 0, 2.5, 5, 0, 0], atol=1e-3)
    e.sand.ring[:] = 0; e.sand.ring[:, :15] = 1; e.sand.i = 20; e._apart[:, 0] = 5; e._was_back[:, 0] = np.arange(9) == 4; extra = np.zeros((9, 6, 7)); extra[[1, 4, 7, 8], 0, 6] = 1; extra[2, 1, 6] = 1  # it had bounced: 1, 4 (coming back), 7 (the map), 8 (not my kill); 2: his did
    vec, e.bias = e.vec, dict(wall_bank=1.0); e.vec = type("v", (), dict(get_tick_extra=lambda s: extra, get_arena_indices=lambda s: vec.get_arena_indices()))()
    np.testing.assert_allclose(e._bias_pay(stats, np.zeros_like(e.obs), up, np.ones((9, 1), bool), on, wh, fin)[:, 0], [0, .75, 0, 0, 0, 0, 0, 0, 0], atol=1e-6); e.vec = vec
    e._bias_pay(np.zeros_like(stats), np.zeros_like(e.obs), up, np.ones((9, 1), bool), on, wh, ~fin); assert not e.sand.ring.any()  # a new round starts from nothing


def test_a_missing_table_stops_the_run(monkeypatch, tmp_path):
    monkeypatch.setenv("ALLEN_CACHE", str(tmp_path)); monkeypatch.delenv("ALLEN_WALL_BUILD", raising=False); i, a, e = _room(BORDER); w = type("w", (), dict(seg_a=a, seg_dir=e / 10, seg_len=np.full(4, 10.0)))
    with pytest.raises(SystemExit, match="not there yet"): W.WallTable([i], [i["wh"]], [w])
    monkeypatch.setenv("ALLEN_WALL_BUILD", "1"); t = W.WallTable([i], [i["wh"]], [w]); monkeypatch.delenv("ALLEN_WALL_BUILD"); assert np.array_equal(W.WallTable([i], [i["wh"]], [w]).T[0], t.T[0])  # built once, then read
