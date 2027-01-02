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
    e.sand.ring[:] = 0; e.sand.ring[:, :15] = 1; e.sand.i = 20; e._apart[:, 0] = 5; e._was_back[:, 0] = np.arange(9) == 4; extra = np.zeros((9, 6, 8)); extra[[1, 4, 7, 8], 0, 6] = 1; extra[2, 1, 6] = 1  # it had bounced: 1, 4 (coming back), 7 (the map), 8 (not my kill); 2: his did
    vec, e.bias = e.vec, dict(wall_bank=1.0); e.vec = type("v", (), dict(get_tick_extra=lambda s: extra, get_arena_indices=lambda s: vec.get_arena_indices()))()
    np.testing.assert_allclose(e._bias_pay(stats, np.zeros_like(e.obs), up, np.ones((9, 1), bool), on, wh, fin)[:, 0], [0, .75, 0, 0, 0, 0, 0, 0, 0], atol=1e-6); e.vec = vec
    e._bias_pay(np.zeros_like(stats), np.zeros_like(e.obs), up, np.ones((9, 1), bool), on, wh, ~fin); assert not e.sand.ring.any()  # a new round starts from nothing


def test_each_box_pays_its_own_kill_only(monkeypatch):
    monkeypatch.setattr(W, "WallTable", _Fake); monkeypatch.setenv("ALLEN_ARENAS", "rooms,square"); from allen_bot import env as E; from allen_bot.env import BOXES, AllenVecEnv
    assert len(BOXES) == 28; n = 12; e = AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, bias={BOXES[0]: 1.0}); wh = np.full((n, 2), 20.0, np.float32); up = np.ones((n, 6), bool); vec = e.vec
    #  0 slash 3 | direct: 1 from 7, 2 from 3 | bounced: 3 from 7, 4 from 3 | recalled: 5 from 7, 6 from 3 (it bounced before) | map: 7 far, 8 close by the zone | 9 his kill | 10 direct from 5 | 11 slash, no kill of mine
    dist = [3, 7, 3, 7, 3, 7, 3, 7, 3, 3, 5, 3]; col = [6, 5, 5, 5, 5, 5, 5, 3, 4, 6, 5, 6]; stats = np.zeros((n, 6, 32), np.float32); stats[:, 0, 0] = 1; stats[[9, 11], 0, 0] = 0; stats[np.arange(n), 1, col] = 1
    extra, clocks = np.zeros((n, 6, 8)), np.zeros((n, 6, 6)); extra[[3, 4, 6], 0, 6] = 1; e.vec = type("v", (), dict(get_tick_extra=lambda s: extra, get_arena_indices=lambda s: vec.get_arena_indices(), get_clocks=lambda s: clocks))()
    def pays(k, share, ago=0):
        e._pull_ago[:, 0] = ago
        e.bias = {k: 1.0}; e.sand.ring[:] = 0; e.sand.ring[:, :int(30 * share)] = 1; e.sand.i = 40; e._apart[:, 0] = dist; e._was_back[:, 0] = np.isin(np.arange(n), (5, 6))
        x = e._bias_pay(stats, np.zeros_like(e.obs), up, np.ones((n, 1), bool), np.ones(n, bool), wh, np.zeros(n, bool))[:, 0]; return {i: round(float(v), 3) for i, v in enumerate(x) if v}
    want = dict(slash_far={}, slash_close={0: 1}, direct_far={1: 1, 10: .5}, direct_close={2: 1, 10: .4}, bounce_far={3: 1}, bounce_close={4: 1}, recall_far={5: 1}, recall_close={6: 1}, map_far={7: 1}, map_close={8: 1})
    for k, w in want.items():
        assert pays(f"box_{k}_open", 0) == w and pays(f"box_{k}_wall", 1) == w  # in the open it asks for nothing; the wall for a full second
        assert pays(f"box_{k}_wall", 0) == ({} if k.split("_")[0] in ("slash", "direct") else {i: round(.3 * v, 3) for i, v in w.items()})
    for k in ("recall_far", "recall_close"):  # D297: it flew back by itself, or was pulled too long ago: no pay, though it still counts as such a kill for the map of the styles
        assert pays(f"box_{k}_open", 0, E.PULLED) == want[k] and not pays(f"box_{k}_open", 0, E.PULLED + 1) and e.kill_box[0]["recall"].sum() == 2 and not e.by_button.any()
        r = k.replace("recall", "return")  # row 217: the other box pays for just those, and for nothing the button brought
        assert pays(f"box_{r}_open", 0, E.PULLED + 1) == pays(f"box_{r}_wall", 1, E.PULLED + 1) == want[k] and not pays(f"box_{r}_open", 0, E.PULLED)
    e.bias = dict(box_recall_far_open=1.0); e._pull_ago[:] = 50; clocks[:, 0, 3] = np.linspace(0, .11, n); live, fin = np.arange(n) != 11, np.arange(n) == 10
    e._bias_pay(np.zeros_like(stats), np.zeros_like(e.obs), up, np.ones((n, 1), bool), live, wh, fin); np.testing.assert_array_equal(e._pull_ago[:, 0], [51] * 6 + [0] * 4 + [99, 50])  # .0543 of the charge is .22 s; a new round starts from nothing; who waits stays as he was
    # a map kill began where the clashes began: up close behind a wall, though he falls 7 away in the open
    e.bias = dict(box_map_close_wall=1.0); e._clash[:] = 1e6; e._apart[:, 0] = 2; e.sand.ring[:] = 1; e.sand.i = 40; none = np.zeros_like(stats); on, no = np.ones(n, bool), np.zeros(n, bool)
    def step(s, f=no, clash=False):
        o = np.zeros_like(e.obs); o[[7, 9], 1, 11] = clash; return e._bias_pay(s, o, up, np.ones((n, 1), bool), on, wh, f)[:, 0]
    assert not step(none, clash=True).any(); e._apart[:, 0] = 5; e.sand.ring[:] = 0
    for _ in range(40): step(none)
    step(none, clash=True); e._apart[:, 0] = 7; e.sand.ring[:] = 0; x = step(stats); np.testing.assert_allclose([x[7], x[8]], [1, 0], atol=1e-6)  # the second clash belongs to the first; 8 had none and is far
    for _ in range(E.THROWN): step(none)
    e._apart[:, 0] = 7; assert not step(stats).any()  # too long ago
    step(none, clash=True); step(none, on); assert (e._clash >= 1e6).all()  # a new round
    e.vec = vec


def test_the_rarer_a_kind_of_kill_the_more_it_pays(monkeypatch):
    """D284: and all kills together bring what they brought without it, whatever he does."""
    monkeypatch.setattr(W, "WallTable", _Fake); monkeypatch.setenv("ALLEN_ARENAS", "rooms,square"); from allen_bot.env import VARY, AllenVecEnv; monkeypatch.setattr(_Fake, "far", 1.0, raising=False)
    make = lambda n=6, **b: AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, bias=b); n = 6; e = make(vary=.4); wh = np.full((n, 2), 20.0, np.float32); up = np.ones((n, 6), bool); vec = e.vec
    extra = np.zeros((n, 6, 8)); extra[2, 0, 6] = 1; e.vec = type("v", (), dict(get_tick_extra=lambda s: extra, get_arena_indices=lambda s: vec.get_arena_indices(), get_clocks=lambda s: np.ones((n, 6, 6))))(); e._pull_ago[:] = 0
    full = np.zeros((n, 6, 32), np.float32); full[:, 0, 0] = 1; full[5, 0, 0] = 0; full[np.arange(n), 1, [6, 5, 5, 5, 3, 6]] = 1  # slash, direct, bounced, recalled, the map, and one that is his
    def pays(who):
        s = np.zeros_like(full); s[who] = full[who]; e._was_back[:, 0] = np.arange(n) == 3
        return e._bias_pay(s, np.zeros_like(e.obs), up, np.ones((n, 1), bool), np.ones(n, bool), wh, np.zeros(n, bool))[:, 0]
    np.testing.assert_allclose(pays(range(6)), 0, atol=1e-6)  # all as common: no difference
    e._ways[:] = [80, 15, 0, 1, 4]; x = pays(range(6)); p = np.array([80, 15, 0, 1, 4]) / 100
    assert x[0] < x[1] < x[4] and x[4] == x[3] == x[2] and .8 < x[2] < 1.2 and -.4 < x[0] < 0 and x[5] == 0; np.testing.assert_allclose(p @ x[:5], 0, atol=1e-6)
    rng = np.random.default_rng(0); got = [pays([rng.choice(5, p=[.7, .2, .02, .03, .05])]).sum() for _ in range(6000)]; assert abs(np.mean(got[1000:])) < .02; np.testing.assert_allclose(e._ways / e._ways.sum(), [.7, .2, .02, .03, .05], atol=.06)
    for q in rng.dirichlet(np.ones(5) * .3, 300): e._ways[:] = q * 500; assert .4 * e.worth().min() > -.4  # with the 1 of the kill itself it stays above .5
    e.shaping_scale = 0.0; e.bias["fade"] = 1.0; e._ways[:] = [80, 15, 0, 1, 4]; assert not pays(range(6)).any()
    for bad in (dict(vary=.5), dict(vary=.4, cap=1)):
        with pytest.raises(ValueError, match="vary"): make(2, **bad)
    a, b = make(6), make(6, vary=.4); rng = np.random.default_rng(1)  # the game itself is the same, and the pay differs at a kill only
    for _ in range(600):
        act = np.stack([rng.integers(0, 17, 6), np.zeros(6, int), rng.integers(0, 2, 6), rng.random(6) < .1], 1).astype(np.int64); d = b.step(act)[1] - a.step(act)[1]; np.testing.assert_array_equal(a.obs, b.obs); assert (np.abs(d) < 1.3).all()


@pytest.mark.parametrize("key", ["pace_many", "pace_few"])
def test_a_dash_pays_at_once_and_is_taken_back_with_the_round(monkeypatch, key):
    """D281: pace_now moves the pay, it adds none: over a round it always comes to the same, however often he dashes."""
    monkeypatch.setattr(W, "WallTable", _Fake); monkeypatch.setenv("ALLEN_ARENAS", "rooms,square"); from allen_bot.env import AllenVecEnv
    monkeypatch.setattr(_Fake, "far", 1.0, raising=False); n = 12; make = lambda **k: AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, bias={"box_slash_close_open": .9, key: 1, **k}); a, b = make(), make(pace_now=.4); rng = np.random.default_rng(0)
    g, total, k, done, dashed = b.cfg.gamma, np.zeros(n), np.zeros(n, int), [], []
    for t in range(900):
        act = np.stack([rng.integers(0, 17, n), np.zeros(n, int), np.zeros(n, int), rng.random(n) < np.arange(n) / n * .2], 1).astype(np.int64)
        if t % 7 == 0: act[:, 2] = 1
        was = b._pace[:, 0].copy(); extra = b.step(act)[1] - a.step(act)[1]; np.testing.assert_array_equal(a.obs, b.obs)
        more = (b._pace[:, 0] > was) & ~b.ended; dashed += list(extra[more & (was < 2)])
        total += g ** k * extra; k += 1
        for e in np.nonzero(b.ended)[0]: done.append(total[e]); total[e], k[e] = 0, 0
    assert len(done) > 8 and len(dashed) > 8; np.testing.assert_allclose(done, 0 if key == "pace_many" else -.4, atol=1e-4)
    assert np.mean(dashed) > .01 if key == "pace_many" else np.mean(dashed) <= 0
    with pytest.raises(ValueError, match="name one of them"): AllenVecEnv(num_envs=2, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, bias={"box_slash_close_open": .9, "pace_now": .4})


@pytest.mark.parametrize("key,dashes,seconds,share", [("pace_many", 10, 20, 1), ("pace_many", 0, 20, 0), ("pace_few", 2, 20, 1), ("pace_few", 20, 20, 0), ("pace_few", 27.5 / 3, 20, .5), ("pace_many", 100, 200, 1), ("pace_few", 1, 1, 1), ("pace_many", 5, 20, .5)])
def test_a_box_kill_pays_by_the_dashes_of_its_round(monkeypatch, key, dashes, seconds, share):
    """D268: the rate counts, not the number, so a long round brings no more; without a kill dashes bring nothing."""
    monkeypatch.setattr(W, "WallTable", _Fake); monkeypatch.setenv("ALLEN_ARENAS", "rooms,square"); from allen_bot.env import AllenVecEnv
    n = 2; e = AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, bias={"box_slash_close_open": .9, key: 1}); wh = np.full((n, 2), 20.0, np.float32); up = np.ones((n, 6), bool); on, no = np.ones(n, bool), np.zeros(n, bool)
    def step(s, f=no):
        e._apart[:, 0] = 3; return e._bias_pay(s, np.zeros_like(e.obs), up, np.ones((n, 1), bool), on, wh, f)[:, 0]
    s = np.zeros((n, 6, 32), np.float32); s[:, 0, 13] = 1; got = 0.0
    e._pace[:] = 0; got += step(s).sum(); assert (e._pace == 1).all()
    e._pace[:] = (dashes, seconds * 60 - 1); assert got == 0
    kill = np.zeros_like(s); kill[0, 0, 0] = 1; kill[0, 1, 6] = 1; x = step(kill, on); np.testing.assert_allclose(x, [.9 * share, 0], atol=2e-3); assert (e._pace == 0).all()
    # D280: the critic reads that share and the dashes so far, in two places that are 0 otherwise, and nothing else of what it reads changes
    e.reset(); e._pace[:] = (dashes, max(seconds * 60, 1)); x = e.privileged_obs().copy(); b, e.bias = e.bias, {}; y = e.privileged_obs(); e.bias = b
    from allen_bot.env import PACE_SLOTS; np.testing.assert_allclose(x[:, PACE_SLOTS], [[share, min(dashes / 20, 2)]] * n, atol=2e-3); assert (y[:, PACE_SLOTS] == 0).all(); np.testing.assert_array_equal(np.delete(x, PACE_SLOTS, 1), np.delete(y, PACE_SLOTS, 1))
    with pytest.raises(ValueError, match="name a box"): AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, bias={key: 1})


def test_a_missing_table_stops_the_run(monkeypatch, tmp_path):
    monkeypatch.setenv("ALLEN_CACHE", str(tmp_path)); monkeypatch.delenv("ALLEN_WALL_BUILD", raising=False); i, a, e = _room(BORDER); w = type("w", (), dict(seg_a=a, seg_dir=e / 10, seg_len=np.full(4, 10.0)))
    with pytest.raises(SystemExit, match="not there yet"): W.WallTable([i], [i["wh"]], [w])
    monkeypatch.setenv("ALLEN_WALL_BUILD", "1"); t = W.WallTable([i], [i["wh"]], [w]); monkeypatch.delenv("ALLEN_WALL_BUILD"); assert np.array_equal(W.WallTable([i], [i["wh"]], [w]).T[0], t.T[0])  # built once, then read
