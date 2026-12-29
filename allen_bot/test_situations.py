"""D211: the grid of terms against real rounds and against made-up moments."""
import numpy as np
import pytest

from allen_bot.randpay import GRID_FROM, draw, options, temper
from allen_bot.situations import GRID, OWN, RATE, SAME, WHAT, WHEN, Situations
from allen_bot.test_midstart import _env
from allen_bot.test_wildstart import _kw


@pytest.fixture(autouse=True)
def _maps(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")


def test_the_grid():
    assert len(set(GRID)) == len(GRID) == len(WHAT) * (len(WHEN) + 1) - len(SAME) and all(a in WHAT and b in WHEN for a, b in SAME)


def _one():
    from allen_bot.physics import ArenaWalls
    box = {"solid_walls": [{"type": "polygon", "vertices": [{"x": x, "y": y} for x, y in ((-9, -9), (-8, -9), (-8, 9), (-9, 9))]}]}
    return Situations(1, np.array([[20, 20]]), np.zeros((1, 2)), [ArenaWalls.from_map_info(box)], start_s=0.0)


def _tick(ev, me=(0, 0), he=(3, 0), rays=None, my=(), his=(), kill=False, want=GRID, empty=(), **kw):
    o = np.zeros((1, 2, 269), np.float32); o[0, :, 233:265] = 1; o[0, :, 6] = 1
    for s, p, f in ((0, me, my), (1, he, his)):
        o[0, s, :2] = np.array(p) / 10
        for k in f: o[0, s, {"dash": 9, "slash": 10, "stun": 11}[k]] = 1
    for k, d in (rays or {}).items(): o[0, 0, 233 + 2 * k] = d / np.hypot(20, 20)
    for x in empty: o[0, x, 6] = 0
    return {k: float(v[0]) for k, v in ev.terms(o, np.zeros(1, int), want, np.array([kill]), np.zeros(1, bool), **kw).items()}


def test_bait_at_the_wall_then_punish():
    """Allen's round in small: I stand at a wall, he dashes and slashes at me and misses, I slash and kill him."""
    ev = _one(); at = dict(me=(-7.4, 0), he=(-4.6, 0), rays={8: .6}); tot = dict.fromkeys(GRID, 0.0)
    script = [{}] * 5 + [dict(his=("dash",))] * 4 + [dict(his=("slash",))] * 5 + [{}] * 12 + [dict(my=("slash",))] * 3 + [dict(my=("slash",), kill=True)]
    for x in script:
        for k, v in _tick(ev, **at, **x).items(): tot[k] += v
    for k in ("kill", "kill@after_his", "kill@wall", "kill@back_wall", "slash@after_his", "his_dash@wall", "his_slash@back_wall"): assert tot[k] == 1, (k, tot[k])
    assert tot["whiff@wall"] == 2 == tot["whiff"] and tot["miss"] == tot["dash"] == tot["hurt"] == tot["kill@far"] == tot["kill@his_wall"] == 0
    assert abs(tot["time@wall"] - len(script) / 60) < 1e-6 and tot["time@far"] == 0


def test_too_late_is_not_after_his():
    ev = _one(); n = 0
    for t in range(60): n += _tick(ev, his=("slash",) if 5 <= t < 10 else (), my=("slash",) if t >= 52 else ())["slash@after_his"]
    assert n == 0


def test_back_wall_is_on_the_far_side_of_him():
    ev = _one(); assert _tick(ev, he=(3, 0), rays={8: 2.0})["time@back_wall"] > 0 and _tick(ev, he=(3, 0), rays={0: 2.0})["time@back_wall"] == 0


def test_in_the_real_game():
    n = 16; env = _env("aimbot:1.0", n, bias={**dict.fromkeys(GRID, 1.0), "grid": 1}, **_kw()); real = env.events.terms; rng = np.random.default_rng(3); T = []; m = np.zeros((n, 4), np.int64)
    env.events.terms = lambda *a: (T.append(real(*a)), T[-1])[1]
    for t in range(300):
        if t % 8 == 0: m[:, 0] = rng.choice([16, 17, 25, 33, 51, 52, *range(16)], n)
        env.step(m.copy())
    g = {k: np.stack([x[k] for x in T]) for k in GRID}
    for k in GRID:  # a situation never adds anything, and splits what it says
        a, _, b = k.partition("@"); assert (g[k] <= g[a] + 1e-7).all(), k
    assert np.allclose(g["time@near"] + g["time@far"] <= g["time"] + 1e-7, True) and (g["still@after_his"] + g["still@lull"] <= g["still"] + 1e-7).all()
    assert sum(g[k].any() for k in GRID) > 180


def test_empty_hand():
    """D214: a punch is no slash, and a disc knocked out of the hand is no throw."""
    W = ("slash", "punch", "throw", "disarmed", "his_disarmed"); ev = _one(); _tick(ev, want=W); r = _tick(ev, want=W, empty=(0,), my=("stun",)); assert r["disarmed"] == 1 and r["throw"] == r["his_disarmed"] == 0
    _tick(ev, want=W, empty=(0,)); r = _tick(ev, want=W, empty=(0,), my=("slash",)); assert r["punch"] == 1 and r["slash"] == 0
    _tick(ev, want=W); r = _tick(ev, want=W, my=("slash",)); assert r["slash"] == 1 and r["punch"] == 0


def test_two_situations_at_once_and_two_seconds():
    W = ("slash@wall@after_his_dash", "slash@wall", "slash@after_his_dash")
    for wait, wall, want in ((60, .6, 1), (60, 5., 0), (150, .6, 0)):  # one second later at a wall; in the open; two and a half seconds later
        ev = _one(); _tick(ev, want=W); _tick(ev, want=W, his=("dash",), rays={8: wall})
        for _ in range(wait): _tick(ev, want=W, rays={8: wall})
        assert _tick(ev, want=W, my=("slash",), rays={8: wall})[W[0]] == want


def test_levers_and_out_of_bounds():
    from allen_bot.situations import valid
    W = ("lever", "his_lever", "crate", "time@his_out", "sunk", "sunk@out"); ev = _one(); ev.lv = np.array([[[0., 1.], [5., 0.]]]); mw = np.zeros((1, 1, 2)); out = np.zeros((1, 2, 11)); out[0, 1, 5] = 1
    go = lambda sw, pb=0, **k: _tick(ev, want=W, dyn=(mw, np.array([sw], float), np.array([[pb]], float)), side=out, sunk=np.array([k.get("s", False)]))
    go([.3, 0]); r = go([.2, 0]); assert r["lever"] == r["his_lever"] == 0 and r["time@his_out"] > 0  # it was hit before the round
    r = go([.5, 0]); assert r["lever"] == 1 and r["his_lever"] == 0; r = go([.4, .5], 1); assert r["his_lever"] == 1 and r["lever"] == 0 and r["crate"] == 1
    r = go([.3, .4], 1, s=True); assert r["sunk"] == 1 and r["sunk@out"] == 0 and r["crate"] == 0
    assert valid("kill@wall@after_whiff") and not any(map(valid, ("kill@wall@wall", "wall", "kill@moon", "kill@wall@near@far")))


def test_all_at_once_is_the_same():
    from allen_bot.situations import GRID2 as GRID
    from allen_bot.tendency import IDX
    a, b = _one(), _one(); at = dict(me=(-7.4, 0), he=(-4.6, 0), rays={8: .6}); script = [{}] * 3 + [dict(his=("dash",))] * 4 + [{}] * 5 + [dict(my=("slash",))] * 3 + [dict(kill=True)]
    for x in script:
        one = _tick(a, **at, **x, want=GRID); o = {}; real = b.terms; b.terms = lambda obs, ar, w, k, p: (o.update(r=real(obs, ar, None, k, p)), {})[1]; _tick(b, **at, **x); b.terms = real; W, T = o["r"]
        for g, (i, j) in zip(GRID, IDX): assert abs(one[g] - (W[0, i] if j < 0 else T[0, i, j])) < 1e-6, g


def test_mixes_are_valid_and_the_env_takes_them():
    seeds = range(GRID_FROM, 200); like = [s for s in seeds if temper(s) == "like Allen"]; used = set()
    assert 0.3 < len(like) / len(seeds) < 0.36
    for s in seeds:
        base, b = draw(s); t = set(b) - {"cap", "fade", "grid"}; assert t <= set(GRID) and len(t) == 6 and base["kill"] > 0 >= base["death"]; used |= t
        assert b["grid"] == b["fade"] == 1 and (s in like) <= (b.get("dash", 0) < 0)
    assert len(used) > 200
    o = options(26).split("--bias ")[1]; env = _env("mickbot", 4, bias={k: float(v) for k, v in (x.split("=") for x in o.split())}, **_kw()); m = np.zeros((4, 4), np.int64)
    for _ in range(40): env.step(m)
    assert set(env._paid) <= set(GRID) and env.grid
    with pytest.raises(ValueError): _env("mickbot", 4, bias={"kill@moon": 1.0, "grid": 1}, **_kw())


def test_a_throw_just_before_we_run_into_each_other():
    """D215: counted at the clash, at most QUICK ticks after the throw, for the one who threw; a hit that stuns only one of us is no clash. bank and bounce are the game's own count."""
    from allen_bot.physics import ArenaWalls
    from allen_bot.situations import LOG, QUICK, Situations
    def play(gap, both=True, seat=0):
        S = Situations(1, np.array([[20, 20]]), np.zeros((1, 2)), [ArenaWalls.from_map_info({"solid_walls": []})], start_s=0.0); n = np.zeros(4)
        for t in range(40):
            o = np.zeros((1, 2, 269), np.float32); log = np.zeros((1, 2, 10), bool); log[0, seat, LOG.index("throw")] = t == 10; log[0, 0, LOG.index("bounce")] = t == 12
            if 10 + gap <= t < 30: o[0, 0, 11] = 1; o[0, 1, 11] = both
            r = S.terms(o, np.zeros(1, int), ["clash", "throw_clash", "his_throw_clash", "bounce"], np.zeros(1, bool), np.zeros(1, bool), log=log); n += [r[k][0] for k in ("clash", "throw_clash", "his_throw_clash", "bounce")]
        return n.tolist()
    assert play(3) == [1, 1, 0, 1] and play(QUICK) == [1, 1, 0, 1] and play(0) == [1, 1, 0, 1] and play(QUICK + 1) == [1, 0, 0, 1] and play(3, seat=1) == [1, 0, 1, 1] and play(3, both=False) == [0, 0, 0, 1]
