"""D208: random play before the handover is not learned from, and nothing else changes."""
import numpy as np
import pytest

from allen_bot.menu import MOVES
from allen_bot.test_midstart import _env

KW = dict(recall_feats=True, true_inputs=True, rel_inputs=True, menu=True, seat_flip=0.5)


@pytest.fixture(autouse=True)
def _maps(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")


def _kw():
    import inspect
    from allen_bot.env import AllenVecEnv
    return {k: v for k, v in KW.items() if k in inspect.signature(AllenVecEnv.__init__).parameters}


@pytest.mark.parametrize("opp", ["mickbot", "aimbot:1.0", "net"])
def test_only_what_comes_after_the_handover_counts(opp):
    n = 12; env = _env(opp, n, wild_starts=0.5, **_kw()); stand = np.zeros((n, 4), np.int64); stand[:, 0] = 16
    ran = after = 0; moved = {"wild": [], "own": []}
    for _ in range(500):
        wild = env.wild.left > 0; pos = env.obs[:, :2, :2].copy()
        _, r, term, _, mask = env.step(stand)
        assert not mask[wild].any() and not r[wild].any()
        ok = ~env.ended; d = np.abs(env.obs[:, :2, :2] - pos).sum(-1)
        moved["wild"] += list(d[wild & ok].reshape(-1, 2)); moved["own"] += list(d[~wild & ok & mask].reshape(-1, 2))
        ran += wild.sum(); after += (mask & env.wild.on).sum()
    kinds = {x["mid"] for x in env.pop_infos()}
    assert ran > 300 and after > 300 and "" in kinds and "wild" in kinds
    w, o = np.array(moved["wild"]), np.array(moved["own"])
    assert (w > 1e-4).mean(0).min() > 0.4  # both walk about before the handover, although our net says stand
    assert (o[:, 0] > 1e-4).mean() < 0.3   # and stands as told after it (a push or a moving floor aside)


def test_off_is_the_same_game():
    """A share so small that no round is drawn plays bit for bit like the option left out."""
    a, b = (_env("mickbot", 8, **kw, **_kw()) for kw in ({}, {"wild_starts": 1e-12})); rng = np.random.default_rng(0)
    for _ in range(200):
        m = np.zeros((8, 4), np.int64); m[:, 0] = rng.integers(0, len(MOVES), 8); x, y = a.step(m.copy()), b.step(m.copy())
        assert all(np.array_equal(p, q, equal_nan=True) if p.dtype.kind == "f" else np.array_equal(p, q) for p, q in zip(x, y))


def test_random_pay_has_no_trick_in_it():
    from allen_bot.env import BIASES
    from allen_bot.randpay import CAP, DECK, EVENTS, LEAN, draw, temper
    assert set(EVENTS) <= set(BIASES) and not {"combo", "back_kill", "disc_kill", "slash_kill"} & set(EVENTS)
    assert all(set(v) <= {*EVENTS, "walk"} for v in LEAN.values()) and all(x in LEAN for t in DECK for x in t.split())
    seeds = range(1, 200); assert all(draw(s) == draw(s) for s in seeds) and [temper(s) for s in (1, 2, 3)] == ["patient wall", "free", "pushy thrower"]
    seen = {}
    for s in seeds:
        base, b = draw(s); assert base["kill"] > 0 >= base["death"] and b["cap"] == round(CAP * base["kill"], 3)
        for k, v in {**b, "walk": base["walk"]}.items():
            seen.setdefault(k, set()).add(np.sign(v))
        for x in temper(s).split():
            assert all(np.sign(b[k] if k != "walk" else base["walk"]) == v for k, v in LEAN.get(x, {}).items())
    assert seen.pop("miss") == {-1} and "miss" not in draw(25)[1] and "miss" in draw(26)[1]
    assert all({-1, 1} <= seen[k] for k in (*EVENTS, "walk"))  # some bots like it, others don't


def test_events_against_the_state_of_the_game():
    """Every event once more from the raw obs by hand, on real rounds; wall and hide also have to happen and not happen."""
    from allen_bot.aimbot import P_VEL
    from allen_bot.events import ONCE, RATES
    n = 24; env = _env("aimbot:1.0", n, bias={k: 1.0 for k in (*RATES, *ONCE)}, **_kw()); rng = np.random.default_rng(2); got = {}; real = env.events.look; m = np.zeros((n, 4), np.int64)
    env.events.look = lambda *a: (lambda o: ([got.setdefault(k, []).append(v.copy()) for k, v in o.items()], got.setdefault("obs", []).append(a[0].copy()), o)[-1])(real(*a))
    for t in range(400):  # every plan is kept for 8 decisions, so that a held button charges
        if t % 8 == 0: m[:, 0] = rng.choice([16, 17, 25, 33, 51, 51, 52, *range(16)], n)
        env.step(m.copy())
    o = np.stack(got.pop("obs")); g = {k: np.stack(v) for k, v in got.items()}
    cut = o[:, :, 0, 10] > 0.5; done = cut[:-1] & ~cut[1:]; x = g["miss"][1:]
    assert not (x & ~done).any() and 0.05 < x.sum() / done.sum() <= 1, (x.sum(), done.sum())
    assert not (x & (o[:-1, :, 1, 11] > 0.5)).any()  # he was stunned while it lasted: that one hit
    assert set(g) == {*RATES, *ONCE} and all(0 < v.mean() < 1 for k, v in g.items() if k != "time"), {k: v.mean() for k, v in g.items()}
    assert (g["empty"] == (o[:, :, 0, 6] < 0.5)).all() and (g["still"] == (np.hypot(o[:, :, 0, 2], o[:, :, 0, 3]) * P_VEL < 1)).all()
    atk = o[:, :, 1, 9:11] > 0.5; ends = (atk[:-1] & ~atk[1:]).any(-1); w = g["whiff"][1:]
    assert not (w & ~ends).any() and not (w & (o[1:, :, 0, 11] > 0.5) & (o[:-1, :, 0, 11] > 0.5)).any() and 0.02 < w.sum() / ends.sum() < 0.98


def test_hide_is_a_wall_between_the_two():
    from allen_bot.events import Events
    from allen_bot.physics import ArenaWalls
    sq = {"solid_walls": [{"type": "polygon", "vertices": [{"x": x, "y": y} for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]}]}
    ev = Events(4, np.array([[20, 20], [20, 20]]), np.zeros((2, 2)), [ArenaWalls.from_map_info(sq), ArenaWalls.from_map_info({"solid_walls": []})])
    p = np.array([[-5, 0], [-5, 3], [-5, 0], [-5, 0]], np.float32); q = np.array([[5, 0.2], [5, 3], [-2, 0], [5, 0.2]], np.float32)
    assert ev.blocked(p, q, np.array([0, 0, 0, 1])).tolist() == [True, False, False, False]


def test_no_event_brings_more_than_the_cap_in_a_round():
    from allen_bot import env as E
    n = 12; env = _env("mickbot", n, bias={"time": 1.0, "still": -2.0, "cap": 0.3}, **_kw()); real = E.AllenVecEnv._bias_pay; tot = np.zeros(n); rounds = []; tick = []
    def pay(*a):
        x = real(env, *a); tot[:] += x[:, 0]; fin = a[-1]; tick.append(np.abs(x).max()); rounds.extend(tot[fin]); tot[fin] = 0; return x
    env._bias_pay = pay; m = np.zeros((n, 4), np.int64); m[:, 0] = 16
    for _ in range(600): env.step(m)
    assert len(rounds) > 10 and max(tick) < 0.06 and -0.301 <= min(rounds) and max(rounds) <= 0.301 and max(np.abs(v).max() for v in env._paid.values()) <= 0.3 + 1e-6


def test_a_price_on_dashes_has_no_cap():
    from allen_bot import env as E
    n = 8; env = _env("juker", n, bias={"dash": -0.2, "cap": 0.3}, **_kw()); real = E.AllenVecEnv._bias_pay; tot = np.zeros(n); worst = [0.0]
    def pay(*a):
        x = real(env, *a); tot[:] += x[:, 0]; worst[0] = min(worst[0], tot.min()); tot[a[-1]] = 0; return x
    env._bias_pay = pay; m = np.zeros((n, 4), np.int64)
    for t in range(300): m[:, 0] = 17 + t // 40 % 8; env.step(m.copy())
    assert worst[0] < -0.35


def test_a_kill_or_a_parry_is_no_miss():
    from allen_bot.events import Events
    from allen_bot.physics import ArenaWalls
    def slash(hit_at=None, stun_at=None):
        ev = Events(1, np.array([[20, 20]]), np.zeros((1, 2)), [ArenaWalls.from_map_info({"solid_walls": []})]); out = 0
        for t in range(12):
            o = np.zeros((1, 2, 269), np.float32); o[0, 0, 10] = 3 <= t < 8; o[0, 1, 11] = t == stun_at; out += int(ev.look(o, np.zeros(1, int), (), np.array([t == hit_at]))["miss"][0])
        return out
    assert (slash(), slash(hit_at=5), slash(stun_at=4), slash(hit_at=1)) == (1, 0, 0, 1)


def test_the_random_pay_fades_out():
    pay = {}
    for scale in (1.0, 0.25, 0.0):
        env = _env("juker", 8, bias={"time": 1.0, "cap": 0.3, "fade": 1}, **_kw()); env.shaping_scale = scale; m = np.zeros((8, 4), np.int64); from allen_bot import env as E; real = E.AllenVecEnv._bias_pay; x = []
        env._bias_pay = lambda *a: (x.append(real(env, *a)), x[-1])[1]
        for _ in range(30): env.step(m)
        pay[scale] = np.stack(x)
    assert pay[1.0].max() > 0 and np.allclose(pay[0.25], pay[1.0] / 4) and not pay[0.0].any()


def test_walking_up_can_cost():
    r = {}
    for w in (0.1, -0.1, 0.0):
        from allen_bot.reward import RewardCfg
        env = _env("juker", 8, reward_cfg=RewardCfg(kill=0., win=0., death=0., unarmed_death=0., throw_cost=0., parry=0., w_armed=0., w_aim=0., w_danger=0., w_nav=w), **_kw()); m = np.zeros((8, 4), np.int64)
        r[w] = np.stack([env.step(m)[1] for _ in range(60)])
    up, down = r[0.1] - r[0.0], r[-0.1] - r[0.0]  # what the live zone pays is in all three
    assert np.abs(up).max() > 1e-4 and np.allclose(up, -down, atol=1e-6)


def test_stun_pays_once_per_stun():
    from allen_bot import env as E
    n = 24; env = _env("aimbot:1.0", n, bias={"stun": 1.0}, **_kw()); rng = np.random.default_rng(1); seen = 0; got = []; real = E.AllenVecEnv._bias_pay
    env._bias_pay = lambda *a: (got.append(real(env, *a)), got[-1])[1]
    prev = np.zeros(n, bool)
    for _ in range(400):
        m = np.zeros((n, 4), np.int64); m[:, 0] = np.where(rng.random(n) < 0.3, 17, 0); env.step(m)  # run and dash straight at him
        now = env.obs[:, 0, 14 + 12] > 0.5; seen += (now & ~prev & ~env.ended).sum(); prev = now & ~env.ended
    pay = sum(g.sum() for g in got)
    assert seen >= 5 and 0.7 * seen <= pay <= 1.5 * seen, (seen, pay)  # `seen` looks once a decision, the pay at every tick
