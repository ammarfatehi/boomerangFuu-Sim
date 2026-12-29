"""The inputs in Rust (`_sim_core.AllenInputs`, fastinputs.py) are the numpy ones to the last bit, the sign of a zero included: what comes out and what they remember."""
import numpy as np
import pytest

from allen_bot import fastinputs
from allen_bot.features import FeatureExtractor
from allen_bot.recall import RecallTracker

pytestmark = pytest.mark.skipif(not fastinputs.available(), reason="_sim_core built without AllenInputs")
EVENT, ALL = "rooms,maze,enclosed,square,temple,pinball", "rooms,maze,enclosed,square,temple,pinball,island,crate_yard,city_docks,marketplace"


def same(a, b, what, t):
    assert a.shape == b.shape and a.dtype == b.dtype, f"{what}: {a.shape} {a.dtype} / {b.shape} {b.dtype}"
    if a.tobytes() != b.tobytes():
        x, y = (np.ascontiguousarray(v).reshape(-1).view(np.uint8).reshape(a.size, -1) for v in (a, b))
        bad = np.nonzero((x != y).any(1))[0]
        i = np.unravel_index(bad[0], a.shape)
        raise AssertionError(f"decision {t}: {what}: {bad.size} of {a.size} differ, first at {[int(q) for q in i]}: numpy {a[i]!r}, Rust {b[i]!r}; columns {sorted(set((bad % a.shape[-1]).tolist()))[:12]}")


def state(fe, rec):
    """What they remember, by name. Not what is worked out anew at every look."""
    out = {f"fe.{k}": v for k, v in vars(fe).items() if isinstance(v, np.ndarray) and k not in ("raw", "rec_out")}
    if fe.fix is not None:
        out.update({f"fix.{k}": v for k, v in vars(fe.fix).items() if isinstance(v, np.ndarray) and k != "me"})
        out.update({f"dashes.{k}": v for k, v in vars(fe.fix.dashes).items() if isinstance(v, np.ndarray)})
    if rec is not None:
        out.update({f"rec.{k}": v for k, v in vars(rec).items() if isinstance(v, np.ndarray)})
    return out


def shadow(fe, rec, monkeypatch, n):
    """Every question to fe is put to a numpy twin too. With fix the twin's tracker goes along."""
    twin, its = FeatureExtractor(fe.M, frame_skip=2, oob=True, fix=fe.fix is not None), RecallTracker(fe.M, 2 / 60) if rec is not None else None
    for k, v in state(fe, rec).items():  # the env has asked once already
        o, name = {"fe": twin, "fix": twin.fix, "dashes": getattr(twin.fix, "dashes", None), "rec": its}[k.split(".")[0]], k.split(".")[1]
        setattr(o, name, v.copy())
    ask, reset = fe.transform, rec.reset if rec is not None else None
    if rec is not None:
        monkeypatch.setattr(rec, "reset", lambda m=None: (its.reset(m), reset(m))[1])

    if fe.fix is not None:  # how often the rare parts are reached
        d = twin.fix.dashes
        catch, began, clash = d.catch, d._began, twin.fix._clash

        def count(name, f, hit):
            def g(*a):
                x = f(*a)
                n[name] = n.get(name, 0) + int(hit(x, a))
                return x
            return g
        d.catch = count("own disc", catch, lambda x, a: x is not None)
        d._began = count("began", began, lambda x, a: a[1].any())
        twin.fix._clash = count("clash", clash, lambda x, a: x.any())

    def both(obs, wh, **k):
        a = twin.transform(np.array(obs), wh, **{**k, "recall": its if k.get("recall") is not None else None})
        b = ask(obs, wh, **k)
        t = n["t"] = n["t"] + 1
        for x, y in zip(state(twin, its).items(), state(fe, rec).items()):
            assert x[0] == y[0]
            same(x[1], y[1], x[0], t)
        same(a, b, "inputs", t)
        same(twin.raw, fe.raw, "raw", t)
        if fe.fix is not None:
            same(twin.can_slash, fe.can_slash, "can_slash", t), same(twin.can_throw, fe.can_throw, "can_throw", t)
            if rec is not None:
                same(twin.rec_out, fe.rec_out, "recall inputs", t)
            n["dash"] += int(twin.fix.dashes.dash.sum())
            n["hit"] += int((twin.fix.stun_left > 0).sum())
            n["parry"] += int(twin.fix.parried.sum())
        n["disc"] += int((b[:, 326 + 15:770:37] > 0).sum())
        return b
    monkeypatch.setattr(fe, "transform", both)
    return twin


@pytest.mark.parametrize("arenas,players,seed", [(EVENT, 2, 1), (EVENT, 2, 2), (ALL, 2, 3), (ALL, 4, 4)])
def test_the_same_bits_in_real_play(monkeypatch, arenas, players, seed):
    """Everybody presses at random (many dashes, parries, crashes, recalls) or plays the scripted bots; ours with the corrected inputs, and the same seats with the older ones."""
    monkeypatch.setenv("ALLEN_ARENAS", arenas)
    from allen_bot.env import AllenVecEnv
    from allen_bot.menu import MOVES, N_MOVES
    hits = [i for i, m in enumerate(MOVES) if m[0] == "slash"]
    L = 2 if seed != 2 else 1
    env = AllenVecEnv(num_envs=32, learner_seats=L, active_players=players, seed=seed, oob_feats=True, path_feats=True, grid_feats=True, recall_feats=True, menu=True,
                      true_inputs=True, opp_mix=(1, 0, 0) if players == 2 else (.4, .3, .3))
    assert env.fe.fast is not None
    n, old_n = (dict(t=0, disc=0, dash=0, hit=0, parry=0) for _ in range(2))
    shadow(env.fe, env.rec, monkeypatch, n)
    M = env.N * players
    old = fastinputs.attach(FeatureExtractor(M, oob=True), walls=env.arena_walls)
    assert old.fast is not None
    shadow(old, None, monkeypatch, old_n)
    recs = RecallTracker(M, 2 / 60), fastinputs.attach_recall(RecallTracker(M, 2 / 60))
    rng = np.random.default_rng(seed)
    a = np.zeros((env.num_agents, 4), np.int64)
    for t in range(330):
        new = rng.random(env.num_agents) < 0.35
        a[new, 0] = rng.integers(0, N_MOVES, int(new.sum()))
        a[rng.random(env.num_agents) < 0.15, 0] = N_MOVES - 1
        e = env.obs[:, :L, 14:16] * env.arena_wh[env.get_arena_indices()][:, None]
        near = (np.linalg.norm(e, axis=-1) < 5).reshape(-1) & (rng.random(env.num_agents) < 0.3)
        a[near, 0] = rng.choice(hits, int(near.sum()))  # who is close swings at the other: crashes and parries
        env.step(a)
        ai, seats = np.repeat(env.get_arena_indices(), players), slice(0, players)
        alive = env.seat_alive[:, seats].reshape(-1) & (rng.random(M) < 0.98)
        raw, reset, wh = env.obs[:, seats].reshape(M, -1), np.repeat(env.ended, players), env.arena_wh[ai]
        old.transform(raw, wh, alive_mask=alive, reset_mask=reset, arena_walls=env.arena_walls, arena_indices=ai, arena_centers=env.arena_centers[ai],
                      oob_side=env.oob_side[:, seats].reshape(M, -1))
        held = rng.random(M) < 0.6 if t % 20 == 0 else held
        for r in recs:
            r.reset(reset)
        same(recs[0].update(raw, held, wh, alive), recs[1].update(raw, held, wh, alive), "older recall inputs", t)
    print(n, old_n)
    assert n["dash"] > 1000 and n["disc"] > 1000 and n["hit"] > 100 and old_n["disc"] > 1000


def test_np_interp_starts_where_the_last_one_was():
    """The table of rollout_dash is not sorted, so np.interp's answer depends on the player before."""
    from allen_bot import physics as P
    fe = fastinputs.attach(FeatureExtractor(8, oob=True), walls=[P.ArenaWalls.from_map_info({"solid_walls": []})])
    twin = FeatureExtractor(8, oob=True)
    rng = np.random.default_rng(0)
    for _ in range(300):
        o = np.zeros((8, 269), np.float32)
        o[:, :6], o[:, 9], o[:, 265], o[:, 14 + 4] = rng.normal(0, .5, (8, 6)), 1, 1, 1
        o[:, 14:18], o[:, 14 + 10], o[:, 14 + 14] = rng.normal(0, .5, (8, 4)), 1, 1
        k = dict(reset_mask=np.ones(8, bool), arena_walls=[P.ArenaWalls.from_map_info({"solid_walls": []})], arena_indices=np.zeros(8, np.int64), arena_centers=np.zeros((8, 2), np.float32))
        wh = np.full((8, 2), 30, np.float32)
        same(twin.transform(o, wh, **k), fe.transform(o, wh, **k), "inputs", 0)
