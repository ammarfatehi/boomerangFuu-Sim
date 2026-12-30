"""D243, clocks.py: what a net with `map_truth` is told of the slash and dash clocks, against the simulator's own; what the critic is told besides (privileged.see)."""
import os

import numpy as np
import pytest

os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
from allen_bot import features as F, privileged as P
from allen_bot.menu import KIND, THROW, open_kinds
from allen_bot.snapshot import pool_member
from allen_bot.test_maptruth import new_sim, pool_env

HIS = F.OPP_SLICE_START + F.OPP_BASE_W + F.OPP_ENG_W
W = np.array([1, 1.5, 3, 4, 2, 1, 1])  # how much it likes each kind of move: slashes and dashes most


def wild(f, r):
    """A player that does everything it may, with the buttons that are open to it."""
    k = np.stack(open_kinds(f, True), -1); kind = (r.random(k.shape) ** (1 / W[None]) * k).argmax(1); a = np.zeros((len(f), 4), np.int64)
    a[:, 0] = [r.choice(np.nonzero(KIND == x)[0]) for x in kind]
    return a


def test_they_are_the_games_clocks(monkeypatch):
    new_sim(); wrong, runs = {}, {}
    for on in (False, True):
        for seed, foe in ((1, "mickbot"), (3, "mickbot"), (2, "juker")):
            e = pool_env(monkeypatch, True, n=48, nets=(pool_member(foe),), map_truth=on, dash_clock=True, seed=seed); r = np.random.default_rng(seed)
            for t in range(230):
                f = np.array(e.learner_obs()); q = np.asarray(e.vec.get_clocks()); ok = e.alive[:, 0] & (f[:, F.OPP_SLICE_START + 4] > .5)
                for k, at, who, c, full in (("my dash", F.MY_DASH_AT, 0, 0, F.DASH_CD_S), ("my slash", F.MY_DASH_AT + 1, 0, 1, F.SLASH_CD_S), ("his dash", HIS, 1, 0, F.DASH_CD_S), ("his slash", HIS + 1, 1, 1, F.SLASH_CD_S)):
                    d = np.abs(f[ok, at] * full - np.maximum(q[ok, who, c], 0)) > .05; wrong[on, k] = wrong.get((on, k), 0) + d.sum(); runs[on, k] = runs.get((on, k), 0) + (q[ok, who, c] > 0).sum()
                e.step(wild(f, r)); e.pop_infos()
    print({k: (wrong[False, k], runs[False, k], "->", wrong[True, k], runs[True, k]) for _, k in list(wrong)[:4]})
    assert min(wrong[False, k] for _, k in list(wrong)[:4]) > 20 and all(wrong[True, k] <= .002 * runs[True, k] for _, k in list(wrong)[:4])


def test_the_rust_and_the_numpy_inputs_get_the_same(monkeypatch):
    new_sim(); a, b = (pool_env(monkeypatch, fast, n=16, nets=(pool_member("mickbot"), pool_member("aimbot:1.0")), map_truth=True, seed=7) for fast in (True, False)); r, moved = np.random.default_rng(0), 0
    assert a.fe.fast is not None and b.fe.fast is None
    from allen_bot import clocks
    real = clocks.settle
    def settle(fe, out, *x): nonlocal moved; y = out.copy(); real(fe, out, *x); moved += int((y != out).any(1).sum())
    monkeypatch.setattr(clocks, "settle", settle)
    for t in range(300):
        np.testing.assert_array_equal(a.learner_obs(), b.learner_obs()); x = wild(np.array(a.learner_obs()), r)
        for e in (a, b): e.step(x); e.pop_infos()
    assert moved > 10


def test_it_does_not_go_with_inputs_made_of_the_old_clocks():
    fe = F.FeatureExtractor(1, oob=True, fix=True, ready=True)
    with pytest.raises(ValueError, match="true_clocks"): fe.transform(np.zeros((1, F.V2_OBS_DIM), np.float32), np.ones((1, 2), np.float32), true_clocks=np.ones(1, bool))


def test_the_critic_knows_the_round_and_who_is_in_it(monkeypatch):
    """Sudden death by its own start, nobody on the empty seats, one skill for a scripted enemy, and how long a dash and a blade still last."""
    new_sim(); e = pool_env(monkeypatch, True, n=32, nets=(pool_member("mickbot"),), true_critic=True, sd_curriculum=(.6, 1., 4.)); r = np.random.default_rng(3); sudden = early = first = cut = 0; skills = set(); start = {}
    q0 = pool_env(monkeypatch, False, n=32, nets=(pool_member("mickbot"),), true_critic=True, sd_curriculum=(.6, 1., 4.)); fresh = np.ones(32, bool); D = []
    for t in range(420):
        q, up = e.privileged_obs().copy(), e.alive[:, 0]; np.testing.assert_array_equal(q, q0.privileged_obs()); shrinks = np.asarray(e.obs)[:, 0, F.V2_WORLD_OFF] < .9995
        foe = up & (np.asarray(e.obs)[:, 0, F.V2_ENEMY_OFF + 4] > .5)
        assert (q[up & shrinks, P.SD_AT + 2] == 1).all() and (q[up & shrinks, P.SD_AT] == 0).all()  # it runs: known at once
        sudden += (up & shrinks).sum(); early += (up & shrinks & (e.priv.round_tick < 2700)).sum(); assert (np.abs(q[up & ~shrinks, P.SD_AT + 2]) <= 1).all()
        late = up & ~shrinks & (q[:, P.SD_AT + 2] == 1); assert ((e.priv.round_tick - e.priv.sd_start)[late] < 30).all()  # the picture of it lags a little
        np.testing.assert_allclose(q[foe, 10 + 13 + 1], 1 / 6, atol=1e-6); first += (foe & fresh).sum()  # one enemy, also at the first look
        skills |= set(np.round(q[foe, P.PRIV_OPP_START + 5], 4)); c = np.asarray(e.vec.get_clocks())[:, :2]; parry = e.alive[:, :1] & (c[..., 1] > .67); cut += parry.sum(); assert (c[parry, 5] == 0).all()  # a parry or a clash ends the blade, and its clock says more than ever
        np.testing.assert_allclose(q[up, 3], np.minimum(c[up, 0, 5] / .2, 1), atol=1e-5)
        on = up & (np.asarray(e.obs)[:, 0, 9] > .5); D.append(q[up & ~on, 2])
        x = wild(np.array(e.learner_obs()), r)
        for y in (e, q0): y.step(x); y.pop_infos()
        fresh = e.ended.copy()
    assert cut > 20 and sudden > 100 and early > 100 and first > 5 and len(skills) == 1 and (np.concatenate(D) == 0).all(), (sudden, early, first, skills)


def test_what_is_left_of_a_dash_and_a_blade():
    """get_clocks 4 and 5: they run down by a tick a tick and stop with the move itself."""
    new_sim(); from bfu_sim._sim_core import VecSimCore; from allen_bot.eval_bots import load_world; import json
    const, arenas, _ = load_world(); v = VecSimCore(json.dumps(json.loads(const)), [arenas[0]], 64, seed=3, active_players=2, powerups_enabled=False, obs_version=2); r = np.random.default_rng(0)
    o = np.asarray(v.reset_all()); was, seen = None, np.zeros(2, int); bots = np.zeros((64, 6), np.int32)
    for t in range(900):
        a = np.zeros((64, 6, 5), np.float32); u = o[:, :2, F.V2_ENEMY_OFF:F.V2_ENEMY_OFF + 2]; a[:, :2, :2] = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-6); a[:, :2, 3] = r.random((64, 2)) < .05; a[:, :2, 4] = r.random((64, 2)) < .08
        o, _, alive, done, trunc, *_ = v.step(a, bots); o = np.asarray(o); c = np.asarray(v.get_clocks())[:, :2]; ok = np.asarray(alive)[:, :2] & ~np.asarray(done | trunc)[:, None]
        dash, blade = o[:, :2, 9] > .5, o[:, :2, 10] > .5; assert (dash | (c[..., 4] == 0))[ok].all() and (blade | (c[..., 5] == 0))[ok].all()
        if was is not None:
            for k, i in enumerate((4, 5)):
                x, y = was[..., i], c[..., i]; run = ok & up & (x > .0334) & (y > 0) & (y < x); seen[k] += run.sum(); assert ((np.abs((x - y)[run] - .016666) < 2e-5) | (i == 4) & (y[run] < .101)).all()  # a dash that runs into something is half over, or two thirds
        was, up = c.copy(), ok
    assert seen.min() > 500, seen


def test_a_disc_off_the_wall_is_no_parry(monkeypatch):
    """ObsFix.strict (rows with map_truth): of the turns it calls a parry, those the game counted as one; and nobody without the switch sees anything else than before."""
    new_sim(); told = {}
    for on in (False, True):
        e = pool_env(monkeypatch, True, n=64, nets=(pool_member("aimbot:1.0"),), map_truth=on, seed=11); r = np.random.default_rng(2); real, prev = np.zeros((64, 6), bool), None; tick = e._tick; T = [0, 0]
        def seen(*a, **k): nonlocal real; out = tick(*a, **k); real |= np.asarray(out[6])[:, :, P.S_PARRY] > 0; return out
        e._tick = seen
        for t in range(500):
            e.learner_obs(); fix = e.fe.fix; hit = (fix.hit == 1.0) & (fix.aim == 1.0) & e.alive; T[0] += hit.any(1).sum(); T[1] += (hit.any(1) & ~real.any(1)).sum(); real[:] = False
            x = np.zeros((64, 4), np.int64); x[:, 0] = r.choice(np.nonzero(KIND == 0)[0], 64); e.step(x); e.pop_infos()
        told[on] = T
    print("called a parry, of those no parry in the game:", told); assert told[False][1] >= 5 and told[True][1] <= told[False][1] // 5, told


@pytest.mark.parametrize("foe, seed, most", (("mickbot", 1, .004), ("aimbot:1.0", 2, .008)))
def test_a_disc_caught_again_before_the_next_look(monkeypatch, foe, seed, most):
    """D243, round 4: he parries my disc and I have it back at once (his clock starts again, nothing of it is seen on the disc), or he throws and has his own back at once."""
    new_sim(); e = pool_env(monkeypatch, True, n=48, nets=(pool_member(foe),), map_truth=True, seed=seed); r = np.random.default_rng(seed); wrong = looks = 0; much = np.array([10, 1, 1., 1., 1.5, 1.5, 1.5])  # walks much, so it throws charged discs
    for t in range(500):
        f = np.array(e.learner_obs()); q = np.asarray(e.vec.get_clocks()); on = e.alive[:, 0] & (f[:, F.OPP_SLICE_START + 4] > .5); looks += on.sum(); wrong += (np.abs(f[on, HIS + 1] * F.SLASH_CD_S - np.maximum(q[on, 1, 1], 0)) > .034).sum()
        k = np.stack(open_kinds(f, True), -1); kind = (r.random(k.shape) ** (1 / much[None]) * k).argmax(1); a = np.zeros((48, 4), np.int64); a[:, 0] = [r.choice(np.nonzero(KIND == x)[0]) for x in kind]; q = (kind == 0) & (r.random(48) < .5); a[q, 0] = r.choice([0, 0, 1, 15, 4, 12], q.sum())
        throws = np.nonzero(KIND == THROW)[0]; q = kind == THROW; a[q, 0] = throws[r.integers(0, 6, q.sum())]; e.step(a); e.pop_infos()
    print(foe, wrong, looks, wrong / looks); assert looks > 10000 and wrong <= most * looks
