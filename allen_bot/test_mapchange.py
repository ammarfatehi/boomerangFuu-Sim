"""Rows 227 and 228: a bot is told that the walls are moving and for how long, the same in training, as a pool opponent, in the quick exam and in a match; and a kill by such a wall is a kind of its own."""
import numpy as np
import pytest
import torch

from allen_bot.edges import EDGE_W
from allen_bot.mapchange import CHANGE_AT, CHANGE_W, UNIT, left, put_change
from allen_bot.mapindex import INDEX_AT, INDEX_W
from allen_bot.navigator import NAV_AT
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_change
from allen_bot.test_shield import KW
from allen_bot.test_widen import nets, play
from allen_bot.widen import add_change, add_index

HERE = slice(CHANGE_AT, CHANGE_AT + CHANGE_W)
WHOLE = dict(maze=.4, square=1.5, island=1.35)  # seconds from the hit until the last wall stands


def test_its_place_and_what_it_says():
    from allen_bot.features import OPP_FEAT_DIM, OPP_SLICE_START
    assert CHANGE_AT == INDEX_AT + INDEX_W and (CHANGE_AT - OPP_SLICE_START) // OPP_FEAT_DIM == (CHANGE_AT + CHANGE_W - 1 - OPP_SLICE_START) // OPP_FEAT_DIM == 3  # all in the slot that is empty in a duel
    f = put_change(np.full((3, CHANGE_AT + 9), 7., np.float32), [0, .4, 1.5]); np.testing.assert_allclose(f[:, HERE], [[0, 0], [1, .4 / UNIT], [1, 1.5 / UNIT]], rtol=1e-6); assert (np.delete(f, [CHANGE_AT, CHANGE_AT + 1], 1) == 7).all()
    assert left({}, None) == left({}, {}) == 0


def test_a_taught_net_plays_as_before_until_it_learns():
    a, _, obs, priv = nets(); sd = a.state_dict(); w = add_change(sd); assert ckpt_has_change(w) and arch_from_state_dict(w)["change"] and not ckpt_has_change(sd)
    b = AllenPolicy.from_checkpoint(w, obs_dim=obs, critic_priv_dim=priv).eval(); b.load_state_dict(w, strict=True); X = torch.randn(8, 6, obs); X[..., NAV_AT - 1 - EDGE_W] = 0; Y = X.clone(); Y[..., HERE] = 1
    with torch.no_grad(): assert torch.allclose(play(a, X, 16), play(b, X, 16), atol=1e-5) and torch.equal(play(b, X, 16), play(b, Y, 16))
    L = play(b, Y, 16); L[L > -1e6].pow(2).mean().backward(); assert b.actor_enc.trunk[0].weight.grad[:, -CHANGE_W:].abs().max(0).values.min() > 0
    with pytest.raises(ValueError): add_change(w)
    t = "actor_enc.trunk.0.weight"; w[t][:, -CHANGE_W:] = 7.; assert (add_index(w)[t][:, -CHANGE_W:] == 7).all() and not add_index(w)[t][:, -CHANGE_W - INDEX_W:-CHANGE_W].any()  # a later input keeps its weights


def _hit(en, mi, k, who=0):
    """player `who` is put beside switch k, looks at it and slashes"""
    s = mi["switches"][k]; x, y = s["x"] + .9 * s["up_x"], s["y"] + .9 * s["up_y"]
    en._sim.debug_set_player_pose(who, x, y, float(np.arctan2(s["y"] - y, s["x"] - x)))
    return np.array([-s["up_x"], -s["up_y"], 0, 0, 1], np.float32)


@pytest.mark.parametrize("arena", WHOLE)
def test_it_says_how_long_until_all_walls_stand(arena):
    """Against the walls themselves; and what a bot works out from observe_map is the same number to the bit, also when a second switch turns them round on the way"""
    from allen_bot.slashaudit import _new
    en = _new(arena, 3); mi = en.get_map_info(); said, same, where = [], [], []
    for t in range(700):
        act = np.zeros((2, 5), np.float32); k = {100: 0, 250: 1, 262: 2, 400: 1, 440: 2, 560: 0}.get(t)
        if k is not None: act[0] = _hit(en, mi, k)
        en.step({"player_0": act[0], "player_1": act[1]}); st = en.get_map_state(mi); said.append(float(en._sim.get_map_moving())); same.append(float(left(mi, st))); where.append([(w["x"], w["y"]) for w in st["moving_walls"]])
        if len(en.agents) < 2: break
    said, where = np.array(said), np.array(where); assert said.tolist() == same and len(said) > 300
    moved = np.r_[False, np.abs(np.diff(where, axis=0)).max((1, 2)) > 1e-6]; assert not said[:100].any() and moved.any() and not (moved[1:] & (said[:-1] == 0)).any()  # never moves unsaid
    i = np.nonzero((said > 0) & (np.r_[0, said[:-1]] == 0))[0][0]; last = i + np.nonzero(~moved[i + int(WHOLE[arena] * 60) - 3:])[0][0] + int(WHOLE[arena] * 60) - 3
    assert abs(said[i] - WHOLE[arena]) < .04 and abs((last - i) / 60 - WHOLE[arena]) < .06 and not said[i + int(WHOLE[arena] * 60) + 3:240].any(), (i, last, said[i])
    assert (np.diff(said[i:last - 3]) < 0).all()  # it counts down


def test_squished_is_counted_and_pays_its_own_box(monkeypatch):
    """In the simulator: the enemy stands where a wall comes to, somebody hits the switch. And the env: that kill is no "map" kill any more"""
    from allen_bot.slashaudit import _new
    n = 0
    for w in range(3):
        for dx in (-1.6, -1.1, -.6, 0, .6, 1.1, 1.6):
            for dy in (-1.6, -1.1, -.6, 0, .6, 1.1, 1.6):
                en = _new("maze", 3); mi = en.get_map_info()
                for _ in range(90): en.step({f"player_{i}": np.zeros(5, np.float32) for i in (0, 1)})
                p = mi["moving_walls"][w]["positions"][1]; act = _hit(en, mi, 0); en._sim.debug_set_player_pose(1, p["x"] + dx, p["y"] + dy, 0.)
                for t in range(40):
                    en.step({"player_0": act if t < 2 else np.zeros(5, np.float32), "player_1": np.zeros(5, np.float32)})
                    flat = [e for e in en.get_snapshot().get("events", []) if e["type"] == "kill" and e["cause"] == "squished" and e["victim_id"] == 1]; x = np.asarray(en._sim.get_tick_extra()); assert x.shape == (6, 8) and bool(x[1, 7]) == bool(flat) and not x[0, 7]
                    if flat: assert flat[0]["killer_id"] == 0 and np.asarray(en._sim.get_tick_stats())[0, 0] == 1; n += 1
                    if len(en.agents) < 2: break
    assert n >= 3
    from allen_bot import walltab as W; from allen_bot.test_walls import _Fake; monkeypatch.setattr(W, "WallTable", _Fake); monkeypatch.setenv("ALLEN_ARENAS", "maze"); from allen_bot.env import BOXES, AllenVecEnv
    e = AllenVecEnv(num_envs=3, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, bias={"box_map_close_open": 1.0}); vec, stats, extra = e.vec, np.zeros((3, 6, 32), np.float32), np.zeros((3, 6, 8)); stats[:2, 0, 0] = 1; stats[:, 1, 3] = 1; extra[[1, 2], 1, 7] = 1  # the edge, a wall, a wall that nobody of us set off
    e.vec = type("v", (), dict(get_tick_extra=lambda s: extra, get_arena_indices=lambda s: vec.get_arena_indices(), get_clocks=lambda s: np.zeros((3, 6, 6))))(); got = {}
    for k in BOXES:
        e.bias = {k: 1.0}; e._apart[:, 0] = 3; e.sand.ring[:] = 0; e.sand.i = 40; x = e._bias_pay(stats, np.zeros_like(e.obs), np.ones((3, 6), bool), np.ones((3, 1), bool), np.ones(3, bool), np.full((3, 2), 20., np.float32), np.zeros(3, bool))[:, 0]
        if x.any(): got[k] = [round(float(v), 3) for v in x]
    assert got == dict(box_map_close_open=[1, 0, 0], box_map_close_wall=[.3, 0, 0], box_squish_close_open=[0, 1, 0], box_squish_close_wall=[0, .3, 0]); e.vec = vec


def test_training_and_the_pool_are_told(monkeypatch):
    """Both at the same moments the simulator's number; the opponent without the input gets 0; nothing else changes for anybody"""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,square"); from allen_bot.env import AllenVecEnv; from allen_bot.snapshot import SnapshotPool
    envs = [AllenVecEnv(num_envs=48, change_input=t, **KW) for t in (True, False)]; env = envs[0]; arch = dict(obs_dim=env.obs_dim, menu=True, rel=True, true=True, lstm=16)
    torch.manual_seed(1); told = AllenPolicy(change=True, **arch); plain = AllenPolicy(**arch)
    for e in envs:
        torch.manual_seed(5); e.pool, e.snapshot_prob = SnapshotPool(None, "cpu", seed=1), 1.; e.pool.add_net(told); e.pool.add_net(plain)
        for i in range(48): e._draw_opponents(i)
        e._refresh_features(np.ones(e.num_agents, bool))
    heard, was = [], env.pool._true_inputs

    def listen(env_, feat, own, base, raw, ai, tru, reset, *a):
        was(env_, feat, own, base, raw, ai, tru, reset, *a); heard.append((feat.copy(), np.array(env_.vec.get_map_moving()), env_.snap_idx[:, 1].copy(), tru.copy()))
    env.pool._true_inputs = listen; r = np.random.default_rng(0); keep = np.delete(np.arange(env.obs_dim), np.arange(CHANGE_AT, CHANGE_AT + CHANGE_W)); mine = his = 0
    for t in range(500):
        o, now = env.learner_obs(), np.array(env.vec.get_map_moving()); np.testing.assert_array_equal(o[:, keep], envs[1].learner_obs()[:, keep]); assert not envs[1].learner_obs()[:, HERE].any()
        np.testing.assert_array_equal(o[:, HERE], np.stack([now > 0, now / np.float32(UNIT)], 1)); mine += int((now > 0).sum())
        x = np.stack([r.integers(0, 53, 48)] + [np.zeros(48, np.int64)] * 3, -1)
        for e in envs: torch.manual_seed(t); e.step(x); e.pop_infos()
        f, now, who, tru = heard[-1]; assert not f[tru & (who == 1)][:, HERE].any(); k = tru & (who == 0); np.testing.assert_array_equal(f[k][:, HERE], np.stack([now > 0, now / np.float32(UNIT)], 1)[k]); his += int((now[k] > 0).sum())
    print("moments with moving walls:", mine, his); assert mine > 20 and his > 5
    with pytest.raises(ValueError): AllenVecEnv(num_envs=4, change_input=True, **{**KW, "menu": False})


@pytest.mark.parametrize("part", range(4))
def test_the_quick_exam_and_a_match_see_the_same(tmp_path, part):
    from allen_bot import submission_v2 as S, testshare
    from allen_bot.test_quickexam import FULL, RECIPE
    who = {}
    for name, seed, on in (("a", 1, dict(change=True)), ("b", 2, dict(change=True, index=True, nav=True, edge=True)), ("deaf", 1, {})):
        torch.manual_seed(seed); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, **on}).eval()
        with torch.no_grad():
            torch.nn.init.normal_(p.actor_enc.core.out.weight, std=.1)
            if on: p.actor_enc.trunk[0].weight[:, -CHANGE_W:].normal_(std=2.)
            torch.manual_seed(seed + 9)
            for h in p.actor_heads: h.weight.normal_(std=.3)
        torch.save(p.state_dict(), tmp_path / f"{name}.pt"); S.export(str(tmp_path / f"{name}.pt"), str(tmp_path / f"{name}.npz")); who[name] = ("net", str(tmp_path / f"{name}.npz"), False)
    testshare.as_before("mapchange", part, 4, who)


def test_the_checks_see_who_listens(tmp_path, monkeypatch):
    from allen_bot.preflight import GROUPS, ONLY_SAID, parse_train
    from allen_bot.standard import INPUTS
    assert "--change-input" in INPUTS and not parse_train(["--change-input"])["inputs"] and "--change-input" in ONLY_SAID and "--change-input" not in GROUPS  # a net that does without is not stopped


def test_a_round_can_start_at_a_doorway(monkeypatch):
    """maze~k (eval_bots.at_the_door): the same map to the bot, one of the two at the switch and the other where wall k comes to, and both seats get both places"""
    monkeypatch.setenv("ALLEN_ARENAS", "maze,maze~1,maze~2,maze~3"); from allen_bot.env import AllenVecEnv
    e = AllenVecEnv(num_envs=64, change_input=True, **KW); a = e.get_arena_indices(); assert set(a) == {0, 1, 2, 3} and e.arena_names == ["maze"] * 4
    mi = e.arena_infos[0]; assert all(x["moving_walls"] == mi["moving_walls"] and x["solid_walls"] == mi["solid_walls"] and x["switches"] == mi["switches"] for x in e.arena_infos)
    pos = e.arena_centers[a][:, None] + e.obs[:, :2, :2] * e.arena_wh[a][:, None] / 2; front = np.array([(s["x"] + .9 * s["up_x"], s["y"] + .9 * s["up_y"]) for s in mi["switches"]]); who = set()
    for k in (1, 2, 3):
        door = mi["moving_walls"][k - 1]["positions"][1]
        for p in pos[a == k]:
            d, s = np.hypot(p[:, 0] - door["x"], p[:, 1] - door["y"]), np.hypot(*(p[:, None] - front).transpose(2, 0, 1)).min(1); h = [i for i in (0, 1) if d[i] < 1.6 and s[1 - i] < 1.6]; assert h; who.add(h[0]) if len(h) == 1 else None
    assert who == {0, 1}
