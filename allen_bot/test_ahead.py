"""Row 237 (D320, Allen: "can we make sure that for maps that are moving, the autorouter and navigator work perfectly? There's stuff like squishing, there's moving objects, moving platforms"): what ahead.py foresees happens,
and who follows it in the real simulator gets there."""
import math

import numpy as np
import pytest

from allen_bot import ahead as A
from allen_bot.probes.follow import Map, places

OURS = ("rooms", "maze", "enclosed")


def info(arena):
    from bfu_sim.env import BoomerangFuEnv
    e = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False); e.reset(seed=1); return e, e.get_map_info()


def test_the_three_maps_we_train_on_have_none_of_it():
    assert not any(A.moves(info(a)[1]) for a in OURS) and not A.moves(info("square")[1]) and A.moves(info("split")[1]) and A.moves(info("turn_teleportals")[1])


@pytest.mark.parametrize("arena,far", [("split", .1), ("spin", .1), ("city_canals", .1), ("turnstile", .1), ("raft_crusher", .15), ("drift", 1.0), ("turn_teleportals", .1), ("city_streetcar", .2)])
def test_everything_is_where_it_was_foreseen(arena, far):
    """In another round than the one that was watched, from any moment: a second later, and three. drift: how fast its rafts go changes from leg to leg"""
    e, mi = info(arena); w = A.Ahead(mi); still = np.zeros((6, 5), np.float32); said, wrong = {}, []; q = [e._sim.get_player_state(k) for k in range(2)]
    e.reset(seed=5)
    for t in range(1200):
        for k in range(2): e._sim.debug_set_player_kinematics(k, q[k]["x"], q[k]["y"], 0., 0., 0., 1)
        e._sim.step(still)
        if t % 2: continue
        ms = e.get_map_state(mi); w.see(ms)
        if t in said:
            now = np.array([w.place(k + 1, np.array(h) + [1.5, 0]) for k, h in enumerate(w.home)]); wrong.append(np.linalg.norm(now - said.pop(t), axis=1).max())
        if t % 60 == 30 and t > 60:
            for l in (15, 45): said[t + l * A.LAYER] = np.array([w.place(k + 1, np.array(h) + [1.5, 0], l) for k, h in enumerate(w.home)])
    assert len(wrong) > 12 and np.quantile(wrong, .9) < far, (arena, np.round(np.sort(wrong)[-8:], 2))


@pytest.mark.parametrize("arena", ["split", "spin", "drift", "tracks", "city_canals", "city_tramlines", "raft_crusher", "turnstile", "roller_sweep", "turn_teleportals", "trap_maze_2", "falling"])
def test_who_follows_gets_there(arena):
    """Before D320 13 to 20% did on the first three"""
    m = Map(arena); got = []
    for k, (x, q) in enumerate(places(m, np.random.default_rng(3), 12)):
        got.append(m.go(3000 + k, x, q)[0])
    assert len(got) >= 10 and got.count("there") + got.count("no way left") >= len(got) - 1, (arena, got)


@pytest.mark.parametrize("arena", ["split", "tracks", "drift", "turn_teleportals", "river_crossing", "city_parapet"])
def test_every_portal_there_too(arena):
    """Row 236, the maps whose portals move, or that have something that does: from in front of each mouth to where it leads, through it"""
    m = Map(arena); w = m.ahead; took, bad = 0, []; assert len(w.doors) >= 2
    for k, (f, front, to) in enumerate(w.doors):
        g, there, back = w.doors[to]; assert back == k; m.start(50 + k)  # the mouths are where they are then
        def near(f, p):  # a point two steps from it, on what carries it if that is a floor
            if not len(w.points[f]): f, p = 0, w.place(f, p)
            return f, w.points[f][np.abs(np.linalg.norm(w.points[f] - p, axis=1) - 2).argmin()]
        x, q = near(f, front), near(g, there)
        how, _, _, track = m.go(50 + k, x, q); took += any(np.hypot(*(b - a)) > 2.5 for a, b in zip(track, track[1:])); bad += [(k, how)] * (how != "there")
    assert not bad and took >= len(w.doors) - 1, (arena, took, bad)


def test_he_waits_for_the_raft_and_rides_it():
    """Two shores with water between them that is too wide to dash over, and one raft that goes to and fro"""
    sq = lambda x, w, h=2.0: dict(type="obb", cx=x, cy=0.0, half_w=w, half_h=h, angle_rad=0.0)
    import json
    from allen_bot.rustcore import core
    raft = [[round(x, 2), round(y, 2)] for x in np.arange(-.9, 1, .6) for y in np.arange(-1.5, 2, .75)]; shore = [[x + .5, y + .5] for x in range(-12, 12) for y in range(-2, 2) if abs(x + .5) > 8]
    c = core().AllenAhead(json.dumps(dict(bounds=dict(min_x=-12, max_x=12, min_y=-4, max_y=4), floors=[sq(-10, 2), sq(10, 2)], walls=[], props=[], tiles=[], doors=[], points=shore, movers=[dict(home=[0, 0], floors=[sq(0, 1.2)], points=raft)])))
    L = 150; t = np.arange(L) * A.LAYER / 60; pose = np.zeros((L, 1, 3), np.float32)
    def go(x0, me=(-9.0, 0.0)):  # the raft is at x0 and comes: 2 a second to the left shore, then to the right one
        s = np.maximum(-6.8 - x0 + 2 * t, 0); pose[:, 0, 0] = np.where(s > 0, np.minimum(-6.8 + s, 6.8), x0 - 2 * t); return c.look(me, pose, np.zeros((L, 0), bool), [], L).ways([(9.0, 0.0)], .8)[0]  # he cannot dash
    near, far = go(-6.0), go(-2.0)
    for (s, x, y, jump, _), wait in ((near, .4), (far, 2.4)):
        assert math.isfinite(s) and abs(s - (wait + 13.6 / 2)) < 1.6 and not jump, (s, wait)
    assert far[0] > near[0] + 1 and math.hypot(far[1] + 9, far[2]) < 2.3  # he does not walk into the water
    pose[:, 0, 0] = 0.0; assert not math.isfinite(c.look((-9.0, 0.0), pose, np.zeros((L, 0), bool), [], 0).ways([(9.0, 0.0)], .8)[0][0])  # it never comes


def test_a_switch_is_the_way_where_there_is_no_other(monkeypatch):
    m = Map("raft_switches"); w = m.ahead; m.start(1); p = m.at()[0]; monkeypatch.setattr(w, "ways", lambda me, g, *a: [(1.0 + k, 1.0, 2.0, False, False) for k in range(len(g))] if g is w.levers else [(float("inf"), 0., 0., False, False)] * len(g))
    far, go, jump, slash, lever = w.to(p, np.array([[5., 5.]], np.float32), np.zeros(len(w.levers))); assert np.isfinite(far[0]) and go[0].tolist() == [1.0, 2.0] and lever[0] == -1 and not slash[0]
    far, go, jump, slash, lever = w.to(w.levers[0] + .3, np.array([[5., 5.]], np.float32), np.zeros(len(w.levers))); assert lever[0] == 0 and slash[0] and np.allclose(go[0], w.levers[0])


def test_a_bot_is_told_these_ways(monkeypatch, tmp_path):
    """The places of its router, the arrow to the enemy and the way to its own disc"""
    import torch
    from allen_bot import goals as G
    from allen_bot.submission_v2 import AllenBotV2, export
    from allen_bot.test_widen import nets
    from allen_bot.widen import add_nav
    sd = add_nav(nets()[0].state_dict()); torch.save(sd, tmp_path / "a.pt"); export(str(tmp_path / "a.pt"), str(tmp_path / "a.npz")); b = AllenBotV2(weights_path=tmp_path / "a.npz"); e, mi = info("split"); e.reset(seed=2); b.on_round_start(mi); s = e._sim
    assert b._ahead is not None and b._nav.goals.ahead is b._ahead; seen = []
    real = b._ahead.to; monkeypatch.setattr(b._ahead, "to", lambda *a, **k: seen.append(1) or real(*a, **k)); act = np.zeros((6, 5), np.float32)
    for t in range(240):
        b.observe_map(e.get_map_state(mi)); act[0] = b.act(np.asarray(s.get_observations_version(2))[0]); s.step(act)
        if s.done: break
    g = b._nav.goals; assert len(seen) >= t // 2 and np.isfinite(g.next).all() and g.ok[0, G.CENTER] and np.isfinite(g.dist).all()
    e, mi = info("maze"); b.on_round_start(mi); assert b._ahead is None and b._nav.goals.ahead is None


def test_the_arrow_never_leads_over_the_edge():
    """The arrow to the enemy and the way to his disc do not say that he would have to dash: where the quickest way is a dash over a drop they show the way on foot (turnstile: a net walked off the ledge along such an arrow)"""
    m = Map("turnstile"); w = m.ahead; F = m.mi["floor_shapes"]; rng = np.random.default_rng(4); P = w.points[0]; told = 0
    from allen_bot.nav import _inside_shape
    def dry(p): return any(_inside_shape(np.array([p[0] + a]), np.array([p[1] + b]), f)[0] for f in F for a, b in ((0, 0), (.45, 0), (-.45, 0), (0, .45), (0, -.45)))
    for n in range(30):
        m.start(700 + n); w.see(m.env.get_map_state(m.mi))
        for me in P[rng.choice(len(P), 6, replace=False)]:
            q = P[rng.choice(len(P), 4, replace=False)]; quick = w.ways(me, q); far, go, _ = w.on_foot(me, q); told += sum(r[3] for r in quick)
            assert all(dry(me + (g - me) * t) for g in go for t in (.25, .5, .75, 1)), (me, go)
            assert all(abs(f / 7.5 - r[0]) < 10 for f, r in zip(far, quick) if np.isfinite(r[0]))
    assert told > 7  # there are such places


MOVING = "big_raft,circle_maze,city_canals,city_docks,city_frogger,city_tramlines,drift,falling,four_cogs,island_pair,raft_crusher,raft_pair,raft_switches,raft_switches_2,roller_sweep,spin,split,tracks,trap,trap_maze_2,turn_teleportals,turnstile,maze_2,moving,maze".split(",")


@pytest.mark.parametrize("arena", MOVING)
def test_a_new_round_is_like_the_first(arena):
    """Nothing that moved stays where the last round left it: the walls on a raft that waits for a switch did (big_raft, circle_maze, raft_pair, raft_switches_2), and who walked there ran into nothing"""
    from bfu_sim.env import BoomerangFuEnv
    used, new = (BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False) for _ in range(2)); mi = used.get_map_info(); still = np.zeros((6, 5), np.float32); rng = np.random.default_rng(1)
    for n, sw in enumerate((mi.get("switches") or [])[:4] or [None]):
        used.reset(seed=n); s = used._sim
        for side in ((1, 0), (-1, 0), (0, 1), (0, -1)) if sw else ():  # somebody slashes at the switch
            if s.done: break
            s.debug_set_player_kinematics(0, sw["x"] - side[0], sw["y"] - side[1], 0., 0., 0., 1); a = still.copy(); a[0, :2] = side; s.step(a); a[0, 4] = 1; s.step(a)
        for _ in range(40): s.step(still)  # a round that ends while it is on its way
        used.reset(seed=77); new.reset(seed=77); w = [W for W in mi["solid_walls"] if not W.get("is_oob")]; at = [(v["cx"], v["cy"]) if "cx" in v else (np.mean([c["x"] for c in v["vertices"]]), np.mean([c["y"] for c in v["vertices"]])) for v in w]
        for f in mi["moving_floors"]: at += [(f["x"] + d, f["y"] + e) for d in (-3, 0, 3) for e in (-3, 0, 3)]
        for t in range(240):
            a = still.copy(); a[:2, :2] = rng.normal(size=(2, 2))
            for k in range(2):
                if t % 12 == 0: q = np.array(at[rng.integers(len(at))]) + rng.normal(size=2) * 1.5; [e._sim.debug_set_player_kinematics(k, float(q[0]), float(q[1]), 0., 0., 0., 1) for e in (used, new)]
            for e in (used, new): e._sim.step(a)
            A, B = ([[e._sim.get_player_state(k)[c] for c in ("x", "y", "alive")] for k in range(2)] for e in (used, new)); assert A == B, (arena, n, t, A, B)
            if used._sim.done: break
