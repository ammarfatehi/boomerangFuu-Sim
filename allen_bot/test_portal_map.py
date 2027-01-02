"""D318, the map picture: behind a portal's mouth it shows the place one comes out at, from where he stands, and nothing else changes. Python (the match bot) and Rust (training) draw the same."""
import json
from pathlib import Path

import numpy as np
import pytest

from allen_bot import mapgrid as G
from allen_bot.livemap import LiveMap
from allen_bot.maptruth import floor_infos

ROOT = Path(__file__).resolve().parent.parent
K = G.NEAR_N ** 2


@pytest.fixture(scope="module")
def maze():
    from allen_bot.env import load_world
    from training.map_info import build_map_info
    const, jsons, _ = load_world()
    return next(build_map_info(json.loads(j), json.loads(const)) for j in jsons if json.loads(j)["id"].lower() == "maze")


def scene(g, mi, n, seed=0, near=False):
    """n places on free ground, near: in front of a mouth; gates, boxes and switches as they come, the border drawn in"""
    r = np.random.default_rng(seed); b = mi["bounds"]
    if near:
        w = g.win[0][r.integers(0, len(g.win[0]), n)]; side = np.stack([-w[:, 3], w[:, 2]], 1); pos = w[:, :2] + w[:, 2:4] * r.uniform(.55, 9, (n, 1)) + side * r.uniform(-3, 3, (n, 1))
    else:
        pos = np.stack([r.uniform(b["min_x"], b["max_x"], n), r.uniform(b["min_y"], b["max_y"], n)], 1)
    o = np.zeros((n, 277), np.float32); o[:, :2] = (pos - g.centers[0]) / g.half[0]; z = r.uniform(.5, 1, (n, 4)); o[:, 271:275] = z * (-1, -1, 1, 1)
    mw = g.mw_home[0][None] + r.choice([0, 3.], (n, g.n_mw, 2)); return o, mw.astype(np.float32), r.choice([0, 1.], (n, g.n_sw)).astype(np.float32), r.choice([0, 1.], (n, g.n_pr)).astype(np.float32)


def moved(g, o, by):
    q = o.copy(); q[:, :2] += by / g.half[0]; return q


def test_a_mouth_shows_the_other_side(maze):
    g = G.MapGrid(floor_infos([maze])); W = g.win[0]; assert W.shape == (2, 7); blind = G.MapGrid(floor_infos([maze])); blind.win = [np.zeros((0, 7), np.float32)]
    o, *dyn = scene(g, maze, 400, near=True); zero = np.zeros(400, int); pic, here = g.build(zero, o, *dyn), blind.build(zero, o, *dyn); beyond = [blind.build(zero, moved(g, o, w[5:7]), *dyn) for w in W]
    pos = o[:, :2] * g.half[0] + g.centers[0]; seen = np.zeros(2, int)
    for first, n, off in ((0, G.NEAR_N, g.off_n), (G.N_CH * K, G.FAR_N, g.off_f)):
        half = .5 * (off[1, 0] - off[0, 0]); cut = lambda x: x[:, first:first + G.N_CH * n * n].reshape(400, G.N_CH, -1)
        for m in range(400):
            sees = np.array([G.through(w, pos[m, 0], pos[m, 1], pos[m, 0] + off[:, 0], pos[m, 1] + off[:, 1]) for w in W]); want = np.where(sees[0], cut(beyond[0])[m], np.where(sees[1], cut(beyond[1])[m], cut(here)[m]))
            edge = np.zeros(n * n, bool)  # boxes and gates are drawn by their points: a cell on the edge of what the mouth shows has points of both sides
            for w in W:
                c = np.array([G.through(w, pos[m, 0], pos[m, 1], pos[m, 0] + off[:, 0] + x * half, pos[m, 1] + off[:, 1] + y * half) for x in (-1, 0, 1) for y in (-1, 0, 1)]); edge |= c.any(0) & ~c.all(0)
            same = np.abs(cut(pic)[m] - want) < 1e-5; assert same[3:].all() and same[:, ~edge].all(), m; seen += sees.sum(1) * (n == G.NEAR_N)
    assert (seen > 2000).all()


def test_the_mouth_is_open_and_old_nets_see_what_they_saw(maze, monkeypatch):
    g, old = G.MapGrid(floor_infos([maze])), G.MapGrid([maze]); assert not len(old.win[0]); w = g.win[0]
    for v in w:
        o = np.zeros((1, 277), np.float32); o[:, :2] = (v[:2] + v[2:4] * 1.5 - g.centers[0]) / g.half[0]; o[:, 271:275] = -1, -1, 1, 1; mw, sw, pb = g.dyn_from_map_state(0, None)
        row = lambda m: m.build(np.zeros(1, int), o, mw[None], sw[None], pb[None])[0, :K].reshape(G.NEAR_N, -1)[7][7::int(v[2] * -1)][1:5]  # the four cells straight ahead
        assert (row(old) > .9).any() and (row(g) < .1).all(), (v, row(old), row(g))
    monkeypatch.setattr("allen_bot.maptruth.BEYOND", False); off = G.MapGrid(floor_infos([maze])); assert not len(off.win[0])
    assert sum(np.abs(off.static - g.static).max((0, 1)).ravel() > 0) < 250  # only around the two mouths


def test_going_through_moves_him_as_the_picture_says(maze):
    """LiveMap.through_portal is held to the simulator (test_maptruth, test_inputfix)"""
    live = LiveMap([maze], 1); live.sync(np.zeros(1, int), live.home[:1], np.zeros((1, live.n_pr)))
    for w in G.windows(dict(maze, beyond=True)):
        a = (w[:2] + w[2:4] * .6)[None].astype(np.float32); hit, out = live.through_portal(np.zeros(1, int), a, a - w[2:4] * .3, .5, .5); at = w[:2] + w[2:4] * .5
        assert hit[0] and np.abs(out[0] - at - w[5:7]).max() < .02


def test_rust_draws_the_same(maze):
    from allen_bot import fastfeat
    if not fastfeat.available():
        pytest.skip("no compiled simulator")
    g = G.MapGrid([maze, *floor_infos([maze])]); fast = fastfeat.make(g)
    for near in (False, True):
        s = G.MapGrid(floor_infos([maze])); o, mw, sw, pb = scene(s, maze, 1500, 3, near)
        for a in (0, 1):
            ai = np.full(1500, a); x, y = g.build(ai, o, mw, sw, pb), np.asarray(fast.grid(ai, o, mw, sw, pb)); d = (np.abs(x - y) > 1e-5).sum(); print("near" if near else "anywhere", "map", a, "numbers that differ:", d, "of", x.size)
            assert d <= 3e-6 * x.size


def test_pairs_that_do_not_face_each_other_are_left_out():
    seen = {}
    for f in (ROOT / "data/arenas").glob("*.json"):
        d = json.loads(f.read_text())
        if isinstance(d, dict) and d.get("teleportals"):
            seen[f.stem] = (len(d["teleportals"]), len(G.windows(dict(d, beyond=True)))); assert not len(G.windows(d))
    assert seen["maze"] == (2, 2) and all(b <= a for a, b in seen.values()), seen


def test_wall_rays_go_on_behind_the_mouth(maze, monkeypatch):
    """Against a walk along the ray in small steps, from place to place as the portal moves it; Rust and numpy."""
    from allen_bot import maptruth as T
    from allen_bot.features import V2_OBS_DIM
    n, r, mid, half = 120, np.random.default_rng(1), np.array(maze["center"], np.float32), np.array(maze["size"], np.float32) / 2; moving = {int(m["wall_index"]) for m in maze["moving_walls"]}
    w = G.windows(dict(maze, beyond=True)); v = w[r.integers(0, 2, n)]; pos = v[:, :2] + v[:, 2:4] * r.uniform(.6, 6, (n, 1)) + np.stack([-v[:, 3], v[:, 2]], 1) * r.uniform(-1.5, 1.5, (n, 1))
    solid = lambda p: np.any([G._pts_in_shape(p[..., 0], p[..., 1], s) for i, s in enumerate(maze["solid_walls"]) if i not in moving and not s.get("is_oob")], 0)
    pos = pos[~np.any([solid(pos + .3 * np.array([np.cos(z), np.sin(z)])) for z in np.linspace(0, 6, 8)], 0)]; n = len(pos); ai = np.zeros(n, np.int64); assert n > 60
    out = {}
    for beyond in (False, True):
        monkeypatch.setattr(T, "BEYOND", beyond)
        for fast in (False, True):
            t = T.MapTruth([maze], n, fast=fast); L = t.walls; raw = np.zeros((n, V2_OBS_DIM), np.float32); raw[:, :2] = (pos - mid) / half; raw[:, T.RAYS] = .5
            far = np.full((n, L.n_mw, 2), 99, np.float32); gone = np.ones((n, L.n_pr), np.float32)  # no gates, no boxes
            xy, d = np.repeat(pos.astype(np.float32), 16, 0), np.tile(T.DIRS, (n, 1)); hit, s, *_ = L.sync(ai, far, gone).cast(np.repeat(np.arange(n), 16), xy[:, 0], xy[:, 1], d[:, 0], d[:, 1], np.full(n * 16, t.diag[0], np.float32), 0.)
            raw[:, T.RAYS.start:T.RAYS.stop:2] = (np.where(hit, s, t.diag[0]) / t.diag[0]).reshape(n, 16); out[beyond, fast] = t.rays(ai, raw, far, gone)[:, 0::2] * t.diag[0]
    assert np.abs(out[True, True] - out[True, False]).max() < 1e-3
    new, old = out[True, True], out[False, True]; went = new > old + .5; print("rays that go through:", went.sum(), "of", went.size); assert went.sum() > 60 and (new >= old - .01).all()
    for i, k in np.argwhere(went)[::7]:
        p, d, here = pos[i], T.DIRS[k].astype(np.float64), 0.
        for s in np.arange(0, new[i, k] + 1, .02):
            q = p + d * s
            if np.ndim(here) == 0:
                here = next((x[5:7] for x in w if G.through(x, p[0], p[1], q[0], q[1])), 0.)
            if solid(q + here):
                break
        assert abs(s - new[i, k]) < .12, (p, k, s, new[i, k])
