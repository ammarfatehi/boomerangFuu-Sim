"""Speed 34: what is kept about the maps is what the code says about them."""
import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from allen_bot import keep as K

KW = dict(num_envs=2, learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, bias_dir=True, recall_feats=True, menu=True, true_inputs=True,
          map_truth=True, edge_input=True, body_route=True, seed=1)


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """A cache of its own, nothing in memory, and no layer around the makers"""
    import importlib
    monkeypatch.setenv("ALLEN_CACHE", str(tmp_path)); monkeypatch.setenv("ALLEN_KEPT", "1"); monkeypatch.setattr(K, "_here", {})
    for m, f in K.MAKERS:
        m = importlib.import_module(f"allen_bot.{m}"); was = getattr(m, f); monkeypatch.setattr(m, f, getattr(was, "make", was))
    return tmp_path


def pictures():
    from allen_bot.edges import field
    from allen_bot.env import AllenVecEnv
    e = AllenVecEnv(**KW); t = e.truth if hasattr(e, "truth") else None
    out = dict(static=e.mapgrid.static, flat=e.mapgrid.static_flat, drops=field(e.live).d, side=e.zonenav.side, floors=e.live.floors, obs=np.array(e.learner_obs()), wet=e.zonenav.ways.wet if hasattr(e.zonenav, "ways") else 0)
    from allen_bot.zonenav import ZoneNav
    z = ZoneNav(e.arena_infos[:len(e.arena_infos)], cache_size=4096); n = [z.warm(a, through) for a in range(len(e.arena_infos)) for through in (False, True)]; assert min(n) > 20
    out["ways"] = [np.array([hash(k) for k in z.cache]), *z.cache.values()]
    for name in ("_truth", "maptruth", "truth"):
        if hasattr(e, name) and getattr(e, name) is not None: out["edge"] = getattr(e, name).edge.tmpl.seg_a
    return out


def same(a, b):
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a is b is None or (np.asarray(a).dtype == np.asarray(b).dtype and np.array_equal(a, b))


def test_kept_is_what_is_worked_out(fresh, monkeypatch):
    """Water, cliffs, gates, pots and polygons: worked out, worked out and kept, read by the next process."""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square,pinball,temple,maze"); monkeypatch.setenv("ALLEN_KEPT", "0"); old = pictures(); assert not list(fresh.glob("map_*"))
    monkeypatch.setenv("ALLEN_KEPT", "1"); new = pictures(); files = sorted(fresh.glob("map_*")); assert {f.name.split("_")[1] for f in files} >= {"floor", "own", "raster", "drops", "water", "block"}, files
    monkeypatch.setattr(K, "_here", {}); was = {f: f.stat().st_mtime_ns for f in files}; again = pictures()
    assert len(old) >= 7 and all(same(old[k], new[k]) and same(old[k], again[k]) for k in old) and was == {f: f.stat().st_mtime_ns for f in sorted(fresh.glob("map_*"))}
    with pytest.raises(ValueError): again["floors"][1][2][0, 0] = True  # nobody writes into what the others read


def test_a_broken_file_is_worked_out_again(fresh, monkeypatch):
    asked = []; f = K.kept("toy", lambda *a: asked.append(a) or (1.5, np.arange(4.))); x = f({"a": [1, 2.5]}, np.ones(2)); p, = fresh.glob("map_toy*")
    assert f({"a": [1, 2.5]}, np.ones(2)) is x and len(asked) == 1
    f({"a": [1, 2.5]}, np.ones(2, np.float32)); f({"a": [1, 2.6]}, np.ones(2)); f({"a": [1, 2.5]}, np.ones((2, 1))); assert len(asked) == 4  # another type, number, shape
    for bad in (b"", p.read_bytes()[:20]):
        monkeypatch.setattr(K, "_here", {}); p.write_bytes(bad); y = f({"a": [1, 2.5]}, np.ones(2)); assert y[0] == 1.5 and np.array_equal(y[1], np.arange(4.))
    assert len(asked) == 6; monkeypatch.setattr(K, "_here", {}); f({"a": [1, 2.5]}, np.ones(2)); assert len(asked) == 6
    monkeypatch.setitem(K._state, "source", b"another version"); f({"a": [1, 2.5]}, np.ones(2)); assert len(asked) == 7


def test_no_source_is_forgotten():
    """Follow the makers through the code: every function, class and number of ours that they use stands in a file of SOURCES, so changing it makes new pictures."""
    here, seen, out = Path(K.__file__).parent, set(), set()
    trees, done = {}, set()

    def follow(mod, name):  # name: also "portals.STEP", what a module of ours is asked for
        if (mod, name) in done: return
        done.add((mod, name)); name, _, part = name.partition("."); seen.add((mod, name))
        if mod not in K.SOURCES: out.add((mod, name)); return
        t = trees.setdefault(mod, ast.parse((here / f"{mod}.py").read_text(encoding="utf-8")))
        for x in t.body:
            if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name == name or isinstance(x, ast.Assign) and any(isinstance(n, ast.Name) and n.id == name for g in x.targets for n in ast.walk(g)): walk(mod, x)
            elif isinstance(x, ast.ImportFrom): imported(x, {f"{name}.{part}" if part else name})

    def imported(x, names):
        if x.module and x.module.startswith("allen_bot."):
            for a in x.names:
                if (a.asname or a.name) in {n.partition(".")[0] for n in names}: follow(x.module.split(".")[1], a.name)
        elif x.module == "allen_bot":
            for a in x.names:
                for n in names:
                    if n == (a.asname or a.name): out.add((a.name, "*"))  # all of it, whatever that is
                    elif n.partition(".")[0] == (a.asname or a.name): follow(a.name, n.partition(".")[2])

    def walk(mod, node):
        parts = {id(n.value): f"{n.value.id}.{n.attr}" for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and id(n) not in parts} | set(parts.values())
        for x in ast.walk(node):
            if isinstance(x, ast.ImportFrom): imported(x, names)
        for n in names: follow(mod, n)
    for m, f in K.MAKERS: follow(m, f)
    assert {("mapgrid", "_pts_in_shape"), ("physics", "PLAYER_R"), ("mapgrid", "on_floor"), ("livemap", "RES"), ("zonenav", "HALF"), ("portals", "STEP")} <= seen and not out, out


def test_the_match_bot_alone_keeps_nothing():
    from allen_bot import submission_v2
    assert "keep" not in inspect.getsource(submission_v2).split("import")[0] and "allen_bot.keep" not in Path(submission_v2.__file__).read_text(encoding="utf-8")
