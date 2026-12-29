"""The kept table of walking distances: the same as a new one, one file per set of maps, a broken file is made again (RW_64 died at its start on a file that another worker was writing)."""
import numpy as np
import pytest

from allen_bot import nav as N


@pytest.fixture(scope="module")
def infos():
    from allen_bot.env import AllenVecEnv
    with pytest.MonkeyPatch.context() as m:
        m.setenv("ALLEN_ARENAS", "rooms,enclosed")
        return AllenVecEnv(num_envs=2, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True).arena_infos


def same(a, b):
    return np.array_equal(a.origins, b.origins) and np.array_equal(a.d_flat, b.d_flat) and np.array_equal(a.snap_flat, b.snap_flat) and all(np.array_equal(x, y) for x, y in zip(a.grids, b.grids))


def test_kept_is_the_same_as_new_and_every_set_of_maps_has_its_own(infos, tmp_path, monkeypatch):
    monkeypatch.setenv("ALLEN_CACHE", str(tmp_path)); new = N.NavTable.build(infos)
    assert same(N.NavTable.load_or_build(infos), new) and len(list(tmp_path.glob("nav_*.npz"))) == 1 and not list(tmp_path.glob("*.tmp"))
    monkeypatch.setattr(N.NavTable, "build", classmethod(lambda c, i: pytest.fail("built again"))); assert same(N.NavTable.load_or_build(infos), new)
    monkeypatch.undo(); monkeypatch.setenv("ALLEN_CACHE", str(tmp_path)); assert same(N.NavTable.load_or_build(infos[:1]), N.NavTable.build(infos[:1]))
    assert len(list(tmp_path.glob("nav_*.npz"))) == 2 and same(N.NavTable.load_or_build(infos), new)


@pytest.mark.parametrize("rest", [b"", b"PK\x03\x04half", None])
def test_a_broken_file_is_made_again(infos, tmp_path, monkeypatch, rest):
    monkeypatch.setenv("ALLEN_CACHE", str(tmp_path)); new = N.NavTable.load_or_build(infos[:1]); f = next(tmp_path.glob("nav_*.npz")); whole = f.read_bytes()
    f.write_bytes(whole[: len(whole) // 2] if rest is None else rest); assert same(N.NavTable.load_or_build(infos[:1]), new) and same(N.NavTable.load_or_build(infos[:1]), new)
