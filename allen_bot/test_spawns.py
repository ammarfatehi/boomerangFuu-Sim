"""Start positions are worked out once and kept on disk: the same numbers, and never those of another map or rule."""
import json

import pytest

from allen_bot import spawns as S


@pytest.fixture
def arena(tmp_path, monkeypatch):
    from allen_bot.env import load_world
    monkeypatch.setenv("ALLEN_CACHE", str(tmp_path))
    monkeypatch.setenv("ALLEN_ARENAS", "square")
    const, jsons, _ = load_world()
    S._alts_for.cache_clear()
    yield jsons[0], json.dumps(json.loads(const), sort_keys=True)
    S._alts_for.cache_clear()


def test_kept_is_worked_out(arena, tmp_path, monkeypatch):
    fresh = S._work_out(*arena, 1.5, 12)
    assert S._alts_for(*arena, 1.5, 12) == fresh and len(list(tmp_path.iterdir())) == 1
    S._alts_for.cache_clear()
    monkeypatch.setattr(S, "_work_out", lambda *a: pytest.fail("worked out again"))
    assert S._alts_for(*arena, 1.5, 12) == fresh


def test_another_map_or_rule_is_another_file(arena, tmp_path):
    a, c = arena
    S._alts_for(a, c, 1.5, 4), S._alts_for(a, c, 1.0, 4), S._alts_for(a + " ", c, 1.5, 4), S._alts_for(a, c, 1.5, 5)
    assert len(list(tmp_path.iterdir())) == 4


def test_a_broken_file_is_worked_out_again(arena, tmp_path):
    fresh = S._alts_for(*arena, 1.5, 4)
    f, = tmp_path.iterdir()
    f.write_text(f.read_text()[:50])
    S._alts_for.cache_clear()
    assert S._alts_for(*arena, 1.5, 4) == fresh and json.loads(f.read_text())
