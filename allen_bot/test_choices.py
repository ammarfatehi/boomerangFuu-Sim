"""D180: the check finds the mistake it was made for, by itself, and passes once it is fixed."""
import pytest

from allen_bot.choices import check


@pytest.mark.parametrize("lock", [False, True])
def test_dead_walks_are_found(monkeypatch, lock):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
    said = []; bad = check(lock, aim=lock, looks=50, say=said.append); print("\n".join(said))
    assert bool([b for b in bad if "'walk'" in b]) is not lock
    if lock: assert not bad


def test_directions_that_do_the_same_are_found(monkeypatch):
    """D197: while he cannot turn, 18 aims are one throw"""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
    bad = check(True, looks=50); assert [b for b in bad if "'throw' directions" in b] and [b for b in bad if "'slash' directions" in b]
