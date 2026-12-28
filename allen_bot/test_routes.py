"""D182: a script that only follows the route, in the real simulator: does it get across the water, through the crates and past the gates?"""
import re

import pytest

from allen_bot.routecheck import run


def _num(text, what):
    m = re.search(what + r" (\d+)% of (\d+)", text); assert m, text; return int(m[1]), int(m[2])


@pytest.mark.parametrize("arena,what", [("rooms", "jumps"), ("maze", "levers"), ("square", "levers"), ("pinball", "crates")])
def test_he_jumps_slashes_and_hits_levers(arena, what):
    t = run(arena, 12, N=32); print(t); good, n = _num(t, what); assert n >= 15 and good >= 85, t
    assert all(int(x) >= 97 for x in re.findall(r"arrived (\d+)%", t)), t


def test_levers_open_ways_that_walking_cannot():
    new, old = run("square", 0, N=32, steps=900), run("square", 0, N=32, walk_only=True, steps=900); a, b = (int(re.search(r"shortcut trips: \d+, arrived (\d+)%", t)[1]) for t in (new, old)); print(new, old, sep="\n"); assert a > b + 20
