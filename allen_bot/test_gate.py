"""The gate plays the harness's rounds side by side: the same rounds, and when they are not, the harness plays them all."""
import json
import sys

import pytest

from allen_bot import fastfeat, fastnet, gate
from allen_bot import quickexam as Q
from allen_bot import submission_v2 as S
from allen_bot.test_quickexam import save

MAPS = ["maze", "rooms", "pinball"]  # not all, and not in the order of the exam


class Pool:
    """In this process, and it remembers what the harness was asked for."""
    def __init__(self): self.asked = []
    def map(self, f, jobs, chunksize=1):
        self.asked += [j[2] for j in jobs]
        return [f(j) for j in jobs]
    imap = map
    def map_async(self, f, jobs, chunksize=1):
        done = self.map(f, jobs)
        return type("Later", (), {"get": lambda _: done})()


def test_what_the_harness_still_plays(monkeypatch):
    real = lambda j: (float(j[2] % 3 == 0), 0.0, 100 + j[2], 1.0, j[2] % 2, "maze")
    monkeypatch.setattr(gate, "_harness_side", real)
    quick = [(*real((0, 0, k))[:3], float("nan"), k % 2, "maze") for k in range(400)]
    go = lambda q, p, n=400: gate.harness_rounds("n", "o", n, 0, False, MAPS, 1, p, q)
    p = Pool(); R, how = go(quick, p)
    assert p.asked == list(range(gate.SAMPLE))[::-1] and len(R) == 400 and [r[2] for r in R] == [100 + k for k in range(400)] and "side by side, 48 of 48" in how
    p = Pool(); assert go(None, p)[0] == [real((0, 0, k)) for k in range(400)] and len(p.asked) == 400
    bad = [(*r[:2], r[2] + (k in (3, 20)), *r[3:]) for k, r in enumerate(quick)]  # two rounds a tick longer
    p = Pool(); R, how = go(bad, p)
    assert sorted(p.asked) == list(range(400)) and R == [real((0, 0, k)) for k in range(400)] and "2 of 48 came out otherwise" in how
    p = Pool(); assert len(go(quick[:20], p, 20)[0]) == 20 and len(p.asked) == 20
    row = gate._row("tournament_harness", go(quick, Pool())[0], ["maze"], how="x")
    assert row["kills"] == 1.0 and row["n"] == 400 and json.loads(json.dumps(row)) == row and row["win"] == round(134 / 400, 3)


@pytest.mark.skipif(not fastnet.available() or not fastfeat.available() or not Q.available(), reason="no fork, or a simulator without the Rust inputs or net")
def test_side_by_side_is_the_harness(tmp_path, monkeypatch):
    npz, other = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    S.export(save(tmp_path, "a", 1, clock=True), npz); S.export(save(tmp_path, "b", 2), other)
    monkeypatch.delenv("ALLEN_OLD_EXAM", raising=False)
    for opp, n in (("mickbot", 6), ("juker", 1), (other, 1)):
        gate._H.clear()
        old = [gate._harness_side((npz, opp, k, 70 + k, False, MAPS)) for k in range(n)]
        new = gate._side_by_side(npz, opp, n, 70, False, MAPS, 2)
        assert [r[:3] + r[4:] for r in new] == [r[:3] + r[4:] for r in old], opp
    gate._H.clear()
    assert gate._side_by_side(npz, "rival:ian", 4, 0, False, MAPS, 1) is None and gate._side_by_side(npz, "juker", 4, 0, False, ["volcano"], 1) is None
    monkeypatch.setenv("ALLEN_OLD_EXAM", "1"); assert gate._side_by_side(npz, "juker", 4, 0, False, MAPS, 1) is None


def test_practice_starts_are_played_as_their_map():
    """A run that starts half of its rounds at a doorway (D319): the match has no such map, and the gate must not go the slow way because of it."""
    assert gate.real_maps("maze,maze, maze~1,maze~3") == "maze,maze,maze,maze" and gate.real_maps("rooms,maze,enclosed") == "rooms,maze,enclosed"
    assert set(gate.real_maps(",".join(Q.MAPS + ["maze~2"])).split(",")) == set(Q.MAPS)


def test_the_whole_gate(monkeypatch, capsys):
    """The way through main: with the rounds side by side it says what it says without them, and it says how they were played."""
    real = lambda j: (float(j[2] % 5 != 0), 0.0, 100 + j[2] % 7, 1.0, j[2] % 2, j[5][(j[2] // 2) % len(j[5])])
    monkeypatch.setattr(gate, "_harness_side", real)
    monkeypatch.setattr(gate, "_train_side", lambda a: [(float(k % 5 != 0), 0.0, 100 + k % 7, 1.0, a[6], k % 3, 2.0) for k in range(a[2])])
    monkeypatch.setattr(S, "export", lambda *a: None)
    class Here(Pool):
        def __init__(self, n): super().__init__(); here.append(self)
        def __enter__(self): return self
        def __exit__(self, *a): pass
    monkeypatch.setattr(gate, "crew", lambda *_: type("C", (), {"Pool": Here}))
    monkeypatch.setenv("ALLEN_ARENAS", ",".join(["maze~1"] + MAPS[1:])); out = []
    for quick in (False, True):
        here = []; monkeypatch.setattr(gate, "_side_by_side", lambda npz, opp, n, seed, greedy, arenas, procs: [real((npz, opp, k, seed, greedy, arenas)) for k in range(n)] if quick else None)
        monkeypatch.setattr(sys, "argv", ["gate", "x.pt", "mickbot", "--episodes", "200", "--procs", "2"])
        assert gate.main() == 0
        L = capsys.readouterr().out.splitlines(); h = json.loads(L[1]); out.append((h.pop("how"), L[0], h, L[2:], len(here[0].asked)))
    assert out[0][1:4] == out[1][1:4] and out[0][3][-1].startswith("GATE PASS") and [x[4] for x in out] == [204, 52]  # with the four parts of the training side
    assert out[0][0] == "all in the harness" and out[1][0].startswith("side by side, 48 of 48")
