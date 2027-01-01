"""Speed 34: what several parts of a test file need is worked out by one of them. `bfu test` plays a long file in parts side by side, each a process of its own, and each made its own nets and played its own reference rounds."""
from __future__ import annotations

import os
import pickle
from pathlib import Path

_here: dict = {}


def once(name: str, make):
    """make(), from the first process of this `bfu test` run that asks; the others wait and read it. Outside of a run: worked out here, once. The name has to say all that it depends on."""
    d = os.environ.get("BFU_SHARE")
    if name not in _here and not (d and os.path.isdir(d)):
        _here[name] = make()
    elif name not in _here:
        import fcntl
        f = Path(d) / f"{name}.pkl"
        with open(Path(d) / f"{name}.lock", "w") as h:
            fcntl.flock(h, fcntl.LOCK_EX)  # let go when this process ends, whatever becomes of it: then the next one works it out
            if not f.exists():
                tmp = f.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(make())); tmp.replace(f)
        _here[name] = pickle.loads(f.read_bytes())
    return _here[name]


def a_match_says_the_same(tag: str, part: int, parts: int, who: dict, groups: list, slots: int = 5) -> list[dict]:
    """The quick exam against real matches in the tournament's own program, with the match bot in numpy. groups: [(jobs of the quick exam, those of them that are played for real too, which side has the shield)].
    The real matches are dealt out to `parts` tests that run side by side; the exam, always with all its jobs, is played by one of them. -> what the exam says, for each group"""
    from allen_bot import field_eval, quickexam as Q
    from bfu_sim.scoring import DeathMatchScore
    from tournament.backends import SimBackend
    be, bots, got = SimBackend(record_replays=False), {}, {}
    todo = [(g, j) for g, (_, real, _) in enumerate(groups) for j in real]
    for g, (a, b, k, seed) in todo[part * len(todo) // parts:(part + 1) * len(todo) // parts]:
        for s, x in enumerate((a, b)):
            if (s, x) not in bots:
                bots[s, x] = field_eval._make(who[x][1], 0, False)
        pair, score, shield = [bots[0, a], bots[1, b]], DeathMatchScore(2, 1000), groups[g][2]
        pair[0].seed, pair[1].seed = seed, seed + 101
        if shield is not None:
            seat = k % 2 if shield == "me" else 1 - k % 2; score.points[1 - seat] = 4; assert score.shielded_seats() == [seat]
        r = be.play_round(pair if k % 2 == 0 else pair[::-1], Q.MAPS[(k // 2) % 6], seed, scorer=score)
        got[g, (a, b, k, seed)] = (r.winner_seat, r.ticks)
    assert got

    def exam(jobs, shield):
        it = iter(jobs)
        return {j: (w, t) for j, w, _, t in Q.Table(who, slots, False, shield).play(lambda: next(it, None))}
    new = [once(f"{tag}-exam{g}", lambda: exam(jobs, shield)) for g, (jobs, _, shield) in enumerate(groups)]
    assert {(g, j): new[g][j] for g, j in got} == got, tag
    return new


def as_before(tag: str, part: int, parts: int, who: dict) -> None:
    """Net "a" against "b", 12 rounds of the quick exam and 6 for real; "deaf", the same net without the new inputs, 12 and 2"""
    jobs = {me: [(me, "b", k, 4000 + 7 * k) for k in range(12)] for me in ("a", "deaf")}
    a, deaf = a_match_says_the_same(tag, part, parts, who, [(jobs["a"], jobs["a"][:6], None), (jobs["deaf"], jobs["deaf"][:2], None)])
    assert len(a) == len(deaf) == 12 and list(a.values()) != [deaf["deaf", *j[1:]] for j in a], tag  # it listens
