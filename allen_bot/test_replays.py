"""D138. Replays from a moment have to be real continuations: a forced move is what gets played, and nothing leaks between jobs."""
import os

import numpy as np
import pytest

NET = next((f for f in ("runs/xs/TK_s0/final.pt", "runs/mr/GN_s0.pt") if os.path.exists(f)), None)
pytestmark = pytest.mark.skipif(NET is None, reason="needs a trained net in runs/")


def test_every_job_starts_from_its_moment_and_plays_its_move():
    from allen_bot.lookahead import KINDS, _ask, _env, ints
    from allen_bot.replays import HOLD, OWN, Queue
    env, p = _env(NET, [("juker", 1.0)], 4, 6)
    q = Queue(env)
    env.mid = q
    got = []
    for t in range(120):
        _, a, _ = _ask(p, env)
        env.step(a); env.pop_infos()
        e = t % 6
        if t > 60 and t % 9 == 0 and env.alive[e, 0] and env.seat_alive[e, 1] and len(got) < 3:
            m = q._cut(q.ring[-1], e)
            m.update(kind="x", k0=5)
            got.append(m)
    assert len(got) == 3
    seen, step = [], env.step

    def spy(a):
        for e in range(env.N):
            if q.job[e] is not None and q.age[e] == 1:  # its first decision: still exactly the saved moment
                seen.append((q.job[e][0], env.raw277[e, 0].copy(), a[e].copy()))
        return step(a)
    env.step = spy
    moves = [OWN, KINDS.index(("dash", 2)), KINDS.index(("throw", 0))]
    jobs = [((k, mv), m, mv) for k, m in enumerate(got) for mv in moves for _ in range(4)]
    r = q.play(p, jobs)
    assert {k: len(v) for k, v in r.items()} == {(k, mv): 4 for k in range(3) for mv in moves}
    assert len(seen) == len(jobs)
    for (k, mv), raw, act in seen:
        assert np.array_equal(raw, got[k]["env"]["raw277"][0]), "did not start from its moment"
        if mv != OWN:
            assert np.array_equal(act, ints(mv, 5, 0))
