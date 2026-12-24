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


def test_labels_say_what_was_pressed(tmp_path):
    """Every stored position goes with the buttons its move presses, and a moment is held out as a whole."""
    from allen_bot.lookahead import KINDS, Labels, ints
    from allen_bot.replays import CONFIRM, HOLD, label
    f = str(tmp_path / "l.npz")
    label(f, NET, "juker", 3, 1, M=6, N=48)
    z = np.load(f)
    assert len(z["obs"]) == len(z["act"]) == len(z["group"]) and (z["gain"] >= CONFIRM).all()
    for g in np.unique(z["group"]):
        i = z["group"] == g
        mv = int(z["move"][i][0])
        assert (z["move"][i] == mv).all() and i.sum() <= 2 * HOLD[KINDS[mv][0]]
        may = {tuple(ints(mv, k0, 2 * q)) for k0 in range(16) for q in range(HOLD[KINDS[mv][0]])}
        assert all(tuple(a) in may for a in z["act"][i])
    n = len(z["obs"])
    np.savez(f, obs=np.arange(100, dtype=np.float16)[:, None], act=np.zeros((100, 4), int), group=np.arange(100) // 5)
    L = Labels([f], 1.0, "cpu")
    a, b = {int(x) // 5 for x in L.test[0][:, 0]}, {int(x) // 5 for x in L.obs[:, 0]}
    assert len(a) == 2 and not a & b and n > 0
