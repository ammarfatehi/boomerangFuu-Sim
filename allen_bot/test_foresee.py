"""D159: the answers about the next half second are right, belong to the right rows, and training on them reaches the memory."""
import numpy as np
import pytest
import torch

from allen_bot import foresee as Q
from allen_bot.lstm import Replay, Runner
from allen_bot.menu import MOVES
from allen_bot.test_lstm import Toy, _loud


def _facts(R, B, seed=0):
    g = np.random.default_rng(seed)
    f = np.zeros((R, B, Q.N_FACTS), np.float32)
    f[..., :4] = np.cumsum(g.normal(0, 0.2, (R, B, 4)), 0)
    f[..., 4] = g.random((R, B)) < 0.8
    f[..., 5:7] = np.where(g.random((R, B, 2)) < 0.05, 1.0, 0.1)
    f[..., 7] = np.cumsum(g.random((R, B)) < 0.03, 0) * 0.1
    f[..., 11] = g.random((R, B)) < 0.03
    f[..., 10], f[..., 12] = 1.0, 1.0
    for e in range(B):  # a round is over at the step before a new one starts; sometimes I die in it, and may lie dead for a while
        for t in np.nonzero(f[1:, e, 11])[0]:
            f[t, e, 8 if g.random() < 0.5 else 9] = 1
        t = int(g.integers(0, R)); f[t, e, 8] = 1; k = t + 1
        while k < R and not f[k, e, 11]:
            f[k, e, [10, 5, 6]] = 0; f[k, e, 8] = 0; k += 1
    return f


def test_answers_match_a_slow_reading_of_the_rules():
    R, B = 200, 6
    f = _facts(R, B)
    yes, ok, xy, oxy = Q.answers(f)
    n = np.zeros(Q.N_YES, int)
    for t in range(R - Q.H):
        for e in range(B):
            alive = f[t, e, 10] > 0.5
            if not alive:
                assert not ok[t, e].any() and not oxy[t, e].any()
                continue
            end = next((k for k in range(t + 1, t + Q.H + 1) if f[k, e, 11] or not f[k, e, 10]), None)  # first row that is no longer this round alive
            rows = range(t + 1, end if end else t + Q.H + 1)
            did = [any(f[k, e, c] > f[k - 1, e, c] + by for k in rows) for c, by in ((6, 0.2), (5, 0.2), (7, 0.01))]
            for q in range(3):
                assert ok[t, e, q] == (did[q] or end is None), (t, e, q)
                if ok[t, e, q]:
                    assert yes[t, e, q] == did[q]; n[q] += did[q]
            stop = next((k for k in range(t + 1, t + Q.H) if f[k, e, 11]), t + Q.H)
            for q, c in ((3, 8), (4, 9)):
                want = any(f[k, e, c] > 0.5 for k in range(t, stop))
                assert ok[t, e, q] and yes[t, e, q] == want; n[q] += want
            for i, (c, h) in enumerate(((0, Q.NEAR), (0, Q.H), (2, Q.NEAR), (2, Q.H))):
                good = not any(f[k, e, 11] for k in range(t + 1, t + h + 1)) and f[t + h, e, 10] > 0.5
                if c == 2:
                    good = good and f[t, e, 4] > 0.5 and f[t + h, e, 4] > 0.5 and f[t, e, 7] == f[t + h, e, 7]
                assert oxy[t, e, 2 * i] == good
                if good:
                    assert np.allclose(xy[t, e, 2 * i:2 * i + 2], (f[t + h, e, c:c + 2] - f[t, e, c:c + 2]) / Q.SCALE, atol=1e-5)
    assert (n > 20).all(), n


def test_the_questions_leave_the_moves_alone_and_reach_the_memory():
    torch.manual_seed(1); np.random.seed(1)
    T, B, D = 16, 40, 5
    p = _loud(Toy(D, 12))
    run, rep, rng, fresh = Runner(p, B), Replay(p, T, 48, 0.1), np.random.default_rng(2), np.ones(B, bool)
    F, before = _facts(T * 8, B, 3), None
    buf = torch.zeros(T, B, D)  # reused, as in training
    for r in range(8):
        buf.copy_(torch.randn(T, B, D)); fr, st, played = np.zeros((T, B), bool), run.state.clone(), []
        for t in range(T):
            fr[t] = fresh
            with torch.no_grad():
                played.append(run.logits(buf[t])[0])
            fresh = rng.random(B) < 0.03
            run.reset(fresh)
        F[r * T:(r + 1) * T, :, 11] = fr
        rep.add(buf, fr, st, F[r * T:(r + 1) * T])
        played = torch.stack(played)
        assert torch.allclose(rep.behaviour()[0].reshape(T, B, -1), played, atol=1e-5)
        s, k = rep.batches(np.ones((T, B), bool), 10 * T)[0]
        t, j = np.divmod(k, len(s))
        assert torch.allclose(rep.logits(s, k)[0], played[t, s[j]], atol=1e-5)
        assert (rep.aux is None) == (r == 0)
        if r:
            want = Q.answers(F[:(r + 1) * T])
            for a, b in zip(rep.truth, want):
                assert np.array_equal(a.numpy(), b[(r - 1) * T:][:T].astype(np.float32)), "an answer must belong to the rollout before"
            p.zero_grad(); rep.aux_loss().backward()
            assert p.head.weight.grad is None and p.actor_enc.core.lstm.weight_ih_l0.grad.abs().sum() > 0 and p.actor_enc.f.weight.grad.abs().sum() > 0


def test_asked_of_the_rows_that_were_played():
    """The hidden layer the questions read is the one the player had at that row: with a head that copies it, the answers come out."""
    torch.manual_seed(4); np.random.seed(4)
    T, B, D = 16, 12, 5
    p = _loud(Toy(D, 12)); run, rep = Runner(p, B), Replay(p, T, 32, 0.1)
    seen = []
    p.head.register_forward_hook(lambda m, i, o: seen.append(i[0].detach().clone()))
    rng, F = np.random.default_rng(0), _facts(T * 5, B, 1)
    last, fresh = None, np.ones(B, bool)
    for r in range(5):
        o, fr, st, seen[:] = torch.randn(T, B, D), np.zeros((T, B), bool), run.state.clone(), []
        for t in range(T):
            fr[t] = fresh
            with torch.no_grad():
                run.logits(o[t])
            fresh = rng.random(B) < 0.05; run.reset(fresh)
        now = torch.stack(seen)
        rep.add(o, fr, st, F[r * T:(r + 1) * T])
        if r:
            got = []
            h = rep.head.register_forward_hook(lambda m, i, o: got.append(i[0].detach().clone()))
            np.random.seed(r); half = np.random.permutation(T * B)[:T * B // 2]; np.random.seed(r)
            rep.logits(np.arange(B), np.arange(T * B)); h.remove()
            assert torch.allclose(got[0], last.reshape(T * B, -1)[half], atol=1e-5)
        last = now


def test_a_perfect_guess_scores_zero_and_few_rows_count_little():
    yes, ok, xy, oxy = (torch.from_numpy(a.reshape(-1, a.shape[-1]).astype(np.float32)) for a in Q.answers(_facts(300, 20)))
    right = torch.cat([yes * 40 - 20, xy], 1)
    assert Q.loss(right, yes, ok, xy, oxy).max() < 1e-3
    q = (yes * ok).sum(0) / ok.sum(0)
    avg = torch.cat([torch.logit(q).expand(len(yes), -1), torch.zeros(len(yes), Q.N_XY)], 1)
    want = -(q * q.log() + (1 - q) * (1 - q).log()) / torch.tensor(Q.AVERAGE[:Q.N_YES])
    assert torch.allclose(Q.loss(avg, yes, ok, xy, oxy)[:Q.N_YES], want, atol=1e-3)
    one = torch.zeros_like(oxy); one[0] = 1
    assert Q.loss(avg, yes, ok, xy + 1, one)[Q.N_YES:].max() < 1.0 and Q.loss(avg, yes, ok * 0, xy, oxy * 0).abs().sum() == 0


def test_every_swing_counts_also_one_that_parries_at_once():
    """D243: with the game's own clocks (--true-critic) a swing that parries within the same decision leaves 1.17 and not 1: 12% of the swings of a d73 match were answered "he does not slash"."""
    from allen_bot.env import AllenVecEnv
    from allen_bot.snapshot import SnapshotPool, pool_member
    n = 48; env = AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, seed=7, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, recall_feats=True, menu=True, true_inputs=True, true_critic=True, round_end_early=True)
    pool = SnapshotPool(None, "cpu", seed=0); [pool.add_net(pool_member(c, obs_dim=env.obs_dim, device="cpu")) for c in ("mickbot", "juker")]; env.pool, env.snapshot_prob = pool, 1.
    for e in range(n): env._draw_opponents(e)
    env._refresh_features(np.ones(n, bool)); tick, now, R, swings, both = env._tick, [], {k: [] for k in ("obs", "priv", "rew", "died", "mask", "fresh")}, [], 0

    def ticked(*a, **k): out = tick(*a, **k); now.append((np.asarray(out[6])[:, 1, 14] + np.asarray(env.vec.get_tick_extra())[:, 1, 0], np.asarray(out[3]) | np.asarray(out[4]))); return out
    env._tick = ticked; r, fresh = np.random.default_rng(0), np.ones(n, bool); o, p = env.learner_obs(), env.privileged_obs()
    for _ in range(900):
        d = r.choice([0, 1, 15, 25, 33, 34, 35], n, p=[.3, .1, .1, .3, .1, .05, .05]); a = np.stack([d] + [np.zeros(n, np.int64)] * 3, -1); now.clear()
        for k, v in (("obs", o[:, :1200].copy()), ("priv", p.copy()), ("fresh", fresh)): R[k].append(v)
        o, w, _, _, m = env.step(a); p = env.privileged_obs(); fresh = env.ended.copy()
        for k, v in (("rew", w), ("died", env.died.reshape(-1).copy()), ("mask", m)): R[k].append(v)
        z, live = np.zeros(n, int), np.ones(n, bool)
        for x, fin in now: z += x * live; live &= ~fin
        swings.append(z)
    f = Q.facts(**{k: np.stack(v) for k, v in R.items()}); yes, ok, *_ = Q.answers(f); T, s, rnd = len(yes), np.stack(swings) > 0, np.cumsum(f[..., 11] > .5, 0)
    truth = np.any([s[j:j + T] & (rnd[j + 1:j + 1 + T] == rnd[:T]) for j in range(Q.H)], 0); g = ok[..., 0]; both = (f[1:, :, 6] > 1.001) & s[:-1] & (rnd[1:] == rnd[:-1])
    print("swings", s.sum(), "with a parry at once", both.sum(), "yes", (truth & g).sum()); assert both.sum() > 5 and (truth & g).sum() > 300 and (truth & g & (yes[..., 0] < .5)).sum() <= .003 * (truth & g).sum() and not (~truth & g & (yes[..., 0] > .5)).any(), (both.sum(), (truth & g & (yes[..., 0] < .5)).sum(), (~truth & g & (yes[..., 0] > .5)).sum())


def test_facts_from_real_rounds():
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.policy import AllenPolicy
    T = 128
    env = ParallelAllenEnv(workers=2, num_envs=12, seed=5, learner_seats=1, active_players=2, obs_version=2, frame_skip=2,
                           oob_feats=True, grid_feats=True, path_feats=True, true_inputs=True, recall_feats=True, menu=True)
    try:
        torch.manual_seed(0)
        p = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, lstm=8, menu=True, rel=True, true=True).eval()
        env.setup_rollouts(T, 8)
        F, M = [], []
        for _ in range(8):
            r, _i = env.rollout(p.actor_state_dict())
            F.append(Q.facts(*(r[k][:T] for k in ("obs", "priv", "rew", "died", "mask", "fresh"))))
            M.append(Q.more_facts(F[-1], r["obs"][:T], r["act"][..., 0]))
        F, I = np.concatenate(F), env.pop_infos()
        M = np.concatenate(M)
        threw = np.nonzero((M[1:, :, 7] > M[:-1, :, 7] + 0.01) & (M[1:, :, 11] < 0.5) & (M[1:, :, 10] > 0.5) & (M[1:, :, 12] > 0.5))
        assert len(threw[0]) > 5 and M[:-1][threw][:, 13].mean() > 0.9 and M[1:][threw][:, 13].mean() < 0.25, "he holds a disc until he throws it (some bounce straight back into his hand)"
        assert (M[..., 15] >= 0).sum() > 20 and M[..., 15].max() == 7
        deaths, over = sum(i["deaths"] for i in I), F[..., 11].sum() - 12
        assert len(I) >= 10 and deaths <= F[..., 8].sum() <= deaths + 12, (len(I), deaths, F[..., 8].sum(), over)
        step = np.abs(np.diff(F[..., :2], axis=0)).max(-1)
        ok = (F[1:, :, 11] < 0.5) & (F[1:, :, 10] > 0.5) & (F[:-1, :, 10] > 0.5) & (F[1:, :, 12] > 0.5) & (F[:-1, :, 12] > 0.5)
        assert np.quantile(step[ok], 0.99) < 1.5, "the enemy moves a little per decision, so its place is read right"
    finally:
        env.close()

def test_more_answers_match_a_slow_reading_and_do_not_move_the_others():
    R, B = 400, 8
    g, f = np.random.default_rng(3), _facts(R, B, 5)
    f[..., 9] = np.maximum(f[..., 9], g.random((R, B)) < 0.03)
    move = g.integers(0, len(Q.KIND), (R, B))
    obs = np.zeros((R, B, Q.OPP_SLICE_START + 16), np.float32); obs[..., 6], obs[..., Q.OPP_SLICE_START + 7] = g.random((R, B)) < 0.6, g.random((R, B)) < 0.4
    m = Q.more_facts(f, obs, move); yes, ok = Q.more_answers(m)
    for a, b in zip(Q.answers(m), Q.answers(f)):
        assert np.array_equal(a, b)
    n = np.zeros(4, int)
    for t in range(R - Q.H):
        for e in range(B):
            here = lambda k: not any(f[j, e, 11] for j in range(t + 1, k + 1))  # still the same round
            alive, end = f[t, e, 10] > 0.5, t + Q.H
            assert (ok[t, e, :2] == (alive and f[end, e, 10] > 0.5 and here(end))).all()
            if ok[t, e, 0]:
                assert yes[t, e, 0] == obs[end, e, Q.OPP_SLICE_START + 7] and yes[t, e, 1] == obs[end, e, 6]; n[:2] += yes[t, e, :2].astype(int)
            kind, angle = MOVES[move[t, e]]
            want = [alive and kind == "slash" and abs(angle - i * np.pi / 4) < 1e-6 for i in range(8)]
            assert (ok[t, e, 2:] == want).all()
            if any(want):
                kill = any(f[k, e, 9] > 0.5 and here(k) for k in range(t, t + Q.NEAR))
                assert yes[t, e, 2:].sum() == kill; n[2] += kill; n[3] += not kill
    assert (n > 20).all(), n


def test_more_questions_in_an_update():
    torch.manual_seed(1); np.random.seed(1)
    T, B, D = 16, 40, 5
    p = _loud(Toy(D, 12)); run, rep, g = Runner(p, B), Replay(p, T, 48, 0.1, True), np.random.default_rng(2)
    f = _facts(T * 3, B, 3); obs = g.random((T * 3, B, Q.OPP_SLICE_START + 16)).astype(np.float32)
    f = Q.more_facts(f, obs, g.integers(0, len(Q.KIND), (T * 3, B)))
    for r in range(3):
        x, st = torch.randn(T, B, D), run.state.clone()
        with torch.no_grad():
            for t in range(T):
                run.logits(x[t])
        rep.add(x, np.zeros((T, B), bool), st, f[r * T:(r + 1) * T])
        s, k = rep.batches(np.ones((T, B), bool), B * T)[0]
        rep.logits(s, k)
        if r:
            assert rep.aux.shape == (Q.N_YES + len(Q.WHERE) + len(Q.MORE),) and torch.isfinite(rep.aux).all()
            for a, b in zip(rep.truth[4:], Q.more_answers(f[:(r + 1) * T])):
                assert np.array_equal(a.numpy(), b[(r - 1) * T:][:T].astype(np.float32))
            for i in range(1, 4):  # each new question alone reaches the encoder
                p.zero_grad(); rep.aux[-i].backward(retain_graph=True); assert p.actor_enc.f.weight.grad.abs().sum() > 0
    right = torch.cat([rep.truth[0] * 40 - 20, rep.truth[2], rep.truth[4] * 40 - 20], -1).reshape(T * B, -1)
    assert Q.loss(right, *[a.reshape(T * B, -1) for a in rep.truth]).max() < 1e-3


def test_who_holds_a_disc_is_what_the_simulator_says():
    from allen_bot.env import AllenVecEnv
    env = AllenVecEnv(num_envs=16, seed=3, learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True,
                      true_inputs=True, recall_feats=True, menu=True)
    g, seen = np.random.default_rng(0), []
    for _ in range(400):
        o, raw = np.array(env.learner_obs()), env.obs[:, :2, 6] > 0.5
        m = Q.more_facts(np.zeros((1, 16, Q.N_FACTS), np.float32), o[None], np.zeros((1, 16), int))[0, :, Q.N_FACTS:]
        there = (o[:, Q.OPP_SLICE_START + 4] > 0.5) & env.alive[:, 0]
        assert (m[there, 0] == raw[there, 1]).all() and (m[there, 1] == raw[there, 0]).all()
        seen.append(raw[there]); env.step(np.concatenate([g.integers(0, len(Q.KIND), (16, 1)), np.zeros((16, 3), int)], -1)); env.pop_infos()
    r = np.concatenate(seen); assert (r.mean(0) > 0.05).all() and (r.mean(0) < 0.95).all() and (r[:, 0] != r[:, 1]).mean() > 0.05, r.mean(0)


def test_a_kill_counts_also_when_i_die_in_the_same_decision():
    from allen_bot.privileged import PRIV_TOTAL_DIM
    n = 4; o, p, f = np.zeros((1, n, 1200), np.float32), np.zeros((1, n, PRIV_TOTAL_DIM), np.float32), np.zeros((1, n), bool); rew, died = np.array([[1., .2, -.8, 0.]], np.float32), np.array([[False, True, True, False]])
    x = Q.facts(o, p, rew, died, ~f, f, death=-.8); np.testing.assert_array_equal(x[0, :, 8:10], [[0, 1], [1, 1], [1, 0], [0, 0]])


def test_a_jump_through_a_portal_is_no_move():
    """D318: whoever goes through a portal, or is seen through one from now on, jumps; where he is half a second later is then no answer. Everything else counts as before"""
    f = _facts(200, 6, 3); f[..., 11] = 0; f[..., 8:11] = 0, 0, 1; f[..., 4] = 1; f[..., 7] = 0; _, _, xy, ok = Q.answers(f); g = f.copy(); g[100:, 2, :2] += 20; g[50:, 4, 2] -= 20; _, _, new, here = Q.answers(g)
    gone = ok & ~here; want = np.zeros_like(gone)
    for c, h in ((0, Q.NEAR), (2, Q.H)): want[100 - h:100, 2, c:c + 2] = True
    for c, h in ((4, Q.NEAR), (6, Q.H)): want[50 - h:50, 4, c:c + 2] = True
    assert ok.all() and np.array_equal(gone, want); np.testing.assert_allclose(np.where(here, new, 0), np.where(here, xy, 0), atol=1e-5)
