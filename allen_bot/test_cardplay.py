"""cardplay.py: the graphics card says what the workers' own nets say, to rounding; and a rollout played with its answers is the same rollout."""
import os

import numpy as np
import pytest
import torch

from allen_bot.test_fastinputs import EVENT

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
KW = dict(learner_seats=1, active_players=2, oob_feats=True, path_feats=True, grid_feats=True, recall_feats=True, menu=True, true_inputs=True, frame_skip=2)


def net(obs_dim: int, seed: int, lstm: int, device="cpu", **k):
    """An untrained one that has opinions: its last layers start near zero."""
    from allen_bot.policy import AllenPolicy
    torch.manual_seed(seed)
    p = AllenPolicy(obs_dim=obs_dim, menu=True, rel=True, true=True, lstm=lstm, **k).eval()
    with torch.no_grad():
        for h in p.actor_heads:
            h.weight.normal_(0, .15)
        if lstm:
            p.actor_enc.core.out.weight.normal_(0, .1)
    for x in p.parameters():
        x.requires_grad_(False)
    return p.to(device)


def twin(p):
    q = type(p).from_checkpoint({k: v.cpu() for k, v in p.state_dict().items()}, obs_dim=p.obs_dim, device="cuda", actor_only=True).eval()
    return q


@pytest.mark.parametrize("fast", ("0", "1"))
def test_every_answer_of_real_play(monkeypatch, fast):
    """fast=0: against torch on the CPU, 1: against the workers' net in Rust."""
    from allen_bot.cardplay import Card, buffers
    from allen_bot.env import AllenVecEnv
    from allen_bot.fastnet import attach
    from allen_bot.lstm import Runner
    from allen_bot.snapshot import SnapshotPool, pool_member
    monkeypatch.setenv("ALLEN_ARENAS", EVENT), monkeypatch.setenv("ALLEN_FAST_NET", fast)
    n = 48
    env = AllenVecEnv(num_envs=n, seed=3, seat_flip=.5, **KW)
    me = net(env.obs_dim, 1, 128)
    foes = [net(env.obs_dim, 2, 0), pool_member("aimbot:1.0"), net(env.obs_dim, 3, 64)]
    pool = SnapshotPool(None, "cpu", seed=1)
    for f in foes:
        pool.add_net(f)
    pool.fixed_weights = [3, 1, 3]  # both get more rows than the first recording has room for
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(n):
        env._draw_opponents(e)
    card_me, card_foes = twin(me), {k: twin(foes[k]) for k in (0, 2)}
    box = {k: np.zeros(s, d) for k, (s, d) in buffers(card_me, card_foes, n, n).items()}
    card, run = Card(card_me, card_foes, box), Runner(me, n)
    for p in (me, foes[0], foes[2]):
        attach(p)
    obs, fresh, far, asked, news = env.reset(None), np.ones(n, bool), 0.0, 0, 0
    for t in range(240):
        pool.ask_card(env, box, {0, 2})
        q = pool._asked
        pool._told = None, ()  # the opponents play what their own nets say, and those are compared
        card.answer(obs, fresh)
        lg = run.logits(torch.from_numpy(obs))
        want, got = torch.cat(lg, -1).numpy(), box["say"]
        assert np.array_equal(want < -1e6, got < -1e6), "what the rules forbid"
        ok = want > -1e6
        far = max(far, float(np.abs(want - got)[ok].max()))
        for k in (0, 2):
            r = q["rows"][q["idx"] == k]
            asked += len(r)
            if not len(r):
                continue
            x = torch.from_numpy(q["feat"][r])
            if k == 2:
                m = pool.mem.get(id(foes[2]))
                m = torch.zeros(2, n, 64) if m is None else m.clone()
                m[:, torch.from_numpy(q["reset"].reshape(-1))] = 0
                w = foes[2].step(x, m[:, r])[0]
            else:
                w = foes[0].actor_logits(x)
            w = torch.cat(w, -1).numpy()
            ok = w > -1e6
            far = max(far, float(np.abs(w - box["opp"][r, :w.shape[1]])[ok].max()))
        a = torch.stack([torch.distributions.Categorical(logits=x).sample() for x in lg], -1).numpy()
        obs = env.step(a)[0]
        fresh = env.ended.copy()
        news += int(fresh.sum())
        run.reset(fresh)
    print("largest difference", far, "opponents asked", asked, "rounds", news, "room", card.room)
    assert far < 2e-3 and asked > 3000 and news > 5 and max(card.room.values()) > 16


def test_the_same_rollouts(tmp_path):
    """Worker processes, the same dice, the nets here or there: the same play. A draw on the very edge may fall to the other side, after which that worker's play is another."""
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.snapshot import SnapshotPool, pool_member
    os.environ.update(ALLEN_ARENAS=EVENT, ALLEN_WORKER_THREADS="1")
    probe = ParallelAllenEnv(workers=1, num_envs=1, seed=0, **KW)
    dim = probe.obs_dim
    probe.close()
    foe = net(dim, 2, 0)
    torch.save(foe.state_dict(), tmp_path / "foe.pt")
    names, weights = [str(tmp_path / "foe.pt"), "mickbot", "aimbot:1.0"], [2, 1, 1]
    me = net(dim, 1, 128, "cuda")
    keep = ("obs", "act", "rew", "term", "mask", "fresh", "died", "state")
    plays, infos = [], []
    for on in (False, True):
        env = ParallelAllenEnv(workers=2, num_envs=32, seed=5, seat_flip=.5, **KW)
        pool = SnapshotPool(None, "cuda", seed=5)
        for c in names:
            pool.add_net(pool_member(c, obs_dim=dim, device="cuda"))
        env.set_pool(pool, dict(ckpts=names, weights=weights, live=False, max_size=8, prob=1.0, by_time=True))
        env.setup_rollouts(16, 128)
        if on:
            env.play_on_card(me)
        got = []
        for i in range(14):
            r, _ = env.rollout(me.actor_state_dict())
            got.append({k: r[k].copy() for k in keep})
            if on:
                assert np.array_equal(env.card.seen.cpu().numpy(), r["obs"][:16])
            with torch.no_grad():  # the net learns between two rollouts
                g = torch.Generator("cuda").manual_seed(i)
                for p in me.actor_parameters():
                    p.add_(torch.randn(p.shape, device="cuda", generator=g) * 1e-3)
        infos.append(env.pop_infos())
        plays.append(got)
        env.close()
        with torch.no_grad():
            me.load_state_dict(net(dim, 1, 128, "cuda").state_dict())
    same = [[all(np.array_equal(a[k][:, lo:lo + 16], b[k][:, lo:lo + 16]) for k in keep[:-1]) for lo in (0, 16)] for a, b in zip(*plays)]
    print("rollouts alike, by worker:", same, "rounds", len(infos[0]), len(infos[1]))
    far = max(float(np.abs(a["state"][:, lo:lo + 16] - b["state"][:, lo:lo + 16]).max()) for i, (a, b) in enumerate(zip(*plays)) for j, lo in enumerate((0, 16)) if same[i][j])
    assert far < 1e-3 and len(infos[0]) > 3
    assert sum(map(sum, same)) >= 20  # of 28
