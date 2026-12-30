"""The learning step replayed from recordings (graphed.py) learns what the step job by job learns. Needs an NVIDIA card."""
import copy
import os

import numpy as np
import pytest
import torch

from allen_bot import foresee as Q
from allen_bot.graphed import Steps, fused, set_lr
from allen_bot.lstm import Replay
from allen_bot.menu import MENU_NVEC
from allen_bot.policy import REC_W, TOTAL_FEAT_DIM_PATH, AllenPolicy, joint_logp_entropy
from allen_bot.privileged import PRIV_TOTAL_DIM
from allen_bot.teachers import OldSelf
from allen_bot.train_ppo import make_actor_opt, ppo_update

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # read when the card is first used; only then can it repeat itself
T, B, W = 16, 48, 16


def play(seed, n, overlap, temp, recorded, pull=0.0, hold=False, style=0):
    """n updates on made-up rollouts -> the policy, its optimizer, the numbers of every update, Steps."""
    torch.distributions.Distribution.set_default_validate_args(False)
    torch.manual_seed(seed), np.random.seed(seed)
    g = np.random.default_rng(seed)
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, critic_priv_dim=PRIV_TOTAL_DIM, critic_grid="small", lstm=W, menu=True, style=style).cuda()
    ao, co = make_actor_opt(p, 1e-3, 0.0), torch.optim.Adam(p.critic_parameters(), 1e-3, eps=1e-5, **fused(p.critic_parameters()))
    rnn, steps, out, sizes = Replay(p, T, 2 * T, 0.05 if not temp else 0.0), None, [], set()
    if overlap:
        rnn.player = copy.deepcopy(p)
    if pull:  # D249: towards another net, in part of the rows
        q = copy.deepcopy(p.state_dict())
        q["actor_heads.0.weight"] = q["actor_heads.0.weight"].roll(1, 0) * 30
        old = OldSelf(q, 2, p.obs_dim, "cuda", pull)
    for _ in range(n):
        rnd = lambda *s: torch.from_numpy(g.random(s).astype(np.float32)).cuda()
        obs, priv, fresh, mask = rnd(T, B, p.obs_dim), rnd(T, B, PRIV_TOTAL_DIM), g.random((T, B)) < 0.06, rnd(T, B) > 0.05
        facts = g.random((T, B, Q.N_FACTS)).astype(np.float32)
        rnn.add(obs, fresh, rnd(2, B, W), facts)
        act = torch.stack([torch.from_numpy(g.integers(0, k, (T, B))) for k in MENU_NVEC], -1).cuda()
        act[..., 0] = torch.stack([x.argmax(-1) for x in rnn.behaviour()[:1]], -1).reshape(T, B)  # a move that is open
        tm = 1.0 + rnd(T, B) if temp else None
        free = torch.from_numpy(g.random((T, B)) < 0.4).cuda() if hold else None  # --move-hold: the others were walks under way
        lp = lambda ls: joint_logp_entropy([torch.distributions.Categorical(logits=x if tm is None else x / tm.reshape(-1)[:, None]) for x in ls], act.reshape(T * B, -1), None if free is None else free.reshape(-1))[0].reshape(T, B).detach()
        logp, now = lp(rnn.behaviour()), lp(rnn.today()) if overlap else None
        if overlap:
            rnn.player.load_state_dict(p.state_dict())
        if recorded and steps is None and Steps.fits(rnn):
            steps = Steps(p, ao, co, rnn, clip_coef=0.2, ent_coef=0.003, max_grad_norm=0.5, button_ent=1.0, pull=pull)
        more = dict(b_teach=old.targets(obs, fresh, torch.from_numpy(g.integers(0, 4, (T, B))).cuda(), mask), teach_coef=pull) if pull else {}
        out.append(ppo_update(p, ao, co, obs, act, logp, rnd(T, B) - 0.5, rnd(T, B), mask, b_priv=priv, update_epochs=2, critic_extra_epochs=0, minibatch_size=256,
                              target_kl=0.01, ent_coef=0.003, b_temp=tm, rnn=rnn, b_logp_now=now, steps=steps, b_decided=free, **more))
    return p, ao, out, steps


def flat(p):
    return torch.cat([v.detach().reshape(-1).double() for v in p.state_dict().values() if v.is_floating_point()])


@pytest.mark.parametrize("overlap,temp,pull,hold,style", [(False, False, 0.0, False, 0), (True, False, 0.0, False, 0), (False, True, 0.0, False, 0), (False, False, 5.0, False, 0), (False, True, 5.0, False, 0), (True, False, 0.0, True, 0), (False, False, 0.0, False, 4)])
def test_same_learning(overlap, temp, pull, hold, style):
    """The card is told to repeat its own last bits: left alone, two runs of the very same way are 1 to 6% apart after four updates of made-up play, and nothing small shows.
    Recorded and job by job are then 2e-7 apart; a rate 1% off in the recording is 2e-3 or more."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        (old, _, a, _), (new, _, b, steps), (start, *_) = (play(3, n, overlap, temp, r, pull, hold, style) for n, r in ((4, False), (4, True), (0, False)))
    finally:
        torch.use_deterministic_algorithms(False)
    assert {k[0] for k, v in steps.done.items() if v is not None} == {"critic", "actor"}, "both are recorded"
    assert (flat(old) - flat(new)).norm() < 1e-4 * (flat(old) - flat(start)).norm()
    for x, y in zip(a, b):
        assert x["actor_epochs"] == y["actor_epochs"] and x["lr"] == pytest.approx(y["lr"])
        for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac", "explained_variance"):
            assert x[k] == pytest.approx(y[k], rel=0.05, abs=5e-3), k
        if pull:
            assert x["teach_kl"] > 1e-4 and x["teach_kl"] == pytest.approx(y["teach_kl"], rel=0.05)
    if style:  # D255: the gates, the trunk's new columns and the critic's learn too
        for g in (lambda p: p.actor_enc.style_gate.weight, lambda p: p.actor_enc.trunk[0].weight[:, -17:], lambda p: p.critic_enc.label_in.weight):
            assert g(start).abs().max() == 0 < g(new).abs().max()
    if hold:  # and it is not lost in both
        assert (flat(new) - flat(play(3, 4, overlap, temp, True)[0])).norm() > 1e-2 * (flat(new) - flat(start)).norm()
    if pull:  # and it is not lost in both
        assert (flat(new) - flat(play(3, 4, overlap, temp, True)[0])).norm() > 1e-2 * (flat(new) - flat(start)).norm()


def test_one_replayed_step_is_the_step():
    """From the very same weights and optimizers: recorded against job by job."""
    p, _, _, steps = play(4, 6, False, False, True)
    opts = (steps.ao, steps.co, steps.rnn.head_opt)
    every = [*p.parameters(), *steps.rnn.head.parameters()] + [v for o in opts for st in o.state.values() for v in st.values()]
    keep = [x.detach().clone() for x in every]
    for name in ("actor", "critic"):
        given = next({k: v.clone() for k, v in d[0].items()} for key, d in steps.done.items() if key[0] == name and d is not None)
        ends = []
        for step in (lambda **k: steps._run(name, getattr(steps, "_" + name), k), getattr(steps, "_" + name)):
            with torch.no_grad():
                for x, y in zip(every, keep):
                    x.copy_(y)
            ends.append((step(**given), torch.cat([(x.detach() - y).reshape(-1).double() for x, y in zip(every[:-1], keep)])))
        (o1, d1), (o2, d2) = ends
        assert d2.norm() > 0 and (d1 - d2).norm() < 1e-3 * d2.norm()
        assert torch.allclose(o1, o2, rtol=1e-3, atol=1e-5)


def test_the_learning_rate_reaches_a_recording():
    p, ao, _, steps = play(5, 7, False, False, True)
    set_lr(ao, 0.0)
    w = [x.detach().clone() for x in p.actor_parameters()]
    cut = next({k: v.clone() for k, v in d[0].items()} for key, d in steps.done.items() if key[0] == "actor" and d is not None)
    steps.actor(cut)
    assert all(torch.equal(x, y) for x, y in zip(w, p.actor_parameters()))
    set_lr(ao, 1e-3)
    steps.actor(cut)
    assert not all(torch.equal(x, y) for x, y in zip(w, p.actor_parameters()))


def test_rows_that_fill_up_count_nothing():
    p, _, _, steps = play(6, 7, False, False, True)
    q = copy.deepcopy(p)
    f, rows = steps.fix, torch.arange(50, device="cuda")
    want = 0.5 * ((q.get_value(f["obs"][rows], priv=f["priv"][rows]) - f["ret"][rows]) ** 2).mean()
    assert float(steps.critic(rows, 256)) == pytest.approx(float(want), rel=1e-4)


def test_saved_and_loaded_again(tmp_path):
    p, ao, _, _ = play(7, 7, False, False, True)
    torch.save(ao.state_dict(), tmp_path / "o.pt")
    again = make_actor_opt(p, 1e-3, 0.0)
    again.load_state_dict(torch.load(tmp_path / "o.pt", map_location="cuda", weights_only=False))
    for x in p.actor_parameters():
        x.grad = torch.ones_like(x)
    again.step()
    assert float(next(iter(again.state.values()))["step"]) == float(next(iter(ao.state.values()))["step"]) + 1
