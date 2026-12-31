"""D185: the auto router as a net of its own."""
import numpy as np
import pytest
import torch

from allen_bot import goals as G
from allen_bot.policy import AllenPolicy
from allen_bot.privileged import PRIV_TOTAL_DIM
from allen_bot.recall import GOAL_W, REC_W
from allen_bot.features import TOTAL_FEAT_DIM_PATH
from allen_bot.router import AHEAD, NEAR, Coach, near_the_end

D = TOTAL_FEAT_DIM_PATH + REC_W + GOAL_W


def _net(router=True, w=0, seer=0):
    torch.manual_seed(3)
    return AllenPolicy(obs_dim=D, critic_priv_dim=PRIV_TOTAL_DIM, menu=True, rel=True, true=True, goals=True, lock=True, lstm=16, seer=seer, router=router, router_lstm=w)


def test_the_main_net_starts_as_without_it_and_a_checkpoint_knows():
    a, b = _net(False).state_dict(), _net(w=8); s = b.state_dict()
    assert all(torch.equal(v, s[k]) for k, v in a.items()) and any(k.startswith("actor_enc.router.") for k in s)
    c = AllenPolicy.from_checkpoint(s, obs_dim=D, critic_priv_dim=PRIV_TOTAL_DIM); assert c.router and c.mem_w == 24 and c.arch == b.arch


def test_same_inputs_and_the_prediction_net_goes_into_both():
    p = _net(seer=32); e, r = p.actor_enc, p.actor_enc.router.enc
    assert e.trunk[0].in_features == r.trunk[0].in_features and r.seer is e.seer
    o = torch.randn(4, D); e.seer.sd.fill_(1.); e.seer.b2.normal_(); st = torch.zeros(2, 4, p.mem_w)
    was, _ = p.step(o, st); e.seer.b2.add_(3.); now, _ = p.step(o, st)
    assert (was[0] - now[0]).abs().max() > 0 and (was[1] - now[1])[now[1] > -1e6].abs().max() > 0


def test_only_the_time_before_a_kill_or_death():
    ev, fr = torch.zeros(200, 2, dtype=torch.bool), torch.zeros(200, 2, dtype=torch.bool); ev[150, 0] = True; fr[100, 0] = True; ev[50, 0] = True; fr[51, 0] = True
    m = near_the_end(ev, fr)
    assert m[:51, 0].all() and not m[51:100, 0].any() and m[100:151, 0].all() and not m[151:, 0].any() and not m[:, 1].any()
    ev[:] = False; fr[:] = False; ev[180, 1] = True; assert near_the_end(ev, fr)[:, 1].nonzero()[0] == 180 - NEAR


@pytest.mark.parametrize("w", [0, 8])
def test_it_learns_which_place_wins_and_nothing_else_moves(w):
    """Naming spot 1 brings the kill, anything else the death. The rounds without an end teach nothing."""
    p = _net(w=w); r = p.actor_enc.router; T, B = 16, 96; rng = torch.Generator().manual_seed(1); before = {k: v.clone() for k, v in p.state_dict().items()}
    assert {id(x) for x in p.actor_parameters()}.isdisjoint({id(x) for x in r.parameters()})
    c = Coach(r, T, .998, .001, lr=1e-3, seats=32); o = torch.randn(T, B, D, generator=rng) * .1; g = o[..., -GOAL_W:]; g[:] = 0; g[..., 0:4 * G.N_GOALS:4] = 1.
    zero, no = torch.zeros(T, B), torch.zeros(T, B, dtype=torch.bool); share, used = [], []
    for i in range(12 * (AHEAD // T)):
        with torch.no_grad(): a = torch.distributions.Categorical(logits=r.run(o, no, torch.zeros(2, B, w) if w else None)).sample().reshape(T, B)
        good = (a == G.SPOT).float().mean(0) > 1.5 / G.N_GOALS; rew = zero.clone(); died = no.clone(); half = torch.arange(B) < B // 2
        rew[-1] = torch.where(good, 1., -.15) * half; died[-1] = half & ~good; term = no.clone(); term[-1] = half; fresh = no.clone(); fresh[0] = True
        c.add(o, a, zero, rew, term, ~no, died, fresh, torch.zeros(2, B, w)); s = c.update(torch.zeros(B)); share.append(float((a == G.SPOT).float().mean())); used += [s["used"]] if s else []
    print(w, share[0], share[-1], used); assert share[-1] > 2.5 * share[0] and used and max(used) <= .51
    now = p.state_dict(); moved = {k for k in now if not torch.equal(now[k], before[k])}; assert moved and all(k.startswith("actor_enc.router.") for k in moved)


def test_no_ends_no_lesson():
    p = _net(); c = Coach(p.actor_enc.router, 16, .998, .001); z, no = torch.zeros(16, 48), torch.zeros(16, 48, dtype=torch.bool); before = [x.clone() for x in c.params]
    for i in range(2 * AHEAD // 16): s = c.add(torch.zeros(16, 48, D), z.long(), z, z, no, ~no, no, no, torch.zeros(2, 48, 0)) or c.update(z[0])
    assert s == {"used": 0.0} and all(torch.equal(a, b) for a, b in zip(before, c.params))


def test_the_workers_carry_both_memories_and_training_sees_what_was_played(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
    from allen_bot.lstm import Runner
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.test_lstm import _loud
    T = 32; env = ParallelAllenEnv(workers=2, num_envs=6, seed=5, learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, recall_feats=True, menu=True, true_inputs=True, goals=True)
    try:
        torch.manual_seed(0); p = _loud(AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, menu=True, rel=True, true=True, goals=True, lock=True, lstm=16, router=True, router_lstm=8)).eval()
        env.setup_rollouts(T, p.mem_w); run, n = Runner(p, env.num_agents), 0
        for r in range(14):
            roll, _ = env.rollout(p.actor_state_dict()); st = run.state[..., p.lstm:].clone(); G_ = []; n += int(roll["fresh"].sum())
            for t in range(T):
                run.reset(roll["fresh"][t])
                if t == 0: assert np.allclose(roll["state"], run.state.numpy(), atol=1e-4)
                with torch.no_grad(): G_.append(run.logits(torch.from_numpy(roll["obs"][t].copy()))[1])
            with torch.no_grad(): mine = p.actor_enc.router.run(torch.from_numpy(roll["obs"][:T].copy()), torch.from_numpy(roll["fresh"].copy()), st)
            assert torch.allclose(mine, torch.cat(G_), atol=1e-3)
        assert n > 6 and np.abs(roll["state"][..., p.lstm:]).max() > .01
    finally:
        env.close()


def test_a_router_taught_before_the_dash_inputs_says_what_it_said(tmp_path):
    """D267: 13 inputs are new since; the old ones keep their places, the prediction net's come after them."""
    from allen_bot.recall import SEER_W; from allen_bot.router import taught
    a, b = _net(seer=32).actor_enc.router, _net(seer=32).actor_enc.router; k = "enc.trunk.0.weight"; n = a.enc.trunk[0].in_features; at = n - SEER_W - G.N_GOALS
    with torch.no_grad(): a.enc.trunk[0].weight.normal_(0, .05); a.head.weight.normal_(); a.enc.trunk[0].weight[:, at:at + G.N_GOALS] = 0
    sd = a.state_dict(); old = {**sd, k: torch.cat([sd[k][:, :at], sd[k][:, at + G.N_GOALS:]], 1)}; torch.save({"kind": "own", "router": old, "net": "x"}, tmp_path / "o.pt"); taught(b, str(tmp_path / "o.pt"), sharp=1.0)
    o = torch.randn(6, D); np.testing.assert_allclose(a.step(o, None)[0].detach(), b.step(o, None)[0].detach(), atol=1e-5)
    other = o.clone(); other[:, -G.N_GOALS:] += 5; np.testing.assert_allclose(b.step(o, None)[0].detach(), b.step(other, None)[0].detach(), atol=1e-5)  # the 13 are the last of his inputs, and say nothing to him


def test_a_taught_router_goes_in_as_it_is(tmp_path):
    from allen_bot.router import taught
    a, b = _net(seer=0), _net(seer=0); torch.manual_seed(3); r = a.actor_enc.router
    with torch.no_grad(): r.head.weight.normal_(0, .02)
    torch.save({"kind": "own", "router": r.state_dict(), "net": "x"}, tmp_path / "r.pt"); taught(b.actor_enc.router, str(tmp_path / "r.pt"))
    o = torch.randn(64, b.obs_dim); x, y = r.head(r.enc(o)), b.actor_enc.router.head(b.actor_enc.router.enc(o))
    assert torch.allclose(x * 200, y, rtol=1e-3, atol=1e-2) and not any(p.requires_grad for p in b.actor_enc.router.parameters())
    torch.save({"kind": "inside", "router": {}, "net": "x"}, tmp_path / "i.pt")
    import pytest
    with pytest.raises(ValueError): taught(b.actor_enc.router, str(tmp_path / "i.pt"))


def test_a_bot_with_a_router_has_the_standard_inputs_too(tmp_path):
    """D269: from scratch, taught later, and with a router taught by rated places; the match bot says the same."""
    from allen_bot import standard as S, submission_v2 as M; from allen_bot.edges import EDGE_AT, EDGE_W; from allen_bot.features import SEAT_AT; from allen_bot.pushes import PUSH_AT; from allen_bot.router import taught
    def full(p):  # a prediction net that says something
        s = p.actor_enc.seer; torch.manual_seed(5); s.sd.fill_(.05); [getattr(s, n).normal_(0, .1) for n in ("w0", "b0", "w1", "b1", "w2", "b2")]; return p
    old = full(_net(w=8, seer=32)); new = AllenPolicy.from_checkpoint(S.taught(old.state_dict()), obs_dim=D, critic_priv_dim=PRIV_TOTAL_DIM); assert not S.missing(new.state_dict()) and new.router
    o = torch.randn(6, D); quiet = [SEAT_AT, *PUSH_AT, *range(EDGE_AT, EDGE_AT + EDGE_W)]; o[:, quiet + [EDGE_AT - 1]] = 0; loud = o.clone(); loud[:, quiet] = 1; st = lambda p: torch.zeros(2, 6, p.mem_w)
    for x in (o, loud): torch.testing.assert_close(old.actor_enc.router.step(o, st(old)[..., 16:])[0], new.actor_enc.router.step(x, st(new)[..., 16:])[0], atol=1e-5, rtol=0)  # as before until it learns
    fresh = AllenPolicy(obs_dim=D, critic_priv_dim=PRIV_TOTAL_DIM, **{**old.arch, "seat": True, "push": True, "edge": True, "clock": True, "map": True}); full(fresh); r = fresh.actor_enc.router
    assert r.enc.trunk[0].in_features == fresh.actor_enc.trunk[0].in_features and hasattr(r.enc, "edge_input")
    with torch.no_grad(): r.enc.trunk[0].weight[:, -EDGE_W:].normal_(); r.head.weight.normal_()
    assert (r.step(o, st(fresh)[..., 16:])[0] - r.step(loud, st(fresh)[..., 16:])[0]).abs().max() > .01  # it does hear them
    sd = fresh.state_dict(); np.savez(tmp_path / "n.npz", **{k: v.numpy() for k, v in sd.items() if k.startswith(("actor_enc.", "actor_heads."))}); b = M.AllenBotV2(tmp_path / "n.npz")
    for x in loud: b._hc_place = None; np.testing.assert_allclose(b._place(x.numpy()), r.head(r.core(r.enc(x[None])[None], torch.zeros(2, 1, 8))[0][0])[0].detach(), atol=2e-3)
    a, c = full(_net(seer=32)), AllenPolicy(obs_dim=D, critic_priv_dim=PRIV_TOTAL_DIM, **{**_net(seer=32).arch, "seat": True, "push": True, "edge": True}); s = a.actor_enc.seer; new_ones = (SEAT_AT, *PUSH_AT)
    f = str(tmp_path / "s.pt"); torch.save({"w": 32, "seer": {"mu": s.mu, "sd": s.sd, **{f"net.{i}.{n}": getattr(s, n[0] + str(j)) for j, i in enumerate((0, 3, 6)) for n in ("weight", "bias")}}}, f)
    c.actor_enc.seer.take(f, unheard=new_ones); torch.testing.assert_close(c.actor_enc.seer(loud), s(o)); assert (s(loud) - s(o)).abs().max() > .01  # the prediction net alone: a 1 where it never heard anything would have changed what it says
    knows = torch.load(f); knows["seer"]["sd"] = torch.full_like(s.sd, .5); torch.save(knows, f + "2"); c.actor_enc.seer.take(f + "2", unheard=new_ones); assert torch.equal(c.actor_enc.seer.w0, s.w0); c.actor_enc.seer.take(f, unheard=new_ones)  # one that learned with them keeps them
    torch.save({"kind": "own", "router": a.actor_enc.router.state_dict(), "net": "x"}, tmp_path / "r.pt"); taught(c.actor_enc.router, str(tmp_path / "r.pt"), sharp=1.0, unheard=new_ones)
    for x in (o, loud): torch.testing.assert_close(a.actor_enc.router.step(o, None)[0], c.actor_enc.router.step(x, None)[0], atol=1e-5, rtol=0)
