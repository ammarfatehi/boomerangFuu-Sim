"""D158: the LSTM plays, trains and is exported as the same function, and it can learn something only a memory can."""
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from allen_bot.lstm import Core, Replay, Runner
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_lstm


class Toy(nn.Module):
    """The parts of AllenPolicy that training uses, on small inputs."""

    def __init__(self, d: int, lstm: int, n_act: int = 2):
        super().__init__()
        self.lstm = lstm
        self.actor_enc = nn.Sequential(nn.Linear(d, 32), nn.Tanh())
        if lstm:
            self.actor_enc = _Enc(d, lstm)
        self.head, self.critic = nn.Linear(32, n_act), nn.Sequential(nn.Linear(d, 32), nn.Tanh(), nn.Linear(32, 1))

    router, mem_w, step = False, property(lambda self: self.lstm), AllenPolicy.step

    def heads(self, h, obs):
        return [self.head(h)]

    def actor_logits(self, obs, priv=None):
        return self.heads(self.actor_enc(obs), obs)

    def get_value(self, obs, priv=None):
        return self.critic(obs).squeeze(-1)

    def actor_parameters(self):
        return [*self.actor_enc.parameters(), *self.head.parameters()]

    def critic_parameters(self):
        return list(self.critic.parameters())


class _Enc(nn.Module):
    def __init__(self, d, w):
        super().__init__()
        self.f, self.core = nn.Linear(d, 32), Core(32, w)

    def forward(self, x):
        return torch.tanh(self.f(x))


def _loud(p):
    nn.init.normal_(p.actor_enc.core.out.weight, std=0.5)
    for r in getattr(p.actor_enc, "res", None) or []:  # D235: they start at zero too
        nn.init.normal_(r.b.weight, std=0.1)
    if p.router:
        r = p.actor_enc.router
        nn.init.normal_(r.head.weight, std=0.3)
        if r.lstm:
            nn.init.normal_(r.core.out.weight, std=0.5)
    return p


@pytest.mark.parametrize("context", [0, 32, 96])
def test_the_update_sees_what_the_player_saw(context):
    torch.manual_seed(1); np.random.seed(1)
    T, B, D = 16, 40, 5
    p = _loud(Toy(D, 12))
    run, rep, rng, fresh = Runner(p, B), Replay(p, T, context), np.random.default_rng(2), np.ones(B, bool)
    for r in range(9):
        obs, fr, st, played = torch.randn(T, B, D), np.zeros((T, B), bool), run.state.clone(), []
        for t in range(T):
            fr[t] = fresh
            with torch.no_grad():
                played.append(run.logits(obs[t])[0])
            fresh = rng.random(B) < 0.03
            run.reset(fresh)
        rep.add(obs, fr, st)
        played = torch.stack(played)
        assert torch.allclose(rep.behaviour()[0].reshape(T, B, -1), played, atol=1e-5)
        active = rng.random((T, B)) < 0.8
        seen = np.zeros((T, B), bool)
        for seats, picks in rep.batches(active, 10 * T):
            t, s = np.divmod(picks, len(seats))
            assert len(picks) == 10 * T and active[t, seats[s]].all()
            assert torch.allclose(rep.logits(seats, picks)[0], played[t, seats[s]], atol=1e-5)
            seen[t, seats[s]] = True
        assert (seen == active).all(), "every live row is learned from"


def test_untrained_it_changes_nothing_and_an_older_net_loads():
    torch.manual_seed(5)
    a = AllenPolicy(obs_dim=2522)
    torch.manual_seed(5)
    b = AllenPolicy(obs_dim=2522, lstm=64)
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(v, sb[k]) for k, v in sa.items())
    assert ckpt_lstm(sb) == 64 and arch_from_state_dict(sb)["lstm"] == 64 and ckpt_lstm(sa) == 0
    x, run = torch.randn(6, 2522), Runner(b, 6)
    for _ in range(3):
        assert torch.equal(run.logits(x)[0], a.actor_logits(x)[0])
    b.load_state_dict(sa)
    with pytest.raises(RuntimeError):
        b.actor_logits(x)


def test_workers_carry_the_memory_and_drop_it_between_rounds():
    from allen_bot.parallel_env import ParallelAllenEnv
    T = 64
    env = ParallelAllenEnv(workers=2, num_envs=6, seed=5, learner_seats=1, active_players=2, obs_version=2, frame_skip=2,
                           oob_feats=True, grid_feats=True, path_feats=True)
    try:
        torch.manual_seed(0)
        p = _loud(AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, lstm=32)).eval()
        env.setup_rollouts(T, 32)
        run, fresh_rows = Runner(p, env.num_agents), 0
        for r in range(12):
            roll, _ = env.rollout(p.actor_state_dict())
            assert roll["fresh"][0].all() == (r == 0) or r > 0
            for t in range(T):
                run.reset(roll["fresh"][t])
                if t == 0:
                    ok = ~roll["fresh"][0]
                    assert np.allclose(roll["state"][:, ok], run.state.numpy()[:, ok], atol=1e-5)
                    assert (roll["state"][:, ~ok] == 0).all()
                with torch.no_grad():
                    run.logits(torch.from_numpy(roll["obs"][t].copy()))
            fresh_rows += int(roll["fresh"].sum())
        assert fresh_rows > 6 and np.abs(roll["state"]).max() > 0.01, "no round ended, nothing was tested"
    finally:
        env.close()


@pytest.mark.parametrize("what,kw", [("now", dict(lstm=48)), ("dash", dict(lstm=48, dash=True)), ("goals", dict(lstm=48, goals=True)), ("lock", dict(lstm=48, lock=True)), ("aim", dict(lstm=48, lock=True, aim=True)), ("res", dict(lstm=48, lock=True, res=2)), ("both", dict(lstm=48, dash=True, goals=True)),
                                     ("ownres", dict(lstm=48, goals=True, lock=True, router=True, res=1)), ("seer", dict(lstm=48, seer=64)), ("own", dict(lstm=48, goals=True, lock=True, seer=64, router=True)), ("ownmem", dict(lstm=48, goals=True, lock=True, seer=64, router=True, router_lstm=24)), ("all", dict(lstm=48, dash=True, goals=True, seer=64)), ("big", dict(hidden=1024, emb=128, self_w=256, depth=3, norm=True, lstm=512))])
def test_the_match_bot_remembers_the_same(monkeypatch, what, kw):  # D175, D176
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
    from allen_bot.submission_v2 import AllenBotV2, export
    from allen_bot.test_menu import _env
    from allen_bot.test_submission_inputs import _map_state
    torch.manual_seed(3)
    env = _env(8, true_inputs=True, dash_ahead=bool(kw.get("dash")), goals=bool(kw.get("goals")))
    p = _loud(AllenPolicy(obs_dim=env.obs_dim, menu=True, rel=True, true=True, **kw)).eval()
    if p.actor_enc.__dict__["_modules"].get("seer") is not None:  # D178: some net that says something
        for n, b in p.actor_enc.seer.named_buffers():
            b.copy_(torch.ones_like(b) if n == "sd" else torch.randn_like(b) * .08)
    with tempfile.TemporaryDirectory() as td:
        pt, npz = Path(td) / "a.pt", Path(td) / "a.npz"
        torch.save(p.state_dict(), pt)
        export(str(pt), str(npz))
        bots = [AllenBotV2(weights_path=npz, seed=e) for e in range(env.N)]
    run, fresh, rows, bad, starts = Runner(p, env.N), np.ones(env.N, bool), 0, 0, 0
    for _ in range(500):
        dyn = tuple(np.asarray(x) for x in env.vec.get_map_dynamic())
        with torch.no_grad():
            L, G = run.logits(torch.from_numpy(np.array(env.learner_obs())))[:2]
        for e in range(env.N):
            if fresh[e]:
                bots[e].on_round_start(env.arena_infos[int(env.get_arena_indices()[e])])
                starts += 1
            if env.alive[e, 0]:
                bots[e].observe_map(_map_state(env, e, dyn))
                mine = bots[e].logits(env.raw277[e, 0])
                d = np.abs(mine[0] - L[e].numpy())
                bad += bool(((mine[0] > -1e6) != (L[e].numpy() > -1e6)).any())  # the same moves on offer
                if p.goals:  # D177: the same choice of places, and he goes on to the same one
                    bad += bool(np.abs(mine[1] - G[e].numpy())[G[e].numpy() > -1e6].max() > 2e-2 or ((mine[1] > -1e6) != (G[e].numpy() > -1e6)).any())
                    bots[e]._goals.choose(np.array([int(G[e].argmax())]))
                a = torch.stack([L[e].argmax()] + [torch.tensor(0)] * 3)
                rows += 1
                bad += bool(d[np.abs(L[e].numpy()) < 1e6].max() > 2e-2)
        act = np.stack([L.argmax(-1).numpy(), G.argmax(-1).numpy()] + [np.zeros(env.N, np.int64)] * 2, -1)
        held = act[:, 0]
        env.step(act)
        for e in range(env.N):  # the bots choose for themselves in a match; here they are told which button is down
            bots[e]._held = bool(env.throw_held[e])
        fresh = np.array(env.ended, bool)
        run.reset(fresh)
    print("rows", rows, "off", bad, "rounds", starts)
    assert rows > 2000 and starts >= 10 and bad <= rows * 0.002


def _cue_game(p, context: int, updates: int, seed: int = 0) -> float:
    """A round is 40 decisions. The first one shows left or right, the last one asks for it: 1 point if right. T is 16, so the answer is
    never in the same rollout as the question. Returns the share of right answers in the last updates."""
    from allen_bot.train_ppo import compute_masked_gae, ppo_update
    torch.manual_seed(seed); np.random.seed(seed)
    T, B, R = 16, 256, 40
    ao, co = torch.optim.Adam(p.actor_parameters(), 1e-3), torch.optim.Adam(p.critic_parameters(), 1e-3)
    run, rep, age, cue = Runner(p, B), Replay(p, T, context) if p.lstm else None, np.random.randint(0, R, B), np.random.randint(0, 2, B)
    first, right = np.ones(B, bool), []
    see = lambda: torch.from_numpy(np.stack([(age == 0) * (cue * 2 - 1), age == R - 1, age / R], -1).astype(np.float32))
    for u in range(updates):
        O, A, W, D, F, st = [], [], [], [], np.zeros((T, B), bool), run.state.clone() if p.lstm else None
        for t in range(T):
            o = see(); F[t] = first
            with torch.no_grad():
                a = torch.multinomial(torch.softmax(run.logits(o)[0], -1), 1)[:, 0]
            ask = age == R - 1
            w = ask * (a.numpy() == cue)
            right += [(u, x) for x in w[ask]]
            O.append(o); A.append(a); W.append(torch.from_numpy(w.astype(np.float32))); D.append(torch.from_numpy(ask))
            age = np.where(ask, 0, age + 1); cue = np.where(ask, np.random.randint(0, 2, B), cue); first = ask
            run.reset(ask)
        O, A, W, D = map(torch.stack, (O, A, W, D))
        with torch.no_grad():
            if p.lstm:
                rep.add(O, F, st); lg = rep.behaviour()[0].reshape(T, B, -1)
            else:
                lg = p.actor_logits(O)[0]
            lp = torch.log_softmax(lg, -1).gather(-1, A[..., None])[..., 0]
            v, nv = p.get_value(O), p.get_value(see())
        M = torch.ones(T, B, dtype=torch.bool)
        adv, ret = compute_masked_gae(W, v, D, M, nv, gamma=0.99, gae_lambda=0.95)
        ppo_update(p, ao, co, O, A[..., None], lp, adv, ret, M, minibatch_size=1024, update_epochs=2, critic_extra_epochs=0, ent_coef=0.003,
                   target_kl=0.02, rnn=rep)
    return float(np.mean([x for u, x in right if u >= updates - 40]))


def test_it_learns_what_only_a_memory_can():
    torch.manual_seed(0)
    without, with_ = _cue_game(Toy(3, 0), 0, 150), _cue_game(Toy(3, 16), 112, 400)
    print("right answers without memory", without, "with", with_)
    assert without < 0.6 and with_ > 0.9


if __name__ == "__main__":
    for c in (0, 48, 112):
        torch.manual_seed(0)
        print("context", c, [round(_cue_game(Toy(3, 16), c, 400, s), 2) for s in (0, 1)])
