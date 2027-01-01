"""D140: whole moves. The buttons the simulator gets are the ones the match bot would press, and each move does what its name says."""
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from allen_bot import menu as M
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_menu, ckpt_has_path, ckpt_has_rec, ckpt_obs_dim
from allen_bot.submission_v2 import AllenBotV2, export
from allen_bot.test_submission_inputs import _map_state


def _env(N=12, seed=21, **kw):
    from allen_bot.env import AllenVecEnv
    return AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=seed, obs_version=2, frame_skip=2, oob_feats=True,
                       grid_feats=True, path_feats=True, bias_dir=True, recall_feats=True, menu=True, **kw)


def _open(env):
    f = env.learner_obs()
    return np.stack(M.open_kinds(f), -1)


@pytest.mark.parametrize("menu,rel,hold,dash,two", [(True, True, False, False, False), (True, False, False, False, False), (False, True, False, False, False), (True, True, True, False, False), (True, True, False, True, False), (True, True, True, False, True)])
def test_the_match_bot_presses_the_same_buttons(monkeypatch, menu, rel, hold, dash, two):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
    torch.manual_seed(3)
    env = _env(true_inputs=dash, dash_ahead=dash)  # D175
    env.menu = menu
    net = AllenPolicy(obs_dim=env.obs_dim, menu=menu, rel=rel, keep=hold, true=dash, dash=dash, two_step=two, no_slash=two, lock=two, aim=two)
    with torch.no_grad():
        for h in net.actor_heads:
            h.weight.mul_(150.0)  # a fresh net is undecided; this one has opinions
        if two:  # and not one favourite: every output has the same average over some moments of play
            seen = []
            for k in range(60):
                seen.append(torch.from_numpy(np.array(env.learner_obs()))); env.step(np.stack([np.random.default_rng(k).integers(0, 17, env.N)] + [np.zeros(env.N, int)] * 3, -1))
            h = []; hook = net.actor_heads[0].register_forward_hook(lambda m, i, o: h.append(o)); net.actor_logits(torch.cat(seen)); hook.remove(); net.actor_heads[0].bias.sub_(h[0].mean(0)); env.pop_infos()
    with tempfile.TemporaryDirectory() as td:
        pt, npz = Path(td) / "a.pt", Path(td) / "a.npz"
        torch.save(net.state_dict(), pt)
        export(str(pt), str(npz))
        sd = torch.load(pt, weights_only=True)
        assert ckpt_has_menu(sd) == menu and ckpt_has_path(sd) and ckpt_has_rec(sd) and ckpt_obs_dim(sd) == env.obs_dim
        a = arch_from_state_dict(sd)
        assert (a["menu"], a["rel"], a["keep"], a["dash"], a["two_step"]) == (menu, rel, hold, dash, two)
        AllenPolicy.from_checkpoint(str(pt), obs_dim=env.obs_dim)
        bots = [AllenBotV2(weights_path=npz) for _ in range(env.N)]
    sent, tick = [], env._tick
    monkeypatch.setattr(env, "_tick", lambda a5, *r: (sent.append(a5[:, 0].copy()), tick(a5, *r))[1])
    fresh, rows, bad, moves = np.ones(env.N, bool), 0, 0, set()
    for _ in range(500):
        dyn = tuple(np.asarray(x) for x in env.vec.get_map_dynamic())
        mine = {}
        for e in range(env.N):
            if fresh[e]:
                bots[e].reset()
                bots[e].on_round_start(env.arena_infos[int(env.get_arena_indices()[e])])
            if env.alive[e, 0]:
                bots[e].observe_map(_map_state(env, e, dyn))
                mine[e] = [bots[e].act(env.raw277[e, 0]) for _ in range(2)]
        with torch.no_grad():
            act = torch.stack([x.argmax(-1) for x in net.actor_logits(torch.from_numpy(env.learner_obs()))], -1).numpy()
        sent.clear()
        env.step(act)
        fresh = np.zeros(env.N, bool)
        for i in env.pop_infos():
            fresh[i["env"]] = True
        for e, two in mine.items():
            if fresh[e]:
                continue
            rows += 1
            moves.add(int(act[e, 0]))
            bad += not all(np.allclose(two[k], sent[k][e], atol=1e-3) for k in range(2))
    print(f"{rows} decisions, {bad} different, {len(moves)} different moves")
    assert rows > 3000 and len(moves) >= 8 and bad <= rows * 0.002


def test_moves_do_what_they_say(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "square")
    env = _env(32, 5)
    first = {k: int(np.nonzero(M.KIND == k)[0][0]) for k in range(7)}
    rng = np.random.default_rng(0)
    tried, worked = np.zeros(7, int), np.zeros(7, int)
    released, steady = 0, np.zeros(32, int)  # decisions since the hand last changed
    was = env.obs[:, 0, 6].copy()
    for t in range(900):
        ok = _open(env)
        live = env.alive[:, 0].copy()
        o = env.obs[:, 0].copy()
        held = env.throw_held.copy()
        steady = np.where(o[:, 6] == was, steady + 1, 0)
        was = o[:, 6].copy()
        busy = held & ok[:, M.THROW]
        assert ok[live].any(1).all() and not ok[busy][:, [M.WALK, M.STAND, M.SLASH, M.RECALL]].any()
        kind = np.array([rng.choice(np.nonzero(k)[0]) if k.any() else 0 for k in ok])
        thr = env.ep_throws[:, 0].copy()
        env.step(np.stack([[first[k] for k in kind]] + [[0] * env.N] * 3, -1))
        env.pop_infos()
        n = env.obs[:, 0]
        good = live & env.alive[:, 0] & ~env.ended & ~(o[:, 11] > .5) & ~(n[:, 11] > .5) & (n[:, 12] < .5)
        done = {M.DASH: n[:, 9] > .5, M.SLASH: n[:, 10] > .5, M.THROW: env.ep_throws[:, 0] > thr,
                M.CHARGE: env.throw_held & (n[:, 6] > .5), M.RECALL: env.throw_held}
        for k, d in done.items():
            m = good & (kind == k) & ((steady >= 8) | (k not in (M.THROW, M.SLASH)))  # see calm in menu.py
            tried[k] += m.sum()
            worked[k] += (m & d).sum()
        released += int((good & busy & (kind == M.THROW) & done[M.THROW]).sum())
    share = {n: (int(tried[k]), round(worked[k] / max(tried[k], 1), 3)) for n, k in (("dash", 2), ("slash", 3), ("throw", 4), ("charge", 5), ("recall", 6))}
    print(share, "throws after charging", released)
    assert all(a > 60 and b > 0.95 for a, b in share.values()) and released > 30


def test_turning_the_world_changes_nothing_the_net_sees():
    rng = np.random.default_rng(1)
    f = rng.normal(size=(40, M._R + 100)).astype(np.float32)
    ang = rng.random(40) * 2 * np.pi
    f[:, M._O + 15], f[:, M._O + 16] = np.cos(ang), np.sin(ang)
    a = M.rel_inputs_np(f)
    assert a.shape[1] == M.REL_W and np.allclose(a, M.rel_inputs(torch.from_numpy(f)).numpy(), atol=1e-4)
    k = 5  # turn everything by 5 rays
    g, c, s = f.copy(), np.cos(k * np.pi / 8), np.sin(k * np.pi / 8)
    pairs = [(2, 3), (4, 5), (M._O + 15, M._O + 16), (M._O + 2, M._O + 3), (M._O + 5, M._O + 6), (M.PATH_START + 1, M.PATH_START + 2)]
    for d in range(M.N_REL_DISC):
        o = M._D + d * M.DISC_FEAT_DIM
        pairs += [(o + 11, o + 12), (o + 2, o + 3)]
    for i, j in pairs:
        g[:, i], g[:, j] = c * f[:, i] - s * f[:, j], s * f[:, i] + c * f[:, j]
    g[:, 52:84] = np.roll(f[:, 52:84].reshape(-1, 16, 2), k, 1).reshape(-1, 32)
    b = M.rel_inputs_np(g)
    assert np.allclose(a[:, 2:], b[:, 2:], atol=2e-3)


def test_attacks_go_where_the_menu_points():
    """The buttons of decode(), in the simulator: a throw, a slash and a dash leave at the asked angle within one decision."""
    import bfu_sim.env as B
    d = B._resolve_default_data_dir()
    const, _ = B._load_constants_cached(d / "game_constants.json")
    arena = B._load_arenas_cached(d / "arenas")[0]["square"]
    to_enemy = np.array([[3.0, 4.0]], np.float32)
    ang = lambda x, y: np.arctan2(y, x)
    for i, (name, rel) in enumerate(M.MOVES):
        if name not in ("throw", "slash", "dash"):
            continue
        s = B.SimCore(const, arena, 1, 2, False, False, obs_version=2)
        s.reset(1)
        z = np.zeros((6, 5), np.float32)
        for _ in range(200):
            s.step(z)
        s.debug_set_player_kinematics(0, -5.0, 0.0, 0.0, 0.0, 0.0, 1)
        s.set_player_state(0, {"slash_cd": 0.0, "dash_cd": 0.0})
        s.step(z)
        for a in M.decode(np.array([i]), to_enemy)[0]:
            z[0] = a[0]
            s.step(z)
        p = s.get_player_state(0)
        if name == "throw":
            mine = [b for b in map(s.get_boomerang_state, range(12)) if b["active"] and b["owner_id"] == 0]
            assert len(mine) == 1
            got = ang(mine[0]["vx"], mine[0]["vy"])
        else:
            assert p["slashing"] if name == "slash" else p["dashing"]
            got = ang(p["lunge_dir_x"], p["lunge_dir_y"]) if name == "slash" else ang(p["dash_dir_x"], p["dash_dir_y"])
        off = np.degrees(np.angle(np.exp(1j * (got - ang(3.0, 4.0) - rel))))
        assert abs(off) < 1.0, (name, rel, off)


def test_keep_holding_or_stop():
    """D168: while he holds, P(keep) comes from its own output (95% at 0), the odds among the other moves stay; torch and numpy agree; nothing else changes."""
    g = np.random.default_rng(0); B = 400; from allen_bot.features import TOTAL_FEAT_DIM_PATH as R
    f = np.zeros((B, R + 5), np.float32); f[:, 6] = g.random(B) < .5; f[:, R] = g.random(B) < .7; f[:, R + 3] = (f[:, R] > .5) & (f[:, 6] < .5) & (g.random(B) < .7); f[:, R + 4] = g.random(B) < .1
    f[:, M._D + 6] = f[:, M._D + 7] = f[:, 6] < .5
    l = M.block_np(g.normal(0, 3, (B, M.N_MOVES)).astype(np.float32), f); c, r = g.normal(0, 2, (2, B)).astype(np.float32); p = lambda z: np.exp(z - np.logaddexp.reduce(z, -1, keepdims=True))
    k = M.keep_or_stop(l, f, c, r, np); t = M.keep_or_stop(*map(torch.from_numpy, (l, f, c, r)), torch).numpy(); assert np.allclose(p(k), p(t), atol=1e-5)
    ch, rc = M.holding(f); ch, rc = ch & (l[:, M.CHARGE_I] > -1e6), rc & (l[:, M.RECALL_I] > -1e6); assert ch.sum() > 30 and rc.sum() > 30 and not (ch & rc).any()
    assert np.array_equal(k[~ch & ~rc], l[~ch & ~rc]); s = lambda x: 1 / (1 + np.exp(-x))
    for now, i, more in ((ch, M.CHARGE_I, c), (rc, M.RECALL_I, r)):
        assert np.allclose(p(k)[now, i], s(M.KEEP + more[now]), atol=1e-4); rest = lambda z: p(np.delete(z, i, 1)[now]); assert np.allclose(rest(k), rest(l), atol=1e-5)
    assert abs(s(M.KEEP) - .95) < .005


def test_a_fresh_net_holds_long_enough(monkeypatch):
    """D168 in the simulator: with --hold an untaught net reaches long charges and pulls discs back; without it, never."""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball"); got = {}
    from allen_bot.features import TOTAL_FEAT_DIM_PATH as R
    for hold in (False, True):
        torch.manual_seed(1); env = _env(48, 5); net = AllenPolicy(obs_dim=env.obs_dim, menu=True, rel=True, keep=hold); long = []; was = np.zeros(48); n = 0
        for _ in range(400):
            o = env.learner_obs(); ch, rc = M.holding(o); now = np.where(ch | rc, was + 1, 0); long += list(was[(now == 0) & (was > 0)]); was = now
            with torch.no_grad(): a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in net.actor_logits(torch.from_numpy(o))], -1)
            env.step(a); was[env.ended] = 0; env.pop_infos()
        got[hold] = np.array(long)
    print({h: (len(v), round(v.mean() / 30, 2), round((v >= 15).mean(), 2)) for h, v in got.items()})
    assert (got[False] >= 15).mean() < .01 and (got[True] >= 15).mean() > .2



def test_only_a_held_button_recalls(monkeypatch):
    """D297, in the simulator: a recall pressed for one decision at a time never pulls, so it earns no box_recall; held, it pulls after .22 s, and the reward's count agrees with the button"""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square")
    for hold in (True, False):
        rng, n = np.random.default_rng(0), 32; env = _env(n, 3, bias=dict(box_recall_far_open=.1)); held, seen, pulled = np.zeros(n), [], 0
        for _ in range(500):
            ok = _open(env); act = np.where(ok[:, M.RECALL] & (hold | (held == 0)), M.RECALL_I, np.where(ok[:, M.THROW], rng.integers(33, 51, n), rng.integers(0, 16, n)))
            held = np.where(act == M.RECALL_I, held + 1, 0); env.step(np.stack([act] + [0 * act] * 3, -1)); held[env.ended] = 0; env.pop_infos(); on = (env._pull_ago[:, 0] == 0) & env.alive[:, 0] & ~env.ended; pulled += on.sum(); seen += list(held[on])
        print(hold, pulled, min(seen, default=None)); assert (pulled > 50 and min(seen) == 7) if hold else pulled == 0  # 6 decisions are .2 s, 7 are .233


def test_a_dash_calls_a_charge_off(monkeypatch):
    """D170: out of a charge he can dash away with the disc still in his hand, and throw it again soon after."""
    monkeypatch.setenv("ALLEN_ARENAS", "square"); env = _env(48, 5); rng = np.random.default_rng(0); dashes = [i for i, (k, _) in enumerate(M.MOVES) if k == "dash"]; n = kept = threw = 0
    for t in range(1200):
        ok = _open(env); ch = M.holding(env.learner_obs())[0] & env.alive[:, 0]; go = ch & ok[:, M.DASH] & (rng.random(48) < .15); was = env.ep_throws[:, 0].copy()
        a = np.where(go, rng.choice(dashes, 48), np.where(ok[:, M.CHARGE], M.CHARGE_I, 16)); env.step(np.stack([a] + [0 * a] * 3, -1)); env.pop_infos()
        good = go & env.alive[:, 0] & ~env.ended & ~(env.obs[:, 0, 11] > .5); n += good.sum(); kept += (good & (env.obs[:, 0, 6] > .5) & (env.obs[:, 0, 9] > .5)).sum(); threw += (good & (env.ep_throws[:, 0] > was)).sum()
    print(n, "dashes out of a charge,", kept, "still armed,", threw, "threw"); assert n > 60 and kept > .97 * n and threw == 0


def test_charge_floor_only_touches_the_start(monkeypatch):
    """D170: with --press-min a menu net starts a charge at least that often where it can; keep-or-stop, the odds among the rest and closed moves stay; a dead
    charge comes back only if it pays; off = the same numbers as before."""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball"); torch.manual_seed(1); env = _env(48, 5); net = AllenPolicy(obs_dim=env.obs_dim, menu=True, rel=True, keep=True); rng = np.random.default_rng(0); O = []
    for _ in range(60):
        O.append(env.learner_obs()); ok = _open(env); env.step(np.stack([np.where(ok[:, M.CHARGE] & (rng.random(48) < .7), M.CHARGE_I, rng.integers(0, 16, 48))] + [np.zeros(48, int)] * 3, -1)); env.pop_infos()
    x = torch.from_numpy(np.concatenate(O)); x = x[x.abs().sum(1) > 0]
    with torch.no_grad():
        net.actor_heads[0].bias[M.CHARGE_I] = -40.; a = net.actor_logits(x)[0]; net.set_options(press_min=.005); b = net.actor_logits(x)[0]; net.set_options(press_min=0.); assert torch.equal(a, net.actor_logits(x)[0])
    p, q = torch.softmax(a, -1), torch.softmax(b, -1); ch = torch.from_numpy(M.holding(x.numpy())[0]); start = (a[:, M.CHARGE_I] > -1e6) & ~ch; assert start.sum() > 100 and ch.sum() > 100
    assert torch.equal(a[~start], b[~start]) and p[start, M.CHARGE_I].max() < 1e-9 and torch.allclose(q[start, M.CHARGE_I], torch.tensor(.005), atol=1e-4)
    rest = lambda z: torch.cat([z[start, :M.CHARGE_I], z[start, M.CHARGE_I + 1:]], -1); assert torch.allclose(rest(q) / .995, rest(p), atol=1e-5)
    net.set_options(press_min=.005)
    for pays in (1., -1.):
        g, = torch.autograd.grad(-(pays * torch.log_softmax(net.actor_logits(x[start])[0], -1)[:, M.CHARGE_I]).mean(), net.actor_heads[0].bias); assert (g[M.CHARGE_I] < 0) == (pays > 0)


def test_the_stick_does_nothing_when_it_is_said_to():
    """D179: the same moment played with the stick in four directions: where stuck() says so he ends up the same, and it finds nearly all such moments."""
    e = _env(24, 5, true_inputs=True); g = np.random.default_rng(1); said, dead = [], []
    for t in range(260):
        f = np.array(e.learner_obs()); ok = np.stack(M.open_kinds(f), -1)[:, M.KIND]; a = np.zeros((24, 4), np.int64)
        a[:, 0] = np.where(g.random(24) < .8, g.integers(0, 16, 24), (g.random((24, M.N_MOVES)) * ok * np.isin(M.KIND, [M.DASH, M.SLASH])).argmax(1)); a[:, 0] = np.where(ok[np.arange(24), a[:, 0]], a[:, 0], M.STAND_I)
        if t % 3 == 0:
            S, R = e.vec.save_states(), []
            for th in np.arange(4) * np.pi / 2:
                b = np.zeros((24, 6, 5), np.float32); b[:, 0, 0], b[:, 0, 1] = np.cos(th), np.sin(th)
                for _ in range(2): e.vec.step(b)
                R.append(np.asarray(e.vec.get_observations())[:, 0, :14].copy())
                for i in range(24): e.vec.load_state(i, S, i)
            live = e.alive[:, 0]; said.append(np.asarray(M.stuck(f))[live]); dead.append((np.abs(np.stack(R[1:]) - R[0]).max((0, 2)) < 1e-6)[live])
        e.step(a)
    said, dead = np.concatenate(said), np.concatenate(dead); print("dead %.2f, said %.2f, right when said %.3f, found %.3f" % (dead.mean(), said.mean(), dead[said].mean(), said[dead].mean()))
    assert said.sum() > 300 and dead[said].mean() > .93 and said[dead].mean() > .85


def test_a_thrower_never_slashes_and_the_rest_stays():
    """D191: only the slashes go; torch and numpy agree; the saved net brings the rule along."""
    from allen_bot.features import TOTAL_FEAT_DIM_PATH
    from allen_bot.policy import arch_from_state_dict
    g = np.random.default_rng(3); env = _env(8, 5); f = np.asarray(env.learner_obs(), np.float32); l = g.normal(0, 2, (len(f), M.N_MOVES)).astype(np.float32)
    a, b = M.block_np(l, f), M.block_np(l, f, no_slash=True); sl = M.KIND == M.SLASH
    assert (b[:, sl] < -1e6).all() and (a[:, ~sl] == b[:, ~sl]).all() and (a[:, sl] > -1e6).any()
    assert np.array_equal(b, M.block(torch.from_numpy(l), torch.from_numpy(f), no_slash=True).numpy())
    net = AllenPolicy(obs_dim=env.obs_dim, menu=True, rel=True, no_slash=True)
    assert arch_from_state_dict(net.state_dict())["no_slash"] and not arch_from_state_dict(AllenPolicy(obs_dim=env.obs_dim, menu=True, rel=True).state_dict())["no_slash"]


def test_first_the_kind_then_the_direction():
    """D192: the kinds share the chance as their own six numbers say, each move its part of its kind; closed stays closed; torch and numpy agree."""
    g = np.random.default_rng(4); env = _env(8, 5); f = np.asarray(env.learner_obs(), np.float32); G = M.GROUPS
    assert [i for a, b in G for i in range(a, b)] == list(range(M.N_MOVES)) and all(len({*M.KIND[a:b]} - {M.STAND}) == 1 for a, b in G)
    raw = np.concatenate([M.block_np(g.normal(0, 2, (len(f), M.N_MOVES)).astype(np.float32), f), g.normal(0, 1, (len(f), len(G))).astype(np.float32)], 1)
    raw[0, 25:33] = raw[1, 33:53] = -1e8  # whole kinds closed
    z = M.two_step(raw, np); assert np.allclose(z, M.two_step(torch.from_numpy(raw), torch).numpy(), rtol=1e-5, atol=1e-4)
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); assert ((raw[:, :M.N_MOVES] < -1e6) == (z < -1e6)).all() and (p[z < -1e6] == 0).all()
    k = np.stack([p[:, a:b].sum(1) for a, b in G], 1); w = np.where(k > 0, np.exp(raw[:, M.N_MOVES:]), 0); assert np.allclose(k, w / w.sum(1, keepdims=True), atol=1e-5)
    x = torch.from_numpy(raw).requires_grad_(); torch.log_softmax(M.two_step(x, torch), -1)[:, 3].sum().backward(); assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_aims_on_offer_are_where_the_disc_goes(seed):
    """D197: after a dash he cannot turn for a third of a second, and a throw goes where he faces. Throws are played in the simulator; those with a wall within 3
    of him along the throw do not count, the disc comes back off it at once. Half the matches choose from the aims on offer, half as before."""
    from allen_bot.aimbot import N_DISC, V2_DISC_OFF, V2_DISC_W
    rng = np.random.default_rng(seed); env = _env(true_inputs=True); off = {(s, a): [] for s in (False, True) for a in (False, True)}; calm = np.zeros(env.N, int); lim = np.arange(env.N) % 2 == 0
    for t in range(1100):
        f = np.array(env.learner_obs()); ok = M.open_moves(f, True, True, np); old = M.open_moves(f, True, False, np); st = np.asarray(M.stuck(f)); o = env.obs[:, 0].copy(); ai = env.get_arena_indices(); wh = env.arena_wh[ai]
        w = M.aim_inputs(f, np); assert np.allclose(w, M.aim_inputs(torch.from_numpy(f), torch).numpy(), atol=1e-6) and np.array_equal(w[:, 0] > .5, st) and not w[~st].any()
        assert np.array_equal(ok, M.open_moves(torch.from_numpy(f), True, True, torch).numpy()) and not (ok & ~old).any() and np.array_equal(ok[~st], old[~st])
        assert (ok[st][:, 33:51].sum(1) == old[st][:, 33:51].any(1)).all() and (ok[st][:, 25:33].sum(1) == old[st][:, 25:33].any(1)).all()  # one stays, never none
        calm = np.where(calm > 0, calm - 1, np.where(rng.random(env.N) < .06, 25, 0)); a = np.full((env.N, 4), 0, np.int64); a[:, 0] = M.STAND_I  # now and then a while without a dash
        for e in range(env.N):
            can = lambda lo, hi: np.nonzero((ok if lim[e] else old)[e, lo:hi])[0] + lo
            q = can(33, 51) if (st[e] and calm[e] == 0 or 0 < calm[e] < 4) and rng.random() < .8 else []
            if not len(q): q = can(17, 25) if calm[e] == 0 else can(0, 16)
            if len(q): a[e, 0] = rng.choice(q)
        u = o[:, 14:16] * wh; want = np.arctan2(u[:, 1], u[:, 0]) + np.array([v for _, v in M.MOVES])[a[:, 0]]; go = np.where(st, np.arctan2(o[:, 5], o[:, 4]), want); me = env.arena_centers[ai] + o[:, :2] * wh * .5
        wall = env.live.cast(np.arange(env.N), *(x.astype(np.float32) for x in (me[:, 0], me[:, 1], np.cos(go), np.sin(go), np.full(env.N, 3.0))), .35)[0]
        env.step(a); n = env.obs[:, 0]; D = n[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(env.N, N_DISC, V2_DISC_W)
        for e in np.flatnonzero((M.KIND[a[:, 0]] == M.THROW) & ~wall.astype(bool) & ~env.ended & (o[:, 6] > .5) & (n[:, 6] < .5)):
            mine = np.flatnonzero((D[e, :, 6] > .5) & (D[e, :, 7] > .5))
            if len(mine) == 1 and np.hypot(*D[e, mine[0], 2:4]) > .1:
                off[bool(st[e]), bool(lim[e])].append(abs((np.arctan2(D[e, mine[0], 3], D[e, mine[0], 2]) - want[e] + np.pi) % (2 * np.pi) - np.pi))
        env.pop_infos()
    far = {k: (round(float(np.mean(np.array(v) > .6)), 2) if v else None, len(v)) for k, v in off.items()}; print("share of the throws that go elsewhere, (cannot turn, aim lock):", far)
    assert min(n for _, n in far.values()) >= 5 and far[True, True][0] < .1 and far[False, True][0] < .15 and far[True, False][0] > .4
