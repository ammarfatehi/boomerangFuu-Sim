"""cardplay.py: the graphics card says what the workers' own nets say, to rounding; and a rollout played with its answers is the same rollout."""
import os

import numpy as np
import pytest
import torch

from allen_bot.recall import GOAL_W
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
        if p.style:  # D255: the gates open
            p.actor_enc.style_gate.weight.normal_(0, .5)
    for x in p.parameters():
        x.requires_grad_(False)
    return p.to(device)


def twin(p):
    q = type(p).from_checkpoint({k: v.cpu() for k, v in p.state_dict().items()}, obs_dim=p.obs_dim, device="cuda", actor_only=True).eval()
    return q


def loud_router(p):
    """Its places too, and a prediction net that says something"""
    r = p.actor_enc.router
    with torch.no_grad():
        r.head.weight.normal_(0, .3)
        if r.lstm:
            r.core.out.weight.normal_(0, .1)
        if hasattr(r.enc, "seer"):
            r.enc.seer.sd.fill_(1.0)
            for k in ("w0", "w1", "w2"):
                getattr(r.enc.seer, k).normal_(0, .05)
    return p


@pytest.mark.parametrize("fast,together,style,router", (("0", "1", 0, None), ("1", "1", 0, None), ("1", "0", 0, None), ("0", "1", 4, None), ("1", "1", 4, None), ("0", "1", 0, 0), ("0", "1", 0, 8)))
def test_every_answer_of_real_play(monkeypatch, fast, together, style, router):
    """fast=0: against torch on the CPU, 1: against the workers' net in Rust. together: opponents' nets of one kind in one go. router: of its own (D185), and how wide its memory is"""
    from allen_bot.cardplay import ROOM, Card, buffers
    from allen_bot.env import AllenVecEnv
    from allen_bot.fastnet import attach
    from allen_bot.lstm import Runner
    from allen_bot.snapshot import SnapshotPool, pool_member
    monkeypatch.setenv("ALLEN_ARENAS", EVENT), monkeypatch.setenv("ALLEN_FAST_NET", fast), monkeypatch.setenv("ALLEN_CARD_TOGETHER", together)
    n = 48
    env = AllenVecEnv(num_envs=n, seed=3, seat_flip=.5, **KW, **({} if router is None else dict(goals=True)))
    own = {} if router is None else dict(router=True, router_lstm=router, goals=True, lock=True, seer=64)
    me, told = net(env.obs_dim, 1, 128, style=style, **own), np.random.default_rng(5)
    if own:
        loud_router(me)
    old = env.obs_dim - (GOAL_W if own else 0)  # the opponents know nothing of places
    foes = [net(old, 2, 0), pool_member("aimbot:1.0"), net(old, 3, 64), net(old, 4, 64), net(old, 5, 0), net(old, 6, 64)]
    here = [k for k in range(6) if k != 1]
    pool = SnapshotPool(None, "cpu", seed=1)
    for f in foes:
        pool.add_net(f)
    pool.fixed_weights = [4, 1, 4, 1, 1, 1]  # two get more rows than the first recording has room for
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(n):
        env._draw_opponents(e)
    card_me, card_foes = twin(me), {k: twin(foes[k]) for k in here}
    box = {k: np.zeros(s, d) for k, (s, d) in buffers(card_me, card_foes, n, n).items()}
    card, run = Card(card_me, card_foes, box), Runner(me, n)
    assert sorted(len(s.keys) for s in card.sets) == ([2, 3] if together == "1" else [1] * 5) and all((s.one is not None) == (len(s.keys) > 1) for s in card.sets)
    for p in (me, *(foes[k] for k in here)):
        attach(p)
    obs, fresh, far, asked, news, places = env.reset(None), np.ones(n, bool), 0.0, 0, 0, set()
    for t in range(240):
        pool.ask_card(env, box, set(here))
        q = pool._asked
        if style:  # D255: every match its own playstyle
            from allen_bot.stylein import STYLE_W, style_of
            obs = obs.copy()
            style_of(obs)[:] = told.normal(size=(n, STYLE_W))
        pool._told = None, ()  # the opponents play what their own nets say, and those are compared
        card.answer(obs, fresh)
        lg = run.logits(torch.from_numpy(obs))
        want, got = torch.cat(lg, -1).numpy(), box["say"]
        if own:
            i = lg[0].shape[1]
            places.update(want[:, i:i + lg[1].shape[1]].argmax(-1).tolist())
        assert np.array_equal(want < -1e6, got < -1e6), "what the rules forbid"
        ok = want > -1e6
        far = max(far, float(np.abs(want - got)[ok].max()))
        for k in here:
            r = q["rows"][q["idx"] == k]
            asked += len(r)
            if not len(r):
                continue
            x = torch.from_numpy(q["feat"][r])
            if foes[k].lstm:
                m = pool.mem.get(id(foes[k]))
                m = torch.zeros(2, n, 64) if m is None else m.clone()
                m[:, torch.from_numpy(q["reset"].reshape(-1))] = 0
                w = foes[k].step(x, m[:, r])[0]
            else:
                w = foes[k].actor_logits(x)
            w = torch.cat(w, -1).numpy()
            ok = w > -1e6
            far = max(far, float(np.abs(w - box["opp"][r, :w.shape[1]])[ok].max()))
        a = torch.stack([torch.distributions.Categorical(logits=x).sample() for x in lg], -1).numpy()
        obs = env.step(a)[0]
        fresh = env.ended.copy()
        news += int(fresh.sum())
        run.reset(fresh)
    print("largest difference", far, "opponents asked", asked, "rounds", news, "room", card.room)
    assert far < 2e-3 and asked > 3000 and news > 5 and max(card.room.values()) > ROOM and (not own or len(places) > 3)


STEPS = 240


@pytest.mark.parametrize("portal", (False, True))
def test_the_card_picks_the_places(monkeypatch, portal):
    """Speed 37: the auto router on the card names the place a worker's own would, for our bot and for its opponents, and everybody hears the same way there. One opponent is not led: nothing is written into its inputs.
    The card rounds in its own way, so two places rated alike to the sixth digit may change sides.
    portal (D318): on Maze, the two in front of the two mouths, so they see each other through the portal and the ways there are told from that line."""
    from allen_bot.cardplay import Card, buffers
    from allen_bot.env import AllenVecEnv
    from allen_bot.navigator import NAV_AT, NAV_W, SPOTS_W
    from allen_bot.snapshot import SnapshotPool
    monkeypatch.setenv("ALLEN_ARENAS", EVENT)
    n = 48
    more, arch = {}, dict(nav=True)
    if portal:
        from allen_bot import env as E
        from allen_bot.test_beyond import _posts
        monkeypatch.setenv("ALLEN_ARENAS", "maze"); more, arch = dict(map_truth=True, portal_foe=True, spawn_jitter=.5), dict(nav=True, map=True, foe=True)
        posts = [_posts(AllenVecEnv(num_envs=1, seed=3, **KW).arena_infos[0])]; monkeypatch.setattr(E, "spawn_alts", lambda *a: posts)
    env = AllenVecEnv(num_envs=n, seed=3, seat_flip=.5, nav_input=True, body_route=True, **KW, **more); through = 0
    me, foes, told = net(env.obs_dim, 1, 64, **arch), [net(env.obs_dim, 2, 64, **arch), net(env.obs_dim, 3, 0), net(env.obs_dim, 4, 64, **arch)], np.random.default_rng(5)
    for p in (me, foes[0], foes[2]):
        with torch.no_grad():
            p.actor_enc.trunk[0].weight.normal_(0, .03)  # they listen to all inputs
    pool = SnapshotPool(None, "cpu", seed=1)
    for f in foes:
        pool.add_net(f)
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(n):
        env._draw_opponents(e)
    cards = {k: twin(f) for k, f in enumerate(foes)}
    box = {k: np.zeros(s, d) for k, (s, d) in buffers(twin(me), cards, n, n).items()}
    assert box["spots"].shape == box["foe_spots"].shape == (n, SPOTS_W)
    card, obs, fresh, here = Card(twin(me), cards, box), env.reset(None), np.ones(n, bool), slice(NAV_AT, NAV_AT + NAV_W)
    asked, other, gap, places = 0, 0, 0.0, set()
    for t in range(STEPS):
        pool.ask_card(env, box, {0, 1, 2})
        env.navigator.ask(box["spots"])
        q, sides = pool._asked, []; through += 0 if env._look is None else len(env._look.r)
        for nav, feat, pick in ((env.navigator, env._feat_obs, "pick"), (pool.nav, q["feat"], "foe_pick")):
            if nav is not None and nav.open is not None and len(nav.open[0]):
                r, spots = nav.open
                assert not feat[r][:, here].any()  # nothing has been written yet
                sides.append((r, nav.router.rate(feat[r], spots), spots, nav.router.pick(feat[r], spots), pick))
        assert len(sides) == (2 if t else 1)  # the first inputs of all were made before anybody asked for the card
        card.answer(obs, fresh)
        for r, rated, spots, want, pick in sides:
            got = box[pick][r].astype(int); i = np.arange(len(r)); off = np.flatnonzero(got != want); places.update(got.tolist())
            asked += len(r); other += len(off)
            if len(off):
                from allen_bot.autorouter import SHARP
                from allen_bot.goals import block
                v = block(rated * SHARP, spots, np); gap = max(gap, float((v[i, want] - v[i, got])[off].max()))
        if t:
            env.navigator.told(box["pick"], env._feat_obs)
        rows = np.flatnonzero(env.alive.reshape(-1))
        assert np.array_equal(card.x.cpu().numpy()[:, here], env._feat_obs[:, here]) and (env._feat_obs[rows, NAV_AT] == 1).all()
        feat = q["feat"]
        env.pick_later = True
        obs = env.step(np.stack([told.integers(0, 53, n)] + [np.zeros(n, np.int64)] * 3, -1))[0]
        assert np.array_equal(card.ox[:-1].cpu().numpy()[q["rows"]][:, here], feat[q["rows"]][:, here])  # act_env has written down what the card picked
        led = np.isin(q["idx"], [0, 2])
        assert not feat[q["rows"][~led]][:, here].any() and (feat[q["rows"][led], NAV_AT] == 1).all()
        fresh = env.ended.copy()
    print("picked", asked, "other than the worker", other, "rated apart by", gap, "places", sorted(places))
    assert asked > 10000 and other <= asked // 2000 and gap < .05 and len(places) > (3 if portal else 5) and (through > 500) == portal, through  # .05 of SHARP = 200: .00025 of a rating


def test_side_by_side_says_the_same(monkeypatch):
    """Speed 38: the opponents' nets in lanes of their own beside ours. Every number, and every memory, is the same bits as one after the other, also when a net needs more rows and all is recorded anew"""
    from allen_bot.cardplay import Card, buffers
    from allen_bot.env import AllenVecEnv
    monkeypatch.setenv("ALLEN_ARENAS", EVENT)
    n, dim = 64, AllenVecEnv(num_envs=2, seed=3, **KW).obs_dim
    foes = {k: net(dim, k + 2, w, "cuda") for k, w in enumerate((0, 64, 64, 64, 0, 128, 32, 0, 128, 64, 32, 384))}
    cards, box = [], []
    for lanes in ("0", "8", "2"):
        monkeypatch.setenv("ALLEN_CARD_LANES", lanes)
        me = net(dim, 1, 128, "cuda")
        box.append({k: np.zeros(s, d) for k, (s, d) in buffers(me, foes, n, n).items()})
        cards.append(Card(me, foes, box[-1]))
    assert [len(c.lanes) for c in cards] == [0, len(cards[0].sets), 2] and len(cards[0].sets) == 5
    r, rooms = np.random.default_rng(0), set()
    for t in range(200):
        obs, fresh, x = r.normal(0, .5, (n, dim)).astype(np.float32), r.random(n) < .05, r.normal(0, .5, (n, dim)).astype(np.float32)
        few = r.integers(1, 13) if t % 20 == 0 else few if t else 12  # few nets for all seats: these need more room
        who, new = np.where(r.random(n) < .2, -1, r.integers(0, few, n)), r.random(n) < .05
        for c, b in zip(cards, box):
            b["x"][:], b["net"][:], b["new"][:] = x, who, new
            c.answer(obs, fresh)
        rooms.add(tuple(cards[1].room.values()))
        for c, b in zip(cards[1:], box[1:]):
            on = who >= 0
            assert np.array_equal(b["say"], box[0]["say"]) and np.array_equal(b["opp"][on], box[0]["opp"][on]), t
            assert torch.equal(c.state, cards[0].state) and all(torch.equal(a.mem[:, :, :-1], z.mem[:, :, :-1]) for a, z in zip(c.sets, cards[0].sets) if a.mem is not None), t  # the last seat is nobody's
    assert len(rooms) > 2 and np.abs(box[0]["opp"]).max() > .1


def _same(got, want) -> bool:
    """Where a net has fewer outputs than the widest, nothing is written"""
    return bool(np.array_equal(got[~np.isnan(got)], want[~np.isnan(got)]) and (~np.isnan(got)).any(1).all())


def test_begun_early_says_the_same(monkeypatch):
    """Speed 41: the card starts on the opponents before our inputs are there, while it answers another group and learns in between. Every number and every memory is the same bits as question by question"""
    from allen_bot.cardplay import Card, buffers
    from allen_bot.env import AllenVecEnv
    monkeypatch.setenv("ALLEN_ARENAS", EVENT)
    n, dim = 48, AllenVecEnv(num_envs=2, seed=3, **KW).obs_dim
    foes, r = {k: net(dim, k + 2, w, "cuda") for k, w in enumerate((0, 64, 64, 0, 128, 384))}, np.random.default_rng(0)
    calm, busy = [], []  # two groups each
    for cards in (calm, busy):
        for g in range(2):
            me = net(dim, 1, 128, "cuda")
            cards.append(Card(me, foes, {k: np.zeros(s, d) for k, (s, d) in buffers(me, foes, n, n).items()}))
    other = torch.randn(1500, 1500, device="cuda")
    asks = lambda few: dict(x=r.normal(0, .5, (n, dim)).astype(np.float32), net=np.where(r.random(n) < .2, -1, r.integers(0, few, n)).astype(np.int16), new=r.random(n) < .05)
    for t in range(90):
        few = 2 if t % 30 == 9 else 6  # few nets for all seats: these need more room, and are recorded anew while the other group's answer is under way
        q, ours = [asks(few) for _ in range(2)], [(r.normal(0, .5, (n, dim)).astype(np.float32), r.random(n) < .05) for _ in range(2)]
        for g in range(2):
            for k, v in q[g].items():
                calm[g].box[k][:] = v
                busy[g].box[k][:] = v
            calm[g].answer(*ours[g])
        seen = []
        busy[0].begin(); busy[1].begin(); other = (other @ other).tanh()
        for g in ((0, 1) if t % 2 else (1, 0)):
            b = busy[g].box
            b["say"][:], b["opp"][:] = np.nan, np.nan
            on, want = q[g]["net"] >= 0, calm[g].box
            busy[g].answer(*ours[g], lambda: seen.append((_same(b["opp"][on], want["opp"][on]), bool(np.isnan(b["say"]).all()))))
            assert np.array_equal(b["say"], calm[g].box["say"]), t
            assert torch.equal(busy[g].state, calm[g].state) and all(torch.equal(a.mem[:, :, :-1], z.mem[:, :, :-1]) for a, z in zip(busy[g].sets, calm[g].sets) if a.mem is not None), t
        assert seen == [(True, True)] * 2, t  # the opponents' answer is complete before ours is there
    assert max(busy[0].room.values()) > 8 and np.abs(busy[0].box["say"]).max() > .1


def test_all_at_once_is_one_by_one(monkeypatch):
    """The worker's half: a dozen nets the card answered, their moves drawn in one go or net by net. The same dice, the same moves, the same buttons held."""
    import copy

    from allen_bot.env import AllenVecEnv
    from allen_bot.snapshot import SnapshotPool, pool_member
    monkeypatch.setenv("ALLEN_ARENAS", EVENT)
    n = 48
    env = AllenVecEnv(num_envs=n, seed=3, seat_flip=.5, **KW)
    pool = SnapshotPool(None, "cpu", seed=1, max_size=16)
    for i in range(9):
        f = pool_member("aimbot:1.0") if i == 4 else net(env.obs_dim, i, 64 * (i % 2))
        f.draws = i not in (2, 4)
        pool.add_net(f)
    pool.fixed_weights = [1] * 9
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(n):
        env._draw_opponents(e)
    here = {k for k in range(9) if k != 4}
    box = {"net": np.zeros(n, np.int16), "new": np.zeros(n, bool), "x": np.zeros((n, env.obs_dim), np.float32), "opp": np.zeros((n, sum(h.out_features for h in pool.nets[0].actor_heads)), np.float32)}
    g, whole, seen = np.random.default_rng(0), SnapshotPool._all_at_once, set()
    env.reset(None)
    for t in range(60):
        pool.ask_card(env, box, here)
        box["opp"][:] = g.normal(size=box["opp"].shape)
        box["opp"][:, :pool.nets[0].actor_heads[0].out_features][g.random((n, pool.nets[0].actor_heads[0].out_features)) < .5] = -1e8
        keep = copy.deepcopy((pool.rng.bit_generator.state, pool.held)), dict(pool._asked), pool._told
        ends = []
        for way in (lambda *a: set(), whole):
            pool.rng.bit_generator.state, pool.held = copy.deepcopy(keep[0])
            pool._asked, pool._told = dict(keep[1]), keep[2]
            def now(*a, way=way):
                done = way(*a)
                seen.update(done)
                return done
            monkeypatch.setattr(SnapshotPool, "_all_at_once", now)
            ends.append((pool.act_env(env).copy(), pool.held.copy(), pool.rng.random()))
        (a, h, d), (b, i, e) = ends
        assert np.array_equal(a, b) and np.array_equal(h, i) and d == e, t
        env.step(np.stack([g.integers(0, 5, n)] * 4, -1))
    assert len(seen) == 8


@pytest.mark.parametrize("hold,router", [(1, None), (4, None), (1, 0), (1, 8), (1, "nav")])
def test_the_same_rollouts(tmp_path, hold, router):
    """Worker processes, the same dice, the nets here or there: the same play. A draw on the very edge may fall to the other side, after which that worker's play is another."""
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.lstm import Replay
    from allen_bot.snapshot import SnapshotPool, pool_member
    os.environ.update(ALLEN_ARENAS=EVENT, ALLEN_WORKER_THREADS="1")
    nav, router = router == "nav", None if router == "nav" else router  # Speed 37: our bot and one opponent are led by the auto router
    KW = dict(globals()["KW"], **({} if router is None else dict(goals=True)), **(dict(nav_input=True, body_route=True) if nav else {}))
    probe = ParallelAllenEnv(workers=1, num_envs=1, seed=0, **KW)
    dim = probe.obs_dim
    probe.close()
    for i in (2, 3):
        torch.save(net(dim - (0 if router is None else GOAL_W), i, 0, nav=nav and i == 2).state_dict(), tmp_path / f"foe{i}.pt")
    names, weights = [str(tmp_path / "foe2.pt"), "mickbot", "aimbot:1.0", str(tmp_path / "foe3.pt")], [1, 1, 1, 1]
    own = {} if router is None else dict(router=True, router_lstm=router, goals=True, lock=True, seer=64)
    make = lambda: loud_router(net(dim, 1, 128, "cuda", **own)) if own else net(dim, 1, 128, "cuda", nav=nav)
    me = make()
    me.set_options(move_hold=hold)
    keep = ("obs", "act", "rew", "term", "mask", "fresh", "died", "decided", "state")
    plays, infos = [], []
    for on in (False, True):
        env = ParallelAllenEnv(workers=2, num_envs=32, seed=5, seat_flip=.5, **KW)
        pool = SnapshotPool(None, "cuda", seed=5)
        for c in names:
            pool.add_net(pool_member(c, obs_dim=dim, device="cuda"))
        env.set_pool(pool, dict(ckpts=names, weights=weights, live=False, max_size=8, prob=1.0, by_time=True, card=on))  # card: the workers keep no weights of these nets
        env.setup_rollouts(16, me.mem_w)
        if on:
            env.play_on_card(me)
            assert all((c.router is not None) == nav for c, _, _ in env.card.parts)
        got, past = [], Replay(me, 16, 0)
        for i in range(14):
            r, _ = env.rollout(me.actor_state_dict())
            got.append({k: r[k].copy() for k in keep})
            if on:
                assert np.array_equal(env.card.seen.cpu().numpy(), r["obs"][:16])
                past.add(env.card.seen, r["fresh"], torch.from_numpy(r["state"][..., :me.lstm].copy()).cuda(), None, env.card.enc)
                for a, b in zip(past.behaviour(), env.card.played()):  # PPO: what the net says to these rows when it is asked again. A router's places are not in it
                    assert torch.equal(a < -1e6, b < -1e6) and float((a - b)[a > -1e6].abs().max()) < 2e-3
            with torch.no_grad():  # the net learns between two rollouts
                g = torch.Generator("cuda").manual_seed(i)
                for p in (*me.actor_parameters(), *(me.actor_enc.router.parameters() if own else ())):  # a router learns too (router.Coach)
                    p.add_(torch.randn(p.shape, device="cuda", generator=g) * 1e-3)
        infos.append(env.pop_infos())
        plays.append(got)
        env.close()
        with torch.no_grad():
            me.load_state_dict(make().state_dict())
            me.set_options(move_hold=hold)
    same = [[all(np.array_equal(a[k][:, lo:lo + 16], b[k][:, lo:lo + 16]) for k in keep[:-1]) for lo in (0, 16)] for a, b in zip(*plays)]
    print("rollouts alike, by worker:", same, "rounds", len(infos[0]), len(infos[1]))
    far = max(float(np.abs(a["state"][:, lo:lo + 16] - b["state"][:, lo:lo + 16]).max()) for i, (a, b) in enumerate(zip(*plays)) for j, lo in enumerate((0, 16)) if same[i][j])
    assert far < 1e-3 and len(infos[0]) > 3
    assert sum(map(sum, same)) >= 20  # of 28


@pytest.mark.parametrize("kills", (True, False))
def test_old_bots_listen_while_it_is_played(tmp_path, monkeypatch, kills):
    """Speed 42: what they would have said, heard decision by decision between two answers, is what they say to the whole rollout afterwards (teachers.listen), and --unlike pays the same for it.
    Two of them are of one kind, one is not; real workers in two groups, rounds that end, and our net learns in between"""
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.snapshot import SnapshotPool, pool_member
    from allen_bot.teachers import listen
    from allen_bot.unlike import Unlike
    monkeypatch.setenv("ALLEN_CARD_GROUPS", "2"), monkeypatch.setenv("ALLEN_ARENAS", EVENT), monkeypatch.setenv("ALLEN_WORKER_THREADS", "1")
    monkeypatch.setattr("allen_bot.unlike.taught", lambda sd: sd), monkeypatch.setattr("allen_bot.unlike.USUAL", -5.0), monkeypatch.setattr("allen_bot.unlike.FULL", 5.0)  # untrained nets differ little: every kill pays
    env = ParallelAllenEnv(workers=2, num_envs=32, seed=5, seat_flip=.5, **KW)
    dim, names = env.obs_dim, []
    for i, w in enumerate((64, 128, 64)):
        torch.save(net(dim, i + 2, w).state_dict(), tmp_path / f"old{i}.pt")
        names.append(str(tmp_path / f"old{i}.pt"))
    me, pool = net(dim, 1, 128, "cuda"), SnapshotPool(None, "cuda", seed=5)
    for c in (names[0], "aimbot:1.0"):
        pool.add_net(pool_member(c, obs_dim=dim, device="cuda"))
    env.set_pool(pool, dict(ckpts=[names[0], "aimbot:1.0"], weights=[1, 1], live=False, max_size=8, prob=1.0, by_time=True, card=True))
    env.setup_rollouts(16, me.mem_w)
    env.play_on_card(me)
    try:
        now, after = (Unlike(names, dim, "cuda", .5, kills=kills) for _ in range(2))
        env.card.listen(now.nets)
        assert sorted(len(s.keys) for s in env.card.ears[0].sets) == [1, 2] and len(env.card.ears) == 2
        state, rounds, far, paid, r = [None] * 3, 0, 0.0, 0.0, np.random.default_rng(0)
        for i in range(12):
            roll, _ = env.rollout(me.actor_state_dict())
            fresh, seen, move = roll["fresh"][:16].copy(), env.card.seen, torch.from_numpy(roll["act"][..., 0].copy()).cuda()
            for k, n in enumerate(after.nets):
                want, state[k] = listen(n, seen, fresh, state[k])
                want, got = want[0], env.card.heard[k].reshape(-1, want[0].shape[1])
                assert torch.equal(want < -1e6, got < -1e6)
                far = max(far, float((want - got)[want > -1e6].abs().max()))
            mask, kill = torch.from_numpy(roll["mask"].copy()).cuda(), torch.from_numpy(r.random((16, 32)) < .1).cuda()
            a, b = (u.pay(seen, fresh, env.card.played()[0], move, mask, kill, h) for u, h in ((now, env.card.heard), (after, None)))
            assert float((a - b).abs().max()) < 2e-3 and now.stats.keys() == after.stats.keys() and all(abs(v - after.stats[k]) < 2e-3 for k, v in now.stats.items()), (now.stats, after.stats)
            rounds, paid = rounds + int(fresh[1:].sum()), paid + float(a.abs().sum())
            with torch.no_grad():
                for p in me.actor_parameters():
                    p.add_(torch.randn_like(p) * 1e-3)
    finally:
        env.close()
    print("largest difference", far, "rounds", rounds, "paid", paid, now.stats)
    assert far < 2e-3 and rounds > 3 and paid > 1 and ("unlike/kill_nats" in now.stats) == kills


def test_the_card_reads_what_the_workers_wrote():
    """From shared memory itself, from a part of it, and by a copy where it may not: the same numbers. And it lets go of the memory."""
    from multiprocessing import shared_memory
    from allen_bot.cardplay import Card, Reads
    m = shared_memory.SharedMemory(create=True, size=5 * 64 * 33 * 4)
    a, r = np.ndarray((5, 64, 33), np.float32, m.buf), Reads()
    try:
        a[:] = np.random.default_rng(2).normal(size=a.shape)
        assert r.add(a) and r.has(a[3, 16:48]) and not r.has(a[3, :, ::2]) and not r.has(a.copy())  # a part in one piece; not every other number
        card = Card.__new__(Card); pin = torch.zeros(32, 33).pin_memory()
        for reads in (r, Reads()):
            card.reads = reads
            for t in range(5):
                x = torch.zeros(33, 33, device="cuda"); card._send(a[t, 16:48], pin, x[:-1]); torch.cuda.synchronize()
                assert np.array_equal(x[:-1].cpu().numpy(), a[t, 16:48]) and not x[-1].any()
        r.let_go(); assert not r.at and not r.has(a) and r.add(a)  # given back, so it can be taken again
        r.let_go()
    finally:
        del a, card; m.close(); m.unlink()
