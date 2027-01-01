"""D177: a chosen place to walk to, the route there, and the pay for getting closer."""
import numpy as np
import pytest
import torch

from allen_bot import goals as G
from allen_bot.nav import PLAYER_R
from allen_bot.recall import DASH_W, GOAL_W, REC_W, split_rec
from allen_bot.test_menu import _env


@pytest.fixture(params=[False, True], ids=["", "body"])  # body: D272, steps as wide as he is. A new one for each test: env.reset restarts nothing, and `bfu test` splits this file in other parts from day to day
def env(request):
    import os
    os.environ["ALLEN_ARENAS"] = "rooms,maze,enclosed,square,temple,pinball"
    return _env(24, 3, true_inputs=True, goals=True, body_route=request.param)


def _walk(env, choice, T=400, head=None):
    """Every seat follows the route with the moves of the menu, and dashes or slashes when the inputs say so. choice(t, obs) -> places."""
    from allen_bot import menu as M
    env.reset(3); log = []
    for t in range(T):
        o = env.learner_obs()[:, -GOAL_W:]; g = choice(t, o); a = np.zeros((env.N, 4), np.int64); a[:, 1] = g
        i = np.arange(env.N); now = np.where(env.goals.ask, g, env.goals.goal); d = o[i[:, None], 4 * now[:, None] + [1, 2]] if head is None else head(i)
        a[:, 0] = np.round(np.arctan2(d[:, 1], d[:, 0]) / (np.pi / 8)).astype(int) % 16
        if head is None:  # the two flags are for the place he already has
            f = env.learner_obs(); q = np.round(np.arctan2(d[:, 1], d[:, 0]) / (np.pi / 4)).astype(int) % 8; had = ~env.goals.ask & (now == env.goals.goal); k = M.open_kinds(f, True)
            a[:, 0] = np.where(had & (o[:, G.FLAGS] > .5) & k[M.DASH], 17 + q, np.where(had & (o[:, G.FLAGS + 1] > .5) & k[M.SLASH], 25 + q, a[:, 0]))
        before, ask, ok = env.goals.dist[i, now].copy(), env.goals.ask.copy(), env.goals.ok[i, now].copy(); env.step(a)
        log.append((now, before, ask, ok, env.walk_pay.copy(), env.ended.copy(), env.goals.dist[i, now].copy()))
    return [np.array(x) for x in zip(*log)]


def test_he_gets_there_and_is_paid_for_it(env):
    for g in (G.CENTER, G.AWAY, G.AWAY_L, G.AWAY_R, G.COVER, G.SHOT):
        now, before, ask, ok, pay, ended, after = _walk(env, lambda t, o: np.where(o[:, 4 * g] > .5, g, G.CENTER))
        held = np.zeros(now.shape, int)
        for t in range(1, len(now)): held[t] = np.where((now[t] == now[t - 1]) & ~ask[t], held[t - 1] + 1, 0)
        m = (now == g) & ok & ~ended & (before > 2) & (held > 3)
        print(G.GOALS[g], "decisions", m.sum(), "pay %.2f" % pay[m].mean())
        assert m.sum() > 20 and pay[m].mean() > .6  # cover is rare: 76 times on the Mac, 33 on the PC (their floats round differently)
        assert abs(pay).max() <= 1 and (pay[ended] == 0).all()
    now, before, *_ = _walk(env, lambda t, o: np.full(env.N, G.CENTER)); assert np.median(before[60:]) < 2.5, "he never arrives"


def test_walking_the_other_way_costs(env):
    head = lambda i: -env.learner_obs()[:, -GOAL_W:][i, 4 * G.CENTER + 1:4 * G.CENTER + 3]
    now, before, ask, ok, pay, ended, _ = _walk(env, lambda t, o: np.full(env.N, G.CENTER), 60, head); assert pay[(before > 3) & ~ended].mean() < -.2


def test_going_back_and_forth_pays_nothing(env):
    """With one place, coming and going cancel out."""
    n = {"t": 0}
    def head(i):
        d = env.learner_obs()[:, -GOAL_W:][i, 4 * G.CENTER + 1:4 * G.CENTER + 3]; n["t"] += 1; return d if (n["t"] // 10) % 2 else -d
    now, before, ask, ok, pay, ended, _ = _walk(env, lambda t, o: np.full(env.N, G.CENTER), 200, head); print("mean pay", pay.mean()); assert abs(pay.mean()) < .12


def test_he_can_change_his_mind_at_any_moment(env):
    """Every decision counts, and the pay is for the place he was shown."""
    env.reset(3); g = np.random.default_rng(0); last = env.goals.seen.copy()
    for t in range(150):
        o = env.learner_obs()[:, -GOAL_W:]; one = o[:, 4 * G.N_GOALS:5 * G.N_GOALS]; none = o[:, G.CHOOSE] > .5
        assert (one.sum(1) == ~none).all() and (one.argmax(1) == last)[~none].all() and none[last < 0].all(), t
        a = np.zeros((env.N, 4), np.int64); a[:, 1] = (g.random((env.N, G.N_GOALS)) * env.goals.ok).argmax(1); env.step(a); assert (env.walk_pay[none] == 0).all(); last = np.where(env.ended, -1, a[:, 1])


def test_away_is_behind_him_left_or_right(env):
    env.reset(3); seen = np.zeros(3)
    for t in range(120):
        gl = env.goals; f = env._feat_obs; ai = env.get_arena_indices(); foe = f[:, G.O:G.O + 2] * env.arena_wh[ai]
        for n, k in enumerate((G.AWAY, G.AWAY_L, G.AWAY_R)):
            m = gl.ok[:, k] & (gl.seen != k); seen[n] += m.sum(); near = 1 if gl.body else 0; assert (gl.dist[m, k] > 2 - near).all() and (gl.dist[m, k] < 7.5 + near).all()  # body: from where he stands, not from the middle of his cell
        a = np.zeros((env.N, 4), np.int64); a[:, 0] = np.random.default_rng(t).integers(0, 16, env.N); a[:, 1] = G.CENTER; env.step(a)
    print("there is one, of 2880:", seen); assert (seen > 500).all()


def test_a_dash_to_a_place_falls_short_fits_or_overshoots(env):
    """D204: the number per place against dashes really made: one that said "fits" ends near the place, short ends short of it, over ends beyond."""
    from allen_bot import menu as M
    env.reset(5); g = np.random.default_rng(1); live, seen = {}, []; ang = np.arange(8) * np.pi / 4
    for t in range(700):
        o = env.learner_obs().copy(); q = o[:, -GOAL_W:]; f = q[:, G.FIT:]; gl = env.goals; assert f.shape[1] == G.N_GOALS and (f[~gl.ok] == 0).all() and (np.abs(f) <= 1).all()
        a = np.zeros((env.N, 4), np.int64); a[:, 0] = g.integers(0, 16, env.N); a[:, 1] = G.CENTER; k = M.open_kinds(o, True)[M.DASH]; ai = env.get_arena_indices(); foe = env._feat_obs[:, G.O:G.O + 2] * env.arena_wh[ai]; at = np.arctan2(foe[:, 1], foe[:, 0])
        for i in range(env.N):
            if i in live:
                s = live[i]; s["t"] += 1; s["bad"] |= bool(env.ended[i]) or bool(env.obs[i, 0, 11] > .5)
                if s["t"] == 8:
                    if not s["bad"]: seen.append((s["fit"], float((gl.me[i] - s["me"]) @ s["u"] - s["l"]) / G.FAR))
                    del live[i]
                continue
            if not k[i] or foe[i] @ foe[i] < 49: continue
            for p in g.permutation(np.flatnonzero(gl.ok[i] & (gl.dist[i] > 2) & (gl.dist[i] < 9))):
                v = gl.next[i, p] - gl.me[i]; l = np.hypot(*v)
                d = (np.arctan2(v[1], v[0]) - at[i] - ang + np.pi) % (2 * np.pi) - np.pi; b = np.abs(d).argmin()
                if l < 2 or abs(d[b]) > .12 or abs(l - gl.dist[i, p]) > 1.0: continue  # straight there, and one of the 8 dashes goes that way
                a[i, 0] = 17 + b; live[i] = dict(t=0, bad=False, fit=float(f[i, p]), l=float(l), u=v / l, me=gl.me[i].copy()); break
        env.step(a)
    x = np.array(seen); err = np.abs(x[:, 0] - x[:, 1]); print(len(x), "dashes, off by median %.2f, 90%% %.2f of a dash" % tuple(np.percentile(err, [50, 90])), "| said over", (x[:, 0] > .25).sum(), "short", (x[:, 0] < -.1).sum())
    assert len(x) > 60 and np.median(err) < .15 and (err < .3).mean() > .8 and (x[x[:, 0] > .25, 1] > 0).mean() > .9


def test_only_places_there_are_and_the_head_start():
    K = G.N_GOALS; g = np.random.default_rng(0); o = np.zeros((300, GOAL_W), np.float32); o[:, 0:4 * K:4] = g.random((300, K)) < .5; o[:, 4 * G.CENTER] = 1; i = np.arange(300); none = g.random(300) < .5
    cur = (g.random((300, K)) * o[:, 0:4 * K:4]).argmax(1); o[none, G.CHOOSE] = 1; o[~none, 4 * K + cur[~none]] = 1
    l = g.normal(0, 1, (300, K)).astype(np.float32); b = G.block(l, o, np); assert np.array_equal(b, G.block(torch.from_numpy(l), torch.from_numpy(o), torch).numpy())
    d = torch.distributions.Categorical(logits=torch.from_numpy(b)); a = d.sample().numpy(); assert (o[i, 4 * a] > .5).all()
    full = o.copy(); full[:, 0:4 * K:4] = 1; p = torch.softmax(torch.from_numpy(G.block(np.zeros_like(l), full, np)), -1).numpy()[i, cur][~none]; assert np.allclose(1 - p, 1 / G.HOLD, atol=1e-3)
    flat = torch.distributions.Categorical(logits=torch.from_numpy(np.where(full[:, 0:4 * K:4] > .5, l, -1e8))).entropy(); assert torch.allclose(G.spread(torch.log_softmax(torch.from_numpy(G.block(l, full, np)), -1), torch.from_numpy(full)), flat, atol=1e-4)


def test_the_scorer_is_not_paid_for_walking():
    """Same kills and deaths, any walking pay: the place's output gets the same push, the moves do not."""
    from allen_bot.policy import AllenPolicy
    from allen_bot.train_ppo import make_actor_opt, ppo_update
    from allen_bot.features import TOTAL_FEAT_DIM_PATH as P
    out = []
    for w in (0., 1.):
        torch.manual_seed(1); p = AllenPolicy(obs_dim=P + REC_W + GOAL_W, menu=True, rel=True, goals=True); T, B = 4, 64; o = torch.randn(T, B, P + REC_W + GOAL_W) * .1; o[..., -GOAL_W:] = 0; o[..., -GOAL_W:-GOAL_W + 4 * G.N_GOALS:4] = 1; o[..., -GOAL_W + G.CHOOSE] = 1
        f = o.reshape(T * B, -1)
        with torch.no_grad(): d = [torch.distributions.Categorical(logits=x) for x in p.actor_logits(f)]; a = torch.stack([x.sample() for x in d], -1); lp = [x.log_prob(a[:, i]) for i, x in enumerate(d)]
        old = {k: v.clone() for k, v in p.actor_heads.state_dict().items()}; grads = []; opt = torch.optim.SGD(p.actor_parameters(), 1.0); opt.step = lambda *x, **k: grads.append([h.weight.grad.clone() for h in p.actor_heads])
        g = torch.Generator().manual_seed(5); adv, walk = torch.randn(T, B, generator=g), torch.randn(T, B, generator=g); torch.manual_seed(2)
        ppo_update(p, opt, torch.optim.Adam(p.critic_parameters(), 0.), o, a.reshape(T, B, -1), sum(lp).reshape(T, B), adv, torch.zeros(T, B), torch.ones(T, B, dtype=torch.bool), update_epochs=1, critic_extra_epochs=0, minibatch_size=T * B, max_grad_norm=1e9, goals=(lp[1].reshape(T, B), walk, w, 1.0)); out.append(grads[0])
    assert torch.allclose(out[0][1], out[1][1], atol=1e-6) and not torch.allclose(out[0][0], out[1][0], atol=1e-3)


def test_widths():
    from allen_bot.features import TOTAL_FEAT_DIM_PATH as P
    from allen_bot.memory import split_memory
    for x in (0, DASH_W, GOAL_W, DASH_W + GOAL_W): assert split_rec(split_memory(P + REC_W + x)[0]) == (P, True)


def test_a_dash_is_judged_by_where_it_ends():
    pay = torch.tensor([[0.], [1.], [1.], [1.], [0.]]); end = torch.zeros(5, 1, dtype=torch.bool); slid = torch.tensor([[0], [1], [1], [1], [0]]).bool()
    a, b = G.walk_advantage(pay, end), G.walk_advantage(pay, end, slid=slid); assert abs(float((b - b[-1])[0]) - 2 * 3 / 4.5) < 1e-6 and float((a - a[-1])[0]) < .8 * float((b - b[-1])[0])


def test_no_move_is_paid_for_the_time_it_locks_him():
    """D195: ground gained per decision counts. Steps at full pay, a dash at full pay and a slash that gains a third as much, 9 decisions locked each."""
    T = 60; end = torch.zeros(T, 3, dtype=torch.bool); slid = torch.zeros(T, 3, dtype=torch.bool); slid[:, 1:] = torch.arange(T)[:, None] % 10 != 0
    pay = torch.ones(T, 3); pay[:, 2] = .33; c = G.walk_advantage(pay, end, slid=slid)
    step, dash, slash = (float(c[20, i]) for i in range(3)); assert abs(step - dash) < 1e-4 and step - slash > 1


@pytest.fixture(scope="module")
def alone():
    """The simulator with an enemy that stands still."""
    import os
    from allen_bot.routecheck import Still
    def make(arena, N=16):
        os.environ["ALLEN_ARENAS"] = arena; e = _env(N, 3, true_inputs=True, goals=True); e.vec = Still(e.vec); return e
    yield make
    os.environ["ALLEN_ARENAS"] = "rooms,maze,enclosed,square,temple,pinball"


def test_spots_differ_per_map_and_he_gets_there(alone):
    own = {}
    for m in ("rooms", "pinball"):
        e = alone(m); own[m] = [tuple(e.goals.t[0].cells[k].round(1)) for k in e.goals.t[0].spots]; assert len(set(own[m])) == 3
        for g in (G.SPOT, G.SPOT + 1, G.SPOT + 2): _, before, *_ = _walk(e, lambda t, o: np.full(e.N, g), 220); assert np.median(before[120:]) < 1.5, (m, g)
    assert own["rooms"] != own["pinball"]


def test_a_lever_is_a_place_and_gets_hit(alone):
    for m in ("maze", "square"):
        e = alone(m); n = [0]; cd = np.asarray(e.vec.get_map_dynamic()[1]).copy(); paid = []
        def pick(t, o):
            x = np.asarray(e.vec.get_map_dynamic()[1]); n[0] += int((x > cd + 1e-3).any(1).sum()); cd[:] = x; return np.where(e.goals.ok[:, G.LEVER], G.LEVER, G.CENTER)
        _walk(e, pick, 300); print(m, "hits", n[0]); assert n[0] >= e.N


def test_in_bounds_when_the_arena_shrinks(alone):
    """The place is there only then, and lies inside the area that is left at the end."""
    e = alone("temple"); g = e.goals; M = e.N; ai = np.zeros(M, int); f = e.learner_obs(); wh, c = e.arena_wh[ai], e.arena_centers[ai]; dyn = [np.asarray(x) for x in e.vec.get_map_dynamic()]
    assert not g.ok[:, G.ZONE].any()
    side = np.zeros((M, 11), np.float32); side[:, :4] = (-.6, -.7, .6, .7); side[:, 4] = 1; g.refresh(ai, f, wh, c, side, dyn); k = g.ok[:, G.ZONE]; assert k.all() and not g.ok[:, [G.LEVER, G.SPOT, G.COVER]].any()
    from allen_bot.zonenav import ZoneNav
    zn = ZoneNav(e.arena_infos); T = zn._final_box(0, tuple(np.concatenate([c[0] - .5 * wh[0] * (.6, .7), c[0] + .5 * wh[0] * (.6, .7)]))); q = g._stays(0, g.t[0], np.array([*(c[0] - .5 * wh[0] * (.6, .7)), *(c[0] + .5 * wh[0] * (.6, .7))]))
    x = g.t[0].cells[q]; assert len(x) and (x[:, 0] > T[0]).all() and (x[:, 0] < T[2]).all() and (x[:, 1] > T[1]).all() and (x[:, 1] < T[3]).all()


def test_kept_tables_are_the_ones_worked_out(env, tmp_path, monkeypatch):
    """Speed 14, 23: from the disk every number is the same; another map or a broken file is worked out again; the match bot by itself writes nothing; all share one copy that nobody can write on"""
    body = env.goals.body
    monkeypatch.setenv("ALLEN_CACHE", str(tmp_path)); mi = min(env.arena_infos, key=lambda m: len(m.get("solid_walls") or [])); files = lambda: sorted(tmp_path.glob("routes_*"))

    def same(a, b):
        assert type(a) is type(b)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and np.array_equal(a, b)
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b) and [same(x, y) for x, y in zip(a, b)] is not None
        else:
            assert a == b
    new, first = G.Routes(mi, body=body), G.kept(mi, body); assert len(files()) == 1
    with monkeypatch.context() as m:
        m.setattr(G, "Routes", None); again = G.kept(mi, body)  # read, not worked out
    assert again is not first and vars(again).keys() == vars(new).keys()
    for k, v in vars(new).items():
        if k not in ("_ways", "_live"): same(v, vars(again)[k]); same(v, vars(first)[k])
    assert not again.D.flags.writeable and again.D.flags.aligned
    if body:
        from allen_bot.livemap import LiveMap
        live = LiveMap([mi], 200); z = np.zeros(200, np.int64); live.sync(z, live.home[z], np.ones((200, live.n_pr))); p = new.cells[np.random.default_rng(1).integers(0, new.n, 200)] + np.float32(.3)
        same(*(t.stand(z, live, np.arange(200), p)[0] for t in (new, again)))
    whole = files()[0].read_bytes()
    for n in (0, 1000, len(whole) // 2, len(whole) - 9): files()[0].write_bytes(whole[:n]); same(G.kept(mi, body).D, new.D); assert len(files()) == 1 and files()[0].read_bytes() == whole  # half a file
    other = {**mi, "bounds": {**mi["bounds"], "max_x": mi["bounds"]["max_x"] + 0.5}}; G.kept(other, body); assert len(files()) == 2
    monkeypatch.setattr(G, "FROM_DISK", False); monkeypatch.setattr(G, "_tables", {}); G.table({**mi, "arena_id": "x", "bounds": {**mi["bounds"], "max_x": mi["bounds"]["max_x"] + 1}}); assert len(files()) == 2


def test_a_crate_in_the_way_is_the_same_for_one_place_and_for_all(env):
    """Speed 15: all places at once and only the crates near him, against the formula as it was"""
    g, seen = np.random.default_rng(4), 0
    for mi in env.arena_infos:
        t = G.table(mi, env.goals.body)
        if not t.crates:
            continue
        n = 4000; b = mi["bounds"]; me = np.stack([g.uniform(b["min_x"], b["max_x"], n), g.uniform(b["min_y"], b["max_y"], n)], -1).astype(np.float32)
        near = g.integers(0, len(t.crates), n); me[::2] = (np.array([t.crates[k][0] for k in near]) + g.normal(0, 1.5, (n, 2)))[::2]  # half of them beside a crate
        to = (me[:, None] + g.normal(0, 3, (n, G.N_GOALS, 2))).astype(np.float32); to[::7, 0] = me[::7]; pb = (g.random((n, len(mi["breakable_props"]))) < .3).astype(np.float32); want = np.zeros(to.shape[:2], bool)
        for k in range(G.N_GOALS):
            v = to[:, k] - me; l = np.linalg.norm(v, axis=-1); u = v / np.maximum(l, 1e-6)[:, None]
            for c, r, j in t.crates:
                w = c - me; along = (w * u).sum(-1); side = np.abs(w[:, 0] * u[:, 1] - w[:, 1] * u[:, 0])
                want[:, k] |= (along > -0.2) & (along < np.minimum(2.0, l) + r) & (side < r + 0.9 * PLAYER_R) & ~(pb[:, j] > 0.5) & (l > 1e-3)
        assert np.array_equal(t.crate_ahead(me, to, pb), want) and np.array_equal(t.crate_ahead(me, to[:, 3], pb), want[:, 3]); seen += int(want.sum())
    assert seen > 1000
