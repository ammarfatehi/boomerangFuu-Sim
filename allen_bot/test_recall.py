"""D119: button and recall inputs match the simulator, the throw toggle means what it says, and the numpy bot plays like the net."""
import numpy as np
import pytest
import torch

from allen_bot.env import AllenVecEnv
from allen_bot.features import TOTAL_FEAT_DIM_PATH
from allen_bot.policy import AllenPolicy, ckpt_has_rec, ckpt_has_toggle, ckpt_obs_dim
from allen_bot.recall import REC_ME, REC_W, RecallTracker, pull

DIM = TOTAL_FEAT_DIM_PATH + REC_W


@pytest.fixture(autouse=True)
def _maps(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,square")


def _env(n=8, **kw):
    e = AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, seed=3, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, **kw)
    e.shaping_scale = 0.0
    return e


def _script(rng, n, held):
    """Random walking; the button is pressed and let go in stretches, so throws and real recalls happen."""
    sw = rng.random(n) < np.where(held, 0.07, 0.15)
    return np.stack([rng.integers(0, 17, n), sw, rng.random(n) < 0.03, rng.random(n) < 0.02], -1).astype(np.int64)


def test_toggle_is_the_same_game_as_hold():
    a, b = _env(recall_feats=True), _env(recall_feats=True, throw_toggle=True)
    rng, held = np.random.default_rng(0), np.zeros(8, bool)
    for _ in range(400):
        sw = _script(rng, 8, held)
        held = held ^ (sw[:, 1] > 0)
        h = sw.copy()
        h[:, 1] = held
        for x, y in zip(a.step(h), b.step(sw)):
            np.testing.assert_array_equal(x, y)
        held = b.throw_held.copy()  # a new round starts with the button up
        np.testing.assert_array_equal(a.throw_held, held)
        alive = b.alive.reshape(-1)
        np.testing.assert_array_equal(b.learner_obs()[alive, TOTAL_FEAT_DIM_PATH] > 0.5, held[alive])


class _Tap:
    """Plays random walking with held throws and recalls, and compares its own and its enemy's recall inputs with the simulator."""
    obs_version = 2

    def __init__(self, be, seat, seed, log):
        self.be, self.seat, self.rng, self.log = be, seat, np.random.default_rng(seed), log

    def reset(self):
        self.tr, self.tick, self.held, self.a = RecallTracker(1, 1 / 30), 0, np.zeros(1, bool), np.zeros(5, np.float32)

    def act(self, obs):
        from allen_bot.features import adapt_obs_277
        if self.tick % 2 == 0:
            f = self.tr.update(adapt_obs_277(obs)[None], self.held, np.float32([[32, 32]]))[0]
            env = self.be._env
            core = env._sim
            pl = {p["id"]: p for p in core.get_snapshot()["players"]}
            me, foe = pl[self.seat], pl[1 - self.seat]
            if self.tick > 90 and me["alive"] and foe["alive"]:
                self.log["me"].append((f[3] > 0.5, bool(me["retrieving"])))
                self.log["foe"].append((f[REC_ME] > 0.5, bool(foe["retrieving"])))
                if f[REC_ME] < 0.5 or f[REC_ME + 1] > 0.2:  # a recall pulls only after 0.22 s: leave out the first moments
                    self.log["foe, pulling"].append(self.log["foe"][-1])
            s = _script(self.rng, 1, self.held)[0]
            self.held = self.held ^ (s[1] > 0)
            ang = s[0] * 2 * np.pi / 16
            go = 0.0 if s[0] == 16 else 1.0
            self.a = np.float32([go * np.cos(ang), go * np.sin(ang), self.held[0], s[2], s[3]])
        self.tick += 1
        return self.a


def test_recall_inputs_match_the_simulator():
    from tournament.backends import SimBackend
    log, be = {"me": [], "foe": [], "foe, pulling": []}, SimBackend(record_replays=False, max_ticks=1500)
    for k in range(6):
        be.play_round([_Tap(be, 0, 2 * k, log), _Tap(be, 1, 2 * k + 1, log)], _arena(), k)
    res = {}
    for who, x in log.items():
        x = np.array(x)
        said, true = x[:, 0], x[:, 1]
        res[who] = dict(n=len(x), recalling=true.mean(), right_when_said=true[said].mean(), found=said[true].mean())
    print(res)
    assert res["me"]["recalling"] > 0.02
    assert min(res["me"]["right_when_said"], res["me"]["found"]) > 0.95, res
    # A player who just stands there looks the same, and these random walkers do that a lot. Real bots don't: 85-94% right (D119).
    assert res["foe, pulling"]["right_when_said"] > 0.55 and res["foe"]["found"] > 0.95, res


def _arena():
    from allen_bot.field_eval import EVENT_DUEL_MAPS
    return EVENT_DUEL_MAPS[0]


def test_a_recall_starts_pulling_after_a_fifth_of_a_second():
    assert pull(np.array([0.2]))[0] == 0.0 and 0.0 < pull(np.array([0.25]))[0] < 0.05 and abs(pull(np.array([9.0]))[0] - 0.8) < 1e-6


@pytest.mark.parametrize("toggle", [False, True])
def test_numpy_bot_plays_like_the_net(toggle, tmp_path):
    from allen_bot.submission_v2 import AllenBotV2, export
    torch.manual_seed(5)
    pol = AllenPolicy(obs_dim=DIM, toggle=toggle).eval()
    with torch.no_grad():
        for h in pol.actor_heads:
            h.weight.mul_(150.0)
    torch.save(pol.state_dict(), tmp_path / "a.pt")
    sd = pol.state_dict()
    assert ckpt_has_rec(sd) and ckpt_has_toggle(sd) == toggle and ckpt_obs_dim(sd) == DIM
    export(str(tmp_path / "a.pt"), str(tmp_path / "a.npz"))
    env = _env(1, recall_feats=True, throw_toggle=toggle)
    bot, worst, held_steps = AllenBotV2(tmp_path / "a.npz", greedy=False, seed=1), 0.0, 0
    bot.on_round_start(env.arena_infos[int(env.get_arena_indices()[0])])
    for _ in range(300):
        raw, md = env.raw277[0, 0].copy(), env.vec.get_map_dynamic()
        with torch.no_grad():
            want = pol.actor_logits(torch.from_numpy(env.learner_obs()))
        mg = bot._mapgrid
        mg_dyn, mg.dyn_from_map_state = mg.dyn_from_map_state, lambda *_a, md=md: tuple(np.asarray(x)[0] for x in md)
        z = {}
        lg = bot.logits_from_features
        bot.logits_from_features = lambda f: z.setdefault("l", lg(f))
        a = bot._decide(raw)
        bot.last = a
        del bot.logits_from_features
        mg.dyn_from_map_state = mg_dyn
        worst = max(worst, max(float(np.abs(w[0].numpy() - g).max()) for w, g in zip(want, z["l"])))
        d = 16 if a[0] == a[1] == 0 else int(round(np.arctan2(a[1], a[0]) / (2 * np.pi / 16))) % 16
        thr = int(a[2]) ^ int(env.throw_held[0]) if toggle else int(a[2])
        env.step(np.array([[d, thr, int(a[3]), int(a[4])]]))
        held_steps += int(a[2])
        if env.ended[0] or not env.alive[0, 0]:
            while not env.alive[0, 0]:
                env.step(np.array([[16, 0, 0, 0]]))
            bot.on_round_start(env.arena_infos[int(env.get_arena_indices()[0])])
            env._refresh_features(np.ones(1, bool))
    assert held_steps > 5
    assert worst < 2e-3, worst


def test_older_net_plays_the_same_with_the_new_inputs():
    torch.manual_seed(2)
    old = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH).eval()
    new = AllenPolicy(obs_dim=DIM).eval()
    new.load_actor_state_dict(old.actor_state_dict())
    env = _env(recall_feats=True)
    rng, held = np.random.default_rng(0), np.zeros(8, bool)
    for _ in range(60):
        s = _script(rng, 8, held)
        s[:, 1] = held = held ^ (s[:, 1] > 0)
        env.step(s)
    x = torch.from_numpy(env.learner_obs())
    for a, b in zip(old.actor_logits(x[:, :TOTAL_FEAT_DIM_PATH]), new.actor_logits(x)):
        assert torch.allclose(a, b, atol=1e-6)
    assert x[:, TOTAL_FEAT_DIM_PATH:].abs().sum() > 0


def test_fresh_toggle_net_switches_a_quarter_of_the_time():
    torch.manual_seed(0)
    p = AllenPolicy(obs_dim=DIM, toggle=True).eval()
    x = torch.zeros(2, DIM)
    x[1, TOTAL_FEAT_DIM_PATH] = 1.0
    q = torch.softmax(p.actor_logits(x)[1], -1)[:, 1]
    assert 0.22 < q[0] < 0.28 and 0.22 < q[1] < 0.28


def test_saved_moment_keeps_the_button():
    env = _env(6, recall_feats=True, throw_toggle=True, mid_starts=0.5)
    rng, seen = np.random.default_rng(1), 0
    for _ in range(1000):
        env.step(_script(rng, 6, env.throw_held))
        for e in range(6):
            if env.ended[e] and env.mid.cur[e] is not None:
                m = env.mid.cur[e]
                assert env.throw_held[e] == m["held"]
                want = m["rec"]["t_held"] + 1 / 30 if m["held"] else 0.0
                assert abs(env.rec.t_held[e] - want) < 1e-5
                seen += 1
    assert seen > 3


def test_recalling_thrower_pulls_its_disc_back(monkeypatch):
    """D121: aimbot:1.0:recall really recalls and keeps throwing; aimbot:1.0 never does. The enemy-recall input sees it."""
    from allen_bot.snapshot import SnapshotPool, pool_member
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed")
    share, throws = {}, {}
    for spec in ("aimbot:1.0", "aimbot:1.0:recall"):
        env = _env(recall_feats=True)
        pool = SnapshotPool(None, "cpu", seed=1)
        pool.add_net(pool_member(spec))
        env.pool, env.snapshot_prob = pool, 1.0
        for e in range(env.N):
            env._draw_opponents(e)
        rng, seen, thrown, live, had = np.random.default_rng(0), 0, 0, 0, None
        for _ in range(900):
            a = np.stack([rng.integers(0, 17, env.N), *np.zeros((3, env.N), int)], -1)
            env.step(a)
            f = env.learner_obs()[:, TOTAL_FEAT_DIM_PATH:]
            ok = env.alive[:, 0]
            seen, live = seen + int((f[ok, REC_ME + 1] > 0.22).sum()), live + int(ok.sum())
            armed = env.obs[:, 1, 6] > 0.5
            if had is not None:
                thrown += int((had & ~armed & ~env.ended).sum())
            had = armed
        share[spec], throws[spec] = seen / live, thrown / live * 1800
    print("recalling over .22 s", share, "discs leaving its hand a minute", throws)
    assert share["aimbot:1.0:recall"] > 0.05 > 0.01 > share["aimbot:1.0"], share
    assert throws["aimbot:1.0:recall"] > 0.7 * throws["aimbot:1.0"], throws
