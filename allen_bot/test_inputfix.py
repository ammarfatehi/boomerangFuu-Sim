"""D148: the corrected inputs (inputfix.py) against the simulator's own state."""
import os

import numpy as np
import pytest

os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
from allen_bot.features import DISC_FEAT_DIM, DISC_SLICE_START, OPP_SLICE_START, FeatureExtractor, adapt_obs_277
from allen_bot.physics import ArenaWalls
from allen_bot.recall import RecallTracker

D, O = DISC_SLICE_START, OPP_SLICE_START


class Wild:
    """Runs at the enemy, throws and slashes at random: plenty of parries, catches and disarms."""

    def __init__(self, seed: int, apart: bool = False) -> None:  # apart: circles the enemy instead, so discs fly longer
        self.r, self.hold, self.apart = np.random.default_rng(seed), 0, apart

    def act(self, o: np.ndarray) -> np.ndarray:
        d = np.array([-o[16], o[15]]) if self.apart else o[15:17]
        self.hold = self.hold - 1 if self.hold > 0 else 6 * (self.r.random() < 0.05)
        return np.array([*(d / max(np.linalg.norm(d), 1e-5)), self.hold > 1, self.r.random() < 0.01, self.r.random() < 0.06], np.float32)


@pytest.fixture(scope="module")
def played():
    """Two wild bots, 40 rounds: (inputs, raw obs, me, him, discs, ids of disarmed discs, arena size) per decision."""
    from bfu_sim.env import BoomerangFuEnv
    out = []
    for k in range(40):
        arena = ("rooms", "square", "temple", "maze")[k % 4]
        e = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False, combat_delay_at_start_s=1.2)
        e.reset(seed=700 + k, options={"arena_id": arena, "active_players": 2, "powerups_enabled": False})
        mi = e.get_map_info()
        bots = [Wild(k), Wild(k + 50)]
        fe, walls, wh = FeatureExtractor(1, oob=True, fix=True), ArenaWalls.from_map_info(mi), np.array([mi["size"]], np.float32)
        loose, prev, rows = set(), set(), []
        for t in range(900):
            if len(e.agents) < 2:
                break
            ob = e.get_observations_version(2)
            s = e.get_snapshot()
            ids, ev = {b["id"] for b in s["boomerangs"]}, {x["type"] for x in s.get("events", [])}
            loose = (loose & ids) | ((ids - prev) if "disarm" in ev else set())
            prev = ids
            if t % 2 == 0:
                raw = np.clip(adapt_obs_277(np.array(ob["player_0"], np.float32)), -10, 10)[None]
                f = fe.transform(raw, wh, arena_walls=walls, arena_centers=np.array([mi["center"]], np.float32))[0]
                if all(p["alive"] for p in s["players"][:2]):
                    rows.append((f.copy(), fe.raw[0].copy(), s["players"][0], s["players"][1], s["boomerangs"], set(loose), wh[0]))
            e.step({f"player_{i}": b.act(np.array(ob[f"player_{i}"], np.float32)) for i, b in enumerate(bots)})
        out.append(rows)
    return out


def test_slash_cooldown(played):
    for who, i in ((2, 96), (3, O + 23)):
        x = np.array([(r[0][i] * 0.66, max(r[who]["slash_cd"], 0.0)) for rows in played for r in rows[2:]])
        busy = x[:, 1] > 0.034
        assert busy.sum() > 300
        # What is left (4.6% here, .4% in real matches) can't be seen: a disc thrown and caught again between two decisions (these
        # bots hug each other), or a second slash while the flag of the first is still on.
        assert (x[busy, 0] <= 0.001).mean() < 0.06, "says ready while it is not"
        assert (np.abs(x[:, 0] - x[:, 1]) > 0.05).mean() < 0.06


@pytest.mark.parametrize("what,counts", [("clash", True), ("stunned before it", True), ("dash hits me", False), ("empty-handed swing", False), ("same clash, next look", False)])
def test_what_is_a_clash(what, counts):
    """D149: two armed swings that meet throw both straight apart at the same speed; everything else that stuns a swinging player is none."""
    from allen_bot.aimbot import P_VEL, V2_ENEMY_OFF
    from allen_bot.inputfix import ObsFix
    f, wh, on = ObsFix(1, 1 / 60), np.array([[32.0, 32.0]], np.float32), np.ones(1, bool)

    def look(v_me, v_foe, stun_me, stun_foe, foe_armed=True):
        o = np.zeros((1, 269), np.float32)
        o[0, 2], o[0, 6], o[0, 10], o[0, 11] = v_me / P_VEL, 1, 1, stun_me
        e = o[0, V2_ENEMY_OFF:]
        e[0], e[2], e[4], e[7], e[11], e[12], e[14] = 2 / 32, v_foe / P_VEL, 1, foe_armed, 1, stun_foe, 1
        f.update(o, wh, on)
        return f.parried[0, :2].tolist()

    look(20, -20, what == "stunned before it", 0)
    got = look(*{"dash hits me": (-15, 6, 1, 0), "empty-handed swing": (-3, 3, 1, 1, False)}.get(what, (-3, 3, 1, 1)))
    if what == "same clash, next look":
        got = look(-6, 6, 1, 1)
    assert got == [counts, counts]


def test_disarmed_disc_is_nobodys(played):
    n = 0
    for rows in played:
        for f, raw, me, he, discs, loose, wh in rows:
            for s in range(12):
                g = f[D + s * DISC_FEAT_DIM:D + (s + 1) * DISC_FEAT_DIM]
                if g[6] < 0.5:
                    continue
                at = np.array([me["x"], me["y"]]) + g[:2] * wh
                b = min(discs, key=lambda b: np.hypot(b["x"] - at[0], b["y"] - at[1]))
                if b["id"] in loose:
                    n += 1
                    assert g[7] == 0.5 and g[9] == 1.0 and g[14] == 0.0  # nobody's, on the ground, harmless
                else:
                    assert g[7] != 0.5 and (g[14] > 0.5) == (b["state"] != "dropped")
    if n == 0:
        pytest.skip("nobody was disarmed in these rounds")


def test_many_rows_as_one(played):
    """Training makes the inputs for many rows at once, the match bot for one."""
    n = min(len(r) for r in played)
    raws = np.array([[r[1] for r in rows[:n]] for rows in played])  # already corrected ones: any input will do here
    M = len(played)
    wh = np.stack([rows[0][6] for rows in played])
    many, one = FeatureExtractor(M, fix=True), [FeatureExtractor(1, fix=True) for _ in range(M)]
    for t in range(n):
        a = many.transform(raws[:, t], wh)
        b = np.concatenate([fe.transform(raws[i:i + 1, t], wh[i:i + 1]) for i, fe in enumerate(one)])
        assert np.allclose(a, b, atol=1e-5)


def test_reset_and_recall():
    fe, tr = FeatureExtractor(2, fix=True), RecallTracker(2, 1 / 30)
    fe.fix.recall[:] = 1.0
    fe.fix.tag[:] = 3.0
    fe.reset_mask(np.array([True, False]))
    assert fe.fix.recall[0].sum() == 0 and fe.fix.recall[1].sum() == 6 and (fe.fix.tag[0] == -9).all() and (fe.fix.tag[1] == 3).all()
    fe.fix.me = np.array([0, 3])
    tr.t_rec[:] = 0.4, 0.7
    fe.fix.note_recall(tr)
    assert np.allclose(fe.fix.recall[[0, 1], [0, 3]], [0.4, 0.7])


def test_ready_inputs():
    """D150: "a slash / a throw pressed now goes off at once" against what the simulator would do."""
    from bfu_sim.env import BoomerangFuEnv
    from allen_bot.features import READY_AT
    said, true = [], []
    for k in range(16):
        arena = ("rooms", "square", "temple", "maze")[k % 4]
        e = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False, combat_delay_at_start_s=1.2)
        e.reset(seed=300 + k, options={"arena_id": arena, "active_players": 2, "powerups_enabled": False})
        mi, bots, held, rows = e.get_map_info(), [Wild(k, True), Wild(k + 50, True)], False, []
        fe, rec, wh = FeatureExtractor(1, oob=True, fix=True, ready=True), RecallTracker(1, 1 / 30), np.array([mi["size"]], np.float32)
        for t in range(700):
            if len(e.agents) < 2:
                break
            ob, p = e.get_observations_version(2), e._sim.get_player_state(0)
            free = ob["player_0"][11] < 0.5 and ob["player_0"][12] < 0.5  # neither stunned nor falling
            rows.append((free and not p["is_aiming"] and (p["attacks_left"] > 0 or (p["boomerangs_held"] == 0 and p["disarms_left"] > 0)),
                         free and p["attacks_left"] > 0 and p["boomerangs_held"] > 0))
            if t % 2 == 0:
                raw = np.clip(adapt_obs_277(np.array(ob["player_0"], np.float32)), -10, 10)[None]
                f = fe.transform(raw, wh, recall=rec, held=np.array([held]))[0]
                said.append(f[list(READY_AT)])
            act = [b.act(np.array(ob[f"player_{i}"], np.float32)) for i, b in enumerate(bots)]
            held = act[0][2] > 0.5
            e.step({f"player_{i}": a for i, a in enumerate(act)})
        rows.append(rows[-1])
        true += [np.maximum(rows[i], rows[i + 1]) for i in range(0, len(rows) - 1, 2)]
    said, true = np.array(said[:len(true)]) > 0.5, np.array(true) > 0.5
    assert 0.1 < true[:, 0].mean() < 0.95 and 0.02 < true[:, 1].mean() < 0.95  # both happen
    # left over (.4% / .3% in real duels): these two press at random and slash again while the flag of the last swing is still on
    assert (said != true).mean(0).max() < 0.08


def test_kill_input():
    """D151: the chance that a slash now kills: high next to somebody helpless, none through a wall, far off or without a disc."""
    from allen_bot import killsense
    from allen_bot.features import V2_OBS_DIM
    fe = FeatureExtractor(1, oob=True, fix=True, ready=True, kill=True)
    me, foe = np.zeros((1, 13), np.float32), np.zeros((1, 15), np.float32)
    me[0, 4], me[0, 6] = 1, 1
    foe[0, 4], foe[0, 5] = 1, 1
    fe.can_slash = np.array([True])

    class Wall:
        def __init__(self, at):
            self.at = at

        def cast(self, rows, ox, oy, dx, dy, max_dist, radius):
            return self.at < max_dist, np.full(len(ox), self.at, np.float32)

    def now(d, wall=99.0, armed=1.0, ticks=False):
        me[0, 6] = armed
        track = np.array([[[0.9, 0.0, 0.0, 0.0]]], np.float32)  # he has just dashed
        fe._kills(me, foe[None], np.array([[d]], np.float32), np.array([[[1.0, 0.0]]], np.float32), track, np.array([[True]]), Wall(wall), np.zeros((1, 2), np.float32))
        return float(fe.kill_ticks[0] if ticks else fe.kill_now[0])
    assert V2_OBS_DIM == 269 and killsense.FILE.exists()
    assert now(1.8, ticks=True) < 8 and now(1.8, wall=0.8, ticks=True) == 18 and now(1.8, ticks=True) < now(4.5, ticks=True)
    assert np.allclose(killsense.ticks_left(np.array([[1.0] * 9, [0.0] * 9, [0.0] * 5 + [1.0] * 4])), [0, 18, 6])
    assert now(1.8) > 0.6 and np.allclose(fe.kill_dir, [[1, 0]])
    assert now(1.8, wall=0.8) == 0 and now(6.0) == 0 and now(1.8, armed=0.0) == 0 and now(4.5) < now(1.8) - 0.15


def test_fight_inputs():
    """D153: the stun clock starts by what began the stun and runs down; his slash is a danger only if he can slash and nothing is between us."""
    from allen_bot.inputfix import STUN_DASHED, STUN_DASHES, STUN_DISARM, ObsFix
    wh = np.array([[30.0, 30.0]], np.float32)

    def see(mine, his):
        o = np.zeros((1, 269), np.float32)
        o[0, 4], o[0, 6], o[0, 18], o[0, 19], o[0, 21], o[0, 28], o[0, 14] = 1, 1, 1, -1, 1, 1, 2 / 30
        for i, v in mine.items():
            o[0, i] = v
        for i, v in his.items():
            o[0, 14 + i] = v
        o[0, 89 + 8::12] = -1
        return o
    for first, then, want in ((({9: 1}, {10: 1}), ({11: 1}, {12: 1}), (STUN_DASHES, STUN_DASHES)), (({}, {10: 1}), ({11: 1}, {}), (STUN_DASHED, 0)),
                              (({10: 1}, {}), ({10: 1}, {12: 1, 7: 0}), (0, STUN_DISARM))):
        fx = ObsFix(1, 1 / 30)
        on = np.ones(1, bool)
        fx.update(see(*first), wh, on)
        fx.update(see(*then), wh, on)
        assert np.allclose(fx.stun_left[0, :2], [w - 1 if w else 0 for w in want]), (first, fx.stun_left)
        fx.update(see(*then), wh, on)
        assert np.allclose(fx.stun_left[0, :2], [w - 3 if w else 0 for w in want])
        fx.update(see({}, {}), wh, on)
        assert not fx.stun_left.any()

    fe = FeatureExtractor(1, oob=True, fix=True, fight=True)
    f = fe.transform(see({}, {}), wh)
    a = 106 + 34
    assert f[0, a] == 0 and f[0, a + 1] == 1 and f[0, a + 2] == 1 and f[0, a + 3] < 0.6 and f[0, 25] == 0  # he stands before me and can slash
    assert fe.transform(see({}, {7: 0}), wh)[0, a + 3] == 1 and fe.transform(see({}, {0: 8 / 30}), wh)[0, a + 3] == 1  # no disc in his hand; far off
    f = fe.transform(see({11: 1}, {12: 1}), wh)
    assert f[0, 25] > 0.4 and f[0, a] > 0.4 and f[0, a + 1] == 0 and f[0, a + 3] == 1
    old = FeatureExtractor(1, oob=True, fix=True).transform(see({}, {}), wh)
    new = FeatureExtractor(1, oob=True, fix=True, fight=True).transform(see({}, {}), wh)
    assert set(np.nonzero(old != new)[1]) <= {25, a, a + 1, a + 2, a + 3}


def test_input_scales_fold_away():
    """D152: scaled inputs give mean 0, spread 1; the exported net without the scaling plays the same."""
    import torch
    from allen_bot.policy import FIRST_LAYERS, AllenPolicy, arch_from_state_dict, fold_input_scales, measure_input_scales
    torch.manual_seed(0)
    dim = 2561
    a = AllenPolicy(obs_dim=dim, menu=True, rel=True, critic_priv_dim=0)
    obs = torch.rand(64, dim) * torch.rand(dim)
    z = measure_input_scales(a, [(obs, None)])
    b = AllenPolicy(obs_dim=dim, menu=True, rel=True, critic_priv_dim=0, scale=True)
    b.set_input_scales(z)
    sd = b.state_dict()
    assert arch_from_state_dict(sd)["scale"] and not arch_from_state_dict(a.state_dict())["scale"]
    a.load_state_dict(fold_input_scales(sd))
    assert not any(k.endswith(("in_mu", "in_sd")) for k in fold_input_scales(sd))
    for x, y in zip(a.actor_logits(obs), b.actor_logits(obs)):
        assert torch.allclose(x, y, atol=1e-5)
    assert torch.allclose(a.get_value(obs), b.get_value(obs), atol=1e-4)
    c = AllenPolicy.from_checkpoint(sd, dim)
    assert c.scale and torch.equal(c.get_submodule(FIRST_LAYERS[0]).in_sd, b.get_submodule(FIRST_LAYERS[0]).in_sd)


def test_flag_travels_and_pool_refuses():
    import torch
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_kill, ckpt_has_ready, ckpt_has_true
    from allen_bot.snapshot import SnapshotPool
    env = AllenVecEnv(num_envs=2, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True,
                      path_feats=True, recall_feats=True, menu=True, true_inputs=True, ready_inputs=True, kill_input=True, fight_inputs=True)
    assert env.fe.fix is not None and env.fe.ready and env.fe.kill and env.fe.fight
    p = AllenPolicy(obs_dim=env.obs_dim, menu=True, rel=True, true=True, ready=True, kill=True, fight=True)
    sd = p.actor_state_dict()
    assert ckpt_has_true(sd) and arch_from_state_dict(sd)["true"] and ckpt_has_ready(sd) and arch_from_state_dict(sd)["ready"] and ckpt_has_kill(sd) and arch_from_state_dict(sd)["kill"] and arch_from_state_dict(sd)["fight"] and "actor_enc.fight_inputs" in sd
    assert AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, device="cpu", actor_only=True).true
    with pytest.raises(NotImplementedError):
        SnapshotPool(None, "cpu").add_net(p)


# --- the map as it is now, and where dashes and discs go
def _info(arena):
    from bfu_sim.env import BoomerangFuEnv
    e = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False)
    e.reset(seed=1)
    return e.get_map_info()


def _cast(lm, row, a, b, r=0.0):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    n = np.linalg.norm(b - a)
    d = (b - a) / n
    hit, dist, *_ = lm.cast(np.array([row]), a[:1], a[1:], d[:1], d[1:], np.array([n], np.float32), r)
    return bool(hit[0]), float(dist[0])


def test_live_map_gates_and_pots():
    from allen_bot.livemap import LiveMap
    infos = [_info("square"), _info("enclosed")]
    lm = LiveMap(infos, 3)
    ai, mw, pb = np.array([0, 0, 1]), np.zeros((3, lm.n_mw, 2), np.float32), np.zeros((3, lm.n_pr), np.float32)
    mw[:] = lm.home[ai]
    mw[1, 0] += (500.0, 0.0)  # row 1: this gate is somewhere else
    lm.sync(ai, mw, pb)
    g = lm.home[0, 0]
    ray = (g + (-3.0, 0.0), g + (0.0, 0.0))
    a, b = _cast(lm, 0, *ray), _cast(lm, 1, *ray)
    assert a[0] and (not b[0] or b[1] > a[1] + 0.05)
    mw[1, 0] = g + (0.0, 9.0)  # and now it stands there, away from where it began: hit there as here (its frame moves along, D243)
    lm.sync(ai, mw, pb)
    c = _cast(lm, 1, *(np.array(ray) + (0.0, 9.0)))
    assert c[0] and abs(c[1] - a[1]) < 1e-3
    c = infos[1]["breakable_props"][0]["shape"]
    pot = ((c["cx"] - 1.0, c["cy"]), (c["cx"], c["cy"]))
    hit, dist = _cast(lm, 2, *pot)
    assert hit and abs(dist - (1.0 - c["radius"])) < 0.02
    pb[2, 0] = 1.0
    lm.sync(ai, mw, pb)
    assert not _cast(lm, 2, *pot)[0]
    lm.sync(ai, mw, np.zeros_like(pb))  # a new round: it is back
    assert _cast(lm, 2, *pot)[0]


def test_portal():
    from allen_bot.livemap import LiveMap
    mi = _info("maze")
    lm = LiveMap([mi], 1).sync(np.zeros(1, int), LiveMap([mi], 1).home[:1], np.zeros((1, 1)))
    t = mi["teleportals"][0]
    c = np.array([[t["shape"]["cx"], t["shape"]["cy"]]], np.float32)
    back = mi["teleportals"][t["exit"]]
    up = np.array([[back["exit_up_x"], back["exit_up_y"]]], np.float32)  # out of this portal
    hit, out = lm.through_portal(np.zeros(1, int), c + 2.0 * up, c, 0.3, 0.3)
    assert hit[0] and np.linalg.norm(out[0] - (t["exit_x"], t["exit_y"])) < 1.0
    assert not lm.through_portal(np.zeros(1, int), c + 3.0 * up, c + 2.0 * up, 0.3, 0.3)[0][0]


@pytest.fixture(scope="module")
def checked():
    """36 rounds of two wild bots through the corrected inputs on the live map: how far off dashes and disc paths are, in units."""
    from allen_bot.livemap import LiveMap
    from bfu_sim.env import BoomerangFuEnv
    dash, disc = [], []
    for k in range(36):
        arena = ("rooms", "square", "pinball", "maze", "enclosed", "temple")[k % 6]
        e = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False, combat_delay_at_start_s=1.2)
        e.reset(seed=900 + k, options={"arena_id": arena, "active_players": 2, "powerups_enabled": False})
        mi = e.get_map_info()
        bots, fe, lm, wh = [Wild(k, k >= 12), Wild(k + 50, k >= 12)], FeatureExtractor(1, oob=True, fix=True), LiveMap([mi], 1), np.array([mi["size"]], np.float32)
        ids, S, F, A = [m["wall_index"] for m in mi.get("moving_walls", [])], [], {}, []
        for t in range(700):
            if len(e.agents) < 2:
                break
            ob, ms = e.get_observations_version(2), e.get_map_state(mi)
            S.append(e.get_snapshot())
            if t % 2 == 0:
                mw, pb = lm.home[:1].copy(), np.array([[p["id"] in ms["broken_prop_ids"] for p in mi.get("breakable_props", [])] + [False] * lm.n_pr])[:, :lm.n_pr]
                for m in ms["moving_walls"]:
                    mw[0, ids.index(m["wall_index"])] = m["x"], m["y"]
                raw = np.clip(adapt_obs_277(np.array(ob["player_0"], np.float32)), -10, 10)[None]
                F[t] = fe.transform(raw, wh, arena_walls=lm.sync(np.zeros(1, int), mw, pb), arena_indices=np.zeros(1, int),
                                    arena_centers=np.array([mi["center"]], np.float32))[0].copy()
            A.append([b.act(np.array(ob[f"player_{i}"], np.float32)) for i, b in enumerate(bots)])
            e.step({f"player_{i}": a for i, a in enumerate(A[-1])})
        for t, f in F.items():
            me, he = S[t]["players"][:2]
            if not (me["alive"] and he["alive"]):
                continue
            at = np.array([me["x"], me["y"]])
            for who, o in ((0, 102), (1, O + 38)):
                run = [s["players"] for s in S[t:]]
                n = next((i for i, p in enumerate(run) if not p[who]["dashing"]), None)
                if not n or not run[n][who]["alive"] or any(p[who]["slashing"] or p[j]["stunned"] for p in run[:n + 1] for j in (0, 1)):
                    continue
                if any(a[who][4] > 0.5 for a in A[t:t + n]):
                    continue  # a slash pressed later cuts the dash short
                dash.append(np.linalg.norm(at + f[o:o + 2] * wh[0] - (run[n][who]["x"], run[n][who]["y"])))
            for s in range(12):
                g = f[D + s * DISC_FEAT_DIM:D + (s + 1) * DISC_FEAT_DIM]
                if g[6] < 0.5 or g[14] < 0.5:
                    continue
                p = at + g[:2] * wh[0]
                b = min(S[t]["boomerangs"], key=lambda b: np.hypot(b["x"] - p[0], b["y"] - p[1]))
                n = int(round(g[29] * 30))
                path = [next((x for x in S[t + i]["boomerangs"] if x["id"] == b["id"]), None) if t + i < len(S) else None for i in range(n + 1)]
                w = b["owner_id"]
                if n == 0 or any(x is None or x["just_deflected"] for x in path) or any(
                        S[t + i]["players"][w]["retrieving"] or (S[t + i]["players"][w]["dashing"] and not S[t]["players"][w]["dashing"]) for i in range(n + 1)):
                    continue  # met something, or its owner did something new
                disc.append(np.linalg.norm(at + g[35:37] * wh[0] - (path[n]["x"], path[n]["y"])))
    return np.array(dash), np.array(disc)


def test_dash_landing(checked):
    d = checked[0]
    assert len(d) > 200 and np.median(d) < 0.15 and (d > 1.0).mean() < 0.01, (len(d), np.median(d), (d > 1.0).mean())


def test_disc_path(checked):
    d = checked[1]
    assert len(d) > 200 and np.median(d) < 0.3 and (d > 1.0).mean() < 0.12, (len(d), np.median(d), (d > 1.0).mean())


def test_catch_throws_back():
    """Who dashes into their own disc is thrown back: as sim.rs books it, a disc just knocked away stuns too."""
    from allen_bot.dashpath import PATH, predict
    from allen_bot.livemap import LiveMap
    from bfu_sim.env import BoomerangFuEnv
    e = BoomerangFuEnv(arena_id="square", active_players=2, powerups_enabled=False)
    e.reset(seed=1)
    lm = LiveMap([e.get_map_info()], 1)
    walls = lm.sync(np.zeros(1, int), lm.home[:1].copy(), np.zeros((1, lm.n_pr)))
    one = np.ones((1, 1), np.float32)
    z2 = np.zeros((1, 1, 2), np.float32)
    args = (z2 + [[-8.0, 0.0]], z2, z2 + [[1.0, 0.0]], one > 0, 0 * one, one > 0, one < 0, 0 * one, z2, 0 * one, 0.2 * one, np.array([[50.0, 50.0]]))
    at = np.zeros((1, 1, PATH + 1, 2), np.float32) + [-5.5, 0.0]
    vel = np.zeros((1, 1, PATH + 1, 2), np.float32) + [-20.0, 0.0]
    go = {k: predict(*[np.asarray(a).copy() for a in args], walls, np.zeros(1, int), keep=2, discs=None if k == "none" else (at, vel, hot * one, aim * one, one > 0))[0][0][0, 0, 0]
          for k, hot, aim in (("none", 0, 0), ("tap", 0, 0), ("charged", 0, 1), ("hot", 9, 1))}
    assert go["tap"] == pytest.approx(go["none"]) and go["hot"] < go["charged"] < go["none"] - 0.1, go


def test_recall_counts_at_once():
    """The discs are followed with the recall as it is in this decision, not in the last one."""
    fe, tr = FeatureExtractor(1, fix=True), RecallTracker(1, 1 / 30)
    raw = np.zeros((1, 269), np.float32)
    from allen_bot.aimbot import V2_DISC_OFF
    raw[0, V2_DISC_OFF:V2_DISC_OFF + 12] = [0.2, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0.5]  # my disc, on its way back
    wh = np.array([[30.0, 20.0]], np.float32)
    for k in range(3):
        fe.transform(raw, wh, recall=tr, held=np.array([True]))
        assert fe.fix.recall[0, 0] == pytest.approx((k + 1) / 30)
    fe.transform(raw, wh, recall=tr, held=np.array([False]))
    assert fe.fix.recall[0, 0] == 0.0 and fe.rec_out[0, 3] == 0.0


def test_a_row_does_not_depend_on_the_others():
    """Many games at once must give each game what it would get alone (a long dash next door once changed where a short one slid to)."""
    from allen_bot.dashpath import predict
    from allen_bot.livemap import LiveMap
    from bfu_sim.env import BoomerangFuEnv
    e = BoomerangFuEnv(arena_id="maze", active_players=2, powerups_enabled=False)
    e.reset(seed=1)
    M, r = 40, np.random.default_rng(5)
    lm = LiveMap([e.get_map_info()], M)
    walls = lm.sync(np.zeros(M, int), np.repeat(lm.home[:1], M, 0), np.zeros((M, lm.n_pr)))
    f = lambda *s: r.normal(size=(M, 2) + s).astype(np.float32)
    face = f(2)
    face /= np.linalg.norm(face, axis=-1, keepdims=True)
    args = [f(2) * 4, f(2) * 12, face, r.random((M, 2)) < 0.6, r.random((M, 2)).astype(np.float32) * 0.2, np.ones((M, 2), bool), r.random((M, 2)) < 0.3,
            np.abs(f()) * 300, face[:, ::-1].copy(), np.abs(f()) * 0.05, np.full((M, 2), 0.2, np.float32), f(2)[:, 0] * 4]
    out, kept = predict(*[a.copy() for a in args], walls, np.arange(M), keep=2)
    for i in range(M):
        o, k = predict(*[a[i:i + 1].copy() for a in args], walls, np.arange(i, i + 1), keep=2)
        for x, y in zip(out + kept, o + k):
            assert np.allclose(x[i], y[0], atol=1e-5)
