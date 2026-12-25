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

    def __init__(self, seed: int) -> None:
        self.r, self.hold = np.random.default_rng(seed), 0

    def act(self, o: np.ndarray) -> np.ndarray:
        d = o[15:17]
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


def test_flag_travels_and_pool_refuses():
    import torch
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_true
    from allen_bot.snapshot import SnapshotPool
    env = AllenVecEnv(num_envs=2, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True,
                      path_feats=True, recall_feats=True, menu=True, true_inputs=True)
    assert env.fe.fix is not None
    p = AllenPolicy(obs_dim=env.obs_dim, menu=True, rel=True, true=True)
    sd = p.actor_state_dict()
    assert ckpt_has_true(sd) and arch_from_state_dict(sd)["true"]
    assert AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, device="cpu", actor_only=True).true
    with pytest.raises(NotImplementedError):
        SnapshotPool(None, "cpu").add_net(p)
