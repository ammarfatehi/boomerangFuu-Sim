"""What the auto router and the navigator say, held against the game (D328): written by a reviewer who did not know the code; three of them find mistakes our other tests let through."""
import numpy as np
import pytest

from allen_bot import beyond as B, features as F, goals as G, navigator as N
from allen_bot.test_beyond import FULL_, _near, _posts, maze  # noqa: F401
from allen_bot.test_maptruth import new_sim, pool_env
from allen_bot.test_shield import KW


class Says:
    """A router that always names place k, if there is one; keeps what it was asked"""
    k = 0

    def pick(self, seen, places):
        self.places = places.copy(); return np.where(places[:, 4 * self.k] > .5, self.k, G.CENTER)


def test_through_a_portal_the_chosen_place_lies_where_the_same_place_lies(maze, monkeypatch):
    """recall/goals: 'the chosen one ... its way and distance again'; beyond: everything told as an angle from the line to the enemy turns with it"""
    from allen_bot import env as env_
    from allen_bot.autorouter import the_router
    new_sim(); monkeypatch.setenv("ALLEN_ARENAS", "maze"); monkeypatch.setattr(env_, "spawn_alts", lambda *a: [_posts(maze)]); n = 12; e = pool_env(monkeypatch, True, portal_foe=True, spawn_jitter=.5, **FULL_); r = np.random.default_rng(0); real = the_router(); box = {}
    class Ear:
        def pick(self, x, q): box["x"], box["q"] = x.copy(), q.copy(); return real.pick(x, q)
    e.navigator.router = Ear(); off = []; other = 0; rows = 0
    for t in range(200):
        on = np.nonzero(e.alive.reshape(-1))[0] if t else None; e.step(np.stack([_near(e, r, n)] + [np.zeros(n, np.int64)] * 3, -1)); e.pop_infos(); on = np.nonzero(e.alive.reshape(-1))[0]; q, x = box["q"], box["x"]
        if e._look is None: continue
        k = np.nonzero(np.isin(on, e._look.r[e._look.foe[:, 0].any(1)]) & (q[:, G.CHOOSE] < .5))[0]
        if not len(k): continue
        c = q[k, 4 * G.N_GOALS:5 * G.N_GOALS].argmax(1); each = q[k, :4 * G.N_GOALS].reshape(-1, G.N_GOALS, 4)[np.arange(len(k)), c]; d = q[k, G.CHOOSE + 2:G.CHOOSE + 4]
        off += np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(each[:, 2], each[:, 1]) - np.arctan2(d[:, 1], d[:, 0])))))).tolist(); right = q[k].copy(); right[:, G.CHOOSE + 2:G.CHOOSE + 5] = each[:, 1:]; other += (real.pick(x[k], right) != real.pick(x[k], q[k])).sum(); rows += len(k)
    off = np.array(off); print(f"{rows} decisions through a portal with a place chosen: the two copies differ by {np.median(off):.0f} degrees (median), over 5 in {np.mean(off > 5):.0%}; the router names another place in {other}")
    assert np.mean(off > 5) < .01


@pytest.mark.parametrize("arena", ["maze", "square"])
def test_at_a_lever_the_bot_is_told_to_slash(monkeypatch, arena):
    """navigator: 'something has to be slashed out of the way or a lever hit'; D286 'something has to be hit'. Both in _lead and in ask()/lead(), the card's way"""
    import torch
    monkeypatch.setenv("ALLEN_ARENAS", arena); from allen_bot.env import AllenVecEnv
    s = Says(); s.k = G.LEVER; monkeypatch.setattr("allen_bot.navigator.the_router", lambda: s); e = AllenVecEnv(num_envs=32, nav_input=True, **KW); told = card = at = 0
    for t in range(400):
        h = N.nav_of(e.learner_obs()); g = e.navigator.goals; i = np.arange(32); on = e.alive.reshape(-1); k = on & (g.lever[i, g.goal] >= 0); at += k.sum(); told += (h[k, 5] > .5).sum()
        spots = np.zeros((32, N.SPOTS_W), np.float32); e.navigator.open = (i[on], s.places); e.navigator.ask(spots); card += (N.lead(torch.from_numpy(spots), torch.from_numpy(np.maximum(g.goal, 0)))[:, 5].numpy()[k] > .5).sum(); e.navigator.open = None
        a = np.round(np.arctan2(h[:, 2], h[:, 1]) / (np.pi / 8)).astype(int) % 16; e.step(np.stack([a] + [np.zeros(32, np.int64)] * 3, -1)); e.pop_infos()
    print(arena, "decisions in which the next step is to hit a lever", at, "told so", told, "told so by the card", card); assert at > 50 and told == at and card == at


def test_in_bounds_is_a_place_as_long_as_the_arena_is_small(monkeypatch):
    """D182 'the area that stays in bounds in sudden death': the game's flag says 'it is shrinking', and goes off when that is over, both alive; the border stays where it is and kills after 3 s"""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed"); from allen_bot.env import AllenVecEnv
    e = AllenVecEnv(num_envs=24, nav_input=True, sd_curriculum=(1., 0., .5), **KW); g = e.navigator.goals; small = gone = out = 0; r = np.random.default_rng(0)
    for t in range(500):
        side = e.oob_side[:, 0]; k = e.alive[:, 0] & e.seat_alive[:, 1] & ((side[:, 2:4] - side[:, :2]).min(-1) < 1.9) & (side[:, 4] < .5); small += k.sum(); gone += (~g.ok[k, G.ZONE]).sum(); out += g.ok[k, G.SPOT].sum()
        h = N.nav_of(e.learner_obs()); a = np.round(np.arctan2(h[:, 2], h[:, 1]) / (np.pi / 8)).astype(int) % 16; e.step(np.stack([a] + [np.zeros(24, np.int64)] * 3, -1)); e.pop_infos()
    print(f"the arena has shrunk, both alive: {small} decisions, no place 'in bounds' in {gone}, 'spot 1' offered in {out}"); assert small > 100 and gone == 0


@pytest.mark.parametrize("arena", ["rooms", "maze", "enclosed"])
def test_cover_has_a_wall_between(monkeypatch, arena):
    """goals: 'cover'. The line from the enemy to the place must meet a wall, else it is none (a disc is .57 wide)"""
    from allen_bot.physics import DISC_CAST_R
    from allen_bot.test_discway import spots, world
    n = 300; I, nav, L = world(monkeypatch, arena, n); z = np.zeros(n, np.int64); rng = np.random.default_rng(0); wh, mid = (np.tile(np.array(I[0][k], np.float32), (n, 1)) for k in ("size", "center")); x, foe = spots(rng, nav, 0, n), spots(rng, nav, 0, n); pb = np.zeros((n, L.n_pr), np.float32); L.sync(z, L.home[z], pb)
    f = np.zeros((n, F.DISC_SLICE_END + 7), np.float32); f[:, :2] = (x - mid) / wh * 2; f[:, G.O:G.O + 2], f[:, G.O + 4] = (foe - x) / wh, 1; g = G.Goals(I, n, body=True); g.refresh(z, f, wh, mid, np.tile(np.float32([-1, -1, 1, 1] + [0] * 7), (n, 1)), (L.home[z], np.zeros((n, 4), np.float32), pb), None, L)
    k = np.nonzero(g.ok[:, G.COVER])[0]; v = g.t[0].cells[g.then[1][2][k, G.COVER]] - foe[k]; l = np.linalg.norm(v, axis=-1); u = (v / np.maximum(l, 1e-5)[:, None]).astype(np.float32); hit = L.cast(k, foe[k, 0], foe[k, 1], u[:, 0], u[:, 1], l.astype(np.float32), DISC_CAST_R)[0]
    print(f"{arena}: cover in {len(k)} places, a disc flies straight there in {1 - hit.mean():.0%}"); assert hit.mean() > .95


def test_old_and_new_cover_are_two_tables(monkeypatch, tmp_path):
    """goals.kept names a finished table by what it was made from: the switch has to be in there, else a comparison reads one table twice"""
    from allen_bot import routes
    from allen_bot.test_discway import world
    t = []; monkeypatch.setenv("ALLEN_CACHE", str(tmp_path))
    for on in (True, False, True):
        monkeypatch.setattr(routes, "COVER", on); I, *_ = world(monkeypatch, "enclosed", 2); t.append(G.kept(I[0], True).S)
    assert (t[0] == t[2]).all() and (t[0] != t[1]).mean() > .02


def test_every_map_begins_whole():
    """(All 0: he fell, standing still.) The border reads as full size from the first decision of a round until sudden death, on every map: else there is no cover there, ever (D328)"""
    import bfu_sim.env as E
    from allen_bot.features import oob_side_277
    d = E._resolve_default_data_dir(); C = E._load_constants_cached(d / "game_constants.json")[0]; AR = E._load_arenas_cached(d / "arenas")[0]; bad = {}
    assert len(AR) > 40
    for name, arena in AR.items():
        sim = E.SimCore(C, arena, 1, 2, False, False, obs_version=2); sim.reset(1)
        for t in range(0, 600, 60):
            s = oob_side_277(np.asarray(sim.get_observations_version(2), np.float32)[:1])[0]; off = np.abs(s[:5] - np.float32([-1, -1, 1, 1, 0])).max()
            if off > 1e-3 and s[:4].any(): bad[name] = (t, s[:5].round(3).tolist())
            for _ in range(60): sim.step(np.zeros((6, 5), np.float32))
    assert not bad, bad
