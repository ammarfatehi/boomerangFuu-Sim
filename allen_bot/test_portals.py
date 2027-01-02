"""D318: Maze's portal is a step of the way like any other: the doors are those of the game, who follows the arrow or the navigator in the real simulator goes through where that is shorter and gets there,
the distances count it, and maps without portals are as they were."""
import numpy as np
import pytest

from allen_bot import features as F, goals as G, portals as P, ways as Y
from allen_bot.bodyroute import put_route
from allen_bot.routes import Routes
from allen_bot.test_bodyroute import seen
from allen_bot.test_discway import spots, world
from allen_bot.zonenav import PATH_DIM

Z = np.zeros(1, np.int64)


def game(arena="maze"):
    from bfu_sim.env import BoomerangFuEnv
    e = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False); e.reset(seed=1)
    for _ in range(90): e._sim.step(np.zeros((6, 5), np.float32))  # until they may move
    return e._sim


def put(s, me, foe): s.debug_set_player_kinematics(0, float(me[0]), float(me[1]), 0., 0., 0., 1); s.debug_set_player_kinematics(1, float(foe[0]), float(foe[1]), 0., 0., 0., 1); s.step(np.zeros((6, 5), np.float32))


def at(s, k=0): p = s.get_player_state(k); return np.array([p["x"], p["y"]], np.float32)


def walk(s, u):
    """A decision (two ticks) of walking along u -> where he is then, and did he go through"""
    a = np.zeros((6, 5), np.float32); a[0, :2] = u; was = at(s); s.step(a); s.step(a); now = at(s); return now, np.hypot(*(now - was)) > 3


def test_the_doors_are_those_of_the_game(monkeypatch):
    I, nav, L = world(monkeypatch, "maze", 1); D = P.doors(I[0]); s = game(); assert len(D) == 2 and [d.to for d in D] == [1, 0]; u = [np.array([-1., 0.]), np.array([1., 0.])]; u = u if D[0].front[0] < 0 else u[::-1]
    for d, v in zip(D, u):
        for side in (-.9, 0, .9):
            put(s, d.front - v * 2 + np.array([0, side]), (0, 8)); p, n = at(s), 0
            while n < 30:
                was = p; p, gone = walk(s, v); n += 1
                if gone: break
            assert gone and np.hypot(*(p - d.out)) < .45 and abs(was - d.front)[0] < .6, (was, p, d)
            q = D[d.to]; assert np.hypot(*(d.out - q.front)) < P.BODY - P.LEAN + .02  # he comes out in front of the other door
            for _ in range(12):  # and back again at once
                p, gone = walk(s, (q.front - p) / np.hypot(*(q.front - p)))
                if gone: break
            assert gone and np.hypot(*(p - q.out)) < .45, (p, q)


@pytest.mark.parametrize("who", ("arrow", "disc", "navigator", "old arrow"))
def test_who_follows_the_way_goes_through_in_the_game(monkeypatch, who):
    """From places all over Maze to places for which the portal is clearly the shorter way, in the real simulator"""
    from allen_bot.discway import put_way
    I, nav, L = world(monkeypatch, "maze", 1); rng = np.random.default_rng(3); mw, pb, sw = L.home[Z], np.zeros((1, L.n_pr), np.float32), np.zeros((1, 4), np.float32); L.sync(Z, mw, pb); D = P.doors(I[0]); g = G.Goals(I, 1, body=True); wh, mid = np.array([I[0]["size"]], np.float32), np.array([I[0]["center"]], np.float32); t = g.t[0]
    monkeypatch.setattr(P, "ON", False); old = Routes(I[0], body=True); monkeypatch.setattr(P, "ON", True); trips = []; free = [z for z in range(t.n) if z not in [f for f, _ in t.doors]]
    b_ = I[0]["bounds"]; free = [z for z in free if b_["min_x"] + 1 < t.cells[z][0] < b_["max_x"] - 1 and b_["min_y"] + 1 < t.cells[z][1] < b_["max_y"] - 1]  # out there the other one dies and the round ends
    while len(trips) < 16:
        x, q = (t.cells[rng.choice(free)] for _ in range(2)); b = t.D[0, t.cell(Z, x[None])[0], t.cell(Z, q[None])[0]]; o = old.D[0, old.cell(Z, x[None])[0], old.cell(Z, q[None])[0]]
        if not np.isfinite(b) or o - b < 2: continue
        s = game(); put(s, x, q); p, n, went, first = at(s), 0, False, None  # a new round each time: sudden death would kill the other one
        while np.hypot(*(p - q)) > 1.3 and n < 400:
            me = p[None]; f = np.zeros((1, F.DISC_SLICE_END), np.float32); f[:, [F.OPP_SLICE_START + 4, F.DISC_SLICE_START + 6, F.DISC_SLICE_START + 7]] = 1; f[:, :2], f[:, F.OPP_SLICE_START:F.OPP_SLICE_START + 2], f[:, F.DISC_SLICE_START:F.DISC_SLICE_START + 2] = (me - mid) / wh * 2, (q - me) / wh, (q - me) / wh
            if who == "navigator": g.refresh(Z, f, wh, mid, np.zeros((1, 5), np.float32), (mw, sw, pb), np.array([n == 0]), L); v, far = g.next[0, G.ENEMY] - p, g.dist[0, G.ENEMY]
            elif who == "old arrow": z = nav.biased_feats(Z, seen(nav, me, q[None]), pb=pb, mw=mw, through=True)[0][0]; v, far = z[1:3], z[3] * 40
            elif who == "disc": put_way(f, seen(nav, me, q[None]), nav, Z, L, Z, wh, mid, pb, mw); k = F.DISC_SLICE_START; v = f[0, k:k + 2] * wh[0]; far = np.hypot(*v)
            else: z = np.zeros((1, PATH_DIM), np.float32); z[:, 0] = 1; z = put_route(z, seen(nav, me, q[None]), nav, Z, L, Z, pb, mw)[0]; v, far = z[1:3], z[3] * 40
            first = first or far; p, gone = walk(s, v / max(np.hypot(*v), 1e-6)); went |= gone; n += 1
        trips.append((np.hypot(*(p - q)) <= (1.3 if who != "old arrow" else 2.5), went, n * 2 / 60 * 7.5 / max(b, 1), first / b)); assert trips[-1][0] or who == "old arrow", (x, q, p, b, o)
    ok, went, slow, told = np.array(trips, float).T; print(who, "through", went.mean(), "time by the way told", np.median(slow), slow.max(), "told", told.min(), told.max()); assert went.mean() > (.95 if who != "old arrow" else .8) and ok.mean() > .8  # the old arrow goes to the enemy's block of 3 x 3 cells, and sticks at a corner now and then (D272)


def test_the_distances(monkeypatch):
    I, nav, L = world(monkeypatch, "maze", 1); new = Routes(I[0], body=True); monkeypatch.setattr(P, "ON", False); old = Routes(I[0], body=True); assert not old.doors and len(new.doors) == 2 and 0 <= old.n - new.n < 9  # the cells that lie in a mouth are gone
    free = np.ones(new.n, bool); free[[f for f, _ in new.doors]] = False; z = np.linalg.norm(new.cells[free][:, None] - old.cells[None], axis=-1); assert z.min(1).max() < 1e-4; z = z.argmin(1); a, b = new.D[:, free][:, :, free], old.D[:, z][:, :, z]; w = np.isfinite(b); assert (a[w] <= b[w] + 1e-3).all() and .08 < (a[0][w[0]] < b[0][w[0]] - 1).mean() < .25
    assert np.isinf(new.D[:, free][:, :, ~free]).all()  # nobody is sent to stand in the mouth
    for k in ("mid", "spots"): assert np.linalg.norm(new.cells[getattr(new, k)] - old.cells[getattr(old, k)], axis=-1).max() < 1.1, k


@pytest.mark.parametrize("arena", ("rooms", "enclosed"))
def test_other_maps_are_as_they_were(monkeypatch, arena):
    I, nav, L = world(monkeypatch, arena, 1); new = Routes(I[0], body=True); W = Y.Ways(nav, L); assert not P.doors(I[0]) and not any(W.doors) and not W.shut[0].any() and not new.doors; monkeypatch.setattr(P, "ON", False); old = Routes(I[0], body=True)
    for k in ("cells", "ok", "D", "way", "kind", "S", "of", "spots", "mid"): np.testing.assert_array_equal(getattr(new, k), getattr(old, k))


def test_every_map_with_portals_has_doors_he_can_walk_to(monkeypatch):
    """All maps of the game: if one has portals in pairs, both doors stand where his body gets to in a straight line from the cell beside it"""
    from bfu_sim.env import BoomerangFuEnv
    some = []
    for a in BoomerangFuEnv(arena_id="maze", active_players=2).list_arenas():
        e = BoomerangFuEnv(arena_id=a, active_players=2, powerups_enabled=False); e.reset(seed=1); mi = e.get_map_info()
        if not mi.get("teleportals"): continue
        r = Routes(mi, body=True); some.append((a, len(mi["teleportals"]), len(r.doors)))
        for f, to in r.doors: d = r.D[0, :, to]; assert np.isfinite(np.delete(d, [f, to])).sum() == 0; assert np.isfinite(r.D[0, f]).sum() > 20, (a, f)
    print(some); assert ("maze", 2, 2) in some
