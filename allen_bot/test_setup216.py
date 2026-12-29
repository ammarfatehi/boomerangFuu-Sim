"""D216, random circumstances: the maps, the start and the second enemy of a bot; that a start is the situation it says; that an enemy is met in its own circumstances; and who joins for them."""
import json
import os
from collections import Counter

import numpy as np
import pytest

from allen_bot import leagueloop as ll, randpay as rp
from allen_bot.snapshot import bare, where_of
from allen_bot.test_midstart import _env
from allen_bot.test_wildstart import _kw
from allen_bot.wildstart import LATE, STARTS, true_now

SWEEP = range(rp.NEW_FROM, rp.NEW_FROM + rp.SWEEP)


@pytest.fixture(autouse=True)
def _maps(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")


def test_a_sweep_has_every_map_every_start_and_both_halves():
    C = [rp.setup(s, ["mickbot", "juker"]) for s in SWEEP]; n = {k: Counter(c[k] for c in C) for k in ("maps", "start", "other")}
    assert set(n["maps"]) == {"", *rp.MAPS} and 8 <= n["maps"][""] <= 12 and min(n["maps"].values()) >= 1 and all(c["maps"] in rp.WATER for c in C if c["start"].endswith("edge")) and n["start"] == {"": 8, **{s: 2 for s in STARTS}} and n["other"][""] == 20
    assert C == [rp.setup(s, ["juker", "mickbot"]) for s in SWEEP] and C != [rp.setup(s + 30, ["mickbot", "juker"]) for s in SWEEP]
    assert Counter(rp.temper(s) for s in SWEEP) == {"near": 15, "like Allen": 5, "grid": 10}


def test_pay_near_a_winner_and_new_pay():
    P = {"RW_26": rp.draw_grid(26), "RW_29": rp.draw_grid(29)}; cut = lambda p: {k: v for k, v in p.items() if k not in ("cap", "fade", "grid")}; froms = Counter(); terms = set()
    for s in SWEEP:
        base, pay, who = rp.draw_new(s, P); assert (base, pay, who) == rp.draw_new(s, P) and pay["cap"] == round(rp.CAP * base["kill"], 3) and base["kill"] > 0 >= base["death"]; froms[who] += 1; terms |= set(cut(pay))
        if who:
            old = cut(P[who][1]); same = set(old) & set(cut(pay)); assert len(same) == len(old) - 2 and len(cut(pay)) == len(old) and all(np.sign(pay[k]) == np.sign(old[k]) for k in same)
        elif rp.temper(s) == "grid":
            assert sorted(k.count("@") for k in cut(pay)) == [0, 0, 1, 1, 2, 2]
    assert froms[""] == 15 and abs(froms["RW_26"] - froms["RW_29"]) <= 1 and len(terms) > 50
    assert rp.draw_new(56, {})[2] == ""  # nobody beat us yet: all new


def test_parents_from_every_sweep(tmp_path, monkeypatch):
    from allen_bot.situations import valid
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(ll, "HOME", tmp_path / "league"); assert rp.winners() == {}
    ll.save({"mains": [], "members": [{"name": n, "net": f"/{n}.pt"} for n in ("RW_3", "RW_7", "RW_26", "PA")]}); W = rp.winners(); assert set(W) == {"RW_3", "RW_7", "RW_26"} and W["RW_26"] == rp.draw_grid(26)
    assert all(valid(k) for _, p in W.values() for k in p if k not in ("cap", "fade", "grid")) and sorted(W["RW_7"][1].values()) == sorted(rp.draw(7)[1].values()) and any(k.startswith("time@") for k in {**W["RW_3"][1], **W["RW_7"][1]})
    assert {rp.draw_new(s, W)[2] for s in SWEEP} == {"", "RW_3", "RW_7", "RW_26"}


def test_the_shell_part(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(ll, "HOME", tmp_path / "league"); get = lambda s: dict(x.split("=", 1) for x in rp.shell(s, "/m.pt").split("\n"))
    old = get(26); assert old["O"].strip("'") == rp.options(26) and old["MAPS"] == ",".join(rp.MAPS) and old["ENEMY"] == "past:/m.pt" and old["WHEN"] == "''" and old["WEIGHTS"] == "1" and not (tmp_path / "out").exists()
    for s in SWEEP:
        v, d = get(s), json.loads((tmp_path / f"out/rw/RW_{s}.json").read_text()); c = d["setup"]; assert v == get(s) and v["WHEN"].strip("'") == c["start"] and (v["MAPS"] == c["maps"] or not c["maps"])
        assert (v["share"] == "1.0") == bool(c["start"]) and ("0.75 0.25" in v["WEIGHTS"]) == bool(c["other"]) and v["ENEMY"].strip("'").split()[0] == "past:/m.pt"
        assert ll.where(f"RW_{s}") == (f"@{c['maps'] or 'all'}@{c['start'] or 'any'}" if c["maps"] or c["start"] else "")


def test_names_with_circumstances():
    assert where_of("past:/a.pt@maze,rooms@near") == (("maze", "rooms"), "near") and where_of("past:/a.pt@all@any") == ((), "") and where_of("past:/a.pt") == ((), "") and bare("past:/a.pt@maze@near") == "/a.pt"


@pytest.mark.parametrize("start", STARTS)
def test_a_round_begins_in_its_situation(start, monkeypatch):
    if start.endswith("edge"): monkeypatch.setenv("ALLEN_ARENAS", ",".join(rp.WATER))
    """It is there in one of the last few decisions before the handover, unless the game did not get there in time; true_now itself against the positions of the simulator."""
    n = 48; env = _env("aimbot:1.0", n, wild_starts=1.0, wild_when=start, **_kw()); stand = np.zeros((n, 4), np.int64); stand[:, 0] = 16; last = np.full(n, 99); hit = miss = early = 0
    for _ in range(330):
        was = env.wild.left.copy(); env.step(stand); now, wh = env.wild.left, env.arena_wh[env.get_arena_indices()]; o = env.obs
        yes = true_now(start, o[:, 0], o[:, 1], wh); d = np.hypot(*((o[:, 0, :2] - o[:, 1, :2]) * wh / 2).T); up = (o[:, 0, 18] > .5)
        if start in ("near", "far"): np.testing.assert_array_equal(yes[up], ((d < 4.5) if start == "near" else (d > 8))[up])
        last = np.where(yes, 0, last + 1); over = (was == 1) & ~env.ended; early += int((env.ended & (was > 0)).sum())
        hit += int((over & (last <= LATE + 1)).sum()); miss += int((over & (last > LATE + 1)).sum()); last[env.ended] = 99
    print(f"{start}: {hit} rounds begin in it, {miss} without it, {early} over before"); assert hit >= 20 and hit > miss
    env.pop_infos()


def test_an_enemy_is_met_on_its_maps_and_in_its_start():
    from allen_bot.snapshot import SnapshotPool, pool_member
    n = 48; env = _env("aimbot:1.0", n, **_kw()); pool = SnapshotPool(None, "cpu", seed=3)
    for x in ("aimbot:1.0", "mickbot@maze@my_empty"): pool.add_net(pool_member(x, obs_dim=env.obs_dim, device="cpu"))
    pool.fixed_weights = [.5, .5]; env.pool = pool
    for e in range(n): env._draw_opponents(e)
    stand = np.zeros((n, 4), np.int64); stand[:, 0] = 16; seen = Counter(); at = []; infos = []
    for _ in range(900):
        was = env.wild.left.copy(); r = env.step(stand); assert not r[4][was > 0].any()
        seen.update(zip((env.arena_names[i] for i in env.get_arena_indices()), env.script_idx[:, 1].tolist())); on = env.script_idx[:, 1] == 1
        assert ((env.setup == "my_empty") == on).all() and not (env.wild.left[~on] > 0).any(); at += list(env.obs[(was == 1) & ~env.ended & on, 1, 6] < .5); infos += env.pop_infos()
    assert {m for m, k in seen if k == 1} == {"maze"} and len({m for m, k in seen if k == 0}) >= 6 and len(at) > 10 and np.mean(at) > .5  # it is the enemy that has no disc
    k = Counter((x["opp"], x["mid"]) for x in infos); assert k[1, ""] >= 3 and k[0, ""] > 5 and not k[1, "wild"] and not any(o == 0 and m for o, m in k)


def test_the_enemys_own_start_in_maze(monkeypatch):
    from allen_bot.snapshot import SnapshotPool, pool_member
    monkeypatch.setenv("ALLEN_ARENAS", "maze"); n = 48; env = _env("mickbot", n, **_kw()); env.pool = SnapshotPool(None, "cpu", seed=3); env.pool.add_net(pool_member("mickbot@maze@my_empty", obs_dim=env.obs_dim, device="cpu")); at = []
    for e in range(n): env._draw_opponents(e)
    stand = np.zeros((n, 4), np.int64); stand[:, 0] = 16
    for _ in range(300): was = env.wild.left.copy(); env.step(stand); at += list(env.obs[(was == 1) & ~env.ended, 1, 6] < .5)
    assert len(at) > 30 and np.mean(at) > .8


def test_a_gift_is_no_reason_to_play_it_more():
    from allen_bot.snapshot import ScriptOpp, SnapshotPool, pool_member
    pool = SnapshotPool(None, "cpu", seed=0); [pool.add_net(pool_member(x)) for x in ("mickbot", "mickbot@all@his_stun@17", "mickbot@maze@my_stun@-17")]; pool.enable_live([.4, .4, .4])
    assert np.allclose(pool.live_weights(), [.36, .43 ** 2, .77 ** 2]) and pool.nets[1].where == ((), "his_stun")


def test_joins_for_its_own_circumstances(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ll, "HOME", tmp_path / "league"); monkeypatch.chdir(tmp_path); (tmp_path / "a.pt").write_text("a"); (tmp_path / "out/rw").mkdir(parents=True)
    ll.save({"mains": [{"name": "main0", "net": "/m.pt", "round": 0}], "members": []}); put = lambda n, m, s: (tmp_path / f"out/rw/{n}.json").write_text(json.dumps({"setup": {"maps": m, "start": s, "other": ""}}))
    put("RW_56", "maze", ""); put("RW_57", "", "his_stun"); put("RW_58", "maze", "my_empty"); put("RW_59", "", ""); put("RW_60", "all", "his_stun"); nets = {}
    for n in ("RW_56", "RW_57", "RW_58", "RW_59", "RW_60"): (tmp_path / f"{n}.pt").write_text(n); nets[n] = str(tmp_path / f"{n}.pt")
    ours = {"RW_56.pt@maze@any": 30.0, "RW_57.pt@all@his_stun": 30.0, "RW_60.pt@all@his_stun": 15.0, "RW_58.pt@maze@my_empty": 30.0, "m.pt@all@his_stun": 32.0, "m.pt@maze@my_empty": 70.0}; ov = {"RW_56": 45.0, "RW_57": 45.0, "RW_58": 75.0, "RW_59": 50.0, "RW_60": 45.0}

    def fake(procs, pairs):
        out = {}
        for n, _, o in pairs: out[n, o] = (ov[n], 144) if n in ov else (ours[o.split("/")[-1]], 144); ll.DRAWS[n, o] = 5.0
        return out
    monkeypatch.setattr(ll, "matches", fake); assert ll.join(1, 1, nets) == 3; M = {m["name"]: m for m in ll.load()["members"]}
    assert set(M) == {"RW_56", "RW_58", "RW_60"} and M["RW_60"]["where"] == "@all@his_stun@13.0" and M["RW_56"]["where"] == "@maze@any" and M["RW_56"]["win"] == 65.0  # RW_57 wins 65% after our net was stunned, but so does our own net from there (63%)
    assert M["RW_58"]["where"] == "" and ll.spec(M["RW_56"]).endswith("RW_56.pt@maze@any") and ll.pool(ll.load())[0][-3:-1] == [ll.spec(M["RW_56"]), ll.spec(M["RW_58"])]


def test_earlystop_looks_at_our_net_only():
    from allen_bot.earlystop import decide
    r = lambda t, w, **k: {"step": int(t * 1e6), "train/win": w, "train/episodes_window": 400, **k}
    assert "BAD" in decide([r(.1, .5), r(.7, .3)], "normal") and decide([r(.1, .6, **{"opp/first": [.5, 400]}), r(.7, .3, **{"opp/first": [.5, 400]})], "normal") is None
    L = [r(t, .7) for t in (.5, 1.5, 2.5)]; assert "GOOD" in decide(L, "long") and decide(L, "long", 2.0) is None
