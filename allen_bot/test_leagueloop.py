"""D213: who joins, who is played how much, who takes over; and that a member is never lost."""
import json

import pytest

from allen_bot import leagueloop as ll


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ll, "HOME", tmp_path / "league"); (tmp_path / "a.pt").write_text("net a"); (tmp_path / "b.pt").write_text("net b")
    ll.save({"mains": [{"name": "main0", "net": ll.keep_copy("main0", str(tmp_path / "a.pt")), "round": 0}], "members": []}); return tmp_path


def test_who_joins():
    assert ll.joins(60.0, 100) and not ll.joins(59.9, 5000) and not ll.joins(90.0, 99)


def test_join_keeps_everybody_and_copies(home, monkeypatch):
    res = {"RW_1": (71.0, 300), "RW_2": (40.0, 300), "RW_3": (100.0, 20)}; asked = []
    monkeypatch.setattr(ll, "matches", lambda procs, pairs: (asked.append(pairs), {(n, o): res[n] for n, _, o in pairs})[1])
    assert ll.join(1, 1, {n: str(home / "b.pt") for n in res}) == 1
    (home / "b.pt").unlink(); L = ll.load(); assert [m["name"] for m in L["members"]] == ["RW_1"] and open(L["members"][0]["net"]).read() == "net b"
    assert all(o == "past:" + L["mains"][0]["net"] for p in asked for _, _, o in p)
    assert ll.join(1, 2, {"RW_1": "gone.pt"}) == 0 and len(ll.load()["members"]) == 1  # not measured twice, not lost


def test_pool_has_everybody_and_plays_the_hard_ones_most(home):
    L = ll.load(); L["members"] = [{"name": "x", "net": "/x.pt", "win": 80.0}, {"name": "y", "net": "/y.pt", "win": 62.0}]; n, w = ll.pool(L)
    assert len(n) == len(w) == len(ll.PRACTICE) + 3 and n[-2:] == ["past:/x.pt", "past:/y.pt"] and w[-2] == .64 and w[-2] > w[-1] > w[len(ll.PRACTICE)] > w[0] >= ll.FLOOR
    assert not any("ammar" in x or "chiraag" in x or "ian" in x.split("/")[-1] for x in n)


@pytest.mark.parametrize("new,main,members", [(70, "main1", 1), (30, "main0", 0)])
def test_check_takes_over_only_when_better_in_the_league(home, monkeypatch, capsys, new, main, members):
    L = ll.load(); L["members"] = [{"name": "x", "net": "/x.pt", "win": 60.0}]; ll.save(L); monkeypatch.setenv("OUTSIDE", "PA=/pa.pt")
    monkeypatch.setattr(ll, "matches", lambda procs, pairs: {(n, o): ((new if n == "main1" else 40) if "pa.pt" not in o else 0, 100) for n, _, o in pairs})
    ll.check(1, 1, str(home / "b.pt")); out = capsys.readouterr().out
    assert ll.load()["mains"][-1]["name"] == main and f"beats {members} of 1" in out and "outside" in out and len(ll.load()["members"]) == 1


@pytest.mark.parametrize("practice,main", [(90, "main1"), (88, "main1"), (80, "main0")])
def test_who_forgot_the_practice_bots_is_no_new_main(home, monkeypatch, practice, main):
    """D218: 30 points more against every member do not make up for it, and the bar is the best main so far, not only the last one: it must not sink 3 points a round"""
    L = ll.load(); L["members"] = [{"name": f"x{i}", "net": f"/x{i}.pt", "win": 60.0} for i in range(9)]; L["mains"].insert(0, {"name": "mainA", "net": "/A.pt", "round": 0, "practice": 90.0}); ll.save(L)
    monkeypatch.setattr(ll, "matches", lambda procs, pairs: {(n, o): ((practice if n == "main1" else 84.0) if o in ll.PRACTICE else 80.0 if n == "main1" else 50.0, 100) for n, _, o in pairs})
    ll.check(1, 1, str(home / "b.pt")); assert ll.load()["mains"][-1]["name"] == main


def test_the_practice_bots_keep_their_share(home, capsys, monkeypatch):
    import runpy, sys
    monkeypatch.setenv("LEAGUE", str(ll.HOME)); monkeypatch.setattr(sys, "argv", ["leagueloop", "pool"]); runpy.run_module("allen_bot.leagueloop", run_name="__main__")
    assert capsys.readouterr().out.strip().endswith(f"--pool-keep {len(ll.PRACTICE)} 0.8 --pool-keep-as 2 2 0.5 0.5 0.5 2 2") and len(ll.RECIPE) == len(ll.PRACTICE)


def test_the_league_ends_a_round_as_the_tournament_does(monkeypatch):
    """D220: 1.45 s go on after a death, also in sudden death, where the winner is often dead by then: a draw, no win"""
    from allen_bot import env, preflight
    asked = {}
    monkeypatch.setattr(env, "AllenVecEnv", lambda **k: asked.update(k) or (_ for _ in ()).throw(StopIteration))
    monkeypatch.setattr("torch.load", lambda *a, **k: {}); [monkeypatch.setattr(f"allen_bot.policy.{f}", lambda sd: False) for f in ("ckpt_has_rec", "ckpt_has_menu", "ckpt_has_toggle", "ckpt_has_kill", "ckpt_has_dash", "ckpt_has_goals", "ckpt_has_fight", "ckpt_has_ready", "ckpt_has_true", "ckpt_memory")]
    with pytest.raises(StopIteration): ll.duel(("a", "a.pt", "juker", 1))
    assert asked["round_end_early"] is False
    with pytest.raises(StopIteration): preflight._duel("a.pt", "juker", 2)
    assert asked["round_end_early"] is True  # everything else as before
    assert asked["seat_flip"] == .5


def test_the_league_plays_both_seats(monkeypatch):
    """D236: the game moves player 1 before player 2, so a score from one seat is not the score of the tournament. Half of a duel's matches are played as player 2, and a bot scores the same whichever of the two is called the tested one."""
    from allen_bot import env, preflight
    from bfu_sim._sim_core import VecSimCore
    if not hasattr(VecSimCore, "set_spawn_alts"): pytest.skip("an older simulator")
    seen, real = [], env.AllenVecEnv
    monkeypatch.setattr(env, "AllenVecEnv", lambda **k: seen.append(real(**k)) or (_ for _ in ()).throw(StopIteration))
    monkeypatch.setattr("torch.load", lambda *a, **k: {}); [monkeypatch.setattr(f"allen_bot.policy.{f}", lambda sd: False) for f in dir(__import__("allen_bot.policy").policy) if f.startswith("ckpt_has_") and f != "ckpt_has_path"]
    monkeypatch.setattr("allen_bot.policy.ckpt_memory", lambda sd: 0)
    with pytest.raises(StopIteration): ll.duel(("a", "a.pt", "juker", 1))
    assert int(seen[0].seat_flip.sum()) == seen[0].N // 2 == 12

