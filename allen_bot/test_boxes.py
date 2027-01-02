"""boxes.py: is it still the bot it was? And the league list (league.toml)."""
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from allen_bot import boxes as B  # noqa: E402

import bfu  # noqa: E402
import bfu_league as L  # noqa: E402


def bot(weapon="map", main=70, dashes=42.0, close=100.0, wall=60.0, win=50.0, own=40):
    rest = [w for w in B.WEAPONS if w != weapon]
    return dict(weapon=weapon, share={weapon: main, **{w: (100 - main) / len(rest) for w in rest}}, dashes=dashes, close=close, wall=wall, win=win, own=own)


def test_a_net_keeps_its_style_until_it_is_clearly_across_a_line():
    p = bot()
    assert not B.lost(p, bot(main=40)) and not B.lost(p, bot(dashes=21)) and not B.lost(p, bot(wall=31))
    for other, word in ((bot("slash"), "slash"), (bot(main=34), "half"), (bot(dashes=19), "dashes"), (bot(close=30), "close"), (bot(wall=20), "wall"), (bot(own=5), "only 5")):
        assert any(word in x for x in B.lost(p, other)), word


def test_the_strongest_that_keeps_it_is_picked_and_else_the_parent_stays():
    p = bot(win=50)
    assert B.pick(p, dict(a=bot(win=60), b=bot(win=66), c=bot("slash", win=90))) == "b"
    assert B.pick(p, dict(a=bot(win=49), c=bot("slash", win=90))) is None


def test_the_box_is_counted_as_the_grid_was():
    k = [("map", 1.0, .9)] * 6 + [("map", 6.0, .1)] * 4 + [("slash", 1.0, 0.0)] * 3
    r = B.summed([dict(net="x", rounds=20, won=11, drawn=2, ticks=3600 * 2, dashes=60, kills=k)])
    assert (r["box"], r["win"], r["dashes"], r["close"], r["own"]) == ("map many close wall", 60.0, 30.0, 60.0, 10)


def test_called_back_and_come_back_are_two_styles():
    """Row 217: a boomerang on its way back kills for a recaller only if he called it"""
    def net(called, back, other=30):
        k = [("recall", 1.0, 0.0, True)] * called + [("recall", 7.0, 0.0, False)] * back + [("direct", 7.0, 0.0, False)] * other
        return B.summed([dict(net="x", rounds=99, won=50, drawn=0, ticks=3600 * 2, dashes=60, kills=k)])
    a, b = net(25, 20), net(1, 40)
    assert (a["box"], a["own"], a["close"]) == ("recall many close open", 25, 100.0) and (b["box"], b["own"], b["close"]) == ("return many far open", 40, 0.0)
    assert a["share"]["recall"] == 60.0 and a["kinds"]["recall"]["share"] == 33.3 and a["kinds"]["return"]["n"] == 20
    assert not B.lost(a, a) and not B.lost(b, b) and any("calls its boomerang back in 1%" in x for x in B.lost(a, b)) and any("was 1%" in x for x in B.lost(b, a))
    assert net(0, 20)["weapon"] == "direct" and any("no longer by return" in x for x in B.lost(b, net(0, 20)))


def test_the_list_holds_everybody_once_and_no_tournament_bot(tmp_path):
    x = L.read()
    assert len(x) >= 40 and {"PC_s55", "ALW_1", "EM_1"} <= {n for n, v in x.items() if v["kind"] == "flagship"}
    assert not {"PA", "PK"} & set(x) and all("gen" in v for v in x.values() if v["kind"] == "meta")
    f = tmp_path / "l.toml"
    f.write_text('[meta]\nChiraag = { gen = 0, sum = "0123456789abcdef" }\n', encoding="utf-8")
    with pytest.raises(ValueError, match="tournament"):
        L.read(f)


def test_a_better_bot_takes_the_place_of_its_box():
    s = '[flagship]\nF = { box = "slash many close open", sum = "0" }\n\n[meta]\nA = { gen = 0, box = "slash many close open", sum = "1" }\nAB = { gen = 0, box = "map few far wall", sum = "2" }\nNEW = { gen = 0, box = "slash many close open", sum = "3" }\n\n[out]\nPA = "x"\n'
    d = L.tomllib.loads(L.replaced(s, "NEW", ["A"], "slash many close open", "85 against 48"))
    assert set(d["meta"]) == {"AB", "NEW"} and d["flagship"] and d["out"] == dict(PA="x", A="85 against 48, NEW took its place")
    for who, word in (("AB", "another way"), ("F", "flagship"), ("Z", "no meta bot")):
        with pytest.raises(ValueError, match=word):
            L.replaced(s, "NEW", [who], "slash many close open", "w")
    assert L.replaced(L.LIST.read_text(encoding="utf-8"), "NEW", ["RW_44"], "slash many close open", "w") if "RW_44" in L.read() else True


def test_league_in_a_plan_is_the_practice_bots_and_the_whole_list():
    p = bfu.plan_of(dict(name="xx", where="pc", why="w", title="Some test", about="What it tests", steps=1000, pool={"league": 1}, all=dict(args="--pool-live --pool-keep 7 0.5"), arms=dict(A=dict(seeds=[1])), score=False))["runs"]["A_1"]
    assert list(p["pool"])[:len(bfu.PRACTICE)] == list(bfu.PRACTICE) and set(L.pool()) < set(p["pool"]) and len(p["pool"]) == len(bfu.PRACTICE) + len(L.read())
    T = bfu._there()
    assert T.surroundings(p)["POOLW"] == "--pool-live" and T.surroundings({**p, "args": []})["POOLW"].startswith("--pool-weights 2 2")


def test_a_real_match_is_counted(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", B.MAPS)
    import torch
    from allen_bot.features import TOTAL_FEAT_DIM_PATH
    from allen_bot.policy import AllenPolicy
    from allen_bot.recall import REC_W
    from allen_bot.standard import taught
    if not list((Path(os.environ.get("ALLEN_CACHE") or Path.home() / ".cache/allen_bot")).glob("wall_*.npy")):
        pytest.skip("no table of walls on this machine (walltab.py)")
    torch.manual_seed(1)
    f = tmp_path / "n.pt"
    torch.save(taught(AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, menu=True, rel=True, true=True, lstm=8, hidden=32).state_dict()), f)
    other, same = tmp_path / "other.pt", tmp_path / "same.pt"; d = torch.load(f, weights_only=True); torch.save(d, same); d["zz"] = torch.ones(1); torch.save(d, other)
    assert B.inside(str(f)) == B.inside(str(same)) != B.inside(str(other)) and B.inside("nothing.pt") == "nothing.pt"  # Speed 27: the last save and final.pt are measured once
    a, b = B.play((str(f), [f"past:{f}", "mickbot"], 60, 3, 4)); assert (a["foe"], b["foe"]) == (f"past:{f}", "mickbot") and max(a["ticks"], b["ticks"]) <= 60 * 2 * 4 and min(a["ticks"], b["ticks"]) > 0
    q, = B.play((str(f), [f"past:{f}"], 500, 3, 16))
    assert q["rounds"] > 5 and q["ticks"] > 5000 and q["dashes"] > 20 and q["won"] + q["drawn"] <= q["rounds"]
    assert q["game_kills"] >= 2 and len(q["kills"]) == q["game_kills"]  # each kill in one box, none in two
    assert all(w in B.WEAPONS and d >= 0 and 0 <= s <= 1 and b in (True, False) for w, d, s, b in q["kills"])

def test_a_style_is_lost_only_when_it_had_it():
    def bot(dashes=40, **share):
        return dict(dashes=dashes, kinds={w: dict(n=share.get(w, 0) * 3, share=share.get(w, 0), close=10, wall=10) for w in B.KINDS})
    old = bot(bounce=30, direct=60, slash=10)
    say = lambda r, style="bounce many far open": B.strays(style, old, r)
    assert not say(old) and not say(bot(bounce=70, direct=20, slash=10))  # more of it is no loss, though the first weapon is another one now
    assert "half" in say(bot(bounce=12, direct=80))[0] and "only" in say(bot(bounce=2, direct=90))[0]
    assert say(bot(dashes=15, bounce=30, direct=60)) == ["dashes 40 -> 15"] and not say(bot(dashes=22, bounce=30, direct=60))  # over the line, but inside the luck
    assert not say(bot(bounce=30, direct=60), "bounce few far open") and say(bot(slash=70, direct=30), "direct many far open") == ["kills mostly by slash, no longer by direct (60% -> 30%)"]
    far = bot(bounce=30, direct=60); far["kinds"]["bounce"]["close"] = 90
    assert say(far) == ["close 10 -> 90"]
