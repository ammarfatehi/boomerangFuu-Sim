"""The page with all jobs: right, and still there when a machine sleeps, a look breaks or the PC was off"""
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bfu  # noqa: E402
import bfu_board as B  # noqa: E402
import bfu_jobs as A  # noqa: E402
import bfu_league  # noqa: E402
import bfu_meta as M  # noqa: E402
import bfu_play  # noqa: E402
import bfu_there  # noqa: E402
import trainq  # noqa: E402

NOW = 1_800_000_000.0


@pytest.fixture(autouse=True)
def own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("BFU_RUNS", str(tmp_path))
    monkeypatch.setattr(bfu_there, "RUNS", tmp_path)
    monkeypatch.setattr(bfu_there, "SRC", tmp_path / "src")
    monkeypatch.setattr(bfu_there, "SPEED", 5000)


def live(name, plan, state="trains", step=0, total=6_000_000, sps=5000, **k):
    return dict(name=name, folder=f"bfu-{plan}", state=state, step=step, total=total, sps=sps if state == "trains" and not k.get("halted") else 0, why="", since=NOW - 60, **k)


def plan(name, runs, state="runs", alive=True, say="", at=NOW - 50, **k):
    return {**dict(name=name, why="D1 notes", state=state, say=say, alive=alive, at=at, scores=None, steps=6_000_000, stop_at=None, arms=sorted({r[0] for r in runs}), runs={n: dict(arm=n[0], state=s) for n, s in runs.items()}), **k}


def rep(plans=(), runs=(), **k):
    """a machine's report, with the real forecast"""
    r = dict(plans=list(plans), runs=list(runs), ended=[], look=[], use={**dict(cpu=93, gpu=48, memory=[9.4, 11.7]), **k})
    bfu_there.forecast(trainq, r, NOW)
    return r


def state(J, W=None, **machines):
    return dict(at=NOW, machines={**dict(pc=rep(), laptop=rep()), **machines}, jobs=A.finished(J, W or {}))


def test_where_a_job_stands():
    r = rep([plan("a", {"A_1": "done", "B_1": "in line"}), plan("w", {"A_1": "in line"}), plan("d", {"A_1": "done"}, "done", False), plan("t", {"A_1": "planned"}, "trial"), plan("x", {"A_1": "planned"}, "failed", False, "the trial failed"),
             plan("h", {"A_1": "planned"}, "failed", False, "stopped by hand"), plan("g", {"A_1": "in line"}, "runs", False), plan("n", {}, "checked", False)],
            [live("B_1", "a", step=3_000_000), live("A_1", "w", "waits", asked=NOW)])
    J = A.jobs({"pc": r}, {}, {}, NOW)
    assert {k: j["state"] for k, j in J.items()} == dict(a="running", w="waiting", d="done", t="running", x="problem", h="hidden", g="problem", n="hidden")
    assert "without a word" in J["g"]["ends"] and set(A.finished(J, {})) == {"a", "w", "d", "t", "x", "g"}


def test_ends_and_speeds():
    """the end of a job is the end of its last run, plus its exam; its speed is that of its runs together; the two machines have nothing to do with each other"""
    r = rep([plan("a", {"A_1": "in line", "A_2": "in line"}), plan("b", {"A_1": "in line"}, score=dict(vs="x,y", rounds=3000))],
            [live("A_1", "a", step=3_000_000), live("A_2", "a", step=0, sps=0), live("A_1", "b", "waits", asked=NOW - 5)])
    lap = rep([plan("c", {"A_1": "in line", "A_2": "in line"})], [live("A_1", "c", step=5_000_000, sps=6000), live("A_2", "c", step=5_000_000, sps=5500)], cpu=100, trainings=60)
    J = A.jobs({"pc": r, "laptop": lap}, {}, {}, NOW)
    assert J["b"]["eta"] - NOW == pytest.approx(690 + 1200 + 90 + 600) and J["a"]["eta"] == max(x["ends"] for x in r["plans"][0]["now"].values()) and J["c"]["speed"] == lap["speed"] == 11_500
    t = B.page(state(J, pc=r, laptop=lap))
    assert t.count(f"data-eta={J['b']['eta']:.0f}") == 3  # its card, the desktop's end and the end of everything
    assert t.count(f"data-eta={J['c']['eta']:.0f}") == 2 and t.count("11,500 steps/s") == 2 and "5,500/s" in t and "40% is not from training" in t and "9 of 12 GB" in t


def test_an_empty_line_and_a_halted_training():
    assert "Nothing to wait for" in B.page(state({}))
    r = rep([plan("a", {"A_1": "in line"})], [live("A_1", "a", step=1, halted=True)])
    J = A.jobs({"pc": r}, {}, {}, NOW)
    assert J["a"]["note"] == "paused" and J["a"]["eta"] is None and r["speed"] == 0 and "no time yet" in B.page(state(J, pc=r))
    assert "CPU" not in B.page(state({}, pc=rep(cpu=None, gpu=None, memory=None), laptop="asleep"))


def test_every_meta_bot_is_a_job_of_its_own():
    W = dict(g=dict(title="Grid", about="Fills a box?", metas=True, arms=dict(A=dict(title="Meta bot: slash"), B=dict(title="Meta bot: throw"))))
    J = A.finished(A.jobs({"pc": rep([plan("g", {"A_1": "done", "B_1": "in line"})], [live("B_1", "g", step=10)])}, W, {}, NOW), W)
    assert {k: (j["title"], j["state"]) for k, j in J.items()} == {"g/A": ("Meta bot: slash", "done"), "g/B": ("Meta bot: throw", "running")} and J["g/A"]["about"] == "Fills a box?"


def test_a_result_for_the_whole_plan_reaches_its_bots():
    """45 bots stood there as "not judged yet" after their plans had been judged (Allen, 2027-01-01)"""
    W = {"g": dict(metas=True, title="Gen", about="Some bots", verdict="good", answer="Two of three go in", arms={}), "g/B": dict(verdict="bad", answer="Lost its style")}
    J = A.finished(A.jobs({"pc": rep([plan("g", {"A_1": "done", "B_1": "done", "C_1": "in line"})])}, W, {}, NOW), W)
    assert (J["g/A"]["verdict"], J["g/A"]["answer"]) == ("info", "Judged together with its group: Two of three go in")
    assert (J["g/B"]["verdict"], J["g/B"]["answer"]) == ("bad", "Lost its style") and not J["g/C"]["verdict"]


def test_trained_is_not_done():
    """a bot whose group still trains has no result yet: it stands apart and says why. With its answer it moves to the done ones"""
    W = dict(g=dict(title="Grid", about="Fills a box?", metas=True))
    p = plan("g", {"A_1": "done", "B_1": "in line", "C_1": "in line"})
    J = A.jobs({"pc": rep([p], [live("B_1", "g", step=10), live("C_1", "g", "waits", asked=NOW)])}, W, {}, NOW)
    assert J["g/A"]["rest"]["left"] == 2 and J["g/A"]["rest"]["eta"] and not J["g/B"]["rest"]
    t = B.page(state(J, W)); a, _, z = t.partition("<h2>Done (0)")
    assert "result still to come (1)" in a and "2 still have to finish" in a and "g/A" not in z and z
    t = B.page(state(J, {**W, "g/A": dict(verdict="good", answer="It throws a lot", told=NOW)}))
    assert "Done (1)" in t and "still to come" not in t
    J = A.jobs({"pc": rep([plan("g", {"A_1": "done"}, "done", False)])}, W, J, NOW)
    assert not J["g/A"]["rest"] and "still has to judge it" in B.page(state(J, W))


def test_a_machine_that_sleeps_keeps_its_jobs_and_finished_ones_stay_for_good():
    r = {"laptop": rep([plan("a", {"A_1": "in line"}), plan("d", {"A_1": "done"}, "done", False, at=NOW - 7000)], [live("A_1", "a", step=9)]), "pc": rep()}
    J = A.jobs(r, {}, {}, NOW)
    K = A.jobs({"laptop": "asleep", "pc": rep()}, {}, J, NOW + 600)
    assert K["a"]["state"] == "running" and K["a"]["unseen"] == NOW + 600 and K["d"]["state"] == "done"
    t = B.page(state(K, laptop="asleep"))
    assert "No answer right now" in t and "last seen" in t
    assert "a Claude session has to fix that" in B.page(state(K, laptop="laptop: Traceback ... TypeError"))
    assert "unseen" not in A.jobs(r, {}, K, NOW + 900)["a"]
    L = A.jobs({"laptop": rep(), "pc": rep()}, {}, K, NOW + 9e6)
    assert set(L) == {"d"} and L["d"]["at"] == NOW - 7000


def test_an_answer(capsys):
    A.save(A.home() / "state.json", dict(raw=A.jobs({"pc": rep([plan("x", {"A_1": "planned"}, "failed", False, "broke")])}, {}, {}, NOW)))
    a = lambda *x: bfu.main(["result", *x])
    assert a("nope", "good", "it won a lot more") == 1 and "no job nope" in capsys.readouterr().err
    assert a("x", "good", "won") == 1 and a("x", "good", "it won a lot more", "--score", "out/e.json") == 1
    assert a("x", "bad", "The bot got <b>worse</b> & slower.") == 0 and a("old test", "unclear", "we could not see any difference", "--title", "An old test", "--about", "Was it better?") == 0
    S = state(A.load(A.home() / "state.json")["raw"], A.load(A.home() / "words.json"))
    J, t = S["jobs"], B.page(S)
    assert J["x"]["state"] == J["old test"]["state"] == "done" and "&lt;b&gt;worse&lt;/b&gt; &amp; slower" in t and "Didn&#x27;t work" in t.replace("Didn't", "Didn&#x27;t") and "An old test" in t
    assert "Nobody has written down" not in t


def test_the_scores_are_a_table():
    S = {f"{n} vs {o}": dict(win=w) for n, w in (("NEW_1", .6), ("NEW_2", .8), ("OLD_1", .5)) for o in ("Self-play A", "/x/runs/xs/ns_s2/final.pt")}
    t = re.sub(r"<[^>]+>", " ", B.table(S, ["OLD", "NEW"], dict(NEW=dict(title="the new way"))))
    assert re.search(r"average\s+Ian\s+ns_s2\s+OLD\s+50%\s+50%\s+50%\s+the new way\s+70%\s+70%\s+70%", t), t


class Fake:
    """bfu with two machines made of paper"""
    Bad, __file__ = bfu.Bad, bfu.__file__

    def __init__(self, r):
        self.r, self.sent, self.asked = r, [], 0

    def ask_all(self, *a):
        self.asked += 1
        if isinstance(self.r, Exception):
            raise self.r
        return self.r

    def there(self, m, what, f):
        return {"A_1 vs Ian": dict(win=.7)}

    def on(self, m, script, data=None, t=0):
        self.sent.append((m, script, data))


def test_a_look_writes_the_page_here_and_on_the_laptop(monkeypatch):
    up = []
    monkeypatch.setattr(bfu_play, "server", lambda m, b, say: up.append(m))  # a click on a bot needs the game's server
    p = {**plan("a", {"A_1": "done"}, "done", False), "scores": "~/e.json"}
    f = Fake({"pc": rep([p]), "laptop": rep()})
    t = Path(B.tick(f)).read_text(encoding="utf-8")
    assert f.sent[0][0] == "laptop" and f.sent[0][2].decode() == t and "70%" in t
    S = A.load(A.home() / "state.json")
    assert set(S) == {"at", "machines", "raw"} and S["machines"]["pc"]["speed"] == 0
    f = Fake({"pc": rep(), "laptop": "asleep"})
    assert "70%" in Path(B.tick(f)).read_text(encoding="utf-8") and not f.sent and up == ["laptop"]


def test_the_process_lives_through_a_broken_look_and_leaves_when_another_took_over(monkeypatch):
    f, n = Fake(ValueError("odd")), []

    def sleep(s):
        n.append(B.load(B.home() / "beat.json"))
        if len(n) == 2:
            B.save(B.home() / "beat.json", dict(pid=-1, at=time.time()))
    monkeypatch.setattr(B.time, "sleep", sleep)
    assert B.loop(f) == 0 and f.asked == 2 and n[0]["wrong"] == "ValueError: odd" and n[0]["pid"] == os.getpid()


def test_it_is_started_once_and_only_when_silent(monkeypatch, tmp_path):
    n = []
    monkeypatch.delenv("BFU_RUNS")
    monkeypatch.setattr(B, "home", lambda: tmp_path / "board"); monkeypatch.setattr(A, "home", lambda: tmp_path / "board")
    monkeypatch.setattr(B.os, "name", "nt")
    monkeypatch.setattr(B, "spawn", lambda: n.append(1))
    B.save(tmp_path / "board/beat.json", dict(pid=1, at=time.time() - 30))
    assert not B.ensure() and not n
    B.save(tmp_path / "board/beat.json", dict(pid=1, at=time.time() - 900))
    assert B.ensure() and not B.ensure() and len(n) == 1  # the second call sees that one is on its way


P = dict(name="lam", where="laptop", why="w", title="Shorter credit", about="Does it learn more this way?", steps=20_000_000, test=["--gae-lambda"], pool={"practice": 1}, arms={"A": dict(seeds=[1, 2]), "B": dict(seeds=[1, 2])})


@pytest.mark.parametrize("change, say", [(dict(title=""), "title"), (dict(about=""), "about"), (dict(about="x" * 200), "160"), (dict(title="D257, lambda"), "plain words"), (dict(about="does --gae-lambda help?"), "plain words"), (dict(metas=True), "A, B")])
def test_no_plan_without_a_description(change, say):
    with pytest.raises(bfu.Bad, match=say):
        bfu.plan_of({**P, **change})


def test_the_words_of_a_plan_reach_the_page():
    A.planned(bfu.plan_of(json.loads(json.dumps({**P, "stop_at": 6_000_000}))))
    w = B.load(B.home() / "words.json")["lam"]
    assert (w["title"], w["about"], w["size"]) == (P["title"], P["about"], 6_000_000)


def test_the_finished_jobs_of_the_first_version_are_kept():
    A.save(A.home() / "jobs.json", dict(jobs=A.jobs({"pc": rep([plan("d", {"A_1": "done"}, "done", False)])}, {}, {}, NOW)))
    assert A.look(Fake({"pc": rep(), "laptop": rep()}))["jobs"]["d"]["state"] == "done"


def test_one_lost_connection_is_no_sleeping_laptop(monkeypatch):
    f, n = Fake({"pc": rep(), "laptop": "no answer"}), []
    monkeypatch.setattr(A.time, "sleep", lambda s: n.append(s) or setattr(f, "r", {"pc": "no answer", "laptop": rep()}))
    S = A.look(f)
    assert f.asked == 2 and n[0] == 3 and all(isinstance(r, dict) for r in S["machines"].values())


def test_status_and_page_say_the_same(monkeypatch, capsys):
    r = rep([plan("a", {"A_1": "in line"})], [live("A_1", "a", step=3_000_000)])
    r.update(mac=False, battery=None, free_gb=2.0, disk_gb=100, jobs=[])
    monkeypatch.setattr(bfu, "ask_all", lambda *a: {"pc": r, "laptop": "asleep"})
    monkeypatch.setattr(B, "ensure", lambda: False)
    assert bfu.main(["status"]) == 0
    s = capsys.readouterr().out
    assert "Speed 5,000 steps/s" in s and "3.00 of 6M, 5,000/s, done " in s and "GPU 48%" in s and s.count(bfu.clock(r["ends"])) == 3  # the machine, the run, the plan


def test_a_full_windows_drive_says_so(monkeypatch, tmp_path):
    """2027-01-02: `bfu status` said 709 GB, the room inside Linux, while drive D:, on which its disk lies, was full"""
    def drive(x):
        (tmp_path / x / "WSL/Ubuntu").mkdir(parents=True); (tmp_path / x / "WSL/Ubuntu/ext4.vhdx").touch(); return tmp_path / x / "WSL/Ubuntu/ext4.vhdx"
    (tmp_path / "c").mkdir(); (tmp_path / "e").mkdir(); file = drive("d"); free = {Path.home(): 709e9, tmp_path / "c": 143e9, tmp_path / "d": 3e7, tmp_path / "e": 353e9}
    monkeypatch.setattr(trainq.sys, "platform", "linux"); monkeypatch.setattr(trainq, "DRIVES", tmp_path); monkeypatch.setattr(trainq.shutil, "disk_usage", lambda p: SimpleNamespace(free=free[Path(p)]))
    gb, at = trainq.disk(); assert gb == 0 and "drive D:" in at
    full = {**dict(mac=False, empty=False, battery=None, free_gb=9.0), **rep()}; say = lambda **k: [x for x in bfu_there.trouble({**full, **k}) if "GB left" in x]
    assert say(disk_gb=gb, disk_at=at) == ["only 0 GB left on drive D:, which holds the disk of Linux: at 0 everything there dies"] and say(disk_gb=12) and not say(disk_gb=132, disk_at=at)
    free[tmp_path / "d"] = 132e9; assert trainq.disk()[0] == 132
    file.unlink(); drive("e"); assert trainq.disk()[0] == 353 and "drive E:" in trainq.disk()[1]  # somebody moved it
    (tmp_path / "e/WSL/Ubuntu/ext4.vhdx").unlink(); assert trainq.disk()[0] == 143 and "drive C:" in trainq.disk()[1]  # where Windows puts it
    monkeypatch.setattr(trainq, "DRIVES", tmp_path / "none"); assert trainq.disk() == (709, "")


def test_a_laptop_that_is_too_hot_says_so(monkeypatch):
    """both forms are what macOS prints, 2027-01-01"""
    say = dict(notifyutil="com.apple.system.thermalpressurelevel 2\n", ioreg='    |   "AppleClamshellState" = Yes\n')
    monkeypatch.setattr(bfu_there, "MAC", True); monkeypatch.setattr(bfu_there, "sh", lambda cmd, *a, **k: say.get(cmd, ""))
    assert bfu_there.heat() == dict(level=2, shut=True)
    full = {**dict(mac=True, empty=False, battery=None, awake=True, free_gb=None, disk_gb=500), **rep(), "hot": bfu_there.heat()}
    assert any("too hot" in x and "level 2 of 4, its lid is closed" in x for x in bfu_there.trouble(full))
    assert "Its lid is closed: please open it" in (t := B.page(state({}, laptop=rep(hot=None) | dict(hot=full["hot"])))) and t.count("Too hot") == 1
    say["ioreg"] = '"AppleClamshellState" = No'; assert bfu_there.heat()["shut"] is False
    for quiet in ("com.apple.system.thermalpressurelevel 1\n", "com.apple.system.thermalpressurelevel 0\n", ""):
        say["notifyutil"] = quiet; assert bfu_there.heat() is None
    assert "Too hot" not in B.page(state({})) and not any("hot" in x for x in bfu_there.trouble({**full, "hot": None}))


def test_the_tab_of_meta_bots():
    """everybody of the league once, in the box he plays in, with his generation; only who is in the game can be clicked, and the name there is the one the game knows"""
    L = bfu_league.read()
    some = next(n for n, x in L.items() if x["kind"] == "meta" and x.get("box") == "return many far open")
    t = M.tab(L, {n: x["sum"] for n, x in L.items() if n != some})
    assert t.count("<a class=") == len(L) - 1 and t.count("title='Not in the game yet'") == 1 and f"league-{some.lower()}'" not in t
    for g in {x["gen"] for x in L.values() if x["kind"] == "meta"}:
        assert t.count(f"data-gen={g}>") + t.count(f"data-gen={g} ") == sum(x.get("gen") == g for x in L.values()) and f"<button data-g={g}>" in t
    assert f">{some}" in t[t.index("id='c-many-far-return'"):].split("</button>")[0] and t.count("class=cell") == 28
    assert [t.count(f"data-no='{x}'") for x in ("Not possible", "Hardly happens")] == [2, 4] and "data-no='Hardly happens'" in t[t.index("id='c-few-close-bounce'"):][:60] and "data-no" not in t[t.index("id='c-few-far-bounce'"):][:60]
    assert not M.tab(L, {n: "another net" for n in L}).count("<a class=")


def test_jobs_are_shown_without_the_list_of_bots(monkeypatch):
    monkeypatch.setattr(bfu_league, "read", lambda: (_ for _ in ()).throw(ValueError("league.toml: x is in it twice")))
    t = B.page(state({}))
    assert "x is in it twice" in t and "Running (0)" in t


def test_the_league_gets_into_the_list_of_the_game(tmp_path, monkeypatch):
    """who is there already stays, who left the league goes, the bots added by hand are not touched; who does not play is not in"""
    import hashlib
    import types
    home = tmp_path / ".bfu"
    (home / "league").mkdir(parents=True)
    monkeypatch.setattr(bfu_play.Path, "home", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "allen_bot.submission_v2", types.SimpleNamespace(export=lambda a, b: Path(b).write_bytes(b"w")))
    monkeypatch.setitem(sys.modules, "allen_bot", types.SimpleNamespace())
    tried = []

    def package(code, h, tmp, pack):
        (tmp / pack).mkdir(parents=True)
        (tmp / pack / "submission_v2.py").touch()
        return tmp / pack, ""
    monkeypatch.setattr(bfu_play, "package", package)
    monkeypatch.setattr(bfu_play, "trial", lambda e, reg: (reg.parent.mkdir(exist_ok=True), reg.touch(), tried.append(e["name"]), dict(problems=["it never moved"] if e["id"] == "league-bad" else [], slow=""))[-1])
    nets = {}
    for n in ("A_1", "Bad"):
        (home / f"league/{n}.pt").write_bytes(n.encode())
        nets[n] = dict(sum=hashlib.sha256(n.encode()).hexdigest()[:16], title="Flagship A" if n == "A_1" else None)
    (home / "bots.json").write_text(json.dumps({"bots": [dict(id="a_1", name="Allen: A_1"), dict(id="league-old", name="old", spec="x", kwargs={})]}))
    bots = lambda: [(b["id"], b["name"]) for b in json.loads((home / "bots.json").read_text())["bots"]]
    assert sorted(bfu_play.league_seats(dict(nets=nets))["lacks"]) == ["A_1", "Bad"] and len(bots()) == 2  # only asked
    x = bfu_play.league_seats(dict(nets=nets, code="c", commit="abc"))
    assert x["new"] == 1 and x["lacks"] == ["Bad"] and "never moved" in x["bad"]["Bad"]
    assert bots() == [("a_1", "Allen: A_1"), ("league-a_1", "Flagship A")]
    tried.clear()
    assert bfu_play.league_seats(dict(nets={"A_1": dict(nets["A_1"], title="A one")})) == dict(new=0, bad={}, lacks=[]) and not tried and bots()[1][1] == "A one"


def test_what_starts_later(capsys):
    """Allen saw an empty line while 15 bots waited for the 300M training"""
    from argparse import Namespace
    f = Path(__file__).parent / "plans" / "gen3pc.toml"
    with pytest.raises(bfu.Bad, match="what it waits for"):
        A.later(Namespace(plan=str(f), after="", drop=False), bfu)
    assert A.later(Namespace(plan=str(f), after="the 300M <training>", drop=False), bfu) == 0 and "gen3pc is lined up" in capsys.readouterr().out
    W = A.load(A.home() / "words.json")
    look = lambda J: dict(at=NOW, machines=dict(pc=rep(), laptop=rep()), jobs=A.finished(J, W))
    S = look({})
    t = B.page(S)
    assert S["jobs"]["gen3pc"]["state"] == "later" and "Starts later (1)" in t and "after the 300M &lt;training&gt;" in t and "7 runs of 200M steps" in t and "Straight thrower, many dashes, up close" in t
    checked = A.jobs({"pc": rep([plan("gen3pc", {}, "checked", False)])}, W, {}, NOW)
    assert A.finished(checked, W)["gen3pc"]["state"] == "later"  # looked at with --check, not started
    r = rep([plan("gen3pc", {"W_1": "in line"}, arms=["W"])], [live("W_1", "gen3pc", "waits", asked=NOW)])
    J = A.finished(A.jobs({"pc": r}, W, {}, NOW), W)
    assert set(J) == {"gen3pc/W"} and J["gen3pc/W"]["state"] == "waiting"  # started: now it is in the line
    assert A.later(Namespace(plan="gen3pc", after="", drop=True), bfu) == 0
    W = A.load(A.home() / "words.json")
    assert not A.finished({}, W) and "Starts later" not in B.page(look({}))
    with pytest.raises(bfu.Bad, match="not lined up"):
        A.later(Namespace(plan="gen3pc", after="", drop=True), bfu)
