"""The page with all jobs: right, and still there when a machine sleeps, a look breaks or the PC was off"""
import json
import os
import re
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bfu  # noqa: E402
import bfu_board as B  # noqa: E402

NOW = 1_800_000_000.0


@pytest.fixture(autouse=True)
def own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("BFU_RUNS", str(tmp_path))


def live(name, plan, state="trains", step=0, total=6_000_000, sps=5000, **k):
    return dict(name=name, folder=f"bfu-{plan}", state=state, step=step, total=total, sps=sps if state == "trains" else 0, why="", since=NOW - 60, **k)


def plan(name, runs, state="runs", alive=True, say="", at=NOW - 50, **k):
    return dict(name=name, why="D1 notes", state=state, say=say, alive=alive, at=at, scores=None, steps=6_000_000, stop_at=None, arms=sorted({r[0] for r in runs}),
                runs={n: dict(arm=n[0], state=s) for n, s in runs.items()}, now={}, **k)


def rep(plans=(), runs=()):
    return dict(plans=list(plans), runs=list(runs), ended=[], look=[])


def test_where_a_job_stands():
    r = rep([plan("a", {"A_1": "done", "B_1": "in line"}), plan("w", {"A_1": "in line"}), plan("d", {"A_1": "done"}, "done", False), plan("t", {"A_1": "planned"}, "trial"), plan("x", {"A_1": "planned"}, "failed", False, "the trial failed"),
             plan("h", {"A_1": "planned"}, "failed", False, "stopped by hand"), plan("g", {"A_1": "in line"}, "runs", False), plan("n", {}, "checked", False)],
            [live("B_1", "a", step=3_000_000), live("A_1", "w", "waits", asked=NOW)])
    J = B.jobs({"pc": r}, {}, {}, NOW)
    assert {k: j["state"] for k, j in J.items()} == dict(a="running", w="waiting", d="done", t="running", x="problem", h="hidden", g="problem", n="hidden")
    assert "without a word" in J["g"]["ends"] and set(B.finished(J, {})) == {"a", "w", "d", "t", "x", "g"}


def test_the_line_is_played_forward():
    """two at a time; a short trial goes first; the end of a job is the end of its last run, plus its exam; the two machines have nothing to do with each other"""
    a = plan("a", {"A_1": "in line", "A_2": "in line"})
    b = plan("b", {"A_1": "in line"})
    r = rep([a, b], [live("A_1", "a", step=3_000_000), live("A_2", "a", "waits", asked=NOW - 9), live("A_1", "b", "waits", asked=NOW - 5), live("TRY_1", "c", step=0, total=3_000_000)])
    J = B.jobs({"pc": r, "laptop": rep([plan("c", {"A_1": "in line"})], [live("A_1", "c", step=5_000_000)])}, dict(b=dict(exam=6000)), {}, NOW, dict(pc=5000))
    end = {k: J[k]["eta"] - NOW for k in "abc"}
    first = 600 + B.CHECKS
    assert end["a"] == pytest.approx(first + 1200 + B.CHECKS) and end["b"] == pytest.approx(first + 1200 + B.CHECKS + 600) and end["c"] == pytest.approx(200 + B.CHECKS)
    t = B.page(B.finished(J, {}), NOW)
    assert t.count(f"data-eta={NOW + end['b']:.0f}") == 3  # its card, the desktop's end and the end of everything
    assert t.count(f"data-eta={NOW + end['c']:.0f}") == 2


def test_an_empty_line_and_a_halted_training():
    assert "Nothing to wait for" in B.page({}, NOW)
    J = B.jobs({"pc": rep([plan("a", {"A_1": "in line"})], [live("A_1", "a", step=1, halted=True)])}, {}, {}, NOW)
    assert J["a"]["note"] == "paused" and B.page(B.finished(J, {}), NOW)


def test_every_meta_bot_is_a_job_of_its_own():
    W = dict(g=dict(title="Grid", about="Fills a box?", metas=True, arms=dict(A=dict(title="Meta bot: slash"), B=dict(title="Meta bot: throw"))))
    J = B.finished(B.jobs({"pc": rep([plan("g", {"A_1": "done", "B_1": "in line"})], [live("B_1", "g", step=10)])}, W, {}, NOW), W)
    assert {k: (j["title"], j["state"]) for k, j in J.items()} == {"g/A": ("Meta bot: slash", "done"), "g/B": ("Meta bot: throw", "running")} and J["g/A"]["about"] == "Fills a box?"


def test_a_machine_that_sleeps_keeps_its_jobs_and_finished_ones_stay_for_good():
    r = {"laptop": rep([plan("a", {"A_1": "in line"}), plan("d", {"A_1": "done"}, "done", False, at=NOW - 7000)], [live("A_1", "a", step=9)]), "pc": rep()}
    J = B.jobs(r, {}, {}, NOW)
    K = B.jobs({"laptop": "asleep", "pc": rep()}, {}, J, NOW + 600)
    assert K["a"]["state"] == "running" and K["a"]["unseen"] == NOW + 600 and K["d"]["state"] == "done"
    t = B.page(B.finished(K, {}), NOW, ["laptop"])
    assert "No answer right now" in t and "last seen" in t
    assert "unseen" not in B.jobs(r, {}, K, NOW + 900)["a"]
    L = B.jobs({"laptop": rep(), "pc": rep()}, {}, K, NOW + 9e6)
    assert set(L) == {"d"} and L["d"]["at"] == NOW - 7000


def test_an_answer(capsys):
    B.save(B.home() / "jobs.json", dict(jobs=B.jobs({"pc": rep([plan("x", {"A_1": "planned"}, "failed", False, "broke")])}, {}, {}, NOW)))
    a = lambda *x: bfu.main(["result", *x])
    assert a("nope", "good", "it won a lot more") == 1 and "no job nope" in capsys.readouterr().err
    assert a("x", "good", "won") == 1 and a("x", "good", "it won a lot more", "--score", "out/e.json") == 1
    assert a("x", "bad", "The bot got <b>worse</b> & slower.") == 0 and a("old test", "unclear", "we could not see any difference", "--title", "An old test", "--about", "Was it better?") == 0
    W = B.load(B.home() / "words.json")
    J = B.finished(B.load(B.home() / "jobs.json")["jobs"], W)
    t = B.page(J, NOW)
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


def test_a_look_writes_the_page_here_and_on_the_laptop():
    p = {**plan("a", {"A_1": "done"}, "done", False), "scores": "~/e.json"}
    f = Fake({"pc": rep([p]), "laptop": rep()})
    t = Path(B.tick(f)).read_text(encoding="utf-8")
    assert f.sent[0][0] == "laptop" and f.sent[0][2].decode() == t and "70%" in t
    f = Fake({"pc": rep(), "laptop": "asleep"})
    assert "70%" in Path(B.tick(f)).read_text(encoding="utf-8") and not f.sent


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
    monkeypatch.setattr(B, "home", lambda: tmp_path / "board")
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
    B.planned(bfu.plan_of(json.loads(json.dumps({**P, "stop_at": 6_000_000}))))
    w = B.load(B.home() / "words.json")["lam"]
    assert (w["title"], w["about"], w["size"], w["exam"]) == (P["title"], P["about"], 6_000_000, 3 * 480 * 4)
