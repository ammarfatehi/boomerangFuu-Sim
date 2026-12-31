"""Obviously bad runs end early, good ones do not (IDEAS row 178)"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bfu  # noqa: E402
import bfu_there as there  # noqa: E402
import curvewatch as W  # noqa: E402

ARGS = dict(pool_ckpts=["mickbot", "/x/ns_s2/final.pt"], pool_weights=[1, 1], init=None, total=20_000_000, active_players=2, bias=[], env_vars={"ALLEN_ARENAS": "rooms"})


def write(d: Path, wins, seconds=None, final=True, **args):
    """wins: one a half million steps"""
    d.mkdir(parents=True)
    (d / "args.json").write_text(json.dumps({**ARGS, **args}))
    rows = [dict(step=(i + 1) * W.HALF - k * 50_000, **{"opp/win": [w / 100 - .1, w / 100 + .1], "opp/seconds": [(seconds or [8] * len(wins))[i]] * 2}) for i, w in enumerate(wins) for k in (4, 3, 2, 1, 0)]
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if final:
        (d / "final.pt").write_text("x")
    return d


def c(wins, seconds=None):
    return {(i + 1) * W.HALF: (w, (seconds or [8] * len(wins))[i]) for i, w in enumerate(wins)}


GOOD = [c([40, 60, 70, 75, 80, 85]), c([45, 62, 72, 78, 82, 86]), c([42, 58, 69, 76, 81, 84]), c([38, 61, 71, 74, 79, 85])]


@pytest.mark.parametrize("wins,said", [([40, 60, 70, 76, 80, 85], ""), ([20, 30, 40, 75, 80, 85], "1.5M"), ([20, 30, 57, 62, 80, 85], "2.0M"), ([10, 20, 58, 70, 80, 85], ""), ([40, 60, 71, 60, 80, 85], ""), ([40, 60, 71, 76, 65, 66], "3.0M"), ([40, 60, 63, 68, 73, 78], "")])
def test_far_under_the_middle_twice(wins, said):
    v = W.verdict(c(wins), GOOD)
    assert v.startswith("clearly worse at " + said) if said else v == ""


def test_too_few_to_compare_with_says_nothing():
    assert W.verdict(c([5] * 8), GOOD[:3]) == "" and W.verdict(c([5] * 8), []) == ""


def test_runs_that_scatter_a_lot_get_more_room():
    wild = [c([30, 40, x, x, x, x]) for x in (30, 45, 60, 75, 90)]
    assert W.verdict(c([30, 40, 35, 35, 35, 35]), wild) == ""


def test_special_pay_goes_by_the_bot_itself():
    low = [20, 25, 30, 33, 37, 60]  # SK_118 began like this and ended at 87
    assert W.verdict(c(low), GOOD, special=True) == "" and W.verdict(c(low), GOOD)
    assert "it had 70%" in W.verdict(c([70, 60, 52, 48, 45, 44]), [], special=True)
    farmed = W.verdict(c([67, 66, 60, 56, 55, 54], [7, 12, 17, 20, 23, 25]), [], special=True)
    assert "clearly worse at 3.0M" in farmed and "23 s instead of 7" in farmed or "25 s instead of 7" in farmed
    assert W.verdict(c([67, 66, 60, 56, 55, 54]), [], special=True) == ""  # MFCO_1: wins fell, its rounds stayed short, and it filled a box
    assert W.verdict(c([40, 45, 50, 55, 60, 65], [7, 15, 20, 26, 29, 28]), [], special=True) == ""  # long rounds alone are fine


def test_only_runs_of_the_same_kind_count_and_copies_once(tmp_path):
    x = [40, 60, 70, 75]
    me = write(tmp_path / "bfu-a/runs/xs/ME_1", x, final=False)
    for i in range(3):
        write(tmp_path / f"bfu-a/runs/xs/G_{i}", [v + i for v in x])
    write(tmp_path / "bfu-b/runs/xs/G_0", x)                                # a copy of G_0
    write(tmp_path / "bfu-b/runs/xs/TRY_G_5", [v + 5 for v in x])
    write(tmp_path / "bfu-b/runs/xs/OPEN_1", [v + 6 for v in x], final=False)
    (write(tmp_path / "bfu-b/runs/xs/CUT_1", [v + 7 for v in x]) / "STOPPED.txt").write_text("clearly worse")
    for i, k in enumerate((dict(total=5_000_000), dict(init="a.pt"), dict(bias=["dash=1"]), dict(pool_ckpts=["juker", "/x/ns_s2/final.pt"]), dict(pool_weights=[1, 2]), dict(env_vars={"ALLEN_ARENAS": "maze"}), dict(pool_ckpts=["mickbot", "/x/hot_s1/final.pt"]))):
        write(tmp_path / f"bfu-b/runs/xs/OTHER_{i}", [v + 10 + i for v in x], **k)
    assert len(W.others(me, tmp_path)) == 3
    write(tmp_path / "bfu-b/runs/xs/FAR_1", [v + 3 for v in x], pool_ckpts=["mickbot", "/elsewhere/runs/xs/ns_s2/final.pt"])
    assert len(W.others(me, tmp_path)) == 4


def test_the_most_similar_runs_are_asked(tmp_path):
    """twenty weak runs with an older recipe, sixteen of today's: only those are the measure"""
    me = write(tmp_path / "bfu-a/runs/xs/ME_1", [40, 60, 58, 60], final=False, lstm=128, gae_lambda=.7)
    for i in range(20):
        write(tmp_path / f"bfu-a/runs/xs/OLD_{i}", [30, 40, 50 + i / 10, 55], lstm=0, gae_lambda=.95)
    for i in range(16):
        write(tmp_path / f"bfu-a/runs/xs/NEW_{i}", [40, 60, 70 + i / 10, 75], lstm=128, gae_lambda=.8)
    r = W.others(me, tmp_path)
    assert len(r) == 16 and "middle of 16" in W.verdict(W.curve(me), r)


def test_a_half_written_line_and_an_unfinished_mark_do_not_count(tmp_path):
    d = write(tmp_path / "A_1", [40, 50, 60])
    with open(d / "metrics.jsonl", "a") as f:
        f.write(json.dumps({"step": 1_900_000, "opp/win": [0, 0]}) + "\n" + '{"step": 2000000, "opp/wi')
    assert list(W.curve(d)) == [500_000, 1_000_000, 1_500_000] and W.curve(d)[1_500_000][0] == pytest.approx(60)


@pytest.mark.skipif(os.name == "nt", reason="ends processes of the training machines")
@pytest.mark.parametrize("cut", [True, False])
def test_the_runner_cuts_the_bad_run_and_the_plan_goes_on(tmp_path, monkeypatch, cut):
    """Two runs under a real runner, their trainers are sleeping stand-ins: the bad one ends, the good one lives, the plan is done and scores only what is left"""
    src = tmp_path / "src"
    here = src / "bfu-p"
    here.mkdir(parents=True)
    monkeypatch.chdir(here)
    for k, v in dict(RUNS=tmp_path / "plans", SRC=src, LOOK=0).items():
        monkeypatch.setattr(there, k, v)
    for i in range(4):
        write(src / f"bfu-old/runs/xs/G_{i}", [40 + i, 60 + i, 70 + i, 75 + i])
    runs = {n: dict(arm=n[0], seed=1, pool={}, args=[], env={}) for n in ("A_1", "B_1")}
    for n, w in (("A_1", [40, 60, 70, 75]), ("B_1", [10, 15, 20, 25])):
        write(here / "runs/xs" / n, w, final=False)
    fake = 'python3 -c "import time; time.sleep(%s)" -m allen_bot.train_ppo --out runs/xs/%s & wait $!; [ -f runs/xs/%s/STOPPED.txt ] && exit 3; echo x > runs/xs/%s/final.pt'
    monkeypatch.setattr(there.Runner, "go", lambda s, n, r, total, **k: subprocess.Popen(["bash", "-c", fake % (12, n, n, n)]))
    monkeypatch.setattr(there, "asked", lambda p: {n: dict(missing=[], flags={}, error="") for n in p["runs"]})
    monkeypatch.setattr(there.Runner, "look", lambda s, want: "")  # test_xs.py
    monkeypatch.setattr(there.Runner, "score", lambda s: s.s.update(scored=[n for n, r in s.s["runs"].items() if r["state"] == "done"]) or "")
    r = there.Runner(dict(name="p", why="w", steps=1, arms=["A", "B"], runs=runs, trial=0, score={"x": 1}, cut=cut))
    t = time.time()
    assert r.run() == 0
    s = there.load(tmp_path / "plans/p.json")
    assert s["state"] == "done" and s["runs"]["A_1"]["state"] == "done"
    if cut:
        assert s["runs"]["B_1"]["state"] == "cut" and "the middle of 4 runs like it" in s["runs"]["B_1"]["why"] and s["scored"] == ["A_1"] and "B_1" in s["say"]
        assert not (here / "runs/xs/B_1/final.pt").exists() and time.time() - t < 25
        monkeypatch.setattr(there.Runner, "go", lambda *a, **k: pytest.fail("a run that is done or cut must not start again"))
        assert there.Runner(dict(name="p", why="w", steps=1, arms=["A", "B"], runs=runs, trial=0, score=None, cut=True)).run() == 0
    else:
        assert s["scored"] == ["A_1", "B_1"]


@pytest.mark.skipif(os.name == "nt", reason="a runner of the training machines")
def test_the_runner_starts_as_bfu_starts_it(tmp_path):
    """The line of bfu.py, in a process of its own: with -I it does not see its own folder. The tests above did, and the first real plan broke (2026-12-31)"""
    line = next(x for x in (Path(bfu.__file__)).read_text().splitlines() if "bfu_there.py run plan.json" in x)
    assert "python -I allen_bot/bfu_there.py run plan.json" in line
    (tmp_path / "allen_bot").mkdir()
    for f in ("bfu_there.py", "trainq.py", "curvewatch.py"):
        (tmp_path / "allen_bot" / f).write_bytes(Path(there.__file__).with_name(f).read_bytes())
    (tmp_path / "plan.json").write_text(json.dumps(dict(name="p", why="w", steps=1, arms=[], runs={}, trial=0, score=None)))
    r = subprocess.run([sys.executable, "-I", "allen_bot/bfu_there.py", "run", "plan.json"], cwd=tmp_path, env={**os.environ, "HOME": str(tmp_path)}, capture_output=True, text=True)
    assert r.returncode == 0 and "broke" not in r.stdout, r.stdout + r.stderr
    (tmp_path / "allen_bot/curvewatch.py").unlink()
    r = subprocess.run([sys.executable, "-I", "allen_bot/bfu_there.py", "run", "plan.json"], cwd=tmp_path, env={**os.environ, "HOME": str(tmp_path)}, capture_output=True, text=True)
    assert r.returncode and "the runner itself broke" in r.stdout


@pytest.mark.skipif(os.name == "nt", reason="a runner of the training machines")
def test_a_look_that_breaks_never_ends_a_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(there, "RUNS", tmp_path)
    r = there.Runner(dict(name="q", why="w", steps=1, arms=["A"], runs={"A_1": dict(arm="A", seed=1)}))
    bad = type("w", (), dict(look=lambda s: 1 / 0))()
    r.cut({"A_1": None}, {"A_1": bad})
    r.cut({"A_1": None}, {"A_1": bad})
    assert "ZeroDivisionError" in r.s["runs"]["A_1"]["unwatched"]


def test_judge_does_not_flatter_an_arm_that_lost_runs(monkeypatch, capsys):
    score = {f"{n} vs {o}": dict(win=w, rounds=480, first=1) for n, w in (("A_1", .6), ("A_2", .62), ("B_1", .7)) for o in ("Ammar", "Ian")}
    st = lambda **k: dict(name="p", why="w", state="done", say="", scores="f", arms=["A", "B", "C"], runs={n: dict(arm=n[0], state=k.get(n, "done"), why="clearly worse at 2.0M") for n in ("A_1", "A_2", "B_1", "B_2", "C_1")})
    monkeypatch.setattr(bfu, "there", lambda *a: score)
    a = type("a", (), dict(plan="p", score=[], arm=[]))()
    monkeypatch.setattr(bfu, "find_plan", lambda n: ("pc", st(B_2="cut", C_1="cut")))
    assert bfu.judge(a) == 0
    out = capsys.readouterr().out
    assert "CAREFUL: 1 of 2 runs of B" in out and "WORSE: all 1 runs of C were cut early" in out and "BETTER: B" in out
    monkeypatch.setattr(bfu, "find_plan", lambda n: ("pc", st(A_1="cut", A_2="cut")))
    with pytest.raises(bfu.Bad, match="which the others are compared with, was cut"):
        bfu.judge(a)
