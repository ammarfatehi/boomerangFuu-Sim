"""No training on slow code: old code is refused by xs.sh and by train_ppo.py, current code starts, and the exception is a deliberate one."""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from allen_bot import speedups

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def machine(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLEN_SPEEDUPS_FILE", str(tmp_path / "seen"))
    monkeypatch.delenv("ALLEN_OLD_CODE", raising=False)
    monkeypatch.setattr(speedups, "in_line", lambda src, real=speedups.in_line: real(src) if src == tmp_path and (tmp_path / "q").exists() else [])  # not the real line of this machine
    return tmp_path


def test_only_older_code_is_refused(machine, monkeypatch):
    speedups.check()  # a machine that has seen nothing
    speedups.note(machine)
    assert speedups.seen() == speedups.LEVEL
    speedups.check()
    (machine / "seen").write_text(f"{speedups.LEVEL + 1}\n")
    with pytest.raises(SystemExit, match="OLD CODE"):
        speedups.check()
    monkeypatch.setenv("ALLEN_OLD_CODE", "1")
    speedups.check()


def test_an_older_folder_never_lowers_what_the_machine_has_seen(machine):
    (machine / "seen").write_text(f"{speedups.LEVEL + 3}\n")
    speedups.note(machine)
    assert speedups.seen() == speedups.LEVEL + 3


def test_a_missing_simulator_is_refused(machine, monkeypatch):
    from allen_bot import fastnet
    monkeypatch.setattr(fastnet, "available", lambda: False)
    speedups.check()
    with pytest.raises(SystemExit, match="SLOW SIMULATOR"):
        speedups.check(rust=True)


def test_it_names_the_folders_that_are_behind(machine):
    def folder(name, files, age=0.0):
        a = machine / name / "allen_bot"
        a.mkdir(parents=True)
        for f, t in {"train_ppo.py": "", **files}.items():
            (a / f).write_text(t)
        r = machine / name / "runs" / "xs" / "R_1"
        r.mkdir(parents=True)
        os.utime(r, (time.time() - age * 86400,) * 2)
    folder("a_old", {}), folder("b_seven", {"cardplay.py": "class Together:"}), folder("c_new", {"speedups.py": f"LEVEL = {speedups.LEVEL}  # x\n"})
    folder("d_eight", {"metal_lstm.py": ""}), folder("e_unused", {}, age=30)
    (machine / "seen").write_text("8\n")
    assert [(d.name, n) for d, n in speedups.behind(machine)] == [("a_old", 0), ("b_seven", 7)]


def test_the_trainer_itself_refuses(machine):
    (machine / "seen").write_text("999\n")
    r = subprocess.run([sys.executable, "-m", "allen_bot.train_ppo", "--total", "1000", "--out", str(machine / "run")], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "OLD CODE" in r.stderr, r.stderr[-500:]
    assert not (machine / "run" / "metrics.jsonl").exists()


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="xs.sh runs on the training machines")
def test_xs_refuses_before_anything_starts(machine):
    (machine / "seen").write_text("999\n")
    n = f"T_old_{os.getpid()}"
    try:
        r = subprocess.run(["bash", "allen_bot/xs.sh", n, "1000"], cwd=ROOT, env={**os.environ, "ALLEN_BY_HAND": "1"}, capture_output=True, text=True, timeout=120)
        d = ROOT / "runs" / "xs" / n
        assert r.returncode == 4 and "OLD CODE" in r.stdout + r.stderr
        assert "OLD CODE" in (d / "STOPPED.txt").read_text() and not (d / "train.log").exists()  # 4 and STOPPED.txt: a queue sees that it never started
    finally:
        shutil.rmtree(ROOT / "runs" / "xs" / n, ignore_errors=True)


def test_the_level_is_the_newest_speedup_of_the_log():
    log = ROOT / "allen_bot" / "DESIGN_LOG.md"
    if log.exists():
        assert speedups.LEVEL == max(int(x) for x in re.findall(r"^## Speed (\d+)", log.read_text(encoding="utf-8"), re.M))


def test_the_level_waits_for_the_trainings_in_line(machine, monkeypatch):
    """Raised at once, it would refuse every training that was waiting in an older folder"""
    monkeypatch.setattr(speedups, "in_line", lambda src: ["bfu-old"])
    speedups.note(machine)
    assert speedups.seen() == 0
    monkeypatch.setattr(speedups, "in_line", lambda src: [])
    speedups.note(machine)
    assert speedups.seen() == speedups.LEVEL


@pytest.mark.skipif(os.name == "nt", reason="the queue is on the training machines")
def test_who_waits_in_an_older_folder(machine, monkeypatch):
    from allen_bot import trainq as q
    for n, lv in (("bfu-old", speedups.LEVEL - 1), ("bfu-runs", speedups.LEVEL - 1), ("bfu-new", speedups.LEVEL), ("bfu-plan", 1), ("bfu-test-x", 1)):
        (machine / n / "allen_bot").mkdir(parents=True)
        (machine / n / "allen_bot" / "speedups.py").write_text(f"LEVEL = {lv}\n")
    monkeypatch.setattr(q, "processes", lambda: {5: (1, 1000.0, "bfu_there.py run"), 6: (1, 1000.0, "something else")})
    monkeypatch.setattr(q, "home", lambda: machine / "q")
    monkeypatch.setattr(q, "tickets", lambda ps: [dict(folder=str(machine / n), state=s, kind=k) for n, s, k in (("bfu-old", "wait", "train"), ("bfu-runs", "run", "train"), ("bfu-new", "wait", "check"), ("bfu-test-x", "wait", "check"))])
    monkeypatch.setattr(Path, "home", lambda: machine)
    (machine / ".bfu_runs").mkdir(), (machine / "q").mkdir()
    for n, pid, born in (("plan", 5, 1000), ("runs", 6, 5)):  # the second one's process is gone, its number belongs to another
        (machine / ".bfu_runs" / f"{n}.json").write_text(f'{{"name": "{n}", "pid": {pid}, "born": {born}}}')
    assert speedups.in_line(machine) == ["bfu-old", "bfu-plan"]


@pytest.mark.skipif(not shutil.which("git"), reason="no git")
def test_a_waiting_folder_gets_the_speedup_and_nothing_else(tmp_path, monkeypatch):
    """bfu_speedup.py: base - recipe change - speedup; a folder made at base gets the speedup without the recipe"""
    from allen_bot import bfu_speedup as U
    def g(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", "-c", "core.hooksPath=/dev/null", *a], cwd=tmp_path, check=True, capture_output=True)
    def commit(msg, **files):
        for f, t in files.items():
            (tmp_path / "allen_bot" / f"{f}.py").write_text(t, newline="\n")
        g("add", "-A"), g("commit", "-q", "--allow-empty", "-m", msg)
        return U.git(tmp_path, "rev-parse", "HEAD").decode().strip()
    (tmp_path / "allen_bot").mkdir(), (tmp_path / "sim_core").mkdir()
    (tmp_path / "sim_core" / "a.rs").write_text("x\n", newline="\n")
    lines = [f"line{i} = {i}\n" for i in range(30)]
    g("init", "-q")
    base = commit("base", speedups="LEVEL = 8\n", net="".join(lines), recipe="gae = .95\n")
    lines[2] = "line2 = 'another recipe'\n"
    commit("recipe", net="".join(lines), recipe="gae = .80\n")
    lines[20] = "line20 = 'fast'\n"
    fast = commit("Speed 9: fast\n\nSpeedup: 9", speedups="LEVEL = 9\n", net="".join(lines), fresh="new = 1\n")
    commit("mentions Speedup: 7 in the middle of a line")
    assert U.speedups(tmp_path) == {9: fast} and (U.level(tmp_path, base), U.level(tmp_path, fast)) == (8, 9)
    new = U.with_speedups(tmp_path, base[:7], [fast])
    show = lambda f: U.git(tmp_path, "show", f"{new}:allen_bot/{f}.py").decode()
    assert show("recipe") == "gae = .95\n" and "line2 = 2" in show("net") and "line20 = 'fast'" in show("net") and show("fresh") and U.level(tmp_path, new) == 9
    assert U.sums(tmp_path, new) == U.sums(tmp_path, U.with_speedups(tmp_path, base, [fast]))  # put together again later, it is the same
    assert U.newest_code(tmp_path) == "HEAD"  # no shared branch
    clash = commit("Speed 10: fast\n\nSpeedup: 10", recipe="gae = fast(.80)\n")
    g("update-ref", f"refs/remotes/{U.SHARED}", clash); assert U.newest_code(tmp_path) == "HEAD"  # as new as this
    g("checkout", "-q", fast); assert U.newest_code(tmp_path) == U.SHARED and max(U.speedups(tmp_path, U.newest_code(tmp_path))) == 10  # started from an older folder
    with pytest.raises(ValueError):
        U.with_speedups(tmp_path, base, [clash])


@pytest.mark.skipif(not shutil.which("git"), reason="no git")
def test_every_waiting_folder_gets_the_newest_line(tmp_path):
    """trainq.py whole, whatever else fits; never an older one over a newer one"""
    import hashlib
    from allen_bot import bfu_speedup as U
    def commit(text):
        (tmp_path / U.QUEUE).write_text(text, newline="\n")
        for a in (["add", "-A"], ["commit", "-q", "-m", text]):
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", "-c", "core.hooksPath=/dev/null", *a], cwd=tmp_path, check=True, capture_output=True)
        return U.git(tmp_path, "rev-parse", "HEAD").decode().strip()
    (tmp_path / "allen_bot").mkdir(); U.git(tmp_path, "init", "-q"); old, new = commit("old = 1\n"), commit("new = 1\n")
    has = lambda x: {U.QUEUE: hashlib.sha1(x).hexdigest()}
    assert U.newer_queue(tmp_path, old, has(b"old = 1\n"), []) == b"new = 1\n"
    assert U.newer_queue(tmp_path, old, has(b"new = 1\n"), []) is None and U.newer_queue(tmp_path, old, {}, []) is None
    with pytest.raises(ValueError, match="by hand"):
        U.newer_queue(tmp_path, old, has(b"mine = 1\n"), [])
    last = commit("last = 1\n"); assert U.newer_queue(tmp_path, old, has(b"new = 1\n"), []) == b"last = 1\n" == U.newer_queue(tmp_path, old, has(b"new = 1\n"), [new])  # brought by a patch
    U.git(tmp_path, "checkout", "-q", old); assert U.newer_queue(tmp_path, last, has(b"last = 1\n"), []) is None  # this code is the older one
    assert any("trainq.py" in x for x in U.PART)


def test_only_folders_with_trainings_to_come():
    from allen_bot import bfu_speedup as U
    r = dict(runs=[dict(folder="bfu-a", state="trains"), dict(folder="bfu-b", state="waits"), dict(folder="bfu-c", state="is checked"), dict(folder="bfu-test-x", state="waits")], plans=[dict(name="d", alive=True), dict(name="e", alive=False)])
    assert U.waiting(r) == ["bfu-b", "bfu-c", "bfu-d"]


def test_a_machine_where_nothing_waits_learns_the_level_too(monkeypatch):
    """Its staging folder is still the old one then, and said the old level: older code could go on starting there"""
    from types import SimpleNamespace as N
    from allen_bot import bfu_speedup as S
    asked = []
    monkeypatch.setattr(S, "waiting", lambda r: {}); monkeypatch.setattr(S, "level", lambda root, commit: 77 if commit == "origin/policy/allen/rl" else 1)
    B = N(git=lambda *a: "0", Bad=ValueError, MACHINES=["pc", "laptop"], VENV={"pc": "v", "laptop": "v"}, ROOT=None, there=lambda *a: {}, on=lambda m, script, t: asked.append((m, script)), text=lambda r: "")
    assert S.main(N(on=None, folder=None, check=False), B) == 0 and [m for m, _ in asked] == ["pc", "laptop"] and all("max(S.LEVEL, 77)" in x for _, x in asked)
    asked.clear(); S.main(N(on=None, folder=None, check=True), B); assert not asked  # only a look
