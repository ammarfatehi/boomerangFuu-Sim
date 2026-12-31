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
