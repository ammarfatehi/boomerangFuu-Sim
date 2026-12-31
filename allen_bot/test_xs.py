"""xs.sh with a python that only notes what it is called for: in which order the check, the training and the last check go (Speed 11)."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="bash on the training machines")
FAKE = """#!/bin/bash
note() { echo "$1" >> "$LOG"; }
case "$*" in
  *"allen_bot.preflight before"*) note check+; sleep "$CHECK"; echo "ok" >> runs/xs/R/preflight.txt; note check-; exit "$CHECK_SAYS";;
  *"allen_bot.preflight watch"*) exit 0;;
  *allen_bot.train_ppo*) note train+; sleep "$TRAIN"; note train-; [ "$TRAIN_SAYS" = 0 ] && touch runs/xs/R/final.pt; exit "$TRAIN_SAYS";;
  *allen_bot.gate*) note gate; echo "GATE PASS";;
  *"-c from"*) echo True nets True;;
esac
exit 0
"""


def go(tmp_path, mode: str, check=1.0, train=0.2, says=0, train_says=0) -> tuple[int, list[str], Path]:
    (tmp_path / "allen_bot").mkdir(); (tmp_path / "bin").mkdir()
    for f in ("xs.sh", "trainq.py"):
        shutil.copy(HERE / f, tmp_path / "allen_bot" / f)
    (tmp_path / "allen_bot/battery.sh").write_text("exit 0\n"); (tmp_path / "allen_bot/COMMIT").write_text("abc")
    fake = tmp_path / "bin/python"; fake.write_text(FAKE); fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}", "LOG": str(tmp_path / "log"), "CHECK": str(check), "TRAIN": str(train), "CHECK_SAYS": str(says), "TRAIN_SAYS": str(train_says),
           "BFU_START": "1", "SKIP_EVAL": "1", "OLD_INPUTS": "a test", "PREFLIGHT": mode, "ALLEN_QUEUE_DIR": str(tmp_path / "q"), "ALLEN_QUEUE": "off"}
    r = subprocess.run(["bash", "allen_bot/xs.sh", "R", "1000"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    return r.returncode, (tmp_path / "log").read_text().split(), tmp_path / "runs/xs/R"


def test_a_check_that_only_warns_does_not_hold_up_the_training(tmp_path):
    rc, log, d = go(tmp_path, "warn", check=2.0, train=0.3)
    assert rc == 0 and log.index("train+") < log.index("check-") < log.index("gate") and not (d / "STOPPED.txt").exists()  # and the last check waits for the first
    assert (d / "preflight.txt").read_text().split("\n")[:2] == ["ok", "GATE PASS"]


def test_a_check_that_says_no_only_warns(tmp_path):
    rc, log, d = go(tmp_path, "warn", check=0.1, train=0.5, says=1)
    assert rc == 0 and "train-" in log and "gate" in log and not (d / "STOPPED.txt").exists()


def test_a_check_that_may_stop_a_run_comes_first(tmp_path):
    rc, log, d = go(tmp_path, "stop", check=0.3)
    assert rc == 0 and log == ["check+", "check-", "train+", "train-", "gate"]


def test_and_stops_it(tmp_path):
    rc, log, d = go(tmp_path, "stop", check=0.1, says=1)
    assert rc == 4 and log == ["check+", "check-"] and "exit 1" in (d / "STOPPED.txt").read_text()


def test_no_check_is_left_behind_by_a_run_that_dies(tmp_path):
    rc, log, d = go(tmp_path, "warn", check=6.0, train=0.3, train_says=7)
    time.sleep(0.5)
    left = subprocess.run(["pgrep", "-f", f"{tmp_path}/bin/python"], capture_output=True, text=True).stdout.split()
    assert rc == 7 and "check-" not in log and not left
