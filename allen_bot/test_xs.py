"""xs.sh with a python that only notes what it is called for: in which order the check, the training and the last check go (Speed 11)."""
import json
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


def go(tmp_path, mode: str, check=1.0, train=0.2, says=0, train_says=0, **more) -> tuple[int, list[str], Path]:
    (tmp_path / "allen_bot").mkdir(); (tmp_path / "bin").mkdir()
    for f in ("xs.sh", "trainq.py"):
        shutil.copy(HERE / f, tmp_path / "allen_bot" / f)
    (tmp_path / "allen_bot/battery.sh").write_text("exit 0\n"); (tmp_path / "allen_bot/COMMIT").write_text("abc")
    fake = tmp_path / "bin/python"; fake.write_text(FAKE); fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}", "LOG": str(tmp_path / "log"), "CHECK": str(check), "TRAIN": str(train), "CHECK_SAYS": str(says), "TRAIN_SAYS": str(train_says),
           "BFU_START": "1", "SKIP_EVAL": "1", "OLD_INPUTS": "a test", "PREFLIGHT": mode, "ALLEN_QUEUE_DIR": str(tmp_path / "q"), "ALLEN_QUEUE": "off", **more}
    r = subprocess.run(["bash", "allen_bot/xs.sh", "R", "1000"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    return r.returncode, (tmp_path / "log").read_text().split(), tmp_path / "runs/xs/R"


def test_a_check_that_only_warns_does_not_hold_up_the_training(tmp_path):
    rc, log, d = go(tmp_path, "warn", check=2.0, train=0.3)
    assert rc == 0 and log.index("train+") < log.index("check-") < log.index("gate") and not (d / "STOPPED.txt").exists()  # and the last check waits for the first
    assert (d / "preflight.txt").read_text().split("\n")[:2] == ["ok", "GATE PASS"]


def test_a_look_is_the_start_of_the_run_and_nothing_else(tmp_path):
    rc, log, d = go(tmp_path, "stop", train_says=3, LOOK="1", ALLEN_QUEUE="")
    assert rc == 3 and log == ["train+", "train-"] and not (tmp_path / "q").exists()  # no check before it, no place in the line; it says whether it could start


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


def test_a_plan_that_does_not_fit_ends_before_its_trials(tmp_path, monkeypatch):
    """`look`: every arm up to its first round, without a place in the line. What cannot start, what was not taken over and what differs in more than the test ends the plan there."""
    from allen_bot import bfu_there as T
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(T, "RUNS", tmp_path)
    plan = dict(name="p", steps=9, test=["--lr"], trial=5, runs={f"{a}_{s}": dict(arm=a, seed=s, args=[], env={}, pool={}) for a in ("A", "B") for s in (1, 2)})
    asked, wrote = [], {}

    def go(self, name, run, total, **more):
        asked.append((name, more))
        d = tmp_path / "runs/xs" / name; d.mkdir(parents=True, exist_ok=True)
        (d / "train.log").write_text("train_ppo.py: error: unrecognized arguments: --lrr\n")
        if wrote.get(name):
            (d / "args.json").write_text(json.dumps({**wrote[name], "env_vars": {"ALLEN_LOOK": more["LOOK"]}}))  # the whole look and the light one are not two settings
        return subprocess.Popen(["true" if wrote.get(name) else "false"])
    monkeypatch.setattr(T.Runner, "go", go)
    want = {n: dict(flags={"--ent": "0.01"}, missing=[], error="") for n in plan["runs"]}
    look = lambda a, b: (wrote.update(TRY_A_1=a, TRY_B_1=b), T.Runner(plan).look(want))[1]
    assert look(dict(ent=.01, lr=1), dict(ent=.01, lr=2)) == "" and [n for n, _ in asked] == ["TRY_A_1", "TRY_B_1"] and [m for _, m in asked] == [dict(LOOK=k, PREFLIGHT="off") for k in "12"]  # the opponents of both are the same: loaded once
    assert "same settings" in look(dict(ent=.01, lr=1), dict(ent=.01, lr=1))
    assert "more than the test: --gamma" in look(dict(ent=.01, lr=1, gamma=1), dict(ent=.01, lr=2, gamma=2))
    assert "does not train what was asked: --ent" in look(dict(ent=.02, lr=1), dict(ent=.01, lr=2))
    shutil.rmtree(tmp_path / "runs"); assert "B_1 cannot start (exit 1): died: train_ppo.py: error: unrecognized arguments" in look(dict(ent=.01, lr=1), None)


def test_one_trial_for_every_kind_of_settings(tmp_path, monkeypatch):
    """Gen 1 had 55 arms that differ in pay and start net: 55 trials one after the other, 70 to 90 minutes before its first run. Arms with another flag, another value of one or a net of another size still get their own."""
    from allen_bot import bfu_there as T
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(T, "RUNS", tmp_path); monkeypatch.setattr(T.time, "sleep", lambda s: None)
    for n, size in (("a", 1000), ("b", 1000), ("big", 900_000)):
        (tmp_path / f"{n}.pt").write_bytes(b"x" * size)
    arms = dict(A=(["--bias", "dash=1"], "a", {}), B=(["--bias", "dash=2"], "b", dict(LR="1e-4")), C=(["--bias", "dash=2", "--hold"], "a", {}), D=([], "a", {}), E=(["--bias", "dash=1"], "big", {}),
                F=(["--bias", "dash=1", "--lstm", "128"], "a", {}), G=(["--bias", "dash=1", "--lstm", "256"], "a", {}), H=(["--bias", "dash=1"], "a", dict(EPOCHS=3)))
    runs = {f"{a}_{s}": dict(arm=a, seed=s, args=["--seed", str(s), *x], env={"LR": "3e-4", "EPOCHS": 2, "INIT": str(tmp_path / f"{f}.pt"), **e}, pool={}) for a, (x, f, e) in arms.items() for s in (1, 2)}
    tried = []

    def go(self, name, run, total, **more):
        tried.append(name)
        d = tmp_path / "runs/xs" / name; d.mkdir(parents=True, exist_ok=True)
        if name not in breaks:
            (d / "final.pt").write_text("x")
        (d / "args.json").write_text("{}")
        return subprocess.Popen(["true"])
    monkeypatch.setattr(T.Runner, "go", go)
    want = {n: dict(flags={}, missing=[], error="") for n in runs}
    r = T.Runner(dict(name="p", steps=9, test=[], trial=5, runs=runs))
    breaks = ()
    assert r.trials(want) == "" and tried == [f"TRY_{a}_1" for a in "ACDEFGH"] and not list((tmp_path / "runs/xs").iterdir())
    breaks = ("TRY_E_1",)
    assert "the trial of E_1 failed" in r.trials(want)
