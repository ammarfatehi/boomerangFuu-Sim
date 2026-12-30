"""The line for trainings: who is next, what counts as running, and that nothing stays behind when a run dies."""
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from allen_bot import trainq as q

HERE = Path(q.__file__).resolve()
unix = pytest.mark.skipif(os.name == "nt", reason="the training machines are Linux and Mac")


def ticket(pid, state="wait", t=0.0, folder="a", total=8_000_000, first=False, kind="train", since=0.0):
    return dict(kind=kind, name=f"R{pid}", folder=folder, pid=pid, born=0.0, t=t, total=total, first=first, state=state, since=since)


def nexts(all_, ps=None, now=1000.0, gb=9.0):
    """whose turn it is"""
    return [t["pid"] for t in all_ if t["state"] == "wait" and q.turn(t, all_, ps or {}, now, gb)[0]]


def test_who_is_next(monkeypatch):
    monkeypatch.delenv("ALLEN_QUEUE_SLOTS", raising=False); monkeypatch.delenv("ALLEN_QUEUE_GB", raising=False)
    a, b, c = ticket(1, t=1), ticket(2, t=2), ticket(3, t=3, folder="b")
    assert nexts([a, b, c]) == [1]  # who came first
    run = ticket(9, "run")
    assert nexts([run, a, b, c]) == [3]  # folder a has one running already
    assert nexts([run, a, b, c, ticket(4, t=4, total=300_000)]) == [4]  # a trial of some minutes
    assert nexts([run, a, b, c, ticket(5, t=5, first=True)]) == [5]
    assert nexts([run, ticket(8, "run", folder="b"), a, b, c]) == []  # both places are taken
    assert "R9, R8" in q.turn(a, [run, ticket(8, "run"), a], {}, 1000.0, 9.0)[1]


def test_a_training_needs_memory_and_the_one_before_must_have_taken_its_own(monkeypatch):
    monkeypatch.delenv("ALLEN_QUEUE_GB", raising=False)
    a = ticket(1)
    assert nexts([a], gb=4.4) == [] and nexts([a], gb=4.6) == [1] and "4.4 GB free" in q.turn(a, [a], {}, 1000.0, 4.4)[1]
    assert nexts([ticket(9, "run", since=950.0), a]) == [] and nexts([ticket(9, "run", since=900.0), a]) == [1]


def test_checks_one_at_a_time_beside_the_trainings():
    a, b = ticket(1, kind="check", t=1), ticket(2, kind="check", t=2)
    full = [ticket(8, "run"), ticket(9, "run")]
    assert nexts([*full, a, b]) == [1] and nexts([*full, ticket(3, "run", kind="check"), a, b]) == []
    assert [q.turn(a, [a], {}, 0.0, gb)[0] for gb in (5.0, 2.0, 1.0)] == [4, 2, 0]  # fewer processes when memory is short
    assert nexts([ticket(7, "run", kind="check"), ticket(1)]) == [1]  # a check takes no place of a training


def test_trainings_without_a_ticket_are_seen():
    ps = {10: (1, 0.0, "bash allen_bot/xs.sh A 8000000"), 11: (10, 0.0, "python -m allen_bot.train_ppo --total 8 --out runs/xs/A --x"), 12: (11, 0.0, "python -m allen_bot.train_ppo --total 8 --out runs/xs/A --x"),
          20: (1, 500.0, "bash old/xs.sh B 1"), 21: (20, 500.0, "/v/bin/python -W ignore -m allen_bot.train_ppo --total 8 --out /r/runs/xs/B"), 22: (20, 0.0, "python -m allen_bot.preflight watch runs/xs/B --pid 21"),
          30: (1, 0.0, "bash -c grep allen_bot.train_ppo x"), 31: (1, 0.0, "vi allen_bot/train_ppo.py")}
    A = ticket(10, "run")
    assert q.strangers(ps, [A]) == [(21, 500.0, "B")] and len(q.strangers(ps, [])) == 2  # with its ticket gone A still counts, once
    c = ticket(3)
    assert nexts([A, c], ps) == [] and nexts([c], {k: v for k, v in ps.items() if k >= 20}) == [3] and nexts([c], {k: v for k, v in ps.items() if k >= 20}, now=550.0) == []


@unix
def test_a_ticket_ends_with_its_process(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLEN_QUEUE_DIR", str(tmp_path))
    p = subprocess.Popen(["sleep", "30"]); ps = q.processes()
    q.save({**ticket(p.pid), "born": ps[p.pid][1]}); q.save({**ticket(os.getpid()), "born": ps[os.getpid()][1] - 9999})  # the second: an older process with the same number
    assert [t["pid"] for t in q.tickets(ps)] == [p.pid]
    p.kill(); p.wait()
    assert q.tickets(q.processes()) == [] and not list(tmp_path.glob("train-*"))


RUN = """
import os, subprocess, sys, time
q = [sys.executable, "-I", sys.argv[1]]; me = ["--pid", str(os.getpid())]
n = subprocess.run([*q, "take", "train", sys.argv[2], *me], capture_output=True, text=True).stdout.strip()
open(sys.argv[3], "a").write(f"{sys.argv[2]} in {n}\\n"); time.sleep(float(sys.argv[4])); open(sys.argv[3], "a").write(f"{sys.argv[2]} out\\n")
if sys.argv[2] != "dies": subprocess.run([*q, "give", "train", *me])
"""


@unix
def test_runs_take_turns_and_a_dead_one_frees_its_place(tmp_path):
    """Real processes: two places, four runs started at once, one of them ends without giving its place back."""
    (tmp_path / "run.py").write_text(RUN); log = tmp_path / "log"
    # no trainings of the machine in this line: `python -m allen_bot.train_ppo` of others would take places
    (tmp_path / "q.py").write_text(HERE.read_text(encoding="utf-8").replace("SETTLE = 90 ", "SETTLE = 0 ").replace("every: float = 5.0", "every: float = 0.1").replace("def strangers(", "def strangers(ps, mine): return []\ndef _unused("))
    env = {**os.environ, "ALLEN_QUEUE_DIR": str(tmp_path / "q"), "ALLEN_QUEUE_GB": "0", "ALLEN_QUEUE_SLOTS": "2"}; env.pop("ALLEN_QUEUE", None)
    P = [subprocess.Popen([sys.executable, str(tmp_path / "run.py"), str(tmp_path / "q.py"), n, str(log), "1.0"], env=env) for n in ("a", "dies", "c", "d")]
    try:
        assert [p.wait(60) for p in P] == [0] * 4
    finally:
        [p.kill() for p in P if p.poll() is None]
    L, inside, most = log.read_text().splitlines(), 0, 0
    for x in L:
        inside += 1 if " in " in x else -1; most = max(most, inside)
    assert len(L) == 8 and most == 2 and all(x.endswith("in 1") for x in L if " in " in x)


@unix
def test_the_one_who_waits_goes_when_its_owner_is_gone(tmp_path):
    env = {**os.environ, "ALLEN_QUEUE_DIR": str(tmp_path), "ALLEN_QUEUE_GB": "99999", "ALLEN_QUEUE_SLOTS": "50"}; env.pop("ALLEN_QUEUE", None)
    owner = subprocess.Popen(["sleep", "60"])
    t = subprocess.Popen([sys.executable, "-I", str(HERE), "take", "train", "x", "--pid", str(owner.pid)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for _ in range(100):
        if list(tmp_path.glob("train-*.json")): break
        time.sleep(0.1)
    s = subprocess.run([sys.executable, "-I", str(HERE)], env=env, capture_output=True, text=True).stdout
    assert "waits    x" in s and "needed" in s
    owner.kill(); owner.wait()
    out, err = t.communicate(timeout=30)
    assert t.returncode == 1 and out.strip() == "0" and "x waits (train)" in err and not list(tmp_path.glob("train-*.json"))


def test_status_adds_up_the_work(tmp_path, monkeypatch):
    """One halfway (4M at 5000/s left: 13 min), one that has said nothing yet (8M: 27 min less the 2 since its start), one that waits (6M: 20 min)."""
    d = tmp_path / "runs/xs/R1"; d.mkdir(parents=True); (d / "metrics.jsonl").write_text('{"step": 1, "sps": 1.0}\n{"step": 4000000, "sps": 5000.0}\n')
    now = 10_000.0; T = [dict(kind="train", name=f"R{k}", folder=str(tmp_path), pid=k, born=0.0, t=float(k), total=n, first=False, state=s, since=now - 120) for k, n, s in ((1, 8_000_000, "run"), (2, 8_000_000, "run"), (3, 6_000_000, "wait"))]
    monkeypatch.setattr(q, "processes", dict); monkeypatch.setattr(q, "tickets", lambda ps: list(all_)); monkeypatch.setattr(q, "locked", contextlib.nullcontext); monkeypatch.setattr(q.time, "time", lambda: now); monkeypatch.setattr(q, "free_gb", lambda: 3.0)
    all_ = T; s = q.status().splitlines()
    assert " 50%, about 13 min left" in s[0] and "since 2 min" in s[1] and "6M, about 20 min once it runs; running: R1, R2" in s[2] and s[3] == "work for about 0.5 h more (3.0 GB free)"
    all_ = [{**T[2], "kind": "check"}]; assert q.status().splitlines()[-1] == "nothing trains, the next ones are being checked"
    all_ = []; assert q.status() == "nothing trains and nothing waits: the machine is free"


@unix
def test_off_and_free(tmp_path):
    env = {**os.environ, "ALLEN_QUEUE_DIR": str(tmp_path)}
    r = subprocess.run([sys.executable, "-I", str(HERE), "take", "train", "x", "--pid", "1"], env={**env, "ALLEN_QUEUE": "off"}, capture_output=True, text=True)
    assert r.stdout.strip() == "4" and not list(tmp_path.glob("*.json"))
    env.pop("ALLEN_QUEUE", None)
    assert "work for" in (s := subprocess.run([sys.executable, "-I", str(HERE)], env=env, capture_output=True, text=True).stdout) or "machine is free" in s


def test_progress_reads_the_last_line(tmp_path):
    d = tmp_path / "runs/xs/R1"; d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ({"step": 1, "sps": 1.0}, {"step": 2_000_000, "sps": 5000.0}, {"step": 2_000_000, "opp/win": [1]})) + '{"step": 3')
    assert q.progress({**ticket(1), "folder": str(tmp_path)}) == (0.25, 5000.0) and q.progress({**ticket(2), "folder": str(tmp_path)}) is None
