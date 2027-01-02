"""The line for trainings: who is next, what counts as running, and that nothing stays behind when a run dies."""
import contextlib
import json
import os
import signal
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


def nexts(all_, ps=None, now=1000.0, gb=9.0, swap=3.0):
    """whose turn it is"""
    return [t["pid"] for t in all_ if t["state"] == "wait" and q.turn(t, all_, ps or {}, now, (gb, swap))[0]]


@pytest.fixture(autouse=True)
def full(monkeypatch):
    """Whatever runs has taken all its memory, but where a test says otherwise. These processes are made up."""
    had = q.taken; monkeypatch.setattr(q, "taken", lambda pid, ps: 999.0); monkeypatch.setattr(q, "cores", lambda: 0); monkeypatch.setattr(q, "disk", lambda: (500, ""))  # nor is there a free processor
    return had


def test_who_is_next(monkeypatch):
    monkeypatch.delenv("ALLEN_QUEUE_SLOTS", raising=False); monkeypatch.delenv("ALLEN_QUEUE_GB", raising=False)
    a, b, c = ticket(1, t=1), ticket(2, t=2), ticket(3, t=3, folder="b")
    assert nexts([a, b, c]) == [1]  # who came first
    run = ticket(9, "run")
    assert nexts([run, a, b, c]) == [3]  # folder a has one running already
    assert nexts([run, a, b, c, ticket(4, t=4, total=300_000)]) == [4]  # a trial of some minutes
    assert nexts([run, a, b, c, ticket(5, t=5, first=True)]) == [5]
    assert nexts([run, ticket(8, "run", folder="b"), a, b, c]) == []  # both places are taken
    assert "R9, R8" in q.turn(a, [run, ticket(8, "run"), a], {}, 1000.0, (9.0, 3.0))[1]


def test_nothing_begins_on_a_full_disk(monkeypatch):
    a = ticket(1, t=1); assert nexts([a]) == [1]
    monkeypatch.setattr(q, "disk", lambda: (q.DISK_LEAST - 1, " on drive D:, which holds the disk of Linux")); assert nexts([a]) == [] and "only 14 GB left on drive D:" in q.turn(a, [a], {}, 1000.0, (9.0, 3.0))[1]
    assert nexts([ticket(2, kind="check", total=0)]) == [2]  # a look at what is there


def test_a_run_with_very_many_games_has_the_machine_for_itself(monkeypatch):
    """Two of them put 21 GB into the laptop's swap (D294)."""
    monkeypatch.delenv("ALLEN_QUEUE_SLOTS", raising=False); monkeypatch.delenv("ALLEN_QUEUE_GB", raising=False)
    assert q.whole(["--envs", "1536", "--workers", "6"]) and not q.whole(["--envs", "384"]) and not q.whole(["--workers", "6"])
    big = lambda *a, **k: {**ticket(*a, **k), "whole": True}
    assert nexts([big(1), big(2, t=1)]) == [1] and nexts([big(9, "run"), big(1)]) == [] and "for itself" in q.turn(big(1), [big(9, "run"), big(1)], {}, 1000.0, (999.0, 999.0))[1]
    assert nexts([big(9, "run"), ticket(1)]) == [] and nexts([ticket(9, "run"), big(1)]) == [] and nexts([ticket(9, "run"), ticket(1)]) == [1]
    assert nexts([big(9, "run"), ticket(4, total=150_000)]) == [4]  # a trial is over in half a minute
    assert nexts([ticket(4, "run", total=150_000), big(1)]) == [1]


def test_two_wide_nets_do_not_share_the_card(monkeypatch):
    monkeypatch.delenv("ALLEN_QUEUE_SLOTS", raising=False); monkeypatch.delenv("ALLEN_QUEUE_GB", raising=False)
    monkeypatch.setattr(q.sys, "platform", "linux"); assert q.wide(["--arch", "768", "64", "128", "2"]) and not q.wide(["--arch", "256", "64", "128", "2"]) and not q.wide(["--envs", "384"])
    monkeypatch.setattr(q.sys, "platform", "darwin"); assert not q.wide(["--arch", "768", "64", "128", "2"])
    monkeypatch.setattr(q.sys, "platform", "linux")
    w = lambda *a, **k: {**ticket(*a, **k), "wide": True}
    assert nexts([w(9, "run"), w(1)]) == [] and "fit on the card" in q.turn(w(1), [w(9, "run"), w(1)], {}, 1000.0, (9.0, 3.0))[1]
    assert nexts([w(9, "run"), w(1, t=1), ticket(2, t=2)]) == [2] and nexts([ticket(9, "run"), w(1, t=1), ticket(2, t=2)]) == [1]
    assert nexts([w(9, "run"), w(4, total=150_000)]) == [] == nexts([w(4, "run", total=150_000), w(1)])  # a trial is short, but it takes as much of the card (D304)


def test_a_trial_needs_room_on_the_card_too(monkeypatch):
    """D304: TRY_SAME_12 (minibatches of 1,024) went beside two flagships with 256, 11.6 GB on a card of 10; the card lost a job of SQ_3 as it ended"""
    monkeypatch.delenv("ALLEN_QUEUE_SLOTS", raising=False); monkeypatch.delenv("ALLEN_QUEUE_GB", raising=False); monkeypatch.setattr(q.sys, "platform", "linux")
    w = lambda gb, *a, **k: {**ticket(*a, **k), "wide": gb}
    two, tr = [w(3.0, 8, "run"), w(3.0, 9, "run")], dict(total=150_000)
    assert nexts([*two, w(5.6, 4, **tr)]) == [] and "does not fit on the card" in q.turn(w(5.6, 4, **tr), [*two, w(5.6, 4, **tr)], {}, 1000.0, (9.0, 3.0))[1]
    assert nexts([*two, ticket(4, **tr)]) == [4]  # one of a small net fits beside them
    assert nexts([two[0], w(5.6, 4, **tr)]) == [] and nexts([w(5.6, 9, "run"), ticket(8, "run"), ticket(4, **tr)]) == []
    assert nexts([ticket(9, "run"), w(5.6, 4, **tr), ticket(1, t=1)]) == [4]  # as soon as it fits it is the first
    assert nexts([w(5.6, 9, "run"), w(5.6, 4, **tr), ticket(1, t=1)]) == [1]  # until then it keeps nobody waiting who does
    assert nexts([ticket(8, "run"), ticket(9, "run"), ticket(4, **tr)]) == [4] and nexts([w(q.CARD, 4, **tr)]) == [4]
    monkeypatch.setattr(q.sys, "platform", "darwin"); assert nexts([ticket(8, "run"), ticket(9, "run"), ticket(4, **tr)]) == [4]


def test_two_wide_nets_with_small_batches_share_the_card(monkeypatch):
    """Speed 38: what a 4x net takes on the card goes by its minibatches (flagships with 256 and 512 of them, plans smallbatch2 and smallbatch4)"""
    monkeypatch.delenv("ALLEN_QUEUE_SLOTS", raising=False); monkeypatch.delenv("ALLEN_QUEUE_GB", raising=False); monkeypatch.setattr(q.sys, "platform", "linux")
    gb = {n: q.wide(f"--arch 768 64 128 2 --minibatch-size {n}".split(), was=True) for n in (256, 512, 1024)}  # code from before Speed 40
    assert gb == {256: 3.0, 512: 3.9, 1024: 5.6} and q.wide(["--arch", "768", "64", "128", "2"], True) == 5.6 and q.wide(["--arch", "1024", "64"]) == q.CARD
    w = lambda n, *a, **k: {**ticket(*a, **k), "wide": gb[n]}
    assert nexts([w(256, 9, "run"), w(256, 1)]) == [1] and nexts([w(512, 9, "run"), w(512, 1)]) == [1] and nexts([w(1024, 9, "run"), w(256, 1)]) == [] == nexts([w(256, 9, "run"), w(1024, 1)])
    assert nexts([w(512, 9, "run"), w(1024, 1, t=1), w(256, 2, t=2)]) == [2]  # the one that fits goes past the big one
    old = {**ticket(9, "run"), "wide": True}; cmd = lambda n: {77: (9, 0.0, f"python -m allen_bot.train_ppo --arch 768 64 128 2 --minibatch-size {n} --envs 96")}
    assert nexts([old, w(512, 1)], cmd(256)) == [1] and nexts([old, w(512, 1)], cmd(1024)) == [] == nexts([old, w(512, 1)])  # a ticket of an older copy: the command says it


def test_any_two_wide_nets_share_the_card_with_speed_40(monkeypatch, tmp_path):
    """The learning step's own LSTM and no second copies: half the card's memory. It goes by the folder a run trains in: what was started before takes as much as ever"""
    monkeypatch.delenv("ALLEN_QUEUE_SLOTS", raising=False); monkeypatch.delenv("ALLEN_QUEUE_GB", raising=False); monkeypatch.setattr(q.sys, "platform", "linux")
    big, small = ([*"--arch 768 64 128 2 --minibatch-size".split(), n] for n in ("1024", "256"))
    assert (q.wide(big), q.wide(small)) == (3.2, 2.1)
    w = lambda gb, *a, **k: {**ticket(*a, **k), "wide": gb}
    assert nexts([w(3.2, 9, "run"), w(3.2, 1)]) == [1] and nexts([w(3.2, 8, "run"), w(2.1, 9, "run"), w(2.1, 4, total=150_000)]) == [4]
    assert nexts([w(5.6, 9, "run"), w(3.2, 1)]) == [] == nexts([w(3.2, 8, "run"), w(3.2, 9, "run"), w(3.2, 4, total=150_000)])
    monkeypatch.setattr(q, "__file__", str(tmp_path / "trainq.py")); assert (q.wide(big), q.wide(small)) == (5.6, 3.0)  # a folder without it


@unix
def test_who_waits_goes_on_with_newer_rules(tmp_path):
    """Speed 38: a new trainq.py reaches those that wait already. They keep their place, and one that does not even compile is left alone"""
    at, text, env = tmp_path / "q.py", HERE.read_text(), {**os.environ, "ALLEN_QUEUE_DIR": str(tmp_path / "line"), "ALLEN_QUEUE_GB": "0", "ALLEN_QUEUE_SLOTS": "1"}
    env.pop("ALLEN_QUEUE", None); at.write_text(text.replace("SETTLE = 90", "SETTLE = 0").replace("every: float = 5.0", "every: float = .2").replace("def strangers(", "def strangers(ps, mine): return []\ndef _unused("))  # no trainings of the machine in this line
    ps_ = [subprocess.Popen(["sleep", "60"]) for _ in range(2)]
    try:
        take = lambda n: [sys.executable, "-I", str(at), "take", "train", f"r{n}", "--pid", str(ps_[n].pid), "--total", "5000000", "--", "--workers", "6"]
        assert subprocess.run(take(0), env=env, capture_output=True, text=True, timeout=30).stdout.strip() == "1"
        w = subprocess.Popen(take(1), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        f = lambda: [json.loads(x.read_text()) for x in (tmp_path / "line").glob("*-*.json") if f"{ps_[1].pid}" in x.name]
        end = time.time() + 20
        while not f() and time.time() < end:
            time.sleep(.1)
        was = f()[0]; time.sleep(.6); new = at.read_text().replace('"ALLEN_QUEUE_SLOTS", 2)) if kind', '"NOTHING", 2)) if kind')
        assert new != at.read_text(); at.write_text("def (\n"); time.sleep(.8); assert w.poll() is None and f()[0] == was
        at.write_text(new); out, err = w.communicate(timeout=30)
        assert out.strip() == "1" and f()[0]["state"] == "run" and f()[0]["t"] == was["t"], err
    finally:
        for p in ps_:
            p.kill(), p.wait()


def test_a_trial_does_not_wait_for_a_long_run_to_end(monkeypatch):
    monkeypatch.delenv("ALLEN_QUEUE_SLOTS", raising=False); monkeypatch.delenv("ALLEN_QUEUE_GB", raising=False)
    full, a = [ticket(8, "run"), ticket(9, "run")], ticket(1, t=1)
    try1, try2 = ticket(4, t=4, total=150_000), ticket(5, t=5, total=150_000)
    assert nexts([*full, a, try1, try2]) == [4]  # beside the two
    going = ticket(4, "run", total=150_000)
    assert nexts([*full, going, a, try2]) == []  # one of them, not more
    assert nexts([full[0], going, a]) == [1]  # and it does not keep a long run waiting
    assert nexts([going, ticket(5, "run", total=150_000), a]) == [1]
    assert nexts([full[0], going, ticket(5, "run", total=150_000), a]) == []  # three are three
    assert nexts([*full, ticket(6, t=6, total=0)]) == []  # nobody said how long it is
    assert nexts([*full, {**try1, "need": 4.5}], gb=4.0) == []  # the memory still decides


def test_a_training_needs_memory_and_the_one_before_must_have_taken_its_own(monkeypatch):
    monkeypatch.delenv("ALLEN_QUEUE_GB", raising=False)
    a = {**ticket(1), "need": 4.5}
    assert nexts([a], gb=4.4) == [] and nexts([a], gb=4.6) == [1] and "4.4 GB free, 4.5 needed" in q.turn(a, [a], {}, 1000.0, (4.4, 3.0))[1]
    assert nexts([a], gb=4.6, swap=0.5) == [] and nexts([a], gb=5.6, swap=0.0) == [1]  # a full swap is a warning: something has to stay over
    assert nexts([ticket(9, "run", since=950.0), a]) == [] and nexts([ticket(9, "run", since=900.0), a]) == [1]
    assert nexts([ticket(9, "run", since=950.0), a], gb=999.0, swap=999.0) == [1]  # a Mac: nothing to wait for


def pool(bots, workers=6):
    return f"python -m allen_bot.train_ppo --total 8 --out runs/xs/X --pool-ckpts mickbot juker aimbot:1.0 {' '.join(f'n/{k}.pt' for k in range(bots - 3))} --pool-weights {'1 ' * bots}--envs 384 --workers {workers} --seed 1"


def test_a_big_league_needs_more_than_seven_bots():
    """Measured on the PC, with swap: 7 bots 4.3 GB, 46 bots 6.7"""
    assert abs(q.need(pool(7).split()) - 4.3) < 0.15 and abs(q.need(pool(46).split()) - 6.7) < 0.15
    assert q.need(pool(46, 3).split()) < 4.5 and q.need([]) == q.need(["--workers", "6"]) > 4


def test_workers_without_the_weights_need_less(tmp_path, monkeypatch):
    """A worker with 46 bots: 800 MB with their weights, 359 without. Only where the code beside trainq.py does that, and the card plays."""
    monkeypatch.delenv("ALLEN_CARD_PLAY", raising=False); a = pool(46).split(); here = q.__file__
    assert q.lets_go(a) and 4 < q.need(a, q.GONE) < 4.4 and not q.lets_go([*a, "--overlap"]) and not q.lets_go([*a, "--rewind", "5"])
    assert q.need(["--workers", "6", "--pool-ckpts", "self", "self"], q.GONE) == q.need(["--workers", "6", "--pool-ckpts", "a.pt", "b.pt"])
    monkeypatch.setenv("ALLEN_CARD_PLAY", "0"); assert not q.lets_go(a); monkeypatch.delenv("ALLEN_CARD_PLAY")
    monkeypatch.setattr(q, "__file__", str(tmp_path / "trainq.py")); assert not q.lets_go(a)
    (tmp_path / "cardplay.py").write_text("def widths(net): pass\n"); assert not q.lets_go(a)  # trainq.py copied into an older folder
    (tmp_path / "cardplay.py").write_text("def let_go(net): pass\n"); assert q.lets_go(a) and not q.lets_go([*a, "--own-router"])  # there the card did not play for a router of its own
    monkeypatch.setattr(q, "__file__", here); assert q.lets_go([*a, "--own-router", "--router-from", "x.pt"])


def test_workers_that_share_what_they_load_need_less(tmp_path, monkeypatch):
    """Measured with 6 workers and 14 bots: 4.4 GB alone each, 3.2 as copies of one process. Only on Linux, and only where the code beside trainq.py does that."""
    monkeypatch.delenv("ALLEN_CREW", raising=False); monkeypatch.setattr(q.sys, "platform", "linux")
    assert q.shares() and 2.9 < q.need(pool(14).split(), q.GONE, q.SHARES) < 3.2 < 4.1 < q.need(pool(14).split(), q.GONE)
    monkeypatch.setenv("ALLEN_CREW", "0"); assert not q.shares(); monkeypatch.delenv("ALLEN_CREW")
    monkeypatch.setattr(q.sys, "platform", "darwin"); assert not q.shares(); monkeypatch.setattr(q.sys, "platform", "linux")
    monkeypatch.setattr(q, "__file__", str(tmp_path / "trainq.py")); assert not q.shares()
    (tmp_path / "parallel_env.py").write_text('ctx = mp.get_context("spawn")\n'); assert not q.shares()  # an older folder


def test_two_big_leagues_never_together(monkeypatch):
    """2026-12-30, 16:00: ST_1 and ST_2, 46 bots each, in 12 GB. The second came 90 s after the first, which had not taken all of its memory."""
    monkeypatch.delenv("ALLEN_QUEUE_GB", raising=False); big, small = q.need(pool(46).split()), q.need(pool(7).split())
    held = {}; monkeypatch.setattr(q, "taken", lambda pid, ps: held.get(pid, 0.0))
    run, me = lambda n: {**ticket(9, "run", since=800.0), "need": n}, lambda n: {**ticket(1), "need": n}
    assert nexts([me(big)], gb=9.2) == [1]
    held[9] = 1.5; assert nexts([run(big), me(big)], gb=9.2 - 1.5) == [] and "take 5.3 more), 6.8 needed" in q.turn(me(big), [run(big), me(big)], {}, 1000.0, (7.7, 3.0))[1]
    held[9] = big; assert nexts([run(big), me(big)], gb=9.2 - big) == [] and nexts([run(big), me(small)], gb=9.2 - big) == []
    for had in (0.0, 1.5, small):  # two with seven bots fit, however far the first one is
        held[9] = had; assert nexts([run(small), me(small)], gb=9.2 - had) == [1]
    held[9] = 1.5; old = {k: v for k, v in run(0).items() if k != "need"}  # a ticket of the first version, and a training without one: their command says it
    assert nexts([old, me(small)], {9: (1, 0.0, "bash xs.sh"), 10: (9, 0.0, pool(46))}, gb=7.7) == [] and nexts([old, me(small)], {9: (1, 0.0, "bash xs.sh"), 10: (9, 0.0, pool(7))}, gb=7.7) == [1]
    held[10] = 1.5; assert nexts([me(small)], {10: (1, 800.0, pool(46))}, gb=7.7) == [] and nexts([me(small)], {10: (1, 800.0, pool(7))}, gb=7.7) == [1]
    c = {**ticket(9, "run", kind="check"), "procs": 4}; held[9] = 0.5; assert nexts([{**c, "need": q.BEFORE_TAKES[4]}, me(small)], gb=6.0) == [] and nexts([c, me(small)], gb=6.0) == [1]  # it measures the opponents, or it is the gate
    held[9] = 1.5; c = {**ticket(2, kind="check"), "before": True}; assert q.turn(c, [run(big), c], {}, 1000.0, (7.8, 3.0))[0] == 2  # 2.5 GB is what the league leaves
    assert abs(q.need(pool(7).replace("--envs 384", "--envs 1536").split()) - small - .58) < .01 and q.need(pool(7).replace("--envs 384", "--envs 256").split()) == small  # TRY_BIG_1
    monkeypatch.setenv("ALLEN_QUEUE_GB", "8"); assert nexts([me(small)], gb=7.9) == [] and nexts([me(small)], gb=8.1, swap=0.0) == [1]


def test_checks_one_at_a_time_beside_the_trainings():
    a, b = ticket(1, kind="check", t=1), ticket(2, kind="check", t=2)
    full = [ticket(8, "run"), ticket(9, "run")]
    assert nexts([*full, a, b]) == [1] and nexts([*full, ticket(3, "run", kind="check", since=900.0), a, b]) == []
    assert [q.turn(a, [a], {}, 0.0, (gb, 3.0))[0] for gb in (5.0, 1.7, 1.0)] == [4, 2, 0]  # fewer processes when memory is short
    a = {**a, "before": True}; assert [q.turn(a, [a], {}, 0.0, x)[0] for x in ((5.0, 3.0), (3.0, 3.0), (2.0, 3.0), (3.0, 0.0), (2.6, 0.0), (999.0, 999.0))] == [4, 2, 0, 2, 0, 4]  # a full swap counts
    assert nexts([ticket(7, "run", kind="check"), ticket(1)]) == [1]  # a check takes no place of a training


def test_a_check_of_a_minute_does_not_wait_for_a_scoring_job():
    """Speed 14: 2026-12-31, W1_3 and four more waited up to 2 hours for score_code"""
    c = lambda pid, state="wait", **k: ticket(pid, state, kind="check", **k)
    score, a, b, other = c(9, "run", since=0.0, total=0), c(1, t=1), c(2, t=2), c(3, t=0, total=0)
    assert nexts([score, a, b], now=q.LONG - 1) == [] and nexts([score, a, b], now=q.LONG + 1) == [1]
    assert nexts([score, other, a, b], now=9999.0) == [1]  # a second scoring job neither goes beside it nor stands in the way
    assert nexts([score, other], now=9999.0) == [] and "R9" in q.turn(other, [score, other], {}, 9999.0, (9.0, 3.0))[1]
    assert nexts([score, c(8, "run", since=9990.0), a], now=9999.0) == [] and nexts([score, c(8, "run", since=0.0), a], now=9999.0) == []  # two, never three
    assert nexts([c(8, "run", since=0.0), a], now=9999.0) == []  # Speed 24: two of trainings filled the memory, and everything took longer
    assert nexts([c(8, "run", since=0.0, total=1), a], now=9999.0) == [1]  # `bfu test` is like a scoring job
    assert nexts([score, a], now=9999.0, gb=1.4) == [] and nexts([{**a, "need": 2.5}], gb=2.4) == [] and nexts([{**a, "need": 2.5}], gb=2.6) == [1]  # the memory still decides


def test_several_checks_at_once_when_nobody_trains(monkeypatch):
    """Speed 26: one after the other, eight checks at the end of gen 1 left three quarters of the PC idle"""
    monkeypatch.setattr(q, "cores", lambda: 16); c = lambda pid, state="wait", **k: ticket(pid, state, kind="check", **k)
    run, a, b, score, big = c(9, "run"), c(1, t=1), c(2, t=2), c(3, t=3, total=0), (99.0, 3.0)
    go = lambda *all_, **k: nexts(list(all_), gb=99.0, now=1000.0, **k)
    assert go(run, a, b) == [1] and go(run, c(8, "run"), c(7, "run"), a) == [1] and go(*[c(9 - i, "run") for i in range(4)], a) == []  # four times four processes are sixteen
    assert go(run, score) == [3] and go(c(9, "run", total=0), a) == [1]  # scoring jobs too
    assert go(ticket(20, "run"), run, a) == [1] and go(ticket(20, "run"), run, c(8, "run"), a) == [] and go(ticket(20, "run"), ticket(21, "run", folder="b"), run, a) == []  # 7 processes a training
    assert go(run, ticket(20, t=0), a) == [20]  # a training that waits needs the memory: no second check
    assert nexts([run, a], gb=1.4) == [] and q.turn(a, [run, a], {}, 10.0, (6.0, 3.0))[0] == 4
    same, other = {**a, "net": "x.pt"}, {**b, "net": "y.pt"}
    assert go({**run, "net": "x.pt"}, same, other) == [2] and go({**run, "net": "x.pt", "folder": "b"}, same, other) == [1]  # the same net and opponents: it waits for the numbers, and holds nobody up
    assert go({**run, "net": "x.pt"}, same) == [] and go(same, other) == [1]


def test_a_scoring_job_on_a_mac_gets_more_processes(monkeypatch):
    """Speed 36: the rounds are the same with any number. A training's own checks stay with 4: gate.py plays others with more"""
    c = lambda pid, state="wait", **k: ticket(pid, state, kind="check", **k); mac, pc = (999.0, 999.0), (9.0, 3.0)
    many = lambda me, *run, free=mac: q.turn(me, [*run, me], {}, 1000.0, free)[0]
    score, last = c(1, total=0), c(2)
    assert many(score) == q.MANY == 8 and many(last) == 4 and many(score, free=pc) == 4 and many({**score, "need": 2.5}) == 4
    monkeypatch.setattr(q, "cores", lambda: 8)  # a Mac of 12
    assert many(last, {**c(9, "run", total=0), "procs": 8}) == 4 and many(score, {**c(9, "run"), "procs": 4}) == 4  # two at once when nothing trains, as before; the second has 4
    from allen_bot import bfu, bfu_there
    monkeypatch.setattr(bfu_there, "queue", lambda: q)
    for on, n in ((True, 8), (False, 4)):
        monkeypatch.setattr(bfu_there, "MAC", on); assert bfu_there.scorers() == n
    assert bfu.SCORE["procs"] == 0 and 'str(c["procs"] or scorers())' in (HERE.parent / "bfu_there.py").read_text(encoding="utf-8")


@unix
def test_the_checks_line_up_by_what_waits_for_them(tmp_path, monkeypatch):
    """By their age in the ticket, so that older copies of trainq.py agree on who is next"""
    monkeypatch.setenv("ALLEN_QUEUE_DIR", str(tmp_path)); ps_ = [subprocess.Popen(["sleep", "30"]) for _ in range(3)]
    try:
        monkeypatch.setattr(q, "turn", lambda *k: (4, "")); monkeypatch.delenv("QUEUE_FIRST", raising=False)
        q.take("check", "score", ps_[0].pid); q.take("check", "before", ps_[1].pid, total=6_000_000); monkeypatch.setenv("QUEUE_FIRST", "1"); q.take("check", "last", ps_[2].pid, total=6_000_000, gb=2.5)
        assert [t["name"] for t in q.tickets(q.processes())] == ["last", "before", "score"] and q.tickets(q.processes())[0]["need"] == 2.5
        old = {t["pid"]: t for t in q.tickets(q.processes())}; q.save({**old[ps_[0].pid], "state": "wait"}); q.first("check", ps_[0].pid); q.first("check", ps_[1].pid); q.first("check", 1)
        now = {t["pid"]: t for t in q.tickets(q.processes())}; assert now[ps_[0].pid]["t"] == old[ps_[0].pid]["t"] - 86400 and now[ps_[1].pid] == old[ps_[1].pid]  # Speed 25: the training is over and its check still waits; one that runs stays as it is
        assert '$QUEUE first check --pid $$' in (HERE.parent / "xs.sh").read_text(encoding="utf-8")
        monkeypatch.setenv("QUEUE_BEFORE", "1"); q.take("check", "opponents", ps_[1].pid, total=6_000_000); t = next(t for t in q.tickets(q.processes()) if t["name"] == "opponents"); assert t["before"] and t["need"] == q.BEFORE_TAKES[4] and t["procs"] == 4
        assert t["net"] == "" and 'QUEUE_BEFORE=1 QUEUE_NET="${INIT:-scratch}" turn check' in (HERE.parent / "xs.sh").read_text(encoding="utf-8")
    finally:
        for p in ps_:
            p.kill()


def test_trainings_without_a_ticket_are_seen():
    ps = {10: (1, 0.0, "bash allen_bot/xs.sh A 8000000"), 11: (10, 0.0, "python -m allen_bot.train_ppo --total 8 --out runs/xs/A --x"), 12: (11, 0.0, "python -m allen_bot.train_ppo --total 8 --out runs/xs/A --x"),
          20: (1, 500.0, "bash old/xs.sh B 1"), 21: (20, 500.0, "/v/bin/python -W ignore -m allen_bot.train_ppo --total 8 --out /r/runs/xs/B"), 22: (20, 0.0, "python -m allen_bot.preflight watch runs/xs/B --pid 21"),
          30: (1, 0.0, "bash -c grep allen_bot.train_ppo x"), 31: (1, 0.0, "vi allen_bot/train_ppo.py")}
    A = ticket(10, "run")
    assert q.strangers(ps, [A]) == [(21, 500.0, "B")] and len(q.strangers(ps, [])) == 2  # with its ticket gone A still counts, once
    c = ticket(3)
    assert nexts([A, c], ps) == [] and nexts([c], {k: v for k, v in ps.items() if k >= 20}) == [3] and nexts([c], {k: v for k, v in ps.items() if k >= 20}, now=550.0) == []


def test_a_halted_training_takes_no_place():
    """The laptop's BG_s4: xs.sh waits for a training that somebody halted with kill -STOP"""
    cmd = "python -m allen_bot.train_ppo --total 8 --out runs/xs/BG_s4"
    ps = {10: (1, 0.0, "bash allen_bot/xs.sh BG_s4 8"), 11: (10, 0.0, q.PAUSED + cmd), 12: (11, 0.0, cmd)}  # 12: a helper of it with the same command
    assert q.strangers(ps, []) == [] and len(q.strangers({11: (1, 0.0, cmd)}, [])) == 1
    a, b = ticket(1, "run"), ticket(2)
    assert nexts([a, b], ps) == [2]


@unix
def test_ps_says_who_is_halted():
    p = subprocess.Popen(["sleep", "30"])
    try:
        assert q.processes()[p.pid][2] == "sleep 30"
        p.send_signal(signal.SIGSTOP); time.sleep(0.2); up, born, cmd = q.processes()[p.pid]
        assert cmd == q.PAUSED + "sleep 30" and up == os.getpid() and abs(born - time.time()) < 60
    finally:
        p.kill(); p.wait()


@pytest.mark.skipif(not Path("/proc/meminfo").exists(), reason="Linux")
def test_memory_is_counted_with_everything_below(full, tmp_path):
    """A shell that starts a Python that takes 60 MB"""
    p = subprocess.Popen(["bash", "-c", f"{sys.executable} -I -c \"x = bytearray(b'1' * 60_000_000); open('{tmp_path}/there', 'w').close(); import time; time.sleep(30)\"; true"])
    try:
        for _ in range(100):
            if (tmp_path / "there").exists(): break
            time.sleep(0.1)
        assert 0.06 < full(p.pid, q.processes()) < 0.1 and full(2 ** 22 + 5, {}) == 0.0
        gb, swap = q.free_gb(); assert 0 < gb < 999 and 0 <= swap < 999
    finally:
        subprocess.run(["pkill", "-P", str(p.pid)]); p.kill()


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
    (tmp_path / "q.py").write_text(HERE.read_text(encoding="utf-8").replace("SETTLE = 90 ", "SETTLE = 0 ").replace("every: float = 5.0", "every: float = 0.1").replace("def strangers(", "def strangers(ps, mine): return []\ndef _unused(").replace("def free_gb(", "def free_gb(): return 99.0, 9.0\ndef _unused2("))
    env = {**os.environ, "ALLEN_QUEUE_DIR": str(tmp_path / "q"), "ALLEN_QUEUE_GB": "0", "ALLEN_QUEUE_SLOTS": "2"}; env.pop("ALLEN_QUEUE", None)
    P = [subprocess.Popen([sys.executable, str(tmp_path / "run.py"), str(tmp_path / "q.py"), n, str(log), "3.0"], env=env) for n in ("a", "dies", "c", "d")]  # 3 s: on a busy machine a run was over before the next had started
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
    t = subprocess.Popen([sys.executable, "-I", str(HERE), "take", "train", "x", "--pid", str(owner.pid), "--total", "5", "--", *pool(46).split()[3:]], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for _ in range(100):
        if list(tmp_path.glob("train-*.json")): break
        time.sleep(0.1)
    s = subprocess.run([sys.executable, "-I", str(HERE)], env=env, capture_output=True, text=True).stdout
    assert "waits    x" in s and ("needed" in s or "still taking its memory" in s) and f"{q.need(pool(46).split(), q.GONE, q.SHARES if q.shares() else q.WORKER):.1f} GB, done in about" in s
    owner.kill(); owner.wait()
    out, err = t.communicate(timeout=30)
    assert t.returncode == 1 and out.strip() == "0" and "x waits (train)" in err and not list(tmp_path.glob("train-*.json"))


def test_status_adds_up_the_work(tmp_path, monkeypatch):
    """One halfway (4M at 5000/s left: 13 min), one that has said nothing yet (8M: 27 min less the 2 since its start), one that waits (6M: 20 min)."""
    d = tmp_path / "runs/xs/R1"; d.mkdir(parents=True); (d / "metrics.jsonl").write_text('{"step": 1, "sps": 1.0}\n{"step": 4000000, "sps": 5000.0}\n')
    now = 10_000.0; T = [dict(kind="train", name=f"R{k}", folder=str(tmp_path), pid=k, born=0.0, t=float(k), total=n, first=False, state=s, since=now - 120) for k, n, s in ((1, 8_000_000, "run"), (2, 8_000_000, "run"), (3, 6_000_000, "wait"))]
    monkeypatch.setattr(q, "processes", dict); monkeypatch.setattr(q, "tickets", lambda ps: list(all_)); monkeypatch.setattr(q, "locked", contextlib.nullcontext); monkeypatch.setattr(q.time, "time", lambda: now); monkeypatch.setattr(q, "free_gb", lambda: (3.0, 1.0))
    all_ = T; s = q.status().splitlines()
    assert " 50%, 5,000/s, done in about 15 min" in s[0] and "GB" not in s[0] and "since 2 min" in s[1] and "6M, 0.0 GB, done in about 36 min; running: R1, R2" in s[2] and s[3] == "work for about 0.6 h more (3.0 GB free)"
    all_ = [{**T[2], "kind": "check"}]; assert q.status().splitlines()[-1] == "nothing trains, the next ones are being checked"
    all_ = []; assert q.status() == "nothing trains and nothing waits: the machine is free"


@unix
def test_off_and_free(tmp_path):
    env = {**os.environ, "ALLEN_QUEUE_DIR": str(tmp_path)}
    r = subprocess.run([sys.executable, "-I", str(HERE), "take", "train", "x", "--pid", "1"], env={**env, "ALLEN_QUEUE": "off"}, capture_output=True, text=True)
    assert r.stdout.strip() == "4" and not list(tmp_path.glob("*.json"))
    env.pop("ALLEN_QUEUE", None)
    assert "work for" in (s := subprocess.run([sys.executable, "-I", str(HERE)], env=env, capture_output=True, text=True).stdout) or "machine is free" in s


def test_the_line_is_played_forward():
    """two at a time and a short trial beside them (Speed 12), then QUEUE_FIRST, then the folder that has fewer; the last checks one after the other; a paused one never ends"""
    x = lambda f, n, state="waits", size=6_000_000, **k: dict(folder=f, name=n, size=size, state=state, **k)
    L = [x("a", "A1", "trains", step=3_000_000, sps=5000), x("b", "B1", "trains", size=9_000_000), x("a", "A2", asked=1), x("a", "A3", asked=2), x("c", "C1", asked=3), x("d", "TRY", size=500_000, asked=9), x("e", "E1", "last check", asked=2), x("e", "E2", "last check", asked=1), x("f", "F", "paused")]
    q.play(L, 0.0, 5000.0)
    e = {y["name"]: y["ends"] for y in L}
    assert e["A1"] == 600 + 90 and e["B1"] == 1800 + 90 and e["TRY"] == 0 + 100 + 90
    assert e["A2"] == 690 + 1200 + 90 and e["C1"] == 1890 + 1200 + 90 and e["A3"] == 1980 + 1200 + 90 and (e["E2"], e["E1"], e["F"]) == (90, 180, None)


@unix
def test_a_check_can_go_first(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLEN_QUEUE_DIR", str(tmp_path)); a, b = (subprocess.Popen(["sleep", "30"]) for _ in range(2))
    try:
        monkeypatch.setattr(q, "turn", lambda me, all_, *k: (4, "") if all_[0]["pid"] == me["pid"] else (0, "later"))
        ps = q.processes(); q.save(dict(kind="check", name="old", folder="x", pid=a.pid, born=ps[a.pid][1], t=time.time() - 5000, total=0, first=False, state="wait", since=0))
        monkeypatch.setenv("QUEUE_FIRST", "1"); assert q.take("check", "new", b.pid) == 4 and q.tickets(ps)[0]["name"] == "new"
    finally:
        a.kill(); b.kill()


def test_a_training_that_warms_up_is_no_measure():
    L = [dict(folder="a", name="A", size=6_000_000, state="trains", step=30_000, sps=450)]
    q.play(L, 0.0, 5000.0)
    assert L[0]["ends"] == 5_970_000 / 5000 + 90


def test_pace_is_the_speed_now(tmp_path):
    """not the mean since the start, which the file has, and which a halt spoils for hours"""
    d = tmp_path / "runs/xs/R1"; d.mkdir(parents=True)
    L = [dict(step=6000 * k, update=k, sps=3000.0, time=float(k + 900 * (k > 50))) for k in range(1, 400)]  # 900 s halted after the 50th
    (d / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in L))
    assert q.pace(d) == (6000 * 399, 6000) and q.pace(tmp_path) == (0, 0)


def test_progress_reads_the_last_line(tmp_path):
    d = tmp_path / "runs/xs/R1"; d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ({"step": 1, "sps": 1.0}, {"step": 2_000_000, "sps": 5000.0}, {"step": 2_000_000, "opp/win": [1]})) + '{"step": 3')
    assert q.pace(d) == (2_000_000, 5000)
