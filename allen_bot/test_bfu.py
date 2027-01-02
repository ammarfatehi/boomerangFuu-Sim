"""bfu: the mistakes of December, planted again, each has to be caught before a training starts"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bfu  # noqa: E402
import bfu_there as there  # noqa: E402

PLAN = dict(name="lam", where="laptop", why="w", title="Shorter credit", about="Does it learn more this way?", steps=20_000_000, test=["--gae-lambda"], pool={"practice": 1},
            arms={"L90": dict(seeds=[7, 8], args="--gae-lambda 0.90"), "L85": dict(seeds=[7, 8], args="--gae-lambda 0.85")})


def plan(**k):
    return bfu.plan_of({**json.loads(json.dumps(PLAN)), **k})


def test_a_plan_is_written_out_and_leaves_nothing_to_the_machine():
    p = plan()
    assert list(p["runs"]) == ["L90_7", "L90_8", "L85_7", "L85_8"]
    r = p["runs"]["L85_8"]
    assert {k: r["env"][k] for k in ("WORKERS", "ENVS", "EPOCHS", "CRITIC_EXTRA", "MB")} == dict(WORKERS=6, ENVS=384, EPOCHS=2, CRITIC_EXTRA=0, MB=1024)  # the three that differ on Linux were forgotten on 12-29
    f = there.flags(r["args"])
    assert f["--gae-lambda"] == "0.85" and f["--seed"] == "8" and f["--lstm"] == "128" and "--shaping-anneal" in f and "--stop-at" not in f
    assert len(r["pool"]) == 7 and sum(r["pool"].values()) == 9.5
    e = there.surroundings(r)
    assert e["POOLW"] == "--pool-weights 2 2 0.5 0.5 0.5 2 2" and len(e["POOL"].split()) == 7 and "~" not in e["POOL"]


def test_settings_of_the_shell_do_not_leak_into_a_run(monkeypatch):
    for k in ("ENT", "ALLEN_NO_SLASH", "LAMBDA", "KL"):
        monkeypatch.setenv(k, "9")
    e = there.surroundings(plan()["runs"]["L90_7"])
    assert e["ENT"] == "0.003" and not {"ALLEN_NO_SLASH", "LAMBDA", "KL"} & set(e)


def test_an_arm_overrules_the_recipe_and_a_start_net_leaves_out_the_annealing():
    p = plan(all=dict(args="--lstm 256", INIT="~/a.pt", drop=["--foresee"]), arms={"A": dict(seeds=[1], args="--lstm 512 --gae-lambda 0.9")}, stop_at=5)
    f = there.flags(p["runs"]["A_1"]["args"])
    assert f["--lstm"] == "512" and f["--stop-at"] == "5" and not {"--foresee", "--shaping-anneal"} & set(f)


@pytest.mark.parametrize("change, say", [
    (dict(why=""), "why"),
    (dict(pool={"mickbot": 0}), "above 0"),
    (dict(where="mac"), "where"),
    (dict(name="../x"), "name"),
    (dict(tets=[]), "tets"),
    (dict(test=[]), "what the test is"),
    (dict(all=dict(EPOCH=2)), "EPOCH"),
    (dict(all=dict(args="--seed 3")), "--seed"),
    (dict(arms={"A": dict(seeds=[1, 1])}), "each once"),
    (dict(score=dict(round=3)), "round"),
])
def test_wrong_plans(change, say):
    with pytest.raises(bfu.Bad, match=re.escape(say)):
        plan(**change)


def test_arms_that_are_the_same_or_differ_in_more_than_the_test():
    bfu.first_look(plan())
    same = plan(arms={"A": dict(seeds=[1]), "B": dict(seeds=[1])})
    with pytest.raises(bfu.Bad, match="exactly the same"):
        bfu.first_look(same)
    odd = plan(arms={"A": dict(seeds=[1], args="--gae-lambda 0.9"), "B": dict(seeds=[1], args="--gae-lambda 0.8 --lstm 64")})
    with pytest.raises(bfu.Bad, match="--lstm: 128 / 64"):
        bfu.first_look(odd)
    knob = plan(arms={"A": dict(seeds=[1], args="--gae-lambda 0.9"), "B": dict(seeds=[1], args="--gae-lambda 0.8", ALLEN_NO_SLASH=1)})
    with pytest.raises(bfu.Bad, match="ALLEN_NO_SLASH"):
        bfu.first_look(knob)


def test_an_arm_can_have_opponents_of_its_own():
    """D273: beside those of [pool], and only when the plan says that this is the test"""
    arms = {"A": dict(seeds=[1]), "B": dict(seeds=[1], pool={"past:laptop:~/x/n.pt": 3})}
    p = plan(arms=arms, test=["--pool"]); a, b = p["runs"]["A_1"]["pool"], p["runs"]["B_1"]["pool"]
    assert len(a) == 7 and b == {**a, "past:laptop:~/x/n.pt": 3} and there.surroundings(p["runs"]["B_1"])["POOLW"].endswith(" 3")
    real = {n: dict(flags={**there.flags(r["args"]), "--pool-ckpts": " ".join(r["pool"]), "--pool-weights": str(r["pool"].values())}) for n, r in p["runs"].items()}  # as the machine says it
    assert bfu.compare(p, real) and "--pool-ckpts" not in "".join(bfu.compare(p, real))
    assert "n.pt*3" in "".join(bfu.compare(p, {n: dict(flags=there.flags(r["args"])) for n, r in p["runs"].items()}))
    assert there.not_the_test(["--pool"], ["--pool-ckpts", "--pool-weights", "--snapshot-max"]) == [] and there.not_the_test(["--pool"], ["--pool-ckpts", "--lr"]) == ["--lr"] and there.not_the_test(["--lr"], ["--pool-ckpts"]) == ["--pool-ckpts"]
    for bad in (dict(arms=arms), dict(arms={**arms, "B": dict(seeds=[1])}, test=["--pool"]), dict(arms={**arms, "B": dict(seeds=[1], pool={"juker": 0})}, test=["--pool"])):
        with pytest.raises(bfu.Bad):
            q = plan(**bad); bfu.first_look(q)


def test_a_training_that_did_not_take_a_setting_over():
    a = {"--gae-lambda": .85, "--menu": True, "--lstm": 128, "--pool-weights": [2.0, .5], "--lr": 3e-4}
    assert there.not_as_asked({"--gae-lambda": "0.85", "--menu": "", "--lstm": "128", "--pool-weights": "2 0.5", "--lr": "3e-4", "--seed": "3"}, a) == []
    assert there.not_as_asked({"--gae-lambda": "0.90"}, a) == ["--gae-lambda: asked for 0.90, got 0.85"]
    assert there.not_as_asked({"--pool-weights": "1 1"}, a) and there.not_as_asked({"--menu": ""}, {"--menu": False})


def test_a_plan_that_goes_on_keeps_what_its_finished_runs_had():
    """2027-01-02: between the two halves of plan portal the league and its shares changed"""
    run = lambda arm, seed, foes, *more, **env: dict(arm=arm, seed=seed, env={"INIT": "laptop:~/a.pt", **env}, pool={f"~/.bfu/league/{k}.pt": 1.0 for k in foes}, args=["--menu", *more, "--seed", str(seed)])
    was = dict(steps=5_000_000, stop_at=None, runs={"OLD_1": run("OLD", 1, "ab", "--pool-keep", "7", "0.5", ALLEN_X="0"), "NEW_1": run("NEW", 1, "ab", "--pool-keep", "7", "0.5", ALLEN_X="1")})
    now = lambda **k: dict(dict(steps=5_000_000, stop_at=None, runs={f"{a}_{s}": run(a, s, "abc", "--pool-split", "1", "2", ALLEN_X=x) for a, x in (("OLD", 0), ("NEW", 1), ("THIRD", 2)) for s in (1, 2)}), **k)
    p = now(); assert bfu.as_it_was(p, was, ["OLD_1"]) == ["--pool-keep", "--pool-split", "its opponents"]
    assert p["runs"]["NEW_1"] == was["runs"]["NEW_1"] and p["runs"]["NEW_2"]["pool"] == was["runs"]["NEW_1"]["pool"] and p["runs"]["NEW_2"]["args"] == ["--menu", "--pool-keep", "7", "0.5", "--seed", "2"] and p["runs"]["NEW_2"]["env"]["ALLEN_X"] == "1"
    assert len(p["runs"]["THIRD_1"]["pool"]) == 3  # a new arm is not touched: compare() refuses it, for its opponents
    assert bfu.as_it_was(p, {**was, "runs": dict(p["runs"])}, ["OLD_1"]) == []
    with pytest.raises(bfu.Bad, match="cannot be compared"): bfu.as_it_was(now(steps=8_000_000), was, ["OLD_1"])


def test_linux_on_a_full_drive_is_left_alone(monkeypatch):
    """2027-01-02: each look of `bfu status` started it again on a disk it could not write to"""
    ran = []; monkeypatch.setattr(bfu.os, "name", "nt"); monkeypatch.setattr(bfu, "Path", lambda d: type("D", (), dict(drive=d[:2], glob=lambda s, q: iter([q] if d[0] == "D" else [])))())
    monkeypatch.setattr(bfu.subprocess, "run", lambda c, **k: ran.append(c[0]) or subprocess.CompletedProcess(c, 0, b"", b"")); room = {}
    monkeypatch.setattr(bfu.shutil, "disk_usage", lambda d: type("U", (), dict(free=room[d.drive]))())
    room["D:"] = 3e7
    with pytest.raises(bfu.Bad, match="drive D: is full"): bfu.on("pc", "true")
    assert not ran; bfu.on("laptop", "true"); assert ran == ["ssh"]
    room["D:"] = 132e9; bfu.on("pc", "true"); assert ran == ["ssh", "wsl.exe"]


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A training machine out of folders: nothing of the real one is seen"""
    monkeypatch.setattr(there, "SRC", tmp_path / "src")
    monkeypatch.setattr(there, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(there, "HOME", tmp_path)
    q = there.queue()
    ps = {}
    monkeypatch.setattr(q, "processes", lambda: ps)
    monkeypatch.setattr(q, "tickets", lambda ps: tickets)
    monkeypatch.setattr(q, "DIR", tmp_path / "queue", raising=False)
    monkeypatch.setattr(q, "free_gb", lambda: (8.0, 0.0))
    import contextlib
    monkeypatch.setattr(q, "locked", contextlib.nullcontext)
    monkeypatch.setattr(there, "queue", lambda: q)
    monkeypatch.setattr(there, "players", lambda: 0)
    tickets = []

    def run(folder, name, step=0, age=0.0, pid=0, **files):
        d = tmp_path / "src" / folder / "runs/xs" / name
        d.mkdir(parents=True)
        (d / "manifest.txt").write_text("x")
        if step:
            (d / "metrics.jsonl").write_text(json.dumps({"step": step, "sps": 1000.0}) + "\n")
        for k, v in files.items():
            (d / k.replace("__", ".")).write_text(v)
        for f in d.iterdir():
            os.utime(f, (time.time() - age,) * 2)
        if pid:
            ps[pid] = (1, time.time() - 1000, f"bash allen_bot/xs.sh {name} 20000000")
            ps[pid + 1] = (pid, time.time() - 1000, f"python -m allen_bot.train_ppo --total 20000000 --stop-at 6000000 --out runs/xs/{name}")
            tickets.append(dict(kind="train", state="run", name=name, folder=str(tmp_path / "src" / folder), total=20_000_000, since=time.time() - 1000, pid=pid, t=0, first=False))
    return run


def test_report_finds_what_died_and_what_does_not_move(machine):
    machine("bfu-a", "GO_1", step=2_000_000, pid=100)
    machine("bfu-a", "STUCK_1", step=1_000_000, age=900, pid=200)
    machine("bfu-b", "DEAD_1", step=500_000, age=100, train__log="fine\nRuntimeError: out of memory\n")
    machine("bfu-b", "DONE_1", step=6_000_000, age=100, final__pt="x")
    machine("bfu-b", "WATCH_1", step=6_000_000, age=100, STOPPED__txt="preflight: frozen")
    machine("bfu-b", "WORSE_1", step=2_000_000, age=100, STOPPED__txt="clearly worse at 2.0M: wins 57.1%")  # a result, no trouble
    machine("bfu-b", "TRY_LOOK_1", age=100, train__log="everything fits together\n")  # it only looked, nothing died
    machine("bfu-b", "OLD_1", age=3 * 86400, train__log="Error")
    r = there.report()
    go = next(x for x in r["runs"] if x["name"] == "GO_1")
    assert (go["step"], go["total"], round((go["ends"] - time.time() - 90) / 60)) == (2_000_000, 6_000_000, 67)  # up to its stop, not its schedule
    look = "\n".join(r["look"])
    assert "STUCK_1 (bfu-a) has not moved for 15 min" in look and "DEAD_1 (bfu-b) died: RuntimeError: out of memory" in look and "WATCH_1 (bfu-b) stopped by its checks: preflight: frozen" in look
    assert "LOOK_1" not in look and "GO_1" not in look and "OLD_1" not in look and "DONE_1" not in look
    assert "WORSE_1" not in look and "ended early, on purpose: WORSE_1 clearly worse at 2.0M" in bfu.show("pc", r, 24)
    assert {x["name"] for x in r["ended"] if x["ok"]} == {"DONE_1", "WORSE_1"}
    assert "DEAD_1" in bfu.show("pc", r, 24)


def test_a_plan_knows_its_runs_speed_and_end(machine, monkeypatch):
    """what the page and the status show is worked out here, once"""
    machine("bfu-p", "A_1", step=6_000_000, age=100, final__pt="x")
    machine("bfu-p", "A_2", step=2_000_000, pid=100)
    f = there.SRC / "bfu-p/runs/xs/A_2/metrics.jsonl"
    f.write_text(json.dumps({"step": 2_000_000, "sps": 1000.0, "opp/win": [None, .5, 1.0]}) + "\n")  # one he has not met yet
    machine("bfu-x", "HALT_1", step=1_000_000, pid=300)
    q = there.queue()
    ps = q.processes()
    ps[301] = (*ps[301][:2], q.PAUSED + ps[301][2])
    ps[50] = (1, 5.0, "python bfu_there.py run plan.json")
    there.save(there.RUNS / "p.json", dict(name="p", state="runs", say="", pid=50, born=5.0, stop_at=6_000_000, steps=20_000_000, score=dict(vs="a,b", rounds=100), arms=["A"],
                                           runs={"A_1": dict(arm="A", state="done"), "A_2": dict(arm="A", state="in line"), "A_3": dict(arm="A", state="in line")}))
    r = there.report()
    p, now = r["plans"][0], time.time()
    assert {n: x["state"] for n, x in p["now"].items()} == dict(A_1="done", A_2="trains", A_3="waits") and p["size"] == 6_000_000 and p["now"]["A_2"]["win"] == 75
    assert r["speed"] == p["now"]["A_2"]["sps"] == 1000 and next(x for x in r["runs"] if x["name"] == "HALT_1")["sps"] == 0  # a halted one makes no speed
    usual = there.load(there.RUNS / "machine/speed.json")["sps"]
    assert p["now"]["A_3"]["ends"] - now == pytest.approx(90 + 6e6 / usual, abs=5)  # one place is free
    assert p["ends"] == pytest.approx(max(x["ends"] for x in p["now"].values() if x["ends"]) + 60) and r["ends"] == p["ends"]  # 2 x 100 x 3 rounds, 10 a second


def test_how_busy_a_machine_is(tmp_path, monkeypatch):
    f, now, T, G = tmp_path / "machine/use.json", [1000.0], [(100, 1000)], [50]
    monkeypatch.setattr(there.time, "time", lambda: now[0])
    monkeypatch.setattr(there, "ticks", lambda: T[0])
    monkeypatch.setattr(there, "gpu", lambda: G[0])

    def sleep(s):
        now[0], T[0] = now[0] + s, (T[0][0] + 50, T[0][1] + 100)
    monkeypatch.setattr(there.time, "sleep", sleep)
    assert there.busy(f) == dict(cpu=50, gpu=50)  # the first look ever: over a second
    now[0], T[0], G[0] = 1061, (1050, 2100), 80
    assert there.busy(f) == dict(cpu=86, gpu=60)  # since the first look: 950 of 1100
    now[0], T[0] = 1100, (5, 10)  # started anew
    assert there.busy(f)["cpu"] == 50


def test_the_real_numbers_of_this_machine():
    a = there.ticks()
    assert a and 0 < a[0] < a[1]
    m = there.memory()
    assert m is None if os.name == "nt" else 0 < m[0] < m[1] < 2000


def test_report_says_when_a_runner_is_gone(machine):
    there.save(there.RUNS / "lam.json", dict(name="lam", state="runs", say="4 runs", pid=99999, born=1, runs={}))
    there.save(there.RUNS / "old.json", dict(name="old", state="done", say="", pid=99999, born=1, runs={}))
    look = there.report()["look"]
    assert len(look) == 1 and "plan lam: its runner is gone" in look[0]


@pytest.mark.skipif(os.name == "nt", reason="ends processes of the training machines")
def test_stop_ends_the_plan_and_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(there, "RUNS", tmp_path)
    other = subprocess.Popen(["sleep", "60"])
    mine = subprocess.Popen(["bash", "-c", "sleep 61 & sleep 62; true"], start_new_session=True)
    try:
        time.sleep(.5)
        ps = there.queue().processes()
        kids = there.below(mine.pid, ps)
        assert len(kids) == 2
        there.save(tmp_path / "lam.json", dict(name="lam", state="runs", say="", pid=mine.pid, born=ps[mine.pid][1]))
        assert there.stop("lam") == "stopped lam: 3 processes"
        mine.wait(5)
        time.sleep(.3)
        assert other.poll() is None and not set(kids) & {p for p, (_, _, c) in there.queue().processes().items() if "sleep" in c}
        assert there.load(tmp_path / "lam.json")["say"] == "stopped by hand" and "does not run" in there.stop("lam")
    finally:
        other.kill()
        mine.kill()


@pytest.mark.skipif(os.name == "nt", reason="halts processes of the training machines")
def test_a_game_halts_what_trains_and_only_that_goes_on(tmp_path, monkeypatch):
    (tmp_path / "allen_bot").mkdir()
    (tmp_path / "allen_bot/train_ppo.py").write_text("import time; time.sleep(60)")
    go = lambda: subprocess.Popen([sys.executable, "-m", "allen_bot.train_ppo", "--total", "1", "--out", "x"], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path)})
    runs, long_halted = go(), go()
    mine = {runs.pid, long_halted.pid}
    q = there.queue()
    real = q.processes
    monkeypatch.setattr(q, "processes", lambda: {p: x for p, x in real().items() if p in mine})  # nobody else's
    monkeypatch.setattr(there, "queue", lambda: q)
    monkeypatch.setattr(there, "RUNS", tmp_path / "r")
    monkeypatch.setattr(there, "empty", lambda: False)
    halted = lambda p: real()[p][2].startswith(q.PAUSED)
    try:
        time.sleep(.5)
        os.kill(long_halted.pid, 19 if sys.platform != "darwin" else 17)
        time.sleep(.3)
        assert there.pause() == [runs.pid]
        time.sleep(.3)
        assert halted(runs.pid) and halted(long_halted.pid)
        assert there.pause() == []  # asked twice: still knows whom to wake
        assert there.resume() == 1
        time.sleep(.3)
        assert not halted(runs.pid) and halted(long_halted.pid)
    finally:
        runs.kill()
        long_halted.kill()


def exam(**nets):
    return {f"{n} vs {o}": dict(win=w / 100, rounds=480, first=9900000) for n, v in nets.items() for o, w in zip(("Ammar", "Chiraag", "Ian"), v)}


def test_judge_words_and_refusals():
    S = exam(A_1=(65, 60, 70), A_2=(66, 62, 69), B_1=(80, 75, 82), B_2=(78, 77, 84), C_1=(66, 61, 70))
    assert "BETTER: B is +14.0" in bfu.table(S, {"A": ["A_1", "A_2"], "B": ["B_1", "B_2"]})
    assert "WORSE: A" in bfu.table(S, {"B": ["B_1", "B_2"], "A": ["A_1", "A_2"]})
    t = bfu.table(S, {"A": ["A_1"], "C": ["C_1"]})
    assert "CAN'T TELL: C is +0.7" in t and "runs of each" in t
    with pytest.raises(bfu.Bad, match="no scores of X_1"):
        bfu.table(S, {"A": ["A_1"], "X": ["X_1"]})
    S["C_1 vs Ian"]["first"] = 1
    with pytest.raises(bfu.Bad, match="not the same rounds"):
        bfu.table(S, {"A": ["A_1"], "C": ["C_1"]})
    del S["C_1 vs Ian"]
    with pytest.raises(bfu.Bad, match="not the same exam"):
        bfu.table(S, {"A": ["A_1"], "C": ["C_1"]})


def test_against_bots_of_the_league_the_runs_say_how_much_is_luck():
    """bigbatch (D288): 8.6 points between arms whose own runs lie 13 apart were called "worse, margin 5.0" """
    S = {f"{n} vs {o}": {"win": w / 100, "rounds": 240, "first": 0} for n, ws in dict(A_1=50.8, A_2=63.0, A_3=49.9, B_1=38.6, B_2=51.7, B_3=47.7).items() for o, w in zip(("SK_117", "RW_49", "RR_1"), (ws - 9, ws, ws + 9))}
    arms = {x: [f"{x}_{i}" for i in (1, 2, 3)] for x in "AB"}
    assert "CAN'T TELL: B is -8.6" in bfu.table(S, arms)
    same = {k: {**v, "win": {"A": .60, "B": .40}[k[0]]} for k, v in S.items()}
    assert "WORSE: B is -20.0" in bfu.table(same, arms)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_the_margin_is_honest(n):
    """Pairs of arms without a gap get "can't tell" 19 times of 20, whether this test's nets scatter as in December or half as much again"""
    rng = random.Random(n)

    def arm(sd, base=65.0):
        out = []
        for _ in range(n):
            skill = rng.gauss(base, sd)
            out.append({o: (sum(rng.random() < skill / 100 for _ in range(480)) / 480, 480) for o in "abc"})
        return out
    tries = 400
    wrong = sum(abs(g) > e for g, e in (bfu.verdict(arm(bfu.LUCK), arm(bfu.LUCK)) for _ in range(tries))) / tries
    assert wrong < .085, wrong  # .05 and its own luck
    seen = sum(g > e for g, e in (bfu.verdict(arm(bfu.LUCK), arm(bfu.LUCK, 65 + 10)) for _ in range(tries))) / tries
    assert seen > (.8 if n == 1 else .97)


def test_log_numbers_are_given_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BFU_RUNS", str(tmp_path))
    monkeypatch.setattr(bfu, "git", lambda *a: "## D263 (2026-12-30): x\n" if a[0] == "show" else "")
    monkeypatch.setattr(bfu, "HERE", tmp_path)
    (tmp_path / "DESIGN_LOG.md").write_text("## D12: old\n")
    for t in ("one", "two"):
        assert bfu.main(["log", t]) == 0
    assert re.findall(r"## (D\d+) .*: (\w+)", capsys.readouterr().out) == [("D264", "one"), ("D265", "two")]


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="xs.sh runs on the training machines")
def test_xs_by_hand_says_how_it_is_done():
    root = Path(there.__file__).resolve().parents[1]
    e = {k: v for k, v in os.environ.items() if k not in ("BFU_START", "ALLEN_BY_HAND")}
    r = subprocess.run(["bash", "allen_bot/xs.sh", "T_hand", "1000"], cwd=root, env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode == 4 and "bfu start" in r.stderr and not (root / "runs/xs/T_hand").exists()


def test_every_command_has_its_help_and_is_in_the_guide():
    guide = (bfu.HERE / "TOOLS.md")
    for c in ("start", "status", "wait", "stop", "judge", "play", "add", "game", "speedup", "league", "style", "log"):
        assert f"bfu {c}" in bfu.HELP[c] and f"bfu {c}" in bfu.__doc__
        assert not guide.exists() or f"bfu {c}" in guide.read_text(encoding="utf-8")


def test_a_bot_goes_into_the_list_once_and_the_first_stays(tmp_path, monkeypatch):
    import bfu_play as P
    monkeypatch.setattr(P.Path, "home", lambda: tmp_path)
    (tmp_path / ".bfu").mkdir()
    ids = lambda: [b["id"] for b in json.loads((tmp_path / ".bfu/bots.json").read_text())["bots"]]
    for e, top in (("best", True), ("sub-ian", False), ("edge", True), ("sub-ian", False)):
        P.register(dict(id=e, name=e, spec="x:y"), top)
    assert ids() == ["edge", "best", "sub-ian"] and (tmp_path / ".bfu/bots.json.bak-bfu").exists()


def test_the_game_says_which_commit_it_is_and_what_it_lacks(monkeypatch):
    import bfu_play as P
    said = {"commit": ""}
    monkeypatch.setattr(bfu, "on", lambda *a, **k: subprocess.CompletedProcess([], 0, said["commit"].encode(), b""))
    git = bfu.git
    monkeypatch.setattr(bfu, "git", lambda *a: "" if a[0] == "fetch" else git(*a))
    assert "does not say" in P.behind(bfu)[1] and P.behind(bfu)[2]
    said["commit"] = "79b28b4\n"  # the version that stood on the laptop from Dec 23 to 31, without fast forward
    has, line, lack = P.behind(bfu)
    assert has == "79b28b4" and "behind" in line and any(x.startswith("8ce145f") for x in lack)
    said["commit"] = git("rev-parse", "--short", "origin/main")
    assert P.behind(bfu)[2] == []


def test_style_takes_what_is_finished_and_not_yet_looked_at(monkeypatch, capsys):
    import json
    runs = {n: {"env": {"INIT": f"/x/{n}.pt"}} for n in ("OLD_1", "RIPE_1", "YOUNG_1")}; asked = []
    def on(m, cmd, **k):
        if "plan.json" in cmd: return json.dumps({"runs": runs})
        if "ls -d" in cmd: return "runs/xs/OLD_1/final.pt\nruns/xs/RIPE_1/final.pt\nout/style_OLD_1.json\n"
        asked.append(cmd); return "PICK x"
    monkeypatch.setattr(bfu, "on", on); monkeypatch.setattr(bfu, "text", lambda x: x); monkeypatch.setattr(bfu, "find_plan", lambda n: ("pc", None))
    assert bfu.style(type("A", (), {"plan": "p", "procs": 10})) == 0 and len(asked) == 1 and "style_RIPE_1" in asked[0] and "[ 10 = 0 ] || P=10" in asked[0]
    assert "1 to look at now, 1 looked at before, 1 still in training" in capsys.readouterr().out
    import threading  # Speed 27: several stand in the line at once, and what they say comes in the order of the plan
    runs.clear(); runs.update({f"R{i}_1": {"env": {"INIT": f"/x/P{i}.pt"}} for i in range(4)}); together = threading.Barrier(4, timeout=20)

    def on(m, cmd, **k):
        if "plan.json" in cmd: return json.dumps({"runs": runs})
        if "ls -d" in cmd: return "".join(f"runs/xs/{n}/final.pt\n" for n in runs)
        together.wait(); n = next(n for n in runs if f"style_{n}" in cmd)
        if n == "R2_1": raise bfu.Bad("gone")
        return f"PICK {n}"
    monkeypatch.setattr(bfu, "on", on)
    with pytest.raises(bfu.Bad, match="1 of 4 could not be measured"): bfu.style(type("A", (), {"plan": "p", "procs": 0}))
    said = capsys.readouterr().out; assert [said.index(x) for x in ("PICK R0_1", "PICK R1_1", "not measured: gone", "PICK R3_1")] == sorted(said.index(x) for x in ("PICK R0_1", "PICK R1_1", "not measured: gone", "PICK R3_1"))


def test_judges_of_the_league_can_be_kept_out_of_the_training():
    d = dict(name="lea", where="pc", why="w", title="Judges", about="Who may train", steps=1_000_000, pool={"league": 1}, arms={"A": {"seeds": [1]}})
    names = lambda x: [k for k in bfu.plan_of(x)["runs"]["A_1"]["pool"]]
    every = names(d); two = [k[len("past:~/.bfu/league/"):-3] for k in every[-2:]]; d["pool"] = {"league": 1, "without": two[::-1]}; some = names(d)  # whoever is in it today
    assert [k for k in every if k not in some] == every[-2:] and len(some) == len(every) - 2
    for bad in (["NOBODY"], two[0]):
        with pytest.raises(bfu.Bad, match="without"):
            bfu.plan_of({**d, "pool": {"league": 1, "without": bad}})


def test_two_seeds_first_and_more_only_when_it_is_close():
    arms = lambda *s: {k: dict(seeds=list(s), args=v["args"]) for k, v in PLAN["arms"].items()}
    two = plan(); had = dict.fromkeys(two["runs"], {}); bfu.few_seeds(two, None)
    three = plan(arms=arms(7, 8, 9))
    with pytest.raises(bfu.Bad, match="starts with 2"):
        bfu.few_seeds(three, None)
    with pytest.raises(bfu.Bad, match="starts with 2"):  # a reason does not help a new test
        bfu.few_seeds(plan(arms=arms(7, 8, 9), more="this one is really very important"), None)
    with pytest.raises(bfu.Bad, match="more ="):
        bfu.few_seeds(three, had)
    bfu.few_seeds(plan(arms=arms(7, 8, 9, 10, 11), more="L85 +5.1, margin 8.0, decides the recipe"), had)
    with pytest.raises(bfu.Bad, match="5 an arm at most"):
        bfu.few_seeds(plan(arms=arms(*range(6)), more="L85 +5.1, margin 8.0, decides the recipe"), had)
    bfu.few_seeds(three, dict.fromkeys(three["runs"], {}))  # a plan of before the rule goes on where it broke off


def test_the_best_of_several_goes_on_alone(tmp_path, monkeypatch):
    one = dict(arms={"A": dict(seeds=[1, 2, 3])}, test=[], keep_best_at=3_000_000)
    p = plan(**one); bfu.few_seeds(p, None)
    for bad in (dict(keep_best_at=2_500_000), dict(keep_best_at=20_000_000), dict(arms={"A": dict(seeds=[1])}), dict(arms=PLAN["arms"], test=PLAN["test"])):
        with pytest.raises(bfu.Bad, match="keep_best_at"):
            plan(**{**one, **bad})
    big = plan(arms={"A": dict(seeds=[1])}, test=[]); big["runs"]["A_1"]["pool"] = {f"past:x{i}.pt": 1 for i in range(30)}
    with pytest.raises(bfu.Bad, match="starts 3"):
        bfu.few_seeds(big, None)
    bfu.few_seeds({**big, "more": "it only repeats an older one"}, None)
    assert there.best_seen({"A_1": dict(win=60, far=4), "A_2": dict(win=25, far=50), "A_3": dict(win=20, far=30)}) == "A_2"
    for bad in (dict(keep_best=3), dict(keep_best=0), dict(keep_best=2, keep_best_at=None)):
        with pytest.raises(bfu.Bad, match="keep_best"):
            plan(**{**one, **bad})
    # the runner: three to 3M, then A_2 alone from where it was, and a second start of the plan does not choose again
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(there, "RUNS", tmp_path / "r"); monkeypatch.setattr(there.time, "sleep", lambda s: None); (tmp_path / "out").mkdir()
    went = []

    def go(self, n, r, total, **more):
        went.append((n, there.flags(r["args"]).get("--stop-at"), more))
        d = tmp_path / "runs/xs" / n; d.mkdir(parents=True, exist_ok=True); (d / "final.pt").write_text("x")
        return subprocess.Popen([sys.executable, "-c", ""])

    def boxes(cmd, **k):
        (tmp_path / "out/early.json").write_text(json.dumps(dict(nets={x: dict(win=w, share=dict(bounce=b, recall=b)) for x, w, b in zip([c for c in cmd if c.endswith("final.pt")], (60, 25, 20), (2, 25, 15))})))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    for k, f in dict(go=go, look=lambda s, w: "", trials=lambda s, w: "", score=lambda s: "").items():
        monkeypatch.setattr(there.Runner, k, f)
    monkeypatch.setattr(there, "asked", lambda p: {n: dict(missing=[], error="", flags={}) for n in p["runs"]}); monkeypatch.setattr(there.subprocess, "run", boxes)
    monkeypatch.setattr(there, "queue", lambda: type("Q", (), dict(processes=staticmethod(lambda: {os.getpid(): (1, 0.0, "x")})))); q = {**json.loads(json.dumps(p)), "cut": False}
    r = there.Runner(q); assert r.run() == 0
    assert [x[:2] for x in went] == [("A_1", "3000000"), ("A_2", "3000000"), ("A_3", "3000000"), ("A_2", None)] and went[-1][2] == {"RESUME": "1"} and went[0][2] == {"GATE_LATER": "1"}
    assert {n: x["state"] for n, x in r.s["runs"].items()} == dict(A_1="cut", A_2="done", A_3="cut") and "not the best of 3" in r.s["runs"]["A_1"]["why"] and (tmp_path / "runs/xs/A_2/first.pt").exists()
    went.clear(); assert there.Runner(q).run() == 0 and not went
    for x in ("runs", "out"):  # keep_best = 2: the best two go on
        shutil.rmtree(tmp_path / x)
    (tmp_path / "out").mkdir(); r = there.Runner({**json.loads(json.dumps(plan(**one, keep_best=2))), "cut": False}); assert r.run() == 0
    assert [x[0] for x in went[3:]] == ["A_1", "A_2"] and all(x[1:] == (None, {"RESUME": "1"}) for x in went[3:]) and {n: x["state"] for n, x in r.s["runs"].items()} == dict(A_1="done", A_2="done", A_3="cut")
    for x in ("runs", "out"):  # A_2 died on its way to 3M: only it starts again, from its save
        shutil.rmtree(tmp_path / x)
    (tmp_path / "out").mkdir(); went.clear()
    for n, f in (("A_1", "final.pt"), ("A_2", "resume.pt"), ("A_3", "final.pt")):
        (tmp_path / "runs/xs" / n).mkdir(parents=True); (tmp_path / "runs/xs" / n / f).write_text("x")
    assert there.Runner(q).run() == 0 and went[0] == ("A_2", "3000000", {"GATE_LATER": "1", "RESUME": "1"}) and [x[0] for x in went] == ["A_2", "A_2"]


def test_a_run_goes_on_from_elsewhere_only_if_its_state_is_there(tmp_path, monkeypatch):
    p = plan(all={"RESUME": 1}); assert there.surroundings(p["runs"]["L90_7"])["RESUME"] == "1"
    monkeypatch.setenv("RESUME", "1"); assert "RESUME" not in there.surroundings(plan()["runs"]["L90_7"])
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(there, "RUNS", tmp_path / "r"); (tmp_path / "out").mkdir(); looked = []
    monkeypatch.setattr(there, "asked", lambda p: {n: dict(missing=[], error="", flags={}) for n in p["runs"]}); monkeypatch.setattr(there.Runner, "look", lambda s, w: looked.append(1) or "stop here")
    monkeypatch.setattr(there, "queue", lambda: type("Q", (), dict(processes=staticmethod(lambda: {os.getpid(): (1, 0.0, "x")})))); q = {**json.loads(json.dumps(p)), "cut": False}
    r = there.Runner(q); assert r.run() != 0 and "resume.pt" in r.s["say"] and not looked
    for n in q["runs"]:
        (tmp_path / "runs/xs" / n).mkdir(parents=True); (tmp_path / "runs/xs" / n / "resume.pt").write_text("x")
    there.Runner(q).run(); assert looked


def test_too_many_games_for_the_pc_are_refused():
    with pytest.raises(bfu.Bad, match="12 GB"):
        plan(where="pc", all={"ENVS": 1536})
    assert plan(where="laptop", all={"ENVS": 1536})["runs"]["L90_7"]["env"]["ENVS"] == 1536


def test_a_big_net_from_nothing_says_its_whole_size():
    d = dict(name="big", where="laptop", why="w", title="Big net", about="How big it is", steps=5_000_000, pool={"practice": 1}, all={"args": "--lstm 384"}, arms={"A": {"seeds": [1]}})
    with pytest.raises(bfu.Bad, match="768 64 128 2"):
        bfu.plan_of(d)
    bfu.plan_of({**d, "all": {"args": "--lstm 384 --arch 768 64 128 2"}})
    bfu.plan_of({**d, "all": {"args": "--lstm 384", "INIT": "laptop:~/x/PC_s55w.pt"}})  # as wide as the net it goes on from


def test_the_shares_stand_in_one_place(tmp_path):
    """D327. Allen, 2027-01-02: "I thought we changed this practice distribution. Did you not get the update? This should be centralized in the right place" """
    L = bfu._league(); d = dict(name="lea", where="pc", why="w", title="Judges", about="Who may train", steps=1_000_000, pool={"league": 1}, arms={"A": {"seeds": [1]}})
    args = lambda x: there.flags(bfu.plan_of(x)["runs"]["A_1"]["args"])
    a, m = args(d), args({**d, "metas": True, "arms": {"A": {"seeds": [1], "INIT": "laptop:~/a.pt", "title": "Some meta bot"}}})
    assert a["--pool-split"].split() == L.shares("flagship") and m["--pool-split"].split() == L.shares("meta") and "--pool-live" in a and "--pool-live" in m
    flags = sum(x["kind"] == "flagship" for x in L.read().values())
    assert a["--pool-groups"].split() == ["7", str(len(L.strong()))] and m["--pool-groups"].split() == ["7", str(flags)]
    for typed in ("--pool-live --pool-split 0.35 0.4 0.15 0.1", "--pool-live --pool-keep 7 0.5"):  # an old number in a plan
        with pytest.raises(bfu.Bad, match="league.toml"): bfu.plan_of({**d, "all": {"args": typed}})
    with pytest.raises(bfu.Bad, match="NO_SHARE"): bfu.plan_of({**d, "all": {"args": "--pool-live", "NO_SHARE": "1"}})
    r = bfu.plan_of({**d, "all": {"args": "--pool-live", "NO_SHARE": "win rates decide alone"}})["runs"]["A_1"]
    assert "--pool-split" not in r["args"] and "--pool-live" in r["args"] and "NO_SHARE" not in r["env"] and len(r["pool"]) > 50
    f = tmp_path / "l.toml"; f.write_text("[shares.meta]\npractice = 0.3\nstrong = 0.5\nrest = 0.1\nslipping = 0.2\n")
    for k in ("meta", "flagship"):
        with pytest.raises(ValueError, match="together 1"): L.shares(k, f)
    for n in ("gen3pc", "gen3lap", "gen3pc2", "gen3lap2"):  # every generation by the same rule
        for x in bfu.read_plan(Path(bfu.__file__).parent / f"plans/{n}.toml")["runs"].values(): assert there.flags(x["args"])["--pool-split"].split() == L.shares("meta") and f"past:{L.AT}/L300_300.pt" in x["pool"]


def test_four_groups_of_opponents_are_sorted_and_counted():
    """D303, row 215"""
    d = dict(name="spl", where="pc", why="w", title="Four groups", about="Who gets how much time", steps=1_000_000, pool={"league": 1}, test=["--pool-keep", "--pool-split"], all={"args": "--pool-live"},
             arms={"OLD": {"seeds": [1], "args": "--pool-keep 7 0.5"}, "NEW": {"seeds": [1], "args": "--pool-split 0.35 0.35 0.2 0.1"}})
    r = bfu.plan_of(d)["runs"]; L = bfu._league(); a, b = r["OLD_1"], r["NEW_1"]; pool = list(b["pool"]); i = b["args"].index("--pool-groups"); n, m = map(int, b["args"][i + 1:i + 3])
    assert sorted(pool) == sorted(a["pool"]) and "--pool-groups" not in a["args"] and pool[:7] == list(bfu.PRACTICE) and n == 7
    all_ = L.read(); newest = max(x.get("gen", 0) for x in all_.values()); strong = {k[len("past:~/.bfu/league/"):-3] for k in pool[7:7 + m]}
    assert strong == {k[len("past:~/.bfu/league/"):-3] for k in L.strong()} and {k for k, x in all_.items() if x["kind"] == "flagship" or x.get("gen", 0) == newest and x.get("at", 0) == max(y.get("at", 0) for y in all_.values() if y.get("of") == x.get("of"))} <= strong and len(pool) > 7 + m
    named = {"practice": 1, "past:laptop:~/.bfu/league/flag4x.pt": 1, "past:laptop:~/src/x/other.pt": 1}; x = bfu.plan_of({**d, "pool": named, "arms": {"A": d["arms"]["NEW"]}})["runs"]["A_1"]
    assert list(x["pool"])[7].endswith("flag4x.pt") and x["args"][x["args"].index("--pool-groups") + 1:][:2] == ["7", "1"]
    for bad, why in (("--pool-split 0.35 0.35 0.2 0.1 --pool-keep 7 0.5", "says it all"), ("--pool-split 0.35 0.35 0.2 0.1 --pool-groups 7 3", "counted here")):
        with pytest.raises(bfu.Bad, match=why): bfu.plan_of({**d, "arms": {"A": {"seeds": [1], "args": bad}}})
    with pytest.raises(bfu.Bad, match="needs practice bots"): bfu.plan_of({**d, "pool": {"practice": 1}, "arms": {"A": d["arms"]["NEW"]}})
    f = lambda g: {"flags": {"--pool-live": "", **g}}; bfu.compare(bfu.plan_of(d), {"OLD_1": f({"--pool-keep": "7 0.5"}), "NEW_1": f({"--pool-split": "0.35 0.35 0.2 0.1", "--pool-groups": "7 27"})})


def test_the_newest_generation_counts_as_strong_with_the_one_before_while_it_is_small(tmp_path):
    L = bfu._league(); row = lambda n, g: f'{n} = {{ gen = {g}, sum = "{"0" * 16}" }}\n'; f = tmp_path / "l.toml"; names = lambda: {k.rsplit("/", 1)[1][:-3] for k in L.strong(f)}
    head = f'[flagship]\nF = {{ sum = "{"0" * 16}" }}\n[meta]\n' + row("a0", 0) + "".join(row(f"b{i}", 1) for i in range(12))
    f.write_text(head + row("c0", 2)); assert names() == {"F", "c0"} | {f"b{i}" for i in range(12)}
    f.write_text(head + "".join(row(f"c{i}", 2) for i in range(10))); assert names() == {"F"} | {f"c{i}" for i in range(10)}


def test_of_a_bot_with_many_steps_only_the_furthest_counts_as_strong(tmp_path):
    """D317: 15 styles with up to 20 steps each would take the strong share from the flagships"""
    L = bfu._league(); f = tmp_path / "l.toml"; names = lambda: {k.rsplit("/", 1)[1][:-3] for k in L.strong(f)}; row = lambda n, more: f'{n} = {{ gen = 3, {more}sum = "{"0" * 16}" }}\n'
    book = {"W_A_1": [dict(at=a * 1_000_000, lost=a == 30, net="x.pt") for a in (10, 100, 20, 30)], "W_B_1": [dict(at=10_000_000, lost=False, net="y.pt")]}
    new = L.from_stages("p", 3, {k: dict(arm=k[:3], style="slash many close open") for k in book}, book, set())
    f.write_text(f'[flagship]\nF = {{ sum = "{"0" * 16}" }}\n[meta]\n' + "".join(row(n, says.split(", ", 1)[1]) for n, _, says in new) + row("G3_52", ""))
    assert len(L.read(f)) == 6 and names() == {"F", "G3_A_100", "G3_B_10", "G3_52"}


def test_a_plan_that_moved_to_the_other_machine(monkeypatch):
    p = lambda state, alive: {"plans": [{"name": "x", "state": state, "alive": alive}], "look": [], "runs": []}
    for pc, lap, want in ((p("failed", False), p("runs", True), "laptop"), (p("runs", True), p("failed", False), "pc"), (p("failed", False), p("done", False), "laptop"), (p("runs", False), p("runs", True), "laptop"), (p("done", False), "asleep", "pc")):
        monkeypatch.setattr(bfu, "ask_all", lambda what, pc=pc, lap=lap: {"pc": pc, "laptop": lap}); assert bfu.find_plan("x")[0] == want


def test_a_plan_trains_and_is_scored_on_the_main_3_maps(tmp_path, monkeypatch):
    """Row 218: unless it says other maps; and the scores are those of the maps it trains on"""
    q = plan(); assert {r["env"]["ARENAS"] for r in q["runs"].values()} == {"rooms,maze,enclosed"} and "rooms,maze,enclosed}" in (Path(__file__).parent / "xs.sh").read_text(encoding="utf-8")
    there = bfu._there(); said = []
    monkeypatch.chdir(tmp_path); (tmp_path / "allen_bot").mkdir(); (tmp_path / "allen_bot/quickexam.py").write_text('"--maps"'); (tmp_path / "out").mkdir()
    monkeypatch.setattr(there, "queue", lambda: type("Q", (), dict(free_gb=lambda s=None: (9.0, 9.0), MANY=8))); monkeypatch.setattr(there, "MAC", False)
    monkeypatch.setattr(there.subprocess, "Popen", lambda cmd, **k: said.append(cmd)); monkeypatch.setattr(there.Runner, "all_of", lambda s, jobs, done: done("score", 1))
    for maps in ("rooms,maze,enclosed", None):
        p = {**q, "name": "p", "score": dict(vs="a", rounds=12, seed=1, procs=2, average=1)}
        if maps is None:
            next(iter(p["runs"].values()))["env"].pop("ARENAS")  # a plan of before: as it was
        r = there.Runner.__new__(there.Runner); r.p, r.s = p, dict(runs={}); r.tell = lambda *a, **k: None; r.score()
        assert (said[-1][-2:] == ["--maps", maps]) == bool(maps) and ("--maps" in said[-1]) == bool(maps)


def test_a_net_is_scored_with_the_settings_it_trained_with(tmp_path, monkeypatch):
    """D314: two arms that differ in an ALLEN_ setting: each plays with its own, and the scores come together"""
    q = plan(); names = list(q["runs"])[:3]; q["runs"] = {n: q["runs"][n] for n in names}; q["runs"][names[1]]["env"]["ALLEN_LOOSE"] = 0
    there = bfu._there(); said = []; monkeypatch.chdir(tmp_path); (tmp_path / "allen_bot").mkdir(); (tmp_path / "allen_bot/quickexam.py").write_text('"--maps"')
    for n in names: (tmp_path / "runs/xs" / n).mkdir(parents=True)
    monkeypatch.setattr(there, "queue", lambda: type("Q", (), dict(free_gb=lambda s=None: (9.0, 9.0), MANY=8))); monkeypatch.setattr(there, "MAC", False); (tmp_path / "out").mkdir()
    monkeypatch.setattr(there.subprocess, "run", lambda cmd, **k: type("R", (), dict(returncode=0))); monkeypatch.setattr(there.Runner, "all_of", lambda s, jobs, done: done("score", 0))

    def go(cmd, env=None, **k):
        nets = [x for x in cmd[:cmd.index("--json")] if x.endswith(".pt")]; said.append((nets, env.get("ALLEN_LOOSE"))); there.save(Path(cmd[cmd.index("--json") + 1]), {f"{Path(x).stem} vs a": dict(win=50) for x in nets})
    monkeypatch.setattr(there.subprocess, "Popen", go); monkeypatch.delenv("ALLEN_LOOSE", raising=False)
    r = there.Runner.__new__(there.Runner); r.p, r.s = {**q, "name": "p", "score": dict(vs="a", rounds=12, seed=1, procs=2, average=1)}, dict(runs={n: dict(state="done") for n in names}); r.tell = lambda *a, **k: None
    assert r.score() == "" and said == [([f"nets/x/{names[0]}.pt", f"nets/x/{names[2]}.pt"], None), ([f"nets/x/{names[1]}.pt"], "0")]
    assert set(there.load(Path(r.s["scores"]))) == {f"{n} vs a" for n in names}

STAGED = dict(pool={"league": 1}, steps=30_000_000, style_every=10_000_000, score=False, cut=False, metas=True, test=["--bias", "--init"],
              arms={"W_A": dict(title="Slasher", style="slash many close open", seeds=[1], INIT="laptop:~/a.pt", args="--bias box_slash_close_open=0.9"),
                    "W_B": dict(title="Bouncer", style="bounce many far open", seeds=[1], INIT="laptop:~/b.pt", args="--bias box_bounce_far_open=0.9")})


def test_a_plan_in_steps_names_every_style():
    p = plan(**STAGED)
    assert p["style_every"] == 10_000_000 and p["says"]["W_B"]["style"] == "bounce many far open"
    for bad in (dict(style_every=7_000_000), dict(style_every=500_000), dict(stop_at=10_000_000), dict(score={})):
        with pytest.raises(bfu.Bad, match="style_every"):
            plan(**{**STAGED, **bad})
    with pytest.raises(bfu.Bad, match="whole league"): plan(**{**STAGED, "pool": {"juker": 1}})
    for k, v in dict(style="bounce often", INIT=None).items():
        a = json.loads(json.dumps(STAGED["arms"])); a["W_B"].pop(k); a["W_B"] |= {k: v} if v else {}
        with pytest.raises(bfu.Bad, match="style"):
            plan(**{**STAGED, "arms": a})


def test_a_run_goes_on_as_long_as_it_keeps_its_style(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(there, "RUNS", tmp_path / "r"); monkeypatch.setattr(there.time, "sleep", lambda s: None); (tmp_path / "out").mkdir()
    went, looks, strays = [], [], {("W_A_1_10M", 0), ("W_B_1_20M", 0), ("W_B_1_20M", 1)}  # A slips once and the second look takes it back, B is lost at 20M

    def go(self, n, r, total, **more):
        went.append((n, int(there.flags(r["args"])["--stop-at"]) // 10**6, total // 10**6, more.get("RESUME"), more.get("PREFLIGHT")))
        d = tmp_path / "runs/xs" / n; d.mkdir(parents=True, exist_ok=True); (d / "final.pt").write_text(str(went[-1][1])); (d / "resume.pt").write_text("x")
        return real([sys.executable, "-c", ""])
    real = subprocess.Popen

    def popen(cmd, **k):
        net, out = re.search(r"stages/(\S+)\.pt", cmd[2]).group(1), re.search(r"out/\S+\.json", cmd[2]).group(0)
        nth = int(out[-6]); looks.append((net, nth)); assert re.search(r"--style '(slash many close|bounce many far) open'", cmd[2])
        gone = ["dashes 36 -> 10"] if (net, nth) in strays else []
        (tmp_path / out).write_text(json.dumps(dict(nets={"/p.pt": {}, f"stages/{net}.pt": dict(strays=gone, box="b", win=50, kills=100, kinds={}, dashes=30)})))
        return real([sys.executable, "-c", ""])
    for k, f in dict(go=go, look=lambda s, w: "", trials=lambda s, w: "").items():
        monkeypatch.setattr(there.Runner, k, f)
    monkeypatch.setattr(there, "asked", lambda p: {n: dict(missing=[], error="", flags={}) for n in p["runs"]}); monkeypatch.setattr(there, "got", lambda n: {}); monkeypatch.setattr(there.subprocess, "Popen", popen)
    monkeypatch.setattr(there, "queue", lambda: type("Q", (), dict(processes=staticmethod(lambda: {os.getpid(): (1, 0.0, "x")}))))
    p = json.loads(json.dumps(plan(**STAGED))); r = there.Runner(p); assert r.run() == 0
    assert sorted(x[:2] for x in went) == [("W_A_1", 10), ("W_A_1", 20), ("W_A_1", 30), ("W_B_1", 10), ("W_B_1", 20)] and {x[2] for x in went} == {30}
    assert {x[3:] for x in went if x[1] == 10} == {(None, None)} and {x[3:] for x in went if x[1] > 10} == {("1", "off")}
    assert ("W_A_1_10M", 1) in looks and ("W_A_1_20M", 1) not in looks
    assert r.s["runs"]["W_A_1"]["state"] == "done" and r.s["runs"]["W_B_1"]["state"] == "cut" and "style lost at 20M" in r.s["runs"]["W_B_1"]["why"] and there.cut_for(tmp_path / "runs/xs/W_B_1").startswith("style lost")
    assert (tmp_path / "runs/xs/W_A_1/final.pt").exists() and (tmp_path / "stages/W_A_1_20M.pt").read_text() == "20"
    book = json.loads((tmp_path / "out/stages.json").read_text())
    went.clear(); assert there.Runner(p).run() == 0 and not went  # the same plan again: nothing left
    book["W_A_1"] = book["W_A_1"][:1]; (tmp_path / "out/stages.json").write_text(json.dumps(book)); (tmp_path / "runs/xs/W_A_1/final.pt").unlink(); (tmp_path / "stages/W_A_1_30M.pt").unlink()
    looks.clear(); r = there.Runner(p); assert r.run() == 0 and looks[0] == ("W_A_1_20M", 0) and [x[:2] for x in went] == [("W_A_1", 30)]  # 20M was trained, its look was not made yet
    L = bfu._league(); runs = {n: dict(arm=x["arm"], style=p["says"][x["arm"]]["style"]) for n, x in p["runs"].items()}
    new = L.from_stages("x", 3, runs, json.loads((tmp_path / "out/stages.json").read_text()), {"G3_A_10"})
    assert [x[0] for x in new] == ["G3_A_20", "G3_A_30", "G3_B_10"] and new[2][1:] == ("~/src/bfu-x/stages/W_B_1_10M.pt", 'gen = 3, of = "G3_B", at = 10, box = "bounce many far open", ')
    s = L.with_line(L.LIST.read_text(encoding="utf-8"), "meta", f'G9_A_20 = {{ {new[0][2]}sum = "{"0" * 16}" }}\n')
    f = tmp_path / "l.toml"; f.write_text(s, encoding="utf-8"); assert set(L.read(f)) == set(L.read()) | {"G9_A_20"} and L.read(f)["G9_A_20"]["kind"] == "meta"


def test_a_bot_that_collapses_ends_too(tmp_path, monkeypatch):
    """Allen, 2027-01-02: "pruning bots that are like collapsing or like ditching their playstyle" """
    f = there.fallen
    assert f(50, 62, [55]) == [] and f(47, 62, [55]) and f(47, 62, []) == [] and f(30, 62, []) and f(47, None, [55]) == [] and f(47, None, [55, 62]) and f(12, 26, []) and f(14, 26, []) == [] and f(50, None, []) == []
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(there, "RUNS", tmp_path / "r"); monkeypatch.setattr(there.time, "sleep", lambda s: None); (tmp_path / "out").mkdir()
    wins = {("W_A_1_10M", 0): 70, ("W_A_1_20M", 0): 54, ("W_A_1_20M", 1): 60, ("W_B_1_10M", 0): 50, ("W_B_1_20M", 0): 34, ("W_B_1_20M", 1): 33}  # A has one bad look, B has fallen from its start (50)
    real, went = subprocess.Popen, []

    def go(self, n, r, total, **more):
        went.append(n); d = tmp_path / "runs/xs" / n; d.mkdir(parents=True, exist_ok=True); (d / "final.pt").write_text("x"); (d / "resume.pt").write_text("x")
        return real([sys.executable, "-c", ""])

    def popen(cmd, **k):
        net, out = re.search(r"stages/(\S+)\.pt", cmd[2]).group(1), re.search(r"out/\S+\.json", cmd[2]).group(0)
        (tmp_path / out).write_text(json.dumps(dict(nets={"/p.pt": dict(win=50), f"stages/{net}.pt": dict(strays=[], box="b", win=wins.get((net, int(out[-6])), 65), kills=100, kinds={}, dashes=30)})))
        return real([sys.executable, "-c", ""])
    for k, x in dict(go=go, look=lambda s, w: "", trials=lambda s, w: "").items():
        monkeypatch.setattr(there.Runner, k, x)
    monkeypatch.setattr(there, "asked", lambda p: {n: dict(missing=[], error="", flags={}) for n in p["runs"]}); monkeypatch.setattr(there, "got", lambda n: {}); monkeypatch.setattr(there.subprocess, "Popen", popen)
    monkeypatch.setattr(there, "queue", lambda: type("Q", (), dict(processes=staticmethod(lambda: {os.getpid(): (1, 0.0, "x")}))))
    p = json.loads(json.dumps(plan(**STAGED))); r = there.Runner(p); assert r.run() == 0
    assert went.count("W_A_1") == 3 and went.count("W_B_1") == 2 and r.s["runs"]["W_B_1"]["state"] == "cut" and r.s["runs"]["W_B_1"]["why"] == "collapsed at 20M: wins 50% -> 33%"
    assert there.cut_for(tmp_path / "runs/xs/W_B_1").startswith("collapsed") and json.loads((tmp_path / "out/stages.json").read_text())["W_B_1"][1]["lost"]
    went.clear(); assert there.Runner(p).run() == 0 and not went


def test_all_saves_of_one_bot_share_its_time_in_a_plan(tmp_path, monkeypatch):
    """Row 230: what `bfu league stages` and `add --of` put in comes out as --pool-family, in the order of the pool"""
    L = bfu._league(); f = tmp_path / "league.toml"; row = lambda n, more="": f'{n} = {{ {more}sum = "{"0" * 16}" }}\n'; at = lambda n: f"past:{L.AT}/{n}.pt"
    f.write_text("[flagship]\n" + row("F") + row("L_100", 'of = "L", at = 100, ') + row("L_200", 'of = "L", at = 200, ') + "[meta]\n" + row("old", "gen = 2, ") + "".join(row(f"G3_A_{k}", f'gen = 3, of = "G3_A", at = {k}, ') for k in (10, 20, 30)) + row("G3_B_10", 'gen = 3, of = "G3_B", at = 10, '))
    assert L.families([at("F"), "mickbot", at("G3_A_10"), at("L_100"), "past:laptop:~/.bfu/league/G3_A_30.pt", at("L_200"), "past:pc:~/else/G3_A_20.pt"], f) == [0, 1, 2, 3, 2, 3, 6]
    assert L.families([at("F"), at("G3_A_10"), at("L_100")], f) == []  # no relatives: no flag, the run is the one of before
    real = {n: getattr(L, n) for n in ("pool", "strong", "families")}; monkeypatch.setattr(L, "pool", lambda: real["pool"](f)); monkeypatch.setattr(L, "strong", lambda: real["strong"](f)); monkeypatch.setattr(L, "families", lambda p: real["families"](p, f))
    d = dict(name="fam", where="pc", why="w", title="Families", about="Who gets how much time", steps=1_000_000, pool={"league": 1}, test=["--pool-keep", "--pool-split"], all={"args": "--pool-live"},
             arms={"OLD": {"seeds": [1], "args": "--pool-keep 7 0.5"}, "NEW": {"seeds": [1], "args": "--pool-split 0.35 0.35 0.2 0.1"}})
    for r in bfu.plan_of(d)["runs"].values():
        i = r["args"].index("--pool-family"); ids = [int(x) for x in r["args"][i + 1:i + 1 + len(r["pool"])]]; who = {k.rsplit("/", 1)[-1][:-3]: x for k, x in zip(r["pool"], ids)}
        assert len(ids) == len(r["pool"]) == 15 and len({who[f"G3_A_{k}"] for k in (10, 20, 30)}) == 1 and who["L_100"] == who["L_200"] and len(set(ids)) == 12
    with pytest.raises(bfu.Bad): bfu.plan_of({**d, "arms": {"A": {"seeds": [1], "args": "--pool-keep 7 0.5 --pool-family 1 2"}}})
