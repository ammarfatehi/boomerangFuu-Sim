"""`bfu test`: the right tests for a change, the folder as it lies there, and a long file in parts (Speed 11)."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bfu_test as T  # noqa: E402


class Bad(Exception):
    pass


@pytest.fixture
def B(tmp_path):
    a = tmp_path / "allen_bot"
    a.mkdir()
    for n, s in {"edges.py": "x = 1\n", "env.py": "from allen_bot.edges import x\n", "test_edges.py": "from allen_bot.edges import x\n", "test_env.py": "from allen_bot.env import x\n",
                 "test_play.py": "from allen_bot import env, menu\n", "test_menu.py": "from allen_bot import menu\n", "test_fastnet.py": "import torch\n", "conftest.py": Path(T.__file__).with_name("conftest.py").read_text(encoding="utf-8"),
                 "cores.py": Path(T.__file__).with_name("cores.py").read_text(encoding="utf-8"), "__init__.py": ""}.items():
        (a / n).write_text(s)

    def git(*x):
        r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *x], cwd=tmp_path, capture_output=True, text=True, check=True)
        return r.stdout.strip()
    git("init", "-q"); git("add", "-A"); git("commit", "-q", "-m", "the beginning of it"); git("update-ref", "refs/remotes/" + T.TIP, "HEAD")
    return SimpleNamespace(ROOT=tmp_path, Bad=Bad, git=git)


def test_a_module_stands_for_all_tests_that_import_it(B):
    assert T.tests_of(B, ["allen_bot/env.py"]) == ["test_env", "test_play"]
    assert T.tests_of(B, ["edges"]) == ["test_edges"]
    assert T.tests_of(B, ["test_menu.py", "allen_bot\\test_edges.py"]) == ["test_edges", "test_menu"]
    assert T.tests_of(B, ["sim_core/src/allen_net.rs"]) == ["test_fastnet"]
    with pytest.raises(Bad):
        T.tests_of(B, ["nothing_like_it"])


def test_the_folder_as_it_is_goes_along_and_nothing_here_changes(B):
    head = B.git("rev-parse", "HEAD")
    assert T.snapshot(B) == head
    (B.ROOT / "allen_bot/edges.py").write_text("x = 2\n"); (B.ROOT / "allen_bot/new.py").write_text("y = 1\n"); (B.ROOT / "secret.txt").write_text("not for the laptop")
    was = B.git("status", "--porcelain")
    c = T.snapshot(B)
    assert B.git("show", f"{c}:allen_bot/edges.py") == "x = 2" and B.git("show", f"{c}:allen_bot/new.py") == "y = 1"
    assert "secret.txt" not in B.git("ls-tree", "-r", "--name-only", c)
    assert B.git("status", "--porcelain") == was and B.git("rev-parse", "HEAD") == head and B.git("branch", "--contains", head).count("\n") == 0
    assert sorted(T.changed(B, c)) == ["allen_bot/edges.py", "allen_bot/new.py"]


def test_the_parts_of_a_file_are_the_whole_file(B):
    f = B.ROOT / "allen_bot/test_many.py"
    f.write_text("import pytest\n@pytest.mark.parametrize('i', range(7))\ndef test_i(i): print('RAN', i)\n")
    ran = []
    for k in range(3):
        o = subprocess.run([sys.executable, "-m", "pytest", "-s", "-p", "no:cacheprovider", str(f)], cwd=B.ROOT, capture_output=True, text=True, env={**os.environ, "BFU_PART": f"{k}/3", "PYTHONPATH": str(B.ROOT)}).stdout
        ran.append([int(x.split("RAN ")[1][0]) for x in o.splitlines() if "RAN " in x])
    assert sorted(sum(ran, [])) == list(range(7)) and all(ran)


def test_two_calls_at_once_get_a_folder_each(tmp_path, monkeypatch):
    monkeypatch.setattr(T.tempfile, "gettempdir", lambda: str(tmp_path))
    code = f"import sys; sys.path.insert(0, {str(Path(T.__file__).parent)!r}); import bfu_test as T; T.tempfile.gettempdir = lambda: {str(tmp_path)!r}; print(T.alone('x'), flush=True); input()"
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "x"
    assert T.alone("x") == "x-2"
    p.communicate("\n")
    assert T.alone("x") == "x"  # it ended, so its folder is free


def test_two_checkouts_never_share_a_folder():
    a, b = (T.folder(SimpleNamespace(ROOT=Path(x))) for x in ("C:/a/train", "C:/b/train"))
    assert a != b and a.startswith("bfu-test-train")


def test_on_the_pc_a_job_gives_way_to_a_training_and_only_then(tmp_path):
    def p(pid, state, *cmd):
        d = tmp_path / str(pid); d.mkdir(exist_ok=True); (d / "cmdline").write_bytes("\0".join(cmd).encode() + b"\0"); (d / "stat").write_text(f"{pid} (python (x)) {state} 1 1")
    g = {"os": os, "threading": SimpleNamespace(Thread=lambda **k: SimpleNamespace(start=lambda: None))}
    exec(T.ASIDE.replace("next(_round)", "0"), g); trains = lambda: g["_trains"](str(tmp_path).replace("\\", "/"))
    (tmp_path / "77").mkdir()  # one that ended meanwhile
    p(5, "S", "bash", "-c", "python -m allen_bot.train_ppo --out x"); p(6, "R", "python3", "-I", "allen_bot/trainq.py", "take", "train")
    assert not trains()
    p(8, "T", "python", "-m", "allen_bot.train_ppo", "--total", "5"); assert not trains()
    p(9, "S", "/home/a/.venvs/bfu/bin/python", "-W", "ignore", "-m", "allen_bot.train_ppo", "--total", "5"); assert trains()
    ties, now = [], iter([False, False, True, True, False]); g["_trains"], g["_tie"] = lambda: next(now), lambda c: ties.append(len(c)); r = g["_aside"]()
    for _ in range(5): next(r)
    assert ties == [os.cpu_count(), 4, 4, os.cpu_count()]  # while it trains again and again: helpers may have come from one that was not tied yet


def test_the_machine_may_be_named_behind_the_script(B, tmp_path, monkeypatch):
    f = tmp_path / "look.py"; f.write_text("print(1)\n"); said = []
    monkeypatch.setattr(T, "snapshot", lambda b: "c"); monkeypatch.setattr(T, "awake", lambda b: True); monkeypatch.setattr(T, "alone", lambda d: d); monkeypatch.setattr(T, "folder", lambda b: "d")
    monkeypatch.setattr(T, "bring", lambda *a: None); monkeypatch.setattr(T, "stream", lambda b, m, d, code: (said.append((m, code.split("sys.argv = ")[1].split(";")[0])), (0, ""))[1])
    for args in (["3", "--on", "pc"], ["3"], ["--on", "left"]):
        T.main(SimpleNamespace(do="run", script=str(f), args=args, on=None), B)
    assert said == [("pc", "['look.py', '3']"), ("laptop", "['look.py', '3']"), ("laptop", "['look.py', '--on', 'left']")]


def test_what_runs_there_has_one_simulator_thread(monkeypatch):
    """without it a script with 10 workers took 120 threads on 12 cores, and the router's first training 75 min"""
    import io
    said = io.BytesIO(); said.close = lambda: None
    monkeypatch.setattr(T.subprocess, "Popen", lambda *a, **k: type("P", (), dict(stdin=said, stdout=[], wait=lambda s: 0))())
    T.stream(SimpleNamespace(put=lambda *a: None, let_lie=lambda *a: None, VENV={"laptop": "/v"}), "laptop", "bfu-test-x", "print(1)"); sh = said.getvalue().decode(); assert " RAYON_NUM_THREADS=1 " in sh and " OMP_NUM_THREADS=1 " in sh


def test_parts_take_equally_long_and_leave_nothing_out(B):
    ns: dict = {}; exec(T.PLAN, ns); parts = ns["parts"]
    each = {f"test_{k}": s for k, s in zip("abcdefgh", (60, 50, 30, 20, 10, 5, 3, 2))}; p, plan = parts("test_x", each, 180, "")
    assert len(p) == 3 and sorted(plan) == sorted(each) and {i for _, i, _ in p} == set(plan.values()) == {0, 1, 2} and max(s for s, *_ in p) <= 62 and abs(sum(s for s, *_ in p) - 180) < 1e-6
    assert parts("test_x", {}, 100, "") == ([(25, k, 4) for k in range(4)], {}) and parts("test_x", {}, 100, "a") == ([(100, 0, 1)], {}) and parts("test_x::test_a", each, 180, "")[0] == [(180, 0, 1)]
    assert set(parts("test_x", each, 180, "a or test_b")[1]) == {"test_a", "test_b"} and len(parts("test_x", each, 180, "a or test_b")[0]) == 2 and len(parts("test_x", each, 180, "nothing_like_it")[0]) == 1 and parts("test_x", {"test_a": .1}, 1, "")[0] == [(.1, 0, 1)]
    o = "  1.50s call     allen_bot/test_x.py::test_a[1 2]\n0.50s setup    allen_bot/test_x.py::test_a[1 2]\n10.00s call     allen_bot/test_y.py::test_b\n"
    assert ns["times"](o.replace("  1.50", "1.50"), {"test_y": {"test_b": 11.}}) == {"test_x": {"test_a[1 2]": 2.0}, "test_y": {"test_b": 11.}} and ns["times"](o, {"test_y": {"test_b": 30.}})["test_y"] == {"test_b": 10.}


def test_it_says_which_tests_need_the_pcs_card():
    ns: dict = {}; exec(T.PLAN, ns)
    o = ("SKIPPED [24] allen_bot/test_cardplay.py:88: needs CUDA\nSKIPPED [1] allen_bot\\test_cardplay.py:90: needs CUDA\nSKIPPED [2] allen_bot/test_cuda_lstm.py:9: an NVIDIA card\n"
         "SKIPPED [3] allen_bot/test_d86.py:143: Apple GPU only\n==== 5 passed, 30 skipped in 1.2s ====\n")
    assert ns["left_out"](o) == {"test_cardplay": 25, "test_cuda_lstm": 2} and ns["left_out"]("5 passed in 1s") == {}


def test_a_plan_deals_every_test_once_also_those_it_does_not_know(B, tmp_path):
    import json
    f = B.ROOT / "allen_bot/test_many.py"; ran = []; plan = tmp_path / "x.plan"
    f.write_text("import pytest\n@pytest.mark.parametrize('i', range(9))\ndef test_i(i): print('RAN', i)\n"); plan.write_text(json.dumps({"test_i[0]": 2, "test_i[1]": 2, "test_i[5]": 2, "test_gone": 1}))
    for k in range(3):
        o = subprocess.run([sys.executable, "-m", "pytest", "-s", "-p", "no:cacheprovider", str(f)], cwd=B.ROOT, capture_output=True, text=True, env={**os.environ, "BFU_PART": f"{k}/3", "BFU_PLAN": str(plan), "PYTHONPATH": str(B.ROOT)}).stdout
        ran.append([int(x.split("RAN ")[1][0]) for x in o.splitlines() if "RAN " in x])
    assert sorted(sum(ran, [])) == list(range(9)) and {0, 1, 5} <= set(ran[2])


def test_card_tests_on_the_pc_look_at_the_free_memory_first(tmp_path):
    """Three of them beside two trainings filled WSL on 2027-01-01"""
    s = T.RUNNER
    s = s[s.index("def room("):]
    code, here = s[:s.index("def flag(h)")], tmp_path / "allen_bot"
    here.mkdir()
    (here / "test_card.py").write_text("torch.cuda"); (here / "test_plain.py").write_text("x = 1")

    def room(free, *files):
        import re

        class P:
            def __init__(self, p): self.p = str(p)
            def __truediv__(self, q): return P(f"{self.p}/{q}")
            def read_text(self, **_): return f"MemAvailable: {int(free * 1e6)} kB" if "meminfo" in self.p else (tmp_path / self.p).read_text()
        g = {"re": re, "Path": P}
        exec(code, g)
        return g["room"](list(files), 3)
    assert [room(f, "test_card")[0] for f in (1.0, 2.8, 4.4, 5.3, 7.0, 11.0)] == [1, 1, 1, 2, 3, 3]
    assert room(2.8, "test_card") == (1, 1.5) and room(2.8, "test_plain") == (3, 2.5) and room(2.8, "test_plain", "test_card") == (1, 1.5)
