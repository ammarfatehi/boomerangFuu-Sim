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
