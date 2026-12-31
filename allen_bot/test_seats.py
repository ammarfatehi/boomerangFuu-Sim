"""The places that all `bfu test` of a machine share (bfu_test.RUNNER, Speed 13): a run of everything must not keep a run of five files waiting."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bfu_test as T  # noqa: E402

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the half on the training machines")


def begin(home, name: str, n: int, places: int = 4, takes: float = 0.4):
    """The real runner with n files, whose tests are naps that say when they begin and end"""
    nap = f'''
def play(j):
    with open({str(home / "log")!r}, "a") as h: h.write(f"{{time.time()}} 1 {name}\\n")
    time.sleep({takes})
    with open({str(home / "log")!r}, "a") as h: h.write(f"{{time.time()}} -1 {name}\\n")
'''
    code = T.RUNNER.replace("with ThreadPoolExecutor(procs) as P:", nap + "with ThreadPoolExecutor(procs) as P:")
    assert nap in code
    return subprocess.Popen([sys.executable, "-c", f"ARGS = {json.dumps([[f'{name}{i}' for i in range(n)], '', places, False])!r}\n" + code], env={**os.environ, "HOME": str(home)}, stdout=subprocess.PIPE, text=True)


def test_a_short_run_gets_its_half_at_once(tmp_path):
    seats = tmp_path / ".bfu_test_seats"
    seats.mkdir()
    (seats / "want-1").write_text("50")  # of one that was killed: nobody has it locked
    big = begin(tmp_path, "big", 40)
    time.sleep(1.5)
    small = begin(tmp_path, "small", 4)
    out = small.communicate(timeout=60)[0]
    assert "RESULT" in out and big.poll() is None  # through long before the big one
    out = big.communicate(timeout=60)[0]
    assert "RESULT" in out and not list(seats.glob("want-*"))
    L = sorted((float(t), int(d), n) for t, d, n in (x.split() for x in (tmp_path / "log").read_text().splitlines()))
    now, most, both = {"big": 0, "small": 0}, 0, 0
    for _, d, n in L:
        now[n] += d
        most = max(most, sum(now.values()))
        both = max(both, now["small"] if now["big"] else 0)
    t = [x for x, _, n in L if n == "small"]
    print("most at once", most, "small beside big", both, "small took", t[-1] - t[0])
    assert most == 4 and both == 2 and len(L) == 88
    alone = [x for x, _, n in L if x < t[0] or x > t[-1]]
    assert len(alone) > 40  # and the big one had all of them before and after
