"""A training that hangs goes on by itself from its last saved state, and one that is asked saves at once (awake.py). Real trainings, tiny ones, whose main thread is made to stand still."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
unix = pytest.mark.skipif(os.name == "nt", reason="trainings run on the Mac and in WSL")
U = 16 * 8  # decisions in an update
HANG = '''
import os, sys, threading
from allen_bot import awake, train_ppo
beat, at, always = awake.Watch.beat, int(os.environ["HANG_AT"]), os.environ.get("HANG_ALWAYS")
def stands(self, step):
    beat(self, step)
    if (self.out / "ask").exists() and step >= at:
        (self.out / "ask").unlink(), (self.out / "save_now").touch()
    if os.environ.get("HANG") and step >= at and (always or not (self.out / "hung.txt").exists()):
        print("workers", *awake.below(os.getpid(), __import__("allen_bot.trainq").trainq.processes()), flush=True)
        threading.Event().wait()
awake.Watch.beat = stands
if __name__ == "__main__":
    train_ppo.main()
'''


def start(out: Path, at: int, updates: int = 14, **env):
    from allen_bot.speedtest import launch
    argv = launch("K2", str(out), 8, 214, ["--save-play", "none", "--device", "cpu", "--resume-every-steps", str(4 * U), "--stop-at", str(updates * U)], 2, 40 * U)
    i, j = argv.index("--pool-ckpts"), argv.index("--pool-weights")
    argv = argv[:i] + ["--pool-ckpts", "mickbot", "juker"] + argv[j:j + 3] + argv[j + 8:]
    argv[argv.index("--lstm-context") + 1] = "32"
    out.mkdir(exist_ok=True)
    (out.parent / "hang.py").write_text(HANG)
    return subprocess.Popen([sys.executable, str(out.parent / "hang.py"), *argv], stdout=open(out / "train.log", "w"), stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent), "ALLEN_ARENAS": "rooms,maze", "ALLEN_RUST_BOTS": "1", "ALLEN_HANG_S": "4", "HANG_AT": str(at * U), **env})


def patience() -> float:
    """1 on a machine with room, up to 4 on a busy one: with 39 programs on the laptop's 12 cores a healthy training took over 3 s for an update, and was called hung"""
    return min(4.0, max(1.0, 1.5 * os.getloadavg()[0] / os.cpu_count()))


def steps(out: Path) -> list[int]:
    return [json.loads(x)["step"] for x in open(out / "metrics.jsonl")]


@unix
def test_it_goes_on_from_its_saved_state(tmp_path):
    p = start(tmp_path / "A", 6, HANG="1")
    assert p.wait(120) == 0, (tmp_path / "A/train.log").read_text()[-1500:]
    log, hung = (tmp_path / "A/train.log").read_text(), (tmp_path / "A/hung.txt").read_text()
    assert hung.count("HUNG at step") == 1 and f"again from its state at {4 * U} (1. time there)" in hung and "threading.Event().wait()" in hung  # and it says where it stood
    assert f"resume: continuing {tmp_path / 'A'} from step {4 * U}" in log and steps(tmp_path / "A") == [U * k for k in range(1, 15)]  # nothing twice, nothing missing
    old = [int(x) for x in next(l for l in log.splitlines() if l.startswith("workers")).split()[1:]]
    assert len(old) >= 2 and not any(Path(f"/proc/{x}").exists() if Path("/proc").exists() else subprocess.run(["ps", "-p", str(x)], capture_output=True).returncode == 0 for x in old)


@unix
def test_before_the_first_save_it_begins_again(tmp_path):
    (tmp_path / "A").mkdir()
    (tmp_path / "A/resume.pt").write_bytes(b"of another training, not ours")
    p = start(tmp_path / "A", 2, HANG="1", updates=5)
    assert p.wait(120) == 0, (tmp_path / "A/train.log").read_text()[-1500:]
    assert "again from nothing" in (tmp_path / "A/hung.txt").read_text() and steps(tmp_path / "A") == [U * k for k in range(1, 6)]


@unix
def test_it_gives_up_when_it_hangs_at_the_same_place_again_and_again(tmp_path):
    slow = patience()
    p = start(tmp_path / "A", 6, HANG="1", HANG_ALWAYS="1", ALLEN_HANG_S=str(round(2 * slow)))
    assert p.wait(170 * slow) == 70
    said = [x for x in (tmp_path / "A/hung.txt").read_text().splitlines() if "HUNG at" in x]
    assert len(said) == 4 and said[-1].endswith("It ends. (4. time there)")


@unix
def test_halted_is_not_hung(tmp_path):
    slow = patience()
    p = start(tmp_path / "A", 10 ** 6, updates=400, ALLEN_HANG_S=str(round(3 * slow)))
    end = time.time() + 90 * slow
    while not (tmp_path / "A/metrics.jsonl").exists() or not (tmp_path / "A/metrics.jsonl").read_text():
        assert time.time() < end and p.poll() is None
        time.sleep(.1)
    os.kill(p.pid, signal.SIGSTOP)
    time.sleep(6 * slow)
    n = len(steps(tmp_path / "A"))
    os.kill(p.pid, signal.SIGCONT)
    while len(steps(tmp_path / "A")) < n + 3:
        assert time.time() < end and p.poll() is None
        time.sleep(.1)
    p.send_signal(signal.SIGTERM), p.wait(30)
    assert not (tmp_path / "A/hung.txt").exists()


@unix
def test_who_is_asked_saves_at_once_and_learns_the_same(tmp_path):
    import torch
    for n in "AB":
        (tmp_path / n).mkdir()
    (tmp_path / "B/ask").touch()  # asked in the sixth update; its own saves are after 4, 8 and 12
    a, b = start(tmp_path / "A", 5, updates=7), start(tmp_path / "B", 5, updates=7)
    assert a.wait(120) == b.wait(120) == 0, (tmp_path / "B/train.log").read_text()[-1500:]
    ra, rb = (torch.load(tmp_path / n / "resume.pt", weights_only=False) for n in "AB")
    assert ra["global_step"] == 4 * U and rb["global_step"] == 6 * U and rb["next_resume"] == ra["next_resume"] == 8 * U and not (tmp_path / "B/save_now").exists()
    fa, fb = (torch.load(tmp_path / n / "final.pt", weights_only=False) for n in "AB")
    assert all(torch.equal(x, fb[k]) for k, x in fa.items() if torch.is_tensor(x))


def test_the_count_of_naps(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("trainings run on the Mac and in WSL")
    from allen_bot import awake
    monkeypatch.setattr(awake, "NAP", .01)
    said = []
    w = awake.Watch(tmp_path, 20, said.append)
    for k in range(40):
        w.beat(k), time.sleep(.01)
    w.was_saved(30)
    assert said == []
    time.sleep(1)
    assert said == [30]  # once
    done = awake.Watch(tmp_path, 20, said.append)
    done.rest(), time.sleep(.6)
    assert said == [30]
