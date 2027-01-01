"""A training that hangs starts itself again from its last saved state (Speed 39).

The desktop's card swallows a job now and then: three times in 29 hours the driver wrote event 153 into the Windows log, and the training waited for an answer that never came, until a session saw it
(RS_2 began again from nothing, SQ_3 was brought to go on by hand). Python still runs then, only the main thread stands. So a second thread counts seconds since the last update. After LIMIT of them it writes
down where the training stands, ends the workers and puts a new training into the same process (exec): number, place in the line, log and everybody who waits for it stay as they are.

It counts its own naps, not the clock: what was halted (a game on the laptop, an empty battery) or slept did not hang. Of 295,000 updates on the PC in 72 hours two took longer than 77 s, 232 and 508.

Also here: a training that finds the file `save_now` in its folder saves its state at once (`bfu move`)."""
from __future__ import annotations

import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

LIMIT = int(os.environ.get("ALLEN_HANG_S", 150))  # naps of a second without an update; 0: never
TRIES = 3  # times in a row at the same saved state; then something else is wrong, and it ends with code HUNG
HUNG = 70
ENV, NAP = dict(os.environ), 1.0  # as it was started, before anything here sets its own
COUNT = "ALLEN_HUNG"  # "saved step:times", from one try to the next


def below(pid: int, ps: dict) -> list[int]:
    """Everything this process started, and what that started; without the one that tidies up shared memory: it ends by itself, and then does its work"""
    out, todo = [], [pid]
    while todo:
        up = todo.pop()
        kids = [p for p, (parent, _, c) in ps.items() if parent == up and "resource_tracker" not in c]
        out += kids
        todo += kids
    return out


class Watch:
    def __init__(self, out: Path, limit: int | None = None, go_on=None):
        """go_on(saved step or None) is called in the thread when it hangs: by default the new start"""
        self.out, self.limit, self.go_on = Path(out), LIMIT if limit is None else limit, go_on or self.again
        self.naps, self.step, self.saved, self.main, self.over = 0, 0, None, threading.get_ident(), False
        self.file = self.out / "save_now"
        self.file.unlink(missing_ok=True)  # left over from an earlier run
        if self.limit > 0:
            threading.Thread(target=self._count, daemon=True, name="awake").start()

    def beat(self, step: int) -> None:
        self.naps, self.step = 0, step

    def asked(self) -> bool:
        """Does somebody want the state saved now?"""
        return self.file.exists()

    def was_saved(self, step: int) -> None:
        self.saved = step
        self.file.unlink(missing_ok=True)

    def rest(self) -> None:
        """The training is through: what comes now may take as long as it likes"""
        self.over = True

    def _count(self) -> None:
        while not self.over:
            time.sleep(NAP)
            self.naps += 1
            if self.naps >= self.limit and not self.over:
                return self.go_on(self.saved)

    def again(self, saved: int | None) -> None:
        at, _, n = os.environ.get(COUNT, "").partition(":")
        n = int(n) + 1 if at == str(saved) else 1
        stack = "".join(traceback.format_stack(sys._current_frames().get(self.main))[-4:])
        args = sys.orig_argv[1:]
        import fcntl  # not on Windows
        last = n > TRIES or saved is not None and "self" in args  # a pool with its own old versions cannot go on from a saved state
        said = f"HUNG at step {self.step}, {self.limit} s without an update. " + ("It ends." if last else "It starts again from " + ("nothing, no state was saved yet" if saved is None else f"its state at {saved}")) + f" ({n}. time there)"
        with open(self.out / "hung.txt", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {said}\n{stack}")
        os.write(1, f"{said}\n{stack}".encode())  # not print: whoever hangs may hold its lock
        if last:
            end_all()
            os._exit(HUNG)
        if saved is not None:
            args = [x for x in args if x != "--no-resume"]
        end_all()
        for fd in range(3, 4096):  # the card's files among them: what it holds for the hung one is free once they are closed
            try:
                fcntl.fcntl(fd, fcntl.F_SETFD, fcntl.FD_CLOEXEC)
            except OSError:
                pass
        os.execve(sys.executable, [sys.executable, *args], {**ENV, COUNT: f"{saved}:{n}"})


def end_all() -> None:
    from allen_bot.trainq import processes
    for p in below(os.getpid(), processes()):
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
