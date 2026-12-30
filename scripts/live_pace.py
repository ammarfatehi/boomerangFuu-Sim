"""Keeps a live match on its 60 ticks a second, and what the player presses quickly answered."""

from __future__ import annotations

import asyncio
import ctypes
import gc
import sys
import time

_settled: set[str] = set()


def raise_priority() -> None:
    """Put this process ahead of the background work on a busy PC (Windows; others need rights for it)."""
    if sys.platform == "win32":
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x8000)  # ABOVE_NORMAL_PRIORITY_CLASS


def settle_memory(what: str) -> None:
    """Call after loading `what` (a bot, say). Python's garbage collector goes through every object it knows; with
    torch loaded that stopped a match for 135 ms now and then. What is loaded for good is taken off its list."""
    if what not in _settled:
        _settled.add(what)
        gc.collect()
        gc.freeze()


async def precise_sleep(seconds: float) -> None:
    """Sleep on a worker thread. On Windows asyncio.sleep wakes in ~15.6 ms steps, which made the
    60 Hz loop tick at ~57 Hz in alternating 15/31 ms gaps (choppy and slow); time.sleep uses a
    high-resolution timer since Python 3.11."""
    await asyncio.get_running_loop().run_in_executor(None, time.sleep, seconds)


class Pace:
    """Waits for the next tick. Let the bots think before `next()` and read the player's input after it, so that the
    time they take is not added to every key press."""

    def __init__(self, speed: float = 1) -> None:
        self.at = time.perf_counter()
        self.speed = speed  # times as fast as the game

    async def next(self) -> None:
        self.at += 1 / 60 / self.speed
        left = self.at - time.perf_counter()
        if left > 0:
            await precise_sleep(left)
        else:  # a little late: catch up over the next ticks; far behind (a slow bot): carry on from now
            self.at = max(self.at, time.perf_counter() - 0.05)
        for _ in range(3):  # take in what arrived meanwhile: read the socket, wake the reader, let it finish
            await asyncio.sleep(0)
