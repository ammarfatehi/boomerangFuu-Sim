"""Who gets the fast cores (Speed 10).

Half of the laptop's twelve cores are slow ones, and a round of play is over when its slowest worker is. macOS puts work that is marked as urgent on the fast cores first; `first()` marks the thread
that calls it, so the trainer and its workers go before checks, exams, tests and all else there. Elsewhere it does nothing. ALLEN_CORES=0: nobody is marked."""
from __future__ import annotations

import os
import sys

URGENT = 0x19  # QOS_CLASS_USER_INITIATED in <sys/qos.h>
CHECKS = ("torch", "allen_bot.env", "allen_bot.policy", "allen_bot.snapshot", "allen_bot.lstm", "allen_bot.fastnet")  # what the processes of a check load (`crew`)
_settings: dict | None = None  # of `crew`, when its first helper was asked for


def crew(*modules: str):
    """Where helpers (workers, processes of a pool) come from; use it like multiprocessing.get_context(). Linux: all are copies of one process that has loaded `modules`, so they share that
    memory, 0.3 GB each otherwise, and need not load it again (Speed 12). Elsewhere every helper starts from nothing, as before; also when the settings have changed since that process
    began, for it would not know them. ALLEN_CREW=0: always from nothing."""
    global _settings
    import multiprocessing as mp
    if sys.platform != "linux" or os.environ.get("ALLEN_CREW", "1") == "0":
        return mp.get_context("spawn")
    now = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    if _settings is None:
        _settings = now
        mp.set_forkserver_preload(list(modules))
    return mp.get_context("forkserver" if now == _settings else "spawn")


def first() -> bool:
    """This thread goes before the others of the machine. True if the system took it."""
    if sys.platform != "darwin" or os.environ.get("ALLEN_CORES", "1") == "0":
        return False
    import ctypes
    try:
        return ctypes.CDLL(None).pthread_set_qos_class_self_np(URGENT, 0) == 0
    except (OSError, AttributeError):
        return False


def aside(threads: int = 4) -> bool:
    """On the PC: this program and all that it starts stay on the last few threads of the processor. Priorities do not help there: eight busy programs on the Windows side slow the trainings in WSL
    to half, "idle" or not; tied to four threads they do not (Speed 10)."""
    n = os.cpu_count() or 1
    if n < 12 or os.environ.get("ALLEN_CORES", "1") == "0":
        return False
    try:
        if sys.platform == "win32":
            import ctypes
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            return bool(k.SetProcessAffinityMask(k.GetCurrentProcess(), ((1 << threads) - 1) << (n - threads)))
        if sys.platform == "linux" and "microsoft" in os.uname().release.lower():
            os.sched_setaffinity(0, range(n - threads, n))
            return True
    except (OSError, AttributeError):
        pass
    return False
