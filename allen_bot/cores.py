"""Who gets the fast cores (Speed 10).

Half of the laptop's twelve cores are slow ones, and a round of play is over when its slowest worker is. macOS puts work that is marked as urgent on the fast cores first; `first()` marks the thread
that calls it, so the trainer and its workers go before checks, exams, tests and all else there. Elsewhere it does nothing. ALLEN_CORES=0: nobody is marked."""
from __future__ import annotations

import os
import sys

URGENT = 0x19  # QOS_CLASS_USER_INITIATED in <sys/qos.h>


def first() -> bool:
    """This thread goes before the others of the machine. True if the system took it."""
    if sys.platform != "darwin" or os.environ.get("ALLEN_CORES", "1") == "0":
        return False
    import ctypes
    try:
        return ctypes.CDLL(None).pthread_set_qos_class_self_np(URGENT, 0) == 0
    except (OSError, AttributeError):
        return False
