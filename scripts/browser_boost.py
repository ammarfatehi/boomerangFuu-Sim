"""While a match is on, the browser on this PC that shows it goes ahead of background work, as this server does.

With every core busy (training, say) the browser had to wait for its turn, and even an empty page stood still for 30 to
100 ms again and again. Only what is at normal priority is raised, by one step: pages in the background, which the
browser itself has put below that, stay there. `undo` puts everything back. Windows only; elsewhere this does nothing.
"""

from __future__ import annotations

import ctypes
import struct
import sys
from typing import Any

NORMAL, ABOVE = 0x20, 0x8000
BROWSERS = ("chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe", "vivaldi.exe")
_QUERY, _SET = 0x1000, 0x0200  # PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SET_INFORMATION


class _Entry(ctypes.Structure):  # PROCESSENTRY32W
    _fields_ = [("size", ctypes.c_ulong), ("usage", ctypes.c_ulong), ("pid", ctypes.c_ulong), ("heap", ctypes.c_size_t),
                ("module", ctypes.c_ulong), ("threads", ctypes.c_ulong), ("parent", ctypes.c_ulong), ("base", ctypes.c_long),
                ("flags", ctypes.c_ulong), ("name", ctypes.c_wchar * 260)]


def _kernel() -> Any:
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateToolhelp32Snapshot.restype = k.OpenProcess.restype = ctypes.c_void_p
    for f in (k.Process32FirstW, k.Process32NextW):
        f.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Entry)]
    k.GetPriorityClass.argtypes = k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    return k


def _processes(k: Any) -> dict[int, tuple[int, str]]:
    """pid -> (parent, name)"""
    out: dict[int, tuple[int, str]] = {}
    snap = k.CreateToolhelp32Snapshot(2, 0)
    e = _Entry()
    e.size = ctypes.sizeof(_Entry)
    more = k.Process32FirstW(snap, ctypes.byref(e))
    while more:
        out[e.pid] = (e.parent, e.name.lower())
        more = k.Process32NextW(snap, ctypes.byref(e))
    k.CloseHandle(snap)
    return out


def _owner(port: int) -> int | None:
    """The process whose end of a TCP connection has this port."""
    get = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable
    # (family, bytes in a row, where the local port and the pid are in it); TCP_TABLE_OWNER_PID_CONNECTIONS
    for family, row, at_port, at_pid in ((2, 24, 8, 20), (23, 56, 20, 52)):
        size = ctypes.c_ulong(0)
        get(None, ctypes.byref(size), False, family, 4, 0)
        buf = ctypes.create_string_buffer(size.value + 4096)
        size.value = len(buf)
        if get(buf, ctypes.byref(size), False, family, 4, 0):
            continue
        for i in range(struct.unpack_from("<I", buf.raw)[0]):
            if struct.unpack_from(">H", buf.raw, 4 + i * row + at_port)[0] == port:
                return int(struct.unpack_from("<I", buf.raw, 4 + i * row + at_pid)[0])
    return None


class BrowserBoost:
    def __init__(self, page: Any) -> None:
        """`page`: the address (host, port, ...) that the page's connection comes from."""
        self.raised: list[int] = []
        if sys.platform != "win32" or not page or str(page[0]) not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            return
        try:
            k = _kernel()
            pid = _owner(int(page[1]))
            procs = _processes(k)
            if pid is None or procs.get(pid, (0, ""))[1] not in BROWSERS:
                return
            name = procs[pid][1]
            while procs.get(procs[pid][0], (0, ""))[1] == name:
                pid = procs[pid][0]
            self.raised = [p for p, (up, n) in procs.items() if n == name and pid in (p, up) and self._change(k, p, NORMAL, ABOVE)]
        except Exception as exc:  # noqa: BLE001 - the match goes on without it
            print(f"[boost] browser priority left alone: {exc}")

    @staticmethod
    def _change(k: Any, pid: int, was: int, to: int) -> bool:
        h = k.OpenProcess(_QUERY | _SET, False, pid)
        if not h:
            return False
        try:
            return k.GetPriorityClass(h) == was and bool(k.SetPriorityClass(h, to))
        finally:
            k.CloseHandle(h)

    def undo(self) -> None:
        if self.raised:
            k = _kernel()
            now = _processes(k)
            for p in self.raised:
                if now.get(p, (0, ""))[1] in BROWSERS:  # and not another program that got its number since
                    self._change(k, p, ABOVE, NORMAL)
        self.raised = []
