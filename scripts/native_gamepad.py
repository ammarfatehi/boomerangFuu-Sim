"""Native (IOKit HID) Switch Pro Controller reader for the playtest server — macOS only.

Why: the browser Gamepad API in Chromium (Chrome/Edge) is *sampled* by a background
thread every ~16 ms, completely unsynchronised with the controller's own report clock
(~15 ms over Bluetooth). That alone adds 0-16 ms (avg ~8 ms) of jitter/latency on top of
the hardware. Reading the HID input reports directly gives us each report the instant
the OS receives it (<0.1 ms), and lets the server feed it straight into the sim.

Decodes the standard Switch Pro "full" input report 0x30 (also used by licensed Pro
controllers). Runs a private CFRunLoop on a daemon thread; consumers read `state()` or
register a listener that is called (from the HID thread) on every changed report.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

STICK_DEADZONE = 0.16


@dataclass
class PadState:
    connected: bool = False
    name: str = ""
    seq: int = 0
    t: float = 0.0  # perf_counter() timestamp of the HID report
    stick_x: float = 0.0
    stick_y: float = 0.0
    throw: bool = False
    dash: bool = False
    slash: bool = False
    restart: bool = False
    dpad_x: int = 0
    dpad_y: int = 0
    raw_buttons: tuple[int, int, int] = (0, 0, 0)
    report_hz: float = 0.0
    extra: dict = field(default_factory=dict)

    def move(self) -> tuple[float, float]:
        if self.stick_x or self.stick_y:
            return self.stick_x, self.stick_y
        if self.dpad_x or self.dpad_y:
            n = (self.dpad_x * self.dpad_x + self.dpad_y * self.dpad_y) ** 0.5
            return self.dpad_x / n, self.dpad_y / n
        return 0.0, 0.0


class _AxisCal:
    """Auto-ranging calibration for a 12-bit stick axis (center from first idle reports)."""

    def __init__(self) -> None:
        self.center: float | None = None
        self.lo = 1200.0  # conservative initial half-ranges; expand as the stick travels
        self.hi = 1200.0

    def norm(self, raw: int) -> float:
        if self.center is None:
            self.center = float(raw)
        d = raw - self.center
        if d > 0:
            self.hi = max(self.hi, d)
            return min(1.0, d / self.hi)
        self.lo = max(self.lo, -d)
        return max(-1.0, d / self.lo)


def decode_report(data: bytes, cal: tuple[_AxisCal, _AxisCal]) -> dict | None:
    if len(data) < 12 or data[0] != 0x30:
        return None
    b_right, b_shared, b_left = data[3], data[4], data[5]
    lx = data[6] | ((data[7] & 0x0F) << 8)
    ly = (data[7] >> 4) | (data[8] << 4)
    x = cal[0].norm(lx)
    y = cal[1].norm(ly)  # Switch report: +Y is up already
    mag = (x * x + y * y) ** 0.5
    if mag > STICK_DEADZONE:
        s = min(1.0, (mag - STICK_DEADZONE) / (1.0 - STICK_DEADZONE))
        sx, sy = x / mag * s, y / mag * s
    else:
        sx = sy = 0.0
    # Byte 3 (right): Y=01 X=02 B=04 A=08 R=40 ZR=80
    # Byte 4 (shared): minus=01 plus=02 ...
    # Byte 5 (left):  down=01 up=02 right=04 left=08 L=40 ZL=80
    return {
        "stick_x": sx,
        "stick_y": sy,
        "throw": bool(b_right & (0x08 | 0x02 | 0x40 | 0x80)),  # A, X, R, ZR
        "dash": bool((b_right & 0x04) or (b_left & 0x80)),  # B, ZL
        "slash": bool((b_right & 0x01) or (b_left & 0x40)),  # Y, L
        "restart": bool(b_shared & 0x02),  # Plus
        "dpad_x": (1 if b_left & 0x04 else 0) - (1 if b_left & 0x08 else 0),
        "dpad_y": (1 if b_left & 0x02 else 0) - (1 if b_left & 0x01 else 0),
        "raw_buttons": (b_right, b_shared, b_left),
    }


class NativeGamepad:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = PadState()
        self._listeners: list[Callable[[PadState], None]] = []
        self._thread: threading.Thread | None = None
        self._keep: list = []
        self._cal: dict[int, tuple[_AxisCal, _AxisCal]] = {}
        self._report_times: list[float] = []
        self.available = sys.platform == "darwin"
        self.error: str | None = None

    def state(self) -> PadState:
        with self._lock:
            return self._state

    def add_listener(self, fn: Callable[[PadState], None]) -> None:
        with self._lock:
            self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[PadState], None]) -> None:
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    def start(self) -> bool:
        if not self.available or self._thread is not None:
            return self.available
        self._thread = threading.Thread(target=self._run, name="native-gamepad", daemon=True)
        self._thread.start()
        return True

    def _notify(self) -> None:
        with self._lock:
            st = self._state
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(st)
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ HID thread
    def _run(self) -> None:
        try:
            self._run_inner()
        except Exception as exc:  # noqa: BLE001 - never take the server down
            self.error = str(exc)
            print(f"[native_gamepad] disabled: {exc}")

    def _run_inner(self) -> None:
        iokit = ctypes.cdll.LoadLibrary(ctypes.util.find_library("IOKit"))
        cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))
        P = ctypes.c_void_p
        cf.CFStringCreateWithCString.restype = P
        cf.CFStringCreateWithCString.argtypes = [P, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFNumberCreate.restype = P
        cf.CFNumberCreate.argtypes = [P, ctypes.c_int, ctypes.c_void_p]
        cf.CFDictionaryCreateMutable.restype = P
        cf.CFDictionaryCreateMutable.argtypes = [P, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
        cf.CFDictionarySetValue.argtypes = [P, P, P]
        cf.CFRunLoopGetCurrent.restype = P
        cf.CFRunLoopRun.argtypes = []
        cf.CFStringGetCString.argtypes = [P, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        cf.CFGetTypeID.argtypes = [P]
        cf.CFGetTypeID.restype = ctypes.c_ulong
        cf.CFStringGetTypeID.restype = ctypes.c_ulong
        iokit.IOHIDManagerCreate.restype = P
        iokit.IOHIDManagerCreate.argtypes = [P, ctypes.c_uint32]
        iokit.IOHIDManagerSetDeviceMatching.argtypes = [P, P]
        iokit.IOHIDManagerOpen.argtypes = [P, ctypes.c_uint32]
        iokit.IOHIDManagerScheduleWithRunLoop.argtypes = [P, P, P]
        iokit.IOHIDDeviceGetProperty.restype = P
        iokit.IOHIDDeviceGetProperty.argtypes = [P, P]
        report_cb_t = ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_long,
        )
        device_cb_t = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
        iokit.IOHIDDeviceRegisterInputReportCallback.argtypes = [
            P, ctypes.POINTER(ctypes.c_uint8), ctypes.c_long, report_cb_t, ctypes.c_void_p,
        ]
        iokit.IOHIDManagerRegisterDeviceMatchingCallback.argtypes = [P, device_cb_t, ctypes.c_void_p]
        iokit.IOHIDManagerRegisterDeviceRemovalCallback.argtypes = [P, device_cb_t, ctypes.c_void_p]

        utf8 = 0x08000100

        def cfstr(s: str):
            return cf.CFStringCreateWithCString(None, s.encode(), utf8)

        def cfnum(n: int):
            v = ctypes.c_int(n)
            return cf.CFNumberCreate(None, 9, ctypes.byref(v))

        def product(dev) -> str:
            ref = iokit.IOHIDDeviceGetProperty(dev, cfstr("Product"))
            if not ref or cf.CFGetTypeID(ref) != cf.CFStringGetTypeID():
                return "Gamepad"
            buf = ctypes.create_string_buffer(256)
            cf.CFStringGetCString(ref, buf, 256, utf8)
            return buf.value.decode(errors="replace")

        def on_report(_ctx, _res, sender, _type, _rid, report, length):
            t = time.perf_counter()
            dev_key = int(sender or 0)
            cal = self._cal.setdefault(dev_key, (_AxisCal(), _AxisCal()))
            dec = decode_report(bytes(report[: min(length, 16)]), cal)
            if dec is None:
                return
            rts = self._report_times
            rts.append(t)
            if len(rts) > 64:
                del rts[:-64]
            hz = (len(rts) - 1) / (rts[-1] - rts[0]) if len(rts) > 8 else 0.0
            with self._lock:
                prev = self._state
                changed = (
                    not prev.connected
                    or dec["raw_buttons"] != prev.raw_buttons
                    or abs(dec["stick_x"] - prev.stick_x) > 1e-3
                    or abs(dec["stick_y"] - prev.stick_y) > 1e-3
                )
                new = PadState(
                    connected=True,
                    name=prev.name or "Pro Controller",
                    seq=prev.seq + (1 if changed else 0),
                    t=t if changed else prev.t,
                    report_hz=hz,
                    **dec,
                )
                self._state = new
                listeners = list(self._listeners) if changed else []
            for fn in listeners:
                try:
                    fn(new)
                except Exception:  # noqa: BLE001
                    pass

        report_cb = report_cb_t(on_report)

        def on_match(_ctx, _res, _sender, dev):
            buf = (ctypes.c_uint8 * 1024)()
            self._keep.append(buf)
            iokit.IOHIDDeviceRegisterInputReportCallback(dev, buf, 1024, report_cb, None)
            name = product(dev)
            with self._lock:
                self._state = PadState(connected=True, name=name, seq=self._state.seq + 1)
            print(f"[native_gamepad] connected: {name}")
            self._notify()

        def on_remove(_ctx, _res, _sender, _dev):
            with self._lock:
                self._state = PadState(connected=False, seq=self._state.seq + 1)
            self._cal.clear()
            print("[native_gamepad] disconnected")
            self._notify()

        match_cb = device_cb_t(on_match)
        remove_cb = device_cb_t(on_remove)
        self._keep += [report_cb, match_cb, remove_cb]

        mgr = iokit.IOHIDManagerCreate(None, 0)
        match = cf.CFDictionaryCreateMutable(None, 0, None, None)
        cf.CFDictionarySetValue(match, cfstr("PrimaryUsagePage"), cfnum(1))
        cf.CFDictionarySetValue(match, cfstr("PrimaryUsage"), cfnum(5))
        iokit.IOHIDManagerSetDeviceMatching(mgr, match)
        iokit.IOHIDManagerRegisterDeviceMatchingCallback(mgr, match_cb, None)
        iokit.IOHIDManagerRegisterDeviceRemovalCallback(mgr, remove_cb, None)
        iokit.IOHIDManagerScheduleWithRunLoop(mgr, cf.CFRunLoopGetCurrent(), cfstr("kCFRunLoopDefaultMode"))
        rc = iokit.IOHIDManagerOpen(mgr, 0)
        if rc != 0:
            raise RuntimeError(f"IOHIDManagerOpen failed ({rc}); grant Input Monitoring permission?")
        self._keep.append(mgr)
        cf.CFRunLoopRun()


_singleton: NativeGamepad | None = None


def get_native_gamepad() -> NativeGamepad:
    global _singleton
    if _singleton is None:
        _singleton = NativeGamepad()
        _singleton.start()
    return _singleton


if __name__ == "__main__":
    pad = get_native_gamepad()
    last = -1
    end = time.time() + float(sys.argv[1] if len(sys.argv) > 1 else 10)
    while time.time() < end:
        s = pad.state()
        if s.seq != last:
            last = s.seq
            print(f"{s.name} seq={s.seq} hz={s.report_hz:.1f} stick=({s.stick_x:+.2f},{s.stick_y:+.2f}) "
                  f"throw={s.throw} dash={s.dash} slash={s.slash} dpad=({s.dpad_x},{s.dpad_y})")
        time.sleep(0.005)
