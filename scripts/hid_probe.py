"""Hardware-layer gamepad probe (macOS IOKit HID, no dependencies).

Timestamps every raw HID input report from connected gamepads/joysticks so we can see
the true device report rate and whether reports arrive only on change.

    .venv/bin/python scripts/hid_probe.py [seconds]
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
import time

iokit = ctypes.cdll.LoadLibrary(ctypes.util.find_library("IOKit"))
cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))

CFTypeRef = ctypes.c_void_p
cf.CFStringCreateWithCString.restype = CFTypeRef
cf.CFStringCreateWithCString.argtypes = [CFTypeRef, ctypes.c_char_p, ctypes.c_uint32]
cf.CFNumberCreate.restype = CFTypeRef
cf.CFNumberCreate.argtypes = [CFTypeRef, ctypes.c_int, ctypes.c_void_p]
cf.CFDictionaryCreateMutable.restype = CFTypeRef
cf.CFDictionaryCreateMutable.argtypes = [CFTypeRef, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
cf.CFDictionarySetValue.argtypes = [CFTypeRef, CFTypeRef, CFTypeRef]
cf.CFRunLoopGetCurrent.restype = CFTypeRef
cf.CFRunLoopRunInMode.argtypes = [CFTypeRef, ctypes.c_double, ctypes.c_bool]
cf.CFSetGetCount.restype = ctypes.c_long
cf.CFSetGetCount.argtypes = [CFTypeRef]
cf.CFSetGetValues.argtypes = [CFTypeRef, ctypes.POINTER(CFTypeRef)]
cf.CFStringGetCString.argtypes = [CFTypeRef, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
cf.CFGetTypeID.argtypes = [CFTypeRef]
cf.CFGetTypeID.restype = ctypes.c_ulong
cf.CFStringGetTypeID.restype = ctypes.c_ulong
cf.CFNumberGetValue.argtypes = [CFTypeRef, ctypes.c_int, ctypes.c_void_p]

iokit.IOHIDManagerCreate.restype = CFTypeRef
iokit.IOHIDManagerCreate.argtypes = [CFTypeRef, ctypes.c_uint32]
iokit.IOHIDManagerSetDeviceMatching.argtypes = [CFTypeRef, CFTypeRef]
iokit.IOHIDManagerOpen.argtypes = [CFTypeRef, ctypes.c_uint32]
iokit.IOHIDManagerCopyDevices.restype = CFTypeRef
iokit.IOHIDManagerCopyDevices.argtypes = [CFTypeRef]
iokit.IOHIDManagerScheduleWithRunLoop.argtypes = [CFTypeRef, CFTypeRef, CFTypeRef]
iokit.IOHIDDeviceGetProperty.restype = CFTypeRef
iokit.IOHIDDeviceGetProperty.argtypes = [CFTypeRef, CFTypeRef]
REPORT_CB = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_long,
)
iokit.IOHIDDeviceRegisterInputReportCallback.argtypes = [
    CFTypeRef, ctypes.POINTER(ctypes.c_uint8), ctypes.c_long, REPORT_CB, ctypes.c_void_p,
]

UTF8 = 0x08000100
kCFNumberIntType = 9


def cfstr(s: str) -> CFTypeRef:
    return cf.CFStringCreateWithCString(None, s.encode(), UTF8)


def cfnum(n: int) -> CFTypeRef:
    v = ctypes.c_int(n)
    return cf.CFNumberCreate(None, kCFNumberIntType, ctypes.byref(v))


def prop(dev: CFTypeRef, key: str) -> object:
    ref = iokit.IOHIDDeviceGetProperty(dev, cfstr(key))
    if not ref:
        return None
    if cf.CFGetTypeID(ref) == cf.CFStringGetTypeID():
        buf = ctypes.create_string_buffer(256)
        cf.CFStringGetCString(ref, buf, 256, UTF8)
        return buf.value.decode(errors="replace")
    v = ctypes.c_int()
    cf.CFNumberGetValue(ref, kCFNumberIntType, ctypes.byref(v))
    return v.value


def main() -> None:
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    mgr = iokit.IOHIDManagerCreate(None, 0)
    match = cf.CFDictionaryCreateMutable(None, 0, None, None)
    cf.CFDictionarySetValue(match, cfstr("PrimaryUsagePage"), cfnum(1))
    cf.CFDictionarySetValue(match, cfstr("PrimaryUsage"), cfnum(5))
    iokit.IOHIDManagerSetDeviceMatching(mgr, match)
    iokit.IOHIDManagerScheduleWithRunLoop(mgr, cf.CFRunLoopGetCurrent(), cfstr("kCFRunLoopDefaultMode"))
    print("IOHIDManagerOpen:", iokit.IOHIDManagerOpen(mgr, 0))
    devset = iokit.IOHIDManagerCopyDevices(mgr)
    if not devset:
        print("no gamepads found")
        return
    n = cf.CFSetGetCount(devset)
    devs = (CFTypeRef * n)()
    cf.CFSetGetValues(devset, devs)

    stats: dict[int, dict] = {}
    keep = []

    def make_cb(i: int):
        def cb(_ctx, _res, _sender, _type, rid, report, length):
            t = time.perf_counter()
            st = stats[i]
            st["t"].append(t)
            data = bytes(report[: min(length, 64)])
            if data != st["last"]:
                st["changes"] += 1
                st["last"] = data
            st["rid"].add(rid)
            st["len"].add(length)
        return REPORT_CB(cb)

    for i in range(n):
        d = devs[i]
        info = {k: prop(d, k) for k in ("Product", "Transport", "VendorID", "ProductID", "ReportInterval", "MaxInputReportSize")}
        print(f"device {i}: {info}")
        stats[i] = {"t": [], "changes": 0, "last": b"", "rid": set(), "len": set(), "info": info}
        buf = (ctypes.c_uint8 * 1024)()
        cbf = make_cb(i)
        keep += [buf, cbf]
        iokit.IOHIDDeviceRegisterInputReportCallback(d, buf, 1024, cbf, None)

    print(f"listening {secs:.1f}s — wiggle the left stick / press buttons...")
    end = time.perf_counter() + secs
    while time.perf_counter() < end:
        cf.CFRunLoopRunInMode(cfstr("kCFRunLoopDefaultMode"), 0.05, False)

    for i, st in stats.items():
        ts = st["t"]
        if len(ts) < 2:
            print(f"device {i}: {len(ts)} reports (device may only report on change)")
            continue
        dts = sorted((b - a) * 1000 for a, b in zip(ts, ts[1:]))
        q = lambda p: dts[min(len(dts) - 1, int(len(dts) * p))]
        print(
            f"device {i} ({st['info']['Product']}): {len(ts)} reports = {len(ts) / secs:.1f} Hz, "
            f"{st['changes']} distinct; report ids {sorted(st['rid'])} lens {sorted(st['len'])}; "
            f"interval ms p10 {q(0.1):.2f} p50 {q(0.5):.2f} p90 {q(0.9):.2f} max {dts[-1]:.2f}"
        )
        print("  last report:", st["last"][:24].hex(" "))


if __name__ == "__main__":
    main()
