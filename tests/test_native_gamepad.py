"""Decoding of controller reports and which of several controllers counts (scripts/native_gamepad.py)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from native_gamepad import NativeGamepad, decode_dualsense

IDLE = bytes.fromhex("3191807f81800000010800000006513a")  # recorded from a DualSense over Bluetooth


def bt(b0=0x08, b1=0, lx=0x80, ly=0x80):
    d = bytearray(IDLE)
    d[2], d[3], d[9], d[10] = lx, ly, b0, b1
    return bytes(d)


def usb(b0=0x08, b1=0, lx=0x80, ly=0x80):
    return bytes([0x01, lx, ly, 0x80, 0x80, 0, 0, 1, b0, b1, 0, 0, 0, 0, 0, 0])


def simple(b0=0x08, b1=0, lx=0x80, ly=0x80):
    return bytes([0x01, lx, ly, 0x80, 0x80, b0, b1, 0, 0, 0])


def pressed(d):
    return {k for k in ("throw", "dash", "slash", "restart") if d[k]}


@pytest.mark.parametrize("make", [bt, usb, simple])
@pytest.mark.parametrize(("b0", "b1", "want"), [
    (0x08, 0x00, set()),
    (0x18, 0x00, {"slash"}),  # square
    (0x28, 0x00, {"dash"}),  # cross
    (0x48, 0x00, {"throw"}),  # circle
    (0x88, 0x00, {"throw"}),  # triangle
    (0x08, 0x01, {"slash"}),  # L1
    (0x08, 0x02, {"throw"}),  # R1
    (0x08, 0x04, {"dash"}),  # L2
    (0x08, 0x08, {"throw"}),  # R2
    (0x08, 0x10, set()),  # create
    (0x08, 0x20, {"restart"}),  # options
])
def test_dualsense_buttons(make, b0, b1, want):
    d = decode_dualsense(make(b0, b1))
    assert pressed(d) == want
    assert (d["stick_x"], d["stick_y"], d["dpad_x"], d["dpad_y"]) == (0, 0, 0, 0)


@pytest.mark.parametrize("make", [bt, usb, simple])
def test_dualsense_directions(make):
    for lx, ly, want in [(255, 128, (1, 0)), (0, 128, (-1, 0)), (128, 0, (0, 1)), (128, 255, (0, -1))]:
        d = decode_dualsense(make(lx=lx, ly=ly))
        assert (d["stick_x"], d["stick_y"]) == pytest.approx(want, abs=0.01)
    hats = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 0)]
    for hat, want in enumerate(hats):
        d = decode_dualsense(make(hat))
        assert (d["dpad_x"], d["dpad_y"]) == want


def test_other_reports_are_ignored():
    assert decode_dualsense(b"") is None
    assert decode_dualsense(bytes([0x30]) + bytes(15)) is None
    assert decode_dualsense(bytes([0x31, 0x02]) + bytes(14)) is None


def pad(*sony):
    p = NativeGamepad()
    for i in sony:
        p._devices[i] = (f"DualSense {i}", True)
    return p


def test_idle_controllers_do_not_disturb_the_one_in_use():
    p = pad(1, 2)
    p._report(1, bt(), 0.0)
    assert p.state().connected and p.state().name == "DualSense 1"
    p._report(2, bt(0x48), 0.01)  # somebody picks up the second
    assert p.state().throw and p.state().name == "DualSense 2"
    p._report(1, bt(), 0.02)
    assert p.state().throw
    p._report(1, bt(0x28), 0.03)  # not while the second is in use
    assert pressed(vars(p.state())) == {"throw"}
    p._report(2, bt(), 0.04)
    p._report(1, bt(0x28), 0.05)
    assert pressed(vars(p.state())) == {"dash"}


def test_only_the_loss_of_the_one_in_use_matters():
    p = pad(1, 2)
    p._report(1, bt(0x48), 0.0)
    p._removed(2)
    assert p.state().connected and p.state().throw
    p._removed(1)
    assert not p.state().connected and not p.state().throw


def test_unknown_controller_is_left_to_the_browser():
    p = NativeGamepad()
    p._devices[1] = ("Xbox", False)
    p._report(1, usb(0x28), 0.0)
    assert not p.state().connected


def test_switch_pro_still_works():
    p = NativeGamepad()
    p._devices[1] = ("Pro Controller", False)
    idle = bytes([0x30, 0, 0, 0, 0, 0, 0x00, 0x08, 0x80, 0, 0, 0])
    p._report(1, idle, 0.0)
    assert p.state().connected
    for i, (byte, bit, want) in enumerate([(3, 0x08, "throw"), (3, 0x04, "dash"), (3, 0x01, "slash"), (4, 0x02, "restart")]):
        d = bytearray(idle)
        d[byte] = bit
        p._report(1, bytes(d), 0.1 + i)
        assert pressed(vars(p.state())) == {want}
