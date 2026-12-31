"""Speed 10: training first on the fast cores; and nothing of it anywhere else."""
import subprocess
import sys

import pytest

from allen_bot import cores

LOOK = "import ctypes; from allen_bot import cores; ok = cores.first(); print(int(ok), ctypes.CDLL(None).qos_class_self() if __import__('sys').platform == 'darwin' else 0)"


def _said(monkeypatch, on: str) -> list[str]:
    monkeypatch.setenv("ALLEN_CORES", on)
    return subprocess.run([sys.executable, "-c", LOOK], capture_output=True, text=True, check=True).stdout.split()


def test_it_can_be_switched_off(monkeypatch):
    assert _said(monkeypatch, "0")[0] == "0"


@pytest.mark.skipif(sys.platform != "darwin", reason="the laptop's cores")
def test_the_mac_takes_it(monkeypatch):
    assert _said(monkeypatch, "1") == ["1", str(cores.URGENT)]


@pytest.mark.skipif(sys.platform == "darwin", reason="elsewhere")
def test_elsewhere_nothing_happens(monkeypatch):
    assert _said(monkeypatch, "1")[0] == "0"
