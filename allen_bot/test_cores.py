"""Speed 10: training first on the fast cores; and nothing of it anywhere else."""
import os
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


def _who(k):
    import torch  # noqa: F401  (loaded before this process began, when it is a copy)
    return os.getppid(), os.environ.get("ALLEN_CREW_TEST")


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux copies a process that has loaded torch")
def test_helpers_are_copies_of_one_process_and_know_the_settings(monkeypatch):
    monkeypatch.setattr(cores, "_settings", None)
    with cores.crew("torch").Pool(2) as p:
        a = p.map(_who, range(6), chunksize=1)
    assert {x for x, _ in a} != {os.getpid()} and len({x for x, _ in a}) == 1  # not from this process: from the one that loaded torch
    monkeypatch.setenv("ALLEN_CREW_TEST", "new")  # that process does not know this setting
    assert cores.crew("torch").get_start_method() == "spawn"
    with cores.crew("torch").Pool(1) as p:
        assert p.map(_who, [0]) == [(os.getpid(), "new")]
    monkeypatch.delenv("ALLEN_CREW_TEST")
    assert cores.crew("torch").get_start_method() == "forkserver"
    monkeypatch.setenv("ALLEN_CREW", "0")
    assert cores.crew("torch").get_start_method() == "spawn"


def test_elsewhere_every_helper_starts_from_nothing(monkeypatch):
    monkeypatch.setattr(cores.sys, "platform", "darwin")
    assert cores.crew("torch").get_start_method() == "spawn"
