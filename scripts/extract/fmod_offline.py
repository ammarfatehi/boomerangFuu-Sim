"""Plays the game's sound events with the game's own FMOD library, faster than real time, into memory.

FMOD Studio 2.01, driven through ctypes. Output is the library's offline WAV writer: every Studio update mixes exactly
one block, so a sound's place in the file is known to the sample.
"""
from __future__ import annotations

import ctypes as C
import wave
from collections.abc import Callable
from ctypes import byref, c_float, c_int, c_uint, c_void_p
from pathlib import Path

import numpy as np

RATE, BLOCK = 48000, 1024
HEADER = 0x00020100
WAV_OFFLINE, STEREO = 5, 3  # FMOD_OUTPUTTYPE_WAVWRITER_NRT, FMOD_SPEAKERMODE_STEREO
STOPPED, STOPPING = 2, 4


class Vec(C.Structure):
    _fields_ = [("x", c_float), ("y", c_float), ("z", c_float)]


class Pose(C.Structure):
    _fields_ = [("pos", Vec), ("vel", Vec), ("fwd", Vec), ("up", Vec)]


def pose(p: tuple[float, float, float]) -> Pose:
    return Pose(Vec(*p), Vec(), Vec(0, 0, 1), Vec(0, 1, 0))


class Player:
    """One offline FMOD session. The listener sits at the origin looking along +z, +x to its right."""

    def __init__(self, data: Path, wav: Path, headroom: float = 0.25):
        self.dll = C.WinDLL(str(data / "Plugins/x86_64/fmodstudio.dll"))
        self.wav, self.headroom = wav, headroom
        self.sys = c_void_p()
        self.ok("FMOD_Studio_System_Create", byref(self.sys), c_uint(HEADER))
        core = c_void_p()
        self.ok("FMOD_Studio_System_GetCoreSystem", self.sys, byref(core))
        self.ok("FMOD_System_SetOutput", core, c_int(WAV_OFFLINE))
        self.ok("FMOD_System_SetSoftwareFormat", core, c_int(RATE), c_int(STEREO), c_int(0))
        self.path = C.create_string_buffer(str(wav).encode())
        # synchronous update: a sound starts on the block it is asked for
        self.ok("FMOD_Studio_System_Initialize", self.sys, c_int(512), c_uint(4), c_uint(3), self.path)
        self.banks = []
        for name in ("Master Bank.bank", "Master Bank.strings.bank"):
            b = c_void_p()
            self.ok("FMOD_Studio_System_LoadBankFile", self.sys, str(data / "StreamingAssets" / name).encode(), c_uint(0), byref(b))
            self.banks.append(b)
        self.ok("FMOD_Studio_Bank_LoadSampleData", self.banks[0])
        self.ok("FMOD_Studio_System_FlushSampleLoading", self.sys)
        self.master = c_void_p()
        self.ok("FMOD_System_GetMasterChannelGroup", core, byref(self.master))
        ear = pose((0, 0, 0))
        self.ok("FMOD_Studio_System_SetListenerAttributes", self.sys, c_int(0), byref(ear), None)
        # what AudioManager.Start leaves running, at the default volume settings
        for snap, param, v in (("SFXVolume", "sfxBusVolume", 10), ("MusicVolume", "musicBusVolume", 10), ("MusicFilter", "musicFilter", 0), ("TimeScale", None, 0)):
            i = self.make(f"snapshot:/{snap}")
            if param:
                self.set(i, param, v)
            self.ok("FMOD_Studio_EventInstance_Start", i)
        bus = c_void_p()
        self.ok("FMOD_Studio_System_GetBus", self.sys, b"bus:/", byref(bus))
        self.ok("FMOD_Studio_Bus_SetVolume", bus, c_float(headroom))
        self.update(20)

    def ok(self, name: str, *args: object) -> None:
        r = getattr(self.dll, name)(*args)
        if r:
            raise RuntimeError(f"{name}: FMOD error {r}")

    def make(self, path: str) -> c_void_p:
        d, i = c_void_p(), c_void_p()
        self.ok("FMOD_Studio_System_GetEvent", self.sys, path.encode(), byref(d))
        self.ok("FMOD_Studio_EventDescription_CreateInstance", d, byref(i))
        return i

    def set(self, i: c_void_p, name: str, v: float) -> None:
        self.ok("FMOD_Studio_EventInstance_SetParameterByName", i, name.encode(), c_float(v), c_int(1))

    def update(self, blocks: int = 1) -> None:
        for _ in range(blocks):
            self.ok("FMOD_Studio_System_Update", self.sys)

    @property
    def n(self) -> int:
        """Blocks written so far, by the mixer's own clock."""
        clock = C.c_ulonglong()
        self.ok("FMOD_ChannelGroup_GetDSPClock", self.master, byref(clock), None)
        return clock.value // BLOCK

    def start(self, path: str, pos: tuple[float, float, float] = (0, 0, 60), **params: float) -> c_void_p:
        i = self.make(path)
        p = pose(pos)
        self.ok("FMOD_Studio_EventInstance_Set3DAttributes", i, byref(p))
        for k, v in params.items():
            self.set(i, k, v)
        self.ok("FMOD_Studio_EventInstance_Start", i)
        return i

    def state(self, i: c_void_p) -> int:
        q = c_int()
        self.ok("FMOD_Studio_EventInstance_GetPlaybackState", i, byref(q))
        return q.value

    def position(self, i: c_void_p) -> int:
        """Milliseconds along its timeline."""
        q = c_int()
        self.ok("FMOD_Studio_EventInstance_GetTimelinePosition", i, byref(q))
        return q.value

    def stop(self, i: c_void_p) -> None:
        """With its fade."""
        self.ok("FMOD_Studio_EventInstance_Stop", i, c_int(0))

    def running(self, i: c_void_p) -> bool:
        return self.state(i) != STOPPED

    def play(
        self,
        path: str,
        pos: tuple[float, float, float] = (0, 0, 60),
        seconds: float = 9.0,
        cut: float | None = None,
        automate: Callable[[float], dict[str, float]] | None = None,
        **params: float,
    ) -> tuple[int, int]:
        """Plays one event alone; its first and last block. `cut`: ask it to stop (with its fade) after that long."""
        a = self.n
        i = self.start(path, pos, **params)
        asked = False
        while True:
            t = (self.n - a) * BLOCK / RATE
            if automate:
                for k, v in automate(t).items():
                    self.set(i, k, v)
            if cut is not None and t >= cut and not asked:
                self.ok("FMOD_Studio_EventInstance_Stop", i, c_int(0))
                asked = True
            self.update()
            if (self.n - a > 2 and not self.running(i)) or t > seconds:
                break
        if self.running(i):
            self.ok("FMOD_Studio_EventInstance_Stop", i, c_int(1))
        self.ok("FMOD_Studio_EventInstance_Release", i)
        self.update(4)
        b = self.n
        self.update(4)
        return a, b

    def most(self, path: str, tries: int = 16) -> int | None:
        """How many of one event the game lets sound at once (the oldest gives way); None if it has no limit.

        They start one block after the other: those asked for in the same block are all let through."""

        def sounding(i: c_void_p) -> bool:
            hidden = c_int()
            self.ok("FMOD_Studio_EventInstance_IsVirtual", i, byref(hidden))
            return self.state(i) not in (STOPPED, STOPPING) and not hidden.value

        one = self.start(path)
        life = 0
        while life <= tries:  # short ones are over before the last has begun
            self.update()
            if life > 1 and not self.running(one):
                break
            life += 1
        self.ok("FMOD_Studio_EventInstance_Stop", one, c_int(1))
        self.update(6)
        all_of_them = [one]
        for _ in range(tries):
            all_of_them.append(self.start(path))
            self.update()
        self.update()
        left = sum(sounding(i) for i in all_of_them[1:])
        tries = min(tries, life - 2)
        for i in all_of_them:
            self.ok("FMOD_Studio_EventInstance_Stop", i, c_int(1))
            self.ok("FMOD_Studio_EventInstance_Release", i)
        self.update(6)
        return left if left < tries else None

    def close(self) -> np.ndarray:
        """Everything played so far, as (samples, 2), at the game's own level."""
        self.ok("FMOD_Studio_System_Release", self.sys)
        with wave.open(str(self.wav)) as w:
            assert w.getsampwidth() == 2 and w.getframerate() == RATE
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels())
        return x.astype(np.float32) / 32768 / self.headroom
