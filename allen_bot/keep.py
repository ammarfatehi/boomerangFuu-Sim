"""Speed 34: the pictures of the maps that never change are worked out once per machine, not in every process.

To set up an environment with all 79 maps took 17 s on the laptop and 31 s on the PC, nearly all of it for where there is floor, where a wall stands between two cells, how near the next drop is: the
same numbers every time. In half of the tests that start one it was most of the test. With the 6 maps of a training it is a second or two per worker, check and exam.

`install()` (env.py and quickexam.py say so; ALLEN_KEPT=0: not) puts a layer around the functions of MAKERS: what they said about a map comes from ~/.cache/allen_bot, like the route tables
(goals.kept). The name of the file is all it depends on: what the function was given and the source of all files that work it out. Nobody may write into such a picture: they are read-only.
The match bot alone does not use this: it works them out and writes nothing."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import pickle
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

MAKERS = (("livemap", "floor_picture"), ("zonenav", "_own_side"), ("zonenav", "_block_fields"), ("mapgrid", "raster"), ("edges", "drops"), ("ways", "water"), ("maptruth", "floor_edges"))
SOURCES = ("edges", "livemap", "mapgrid", "maptruth", "nav", "physics", "portals", "ways", "zonenav")  # all of them for each: a change to one of them costs one more start, a forgotten one wrong pictures (test_keep.py)
DAYS = 3
_here: dict = {}
_state = {"source": None, "tidy": False}


def _add(h, x) -> None:
    if isinstance(x, np.ndarray):
        h.update(f"{x.dtype.str}{x.shape}".encode()); h.update(np.ascontiguousarray(x).data if x.size else b"")
    elif isinstance(x, tuple):
        h.update(b"(")
        for y in x: _add(h, y)
        h.update(b")")
    else:
        h.update(json.dumps(x, sort_keys=True, default=lambda v: np.asarray(v).tolist()).encode())


def _source() -> bytes:
    if _state["source"] is None:
        _state["source"] = b"1" + np.__version__.encode() + b"".join(hashlib.sha1((Path(__file__).parent / f"{m}.py").read_bytes().replace(b"\r\n", b"\n")).digest() for m in SOURCES)
    return _state["source"]


def _hands_off(x):
    if isinstance(x, np.ndarray): x.flags.writeable = False
    elif isinstance(x, (tuple, list)):
        for y in x: _hands_off(y)
    return x


def _write(f: Path, x) -> None:
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=f.parent, prefix="map_", suffix=".tmp", delete=False) as g:
            g.write(zlib.compress(pickle.dumps(x, protocol=5), 1))
        os.replace(g.name, f)
        if not _state["tidy"]:  # once per process: older code's, unread for three days
            _state["tidy"] = True
            for old in f.parent.glob("map_*"):
                if time.time() - old.stat().st_mtime > DAYS * 86400: old.unlink()
    except OSError:
        pass


def kept(name: str, make):
    def ask(*a):
        h = hashlib.sha1(_source() + name.encode()); _add(h, a); k = h.hexdigest()
        if k not in _here:
            f = Path(os.environ.get("ALLEN_CACHE") or Path.home() / ".cache/allen_bot") / f"map_{name.strip('_')}_{k}.z"
            try:
                x = pickle.loads(zlib.decompress(f.read_bytes()))
                if time.time() - f.stat().st_mtime > 3600: os.utime(f)
            except Exception:  # not there, or not whole
                x = make(*a); _write(f, x)
            _here[k] = _hands_off(x)
        return _here[k]
    ask.make = make
    return ask


def install() -> None:
    if os.environ.get("ALLEN_KEPT") == "0":
        return
    for m, f in MAKERS:
        m = importlib.import_module(f"allen_bot.{m}"); was = getattr(m, f)
        if not hasattr(was, "make"):
            setattr(m, f, kept(f, was))
