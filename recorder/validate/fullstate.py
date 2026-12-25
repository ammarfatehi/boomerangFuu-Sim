"""Read the mod's full-state recordings (round_*.fs.jsonl.gz, written by recorder/mod/FullState.cs)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path


class FullState:
    """Replays the deltas: `for tick, objs in fs` gives, per tick, every object's complete fields.

    objs[id] is a dict: the game's field names, plus _cls, _name, _tr (transform id), _p (world position),
    _q (rotation quaternion), _s, _par (parent transform id), _layer, _on, _cols, _colOn (enabled mask).
    The dicts are updated in place; copy what must outlive the step.
    """

    def __init__(self, path: str | Path) -> None:
        p = str(path)
        self.path = p if p.endswith(".fs.jsonl.gz") else p[: -len(".jsonl")] + ".fs.jsonl.gz"
        self.rows: list[dict] = []
        self.header: dict = {}
        with gzip.open(self.path, "rt", encoding="utf-8") as f:
            try:
                for line in f:
                    r = json.loads(line)
                    if r["t"] == "hdr":
                        self.header = r
                    else:
                        self.rows.append(r)
            except (EOFError, ValueError):
                pass  # a round cut off mid-write

    @property
    def player_ids(self) -> list[str]:
        return [str(i) for i in self.header["players"]]

    def __iter__(self):
        objs: dict[str, dict] = {}
        for r in self.rows:
            for i in r.get("gone", []):
                objs.pop(str(i), None)
            for k, d in r["d"].items():
                objs.setdefault(k, {}).update(d)
            self.row = r
            yield r["t"], objs


def of_class(objs: dict[str, dict], *names: str) -> dict[str, dict]:
    return {k: o for k, o in objs.items() if o.get("_cls") in names}
