"""The match server behind the menu (scripts/botmatch_server.py): who may play, its maps, and practising alone."""

from __future__ import annotations

import asyncio
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import botmatch_server as server  # noqa: E402


def start(*players: str, **more: Any) -> dict[str, Any]:
    return {"type": "start", "players": list(players), "arenas": ["bridges"], "score_goal": 1, **more}


def test_every_map_has_a_place_in_the_menu():
    maps = server.list_maps()
    assert sorted(m["id"] for m in maps) == server.list_arenas()
    assert {m["pack"] for m in maps} == {"", "Just Desserts DLC", "Street Food DLC"}
    assert all(m["name"] and m["biome"] != "Other" for m in maps)
    assert {"enclosed", "rooms", "maze"} <= {m["id"] for m in maps if not m["pack"]}


def test_map_file_only_gives_maps():
    path = server.map_file("rooms")
    assert path is not None and json.loads(path.read_text(encoding="utf-8"))["bounds"]
    assert server.map_file("../catalog/maps") is None


def test_who_may_play():
    assert server._parse_start(start("human"))["players"] == ["human"]
    assert server._parse_start(start("human", "bot:still"))["players"] == ["human", "bot:still"]
    for players, more in [(["bot:still"], {}), (["human"], {"backend": "live"}), (["human", "human"], {}), ([], {}),
                          (["bot:still"] * 7, {})]:
        with pytest.raises(ValueError):
            server._parse_start(start(*players, **more))


class Page:
    """What the page would send: it wanders until it falls, and asks for round after round until it has seen enough."""

    human, sticky, pad, seq = [1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0], None, 7

    def __init__(self, rounds: int) -> None:
        self.rounds, self.got, self.saved = rounds, [], []
        self.rng, self.walk, self.steps = random.Random(1), [1.0, 0.0], 0
        self.q: asyncio.Queue[Any] = asyncio.Queue()
        self._task: asyncio.Future[Any] = asyncio.Future(loop=asyncio.new_event_loop())

    async def send(self, msg: dict[str, Any]) -> None:
        self.got.append(msg)

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [m for m in self.got if m["type"] == kind]

    async def wait_for(self, *types: str) -> dict[str, Any] | None:
        if "next" in types and len(self.of("round_end")) >= self.rounds:
            return {"type": "stop"}
        return {"type": types[0]} if types[0] in ("go", "next") else None

    def poll(self) -> None:
        return None

    def human_action(self) -> list[float]:
        # one way for a while, then another: straight on ends at a wall from some of the starting places
        self.steps += 1
        assert self.steps < 60 * 60 * 10, 'never fell off the map'
        if self.steps % 45 == 0:
            a = self.rng.uniform(0, 2 * math.pi)
            self.walk = [math.cos(a), math.sin(a)]
        return [*self.walk, 0.0, 0.0, 0.0]

    def applied(self) -> dict[str, int]:
        return {"input_seq": self.seq, "pad_seq": -1}


class NoPace:
    def __getattr__(self, name: str) -> Any:
        async def nothing(*a: Any, **k: Any) -> None:
            await asyncio.sleep(0)
        return nothing


def play(monkeypatch, msg: dict[str, Any], rounds: int) -> Page:
    page = Page(rounds)
    monkeypatch.setattr(server, "Pace", NoPace)
    monkeypatch.setattr(server, "_server_pad", lambda: None)
    monkeypatch.setattr(server, "_save_round", lambda env, meta: page.saved.append(meta))
    asyncio.run(server._sim_match(server._parse_start(msg), page.send, page))
    return page


def test_practice_alone_goes_on_without_a_score(monkeypatch):
    page = play(monkeypatch, start("human"), rounds=3)  # falls off the bridges every time
    ends = page.of("round_end")
    assert len(ends) == 3 and len(page.of("round_init")) == 3
    assert not any(e["match_over"] for e in ends) and not page.of("match_end")
    assert all(f["input_seq"] == 7 for f in page.of("frame"))
    assert all(m["human"] == 0 and not m["human_won"] for m in page.saved)


def test_playing_a_dummy_ends_the_match(monkeypatch):
    page = play(monkeypatch, start("human", "bot:still", victory="survival"), rounds=9)
    last = page.of("round_end")[-1]
    assert last["match_over"] and last["match_winner"] == 1  # it never moved, the human fell into the abyss
    assert page.of("round_init")[0]["humans"] == [0]
