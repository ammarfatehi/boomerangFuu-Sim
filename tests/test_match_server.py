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
    assert server._parse_start(start("human", "human", "bot:still"))["players"].count("human") == 2
    for players, more in [(["bot:still"], {}), (["human"], {"backend": "live"}), ([], {}),
                          (["bot:still"] * 7, {})]:
        with pytest.raises(ValueError):
            server._parse_start(start(*players, **more))


class Page:
    """What the page would send: it wanders until it falls, and asks for round after round until it has seen enough."""

    humans, pad = [], None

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

    def forget(self) -> None:
        return None

    def human_action(self, seat: int) -> list[float]:
        if seat != self.humans[0]:
            return [0.0] * 5
        # one way for a while, then another: straight on ends at a wall from some of the starting places
        self.steps += 1
        assert self.steps < 60 * 60 * 10, 'never fell off the map'
        if self.steps % 45 == 0:
            a = self.rng.uniform(0, 2 * math.pi)
            self.walk = [math.cos(a), math.sin(a)]
        return [*self.walk, 0.0, 0.0, 0.0]

    def applied(self) -> dict[str, Any]:
        return {"input_seq": {str(s): 7 for s in self.humans}, "pad_seq": -1}


class NoPace:
    def __init__(self, speed: float = 1) -> None:
        pass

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
    assert all(f["input_seq"] == {"0": 7} for f in page.of("frame"))
    assert all(m["human"] == 0 and not m["human_won"] for m in page.saved)


def test_playing_a_dummy_ends_the_match(monkeypatch):
    page = play(monkeypatch, start("human", "bot:still", victory="survival"), rounds=9)
    last = page.of("round_end")[-1]
    assert last["match_over"] and last["match_winner"] == 1  # it never moved, the human fell into the abyss
    assert page.of("round_init")[0]["humans"] == [0]


def test_two_people_play_each_with_their_own_input(monkeypatch):
    page = play(monkeypatch, start("human", "human", victory="survival"), rounds=9)
    last = page.of("round_end")[-1]
    assert last["match_over"] and last["match_winner"] == 1  # only the first one moves, and falls
    assert page.of("round_init")[0]["humans"] == [0, 1]
    assert page.of("frame")[0]["input_seq"] == {"0": 7, "1": 7}


def test_the_rest_of_a_round_can_go_faster_or_be_skipped(monkeypatch):
    paces: list[Any] = []

    class Counted:
        def __init__(self, speed: float = 1) -> None:
            self.speed, self.ticks = speed, 0
            paces.append(self)

        async def next(self) -> None:
            self.ticks += 1

    class Hasty(Page):
        polls = 0

        async def wait_for(self, *types: str) -> dict[str, Any] | None:
            if "go" in types:
                self.polls = 0
            return await super().wait_for(*types)

        def poll(self) -> dict[str, Any] | None:
            self.polls += 1
            return {11: {"type": "speed", "times": 2}, 21: {"type": "speed", "times": 4}, 26: {"type": "speed", "times": 1e9},
                    31: {"type": "skip"}}.get(self.polls)

        def human_action(self, seat: int) -> list[float]:
            assert self.polls < 31, "whoever still plays stands still in a skipped round"
            return [0.0] * 5

    page = Hasty(2)
    monkeypatch.setattr(server, "Pace", Counted)
    monkeypatch.setattr(server, "_server_pad", lambda: None)
    monkeypatch.setattr(server, "_save_round", lambda env, meta: None)
    asyncio.run(server._sim_match(server._parse_start(start("human", "bot:still", score_goal=5)), page.send, page))
    assert len(page.of("round_end")) == 2
    assert [(p.speed, p.ticks) for p in paces] == [(1, 10), (2, 10), (4, 10)] * 2  # each round starts at normal speed again
    first = page.got[:page.got.index(page.of("round_end")[0])]
    ticks = [m["frame"]["tick"] for m in first if m["type"] == "frame"]
    assert len(ticks) > 100 and ticks == list(range(ticks[0], ticks[0] + len(ticks)))  # the awards need every frame


def test_inputs_reach_the_seat_they_are_for():
    async def go() -> None:
        async def never(_: Any) -> None:
            await asyncio.sleep(3600)

        inbox = server._Inbox(None, never)  # type: ignore[arg-type]
        inbox.humans = [0, 2]
        inbox._take_input({"seat": 2, "seq": 5, "action": [0, 1, 0, 1, 0]})
        inbox._take_input({"seat": 2, "seq": 6, "action": [0, 1, 0, 0, 0]})  # a dash shorter than a tick still counts
        inbox._take_input({"seat": 1, "seq": 9, "action": [1, 1, 1, 1, 1]})  # a bot's seat
        inbox._take_input({"seq": 3, "action": [-1, 0, 0, 0, 0]})  # a page that knows one human
        assert inbox.human_action(2) == [0, 1, 0, 1, 0] and inbox.human_action(2) == [0, 1, 0, 0, 0]
        assert inbox.human_action(0) == [-1, 0, 0, 0, 0]
        assert inbox.applied()["input_seq"] == {"2": 6, "0": 3}
        inbox.cancel()

    asyncio.run(go())


def test_players_may_share_a_character_except_in_the_real_game():
    msg = {**start("bot:still", "bot:chaser", "bot:spammer"), "characters": ["carrot", "carrot", "avocado"]}
    assert server._parse_start(msg)["characters"] == ["carrot", "carrot", "avocado"]
    real = server._parse_start({**msg, "backend": "live"})["characters"]
    assert real[0] == "carrot" and real[2] == "avocado" and len(set(real)) == 3


def test_a_bot_has_the_character_its_maker_chose(tmp_path):
    from tournament.submissions import find_submissions

    for name, char in (("ann", "Ice Cream"), ("bob", None), ("cat", "teapot")):
        (tmp_path / name).mkdir()
        entry = {"name": name, "owner": name, "spec": "a.onnx", **({"character": char} if char else {})}
        (tmp_path / name / "bot.json").write_text(json.dumps(entry))
    bots, problems = find_submissions(tmp_path)
    assert [b.get("character") for b in bots] == ["ice_cream", None, None]
    assert len(problems) == 1 and "teapot" in problems[0]
