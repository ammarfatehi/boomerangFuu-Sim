"""Bot Match tab backend: bot list, watched FFA matches (sim or real game), and big batch sim runs.

Endpoints (wired up in scripts/playtest_server.py):
  GET /api/bots          -> {"bots": [{"name", "spec", "source", "character"?}], "arenas": [...], "maps": [{"id", "name", "pack", "biome"}]}
  GET /api/map?id=...    -> one map's data, which the menu draws a picture from if there is none of the game's own
  GET /api/prepare       -> loads the bots about to play in the background, and picks a first map to show and get ready
  WS  /ws/botmatch       -> one watched match. Client sends {"type":"start", players:[spec..], arenas:[..]|[],
                            score_goal, backend:"sim"|"live", powerups}. Server sends round_init / frame / round_end
                            / match_end. In the sim the server waits for {"type":"go"} (after READY/GO) and
                            {"type":"next"} (after the scoreboard), and stops between {"type":"pause"} and "resume",
                            so the viewer can play the real game's between-round sequence. {"type":"speed","times":2|4} runs
                            the rest of the round faster, {"type":"skip"} plays it out at once. In the real game the game does that itself.
                            Players can be "human": the page sends {"type":"input", seat, seq, action} for each, and each frame
                            echoes the newest input_seq of every such seat (and pad_seq, for a controller read here on the server, see native_gamepad.py)
                            that went into it. A human alone gets practice rounds without a score.
  WS  /ws/batch          -> many fast sim rounds across all CPU cores, streaming aggregate stats.

Bots: built-ins, any model/script under submissions/, and entries in bots.local.json (gitignored):
  {"bots": [{"name": "allen v2", "spec": "C:/path/submission_v2.py:AllenBotV2", "path": "C:/path/to/add/to/sys.path"}]}
"""

from __future__ import annotations

import asyncio
import concurrent.futures as cf
import contextlib
import json
import math
import os
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.browser_boost import BrowserBoost  # noqa: E402
from scripts.live_pace import Pace, settle_memory

LIVE_DELAY_TICKS = 1


# ---------------------------------------------------------------------------- bot discovery
def list_bots() -> list[dict[str, str]]:
    from tournament.submissions import all_bots

    bots = [{"name": b["name"], "spec": b["spec"], "source": b["source"],
             **({"character": b["character"]} if b.get("character") else {})} for b in all_bots()]
    return [*bots, {"name": "Practice dummy", "spec": "bot:still", "source": "built-in"}]


def _extra_paths() -> list[str]:
    from tournament.submissions import extra_paths

    return extra_paths()


def load_bot(spec: str) -> Any:
    for p in _extra_paths():
        if p not in sys.path:
            sys.path.append(p)  # after the repo: a bot repo may have its own stale scripts/, training/
    from training.agents import load_agent

    return load_agent(spec)


MAIN_ARENAS = ["enclosed", "rooms", "maze"]

# Sim matches nudge each player up to this far (arena units) from its spawn point so rounds differ
# (bfu_sim.spawn_jitter); the real game spawns exactly on the points.
SPAWN_JITTER = 1.5


def list_arenas() -> list[str]:
    return sorted(p.stem for p in (REPO_ROOT / "data" / "arenas").glob("*.json") if p.stem != "tutorial")


def list_maps() -> list[dict[str, str]]:
    """The maps with what the menu sorts them by: the pack they come from ("" = the game itself) and their scenery."""
    have = set(list_arenas())
    try:
        maps = json.loads((REPO_ROOT / "data" / "catalog" / "maps.json").read_text(encoding="utf-8"))
        maps = maps["maps"] if isinstance(maps, dict) else maps
    except (OSError, ValueError, KeyError):
        maps = []
    out = [{"id": m["id"], "name": m["name"], "pack": "" if m["dlc"] == "base" else m["dlc"], "biome": m["wikiBiome"]}
           for m in maps if m["id"] in have]
    known = {m["id"] for m in out}
    return out + [{"id": a, "name": a.replace("_", " ").title(), "pack": "", "biome": "Other"} for a in sorted(have - known)]


def map_file(arena: str) -> Path | None:
    return REPO_ROOT / "data" / "arenas" / f"{arena}.json" if arena in list_arenas() else None


# ---------------------------------------------------------------------------- ws helpers
def _parse_start(msg: dict[str, Any]) -> dict[str, Any]:
    players = [str(s) for s in msg.get("players", [])]
    live = msg.get("backend") == "live"
    n_h = players.count("human")
    if not 1 <= len(players) <= 6 or (len(players) == 1 and (live or n_h == 0)):
        raise ValueError("pick 2 to 6 players")
    # default: the tournament's 3 main maps (the sim's validated levels)
    arenas = [a for a in msg.get("arenas", []) if a] or [a for a in MAIN_ARENAS if a in list_arenas()] or list_arenas()
    # per-slot character ids (viewer catalog ids, e.g. "avocado"). In the sim several may share one and
    # wear hats; the real game gives each a character of its own, so there the later ones get another
    chars = [str(c) for c in (msg.get("characters") or [])][: len(players)]
    if live:
        from tournament.submissions import CHARACTERS

        for i, c in enumerate(chars):
            if c in chars[:i]:
                chars[i] = next(o for o in CHARACTERS if o not in chars)
    return {
        "characters": chars,
        "players": players,
        "names": [str(n) for n in msg.get("names", players)],
        "arenas": arenas,
        "first": str(msg.get("first") or ""),
        "score_goal": max(1, min(20, int(msg.get("score_goal", 5)))),
        "backend": "live" if msg.get("backend") == "live" else "sim",
        "powerups": bool(msg.get("powerups", False)),
        "victory": "survival" if msg.get("victory") == "survival" else "kills",
        "games": max(1, min(100000, int(msg.get("games", 1000)))),
        "bridge_port": int(msg.get("bridge_port", 17777)),
    }


class _Inbox:
    """Collects client messages from a background reader task."""

    def __init__(self, reader: asyncio.StreamReader, read_ws_message: Any) -> None:
        self.q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.humans: list[int] = []  # the seats that people play
        self.forget()
        self.pad: _ServerPad | None = None
        self._task = asyncio.create_task(self._run(reader, read_ws_message))

    def forget(self) -> None:
        """Nothing is pressed; for the start of a round."""
        self.held: dict[int, list[float]] = {}
        self.sticky: dict[int, list[float]] = {}
        self.seq: dict[int, int] = {}  # of the newest input of each

    async def _run(self, reader: asyncio.StreamReader, read_ws_message: Any) -> None:
        try:
            while True:
                res = await read_ws_message(reader)
                if res is None:
                    break
                op, payload = res
                if op == 0x8:
                    break
                if op == 0x1:
                    with contextlib.suppress(ValueError):
                        m = json.loads(payload.decode("utf-8"))
                        if isinstance(m, dict) and m.get("type") == "input":
                            self._take_input(m)  # human controls: latest-wins, never queued
                            continue
                        await self.q.put(m)
        finally:
            await self.q.put(None)

    def _take_input(self, m: dict[str, Any]) -> None:
        raw = m.get("action")
        if not (isinstance(raw, list) and len(raw) == 5):
            return
        with contextlib.suppress(TypeError, ValueError):
            a = [max(-1.0, min(1.0, float(raw[0]))), max(-1.0, min(1.0, float(raw[1])))] + [
                1.0 if float(x) >= 0.5 else 0.0 for x in raw[2:]]
            seat = int(m.get("seat", self.humans[0] if self.humans else 0))
            if seat not in self.humans:
                return
            self.held[seat] = a
            # a dash/slash tap shorter than a tick still fires (like the playtest server)
            self.tap(seat, a[3], a[4])
            if isinstance(m.get("seq"), int):
                self.seq[seat] = m["seq"]

    def tap(self, seat: int, dash: float, slash: float) -> None:
        was = self.sticky.get(seat, [0.0, 0.0])
        self.sticky[seat] = [max(was[0], dash), max(was[1], slash)]

    def human_action(self, seat: int) -> list[float]:
        a = list(self.held.get(seat, [0.0] * 5))
        dash, slash = self.sticky.pop(seat, [0.0, 0.0])
        a[3], a[4] = max(a[3], dash), max(a[4], slash)
        return self.pad.merge(a) if self.pad is not None else a

    def applied(self) -> dict[str, Any]:
        """What the next frame says about the input that went into it: the page draws its fighters ahead by the rest."""
        return {"input_seq": {str(s): q for s, q in self.seq.items()}, "pad_seq": self.pad.seq if self.pad is not None else -1}

    async def wait_for(self, *types: str) -> dict[str, Any] | None:
        """Next message of one of `types` (None = closed). Other messages are dropped except 'stop'/'start'."""
        while True:
            m = await self.q.get()
            if m is None or m.get("type") in types or m.get("type") in ("stop", "start"):
                return m

    def poll(self) -> dict[str, Any] | None:
        try:
            return self.q.get_nowait()
        except asyncio.QueueEmpty:
            return None

    def cancel(self) -> None:
        self._task.cancel()


class _ServerPad:
    """A controller this server reads by itself (macOS only, see native_gamepad.py), which is faster than the browser.
    The page is told what it does, so that it can draw the fighter ahead."""

    def __init__(self, pad: Any, send: Any, inbox: _Inbox) -> None:
        self.pad, self.send, self.inbox = pad, send, inbox
        self.rot = 0.0
        self.seq = -1
        self.held = {"dash": False, "slash": False, "restart": False}
        self.loop = asyncio.get_running_loop()
        self.tasks: set[asyncio.Task[None]] = set()
        pad.add_listener(self._heard)
        self.tell(pad.state())

    def _move(self, st: Any) -> tuple[float, float]:
        x, y = st.move()
        c, s = math.cos(self.rot), math.sin(self.rot)
        return x * c + y * s, -x * s + y * c  # from the screen's directions to the map's

    def merge(self, a: list[float]) -> list[float]:
        st = self.pad.state()
        self.seq = st.seq if st.connected else -1
        if st.connected:
            if any(st.move()):
                a[0], a[1] = self._move(st)
            a[2:] = [max(v, 1.0 if on else 0.0) for v, on in zip(a[2:], (st.throw, st.dash, st.slash), strict=True)]
        return a

    def _post(self, obj: dict[str, Any]) -> None:
        async def go() -> None:
            with contextlib.suppress(OSError, RuntimeError):
                await self.send(obj)
        task = self.loop.create_task(go())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def tell(self, st: Any) -> None:
        x, y = self._move(st)
        self._post({"type": "pad", "seq": st.seq, "connected": st.connected, "name": st.name, "hz": round(st.report_hz, 1),
                    "action": [round(x, 4), round(y, 4), float(st.throw), float(st.dash), float(st.slash)]})

    def _heard(self, st: Any) -> None:  # called on the controller's thread
        def apply() -> None:
            if st.dash and not self.held["dash"]:
                self.inbox.tap(self.inbox.humans[0], 1.0, 0.0)
            if st.slash and not self.held["slash"]:
                self.inbox.tap(self.inbox.humans[0], 0.0, 1.0)
            if st.restart and not self.held["restart"]:  # the page decides what it means on the screen it shows
                self._post({"type": "pad_restart"})
            self.held = {"dash": st.dash, "slash": st.slash, "restart": st.restart}
            self.tell(st)
        self.loop.call_soon_threadsafe(apply)

    def close(self) -> None:
        self.pad.remove_listener(self._heard)


def _server_pad() -> Any | None:
    if sys.platform != "darwin" or os.environ.get("BFU_NATIVE_GAMEPAD", "1") == "0":
        return None
    try:
        from native_gamepad import get_native_gamepad  # as playtest_server.py imports it: one reader for both

        return get_native_gamepad()
    except Exception:  # noqa: BLE001 - the browser reads the controller then
        return None


# ---------------------------------------------------------------------------- shared game history
_SAVE_POOL = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="botmatch-save")
PLAYED_DIR = REPO_ROOT / "replays" / "played"  # same folder + history.jsonl as the live playtest


def _save_round(env: Any, meta: dict[str, Any]) -> None:
    """Copy the round's replay now (the env resets next round), write it + a history line on a worker thread."""
    try:
        rep = env.get_replay_dict()
    except Exception as exc:  # never break a match because of saving
        print(f"[botmatch] replay copy failed: {exc}")
        return
    frames = rep.get("frames") or []
    if len(frames) < 60:
        return

    def work() -> None:
        try:
            from bfu_sim.replay import save_replay

            PLAYED_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in "_vs_".join(meta["names"]))[:60]
            name = f"{stamp}_{meta['arena']}_botmatch_r{meta['round']}_{safe}.json"
            save_replay(rep, PLAYED_DIR / name)
            last = frames[-1]
            entry = {**meta, "file": f"/replays/played/{name}", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "ticks": int(last.get("tick", len(frames))),
                     "kills": [int(p.get("kills", 0)) for p in last.get("players", [])],
                     "alive": [bool(p.get("alive")) for p in last.get("players", [])]}
            with (PLAYED_DIR / "history.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except Exception as exc:
            print(f"[botmatch] save failed: {exc}")

    _SAVE_POOL.submit(work)


def _save_live_round(arena: Any, aid: Any, rec: dict[str, Any], meta: dict[str, Any]) -> None:
    """Save a real-game (live backend) round as a replay + a per-tick bot log, like sim rounds.

    The replay has the bridge frames the viewer already shows; `bot_log` holds, per tick, every bot
    slot's action and how long the policy took, so a bot standing still can be explained later."""
    frames = rec.get("frames") or []
    if len(frames) < 60:
        return
    rep = {"schema_version": 1, "hz": 60, "seed": None, "arena_id": aid, "arena": arena,
           "frames": frames, "winner_id": meta.get("winner_id"),
           "duration_ticks": int(frames[-1].get("tick", len(frames))),
           "source": "live", "bot_slots": rec.get("bot_slots"), "bot_log": rec.get("bot_log", [])}

    def work() -> None:
        try:
            from bfu_sim.replay import save_replay

            PLAYED_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in "_vs_".join(meta["names"]))[:60]
            name = f"{stamp}_{meta['arena']}_live_r{meta['round']}_{safe}.json"
            save_replay(rep, PLAYED_DIR / name)
            entry = {**meta, "file": f"/replays/played/{name}", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "ticks": rep["duration_ticks"]}
            with (PLAYED_DIR / "history.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except Exception as exc:
            print(f"[botmatch] live save failed: {exc}")

    _SAVE_POOL.submit(work)


_preparing: set[asyncio.Task[None]] = set()
_prepared: set[str] = set()


async def prepare(specs: list[str], arenas: list[str], n: int) -> dict[str, Any]:
    """Before Start is pressed. The first load of a bot takes a second or more (torch, its own modules); later ones are
    quick. Only bots on the list are loaded: any web page can ask for this address."""
    known = {b["spec"] for b in list_bots()}

    def load(todo: list[str]) -> None:
        for s in todo:
            with contextlib.suppress(Exception):  # it is reported when the match starts
                load_bot(s)

    if todo := [s for s in dict.fromkeys(specs) if s in known and s not in _prepared]:
        _prepared.update(todo)
        task = asyncio.create_task(asyncio.to_thread(load, todo))
        _preparing.add(task)
        task.add_done_callback(_preparing.discard)

    def first_map() -> dict[str, Any]:
        from bfu_sim.env import BoomerangFuEnv

        every = list_arenas()
        arena = random.choice([a for a in arenas if a in every] or [a for a in MAIN_ARENAS if a in every] or every)
        env = BoomerangFuEnv(arena_id=arena, active_players=n)
        try:
            env.reset(seed=1, options={"arena_id": arena, "active_players": n})
            return {"arena": env.get_arena_dict(), "frame": env.get_snapshot()}
        finally:
            env.close()

    return await asyncio.to_thread(first_map)


# ---------------------------------------------------------------------------- watched match: sim
async def _sim_match(cfg: dict[str, Any], send: Any, inbox: _Inbox) -> dict[str, Any] | None:
    """Play a first-to-`score_goal` FFA in the sim at 60 Hz. Returns a new start message if the client restarted."""
    import numpy as np

    from bfu_sim.env import BoomerangFuEnv
    from tournament.backends import _clean_action, _reset_agent
    from training.agents import agent_obs_version
    from training.map_info import call_round_start, wants_map_state

    from bfu_sim.scoring import DeathMatchScore

    n = len(cfg["players"])
    alone = n == 1  # practice: rounds go on until the player leaves, and nobody keeps a score
    humans = inbox.humans = [i for i, s in enumerate(cfg["players"]) if s == "human"]
    inbox.forget()
    agents: list[Any] = []

    def get_agents() -> None:
        agents.extend(None if s == "human" else load_bot(s) for s in cfg["players"])

    score = DeathMatchScore(n, cfg["score_goal"], cfg["victory"])  # the real game's scoring rules
    scores = score.scores
    kills = [0] * n
    rng = random.Random()
    playlist: list[str] = []
    env = BoomerangFuEnv(arena_id=cfg["arenas"][0], active_players=n, powerups_enabled=cfg["powerups"],
                         combat_delay_at_start_s=1.2)  # match the real game: disc in hand 1.2 s after GO
    round_no = 0
    # LevelManager's match-level powerup state (matchIndex, pickups so far, the cycling pool, each
    # player's powerups) lives for the whole match: "new" for round 1, then whatever the last round left.
    powerup_match: Any = "new"
    pad = _server_pad() if len(humans) == 1 else None  # it reads one controller; the page tells several apart
    if pad is not None:
        inbox.pad = _ServerPad(pad, send, inbox)
    try:
        while alone or not score.over:
            round_no += 1
            if alone:
                score = DeathMatchScore(n, cfg["score_goal"], cfg["victory"])
            seats = score.round_seats()
            absent = [i for i in range(n) if i not in seats]
            if not playlist:
                playlist = list(cfg["arenas"])
                rng.shuffle(playlist)
                if round_no == 1 and cfg["first"] in playlist:  # the page has it on screen already
                    playlist.remove(cfg["first"])
                    playlist.append(cfg["first"])
            arena_id = playlist.pop()
            seed = rng.randrange(2**31)
            obs, _ = env.reset(seed=seed, options={"arena_id": arena_id, "active_players": n,
                                                   "powerups_enabled": cfg["powerups"], "record_replay": True,
                                                   "spawn_jitter": SPAWN_JITTER, "absent_seats": absent,
                                                   **({} if alone else {"round_end_delay_s": 1.45}),
                                                   "shield_seats": score.shielded_seats(),
                                                   "powerup_match": powerup_match})
            kills_at_start = list(kills)
            inbox.forget()
            if inbox.pad is not None:
                inbox.pad.rot = math.radians(float(env.get_arena_dict().get("box_rot_deg") or 0.0))
                inbox.pad.tell(inbox.pad.pad.state())
            map_info = env.get_map_info()
            seeds = [rng.randrange(2**31) for _ in cfg["players"]]

            def get_ready(seeds: list[int] = seeds, map_info: Any = map_info) -> None:
                if not agents:
                    get_agents()
                for a, sd in zip(agents, seeds, strict=True):
                    if a is not None:
                        _reset_agent(a, sd)
                        call_round_start(a, map_info)
                settle_memory("bots " + " ".join(sorted(set(cfg["players"]))))

            await send({"type": "round_init", "round": round_no, "arena": env.get_arena_dict(),
                        "frame": env.get_snapshot(), "names": cfg["names"], **score.sheet(),
                        "leader": score.leader(), "backend": "sim", "tiebreaker": score.tiebreaker,
                        "humans": humans,
                        "seats": seats, "shields": score.shielded_seats()})
            ready = asyncio.create_task(asyncio.to_thread(get_ready))  # while the page opens on the new map
            go = asyncio.create_task(inbox.wait_for("go"))
            try:
                await asyncio.wait([go, ready], return_when=asyncio.FIRST_COMPLETED)
                if ready.done():
                    ready.result()  # a bot that does not load: say so at once
                m = await go
                await ready
            finally:
                go.cancel()
            if m is None or m.get("type") in ("stop", "start"):
                return m

            alive = [i not in absent for i in range(n)]
            elim: list[int] = []
            winner: int | None = None
            match_decided = False
            speed = 1  # how fast the rest of this round goes
            skip = False  # as fast as it can be worked out, with whoever still plays standing still
            pace = Pace(speed)
            ticks = 0
            while env.agents and (alone or ticks < 60 * 90):
                ctl = inbox.poll()
                if ctl is not None and ctl.get("type") in ("stop", "start"):
                    return ctl
                if ctl is not None and ctl.get("type") == "pause":
                    ctl = await inbox.wait_for("resume")
                    if ctl is None or ctl.get("type") != "resume":
                        return ctl
                    inbox.sticky = {}  # what was pressed in the pause menu is not for the fighter
                    pace = Pace(speed)
                    continue
                if ctl is not None and ctl.get("type") == "speed" and ctl.get("times") in (2, 4):
                    speed = ctl["times"]
                    pace = Pace(speed)
                if ctl is not None and ctl.get("type") == "skip" and not alone:  # practice only ends when the player does
                    skip = True
                if ctl is None and inbox.q.empty() and inbox._task.done():
                    return None
                need = any(a is not None and wants_map_state(a) for a in agents)
                map_state = env.get_map_state(map_info) if need else None
                byv: dict[int, Any] = {}
                actions = {}
                for s, a in enumerate(agents):
                    aid = f"player_{s}"
                    if aid not in env.agents:
                        continue
                    if a is None:
                        continue  # read last, below
                    o = obs[aid]
                    v = agent_obs_version(a)
                    if v != 1:
                        byv.setdefault(v, env.get_observations_version(v))
                        o = byv[v][aid]
                    if map_state is not None and wants_map_state(a):
                        a.observe_map(map_state)
                    actions[aid] = _clean_action(a.act(np.asarray(o, dtype=np.float32)))
                if skip:
                    await asyncio.sleep(0)  # still hear the page, and let other matches go on
                else:
                    await pace.next()
                for s, a in enumerate(agents):
                    if a is None and f"player_{s}" in env.agents:
                        actions[f"player_{s}"] = np.asarray([0.0] * 5 if skip else inbox.human_action(s), dtype=np.float32)
                applied = inbox.applied() if humans else {}
                obs, _, terms, truncs, infos = env.step(actions)
                ticks += 1
                snap = env.get_snapshot()
                for ev in snap.get("events", []):
                    k, vct = ev.get("killer_id"), ev.get("victim_id")
                    if ev.get("type") == "kill" and isinstance(k, int) and 0 <= k < n and k != vct:
                        kills[k] += 1
                pl = {int(p.get("id", -1)): p for p in snap.get("players", [])}
                celebrate = [bool(pl.get(i, {}).get("alive")) and not pl.get(i, {}).get("is_falling")
                             and not pl.get(i, {}).get("on_fire") for i in range(n)]
                match_decided = score.process_events(snap.get("events", []), alive, celebrate)
                for p in snap.get("players", []):
                    pid = int(p.get("id", -1))
                    if 0 <= pid < n and alive[pid] and not p.get("alive", False):
                        alive[pid] = False
                        elim.append(pid)
                for info in infos.values():
                    if isinstance(info, dict) and info.get("winner_id") is not None:
                        winner = int(info["winner_id"])
                done = all(terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents[:n])
                await send({"type": "frame", "frame": snap, **applied})
                if done or match_decided:
                    break
            survivors = [i for i in range(n) if alive[i]]
            if winner is None and len(survivors) == 1:
                winner = survivors[0]
            if not match_decided:
                score.end_round(winner if len(survivors) == 1 else None)
            scores = score.scores
            champ = score.champion
            powerup_match = env.powerup_match_state()
            _save_round(env, {"source": "botmatch", "arena": arena_id, "names": list(cfg["names"]),
                              "bot_mode": " vs ".join(cfg["names"]), "round": round_no, "winner_id": winner,
                              "winner": cfg["names"][winner] if winner is not None else None, "human": humans[0] if humans else None,
                              "humans": humans, "human_won": winner in humans and not alone,
                              "end": "finished" if winner is not None else "draw",
                              "round_kills": [kills[i] - kills_at_start[i] for i in range(n)]})
            await send({"type": "round_end", "round": round_no, "winner": winner, **score.sheet(),
                        "kills": kills, "elimination_order": elim, "match_winner": champ,
                        "decided": match_decided, "match_over": score.over and not alone, "tiebreaker_next": score.tiebreaker and not score.over})
            if score.over and not alone:
                break
            m = await inbox.wait_for("next")
            if m is None or m.get("type") in ("stop", "start"):
                return m
        await send({"type": "match_end", **score.sheet(), "kills": kills, "winner": score.champion})
        return await inbox.wait_for("start")
    finally:
        env.close()
        if inbox.pad is not None:
            inbox.pad.close()
            inbox.pad = None


# ---------------------------------------------------------------------------- watched match: real game
WIN_SCREEN_HOLD_S = 7.0  # let the game's victory screen play before moving on
OWN_TICK_STALL_S = 180.0  # menus between rounds can run ~20 s; 3 min with no tick is a hang


LIVE_SESSION = Path.home() / ".bfu" / "live_session.json"


def _save_live_session(state: dict[str, Any]) -> None:
    """Remember the running real-game match so a restarted server can take it back over (resume)."""
    with contextlib.suppress(OSError):
        LIVE_SESSION.parent.mkdir(parents=True, exist_ok=True)
        tmp = LIVE_SESSION.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        os.replace(tmp, LIVE_SESSION)


def _load_live_session() -> dict[str, Any] | None:
    try:
        return json.loads(LIVE_SESSION.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


async def _live_match(cfg: dict[str, Any], send: Any, inbox: _Inbox,
                      resume: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Drive the Steam game (BfuBridge) with the chosen bots in every slot. The game plays its own
    round-end/scoreboard/next-map/READY-GO sequence; we mirror ticks to the viewer and keep score."""

    from scripts.run_live_game import BridgeTcpClient
    from training.bridge_obs import (
        BridgeObsConverter,
        bridge_tick_to_replay_frame,
        identify_arena_from_tick,
        load_arena_dict,
        load_game_constants,
        resolve_arena_id,
        resolve_scene_name,
        sim_action_to_bridge_cmd,
    )
    from training.live_agents import LiveAgentPool

    n = len(cfg["players"])
    # One worker process per bot: three Python policies in one process (~20 ms/tick) can't keep up
    # with the game's 16.7 ms ticks and end up acting on stale states.
    # "human" players join with a controller in the game's lobby; the rest are our bots.
    human_cfg = [i for i, s in enumerate(cfg["players"]) if s == "human"]
    bot_cfg = [i for i in range(n) if i not in human_cfg]
    # game slots our bots drive: known now without humans; with humans, from the first tick's is_bot
    bot_slots: list[int] | None = None if human_cfg else list(range(n))
    if resume is not None:
        # a restarted server taking back a match the game is still playing (seats already known)
        bot_slots = [int(x) for x in resume["bot_slots"]]
    if bot_slots is not None:
        # Spawn the bot workers while the game loads the level (about 2-3 s saved per match).
        pool_fut = asyncio.ensure_future(asyncio.to_thread(
            LiveAgentPool, [cfg["players"][i] for i in bot_cfg], bot_slots, _extra_paths()))
    else:
        pool_fut = asyncio.get_running_loop().create_future()
    constants = load_game_constants()
    loop = asyncio.get_running_loop()
    # Boot Boomerang Fu (through Steam) if the bridge isn't up yet, and bring its window to the front.
    from scripts.real_match import ensure_game, ping
    host, port = cfg.get("bridge_host", "127.0.0.1"), cfg.get("bridge_port", 17777)
    if not cfg.get("mock"):
        if not await loop.run_in_executor(None, ping, host, port):
            await send({"type": "status", "text": "Starting Boomerang Fu... (about 20-40 s)"})
        try:
            await loop.run_in_executor(None, ensure_game, host, port)
        except RuntimeError as exc:
            pool_fut.add_done_callback(lambda f: f.cancelled() or f.exception() or f.result().close())
            raise ConnectionError(f"Couldn't start Boomerang Fu: {exc}") from exc
    try:
        client = await loop.run_in_executor(None, lambda: BridgeTcpClient(
            host=cfg.get("bridge_host", "127.0.0.1"), port=cfg.get("bridge_port", 17777), timeout=5.0))
    except OSError as exc:
        pool_fut.add_done_callback(lambda f: f.cancelled() or f.exception() or f.result().close())
        raise ConnectionError("Can't reach the game. Start Boomerang Fu with the BfuBridge mod (port 17777).") from exc
    client.sock.settimeout(None)
    q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def pump() -> None:
        while True:
            try:
                m = client.recv()
            except (OSError, ValueError):
                m = None
            loop.call_soon_threadsafe(q.put_nowait, m)
            if m is None:
                return

    # lock the game's playlist to the chosen arenas (the mod takes a comma-separated list)
    map_arg = ",".join(resolve_scene_name(a) for a in cfg["arenas"]) if cfg.get("arenas") else None
    # Start from a clean main menu: clear any unlock popup, quit whatever match/lobby is up.
    # (start_match straight from a finished match's leftover lobby never launches.)
    settle = 0.05 if cfg.get("mock") else 1.0

    def _pong() -> dict[str, Any]:
        # bounded: the bridge stops answering when the game window is in the background
        client.sock.settimeout(2.0 * settle + 0.5)
        try:
            client.send({"cmd": "ping"})
            while True:
                m = client.recv()
                if m is None or m.get("type") == "pong":
                    return m or {}
        except (OSError, ValueError):
            return {}  # unknown state: do the full clean-up below
        finally:
            client.sock.settimeout(None)

    def _idle(p: dict[str, Any]) -> bool:
        # main menu with no level loaded and no old match around (e.g. a victory screen or unlock
        # popup left up on purpose): nothing to clear, start_match launches straight away
        return (p.get("game_state") == "Menu" and not p.get("loaded_levels") and not p.get("current_scene")
                and not p.get("scores") and p.get("menu") in (None, "Main"))

    if not cfg.get("mock"):
        # bring the game up (restoring it if minimized): humans need to see the lobby, and
        # the bridge only ticks reliably while the window is in front
        with contextlib.suppress(Exception):
            from scripts.real_match import focus_game
            await loop.run_in_executor(None, focus_game)
    if resume is not None:
        client.send({"cmd": "take_control", "slots": bot_slots, "delay_ticks": LIVE_DELAY_TICKS})
        await send({"type": "status", "text": "Server restarted: picked the real-game match back up."})
    else:
        p0 = await loop.run_in_executor(None, _pong)
        if not _idle(p0):
            client.send({"cmd": "continue_round"})
            await asyncio.sleep(0.3 * settle)
            client.send({"cmd": "stop_match"})
            # wait for the quit to land instead of a fixed 3.5 s (cap as before)
            t_end = time.time() + 3.5 * settle
            await asyncio.sleep(0.5 * settle)
            while time.time() < t_end and not _idle(await loop.run_in_executor(None, _pong)):
                await asyncio.sleep(0.2 * settle)
            await asyncio.sleep(0.3 * settle)
        chars = cfg.get("characters") or []
        client.send({"cmd": "start_match", "bots": len(bot_cfg), "humans": len(human_cfg), "difficulty": "hard", "powerups": cfg["powerups"],
                     "homing": True, "score_goal": cfg["score_goal"], "record": False, "showcase": False,
                     # default: the sim's own sudden-death start (what every bot trained with)
                     "sudden_death": float(cfg.get("sudden_death") or constants["competition_rules"]["sudden_death_start_s"]), "victory": cfg["victory"],
                     **({"map": map_arg} if map_arg else {}),
                     **({"characters": [chars[i] for i in bot_cfg if i < len(chars)]} if chars else {})})
        # Act on the next tick (the bridge applies late actions as soon as possible): this is the sim's
        # timing (observe t, act on t->t+1). The old 3-tick buffer added 50 ms the policies never trained with.
        if bot_slots is not None:
            client.send({"cmd": "take_control", "slots": bot_slots, "delay_ticks": LIVE_DELAY_TICKS})
        elif human_cfg:
            await send({"type": "status", "text": f"Waiting for {len(human_cfg)} human player(s): in the game, press Left Shift (keyboard) or A (controller) to "
                        "join, pick a character and ready up."})
    client.send({"cmd": "subscribe"})
    loop.run_in_executor(None, pump)

    scores = [0] * n
    prev = [{"dash": False, "attack": False, "throw_held": False} for _ in range(n)]
    scene = None
    conv = arena = aid = None
    cur_round = None
    in_round = False
    alive = [True] * n
    states = ["Alive"] * n  # latest actor state per slot ("Alive" | "Falling" | "Dead")
    elim: list[int] = []
    killer_of: dict[int, int] = {}  # victim slot -> killer slot, this round
    game_kills = [0] * n  # max kills_this_round seen per slot, this round
    round_scores0 = [0] * n
    round_cap = float(cfg.get("round_cap", 100.0))
    over_for = 0
    moved, spawn_pos = False, None
    round_t0 = time.time()
    play_t0: float | None = None
    last_death_at: float | None = None
    last_ping = 0.0
    rec: dict[str, Any] = {"frames": [], "bot_log": []}  # this round's frames + bot actions (saved at round end)
    last_msg_at = time.time()
    last_continue = 0.0
    done_match = False
    done_at: float | None = None  # when the match was decided
    win_seen: float | None = None  # when the game's own victory screen came up
    leave_win_screen = False  # finished normally: don't quit the game's victory screen
    last_own_tick = time.time()
    want_mid = None  # match_id from the start_match ack (older mods send none: accept every tick)
    if resume is not None:
        want_mid = resume.get("match_id")
        scores[:] = [int(x) for x in resume.get("scores", scores)][:n]

    def save_session() -> None:
        if want_mid is not None and bot_slots is not None and not cfg.get("mock"):
            _save_live_session({"cfg": cfg, "match_id": want_mid, "bot_slots": bot_slots, "scores": scores})

    def save_rec(winner: Any, timed_out: bool = False) -> None:
        if cfg.get("mock"):
            return
        aname = (arena or {}).get("name") or str(aid)
        _save_live_round(arena, aid, rec, {
            "source": "live", "arena": aname, "names": list(cfg["names"]), "bot_mode": " vs ".join(cfg["names"]),
            "round": cur_round, "winner_id": winner,
            "winner": cfg["names"][winner] if isinstance(winner, int) and winner < len(cfg["names"]) else None,
            "end": "timeout" if timed_out else "finished", "scores": list(scores)})

    async def finish_round(game_scores: list[int] | None = None) -> None:
        nonlocal in_round, done_match
        in_round = False
        if sum(alive) > 1:
            # the game ended the round and stopped ticking before a last fall turned into "Dead"
            for s in range(n):
                if states[s] == "Falling":
                    alive[s] = False
        for s in range(n):
            if not alive[s] and s not in elim:
                elim.append(s)
        if game_scores is not None and len(game_scores) >= n:
            # authoritative: whoever the game gave a point to won the round
            surv = [s for s in range(n) if alive[s]]
            gained = [s for s in range(n) if game_scores[s] > scores[s]]
            winner = surv[0] if len(surv) == 1 else None
            if winner is None and len(gained) == 1 and len(surv) > 1:
                # the game froze (match point) before we saw the last death tick: the one who scored
                # survived; everyone else still marked alive died
                winner = gained[0]
                for s in surv:
                    if s != winner:
                        alive[s] = False
                        elim.append(s)
            if cfg["victory"] == "survival":
                # the game tallies the survivor's point during its scoreboard, after this read: count it
                # ourselves and never go below what the game already shows
                own = list(scores)
                if winner is not None:
                    own[winner] += 1
                scores[:] = [max(own[s], int(game_scores[s])) for s in range(n)]
            else:
                scores[:] = list(game_scores[:n])
        else:
            surv = [s for s in range(n) if alive[s]]
            winner = surv[0] if len(surv) == 1 else None
            if winner is not None:
                scores[winner] += 1
        top = max(scores)
        leaders = [s for s in range(n) if scores[s] == top]
        champ = leaders[0] if top >= cfg["score_goal"] and len(leaders) == 1 else None
        save_session()
        save_rec(winner)
        # in kills mode a slot's points this round are its kills (minus suicides, as the game counts)
        if cfg["victory"] == "kills":
            gained = [max(0, scores[s] - round_scores0[s]) for s in range(n)]
        else:
            gained = [max(game_kills[s], sum(1 for k in killer_of.values() if k == s)) for s in range(n)]
        await send({"type": "round_end", "round": cur_round, "winner": winner, "scores": list(scores),
                    "kills": gained, "elimination_order": list(elim), "match_winner": champ,
                    "seconds": round(time.time() - round_t0, 1),
                    "play_seconds": round(time.time() - play_t0, 1) if play_t0 else None,
                    # GO -> the last death seen (the round is decided there; the end screen follows)
                    "decided_seconds": round(last_death_at - play_t0, 1) if play_t0 and last_death_at else None})
        if champ is not None:
            done_match = True
            await send({"type": "match_end", "scores": list(scores), "kills": [0] * n, "winner": champ})

    try:
        while True:
            ctl = inbox.poll()
            if ctl is not None and ctl.get("type") in ("stop", "start"):
                return ctl
            try:
                msg = await asyncio.wait_for(q.get(), timeout=0.5)
            except TimeoutError:
                msg = {}
            # Act on the newest tick only: if we fell behind, older ticks are stale.
            while msg is not None and not q.empty():
                nxt = q.get_nowait()
                if nxt is not None and nxt.get("type") == "ok" and nxt.get("cmd") == "start_match":
                    want_mid = nxt.get("match_id")
                    save_session()
                if nxt is None or nxt.get("type") == "tick":
                    msg = nxt
            if msg is None:
                raise ConnectionError("The game closed the bridge connection.")
            if msg.get("type") == "ok" and msg.get("cmd") == "start_match":
                want_mid = msg.get("match_id")
                save_session()
            mid = msg.get("match_id") if msg.get("type") in ("tick", "pong") else None
            if isinstance(mid, int) and isinstance(want_mid, int) and mid > want_mid:
                # someone else sent start_match on the same bridge: our match no longer exists
                raise ConnectionError(f"Another client took over the game bridge (match {mid} replaced ours, "
                                      f"{want_mid}). Run only one controller against the game at a time.")
            if msg.get("type") == "tick" and "match_id" in msg and (want_mid is None or msg["match_id"] != want_mid):
                # a late tick from the match we just stopped (the mod tags ticks per start_match)
                continue
            if msg.get("type") == "tick":
                last_own_tick = time.time()
            now = time.time()
            if done_match:
                # The match is decided: step through the last scoreboard to the game's own victory
                # screen and let it play for a while instead of quitting straight away.
                done_at = done_at or now
                if msg.get("type") == "pong":
                    if "menu" in msg:
                        # the victory screen (then the game's unlock popups): the scoreboard before it
                        # ("RoundEnd") already lists the winner, so it can't be the signal
                        if msg.get("menu") in ("MatchEnd", "Unlocked"):
                            win_seen = win_seen or now
                    elif [x for x in msg.get("match_winners", []) if 0 <= int(x) < n]:
                        win_seen = win_seen or now - WIN_SCREEN_HOLD_S / 2  # older mod: no menu info
                if win_seen is None and now - last_continue > 1.0:
                    client.send({"cmd": "continue_round"})
                    client.send({"cmd": "ping"})
                    last_continue = now
                if (win_seen is not None and now - win_seen >= WIN_SCREEN_HOLD_S * settle) or now - done_at > 30.0 * settle:
                    leave_win_screen = True
                    return await inbox.wait_for("start")
                continue
            stall_s = OWN_TICK_STALL_S + (300.0 if human_cfg else 0.0)  # + the lobby wait for humans
            if now - last_own_tick > stall_s and want_mid is not None:
                raise TimeoutError(f"No ticks from our match for {stall_s:.0f} s; the game is stuck "
                                   "or another client is driving it.")
            if msg.get("type") == "pong" and in_round and "scores" in msg:
                # ticks stopped mid-round (round-end / match-end screen): take the result from the game itself
                await finish_round([int(x) for x in msg["scores"]])
                continue
            if msg.get("type") == "pong" and not in_round and cur_round is not None and "scores" in msg:
                gs = [int(x) for x in msg["scores"]][:n]
                if len(gs) == n:
                    scores[:] = [max(a, b) for a, b in zip(scores, gs, strict=True)]
                mw = [int(x) for x in msg.get("match_winners", []) if 0 <= int(x) < n]
                if mw:
                    # the game has declared the match (its own match-end screen is up)
                    await send({"type": "match_end", "scores": list(scores), "kills": [0] * n, "winner": mw[0]})
                    done_match = True
                continue
            if msg.get("type") != "tick" and not in_round and cur_round is not None and now - last_ping > 2.0:
                client.send({"cmd": "ping"})  # between rounds: watch the game's tally and match end
                last_ping = now
            if msg.get("type") != "tick" and in_round and now - last_msg_at > 1.5 and now - last_ping > 1.0:
                client.send({"cmd": "ping"})
                last_ping = now
            if msg.get("type") != "tick":
                # menus (scoreboard, CONTROLS) stop the tick stream: press Continue like a player would
                if now - last_msg_at > 3.0 and now - last_continue > 2.0:
                    client.send({"cmd": "continue_round"})
                    last_continue = now
                continue
            last_msg_at = now
            if bot_slots is None and msg.get("type") == "tick":
                tp = [p for p in msg.get("players", []) if "slot" in p]
                if len(tp) >= n:
                    g_bots = sorted(int(p["slot"]) for p in tp if p.get("is_bot"))[: len(bot_cfg)]
                    g_hum = sorted(int(p["slot"]) for p in tp if not p.get("is_bot"))[: len(human_cfg)]
                    if len(g_bots) == len(bot_cfg) and len(g_hum) == len(human_cfg):
                        # reorder names to the game's slot order (the game decides who sits where)
                        names = list(cfg["names"])
                        for gs, ci in [*zip(g_bots, bot_cfg), *zip(g_hum, human_cfg)]:
                            names[gs] = cfg["names"][ci]
                        cfg["names"] = names
                        bot_slots = g_bots
                        client.send({"cmd": "take_control", "slots": bot_slots, "delay_ticks": LIVE_DELAY_TICKS})
                        pool_fut.set_result(await asyncio.to_thread(
                            LiveAgentPool, [cfg["players"][i] for i in bot_cfg], bot_slots, _extra_paths()))
            if bot_slots is None:
                continue
            if msg.get("scene") and msg["scene"] != scene:
                scene = msg["scene"]
                aid = resolve_arena_id(scene)
                arena = load_arena_dict(aid)
                conv = BridgeObsConverter(arena, constants_dict=constants)
                await asyncio.to_thread((await pool_fut).set_arena, aid)
            if conv is None:
                continue
            players = {int(p["slot"]): p for p in msg.get("players", []) if "slot" in p}
            states = [players.get(s, {}).get("state", "Dead") for s in range(n)]
            tick = int(msg.get("tick", 0))
            r = msg.get("round")
            playing = msg.get("game_state") == "Playing"
            if not in_round and playing and r != cur_round and (resume is not None or all(st == "Alive" for st in states)):
                # The tick's scene name can be wrong (the game may load another level than the one it
                # names): check the spawn positions and switch every bot to the arena really played.
                real = identify_arena_from_tick(msg, scene)
                if real is not None and real != aid:
                    aid = real
                    arena = load_arena_dict(aid)
                    conv = BridgeObsConverter(arena, constants_dict=constants)
                    await asyncio.to_thread((await pool_fut).set_arena, aid)
                # (a resumed match may join mid-round: take who is alive from the tick)
                in_round, cur_round, alive, over_for = True, r, [st == "Alive" for st in states], 0
                resume = None
                elim, round_scores0, killer_of, game_kills = [], list(scores), {}, [0] * n
                moved, spawn_pos = False, None
                round_t0, play_t0, last_death_at = now, None, None
                rec = {"frames": [], "bot_log": [], "bot_slots": list(bot_slots)}
                await asyncio.to_thread((await pool_fut).reset)
                await send({"type": "round_init", "round": r, "arena": arena,
                            "frame": bridge_tick_to_replay_frame(msg, conv), "scores": scores,
                            "names": cfg["names"], "score_goal": cfg["score_goal"], "leader": None,
                            "characters": [players.get(s, {}).get("character") for s in range(n)],
                            "backend": "live"})
            if not in_round:
                if now - last_continue > 2.0 and not playing:
                    client.send({"cmd": "continue_round"})
                    last_continue = now
                continue
            # The first round of a match opens on the CONTROLS panel: ticks say "Playing" but nobody can
            # move until Continue is pressed. Press it until someone has actually moved.
            if not moved:
                pos = tuple(tuple(players.get(s, {}).get("pos", (0, 0))) for s in range(n))
                if spawn_pos is None:
                    spawn_pos = pos
                elif pos != spawn_pos:
                    moved = True
                    play_t0 = now
                elif now - last_continue > 1.5:
                    client.send({"cmd": "continue_round"})
                    last_continue = now
            for s in range(n):
                # "Falling" is not death: a player over water/a pit can still dash out (the game's
                # Actor.FallSaved) and only becomes "Dead" when the fall finishes
                if alive[s] and states[s] == "Dead":
                    alive[s] = False
                    elim.append(s)
                    last_death_at = now
            for s in range(n):
                pd = players.get(s, {})
                kr = pd.get("kills_this_round")
                if isinstance(kr, int):  # the game's own tally (newer mods)
                    game_kills[s] = max(game_kills[s], kr)
                ks = pd.get("killer_slot")
                if not alive[s] and isinstance(ks, int) and 0 <= ks < n and ks != s:
                    killer_of[s] = ks  # fallback for older mods; misses melee kills
            _t_act = time.perf_counter()
            acts = await asyncio.to_thread((await pool_fut).act, msg, [alive[s] for s in bot_slots])
            rec["bot_log"].append({"tick": tick, "ms": round((time.perf_counter() - _t_act) * 1000, 2), "moved": moved,
                                   "acts": [[round(float(v), 3) for v in __import__("numpy").asarray(a).ravel()] for a in acts]})
            for s, act in zip(bot_slots, acts, strict=True):
                client.send(sim_action_to_bridge_cmd(act, slot=s, tick=tick, prev_state=prev[s],
                                                     delay_ticks=LIVE_DELAY_TICKS, box_rot_deg=conv.box_rot_deg,
                                                     # level-triggered dash/slash like sim_core: a held
                                                     # button fires when the cooldown ends
                                                     edge_trigger=False))
            _fr = bridge_tick_to_replay_frame(msg, conv)
            rec["frames"].append(_fr)
            await send({"type": "frame", "frame": _fr})
            if now - round_t0 > round_cap and sum(alive) > 1:
                # past sudden death: if bots still can't finish it, call it a draw and move on
                client.send({"cmd": "skip_round"})
                in_round = False
                save_rec(None, timed_out=True)
                await send({"type": "round_end", "round": cur_round, "winner": None, "scores": list(scores),
                            "kills": [0] * n, "elimination_order": list(elim), "match_winner": None,
                            "seconds": round(now - round_t0, 1), "timed_out": True})
                continue
            over_for = over_for + 1 if sum(alive) <= 1 else 0
            if over_for >= 45 and now - last_ping > 1.0:
                client.send({"cmd": "ping"})  # the pong carries the game's scores; finish_round runs on it
                last_ping = now
    finally:
        with contextlib.suppress(OSError):
            client.send({"cmd": "unsubscribe"})
            client.send({"cmd": "release_control"})
            if not leave_win_screen:
                client.send({"cmd": "stop_match"})  # (a finished match keeps its victory screen up)
        # Wake the blocking reader before closing its file wrapper.
        with contextlib.suppress(OSError):
            client.sock.shutdown(socket.SHUT_RDWR)
        client.close()
        if _load_live_session() and _load_live_session().get("match_id") == want_mid:
            with contextlib.suppress(OSError):
                LIVE_SESSION.unlink()  # ended here (finished, stopped or failed): nothing to resume
        if pool_fut.done() and not pool_fut.cancelled() and pool_fut.exception() is None:
            pool_fut.result().close()
        else:
            pool_fut.add_done_callback(lambda f: f.cancelled() or f.exception() or f.result().close())


async def _game_on_match(sess: dict[str, Any]) -> bool:
    """True if the game is still playing the saved match (same match_id, not back at the main menu)."""
    from scripts.real_match import ping

    p = await asyncio.get_running_loop().run_in_executor(
        None, ping, "127.0.0.1", int(sess["cfg"].get("bridge_port", 17777)), 2.0)
    return bool(p) and p.get("match_id") == sess.get("match_id") and not p.get("match_winners") \
        and p.get("menu") not in ("Main", "MatchEnd", "Unlocked")


async def handle_ws_botmatch(reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                             send_ws_json: Any, read_ws_message: Any) -> None:
    inbox = _Inbox(reader, read_ws_message)

    async def send(obj: dict[str, Any]) -> None:
        await send_ws_json(writer, obj)

    try:
        await send({"type": "hello", "bots": list_bots(), "arenas": list_arenas()})
        msg = await inbox.wait_for("start", "resume")
        if msg is not None and msg.get("type") == "resume":
            # the viewer lost us mid-match (server restart): take the game's match back if it is still on
            sess = _load_live_session()
            if sess is not None and await _game_on_match(sess):
                try:
                    msg = await _live_match(sess["cfg"], send, inbox, resume=sess)
                except (ValueError, ImportError, ConnectionError, OSError, FileNotFoundError) as exc:
                    await send({"type": "error", "message": str(exc)})
                    msg = await inbox.wait_for("start")
            else:
                await send({"type": "error", "message": "The real-game match ended while the server was down."})
                msg = await inbox.wait_for("start")
        while msg is not None and msg.get("type") == "start":
            try:
                cfg = _parse_start(msg)
                if cfg["backend"] == "live":
                    msg = await _live_match(cfg, send, inbox)
                else:
                    boost = await asyncio.to_thread(BrowserBoost, writer.get_extra_info("peername"))
                    try:
                        msg = await _sim_match(cfg, send, inbox)
                    finally:
                        boost.undo()
            except (ValueError, ImportError, ConnectionError, OSError, FileNotFoundError) as exc:
                await send({"type": "error", "message": str(exc)})
                msg = await inbox.wait_for("start")
            while msg is not None and msg.get("type") == "stop":
                msg = await inbox.wait_for("start")
    except (ConnectionResetError, BrokenPipeError):
        pass
    finally:
        inbox.cancel()


# ---------------------------------------------------------------------------- batch
def _batch_chunk(players: list[str], arenas: list[str], seeds: list[int], powerups: bool,
                 extra_paths: list[str]) -> list[dict[str, Any]]:
    """Runs in a worker process: play len(seeds) rounds, return per-game results."""
    for p in extra_paths:
        if p not in sys.path:
            sys.path.append(p)  # after the repo: a bot repo may have its own stale scripts/, training/
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from tournament.backends import SimBackend
    from training.agents import load_agent

    agents = [load_agent(s) for s in players]
    be = SimBackend(max_ticks=5400, powerups=powerups, record_replays=False)
    out = []
    try:
        n = len(players)
        for sd in seeds:
            arena = arenas[sd % len(arenas)]
            rot = sd % n  # rotate seats so no player keeps the same spawn point
            seat_of = [(i + rot) % n for i in range(n)]  # player i sits in seat_of[i]
            seated = [None] * n
            for i in range(n):
                seated[seat_of[i]] = agents[i]
            res = be.play_round(seated, arena, sd)
            places = res.placements(n)
            out.append({"arena": arena,
                        "winner": None if res.winner_seat is None else seat_of.index(res.winner_seat),
                        "places": [places[seat_of[i]] for i in range(n)],
                        "kills": [res.kills[seat_of[i]] for i in range(n)],
                        "ticks": res.ticks, "timeout": res.timed_out})
    finally:
        be.close()
    return out


_POOL: cf.ProcessPoolExecutor | None = None


def _pool() -> cf.ProcessPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = cf.ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1))
    return _POOL


async def handle_ws_batch(reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                          send_ws_json: Any, read_ws_message: Any) -> None:
    inbox = _Inbox(reader, read_ws_message)

    async def send(obj: dict[str, Any]) -> None:
        await send_ws_json(writer, obj)

    try:
        await send({"type": "hello", "bots": list_bots(), "arenas": list_arenas()})
        msg = await inbox.wait_for("start")
        while msg is not None and msg.get("type") == "start":
            try:
                cfg = _parse_start(msg)
                if "human" in cfg["players"]:
                    raise ValueError("only bots can play these")
            except ValueError as exc:
                await send({"type": "error", "message": str(exc)})
                msg = await inbox.wait_for("start")
                continue
            n, total = len(cfg["players"]), cfg["games"]
            base = random.randrange(2**30)
            seeds = [base + i for i in range(total)]
            workers = max(1, (os.cpu_count() or 2) - 1)
            chunk = max(2, min(10, -(-total // (workers * 4))))  # small chunks so progress streams in steadily
            loop = asyncio.get_running_loop()
            futs = [loop.run_in_executor(_pool(), _batch_chunk, cfg["players"], cfg["arenas"],
                                         seeds[i:i + chunk], cfg["powerups"], _extra_paths())
                    for i in range(0, total, chunk)]
            agg = {"games": 0, "total": total, "wins": [0] * n, "draws": 0, "kills": [0] * n,
                   "place_hist": [[0] * n for _ in range(n)], "ticks_sum": 0, "timeouts": 0,
                   "by_arena": {}, "names": cfg["names"], "started": time.time()}
            stopped = None
            pending = set(futs)
            last_sent = 0.0
            while pending:
                done, pending = await asyncio.wait(pending, timeout=0.25, return_when=asyncio.FIRST_COMPLETED)
                for f in done:
                    try:
                        games = f.result()
                    except Exception as exc:  # noqa: BLE001 - surface worker errors (bad bot spec etc.)
                        await send({"type": "error", "message": f"batch worker failed: {exc}"})
                        for p in pending:
                            p.cancel()
                        pending = set()
                        stopped = {"type": "stop"}
                        break
                    for g in games:
                        agg["games"] += 1
                        agg["ticks_sum"] += g["ticks"]
                        agg["timeouts"] += int(g["timeout"])
                        ba = agg["by_arena"].setdefault(g["arena"], {"games": 0, "wins": [0] * n})
                        ba["games"] += 1
                        if g["winner"] is None:
                            agg["draws"] += 1
                        else:
                            agg["wins"][g["winner"]] += 1
                            ba["wins"][g["winner"]] += 1
                        for s in range(n):
                            agg["kills"][s] += g["kills"][s]
                            agg["place_hist"][s][min(n, g["places"][s]) - 1] += 1
                ctl = inbox.poll()
                if ctl is not None and ctl.get("type") in ("stop", "start"):
                    for p in pending:
                        p.cancel()
                    pending = set()
                    stopped = ctl
                now = time.time()
                if now - last_sent > 0.3 or not pending:
                    agg["elapsed"] = round(now - agg["started"], 2)
                    await send({"type": "progress", **agg, "done": not pending})
                    last_sent = now
            if stopped is not None and stopped.get("type") == "start":
                msg = stopped
            else:
                msg = await inbox.wait_for("start")
    except (ConnectionResetError, BrokenPipeError):
        pass
    finally:
        inbox.cancel()
