"""Bot Match tab backend: bot list, watched FFA matches (sim or real game), and big batch sim runs.

Endpoints (wired up in scripts/playtest_server.py):
  GET /api/bots          -> {"bots": [{"name", "spec", "source"}], "arenas": [...]}
  WS  /ws/botmatch       -> one watched match. Client sends {"type":"start", players:[spec..], arenas:[..]|[],
                            score_goal, backend:"sim"|"live", powerups}. Server sends round_init / frame / round_end
                            / match_end. In the sim the server waits for {"type":"go"} (after READY/GO) and
                            {"type":"next"} (after the scoreboard) so the viewer can play the real game's
                            between-round sequence. In the real game the game does that itself.
  WS  /ws/batch          -> many fast sim rounds across all CPU cores, streaming aggregate stats.

Bots: built-ins, any model/script under submissions/, and entries in bots.local.json (gitignored):
  {"bots": [{"name": "allen v2", "spec": "C:/path/submission_v2.py:AllenBotV2", "path": "C:/path/to/add/to/sys.path"}]}
"""

from __future__ import annotations

import asyncio
import concurrent.futures as cf
import contextlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SUBMISSIONS_DIR = REPO_ROOT / "submissions"
LOCAL_BOTS = REPO_ROOT / "bots.local.json"
BUILTINS = [("Chaser", "bot:chaser"), ("Spammer", "bot:spammer"), ("Random", "bot:random")]
LIVE_DELAY_TICKS = 1
MODEL_EXTS = {".onnx", ".npz", ".pt", ".pth", ".ts"}


# ---------------------------------------------------------------------------- bot discovery
def _local_entries() -> list[dict[str, Any]]:
    if not LOCAL_BOTS.is_file():
        return []
    try:
        return list(json.loads(LOCAL_BOTS.read_text(encoding="utf-8")).get("bots", []))
    except (OSError, ValueError):
        return []


def list_bots() -> list[dict[str, str]]:
    bots = [{"name": n, "spec": s, "source": "built-in"} for n, s in BUILTINS]
    for e in _local_entries():
        bots.append({"name": str(e["name"]), "spec": str(e["spec"]), "source": "local"})
    if SUBMISSIONS_DIR.is_dir():
        for p in sorted(SUBMISSIONS_DIR.rglob("*")):
            if p.suffix.lower() in MODEL_EXTS or (p.suffix == ".py" and not p.name.startswith("_")):
                rel = p.relative_to(SUBMISSIONS_DIR)
                bots.append({"name": str(rel.with_suffix("")).replace("\\", "/"), "spec": str(p), "source": "submissions"})
    return bots


def _extra_paths() -> list[str]:
    return [str(e["path"]) for e in _local_entries() if e.get("path")]


def load_bot(spec: str) -> Any:
    for p in _extra_paths():
        if p not in sys.path:
            sys.path.insert(0, p)
    from training.agents import load_agent

    return load_agent(spec)


def list_arenas() -> list[str]:
    return sorted(p.stem for p in (REPO_ROOT / "data" / "arenas").glob("*.json") if p.stem != "tutorial")


# ---------------------------------------------------------------------------- ws helpers
def _parse_start(msg: dict[str, Any]) -> dict[str, Any]:
    players = [str(s) for s in msg.get("players", [])]
    if not 2 <= len(players) <= 6:
        raise ValueError("pick 2 to 6 players")
    arenas = [a for a in msg.get("arenas", []) if a] or list_arenas()
    return {
        "players": players,
        "names": [str(n) for n in msg.get("names", players)],
        "arenas": arenas,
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
        self._task = asyncio.create_task(self._run(reader, read_ws_message))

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
                        await self.q.put(json.loads(payload.decode("utf-8")))
        finally:
            await self.q.put(None)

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


async def _precise_sleep(seconds: float) -> None:
    """asyncio.sleep wakes in ~15.6 ms steps on Windows; time.sleep on a thread is precise."""
    await asyncio.to_thread(time.sleep, seconds)


# ---------------------------------------------------------------------------- watched match: sim
async def _sim_match(cfg: dict[str, Any], send: Any, inbox: _Inbox) -> dict[str, Any] | None:
    """Play a first-to-`score_goal` FFA in the sim at 60 Hz. Returns a new start message if the client restarted."""
    import numpy as np

    from bfu_sim.env import BoomerangFuEnv
    from tournament.backends import _clean_action, _reset_agent
    from training.agents import agent_obs_version
    from training.map_info import call_round_start, wants_map_state

    n = len(cfg["players"])
    agents = [load_bot(s) for s in cfg["players"]]
    scores = [0] * n
    kills = [0] * n
    rng = random.Random()
    playlist: list[str] = []
    env = BoomerangFuEnv(arena_id=cfg["arenas"][0], active_players=n, powerups_enabled=cfg["powerups"])
    round_no = 0
    try:
        while max(scores) < cfg["score_goal"]:
            round_no += 1
            if not playlist:
                playlist = list(cfg["arenas"])
                rng.shuffle(playlist)
            arena_id = playlist.pop()
            seed = rng.randrange(2**31)
            obs, _ = env.reset(seed=seed, options={"arena_id": arena_id, "active_players": n,
                                                   "powerups_enabled": cfg["powerups"]})
            map_info = env.get_map_info()
            for a in agents:
                _reset_agent(a, rng.randrange(2**31))
                call_round_start(a, map_info)
            leader = max(range(n), key=lambda i: scores[i]) if max(scores) > 0 else None
            await send({"type": "round_init", "round": round_no, "arena": env.get_arena_dict(),
                        "frame": env.get_snapshot(), "scores": scores, "names": cfg["names"],
                        "score_goal": cfg["score_goal"], "leader": leader, "backend": "sim"})
            m = await inbox.wait_for("go")
            if m is None or m.get("type") in ("stop", "start"):
                return m

            alive = [True] * n
            elim: list[int] = []
            winner: int | None = None
            tick_dt = 1 / 60
            next_t = time.perf_counter()
            ticks = 0
            while env.agents and ticks < 60 * 90:
                ctl = inbox.poll()
                if ctl is not None and ctl.get("type") in ("stop", "start"):
                    return ctl
                if ctl is None and inbox.q.empty() and inbox._task.done():
                    return None
                need = any(wants_map_state(a) for a in agents)
                map_state = env.get_map_state(map_info) if need else None
                byv: dict[int, Any] = {}
                actions = {}
                for s, a in enumerate(agents):
                    aid = f"player_{s}"
                    if aid not in env.agents:
                        continue
                    o = obs[aid]
                    v = agent_obs_version(a)
                    if v != 1:
                        byv.setdefault(v, env.get_observations_version(v))
                        o = byv[v][aid]
                    if map_state is not None and wants_map_state(a):
                        a.observe_map(map_state)
                    actions[aid] = _clean_action(a.act(np.asarray(o, dtype=np.float32)))
                obs, _, terms, truncs, infos = env.step(actions)
                ticks += 1
                snap = env.get_snapshot()
                for ev in snap.get("events", []):
                    k, vct = ev.get("killer_id"), ev.get("victim_id")
                    if ev.get("type") == "kill" and isinstance(k, int) and 0 <= k < n and k != vct:
                        kills[k] += 1
                for p in snap.get("players", []):
                    pid = int(p.get("id", -1))
                    if 0 <= pid < n and alive[pid] and not p.get("alive", False):
                        alive[pid] = False
                        elim.append(pid)
                for info in infos.values():
                    if isinstance(info, dict) and info.get("winner_id") is not None:
                        winner = int(info["winner_id"])
                done = all(terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents[:n])
                await send({"type": "frame", "frame": snap})
                if done:
                    break
                next_t += tick_dt
                delay = next_t - time.perf_counter()
                if delay > 0:
                    await _precise_sleep(delay)
                else:
                    next_t = time.perf_counter()
                    await asyncio.sleep(0)
            survivors = [i for i in range(n) if alive[i]]
            if winner is None and len(survivors) == 1:
                winner = survivors[0]
            if cfg["victory"] == "kills":
                scores[:] = list(kills)  # game default: a point per kill
            elif winner is not None:
                scores[winner] += 1
            top = max(scores)
            leaders = [i for i in range(n) if scores[i] == top]
            champ = leaders[0] if top >= cfg["score_goal"] and len(leaders) == 1 else None
            await send({"type": "round_end", "round": round_no, "winner": winner, "scores": scores,
                        "kills": kills, "elimination_order": elim, "match_winner": champ})
            m = await inbox.wait_for("next")
            if m is None or m.get("type") in ("stop", "start"):
                return m
        await send({"type": "match_end", "scores": scores, "kills": kills,
                    "winner": max(range(n), key=lambda i: scores[i])})
        return await inbox.wait_for("start")
    finally:
        env.close()


# ---------------------------------------------------------------------------- watched match: real game
async def _live_match(cfg: dict[str, Any], send: Any, inbox: _Inbox) -> dict[str, Any] | None:
    """Drive the Steam game (BfuBridge) with the chosen bots in every slot. The game plays its own
    round-end/scoreboard/next-map/READY-GO sequence; we mirror ticks to the viewer and keep score."""
    import numpy as np

    from scripts.run_live_game import BridgeTcpClient
    from tournament.backends import _clean_action
    from training.agents import agent_obs_version
    from training.bridge_obs import (
        BridgeObsConverter, bridge_tick_to_replay_frame, load_arena_dict, load_game_constants,
        resolve_arena_id, resolve_scene_name, sim_action_to_bridge_cmd,
    )
    from training.map_info import build_map_info, call_round_start, map_state_from_bridge_tick, wants_map_state

    from training.live_agents import LiveAgentPool

    n = len(cfg["players"])
    # One worker process per bot: three Python policies in one process (~20 ms/tick) can't keep up
    # with the game's 16.7 ms ticks and end up acting on stale states.
    pool = await asyncio.to_thread(LiveAgentPool, cfg["players"], list(range(n)), _extra_paths())
    constants = load_game_constants()
    loop = asyncio.get_running_loop()
    try:
        client = await loop.run_in_executor(None, lambda: BridgeTcpClient(port=cfg.get("bridge_port", 17777), timeout=5.0))
    except OSError as exc:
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

    map_arg = cfg["arenas"][0] if len(cfg["arenas"]) == 1 else None
    # Start from a clean main menu: clear any unlock popup, quit whatever match/lobby is up.
    # (start_match straight from a finished match's leftover lobby never launches.)
    client.send({"cmd": "continue_round"})
    await asyncio.sleep(1.0)
    client.send({"cmd": "stop_match"})
    await asyncio.sleep(3.5)
    client.send({"cmd": "start_match", "bots": n, "difficulty": "hard", "powerups": cfg["powerups"],
                 "homing": True, "score_goal": cfg["score_goal"], "record": False, "showcase": False,
                 "sudden_death": 30.0, "victory": cfg["victory"],
                 **({"map": resolve_scene_name(map_arg)} if map_arg else {})})
    # Act on the next tick (the bridge applies late actions as soon as possible): this is the sim's
    # timing (observe t, act on t->t+1). The old 3-tick buffer added 50 ms the policies never trained with.
    client.send({"cmd": "take_control", "slots": list(range(n)), "delay_ticks": LIVE_DELAY_TICKS})
    client.send({"cmd": "subscribe"})
    loop.run_in_executor(None, pump)

    scores = [0] * n
    prev = [{"dash": False, "attack": False, "throw_held": False} for _ in range(n)]
    scene = None
    conv = arena = map_info = None
    cur_round = None
    in_round = False
    alive = [True] * n
    over_for = 0
    moved, spawn_pos = False, None
    round_t0 = time.time()
    last_ping = 0.0
    last_msg_at = time.time()
    last_continue = 0.0
    done_match = False

    async def finish_round(game_scores: list[int] | None = None) -> None:
        nonlocal in_round, done_match
        in_round = False
        if game_scores is not None and len(game_scores) >= n:
            # authoritative: whoever the game gave a point to won the round
            surv = [s for s in range(n) if alive[s]]
            winner = surv[0] if len(surv) == 1 else None
            scores[:] = list(game_scores[:n])
        else:
            surv = [s for s in range(n) if alive[s]]
            winner = surv[0] if len(surv) == 1 else None
            if winner is not None:
                scores[winner] += 1
        top = max(scores)
        leaders = [s for s in range(n) if scores[s] == top]
        champ = leaders[0] if top >= cfg["score_goal"] and len(leaders) == 1 else None
        await send({"type": "round_end", "round": cur_round, "winner": winner, "scores": scores,
                    "kills": [0] * n, "elimination_order": [], "match_winner": champ})
        if champ is not None:
            done_match = True
            await send({"type": "match_end", "scores": scores, "kills": [0] * n, "winner": champ})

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
                if nxt is None or nxt.get("type") == "tick":
                    msg = nxt
            if msg is None:
                raise ConnectionError("The game closed the bridge connection.")
            now = time.time()
            if msg.get("type") == "pong" and in_round and "scores" in msg:
                # ticks stopped mid-round (round-end / match-end screen): take the result from the game itself
                await finish_round([int(x) for x in msg["scores"]])
                if done_match:
                    return await inbox.wait_for("start")
                continue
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
            if msg.get("scene") and msg["scene"] != scene:
                scene = msg["scene"]
                aid = resolve_arena_id(scene)
                arena = load_arena_dict(aid)
                conv = BridgeObsConverter(arena, constants_dict=constants)
                map_info = build_map_info(arena, constants)
                await asyncio.to_thread(pool.set_arena, aid)
            if conv is None:
                continue
            players = {int(p["slot"]): p for p in msg.get("players", []) if "slot" in p}
            states = [players.get(s, {}).get("state", "Dead") for s in range(n)]
            tick = int(msg.get("tick", 0))
            r = msg.get("round")
            playing = msg.get("game_state") == "Playing"
            if not in_round and playing and r != cur_round and all(st == "Alive" for st in states):
                in_round, cur_round, alive, over_for = True, r, [True] * n, 0
                moved, spawn_pos = False, None
                round_t0 = now
                await asyncio.to_thread(pool.reset)
                await send({"type": "round_init", "round": r, "arena": arena,
                            "frame": bridge_tick_to_replay_frame(msg, conv), "scores": scores,
                            "names": cfg["names"], "score_goal": cfg["score_goal"], "leader": None,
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
                elif now - last_continue > 1.5:
                    client.send({"cmd": "continue_round"})
                    last_continue = now
            for s in range(n):
                if alive[s] and states[s] in ("Dead", "Falling"):
                    alive[s] = False
            acts = await asyncio.to_thread(pool.act, msg, list(alive))
            for s, act in enumerate(acts):
                client.send(sim_action_to_bridge_cmd(act, slot=s, tick=tick, prev_state=prev[s],
                                                     delay_ticks=LIVE_DELAY_TICKS, box_rot_deg=conv.box_rot_deg,
                                                     # level-triggered dash/slash like sim_core: a held
                                                     # button fires when the cooldown ends
                                                     edge_trigger=False))
            await send({"type": "frame", "frame": bridge_tick_to_replay_frame(msg, conv)})
            if now - round_t0 > 100.0 and sum(alive) > 1:
                # sudden death starts at 30 s; if bots still can't finish it, call it a draw and move on
                client.send({"cmd": "skip_round"})
                in_round = False
                await send({"type": "round_end", "round": cur_round, "winner": None, "scores": scores,
                            "kills": [0] * n, "elimination_order": [], "match_winner": None})
                continue
            over_for = over_for + 1 if sum(alive) <= 1 else 0
            if over_for >= 45 and now - last_ping > 1.0:
                client.send({"cmd": "ping"})  # the pong carries the game's scores; finish_round runs on it
                last_ping = now
    finally:
        with contextlib.suppress(OSError):
            client.send({"cmd": "unsubscribe"})
            client.send({"cmd": "release_control"})
            client.send({"cmd": "stop_match"})
        client.close()
        pool.close()


async def handle_ws_botmatch(reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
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
                run = _live_match if cfg["backend"] == "live" else _sim_match
                msg = await run(cfg, send, inbox)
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
            sys.path.insert(0, p)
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
