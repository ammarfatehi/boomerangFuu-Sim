#!/usr/bin/env python3
"""Pure-stdlib asyncio HTTP + RFC6455 WebSocket server for Boomerang Fu spectator & playtest.

Serves:
  - viewer/dist/         (built spectator client)
  - /replays/*           (Replay JSON v1 files)
  - /api/arenas          (list of available arena IDs in data/arenas/*.json)
  - /api/bots            (bot match roster and arenas)
  - /api/prepare         (loads the bots of a bot match before it starts, and picks its first map)
  - /health              (liveness check)
  - /ws/playtest         (60 Hz live match via bfu_sim where human controls player_0 vs 5 bots)

Zero extra pip dependencies beyond the standard library (and bfu_sim/numpy when running live matches).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import contextlib
import hashlib
import json
import math
import mimetypes
import os
import random
import struct
import sys
import time
import traceback
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

try:  # macOS IOKit HID reader: bypasses the browser's ~16 ms Gamepad API sampling
    from native_gamepad import get_native_gamepad
except Exception:  # noqa: BLE001
    get_native_gamepad = None  # type: ignore[assignment]

NATIVE_GAMEPAD_ENABLED = os.environ.get("BFU_NATIVE_GAMEPAD", "1") != "0"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.live_pace import Pace, raise_priority, settle_memory

VIEWER_DIST = REPO_ROOT / "viewer" / "dist"
VISUALS_DIR = Path(os.environ.get("BFU_VISUALS") or Path.home() / ".bfu" / "visuals")
REPLAYS_DIR = REPO_ROOT / "replays"
ARENAS_DIR = REPO_ROOT / "data" / "arenas"

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

CORS_HEADERS = (
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type\r\n"
)


# ---------------------------------------------------------------------------
# RFC6455 WebSocket framing helpers (pure stdlib)
# ---------------------------------------------------------------------------


def _ws_accept_key(client_key: str) -> str:
    digest = hashlib.sha1((client_key.strip() + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def encode_ws_frame(payload: bytes, opcode: int = 0x1) -> bytes:
    """Encode a server-to-client (unmasked) RFC6455 WebSocket frame."""
    header = bytearray()
    header.append(0x80 | (opcode & 0x0F))
    length = len(payload)
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    return bytes(header) + payload


async def send_ws_json(writer: asyncio.StreamWriter, obj: dict[str, Any]) -> None:
    data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    writer.write(encode_ws_frame(data, opcode=0x1))
    await writer.drain()


async def read_ws_message(reader: asyncio.StreamReader) -> tuple[int, bytes] | None:
    """Read a single (possibly fragmented) RFC6455 message. Returns (opcode, payload) or None on EOF."""
    chunks: list[bytes] = []
    first_opcode: int | None = None

    while True:
        try:
            head = await reader.readexactly(2)
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            return None

        b1, b2 = head[0], head[1]
        fin = (b1 & 0x80) != 0
        opcode = b1 & 0x0F
        masked = (b2 & 0x80) != 0
        length = b2 & 0x7F

        if length == 126:
            length = struct.unpack("!H", await reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await reader.readexactly(8))[0]

        if length > 4 * 1024 * 1024:
            # Guard against oversized frames
            return (0x8, b"")

        mask_key = await reader.readexactly(4) if masked else b""
        raw = await reader.readexactly(length) if length > 0 else b""

        if masked and length > 0:
            payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(raw))
        else:
            payload = raw

        # Control frames (close=8, ping=9, pong=10) are never fragmented
        if opcode >= 0x8:
            return (opcode, payload)

        if first_opcode is None:
            first_opcode = opcode
        chunks.append(payload)

        if fin:
            return (first_opcode, b"".join(chunks))


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def discover_arenas() -> list[str]:
    if ARENAS_DIR.is_dir():
        found = sorted(p.stem for p in ARENAS_DIR.glob("*.json") if p.stem != "manifest")
        if found:
            # Prefer "rooms" first as the clean default arena when present
            if "rooms" in found:
                found.remove("rooms")
                found.insert(0, "rooms")
            return found
    return ["rooms", "crate_yard", "temple", "pinball", "toaster"]


PLAYED_DIR = REPLAYS_DIR / "played"
HISTORY_FILE = PLAYED_DIR / "history.jsonl"


_SAVE_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-save")


def save_played_game(env: Any, meta: dict[str, Any]) -> dict[str, Any] | None:
    """Save a played match replay + one summary line in history.jsonl. Skips tiny games."""
    try:
        frames = getattr(env, "_replay_frames", None) or []
        if len(frames) < 60:
            return None
        PLAYED_DIR.mkdir(parents=True, exist_ok=True)
        last = frames[-1]
        stamp = time.strftime("%Y%m%d_%H%M%S")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(meta.get("bot_model", "")))
        name = f"{stamp}_{meta.get('arena')}_{meta.get('bot_mode')}_{safe}.json"
        env.save_replay(PLAYED_DIR / name)
        players = last.get("players", [])
        entry = {
            **meta,
            "file": f"/replays/played/{name}",
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ticks": int(last.get("tick", len(frames))),
            "kills": [int(p.get("kills", 0)) for p in players],
            "alive": [bool(p.get("alive")) for p in players],
        }
        with HISTORY_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry
    except Exception as exc:  # never break play because of saving
        print(f"[history] save failed: {exc}")
        return None


def load_history() -> list[dict[str, Any]]:
    if not HISTORY_FILE.is_file():
        return []
    out = []
    for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            out.append(json.loads(line))
    return out[::-1]


def _build_http_response(
    status: str,
    body: bytes,
    content_type: str = "text/plain; charset=utf-8",
    *,
    head_only: bool = False,
) -> bytes:
    headers = (
        f"HTTP/1.1 {status}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Cache-Control: no-cache\r\n"
        f"{CORS_HEADERS}"
        f"Connection: keep-alive\r\n\r\n"
    ).encode("ascii")
    return headers if head_only else headers + body


def _safe_join(base_dir: Path, rel_path: str) -> Path | None:
    cleaned = unquote(rel_path).lstrip("/")
    candidate = (base_dir / cleaned).resolve()
    try:
        candidate.relative_to(base_dir.resolve())
    except ValueError:
        return None
    return candidate


async def serve_http(
    method: str,
    target: str,
    writer: asyncio.StreamWriter,
) -> None:
    if method == "OPTIONS":
        writer.write(_build_http_response("204 No Content", b""))
        await writer.drain()
        return

    head_only = method == "HEAD"
    parsed = urlparse(target)
    path = parsed.path

    if path == "/health":
        body = b'{"status":"ok"}'
        writer.write(_build_http_response("200 OK", body, "application/json; charset=utf-8", head_only=head_only))
        await writer.drain()
        return

    if path == "/api/bots":
        from scripts import botmatch_server

        body = json.dumps({"bots": botmatch_server.list_bots(), "arenas": botmatch_server.list_arenas(),
                           "maps": botmatch_server.list_maps()}).encode("utf-8")
        writer.write(_build_http_response("200 OK", body, "application/json; charset=utf-8"))
        await writer.drain()
        return

    if path == "/api/prepare":
        from scripts import botmatch_server

        q = parse_qs(urlparse(target).query)
        picks = [[x for x in q.get(k, [""])[0].split("|") if x] for k in ("bots", "arenas")]
        n = q.get("n", ["4"])[0]
        out = await botmatch_server.prepare(picks[0], picks[1], min(6, max(1, int(n) if n.isdigit() else 4)))
        writer.write(_build_http_response("200 OK", json.dumps(out).encode("utf-8"), "application/json; charset=utf-8"))
        await writer.drain()
        return

    if path == "/api/map":
        from scripts import botmatch_server

        file_path = botmatch_server.map_file(parse_qs(parsed.query).get("id", [""])[0])
        if file_path is None:
            writer.write(_build_http_response("404 Not Found", b"No such map"))
        else:
            writer.write(_build_http_response("200 OK", await asyncio.to_thread(file_path.read_bytes), "application/json; charset=utf-8"))
        await writer.drain()
        return

    if path == "/api/arenas":
        body = json.dumps({"arenas": discover_arenas()}).encode("utf-8")
        writer.write(_build_http_response("200 OK", body, "application/json; charset=utf-8"))
        await writer.drain()
        return

    if path == "/api/history":
        body = json.dumps(load_history()).encode("utf-8")
        writer.write(_build_http_response("200 OK", body, "application/json; charset=utf-8"))
        await writer.drain()
        return

    if path.startswith("/replays/"):
        file_path = _safe_join(REPLAYS_DIR, path[len("/replays/"):])
        if file_path and file_path.is_file():
            ctype = mimetypes.guess_type(str(file_path))[0] or "application/json"
            writer.write(_build_http_response("200 OK", await asyncio.to_thread(file_path.read_bytes), ctype))
        else:
            writer.write(_build_http_response("404 Not Found", b"Replay not found"))
        await writer.drain()
        return

    if path.startswith("/visuals/"):
        # map visuals read from this machine's copy of the game (scripts/extract/visuals.py); optional
        file_path = _safe_join(VISUALS_DIR, path[len("/visuals/"):])
        if file_path and file_path.is_file():
            ctype = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            writer.write(_build_http_response("200 OK", await asyncio.to_thread(file_path.read_bytes), ctype, head_only=head_only))
        else:
            writer.write(_build_http_response("404 Not Found", b"No visuals", head_only=head_only))
        await writer.drain()
        return

    # Serve viewer/dist static files
    if not VIEWER_DIST.is_dir():
        msg = (
            b"viewer/dist not found. Run `cd viewer && npm install && npm run build` "
            b"or connect via `npm run dev` on port 5173."
        )
        writer.write(_build_http_response("503 Service Unavailable", msg))
        await writer.drain()
        return

    rel = "index.html" if path in ("", "/") else path.lstrip("/")
    file_path = _safe_join(VIEWER_DIST, rel)
    if file_path is None or not file_path.is_file():
        # SPA fallback
        file_path = VIEWER_DIST / "index.html"
    if file_path.is_file():
        ctype = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        writer.write(_build_http_response("200 OK", await asyncio.to_thread(file_path.read_bytes), ctype, head_only=head_only))
    else:
        writer.write(_build_http_response("404 Not Found", b"Not Found", head_only=head_only))
    await writer.drain()


# ---------------------------------------------------------------------------
# Live 60 Hz playtest match loop
# ---------------------------------------------------------------------------


def _import_sim() -> tuple[Any, Any, list[Any]] | tuple[None, None, str]:
    try:
        import numpy as np

        from bfu_sim.bots import BoomerangSpammerBot, ChaserBot, RandomBot
        from bfu_sim.env import BoomerangFuEnv
    except (ImportError, OSError, RuntimeError) as exc:
        hint = (
            f"bfu_sim is not built/installed yet ({exc}). "
            "Build the Rust core first with: "
            "DEVELOPER_DIR=/Library/Developer/CommandLineTools "
            'PATH="$HOME/.cargo/bin:$PATH" .venv/bin/maturin develop --release'
        )
        return None, None, hint
    return np, BoomerangFuEnv, [ChaserBot, BoomerangSpammerBot, RandomBot]


def _discover_models() -> dict[str, Any]:
    """Selectable opponent models: "builtin" plus every bot in the central bot registry
    (~/.bfu/bots.json, see tournament.submissions), by its registry name. Read per connection,
    so editing the registry needs no restart."""
    from tournament.submissions import registry_bots

    models: dict[str, Any] = {"builtin": None}
    for b in registry_bots():
        models[str(b["name"])] = f"reg:{b['id']}"
    return models


def _default_model(models: dict[str, Any]) -> str:
    want = os.environ.get("PLAY_DEFAULT_MODEL")
    return want if want in models else next(iter(list(models)[1:]), "builtin")  # first registry entry


def _model_factory(spec: str | None, builtin: list[Any]) -> tuple[list[Any], int]:
    """(bot factories, obs version) for a model spec (None = the built-in bots)."""
    if spec is None:
        return builtin, 1
    from training.agents import agent_obs_version, load_agent

    probe = load_agent(spec)
    return [lambda: load_agent(spec)], agent_obs_version(probe)


BOT_MODES: dict[str, tuple[int, bool]] = {
    "solo": (1, False),
    "dummies": (6, True),
    "1bot": (2, False),
    "3bots": (4, False),
    "5bots": (6, False),
}


def _resolve_bot_mode(raw: str | None) -> tuple[str, int, bool]:
    key = (raw or "solo").strip().lower()
    if key not in BOT_MODES:
        key = "solo"
    active_players, passive_dummies = BOT_MODES[key]
    return key, active_players, passive_dummies


def _parse_bool_param(val: Any, default: bool = True) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("0", "false", "off", "no"):
            return False
        if low in ("1", "true", "on", "yes"):
            return True
    return default


def _rotate_screen_to_arena(sx: float, sy: float, rot_rad: float) -> tuple[float, float]:
    """Rotate screen-space input (+X right, +Y up) into arena-local sim coordinates.

    Matches GameCamera's Unity-world alignment (`viewer/src/gameCamera.ts`):
    arena-local -> world is R(+rot), so screen/world -> arena-local is R(-rot).
    """
    if abs(rot_rad) < 1e-6 or (sx == 0.0 and sy == 0.0):
        return sx, sy
    c = math.cos(rot_rad)
    s = math.sin(rot_rad)
    return (sx * c + sy * s, -sx * s + sy * c)


def _compute_winner(frame: dict[str, Any], active_players: int = 6) -> int | None:
    alive = [
        p["id"]
        for p in frame.get("players", [])
        if p.get("alive") and int(p.get("id", 0)) < active_players
    ]
    return alive[0] if len(alive) == 1 else None


PLAYTEST_GOAL = 5  # the game's default
HOLD_S = 25.0  # at most this long for a page to load the map and play its READY/GO


async def handle_ws_playtest(
    target: str,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    parsed = urlparse(target)
    qs = parse_qs(parsed.query)
    available = discover_arenas()
    arena_id = qs.get("arena_id", qs.get("arena", [available[0]]))[0]
    if arena_id not in available and available:
        arena_id = available[0]
    bot_mode, active_players, passive_dummies = _resolve_bot_mode(qs.get("bot_mode", ["solo"])[0])
    raw_powerups = qs.get("powerups_enabled", qs.get("powerups", [None]))[0]
    powerups_enabled = _parse_bool_param(raw_powerups, default=False)
    # a page with a map's art to load and a READY/GO to show asks for its rounds to wait until it says "ready"
    waits = _parse_bool_param(qs.get("wait", ["0"])[0], default=False)
    hold_until = 0.0
    paused = False
    bot_models = _discover_models()
    bot_model = qs.get("bot_model", [""])[0]
    if bot_model not in bot_models:
        bot_model = _default_model(bot_models)

    np, env_cls, bots_or_err = _import_sim()
    if env_cls is None or np is None:
        await send_ws_json(writer, {"type": "error", "message": str(bots_or_err)})
        writer.write(encode_ws_frame(b"", opcode=0x8))
        await writer.drain()
        return

    from bfu_sim.scoring import DeathMatchScore

    bot_classes = bots_or_err
    latest_action = [0.0, 0.0, 0.0, 0.0, 0.0]
    # Low-latency input path: the client streams inputs as soon as they change (up to
    # ~250 Hz), so several messages can arrive between two 60 Hz sim ticks. Edge-triggered
    # buttons (dash, slash) are latched until the next tick consumes them so a quick tap is
    # never overwritten by a later "released" message. `latest_seq` is echoed back in each
    # frame so the client can reconcile its local movement prediction.
    sticky_press = [0.0, 0.0]
    latest_seq = -1
    restart_req: dict[str, Any] = {
        "pending": False,
        "fresh": True,
        "arena": arena_id,
        "bot_mode": bot_mode,
        "bot_model": bot_model,
        "powerups_enabled": powerups_enabled,
    }
    settings_req: dict[str, Any] = {
        "pending": False,
        "powerups_enabled": powerups_enabled,
    }
    # Screen-space input is turned into arena space by the arena's camera rotation.
    input_rot: dict[str, Any] = {"rad": 0.0}
    closed = False

    def _update_input_rot(arena_obj: dict[str, Any]) -> None:
        input_rot["rad"] = math.radians(float(arena_obj.get("box_rot_deg") or 0.0))

    # Bots already loaded on this connection, by model. Some take a third of a second to get to know a map, and
    # remember it; between matches they are only reset, as in a tournament.
    loaded: dict[str, tuple[list[Any], int, list[Any]]] = {}

    # The match goes on over several rounds, scored as the real game does; "restart" begins a new one.
    match: dict[str, Any] = {"score": None, "powerups": "new", "round": 0, "key": None}

    def round_info() -> dict[str, Any]:
        score = match["score"]
        return {**score.sheet(), "round": match["round"], "leader": score.leader(), "tiebreaker": score.tiebreaker,
                "seats": score.round_seats(), "shields": score.shielded_seats()}

    def create_match(
        selected_arena: str,
        selected_mode: str,
        selected_powerups: bool = False,
    ) -> tuple[Any, dict[str, Any], asyncio.Task[dict[str, Any]], str, int, bool, bool]:
        mode_key, n_active, is_dummies = _resolve_bot_mode(selected_mode)
        saved["done"] = False
        saved["meta"] = {
            "arena": selected_arena,
            "bot_mode": selected_mode,
            "bot_model": restart_req["bot_model"] if not is_dummies and n_active > 1 else "-",
            "powerups": bool(selected_powerups),
        }
        seed = random.randint(1, 2**31 - 1)
        model = restart_req["bot_model"]
        if is_dummies or n_active < 2:
            classes, obs_version, crew = bot_classes, 1, []
        elif model in loaded:
            classes, obs_version, crew = loaded[model]
        else:
            try:
                classes, obs_version = _model_factory(bot_models.get(model), bot_classes)
                crew = []
                loaded[model] = (classes, obs_version, crew)
            except Exception as exc:  # noqa: BLE001 - a broken registry entry falls back to the built-ins
                print(f"[playtest_server] bot model {model!r} failed to load: {exc}")
                classes, obs_version, crew = bot_classes, 1, []
        env = env_cls(
            arena_id=selected_arena,
            record_replay=True,
            active_players=n_active,
            powerups_enabled=selected_powerups,
            combat_delay_at_start_s=1.2,  # as in Bot Match: disc in hand 1.2 s after GO
            **({"obs_version": obs_version} if obs_version != 1 else {}),
        )
        score = match["score"]
        if restart_req["fresh"] or score is None or score.over or match["key"] != (selected_mode, restart_req["bot_model"]):
            score = DeathMatchScore(n_active, PLAYTEST_GOAL)
            match.update(score=score, powerups="new", round=0, key=(selected_mode, restart_req["bot_model"]))
        restart_req["fresh"] = True
        match["round"] += 1
        seats = score.round_seats()
        obs, _infos = env.reset(seed=seed, options={
            **({"round_end_delay_s": 1.45} if n_active > 1 else {}), "powerup_match": match["powerups"], "shield_seats": score.shielded_seats(),
            "absent_seats": [i for i in range(n_active) if i not in seats]})
        resolved_powerups = bool(getattr(env, "powerups_enabled", selected_powerups))
        env._play_map_info = env.get_map_info()

        def get_bots() -> dict[str, Any]:
            from training.map_info import call_round_start

            bots: dict[str, Any] = {}
            for idx in range(1, 1 if is_dummies else n_active):
                if len(crew) < idx:
                    crew.append(classes[(idx - 1) % len(classes)]())
                bot = bots[f"player_{idx}"] = crew[idx - 1]
                if hasattr(bot, "reset"):
                    bot.reset()
                # bots that read the map (walls, crates, routes) get it like in Bot Match / tournaments
                call_round_start(bot, env._play_map_info)
            settle_memory(f"bots {model if bots else ''}")
            return bots

        # on a thread: the page can load the new map meanwhile
        return env, obs, asyncio.create_task(asyncio.to_thread(get_bots)), mode_key, n_active, is_dummies, resolved_powerups

    saved: dict[str, Any] = {"done": False, "meta": {}}

    def _save(env_obj: Any, winner: Any, how: str) -> None:
        if saved["done"] or env_obj is None:
            return
        saved["done"] = True
        meta = {
            **saved["meta"],
            "winner_id": winner,
            "human_won": winner == 0,
            "end": how,
        }
        # Writing a minute-long replay takes ~0.8 s of streaming json.dump. On the event loop that
        # froze every live match on this server (lag spikes on each restart/finish/quit), so it runs
        # on a worker thread; json.dump yields the GIL every few ms, so ticks keep their pace.
        _SAVE_POOL.submit(save_played_game, env_obj, meta)

    async def recv_loop() -> None:
        nonlocal closed, latest_action, latest_seq, hold_until, paused
        while not closed:
            msg = await read_ws_message(reader)
            if msg is None:
                closed = True
                break
            opcode, payload = msg
            if opcode == 0x8:  # Close
                closed = True
                writer.write(encode_ws_frame(b"", opcode=0x8))
                await writer.drain()
                break
            if opcode == 0x9:  # Ping -> Pong
                writer.write(encode_ws_frame(payload, opcode=0xA))
                await writer.drain()
                continue
            if opcode == 0x1:  # Text JSON
                try:
                    data = json.loads(payload.decode("utf-8"))
                except json.JSONDecodeError:
                    continue
                mtype = data.get("type")
                if mtype == "input":
                    raw = data.get("action")
                    if isinstance(raw, list) and len(raw) == 5:
                        latest_action = [
                            max(-1.0, min(1.0, float(raw[0]))),
                            max(-1.0, min(1.0, float(raw[1]))),
                            1.0 if float(raw[2]) >= 0.5 else 0.0,
                            1.0 if float(raw[3]) >= 0.5 else 0.0,
                            1.0 if float(raw[4]) >= 0.5 else 0.0,
                        ]
                        if latest_action[3] > 0.0:
                            sticky_press[0] = 1.0
                        if latest_action[4] > 0.0:
                            sticky_press[1] = 1.0
                        seq = data.get("seq")
                        if isinstance(seq, int):
                            latest_seq = seq
                elif mtype == "ready":
                    hold_until = 0.0
                elif mtype in ("pause", "resume"):
                    paused = mtype == "pause"
                    sticky_press[:] = [0.0, 0.0]  # what is pressed in the pause menu is not for the fighter
                elif mtype == "next":  # the score screen is through
                    restart_req["fresh"] = False
                    restart_req["pending"] = True
                elif mtype == "restart":
                    restart_req["fresh"] = True
                    req_arena = data.get("arena_id") or data.get("arena")
                    if isinstance(req_arena, str) and req_arena:
                        restart_req["arena"] = req_arena
                    req_mode = data.get("bot_mode")
                    if isinstance(req_mode, str) and req_mode:
                        restart_req["bot_mode"] = req_mode
                    req_model = data.get("bot_model")
                    if isinstance(req_model, str) and req_model in bot_models:
                        restart_req["bot_model"] = req_model
                    if "powerups_enabled" in data and data["powerups_enabled"] is not None:
                        restart_req["powerups_enabled"] = _parse_bool_param(
                            data["powerups_enabled"],
                            default=restart_req["powerups_enabled"],
                        )
                    elif "powerups" in data and data["powerups"] is not None:
                        restart_req["powerups_enabled"] = _parse_bool_param(
                            data["powerups"],
                            default=restart_req["powerups_enabled"],
                        )
                    restart_req["pending"] = True
                elif mtype == "set_settings":
                    if "powerups_enabled" in data and data["powerups_enabled"] is not None:
                        val = _parse_bool_param(
                            data["powerups_enabled"],
                            default=restart_req["powerups_enabled"],
                        )
                        restart_req["powerups_enabled"] = val
                        settings_req["powerups_enabled"] = val
                        settings_req["pending"] = True
                    elif "powerups" in data and data["powerups"] is not None:
                        val = _parse_bool_param(
                            data["powerups"],
                            default=restart_req["powerups_enabled"],
                        )
                        restart_req["powerups_enabled"] = val
                        settings_req["powerups_enabled"] = val
                        settings_req["pending"] = True
                    if _parse_bool_param(data.get("restart"), default=False):
                        restart_req["pending"] = True

    # ---- Native HID gamepad (server-side, lowest latency path) ----------------
    pad = get_native_gamepad() if (NATIVE_GAMEPAD_ENABLED and get_native_gamepad) else None
    loop = asyncio.get_running_loop()
    pad_prev = {"dash": False, "slash": False, "restart": False}

    def _push_pad(st: Any) -> None:
        if closed:
            return
        raw_mx, raw_my = st.move()
        mx, my = _rotate_screen_to_arena(raw_mx, raw_my, input_rot["rad"])
        msg = {
            "type": "pad",
            "seq": st.seq,
            "connected": st.connected,
            "name": st.name,
            "hz": round(st.report_hz, 1),
            "action": [round(mx, 4), round(my, 4), 1.0 if st.throw else 0.0,
                       1.0 if st.dash else 0.0, 1.0 if st.slash else 0.0],
        }
        with contextlib.suppress(Exception):
            writer.write(encode_ws_frame(json.dumps(msg, separators=(",", ":")).encode(), opcode=0x1))

    def _on_pad(st: Any) -> None:  # called on the HID thread
        def apply() -> None:
            if st.dash and not pad_prev["dash"]:
                sticky_press[0] = 1.0
            if st.slash and not pad_prev["slash"]:
                sticky_press[1] = 1.0
            if st.restart and not pad_prev["restart"]:  # the page decides what it means on the screen it shows
                with contextlib.suppress(Exception):
                    writer.write(encode_ws_frame(b'{"type":"pad_restart"}', opcode=0x1))
            pad_prev.update(dash=st.dash, slash=st.slash, restart=st.restart)
            _push_pad(st)
        loop.call_soon_threadsafe(apply)

    recv_task = asyncio.create_task(recv_loop())

    if pad is not None:
        pad.add_listener(_on_pad)

    try:
        env, obs, bots_task, bot_mode, active_players, passive_dummies, powerups_enabled = create_match(
            arena_id,
            bot_mode,
            powerups_enabled,
        )
        arena_dict = env.get_arena_dict()
        _update_input_rot(arena_dict)
        if pad is not None:
            _push_pad(pad.state())
        snapshot = last = env.get_snapshot()
        await send_ws_json(
            writer,
            {
                "type": "init",
                "arena": arena_dict,
                "frame": snapshot,
                "bot_mode": bot_mode,
                "bot_models": list(bot_models),
                "bot_model": restart_req["bot_model"],
                "active_players": active_players,
                "powerups_enabled": powerups_enabled,
                **round_info(),
            },
        )
        match_done = False

        hold_until = time.perf_counter() + HOLD_S if waits else 0.0
        pace = Pace()

        while not closed:
            if restart_req["pending"]:
                restart_req["pending"] = False
                settings_req["pending"] = False
                paused = False
                arena_id = restart_req["arena"]
                req_mode = restart_req["bot_mode"]
                req_powerups = bool(restart_req["powerups_enabled"])
                _save(env, None, "restarted")
                await asyncio.wait([bots_task])  # they are about to be used again
                env, obs, bots_task, bot_mode, active_players, passive_dummies, powerups_enabled = create_match(
                    arena_id,
                    req_mode,
                    req_powerups,
                )
                arena_dict = env.get_arena_dict()
                _update_input_rot(arena_dict)
                latest_action = [0.0, 0.0, 0.0, 0.0, 0.0]
                sticky_press[0] = 0.0
                sticky_press[1] = 0.0
                if pad is not None:
                    _push_pad(pad.state())
                snapshot = last = env.get_snapshot()
                match_done = False
                await send_ws_json(
                    writer,
                    {
                        "type": "init",
                        "arena": arena_dict,
                        "frame": snapshot,
                        "bot_mode": bot_mode,
                        "bot_models": list(bot_models),
                        "bot_model": restart_req["bot_model"],
                        "active_players": active_players,
                        "powerups_enabled": powerups_enabled,
                        **round_info(),
                    },
                )
                hold_until = time.perf_counter() + HOLD_S if waits else 0.0
                pace = Pace()
            elif settings_req["pending"]:
                settings_req["pending"] = False
                powerups_enabled = bool(settings_req["powerups_enabled"])
                if hasattr(env, "set_powerups_enabled"):
                    env.set_powerups_enabled(powerups_enabled)
                powerups_enabled = bool(getattr(env, "powerups_enabled", powerups_enabled))
                await send_ws_json(
                    writer,
                    {
                        "type": "settings",
                        "powerups_enabled": powerups_enabled,
                    },
                )

            if paused:
                if hold_until:
                    hold_until = time.perf_counter() + HOLD_S
                await pace.next()
                sticky_press[:] = [0.0, 0.0]
                continue
            if hold_until > time.perf_counter() or not bots_task.done():
                await pace.next()
                continue
            hold_until = 0.0
            bots = bots_task.result()

            actions: dict[str, Any] = {}
            if not match_done:  # the bots know all they need since the last tick
                active_agents = list(env.agents)
                from training.map_info import wants_map_state

                _mi = getattr(env, "_play_map_info", None)
                _ms = env.get_map_state(_mi) if _mi is not None and any(wants_map_state(b) for b in bots.values()) else None
                for agent_name in active_agents:
                    if agent_name == "player_0":
                        continue  # read last, below
                    if passive_dummies:
                        actions[agent_name] = np.zeros(5, dtype=np.float32)
                    else:
                        bot = bots.get(agent_name)
                        agent_obs = obs.get(agent_name)
                        if bot is not None and agent_obs is not None:
                            if _ms is not None and wants_map_state(bot):
                                bot.observe_map(_ms)
                            act = np.asarray(bot.act(agent_obs), dtype=np.float32).reshape(5)
                            actions[agent_name] = np.clip(
                                act,
                                np.array([-1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                                np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                            )
                        else:
                            actions[agent_name] = np.zeros(5, dtype=np.float32)

            await pace.next()
            if restart_req["pending"] or paused or closed:
                continue

            if not match_done:
                p0_action = list(latest_action)
                p0_action[3] = max(p0_action[3], sticky_press[0])
                p0_action[4] = max(p0_action[4], sticky_press[1])
                sticky_press[0] = 0.0
                sticky_press[1] = 0.0
                applied_seq = latest_seq
                applied_pad_seq = -1
                if pad is not None:
                    ps = pad.state()
                    if ps.connected:
                        applied_pad_seq = ps.seq
                        raw_mx, raw_my = ps.move()
                        if raw_mx or raw_my:
                            pmx, pmy = _rotate_screen_to_arena(raw_mx, raw_my, input_rot["rad"])
                            p0_action[0], p0_action[1] = pmx, pmy
                        if ps.throw:
                            p0_action[2] = 1.0
                        if ps.dash:
                            p0_action[3] = 1.0
                        if ps.slash:
                            p0_action[4] = 1.0
                if "player_0" in active_agents:
                    actions["player_0"] = np.array(p0_action, dtype=np.float32)
                obs, _rewards, terms, truncs, _infos = env.step(actions)
                snapshot = env.get_snapshot()
                done = (
                    len(env.agents) == 0
                    or (bool(terms) and all(terms.values()))
                    or (bool(truncs) and all(truncs.values()))
                )
                score = match["score"]
                before = {p["id"]: p for p in last["players"]}
                now = {p["id"]: p for p in snapshot["players"]}
                decided = score.process_events(
                    snapshot.get("events", []),
                    [bool(before[i]["alive"]) for i in range(active_players)],
                    [bool(now[i]["alive"]) and not now[i]["is_falling"] and not now[i]["on_fire"] for i in range(active_players)],
                )
                last = snapshot
                done = done or decided
                winner_id = (score.champion if decided else _compute_winner(snapshot, active_players)) if done else None
                if done:
                    if not decided:
                        score.end_round(winner_id)
                    match["powerups"] = env.powerup_match_state()
                    match_done = True
                    _save(env, winner_id, "finished")

                await send_ws_json(
                    writer,
                    {
                        "type": "frame",
                        "frame": snapshot,
                        "input_seq": applied_seq,
                        "pad_seq": applied_pad_seq,
                        "done": done,
                        "winner_id": winner_id,
                    },
                )
                if done:
                    await send_ws_json(
                        writer,
                        {
                            "type": "round_end",
                            "winner": winner_id,
                            "decided": decided,
                            "match_winner": score.champion,
                            "match_over": score.over,
                            "tiebreaker_next": score.tiebreaker and not score.over,
                            **score.sheet(),
                        },
                    )
    except (ConnectionResetError, BrokenPipeError):
        pass
    except (ImportError, RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
        with contextlib.suppress(OSError, RuntimeError):
            await send_ws_json(writer, {"type": "error", "message": f"Playtest error: {exc}"})
    finally:
        closed = True
        with contextlib.suppress(Exception):
            _save(env, None, "quit")
        recv_task.cancel()
        if pad is not None:
            pad.remove_listener(_on_pad)


# ---------------------------------------------------------------------------
# Connection dispatcher
# ---------------------------------------------------------------------------


async def handle_client(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    """One connection: a WebSocket, or one page request after another (a new connection for each of a map's many
    pictures made loading slow)."""
    with contextlib.suppress(ConnectionResetError, BrokenPipeError):
        while await _handle_request(reader, writer):
            pass
    with contextlib.suppress(OSError, RuntimeError):
        writer.close()
        await writer.wait_closed()


async def _handle_request(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> bool:
    """Answers one request. True: the connection is good for another."""
    try:
        request_line = await asyncio.wait_for(reader.readline(), timeout=30.0)
        if not request_line:
            return False
        parts = request_line.decode("iso-8859-1").strip().split(" ")
        if len(parts) < 2:
            return False
        method, target = parts[0], parts[1]

        headers: dict[str, str] = {}
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=10.0)
            if not line or line in (b"\r\n", b"\n"):
                break
            decoded = line.decode("iso-8859-1").strip()
            if ":" in decoded:
                k, v = decoded.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        upgrade = headers.get("upgrade", "").lower()
        ws_key = headers.get("sec-websocket-key")
        parsed_path = urlparse(target).path

        if upgrade == "websocket" and ws_key and parsed_path in ("/ws/botmatch", "/ws/batch"):
            from scripts import botmatch_server

            writer.write((
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {_ws_accept_key(ws_key)}\r\n\r\n"
            ).encode("ascii"))
            await writer.drain()
            handler = botmatch_server.handle_ws_botmatch if parsed_path == "/ws/botmatch" else botmatch_server.handle_ws_batch
            await handler(reader, writer, send_ws_json, read_ws_message)
        elif upgrade == "websocket" and ws_key and parsed_path == "/ws/playtest":
            accept = _ws_accept_key(ws_key)
            handshake = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            ).encode("ascii")
            writer.write(handshake)
            await writer.drain()
            await handle_ws_playtest(target, reader, writer)
        else:
            await serve_http(method, target, writer)
            return method in ("GET", "HEAD") and parts[-1] == "HTTP/1.1" and headers.get("connection", "").lower() != "close"
    except (TimeoutError, ConnectionResetError, BrokenPipeError):
        pass
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    return False


async def run_server(host: str, port: int) -> None:
    try:  # browsers try ::1 first for "localhost", and lose 0.2 s per connection if nobody listens there
        server = await asyncio.start_server(handle_client, [host, "::1"] if host in ("127.0.0.1", "localhost") else host, port)
    except OSError:
        server = await asyncio.start_server(handle_client, host, port)
    if NATIVE_GAMEPAD_ENABLED and get_native_gamepad is not None:
        get_native_gamepad()  # start HID thread early so the pad is ready on first connect
    addrs = ", ".join(str(sock.getsockname()) for sock in (server.sockets or []))
    print(f"[playtest_server] Serving Boomerang Fu Spectator & Playtest on http://{host}:{port} ({addrs})")
    print(f"[playtest_server] viewer/dist: {'found' if VIEWER_DIST.is_dir() else 'missing (run npm run build)'}")
    print(f"[playtest_server] arenas: {', '.join(discover_arenas())}")
    async with server:
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Boomerang Fu HTTP + WebSocket playtest server")
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "127.0.0.1"),
        help="Bind host (default: HOST env var or 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8765")),
        help="Bind port (default: PORT env var or 8765)",
    )
    args = parser.parse_args()
    raise_priority()
    try:
        asyncio.run(run_server(args.host, args.port))
    except KeyboardInterrupt:
        print("\n[playtest_server] Shutting down.")


if __name__ == "__main__":
    main()
