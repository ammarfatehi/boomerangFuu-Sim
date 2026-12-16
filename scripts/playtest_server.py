#!/usr/bin/env python3
"""Pure-stdlib asyncio HTTP + RFC6455 WebSocket server for Boomerang Fu spectator & playtest.

Serves:
  - viewer/dist/         (built spectator client)
  - /replays/*           (Replay JSON v1 files)
  - /api/arenas          (list of available arena IDs in data/arenas/*.json)
  - /api/replays         (list of available replay JSON files in replays/)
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
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

try:  # macOS IOKit HID reader: bypasses the browser's ~16 ms Gamepad API sampling
    from native_gamepad import get_native_gamepad
except Exception:  # noqa: BLE001
    get_native_gamepad = None  # type: ignore[assignment]

NATIVE_GAMEPAD_ENABLED = os.environ.get("BFU_NATIVE_GAMEPAD", "1") != "0"

REPO_ROOT = Path(__file__).resolve().parent.parent
VIEWER_DIST = REPO_ROOT / "viewer" / "dist"
REPLAYS_DIR = REPO_ROOT / "replays"
ARENAS_DIR = REPO_ROOT / "data" / "arenas"
CATALOG_DIR = REPO_ROOT / "data" / "catalog"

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


def _infer_biome_from_id(arena_id: str) -> str:
    low = arena_id.lower()
    if "temple" in low or "shrine" in low:
        return "temple"
    if "toaster" in low or "kitchen" in low:
        return "kitchen"
    if "pinball" in low or "island" in low or "beach" in low or "dock" in low or "ship" in low:
        return "island"
    if "ice" in low or "frost" in low or "winter" in low or "snow" in low or "glacier" in low:
        return "winter"
    if "jungle" in low or "swamp" in low or "vine" in low:
        return "jungle"
    if "dojo" in low:
        return "dojo"
    return "meadow"


def load_arena_manifest() -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    manifest_candidates = [
        REPO_ROOT / "data" / "arenas_manifest.json",
        ARENAS_DIR / "manifest.json",
    ]
    manifest_path = next((p for p in manifest_candidates if p.is_file()), None)
    if manifest_path is not None:
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("arenas"), list):
                for item in raw["arenas"]:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        entries.append(item)
                        seen_ids.add(item["id"])
            elif isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        entries.append(item)
                        seen_ids.add(item["id"])
        except (OSError, json.JSONDecodeError):
            pass

    # Include any arena JSONs not explicitly listed in manifest.json
    if ARENAS_DIR.is_dir():
        for p in sorted(ARENAS_DIR.glob("*.json")):
            if p.stem == "manifest" or p.stem in seen_ids:
                continue
            name = p.stem.replace("_", " ").title()
            source = "extracted"
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if isinstance(data.get("name"), str) and data["name"]:
                        name = data["name"]
                    src_scene = str(data.get("source_scene", ""))
                    if "replica" in src_scene.lower() or "wiki" in src_scene.lower():
                        source = "replica"
            except (OSError, json.JSONDecodeError):
                pass
            entries.append(
                {
                    "id": p.stem,
                    "name": name,
                    "file": p.name,
                    "biome": _infer_biome_from_id(p.stem),
                    "source": source,
                }
            )
            seen_ids.add(p.stem)

    return {"version": 1, "arenas": entries}


def load_catalog_summary() -> dict[str, Any]:
    result: dict[str, Any] = {}
    if not CATALOG_DIR.is_dir():
        return result
    for key in ("characters", "maps", "assets"):
        fp = CATALOG_DIR / f"{key}.json"
        if fp.is_file():
            try:
                result[key] = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                result[key] = None
    return result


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


def discover_replays() -> list[str]:
    if not REPLAYS_DIR.is_dir():
        return []
    return sorted(
        f"/replays/{p.name}"
        for p in REPLAYS_DIR.glob("*.json")
        if p.is_file()
    )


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
        f"Connection: close\r\n\r\n"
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
        import botmatch_server

        body = json.dumps({"bots": botmatch_server.list_bots(), "arenas": botmatch_server.list_arenas()}).encode("utf-8")
        writer.write(_build_http_response("200 OK", body, "application/json; charset=utf-8"))
        await writer.drain()
        return

    if path == "/api/arenas":
        manifest = load_arena_manifest()
        body = json.dumps({"arenas": discover_arenas(), "manifest": manifest["arenas"]}).encode("utf-8")
        writer.write(_build_http_response("200 OK", body, "application/json; charset=utf-8"))
        await writer.drain()
        return

    if path == "/api/arenas/manifest":
        body = json.dumps(load_arena_manifest()).encode("utf-8")
        writer.write(_build_http_response("200 OK", body, "application/json; charset=utf-8"))
        await writer.drain()
        return

    if path.startswith("/api/arenas/"):
        raw_name = path[len("/api/arenas/"):].strip("/")
        fname = raw_name if raw_name.endswith(".json") else f"{raw_name}.json"
        file_path = _safe_join(ARENAS_DIR, fname)
        if file_path and file_path.is_file():
            writer.write(_build_http_response("200 OK", file_path.read_bytes(), "application/json; charset=utf-8"))
        else:
            writer.write(_build_http_response("404 Not Found", b"Arena not found"))
        await writer.drain()
        return

    if path.startswith("/arenas/"):
        file_path = _safe_join(ARENAS_DIR, path[len("/arenas/"):])
        if file_path and file_path.is_file():
            writer.write(_build_http_response("200 OK", file_path.read_bytes(), "application/json; charset=utf-8"))
        else:
            writer.write(_build_http_response("404 Not Found", b"Arena not found"))
        await writer.drain()
        return

    if path == "/api/catalog":
        body = json.dumps(load_catalog_summary()).encode("utf-8")
        writer.write(_build_http_response("200 OK", body, "application/json; charset=utf-8"))
        await writer.drain()
        return

    if path.startswith("/api/catalog/"):
        raw_name = path[len("/api/catalog/"):].strip("/")
        fname = raw_name if raw_name.endswith(".json") else f"{raw_name}.json"
        file_path = _safe_join(CATALOG_DIR, fname)
        if file_path and file_path.is_file():
            writer.write(_build_http_response("200 OK", file_path.read_bytes(), "application/json; charset=utf-8"))
        else:
            writer.write(_build_http_response("404 Not Found", b"Catalog file not found"))
        await writer.drain()
        return

    if path == "/api/history":
        body = json.dumps(load_history()).encode("utf-8")
        writer.write(_build_http_response("200 OK", body, "application/json; charset=utf-8"))
        await writer.drain()
        return

    if path == "/api/replays":
        body = json.dumps({"replays": discover_replays()}).encode("utf-8")
        writer.write(_build_http_response("200 OK", body, "application/json; charset=utf-8"))
        await writer.drain()
        return

    if path.startswith("/replays/"):
        file_path = _safe_join(REPLAYS_DIR, path[len("/replays/"):])
        if file_path and file_path.is_file():
            ctype = mimetypes.guess_type(str(file_path))[0] or "application/json"
            writer.write(_build_http_response("200 OK", file_path.read_bytes(), ctype))
        else:
            writer.write(_build_http_response("404 Not Found", b"Replay not found"))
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
        writer.write(_build_http_response("200 OK", file_path.read_bytes(), ctype, head_only=head_only))
    else:
        writer.write(_build_http_response("404 Not Found", b"Not Found", head_only=head_only))
    await writer.drain()


# ---------------------------------------------------------------------------
async def precise_sleep(seconds: float) -> None:
    """Sleep on a worker thread. On Windows asyncio.sleep wakes in ~15.6 ms steps, which made the
    60 Hz loop tick at ~57 Hz in alternating 15/31 ms gaps (choppy and slow); time.sleep uses a
    high-resolution timer since Python 3.11."""
    await asyncio.get_running_loop().run_in_executor(None, time.sleep, seconds)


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
    """Selectable opponent models: "builtin" plus PLAY_MODELS="name=path.npz,..." (allen-bot v2 weights)."""
    models: dict[str, Any] = {"builtin": None}
    for item in filter(None, (os.environ.get("PLAY_MODELS") or "").split(",")):
        name, _, path = item.partition("=")
        if name.strip() and path.strip():
            models[name.strip()] = path.strip()
    return models


BOT_MODELS = _discover_models()
DEFAULT_MODEL = os.environ.get("PLAY_DEFAULT_MODEL") or next(reversed(BOT_MODELS))


def _model_factory(name: str, builtin: list[Any]) -> tuple[list[Any], bool]:
    """(bot classes, needs obs v2) for a model name."""
    path = BOT_MODELS.get(name)
    if path is None:
        return builtin, False
    import functools
    import sys as _sys

    _sys.path.insert(0, str(REPO_ROOT))
    from allen_bot.submission_v2 import AllenBotV2

    return [functools.partial(AllenBotV2, weights_path=path)], True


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
    bot_model = qs.get("bot_model", [DEFAULT_MODEL])[0]
    if bot_model not in BOT_MODELS:
        bot_model = DEFAULT_MODEL
    raw_view_mode = qs.get("view_mode", ["3d"])[0].strip().lower()
    view_mode = "2d" if raw_view_mode == "2d" else "3d"

    np, env_cls, bots_or_err = _import_sim()
    if env_cls is None or np is None:
        await send_ws_json(writer, {"type": "error", "message": str(bots_or_err)})
        writer.write(encode_ws_frame(b"", opcode=0x8))
        await writer.drain()
        return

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
        "arena": arena_id,
        "bot_mode": bot_mode,
        "powerups_enabled": powerups_enabled,
        "bot_model": bot_model,
    }
    settings_req: dict[str, Any] = {
        "pending": False,
        "powerups_enabled": powerups_enabled,
    }
    input_rot: dict[str, Any] = {
        "view_mode": view_mode,
        "box_rot_deg": 0.0,
        "rad": 0.0,
    }
    closed = False

    def _update_input_rot(arena_obj: dict[str, Any] | None = None, new_view_mode: str | None = None) -> None:
        if arena_obj is not None:
            input_rot["box_rot_deg"] = float(arena_obj.get("box_rot_deg") or 0.0)
        if new_view_mode is not None:
            input_rot["view_mode"] = "2d" if new_view_mode == "2d" else "3d"
        input_rot["rad"] = (
            math.radians(input_rot["box_rot_deg"]) if input_rot["view_mode"] == "3d" else 0.0
        )

    def create_match(
        selected_arena: str,
        selected_mode: str,
        selected_powerups: bool = False,
    ) -> tuple[Any, dict[str, Any], dict[str, Any], str, int, bool, bool]:
        mode_key, n_active, is_dummies = _resolve_bot_mode(selected_mode)
        classes, needs_v2 = _model_factory(restart_req["bot_model"], bot_classes)
        saved["done"] = False
        saved["meta"] = {
            "arena": selected_arena,
            "bot_mode": selected_mode,
            "bot_model": restart_req["bot_model"] if not is_dummies and n_active > 1 else "-",
            "powerups": bool(selected_powerups),
        }
        seed = random.randint(1, 2**31 - 1)
        env = env_cls(
            arena_id=selected_arena,
            record_replay=True,
            active_players=n_active,
            powerups_enabled=selected_powerups,
            **({"obs_version": 2} if needs_v2 else {}),
        )
        obs, _infos = env.reset(seed=seed)
        resolved_powerups = bool(getattr(env, "powerups_enabled", selected_powerups))
        bots: dict[str, Any] = {}
        if not is_dummies:
            for idx in range(1, n_active):
                agent_name = f"player_{idx}"
                cls = classes[(idx - 1) % len(classes)]
                bot = cls()
                if hasattr(bot, "reset"):
                    bot.reset()
                bots[agent_name] = bot
        return env, obs, bots, mode_key, n_active, is_dummies, resolved_powerups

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
        nonlocal closed, latest_action, latest_seq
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
                elif mtype == "restart":
                    req_arena = data.get("arena_id") or data.get("arena")
                    if isinstance(req_arena, str) and req_arena:
                        restart_req["arena"] = req_arena
                    req_model = data.get("bot_model")
                    if isinstance(req_model, str) and req_model in BOT_MODELS:
                        restart_req["bot_model"] = req_model
                    req_mode = data.get("bot_mode")
                    if isinstance(req_mode, str) and req_mode:
                        restart_req["bot_mode"] = req_mode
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
                    req_view = data.get("view_mode")
                    if isinstance(req_view, str) and req_view.strip().lower() in ("2d", "3d"):
                        _update_input_rot(new_view_mode=req_view.strip().lower())
                    restart_req["pending"] = True
                elif mtype == "set_settings":
                    req_view = data.get("view_mode")
                    if isinstance(req_view, str) and req_view.strip().lower() in ("2d", "3d"):
                        _update_input_rot(new_view_mode=req_view.strip().lower())
                        if pad is not None:
                            _push_pad(pad.state())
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
            if st.restart and not pad_prev["restart"]:
                restart_req["pending"] = True
            pad_prev.update(dash=st.dash, slash=st.slash, restart=st.restart)
            _push_pad(st)
        loop.call_soon_threadsafe(apply)

    recv_task = asyncio.create_task(recv_loop())

    if pad is not None:
        pad.add_listener(_on_pad)

    try:
        env, obs, bots, bot_mode, active_players, passive_dummies, powerups_enabled = create_match(
            arena_id,
            bot_mode,
            powerups_enabled,
        )
        arena_dict = env.get_arena_dict()
        _update_input_rot(arena_obj=arena_dict)
        if pad is not None:
            _push_pad(pad.state())
        snapshot = env.get_snapshot()
        await send_ws_json(
            writer,
            {
                "type": "init",
                "arena": arena_dict,
                "frame": snapshot,
                "bot_mode": bot_mode,
                "active_players": active_players,
                "powerups_enabled": powerups_enabled,
                "bot_models": list(BOT_MODELS),
                "bot_model": restart_req["bot_model"],
            },
        )
        match_done = False

        tick_interval = 1.0 / 60.0
        next_tick_time = time.perf_counter()

        while not closed:
            if restart_req["pending"]:
                restart_req["pending"] = False
                settings_req["pending"] = False
                arena_id = restart_req["arena"]
                req_mode = restart_req["bot_mode"]
                req_powerups = bool(restart_req["powerups_enabled"])
                _save(env, None, "restarted")
                env, obs, bots, bot_mode, active_players, passive_dummies, powerups_enabled = create_match(
                    arena_id,
                    req_mode,
                    req_powerups,
                )
                arena_dict = env.get_arena_dict()
                _update_input_rot(arena_obj=arena_dict)
                latest_action = [0.0, 0.0, 0.0, 0.0, 0.0]
                sticky_press[0] = 0.0
                sticky_press[1] = 0.0
                if pad is not None:
                    _push_pad(pad.state())
                snapshot = env.get_snapshot()
                match_done = False
                await send_ws_json(
                    writer,
                    {
                        "type": "init",
                        "arena": arena_dict,
                        "frame": snapshot,
                        "bot_mode": bot_mode,
                        "active_players": active_players,
                        "powerups_enabled": powerups_enabled,
                        "bot_models": list(BOT_MODELS),
                        "bot_model": restart_req["bot_model"],
                    },
                )
                next_tick_time = time.perf_counter()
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

            if not match_done:
                actions: dict[str, Any] = {}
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
                active_agents = list(env.agents)
                for agent_name in active_agents:
                    if agent_name == "player_0":
                        actions[agent_name] = np.array(p0_action, dtype=np.float32)
                    elif passive_dummies:
                        actions[agent_name] = np.zeros(5, dtype=np.float32)
                    else:
                        bot = bots.get(agent_name)
                        agent_obs = obs.get(agent_name)
                        if bot is not None and agent_obs is not None:
                            act = np.asarray(bot.act(agent_obs), dtype=np.float32).reshape(5)
                            actions[agent_name] = np.clip(
                                act,
                                np.array([-1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                                np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                            )
                        else:
                            actions[agent_name] = np.zeros(5, dtype=np.float32)

                obs, _rewards, terms, truncs, _infos = env.step(actions)
                snapshot = env.get_snapshot()
                done = (
                    len(env.agents) == 0
                    or (bool(terms) and all(terms.values()))
                    or (bool(truncs) and all(truncs.values()))
                )
                winner_id = _compute_winner(snapshot, active_players) if done else None
                if done:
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

            next_tick_time += tick_interval
            sleep_for = next_tick_time - time.perf_counter()
            if sleep_for > 0:
                await precise_sleep(sleep_for)
            else:
                next_tick_time = time.perf_counter()
                await asyncio.sleep(0)
    except (ConnectionResetError, BrokenPipeError):
        pass
    except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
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
    try:
        request_line = await asyncio.wait_for(reader.readline(), timeout=10.0)
        if not request_line:
            return
        parts = request_line.decode("iso-8859-1").strip().split(" ")
        if len(parts) < 2:
            return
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
            import botmatch_server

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
    except (TimeoutError, ConnectionResetError, BrokenPipeError):
        pass
    finally:
        with contextlib.suppress(OSError, RuntimeError):
            writer.close()
            await writer.wait_closed()


async def run_server(host: str, port: int) -> None:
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
    try:
        asyncio.run(run_server(args.host, args.port))
    except KeyboardInterrupt:
        print("\n[playtest_server] Shutting down.")


if __name__ == "__main__":
    main()
