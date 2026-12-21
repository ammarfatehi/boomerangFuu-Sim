"""One-command real-game match: boots Boomerang Fu if needed, waits for the bridge, runs a duel.

    python scripts/real_match.py r5 v1                       # best of 3 on square
    python scripts/real_match.py r5 chaser --map temple --wins 3
    python scripts/real_match.py r5 v1 --sim                # same match in the sim

Bots: an id or name from the bot registry (~/.bfu/bots.json), a built-in (chaser, spammer, random),
or a raw spec (`path/to/file.py:ClassName`).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAME_EXE = Path(os.environ.get("BFU_GAME_EXE", r"D:\SteamLibrary\steamapps\common\Boomerang Fu\Boomerang Fu.exe"))

def entrant(name: str, used: set[str]) -> dict:
    """A bot by registry id/name (~/.bfu/bots.json), built-in name, or raw spec."""
    from tournament.submissions import BUILTINS, registry_entry

    reg = registry_entry(name)
    builtin = {n.lower(): (n, s) for n, s in BUILTINS}.get(name.lower())
    if reg:
        disp, spec = reg["name"], f"reg:{reg['id']}"
    elif builtin:
        disp, spec = builtin
    else:
        disp, spec = name.rsplit(":", 1)[-1], name
    while disp in used:
        disp += "'"
    used.add(disp)
    e = {"name": disp, "owner": "local", "spec": spec}
    if reg and reg.get("path"):
        e["path"] = str(reg["path"])
    return e


def ping(host: str, port: int, timeout: float = 1.0) -> dict | None:
    try:
        with socket.create_connection((host, port), timeout=timeout) as s:
            s.sendall(b'{"cmd":"ping"}\n')
            f = s.makefile("r")
            s.settimeout(timeout)
            while True:
                line = f.readline()
                if not line:
                    return None
                m = json.loads(line)
                if m.get("type") == "pong":
                    return m
    except (OSError, ValueError):
        return None


def focus_game() -> None:
    """Bring the game window to the front with keyboard focus.

    Windows refuses SetForegroundWindow / AppActivate from a background process (the botmatch
    server), so the window could come up without focus and the keyboard player couldn't join or
    move. A synthetic Alt tap lifts that lock; AttachThreadInput covers the rest."""
    if sys.platform != "win32":
        return
    import ctypes
    u32 = ctypes.windll.user32
    k32 = ctypes.windll.kernel32
    h = u32.FindWindowW(None, "Boomerang Fu")
    if not h:
        return
    if u32.IsIconic(h):
        u32.ShowWindow(h, 9)  # SW_RESTORE
    for _ in range(5):
        if u32.GetForegroundWindow() == h:
            return
        fg = u32.GetForegroundWindow()
        fg_tid = u32.GetWindowThreadProcessId(fg, None) if fg else 0
        me = k32.GetCurrentThreadId()
        attached = bool(fg_tid and fg_tid != me and u32.AttachThreadInput(me, fg_tid, True))
        u32.keybd_event(0x12, 0, 0, 0)  # Alt down
        u32.keybd_event(0x12, 0, 2, 0)  # Alt up
        u32.BringWindowToTop(h)
        u32.SetForegroundWindow(h)
        u32.SetFocus(h)
        if attached:
            u32.AttachThreadInput(me, fg_tid, False)
        time.sleep(0.15)


def ensure_game(host: str, port: int, boot_timeout: float = 120.0) -> None:
    """Make sure the game is up with the bridge (boots it through Steam if not). Raises RuntimeError on timeout."""
    if ping(host, port):
        focus_game()
        return
    t0 = time.time()
    print(f"[real_match] starting {GAME_EXE.name} ...", flush=True)
    # Through Steam: launching the exe directly sometimes exits right after the mods load
    # (Steam relaunch check); steam://rungameid is reliable.
    subprocess.run(["powershell", "-NoProfile", "-Command", "Start-Process 'steam://rungameid/965680'"], check=True)
    while time.time() - t0 < boot_timeout:
        p = ping(host, port)
        if p and p.get("game_state") == "Menu":
            print(f"[real_match] game ready in {time.time() - t0:.1f} s", flush=True)
            focus_game()
            return
        time.sleep(0.5)
    raise RuntimeError(f"game bridge not up after {boot_timeout:.0f} s (is the BfuBridge mod installed?)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bots", nargs=2, help="two bots (alias, bot:<builtin>, or file.py:Class)")
    ap.add_argument("--map", default="square", help="arena (or comma list), default square")
    ap.add_argument("--wins", type=int, default=2, help="rounds to win the match (2 = best of 3)")
    ap.add_argument("--games", type=int, default=1, help="matches to play")
    ap.add_argument("--sudden-death", type=float, default=45.0)
    ap.add_argument("--sim", action="store_true", help="run in the sim instead of the real game")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=17777)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    used: set[str] = set()
    cfg = {
        "name": "real_match", "seed": int(time.time()) % 100000,
        "entrants": [entrant(b, used) for b in a.bots],
        "arenas": [m.strip() for m in a.map.split(",") if m.strip()],
        "game": {"powerups": False, "homing": True, "max_ticks": 5400},
        "duel": {"rounds_to_win": a.wins, "games_per_pair": a.games},
        "ffa": {"rounds_per_match": 5, "score_goal": 5}, "bracket": {"rounds_to_win": a.wins},
        "live": {"host": a.host, "port": a.port, "victory": "kills", "sudden_death": a.sudden_death, "round_cap": 100},
    }
    backend = "sim" if a.sim else "live"
    if not a.sim:
        try:
            ensure_game(a.host, a.port)
        except RuntimeError as exc:
            sys.exit(f"[real_match] {exc}")
    out = a.out or str(ROOT / "replays" / "tournaments" / f"real_match_{backend}_{time.strftime('%Y%m%d_%H%M%S')}")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(cfg, f)
    sys.path.insert(0, str(ROOT))
    from tournament.__main__ import main as tmain
    return tmain(["--config", f.name, "--mode", "duel", "--backend", backend, "--out", out])


if __name__ == "__main__":
    sys.exit(main())
