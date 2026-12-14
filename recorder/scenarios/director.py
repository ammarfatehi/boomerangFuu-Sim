"""Scripted real-game capture director (runs on the game PC, in the interactive session).

Drives players through the BfuBridge TCP server (127.0.0.1:17777): start_match, take_control and
per-tick `action` injection. It reads the live state stream (`subscribe`; same JSON as the
recordings) to steer, records the screen with ffmpeg gdigrab at 60 fps, and logs every scripted
event with its game tick and its time in the video, so clips can be cut afterwards.

usage: python director.py <scenario> <out_dir>
  scenario 'showcase': dash, armed slash, a 1 s aim + throw, the throw_charge set (tap/0.3/0.6/1.0 s
                        x 4 directions, standing still), parry clash -> stun, disc kill (sliced),
                        victory, next-round spawn, then walking into water.
  scenario 'powerups': 4 hard bots with powerups on, unscripted, for books/shields/explosions.
"""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
import threading
import time

HOST, PORT = "127.0.0.1", 17777
FFMPEG = r"C:\ffmpeg\bin\ffmpeg.exe"
REGION = dict(x=201, y=131, w=1600, h=900)  # game window client area (1600x900 windowed)
if os.environ.get("BFU_REGION"):  # "x,y,w,h", e.g. 0,0,2560,1440 when the game runs fullscreen
    REGION = dict(zip(("x", "y", "w", "h"), map(int, os.environ["BFU_REGION"].split(","))))


class Bridge:
    def __init__(self) -> None:
        self.sock = socket.create_connection((HOST, PORT))
        self.f = self.sock.makefile("r", encoding="utf-8", newline="\n")
        self.state: dict | None = None
        self.replies: list[dict] = []
        self.lock = threading.Lock()
        self.tick_log: list[tuple[float, int, int]] = []  # (wall time, round, tick)
        self.last_state_time = time.time()
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self) -> None:
        for line in self.f:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if "players" in m:
                with self.lock:
                    self.state = m
                    self.last_state_time = time.time()
                    if m["tick"] % 30 == 0:
                        self.tick_log.append((time.time(), m.get("round", 0), m["tick"]))
            else:
                with self.lock:
                    self.replies.append(m)

    def send(self, obj: dict) -> None:
        self.sock.sendall((json.dumps(obj) + "\n").encode())

    def tick(self) -> int:
        s = self.state
        return s["tick"] if s else -1

    def player(self, slot: int) -> dict | None:
        s = self.state
        if not s:
            return None
        return next((p for p in s["players"] if p["slot"] == slot), None)

    def act(self, slot: int, move=(0.0, 0.0), dash=False, attack=False, throw_held=False) -> None:
        self.send({"cmd": "action", "slot": slot, "tick": max(0, self.tick() + 1), "delay_ticks": 0,
                   "move": [float(move[0]), float(move[1])], "dash": dash, "attack": attack,
                   "throw_held": throw_held})

    def wait_ticks(self, n: int) -> None:
        start = self.tick()
        t0 = time.time()
        while self.tick() < start + n and time.time() - t0 < n / 60 + 3:
            time.sleep(0.004)


def unit(dx: float, dy: float) -> tuple[float, float]:
    d = math.hypot(dx, dy)
    return (dx / d, dy / d) if d > 1e-6 else (0.0, 0.0)


class Director:
    def __init__(self, out_dir: str) -> None:
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.b = Bridge()
        self.events: list[dict] = []
        self.t0 = 0.0
        self.ff: subprocess.Popen | None = None
        threading.Thread(target=self._auto_continue, daemon=True).start()

    def _auto_continue(self) -> None:
        """Real (non-showcase) matches stop on the RoundEnd menu. Once the per-tick stream has been
        quiet for 4 s (victory pose done, menu up) press Continue until the next round starts."""
        while True:
            time.sleep(1.0)
            last = getattr(self.b, "last_state_time", None)
            if last and time.time() - last > 4.0:
                self.b.send({"cmd": "continue_round"})

    def log(self, name: str, **kw) -> None:
        s = self.b.state or {}
        ev = {"event": name, "video_s": round(time.time() - self.t0, 3), "round": s.get("round"),
              "tick": s.get("tick"), **kw}
        self.events.append(ev)
        print(json.dumps(ev), flush=True)

    def start_video(self, name: str, seconds: int) -> None:
        path = os.path.join(self.out, name + ".mp4")
        r = REGION
        args = [FFMPEG, "-y", "-loglevel", "error", "-f", "gdigrab", "-framerate", "60",
                "-offset_x", str(r["x"]), "-offset_y", str(r["y"]), "-video_size", f"{r['w']}x{r['h']}",
                "-i", "desktop", "-t", str(seconds), "-vf", "scale=1600:900", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-pix_fmt", "yuv420p", path]
        self.ff = subprocess.Popen(args, stdin=subprocess.DEVNULL)
        time.sleep(0.35)  # gdigrab start-up; video t=0 is roughly here
        self.t0 = time.time()

    def stop_video(self) -> None:
        if self.ff:
            self.ff.wait()

    def wait_playing(self, round_no: int | None = None, timeout: float = 30) -> None:
        t = time.time()
        while time.time() - t < timeout:
            s = self.b.state
            if s and s.get("game_state") == "Playing" and s["tick"] > 5 and (round_no is None or s.get("round") == round_no):
                return
            time.sleep(0.05)

    # --- helpers -------------------------------------------------------------------------
    def pos(self, slot: int) -> tuple[float, float]:
        p = self.b.player(slot)
        return tuple(p["pos"]) if p else (0.0, 0.0)

    def steer_to(self, slot: int, target, tol=0.6, timeout=6.0) -> None:
        t = time.time()
        while time.time() - t < timeout:
            x, y = self.pos(slot)
            if math.hypot(target[0] - x, target[1] - y) < tol:
                break
            self.b.act(slot, unit(target[0] - x, target[1] - y))
            self.b.wait_ticks(1)
        self.b.act(slot, (0, 0))

    def wait_disc_back(self, slot: int, timeout=6.0) -> None:
        t = time.time()
        while time.time() - t < timeout:
            p = self.b.player(slot)
            if p and p["boomerangs_held"] >= 1:
                return
            self.b.act(slot, (0, 0))
            self.b.wait_ticks(3)

    def throw(self, slot: int, direction, hold_ticks: int, label: str) -> None:
        d = unit(*direction)
        self.b.act(slot, d, throw_held=True)  # aim (stick sets the aim direction)
        self.log(label + "_aim_start", slot=slot, hold_s=round(hold_ticks / 60, 3), dir=d)
        self.b.wait_ticks(max(1, hold_ticks))
        self.b.act(slot, d, throw_held=False)  # release -> throw
        self.log(label + "_release", slot=slot)
        self.b.wait_ticks(2)
        self.b.act(slot, (0, 0))

    def walk_into_west_pool(self, slot: int) -> None:
        """LevelRooms: north rooms exit through the west doorway (x -22.5); south/centre go via the
        centre. Routes checked in the sim, whose walls match the game."""
        x, y = self.pos(slot)
        route = [(-22.5, 11.5), (-22.5, 0.0), (-17.0, 0.0)] if y > 8 else [(0.0, -6.0), (-8.8, 0.0), (-17.0, 0.0)]
        for i, wp in enumerate(route):
            if i == len(route) - 1:
                self.log("walk_into_water", slot=slot)
            self.steer_to(slot, wp, timeout=6)
            p = self.b.player(slot)
            if p and p["state"] != "Alive":
                break

    # --- scenarios -----------------------------------------------------------------------
    def showcase(self) -> None:
        b = self.b
        b.send({"cmd": "subscribe"})
        b.send({"cmd": "start_match", "bots": 2, "difficulty": "easy", "map": "LevelRooms",
                "powerups": False, "homing": False, "record": True, "showcase": False})
        self.start_video("real_showcase", 230)
        self.wait_playing()
        b.send({"cmd": "take_control", "slots": [0, 1], "delay_ticks": 0})
        self.log("round1_playing")
        b.wait_ticks(30)
        # park player 1 in the north-east corner, out of the cardinal throw lines
        self.steer_to(1, (16.0, 11.0), timeout=5)
        center = (0.0, -6.0)
        self.steer_to(0, center, timeout=5)

        # 1 dash (with landing)
        b.act(0, (1, 0)); b.wait_ticks(20)
        b.act(0, (1, 0), dash=True); self.log("dash", slot=0, dir=[1, 0]); b.wait_ticks(4)
        b.act(0, (0, 0)); b.wait_ticks(60)
        # 2 armed slash
        b.act(0, (-1, 0)); b.wait_ticks(3)
        b.act(0, (-1, 0), attack=True); self.log("slash_armed", slot=0, dir=[-1, 0]); b.wait_ticks(4)
        b.act(0, (0, 0)); b.wait_ticks(60)
        # 3 aim held ~1 s then throw
        self.steer_to(0, center, timeout=4)
        self.throw(0, (0, -1), 60, "aim_1s")
        self.wait_disc_back(0)
        b.wait_ticks(30)

        # throw_charge set: standing still, tap / 0.3 / 0.6 / 1.0 s x 4 directions
        for hold in (1, 18, 36, 60):
            for d in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                self.steer_to(0, center, tol=0.4, timeout=4)
                b.act(0, (0, 0)); b.wait_ticks(20)  # settle to standing still
                self.throw(0, d, hold, f"throw_charge_h{hold}_d{d[0]}{d[1]}")
                self.wait_disc_back(0)
                b.wait_ticks(20)

        # 4 parry clash -> pushback stun: meet player 1 and slash at the same time
        self.steer_to(1, (6.0, -6.0), timeout=6)
        self.steer_to(0, (3.6, -6.0), timeout=6)
        b.act(0, (1, 0)); b.act(1, (-1, 0)); b.wait_ticks(3)
        b.act(0, (1, 0), attack=True); b.act(1, (-1, 0), attack=True)
        self.log("clash_stun", slots=[0, 1])
        b.wait_ticks(4); b.act(0, (0, 0)); b.act(1, (0, 0)); b.wait_ticks(90)

        # 12 + 5: player 1 throws its disc at the far wall, then player 0 kills it with a thrown disc
        self.steer_to(1, (8.0, -6.0), timeout=4)
        self.steer_to(0, (0.0, -6.0), timeout=4)
        self.throw(1, (1, 0), 30, "p1_throw_away")
        b.wait_ticks(10)
        x0, y0 = self.pos(0); x1, y1 = self.pos(1)
        self.throw(0, (x1 - x0, y1 - y0), 24, "disc_kill_throw")
        t = time.time()
        while time.time() - t < 3:
            p1 = b.player(1)
            if p1 and p1["state"] != "Alive":
                self.log("disc_kill_death", victim=1, state=p1["state"])
                break
            b.wait_ticks(1)
        self.log("round_end_victory_pose_expected")
        # 8 next round spawn
        self.wait_playing(round_no=(b.state or {}).get("round", 1) + 1, timeout=20)
        self.log("round2_spawn")
        b.send({"cmd": "take_control", "slots": [0, 1], "delay_ticks": 0})
        b.wait_ticks(60)
        # 7 fall into water
        self.walk_into_west_pool(0)
        b.wait_ticks(120)
        self.log("round2_end_victory_pose_expected")
        self.wait_playing(round_no=(b.state or {}).get("round", 2) + 1, timeout=20)
        self.log("round3_spawn")
        b.wait_ticks(120)
        b.send({"cmd": "release_control"})
        b.send({"cmd": "stop_match"})
        self.stop_video()

    def fall(self) -> None:
        b = self.b
        b.send({"cmd": "subscribe"})
        b.send({"cmd": "start_match", "bots": 2, "difficulty": "easy", "map": "LevelRooms",
                "powerups": False, "homing": False, "record": True, "showcase": False})
        self.start_video("real_fall_spawn_victory", 45)
        self.wait_playing()
        self.log("round1_spawn")
        b.send({"cmd": "take_control", "slots": [0, 1], "delay_ticks": 0})
        b.wait_ticks(60)
        self.walk_into_west_pool(0)
        b.wait_ticks(60)
        self.log("round_end_victory_pose_expected", winner_slot=1)
        self.wait_playing(round_no=2, timeout=20)
        self.log("round2_spawn")
        b.wait_ticks(90)
        b.send({"cmd": "release_control"})
        b.send({"cmd": "stop_match"})
        self.stop_video()

    def powerups(self) -> None:
        b = self.b
        b.send({"cmd": "subscribe"})
        b.send({"cmd": "start_match", "bots": 4, "difficulty": "hard", "map": "LevelRooms",
                "powerups": True, "homing": True, "record": True, "showcase": False})
        self.start_video("real_powerups", 150)
        self.wait_playing()
        self.log("powerups_match_playing")
        time.sleep(146)
        b.send({"cmd": "stop_match"})
        self.stop_video()

    def landing(self) -> None:
        """Close-up reference for a disc landing: player 1 throws into open floor, player 0 kills it
        with a lunge right after, so the disc goes Free and slides to Dropped untouched. A third
        player keeps the round going. Logs the Dropped tick and its video time."""
        b = self.b
        b.send({"cmd": "subscribe"})
        b.send({"cmd": "start_match", "bots": 3, "difficulty": "easy", "map": "LevelEnclosed",
                "powerups": False, "homing": False, "record": True, "showcase": False})
        self.start_video("real_disc_landing_raw", 75)
        self.wait_playing()
        b.send({"cmd": "take_control", "slots": [0, 1, 2], "delay_ticks": 0})
        b.wait_ticks(80)
        for trial in range(4):
            self.steer_to(2, (-14.0, -14.0), timeout=4)
            self.steer_to(1, (0.0, 0.0), timeout=5)
            self.steer_to(0, (-2.2, 0.0), timeout=5)
            p1 = b.player(1)
            if not p1 or p1["state"] != "Alive" or p1["boomerangs_held"] < 1:
                self.log("landing_skip", p1=bool(p1))
                b.wait_ticks(60)
                continue
            known = {d["id"] for d in (b.state or {}).get("discs", [])}
            self.throw(1, (0, 1), 12, f"landing_throw_{trial}")
            b.wait_ticks(4)
            x0, y0 = self.pos(0); x1, y1 = self.pos(1)
            d = unit(x1 - x0, y1 - y0)
            b.act(0, d); b.wait_ticks(2)
            b.act(0, d, attack=True); self.log("landing_kill_lunge", slot=0, dist=round(math.hypot(x1 - x0, y1 - y0), 2)); b.wait_ticks(3)
            b.act(0, (0, 0))
            t = time.time(); dropped = False
            while time.time() - t < 6:
                s = b.state or {}
                p1 = b.player(1)
                disc = next((x for x in s.get("discs", []) if x["id"] not in known), None)
                if disc and disc["movement"] == "Dropped":
                    self.log("disc_dropped", pos=disc["pos"], p1_state=p1["state"] if p1 else None)
                    dropped = True
                    break
                b.wait_ticks(1)
            if dropped:
                b.wait_ticks(120)
                break
            self.wait_disc_back(1)
        b.send({"cmd": "release_control"})
        b.send({"cmd": "stop_match"})
        self.stop_video()

    def _two_alive(self, timeout=20.0) -> bool:
        t = time.time()
        while time.time() - t < timeout:
            s = self.b.state or {}
            a, c = self.b.player(0), self.b.player(1)
            if s.get("game_state") == "Playing" and a and c and a["state"] == "Alive" and c["state"] == "Alive" \
                    and a["boomerangs_held"] >= 1 and c["boomerangs_held"] >= 1:
                return True
            time.sleep(0.05)
        return False

    def _face(self, slot: int, d, ticks=4) -> None:
        self.b.act(slot, unit(*d)); self.b.wait_ticks(ticks); self.b.act(slot, (0, 0)); self.b.wait_ticks(2)

    def _retake(self) -> None:
        r = (self.b.state or {}).get("round")
        if r != getattr(self, "_ctl_round", None):
            self._ctl_round = r
            self.b.send({"cmd": "take_control", "slots": [0, 1], "delay_ticks": 0})
            self.b.wait_ticks(30)

    def _bring1(self) -> None:
        """Slot 1 spawns SE (13,-13) and gets stuck on a prop walking straight to the centre:
        go north along x=13 first, then west."""
        x, y = self.pos(1)
        if x > 6 and y < -4:
            self.steer_to(1, (13.0, -13.0) if x < 12 else (x, y), timeout=3)
            self.steer_to(1, (12.5, 0.0), timeout=5)
            self.steer_to(1, (3.0, 0.0), timeout=5)

    def real2(self) -> None:
        """Close-up reference set (2 players so the camera stays tight), no powerups.
        Enclosed: 4 dashes, 2 armed slashes, 3+ slash clashes, 4+ disc kills (front/side/behind).
        Rooms: 2 water falls. Every event is logged with tick and video time."""
        b = self.b
        b.send({"cmd": "subscribe"})
        b.send({"cmd": "start_match", "bots": 2, "difficulty": "easy", "map": "LevelEnclosed",
                "powerups": False, "homing": False, "record": True, "showcase": False})
        self.start_video("real2_enclosed_raw", 300)
        self.wait_playing()
        self._retake()
        # dashes: slot 0 dashes in 4 directions next to slot 1
        self._two_alive()
        self._bring1()
        self.steer_to(1, (3.0, 0.0)); self.steer_to(0, (-3.0, 0.0))
        for i, d in enumerate([(1, 0), (0, 1), (-1, 0), (0, -1)]):
            self.steer_to(0, (-3.0, 0.0) if d != (-1, 0) else (0.0, 0.0), timeout=3)
            self._face(0, d, 3)
            b.act(0, unit(*d), dash=True); self.log(f"dash_{i}", slot=0, dir=d, pos=self.pos(0)); b.wait_ticks(2)
            b.act(0, (0, 0)); b.wait_ticks(50)
        # armed slashes into the air
        for i, d in enumerate([(1, 0), (0, 1)]):
            self.steer_to(0, (-3.0, 0.0), timeout=3); self._face(0, d, 3)
            b.act(0, unit(*d), attack=True); self.log(f"slash_{i}", slot=0, dir=d, pos=self.pos(0)); b.wait_ticks(3)
            b.act(0, (0, 0)); b.wait_ticks(60)
        # clashes: both slash at each other from ~3 wu, same tick
        n = 0
        for i in range(6):
            if not self._two_alive(25): continue
            self._retake(); self._bring1()
            self.steer_to(0, (-1.6, 0.0), timeout=4); self.steer_to(1, (1.6, 0.0), timeout=4)
            x0, y0 = self.pos(0); x1, y1 = self.pos(1); d = unit(x1 - x0, y1 - y0)
            self._face(0, d, 2); self._face(1, (-d[0], -d[1]), 2)
            b.act(0, d, attack=True); b.act(1, (-d[0], -d[1]), attack=True)
            self.log(f"clash_try_{i}", dist=round(math.hypot(x1 - x0, y1 - y0), 2), p0=(x0, y0), p1=(x1, y1))
            b.wait_ticks(3); b.act(0, (0, 0)); b.act(1, (0, 0)); b.wait_ticks(90)
            a, c = b.player(0), b.player(1)
            ok = bool(a and c and a["state"] == "Alive" and c["state"] == "Alive")
            self.log(f"clash_result_{i}", both_alive=ok)
            n += ok
            if n >= 3: break
        # disc kills: slot 1 faces fixed dir, slot 0 throws from front / side / behind / side
        for i, rel in enumerate([(0, 1), (1, 0), (0, -1), (-1, 0), (0.7, -0.7)]):
            if not self._two_alive(30): continue
            self._retake(); self._bring1()
            self.steer_to(1, (0.0, 0.0), timeout=5); self._face(1, (0, 1), 4)
            src = (6.0 * rel[0], 6.0 * rel[1])
            self.steer_to(0, src, timeout=5); self._face(1, (0, 1), 2)
            x0, y0 = self.pos(0); x1, y1 = self.pos(1)
            self.throw(0, (x1 - x0, y1 - y0), 18, f"disc_kill_{i}")
            t = time.time()
            while time.time() - t < 3:
                c = b.player(1)
                if c and c["state"] != "Alive":
                    self.log(f"disc_kill_{i}_dead", side=["front", "right", "behind", "left", "behind-right"][i], victim_facing=(0, 1))
                    break
                b.wait_ticks(1)
            b.wait_ticks(240)  # corpse until round end
        b.send({"cmd": "release_control"}); b.send({"cmd": "stop_match"})
        self.stop_video()
        time.sleep(3)
        # water falls on Rooms
        b.send({"cmd": "start_match", "bots": 2, "difficulty": "easy", "map": "LevelRooms",
                "powerups": False, "homing": False, "record": True, "showcase": False})
        self.start_video("real2_rooms_raw", 90)
        self.wait_playing()
        for i in range(2):
            self._two_alive(30); self._retake()
            self.steer_to(1, (-10.0, 0.0), timeout=6)
            self.walk_into_west_pool(0); self.log(f"fall_{i}_done")
            b.wait_ticks(180)
        b.send({"cmd": "release_control"}); b.send({"cmd": "stop_match"})
        self.stop_video()

    def real2b(self) -> None:
        """Fill-ins for real2: disc kills from the left and behind-right (retried until each lands),
        then two water falls on Rooms. Same setup as real2 (2 players, no powerups)."""
        b = self.b
        b.send({"cmd": "subscribe"})
        b.send({"cmd": "start_match", "bots": 2, "difficulty": "easy", "map": "LevelEnclosed",
                "powerups": False, "homing": False, "record": True, "showcase": False})
        self.start_video("real2b_enclosed_raw", 240)
        self.wait_playing()
        self._retake()
        for side, rel in (("left", (-1.0, 0.0)), ("behind-right", (0.7, -0.7))):
            for attempt in range(4):
                if not self._two_alive(30):
                    continue
                self._retake(); self._bring1()
                self.steer_to(1, (0.0, 0.0), timeout=5); self._face(1, (0, 1), 4)
                self.steer_to(0, (5.0 * rel[0], 5.0 * rel[1]), timeout=5); self._face(1, (0, 1), 2)
                x0, y0 = self.pos(0); x1, y1 = self.pos(1)
                label = f"disc_kill_{side}_{attempt}"
                self.throw(0, (x1 - x0, y1 - y0), 18, label)
                dead = False
                t = time.time()
                while time.time() - t < 3:
                    c = b.player(1)
                    if c and c["state"] != "Alive":
                        self.log(label + "_dead", side=side, victim_facing=(0, 1)); dead = True
                        break
                    b.wait_ticks(1)
                b.wait_ticks(240)
                if dead:
                    break
        b.send({"cmd": "release_control"}); b.send({"cmd": "stop_match"})
        self.stop_video()
        time.sleep(3)
        b.send({"cmd": "start_match", "bots": 2, "difficulty": "easy", "map": "LevelRooms",
                "powerups": False, "homing": False, "record": True, "showcase": False})
        self.start_video("real2b_rooms_raw", 150)
        self.wait_playing()
        falls = 0
        for i in range(5):
            if falls >= 2 or not self._two_alive(30):
                continue
            self._retake()
            self.steer_to(1, (10.0, -8.0), timeout=6)
            self.walk_into_west_pool(0)
            for _ in range(60):
                p = b.player(0)
                if p and p["state"] != "Alive":
                    falls += 1; self.log(f"fall_{falls - 1}_done", state=p["state"]); break
                b.wait_ticks(1)
            b.wait_ticks(200)
        b.send({"cmd": "release_control"}); b.send({"cmd": "stop_match"})
        self.stop_video()

    def finish(self) -> None:
        with open(os.path.join(self.out, "director_log.json"), "w") as f:
            json.dump({"t0": self.t0, "events": self.events,
                       "tick_log": [(round(t - self.t0, 3), r, k) for t, r, k in self.b.tick_log]}, f, indent=1)


if __name__ == "__main__":
    d = Director(sys.argv[2])
    try:
        getattr(d, sys.argv[1])()
    finally:
        d.finish()
