#!/usr/bin/env python3
"""Record parity traces from the real game across maps: rounds played by the game's own bots, and rounds
played by a busy scripted policy through the bridge (clean inputs, no AI rotation snaps).

Each round writes round_*.jsonl and round_*.fs.jsonl.gz (every field, see recorder/mod/FullState.cs).

usage: python recorder/sdk/record_all.py [--maps LevelMoving,...] [--ai-rounds 2] [--drive-rounds 2]
                                         [--slots 4] [--max-ticks 2400] [--powerups]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import threading
import time

from bfu_ctl import BridgeClient


class Policy:
    """Keeps a slot busy: chases, wanders, dashes, slashes, charges throws, recalls."""

    def __init__(self, slot: int, rng: random.Random) -> None:
        self.slot, self.rng = slot, rng
        self.goal, self.until, self.hold = None, 0, 0

    def act(self, st: dict, pois: list[tuple[float, float]]) -> dict:
        me = next((p for p in st["players"] if p["slot"] == self.slot), None)
        t, r = st["tick"], self.rng
        if me is None or me["state"] == "Dead":
            return {}
        x, y = me["pos"]
        if t >= self.until or self.goal is None:
            foes = [p["pos"] for p in st["players"] if p["slot"] != self.slot and p["state"] == "Alive"]
            k = r.random()
            if k < 0.45 and foes:
                self.goal = min(foes, key=lambda q: math.dist(q, (x, y)))
            elif k < 0.8 and pois:
                self.goal = r.choice(pois)
            else:
                self.goal = (x + r.uniform(-15, 15), y + r.uniform(-15, 15))
            self.until = t + r.randint(15, 90)
        dx, dy = self.goal[0] - x, self.goal[1] - y
        d = math.hypot(dx, dy)
        a = math.atan2(dy, dx) + r.gauss(0, 0.05)
        near = any(math.dist(p["pos"], (x, y)) < 5.5 for p in st["players"] if p["slot"] != self.slot and p["state"] == "Alive")
        if self.hold > 0:
            self.hold -= 1
        elif r.random() < (0.02 if me["has_discs"] else 0.03):
            self.hold = r.choice([1, 2, 5, 8, 15, 30, 60])
        return {"move": [0.0, 0.0] if d < 0.6 else [round(math.cos(a), 4), round(math.sin(a), 4)],
                "dash": r.random() < 0.02, "attack": r.random() < (0.12 if near or d < 3 else 0.01),
                "throw_held": self.hold > 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=17777)
    ap.add_argument("--maps", default="")
    ap.add_argument("--ai-rounds", type=int, default=2)
    ap.add_argument("--drive-rounds", type=int, default=2)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--max-ticks", type=int, default=2400)
    ap.add_argument("--powerups", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    ctl = BridgeClient(a.host, a.port, timeout=30.0)
    sub = BridgeClient(a.host, a.port, timeout=30.0)
    sub.call({"cmd": "subscribe"})
    latest: dict = {}
    drive = {"on": False}
    rng = random.Random(a.seed)
    policies = [Policy(s, random.Random(a.seed * 100 + s)) for s in range(6)]
    pois: dict[str, list] = {}

    def pump() -> None:
        while True:
            try:
                m = sub.recv()
            except (OSError, ValueError):
                m = None
            if m is None:
                return
            if m.get("type") != "tick":
                continue
            latest["tick"] = m
            latest["at"] = time.time()
            if m["tick"] == 0:
                pois[m["scene"]] = [w["pos"] for w in m.get("moving_obstacles") or []]
                for p in policies:
                    p.goal, p.until, p.hold = None, 0, 0
            if drive["on"]:
                for p in policies[: a.slots]:
                    act = p.act(m, pois.get(m["scene"], []) + drive.get("pois", []))
                    if act:
                        sub.send({"cmd": "action", "slot": p.slot, "tick": m["tick"] + 1, "delay_ticks": 0, **act})

    threading.Thread(target=pump, daemon=True).start()
    known = [lv["scene"] for lv in ctl.call({"cmd": "list_levels"})["levels"] if lv["dlc"] == "None" and lv["scene"] != "LevelTutorial"]
    maps = [m for m in (a.maps.split(",") if a.maps else known) if m]

    def ping() -> dict:
        st = ctl.call({"cmd": "ping"})
        if st.get("menu"):
            ctl.call({"cmd": "continue_round"})
        return st

    def until(pred, secs: float):
        t0 = time.time()
        while time.time() - t0 < secs:
            st = ping()
            if pred(st):
                return st
            time.sleep(0.15)
        return None

    def start(scene: str) -> bool:
        ctl.call({"cmd": "start_match", "bots": a.slots, "difficulty": "hard", "map": scene, "powerups": a.powerups,
                  "score_goal": 999, "record": True, "showcase": False, "sudden_death": 30.0})
        return until(lambda s: s["game_state"] == "Playing", 60) is not None

    if not start(maps[0]):
        raise SystemExit("match did not start")
    done = 0
    for scene in maps:
        for k in range(a.ai_rounds + a.drive_rounds):
            driving = k >= a.ai_rounds
            for _ in range(30):
                if until(lambda s: s["game_state"] == "Playing", 20) is None:  # a jump can cut a round change short for good
                    print(f"{scene}: stuck between rounds, new match", flush=True)
                    drive["on"] = False
                    ctl.call({"cmd": "release_control", "slots": []})
                    ctl.call({"cmd": "stop_match"})
                    time.sleep(4)
                    start(scene)
                r = ctl.call({"cmd": "jump_level", "scene": scene})
                if r["jumped"] or r["error"] != "not playing":
                    break
            if not r["jumped"]:
                print(f"{scene}: {r['error']}", flush=True)
                break
            until(lambda s: s["game_state"] != "Playing", 15)
            slots = list(range(a.slots))
            ctl.call({"cmd": "release_control", "slots": []})
            if driving:
                ctl.call({"cmd": "take_control", "slots": slots, "delay_ticks": 0})
            sw = [p["pos"] for p in latest.get("tick", {}).get("switches", []) if "pos" in p]
            drive.update(on=driving, pois=sw)
            if until(lambda s: s["game_state"] == "Playing" and s["scene"] == scene, 40) is None:
                print(f"{scene}: did not load", flush=True)
                break
            ctl.call({"cmd": "lab", "seed": rng.randrange(2**31)})
            st = until(lambda s: s["game_state"] != "Playing" or s["tick"] >= a.max_ticks, a.max_ticks / 60 + 30)
            done += 1
            print(f"{scene} round {k + 1} ({'driven' if driving else 'game bots'}): {st and st['tick']} ticks", flush=True)
            if st and st["game_state"] != "Playing":
                until(lambda s: s["game_state"] == "Playing", 40)
    drive["on"] = False
    ctl.call({"cmd": "release_control", "slots": []})
    ctl.call({"cmd": "stop_match"})
    print(json.dumps({"rounds": done}))


if __name__ == "__main__":
    main()
