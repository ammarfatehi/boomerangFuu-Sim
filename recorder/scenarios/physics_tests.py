"""Scripted real-game physics trials for sim parity (no video).

Runs from any machine that can reach the BfuBridge port, e.g. through an ssh tunnel:
  ssh -f -N -L 17777:127.0.0.1:17777 allen@<pc>
  python recorder/scenarios/physics_tests.py <scenario> <minutes> [map]

All player slots are taken over, so the game AI never acts. Every slot runs a small random
state machine that keeps producing the interactions that matter for parity:
  - throws at set charges (tap / 0.3 / 0.6 / 1.0 s), at opponents or at random wall angles (bounces)
  - walking or strafing while the disc returns (moving catches)
  - slashing at a random tick offset when an enemy disc closes in (parry timing grid)
  - mutual slashes at close range (clash), dashes, and lunges at moving targets
Rounds end through kills; the RoundEnd menu is dismissed automatically. The bridge records each
round to C:\\Users\\Allen\\bfu-data\\recordings on the PC (the same format as recordings/).

scenarios: mixed (all of the above), bounce (throws at walls only, no targeting, no slashes),
           parry (one thrower, one parrier at a swept offset; the others stay parked)
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from director import Bridge, unit  # noqa: E402

CHARGES = (1, 18, 36, 60)


class Slot:
    def __init__(self, i: int) -> None:
        self.i = i
        self.mode = "idle"
        self.until = 0
        self.move = (0.0, 0.0)
        self.aim = (1.0, 0.0)
        self.hold_left = 0
        self.parry_at = -1


class Trials:
    def __init__(self, scenario: str, minutes: float, map_name: str, seed: int) -> None:
        self.b = Bridge()
        self.scenario = scenario
        self.end = time.time() + minutes * 60
        self.map = map_name
        self.rng = random.Random(seed)
        self.slots = [Slot(i) for i in range(4)]
        self.round = None
        self.counts: dict[str, int] = {}

    def count(self, k: str) -> None:
        self.counts[k] = self.counts.get(k, 0) + 1

    # ------------------------------------------------------------------ helpers
    def players(self):
        s = self.b.state
        return {p["slot"]: p for p in s["players"]} if s else {}

    def discs(self):
        s = self.b.state
        return s["discs"] if s else []

    def nearest_enemy(self, me, ps):
        best = None
        for p in ps.values():
            if p["slot"] == me["slot"] or p["state"] != "Alive":
                continue
            d = math.dist(p["pos"], me["pos"])
            if best is None or d < best[0]:
                best = (d, p)
        return best

    def incoming(self, me):
        """Enemy disc in flight that is closing on me: (distance, ticks to closest approach)."""
        best = None
        for d in self.discs():
            if d["owner_id"] == me["id"] or d["movement"] in ("Dropped", "Held"):
                continue
            rx, ry = me["pos"][0] - d["pos"][0], me["pos"][1] - d["pos"][1]
            vx, vy = d["vel"]
            sp2 = vx * vx + vy * vy
            if sp2 < 1.0:
                continue
            t = (rx * vx + ry * vy) / sp2  # seconds to closest approach
            if t <= 0 or t > 0.6:
                continue
            miss = math.hypot(rx - vx * t, ry - vy * t)
            if miss > 2.0:
                continue
            if best is None or t < best[1]:
                best = (math.hypot(rx, ry), t)
        return best

    # ------------------------------------------------------------------ policy
    def decide(self, s: Slot, me, ps, tick: int) -> None:
        r = self.rng
        held = me["boomerangs_held"]
        enemy = self.nearest_enemy(me, ps)
        if self.scenario == "bounce":
            choices = ["throw_wall", "walk", "walk", "catch_strafe"]
        elif self.scenario == "parry":
            choices = ["throw_at", "walk"] if s.i == 1 else ["idle"]
        else:
            choices = ["throw_at", "throw_wall", "walk", "catch_strafe", "chase_slash", "dash", "idle"]
        mode = r.choice(choices)
        if mode in ("throw_at", "throw_wall") and held < 1:
            mode = "catch_strafe"
        if mode in ("throw_at", "chase_slash") and enemy is None:
            mode = "walk"
        s.mode = mode
        if mode == "throw_at":
            p = enemy[1]
            lead = r.choice((0.0, 0.0, 0.15, 0.3))  # sometimes lead a moving target
            tx = p["pos"][0] + p["vel"][0] * lead
            ty = p["pos"][1] + p["vel"][1] * lead
            s.aim = unit(tx - me["pos"][0], ty - me["pos"][1])
            s.hold_left = r.choice(CHARGES)
            s.move = s.aim
            s.until = tick + s.hold_left + 2
            self.count(f"throw_at_h{s.hold_left}")
        elif mode == "throw_wall":
            a = r.uniform(-math.pi, math.pi)
            s.aim = (math.cos(a), math.sin(a))
            s.hold_left = r.choice(CHARGES)
            s.move = s.aim
            s.until = tick + s.hold_left + 2
            self.count(f"throw_wall_h{s.hold_left}")
        elif mode == "walk":
            a = r.uniform(-math.pi, math.pi)
            m = r.choice((1.0, 1.0, 0.6, 0.3))
            s.move = (m * math.cos(a), m * math.sin(a))
            s.until = tick + r.randint(10, 50)
        elif mode == "catch_strafe":
            a = r.uniform(-math.pi, math.pi)
            s.move = (math.cos(a), math.sin(a))
            s.until = tick + r.randint(20, 60)
            self.count("catch_strafe")
        elif mode == "chase_slash":
            s.until = tick + r.randint(30, 90)
            self.count("chase_slash")
        elif mode == "dash":
            a = r.uniform(-math.pi, math.pi)
            s.move = (math.cos(a), math.sin(a))
            s.until = tick + 25
            s.hold_left = -1  # dash pending
            self.count("dash")
        else:
            s.move = (0.0, 0.0)
            s.until = tick + r.randint(10, 40)

    def step_slot(self, s: Slot, me, ps, tick: int) -> None:
        b = self.b
        if me["state"] != "Alive":
            return
        # Parry attempt: an enemy disc closing in -> slash at a swept offset around arrival.
        inc = self.incoming(me)
        if inc and self.scenario != "bounce" and s.parry_at < 0 and s.mode not in ("throw_at", "throw_wall"):
            if self.scenario == "parry" or self.rng.random() < 0.5:
                eta = int(round(inc[1] * 60))
                s.parry_at = tick + max(0, eta + self.rng.randint(-14, 4))
                self.count("parry_try")
        if s.parry_at >= 0 and tick >= s.parry_at:
            s.parry_at = -1
            d = None
            for disc in self.discs():
                if disc["owner_id"] != me["id"] and disc["movement"] not in ("Dropped", "Held"):
                    dd = math.dist(disc["pos"], me["pos"])
                    if d is None or dd < d[0]:
                        d = (dd, disc)
            face = unit(d[1]["pos"][0] - me["pos"][0], d[1]["pos"][1] - me["pos"][1]) if d else s.move
            b.act(s.i, face, attack=True)
            return
        if tick >= s.until:
            self.decide(s, me, ps, tick)
        if s.mode in ("throw_at", "throw_wall"):
            if s.hold_left > 0:
                b.act(s.i, s.aim, throw_held=True)
                s.hold_left -= 1
            elif s.hold_left == 0:
                b.act(s.i, s.aim, throw_held=False)  # release
                s.hold_left = -2
                s.mode = "catch_strafe"
                s.until = tick + self.rng.randint(5, 40)
                a = self.rng.uniform(-math.pi, math.pi)
                s.move = (math.cos(a), math.sin(a)) if self.rng.random() < 0.7 else (0.0, 0.0)
            return
        if s.mode == "chase_slash":
            enemy = self.nearest_enemy(me, ps)
            if enemy is None:
                b.act(s.i, (0, 0))
                return
            d, p = enemy
            to = unit(p["pos"][0] - me["pos"][0], p["pos"][1] - me["pos"][1])
            if d < self.rng.uniform(2.0, 4.5) and self.rng.random() < 0.3:
                b.act(s.i, to, attack=True)
                s.until = tick + self.rng.randint(15, 40)
                s.mode = "walk"
                s.move = (-to[0], -to[1]) if self.rng.random() < 0.5 else (0.0, 0.0)
            else:
                b.act(s.i, to)
            return
        if s.mode == "dash" and s.hold_left == -1:
            b.act(s.i, s.move, dash=True)
            s.hold_left = -2
            return
        b.act(s.i, s.move)

    # ------------------------------------------------------------------ main
    def run(self) -> None:
        b = self.b
        b.send({"cmd": "subscribe"})
        b.send({"cmd": "start_match", "bots": 4, "difficulty": "easy", "map": self.map,
                "powerups": False, "homing": False, "record": True, "showcase": False})
        last_tick = -1
        last_continue = 0.0
        while time.time() < self.end:
            s = b.state
            if not s or s.get("game_state") != "Playing":
                if time.time() - b.last_state_time > 3 and time.time() - last_continue > 1:
                    b.send({"cmd": "continue_round"})
                    last_continue = time.time()
                time.sleep(0.02)
                continue
            if s.get("round") != self.round:
                self.round = s.get("round")
                b.send({"cmd": "take_control", "slots": [0, 1, 2, 3], "delay_ticks": 0})
                for sl in self.slots:
                    sl.__init__(sl.i)
                print(json.dumps({"round": self.round, "counts": self.counts}), flush=True)
            tick = s["tick"]
            if tick == last_tick:
                if time.time() - b.last_state_time > 3 and time.time() - last_continue > 1:
                    b.send({"cmd": "continue_round"})
                    last_continue = time.time()
                time.sleep(0.002)
                continue
            last_tick = tick
            ps = self.players()
            if self.scenario == "parry":
                self.park_others(ps)
            for sl in self.slots:
                me = ps.get(sl.i)
                if me is None:
                    continue
                if self.scenario == "parry" and sl.i not in (0, 1):
                    continue
                self.step_slot(sl, me, ps, tick)
        b.send({"cmd": "release_control"})
        b.send({"cmd": "stop_match"})
        print(json.dumps({"done": True, "counts": self.counts}), flush=True)

    def park_others(self, ps) -> None:
        for i in (2, 3):
            me = ps.get(i)
            if me:
                self.b.act(i, (0, 0))


def parry_grid(minutes: float, map_name: str = "LevelEnclosed") -> None:
    """Parry timing grid: slot 1 throws at slot 0 from ~8 wu at a random charge; slot 0 slashes
    toward the disc 0-8 ticks before its predicted arrival. 2-player match: a miss kills slot 0
    and ends the round; hits give parry/clash data."""
    b = Bridge()
    rng = random.Random(int(time.time()))
    end = time.time() + minutes * 60
    b.send({"cmd": "subscribe"})
    # 2 players: a miss kills slot 0 and ends the round (with 4, the parked pair kept it going forever).
    # start_match over a running match hangs the game on a grey screen: stop it first.
    b.send({"cmd": "stop_match"}); time.sleep(3)
    b.send({"cmd": "start_match", "bots": 2, "difficulty": "easy", "map": map_name,
            "powerups": False, "homing": False, "record": True, "showcase": False})
    rnd = None
    last_cont = 0.0
    counts = {"trials": 0, "parried": 0}

    def pos(i):
        p = b.player(i)
        return tuple(p["pos"]) if p else (0.0, 0.0)

    def steer(i, tgt, tol=0.5, n=240):
        for _ in range(n):
            st_ = b.state or {}
            me_ = b.player(i)
            # stop when the round ends: wait_ticks would wait ~3 s per step for ticks that never come
            if st_.get("game_state") != "Playing" or not me_ or me_["state"] != "Alive":
                break
            x, y = pos(i)
            if math.hypot(tgt[0] - x, tgt[1] - y) < tol:
                break
            b.act(i, unit(tgt[0] - x, tgt[1] - y))
            b.wait_ticks(1)
        b.act(i, (0, 0))

    match_cmd = {"cmd": "start_match", "bots": 2, "difficulty": "easy", "map": map_name,
                 "powerups": False, "homing": False, "record": True, "showcase": False}
    last_play = last_alive = time.time()
    while time.time() < end:
        s = b.state
        if not s or s.get("game_state") != "Playing" or s["tick"] < 80:
            # Round-end / CONTROLS screens keep streaming state, so don't wait for it to go quiet:
            # press Continue after 3 s without play, and start a new match after 20 s (match over).
            idle = time.time() - last_play
            if idle > 3 and time.time() - last_cont > 1.5:
                b.send({"cmd": "continue_round"}); last_cont = time.time()
            if idle > 20:
                b.send({"cmd": "stop_match"}); time.sleep(3)
                b.send(match_cmd); last_play = time.time(); rnd = None
            time.sleep(0.05)
            continue
        last_play = time.time()
        if s.get("round") != rnd:
            rnd = s.get("round")
            b.send({"cmd": "take_control", "slots": [0, 1], "delay_ticks": 0})
            b.wait_ticks(2)
        p0, p1 = b.player(0), b.player(1)
        if not p0 or not p1 or p0["state"] != "Alive" or p1["state"] != "Alive":
            # the round-end screen still reports game_state Playing: press Continue from here too
            if time.time() - last_alive > 3 and time.time() - last_cont > 1.5:
                b.send({"cmd": "continue_round"}); last_cont = time.time()
            time.sleep(0.1)
            continue
        last_alive = time.time()
        if p1["boomerangs_held"] < 1:
            # walk slot 1 to its loose disc so the loop doesn't wait forever
            mine = next((x for x in (b.state or {}).get("discs", []) if x["owner_id"] == p1["id"]
                         and x["movement"] == "Dropped"), None)
            if mine:
                steer(1, tuple(mine["pos"]), tol=0.8, n=240)
            else:
                b.wait_ticks(10)
            continue
        cx, cy = rng.uniform(-6, 6), rng.uniform(-8, 2)
        ang = rng.uniform(-math.pi, math.pi)
        dist = rng.uniform(6.0, 10.0)
        steer(0, (cx, cy))
        steer(1, (cx + dist * math.cos(ang), cy + dist * math.sin(ang)))
        x0, y0 = pos(0); x1, y1 = pos(1)
        d = unit(x0 - x1, y0 - y1)
        hold = rng.choice((1, 18, 36, 60))
        offset = rng.randint(-8, 0)  # fire 0-8 ticks before arrival: earlier swings end (12 active ticks) before the disc gets there
        b.act(1, d, throw_held=True)
        b.wait_ticks(max(1, hold))
        b.act(1, d, throw_held=False)
        counts["trials"] += 1
        fired = False
        for _ in range(90):
            b.wait_ticks(1)
            st = b.state or {}
            me = b.player(0)
            if not me or me["state"] != "Alive":
                break
            disc = next((x for x in st.get("discs", []) if x["owner_id"] == p1["id"] and x["movement"] in ("Throwing", "Returning")), None)
            if disc is None:
                continue
            if disc.get("just_deflected"):
                counts["parried"] += 1
                break
            rx, ry = me["pos"][0] - disc["pos"][0], me["pos"][1] - disc["pos"][1]
            vx, vy = disc["vel"]
            sp2 = vx * vx + vy * vy
            if sp2 < 1:
                continue
            eta = (rx * vx + ry * vy) / sp2 * 60.0
            if not fired and eta <= -offset + 0.5 and eta > -30:
                b.act(0, unit(-rx, -ry), attack=True)
                fired = True
            elif fired:
                b.act(0, (0, 0))
        b.act(0, (0, 0)); b.act(1, (0, 0))
        print(json.dumps({"round": rnd, "hold": hold, "offset": offset, **counts}), flush=True)
        b.wait_ticks(40)
    b.send({"cmd": "release_control"})
    b.send({"cmd": "stop_match"})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "parry_grid":
        parry_grid(float(sys.argv[2]) if len(sys.argv) > 2 else 5, sys.argv[3] if len(sys.argv) > 3 else "LevelEnclosed")
        sys.exit(0)
    scen = sys.argv[1] if len(sys.argv) > 1 else "mixed"
    mins = float(sys.argv[2]) if len(sys.argv) > 2 else 5
    mp = sys.argv[3] if len(sys.argv) > 3 else "LevelEnclosed"
    Trials(scen, mins, mp, seed=int(time.time())).run()
