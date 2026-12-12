#!/usr/bin/env python3
"""Minimal CLI client for BfuBridge (127.0.0.1:17777)."""
import argparse
import json
import math
import socket
import sys
import time


class BridgeClient:
    def __init__(self, host="127.0.0.1", port=17777, timeout=5.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rfile = self.sock.makefile("r", encoding="utf-8")
        self.wfile = self.sock.makefile("w", encoding="utf-8")

    def send(self, obj):
        self.wfile.write(json.dumps(obj) + "\n")
        self.wfile.flush()

    def recv(self):
        line = self.rfile.readline()
        if not line:
            return None
        return json.loads(line)

    def call(self, obj):
        self.send(obj)
        return self.recv()

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=17777)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ping")
    sub.add_parser("list-levels")
    sub.add_parser("dump-map")
    sub.add_parser("stop-match")

    sm = sub.add_parser("start-match")
    sm.add_argument("--bots", type=int, default=4)
    sm.add_argument("--difficulty", default="medium")
    sm.add_argument("--map", default="LevelEnclosed")
    sm.add_argument("--powerups", action="store_true")
    sm.add_argument("--no-homing", action="store_true")
    sm.add_argument("--score-goal", type=int, default=99)
    sm.add_argument("--record", action="store_true")

    td = sub.add_parser("test-drive")
    td.add_argument("--slot", type=int, default=0)
    td.add_argument("--ticks", type=int, default=180)
    td.add_argument("--delay", type=int, default=3)

    args = p.parse_args()
    c = BridgeClient(args.host, args.port)
    try:
        if args.cmd == "ping":
            print(json.dumps(c.call({"cmd": "ping"}), indent=2))
        elif args.cmd == "list-levels":
            print(json.dumps(c.call({"cmd": "list_levels"}), indent=2))
        elif args.cmd == "dump-map":
            print(json.dumps(c.call({"cmd": "dump_map"}), indent=2))
        elif args.cmd == "stop-match":
            print(json.dumps(c.call({"cmd": "stop_match"}), indent=2))
        elif args.cmd == "start-match":
            res = c.call({
                "cmd": "start_match",
                "bots": args.bots,
                "difficulty": args.difficulty,
                "map": args.map,
                "powerups": args.powerups,
                "homing": not args.no_homing,
                "score_goal": args.score_goal,
                "record": args.record,
            })
            print(json.dumps(res, indent=2))
        elif args.cmd == "test-drive":
            print(c.call({"cmd": "take_control", "slots": [args.slot], "delay_ticks": args.delay}))
            print(c.call({"cmd": "subscribe"}))
            count = 0
            start_pos = None
            end_pos = None
            threw = False
            dashed = False
            while count < args.ticks:
                msg = c.recv()
                if not msg or msg.get("type") != "tick":
                    continue
                t = msg["tick"]
                players = msg.get("players", [])
                me = next((pl for pl in players if pl["slot"] == args.slot), None)
                if me:
                    if start_pos is None:
                        start_pos = me["pos"]
                    end_pos = me["pos"]
                    if me["is_dashing"]:
                        dashed = True
                if msg.get("discs"):
                    threw = True
                angle = count * 0.08
                c.send({
                    "cmd": "action",
                    "slot": args.slot,
                    "tick": t,
                    "move": [round(math.cos(angle), 3), round(math.sin(angle), 3)],
                    "dash": (count == 40),
                    "attack": (count == 80),
                    "throw_held": (100 <= count < 120),
                })
                count += 1
            c.send({"cmd": "release_control", "slots": [args.slot]})
            print(json.dumps({
                "ticks_driven": count,
                "start_pos": start_pos,
                "end_pos": end_pos,
                "dashed": dashed,
                "discs_seen": threw,
            }, indent=2))
    finally:
        c.close()


if __name__ == "__main__":
    main()
