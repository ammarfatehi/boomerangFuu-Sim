#!/usr/bin/env python3
"""Record N automated bot-vs-bot rounds per map via BfuBridge."""
import argparse
import json
import sys
import time
from bfu_ctl import BridgeClient


def record_map(host, port, map_name, bots, difficulty, target_rounds, max_seconds=360):
    c = BridgeClient(host, port, timeout=10.0)
    try:
        st0 = c.call({"cmd": "ping"})
        start_recorded = st0["recorded_rounds"]
        res = c.call({
            "cmd": "start_match",
            "bots": bots,
            "difficulty": difficulty,
            "map": map_name,
            "powerups": False,
            "homing": True,
            "score_goal": 999,
            "record": True,
        })
        print(f"[start] {map_name} ({bots} bots, {difficulty}): {res}", flush=True)

        t0 = time.time()
        last_done = 0
        while True:
            time.sleep(2.0)
            st = c.call({"cmd": "ping"})
            done = st["recorded_rounds"] - start_recorded
            if done != last_done:
                print(
                    f"  [{map_name}] rounds={done}/{target_rounds} "
                    f"state={st['game_state']} tick={st['tick']} elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )
                last_done = done
            if done >= target_rounds:
                break
            if time.time() - t0 > max_seconds:
                print(f"  [{map_name}] timeout after {max_seconds}s (recorded {done})", flush=True)
                break

        c.call({"cmd": "stop_match"})
        time.sleep(1.0)
        return last_done
    finally:
        c.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=17777)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--difficulty", default="hard")
    args = p.parse_args()

    plan = [
        ("LevelEnclosed", 4),
        ("LevelRooms", 6),
        ("LevelMaze", 6),
    ]
    total = 0
    for map_name, bots in plan:
        total += record_map(args.host, args.port, map_name, bots, args.difficulty, args.rounds)
    print(f"[done] total newly recorded rounds: {total}", flush=True)


if __name__ == "__main__":
    main()
