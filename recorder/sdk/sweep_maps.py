#!/usr/bin/env python3
"""Visit every map this copy of the game owns and let the mod dump its geometry.

The mod writes maps/<Scene>.json and maps/<Scene>.full.json at each round start; this just starts a
2-bot match and jumps from map to map. Records --ticks ticks on each when --record is given.

usage: python recorder/sdk/sweep_maps.py [--only LevelFalling,LevelTrap] [--record --ticks 600 --bots 4]
"""
import argparse
import json
import time

from bfu_ctl import BridgeClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=17777)
    ap.add_argument("--only", default="")
    ap.add_argument("--bots", type=int, default=2)
    ap.add_argument("--difficulty", default="hard")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--powerups", action="store_true")
    ap.add_argument("--ticks", type=int, default=30)
    a = ap.parse_args()
    c = BridgeClient(a.host, a.port, timeout=20.0)
    levels = [lv["scene"] for lv in c.call({"cmd": "list_levels"})["levels"]]
    if a.only:
        levels = [s for s in levels if s in set(a.only.split(","))]

    def wait(pred, secs):
        t0 = time.time()
        while time.time() - t0 < secs:
            st = c.call({"cmd": "ping"})
            if pred(st):
                return st
            if st.get("menu") not in (None, ""):  # controls screen ("Paused"), scoreboard, unlock popups
                c.call({"cmd": "continue_round"})
            time.sleep(0.1)
        return None

    c.call({"cmd": "start_match", "bots": a.bots, "difficulty": a.difficulty, "map": levels[0],
            "powerups": a.powerups, "score_goal": 999, "record": a.record, "showcase": False, "sudden_death": -999})
    if wait(lambda s: s["game_state"] == "Playing" and s["scene"] == levels[0], 60) is None:
        raise SystemExit("match did not start")
    ok, skipped = [], {}
    for i, scene in enumerate(levels):
        if i:
            for _ in range(20):  # a round can end in the instant between ping and jump
                wait(lambda s: s["game_state"] == "Playing", 30)
                r = c.call({"cmd": "jump_level", "scene": scene})
                if r["jumped"] or r["error"] != "not playing":
                    break
            if not r["jumped"]:
                skipped[scene] = r["error"]
                print(f"{scene}: skipped ({r['error']})", flush=True)
                continue
        st = wait(lambda s: s["game_state"] == "Playing" and s["scene"] == scene and s["tick"] >= a.ticks, 60 + a.ticks / 30)
        if st is None:  # the round may have ended early; its map was still dumped
            skipped[scene] = "timeout"
        ok.append(scene)
        print(f"{scene}: ok ({i + 1}/{len(levels)})", flush=True)
    c.call({"cmd": "stop_match"})
    print(json.dumps({"visited": len(ok), "skipped": skipped}))


if __name__ == "__main__":
    main()
