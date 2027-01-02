"""D318: the same nets on Maze with the map going on behind the portal and without, nothing trained in between, against scripts that do not look at it; and what the new wall rays cost.
  python allen_bot/probes/portal_map.py ROUNDS PROCS NET [NET ...]"""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def cost() -> None:
    import time

    import numpy as np

    from allen_bot.env import load_world
    from allen_bot.features import V2_OBS_DIM
    from allen_bot.maptruth import RAYS, MapTruth
    from training.map_info import build_map_info
    const, jsons, _ = load_world(); mi = next(build_map_info(json.loads(j), json.loads(const)) for j in jsons if json.loads(j)["id"].lower() == "maze"); M, r = 256, np.random.default_rng(0)
    t = MapTruth([mi], M, fast=True); raw = np.zeros((M, V2_OBS_DIM), np.float32); raw[:, :2] = r.uniform(-.9, .9, (M, 2)); raw[:, RAYS] = .5; ai = np.zeros(M, np.int64); mw, pb = np.repeat(t.walls.home[:1], M, 0), np.zeros((M, t.walls.n_pr), np.float32)
    for name, win in (("without", [np.zeros((0, 7))]), ("with", t.win)) * 2:
        t.win = win; a = time.perf_counter()
        for _ in range(300):
            t.rays(ai, raw, mw, pb)
        print(f"rays {name}: {(time.perf_counter() - a) / 300 * 1e3:.3f} ms for {M} bots, all on Maze")


if __name__ == "__main__":
    cost(); rounds, procs, *nets = sys.argv[1:]; out = {}
    todo = []
    for on in "10":
        f = tempfile.mktemp(suffix=".json")
        todo.append((on, f, subprocess.Popen([sys.executable, "-W", "ignore", "-m", "allen_bot.quickexam", *map(os.path.expanduser, nets), "--vs", "mick,juker", "--maps", "maze", "--rounds", rounds, "--procs", procs, "--json", f],
                                             env={**os.environ, "ALLEN_PORTAL_MAP": on}, stdout=subprocess.DEVNULL)))
    for on, f, p in todo:
        assert p.wait() == 0; out[on] = json.load(open(f))
    print(json.dumps(out["1"], default=str)[:400])
    for k in out["1"]:
        if isinstance(out["1"][k], dict) and "win" in out["1"][k]:
            print(f"{k:60s} with {out['1'][k]['win']}  without {out['0'][k]['win']}  rounds {out['1'][k].get('rounds')}")
