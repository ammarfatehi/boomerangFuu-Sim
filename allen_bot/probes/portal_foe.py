"""D318: the same trained nets on Maze with and without the mark portal_foe (beyond.py), nothing trained in between: does hearing of him through the portal do harm before a net has learned to use it? And what it costs.
  python allen_bot/probes/portal_foe.py ROUNDS PROCS NET [NET ...]"""
import json
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def cost() -> None:
    import numpy as np

    from allen_bot import beyond as B, features as F
    from allen_bot.env import load_world
    from allen_bot.fastpath import attach
    from allen_bot.livemap import LiveMap
    from training.map_info import build_map_info
    const, jsons, _ = load_world(); mi = next(build_map_info(json.loads(j), json.loads(const)) for j in jsons if json.loads(j)["id"].lower() == "maze"); M, r = 256, np.random.default_rng(0)
    lm = attach(LiveMap([mi], M)); ai = np.zeros(M, np.int64); walls = lm.sync(ai, lm.home[ai], np.zeros((M, lm.n_pr), np.float32)); win = B.mouths([mi]); wh, mid = (np.array(mi[k], np.float32)[None] for k in ("size", "center"))
    o = np.zeros((M, F.V2_OBS_DIM), np.float32); o[:, :2] = r.uniform(-.9, .9, (M, 2)); he = r.uniform(-.9, .9, (M, 2)); o[:, B.E0:B.E0 + 2] = (he - o[:, :2]) / 2; o[:, B.E0 + 4] = 1; o[:, B.D0:B.D0 + 2] = (-he - o[:, :2]) / 2; o[:, B.D0 + 6] = 1
    f = np.zeros((M, F.TOTAL_FEAT_DIM_PATH), np.float32); on = np.ones(M, bool); a = time.perf_counter(); n = 0
    for _ in range(300):
        see = B.look(win, o, ai, wh, mid, walls, np.arange(M), on)
        if see is not None: see.put(f); n += len(see.r)
    print(f"{(time.perf_counter() - a) / 300 * 1e3:.3f} ms for {M} bots, all on Maze, of whom {n / 300:.0f} see somebody through a portal")


if __name__ == "__main__":
    import torch
    cost(); rounds, procs, *nets = sys.argv[1:]; d = tempfile.mkdtemp(); out, todo = {}, []
    for on in (True, False):
        files = []
        for x in map(os.path.expanduser, nets):
            sd = {k: v for k, v in torch.load(x, map_location="cpu", weights_only=True).items() if k != "actor_enc.portal_foe"}; f = f"{d}/{os.path.basename(x)[:-3]}_{'with' if on else 'without'}.pt"; torch.save(sd | ({"actor_enc.portal_foe": torch.tensor(1.0)} if on else {}), f); files.append(f)
        f = f"{d}/{on}.json"; todo.append((on, f, subprocess.Popen([sys.executable, "-W", "ignore", "-m", "allen_bot.quickexam", *files, "--vs", "mick,juker", "--maps", "maze", "--rounds", rounds, "--procs", procs, "--json", f], stdout=subprocess.DEVNULL)))
    for on, f, p in todo:
        assert p.wait() == 0
        for k, v in json.load(open(f)).items():
            if isinstance(v, dict) and "win" in v: print(f"{k:60s} {v['win']}  rounds {v.get('rounds')}")
