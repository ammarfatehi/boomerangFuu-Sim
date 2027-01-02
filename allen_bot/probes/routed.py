"""A recorded round against a human (player 0), fed to our bot again: which place did its auto router pick, where did it want to walk, and where was its boomerang?
   bfu run allen_bot/probes/routed.py REPLAY.json NET.npz --on laptop     (ALLEN_LOOSE=0: the rule for picking up before D314)"""
import json
import os
import sys

import numpy as np

os.environ.setdefault("ALLEN_BOT_NUMPY", "1")
from allen_bot import goals as G, submission_v2 as S
from allen_bot.navigator import NAV_AT
from bfu_sim.env import BoomerangFuEnv
from training.map_info import call_round_start, wants_map_state

rep = json.load(open(os.path.expanduser(sys.argv[1]))); FR, ar = rep["frames"], rep["arena_id"]; n = np.linalg.norm
env = BoomerangFuEnv(arena_id=ar, active_players=2, powerups_enabled=False, combat_delay_at_start_s=1.2)
env.reset(seed=rep["seed"], options={"arena_id": ar, "active_players": 2, "powerups_enabled": False})
mi = env.get_map_info(); bot = S.AllenBotV2(weights_path=os.path.expanduser(sys.argv[2]), greedy=False); bot.reset(); call_round_start(bot, mi); got = {}; real = type(bot).logits_from_features


def keep(self, feat):
    got["feat"] = np.array(feat).copy(); out = real(self, feat); z = np.asarray(out[0], float); z = np.exp(z - z.max()); got["p"] = z / z.sum(); return out


type(bot).logits_from_features = keep


def put(f):
    for i in (0, 1):
        h = f["players"][i]; d = {k: h[k] for k in ("x", "y", "vx", "vy", "facing", "boomerangs_held", "dash_cd", "slash_cd", "dashing", "is_lunging")}; d.update(prev_x=h["x"], prev_y=h["y"]); env._sim.set_player_state(i, d)
    D = {x["slot"]: x for x in f["boomerangs"]}
    for s in range(4):
        x = D.get(s); env._sim.set_boomerang_state(s, dict(active=False, state="inactive") if x is None else dict(active=True, id=x["id"], owner_id=x["owner_id"], x=x["x"], y=x["y"], vx=x["vx"], vy=x["vy"], state=x["movement"], bounces=x["bounces"], speed_limit=x["speed_limit"], spin_angle=x["spin_angle"]))


put(FR[0]); rows = []; xy = lambda d: np.array([d["x"], d["y"]])
for t in range(len(FR) - 1):
    h, b = FR[t]["players"][:2]
    if not b["alive"]: break
    o, ms = env.get_observations_version(2)["player_1"], env.get_map_state(mi); tick = bot.tick
    if wants_map_state(bot): bot.observe_map(ms)
    bot.act(np.asarray(o, np.float32))
    if tick % 2 == 0:
        g, f, p, q = bot._nav.goals, got["feat"], xy(b), xy(h); e = (q - p) / max(n(q - p), 1e-9); turn = lambda w: np.array([e[0] * w[0] - e[1] * w[1], e[1] * w[0] + e[0] * w[1]])
        a = np.arctan2(e[1], e[0]) + 2 * np.pi * np.arange(16) / 16; walk = (got["p"][:16, None] * np.stack([np.cos(a), np.sin(a)], 1)).sum(0)
        mine = [x for x in FR[t]["boomerangs"] if x["owner_id"] == 1]; u = None if not mine else (xy(mine[0]) - p) / max(n(xy(mine[0]) - p), 1e-9); m = xy(FR[min(t + 2, len(FR) - 1)]["players"][1]) - p
        rows.append(dict(t=t / 60, held=b["boomerangs_held"], pick=G.GOALS[int(g.goal[0])], can=bool(g.ok[0, G.DISC]), state=mine[0]["movement"] if mine else "-", far=n(xy(mine[0]) - p) if mine else 0.0, arrow=float(turn(f[NAV_AT + 1:NAV_AT + 3]) @ u) if mine else 0.0, want=float(walk @ u) if mine else 0.0, went=float(m @ u / max(n(m), 1e-6)) if mine and n(m) > .02 else 0.0, recall=float(got["p"][17:].sum()), enemy=n(q - p)))
    env.step({"player_0": np.zeros(5, np.float32), "player_1": np.zeros(5, np.float32)}); put(FR[t + 1])
lie = [r for r in rows if not r["held"] and r["state"] == "dropped"]
print(f"TAKE {G.TAKE}; decisions with its boomerang lying there: {len(lie)}, the router could send it there in {sum(r['can'] for r in lie)}, and did in {sum(r['pick'] == 'my disc' for r in lie)}")
for r in rows:
    if not r["held"] or r["t"] > 5: print("  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
