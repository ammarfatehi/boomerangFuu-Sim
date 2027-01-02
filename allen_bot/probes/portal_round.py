"""Row 226: a recorded round on Maze against a human (player 0), fed to a bot again: where does its arrow to the enemy point while the portal is the shorter way, and how far does it say it is?
   bfu run allen_bot/probes/portal_round.py REPLAY.json NET.npz     (ALLEN_PORTAL=0: as it was)"""
import json
import os
import sys

import numpy as np

os.environ.setdefault("ALLEN_BOT_NUMPY", "1")
if len(sys.argv) > 3: os.environ["ALLEN_PORTAL"] = sys.argv[3]
from allen_bot import features as F, menu, submission_v2 as S
from allen_bot.navigator import NAV_AT
from bfu_sim.env import BoomerangFuEnv
from training.map_info import call_round_start, wants_map_state

rep = json.load(open(sys.argv[1])); FR, ar = rep["frames"], rep["arena_id"]; n = np.linalg.norm
env = BoomerangFuEnv(arena_id=ar, active_players=2, powerups_enabled=False, combat_delay_at_start_s=1.2); env.reset(seed=rep["seed"], options={"arena_id": ar, "active_players": 2, "powerups_enabled": False, "record_replay": False, "spawn_jitter": 1.5, "absent_seats": [], "round_end_delay_s": 1.45, "shield_seats": [], "powerup_match": "new"})
mi = env.get_map_info(); bot = S.AllenBotV2(weights_path=sys.argv[2], greedy=False); bot.reset(); call_round_start(bot, mi); seen, prob = [None], [None]; real = type(bot).logits_from_features


def keep(self, feat):
    seen[0] = np.array(feat).copy(); out = real(self, feat); z = np.asarray(out[0], float); z = np.exp(z - z.max()); prob[0] = z / z.sum(); return out


type(bot).logits_from_features = keep


def put(f):
    for i in (0, 1):
        h = f["players"][i]; d = {k: h[k] for k in ("x", "y", "vx", "vy", "facing", "boomerangs_held", "dash_cd", "slash_cd", "dashing", "is_lunging")}; d.update(prev_x=h["x"], prev_y=h["y"]); env._sim.set_player_state(i, d)
    D = {x["slot"]: x for x in f["boomerangs"]}
    for s in range(4):
        x = D.get(s); env._sim.set_boomerang_state(s, dict(active=False, state="inactive") if x is None else dict(active=True, id=x["id"], owner_id=x["owner_id"], x=x["x"], y=x["y"], vx=x["vx"], vy=x["vy"], state=x["movement"], bounces=x["bounces"], speed_limit=x["speed_limit"], spin_angle=x["spin_angle"]))


T = [np.array([t["shape"]["cx"], t["shape"]["cy"]]) for t in mi["teleportals"]]; put(FR[0]); rows = []; nav = "actor_enc.nav_input" in bot.w
for t in range(len(FR) - 1):
    h, b = FR[t]["players"][:2]
    if not b["alive"]: break
    o, ms = env.get_observations_version(2)["player_1"], env.get_map_state(mi); tick = bot.tick
    if wants_map_state(bot): bot.observe_map(ms)
    bot.act(np.asarray(o, np.float32))
    if tick % 2 == 0:
        f, p, q = seen[0], np.array([b["x"], b["y"]]), np.array([h["x"], h["y"]]); ways = [n(p - T[i]) + n(q - T[1 - i]) for i in (0, 1)]; u = T[int(np.argmin(ways))] - p; u = u / max(n(u), 1e-9); pa = f[F.PATH_START:F.PATH_START + 5]; e = (q - p) / max(n(q - p), 1e-9)
        w = f[NAV_AT + 1:NAV_AT + 3] if nav else np.zeros(2); go = np.array([e[0] * w[0] - e[1] * w[1], e[1] * w[0] + e[0] * w[1]])  # the navigator speaks from the line to the enemy
        m = prob[0][:16]; a = np.arctan2(e[1], e[0]) + 2 * np.pi * np.arange(16) / 16; v = (m[:, None] * np.stack([np.cos(a), np.sin(a)], 1)).sum(0)
        rows.append((t / 60, n(p - q), min(ways), pa[3] * 40, pa[1:3] @ u, go @ u, v @ u))
    env.step({"player_0": np.zeros(5, np.float32), "player_1": np.zeros(5, np.float32)}); put(FR[t + 1])
R = np.array(rows); k = (R[:, 2] < R[:, 1] - 3) & (R[:, 0] > 1.3); print(f"ALLEN_PORTAL={os.environ.get('ALLEN_PORTAL', 1)} {os.path.basename(sys.argv[2])}: the portal is 3 or more shorter in {k.sum()} decisions: {R[k, 2].mean():.1f} through it, {R[k, 1].mean():.1f} straight")
print(f"   its arrow says {R[k, 3].mean():.1f} (off by {np.abs(R[k, 3] - R[k, 2]).mean():.1f} on average) and points to the portal: cos {R[k, 4].mean():.2f}, above .5 in {(R[k, 4] > .5).mean():.0%}" + (f"; the navigator: cos {R[k, 5].mean():.2f}" if nav else "") + f"; where it wants to walk, along the way to the portal: {R[k, 6].mean():+.2f} of a full push")
