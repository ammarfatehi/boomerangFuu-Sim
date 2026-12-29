"""D210: does a random pay (randpay.py) like the way somebody played? Reads rounds saved by the playtest server and pays both players for what they did, kills and deaths left out, so that it is the
style that counts and not who won.   python -m allen_bot.stylepay HISTORY.jsonl SEATNAME SEED [SEED ...]   (rounds of the last session in which SEATNAME took part)"""
import json
import sys
from pathlib import Path

import numpy as np


def rows(rep: dict):
    """-> obs (ticks, 2 seats, 269) with the fields events.py reads, dashes, slashes, throws, distance, arena info"""
    from allen_bot.aimbot import P_VEL, V2_DISC_OFF, V2_DISC_W, V2_RAY_OFF
    from allen_bot.physics import ArenaWalls
    a = rep["arena"]; b = a["bounds"]; wh = np.array([b["max_x"] - b["min_x"], b["max_y"] - b["min_y"]]); c = np.array([b["max_x"] + b["min_x"], b["max_y"] + b["min_y"]]) / 2; W = ArenaWalls.from_map_info(a); diag = np.hypot(*wh)
    F = [f for f in rep["frames"] if f["tick"] > 72 and f["players"][0]["alive"] and f["players"][1]["alive"]]; o = np.zeros((len(F), 2, 269), np.float32)
    for t, f in enumerate(F):
        for s in (0, 1):
            z = f["players"][s]; p = np.array([z["x"], z["y"]]); x = o[t, s]; x[:2] = (p - c) / wh * 2; x[2:4] = z["vx"] / P_VEL, z["vy"] / P_VEL
            x[6], x[7], x[9], x[10], x[11] = z["boomerangs_held"] > 0, z["is_aiming"], z["dashing"], z["slashing"] or z["is_lunging"], z["is_stunned"] or z["stunned"]
            e = W.seg_dir * W.seg_len[:, None]; k = np.clip(((p - W.seg_a) * e).sum(1) / W.seg_len ** 2, 0, 1); d = np.hypot(*(W.seg_a + k[:, None] * e - p).T).min()
            d = min(d, (np.hypot(*(W.cir_c - p).T) - W.cir_r).min(), *(p - [b["min_x"], b["min_y"]]), *([b["max_x"], b["max_y"]] - p)); x[V2_RAY_OFF:V2_RAY_OFF + 32] = 1; x[V2_RAY_OFF:V2_RAY_OFF + 32:2] = d / diag
            for i, q in enumerate(f["boomerangs"]):
                x[V2_DISC_OFF + i * V2_DISC_W:][:2] = (np.array([q["x"], q["y"]]) - p) / wh; own = q.get("owner_id", q.get("owner")); st = str(q.get("state", "")).lower()
                x[V2_DISC_OFF + i * V2_DISC_W + 6:][:5] = 1, own == s, own, "return" in st, "drop" in st
    return o, a, wh, c, W


def styles(rep: dict) -> tuple[list[dict], float]:
    from allen_bot.events import RATES, Events
    o, a, wh, c, W = rows(rep); out = []; d = np.hypot(*((o[:, 0, :2] - o[:, 1, :2]) * wh / 2).T); T = len(o) / 60; rise = lambda x: float((x[1:] & ~x[:-1]).sum())
    for s in (0, 1):
        ev = Events(1, wh[None], c[None], [W]); L = [ev.look(o[t:t + 1, [s, 1 - s]], np.zeros(1, int), {"hide"}) for t in range(len(o))]; on = o[:, s] > 0.5; foe = o[:, 1 - s] > 0.5
        v = {k: float(sum(x[k][0] for x in L)) / (60 if k in RATES else 1) for k in L[0]}
        out.append({**v, "near": (d < 4.5).sum() / 60, "far": (d > 8).sum() / 60, "dash": rise(on[:, 9]), "slash": rise(on[:, 10]), "throw": rise(~on[:, 6]), "stun": rise(foe[:, 11]), "parry": 0.0})
    return out, T


def main():
    from allen_bot.randpay import EVENTS, draw, temper
    h = [json.loads(x) for x in open(sys.argv[1])]; who = sys.argv[2]; h = [x for x in h if who in x["names"] and x["names"][0] != who]; R = []
    for x in h:
        s = x["names"].index(who); v, T = styles(json.load(open(Path(sys.argv[1]).parent / x["file"].split("/")[-1]))); R.append((x["winner"] == who, v[s], v[1 - s], T))
    for tag, w in (("won", True), ("lost", False)):
        r = [x for x in R if x[0] == w]; T = sum(x[3] for x in r)
        print(f"{tag} {len(r)}, {T:.0f} s, per minute (seconds or times): " + "  ".join(f"{k} {60 * sum(x[1][k] for x in r) / T:.0f}/{60 * sum(x[2][k] for x in r) / T:.0f}" for k in EVENTS))
    for seed in map(int, sys.argv[3:]):
        _, b = draw(seed); cap = b.pop("cap"); pay = lambda v: sum(np.sign(p) * min(abs(p * v[k]), cap) for k, p in b.items())
        print(f"seed {seed:2d} {temper(seed):16s} style pay a round in the wins: {who} {np.mean([pay(x[1]) for x in R if x[0]]):+.2f}, bot {np.mean([pay(x[2]) for x in R if x[0]]):+.2f}")
    fit = lambda b, cap: np.mean([sum(np.sign(p) * (min(abs(p * x[1][k]), cap) - min(abs(p * x[2][k]), cap)) for k, p in b.items()) for x in R if x[0]])
    for name, seeds in (("temperament", range(1, 400, 2)), ("free", range(2, 400, 2)), ("patient wall", range(1, 4000, 24))):
        g = [fit(b, b.pop("cap")) for b in (draw(s)[1] for s in seeds)]; print(f"{name:13s} mixes that like {who}'s way clearly better (0.1 or more a round): {np.mean(np.array(g) > .1):.0%}")


if __name__ == "__main__":
    main()
