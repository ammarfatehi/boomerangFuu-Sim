"""D211: which terms of the grid (situations.py) set a way to play apart? Reads rounds saved by the playtest server, counts every term for both players in every round.
  python -m allen_bot.demo HISTORY.jsonl SEATNAME [OUT.json]     the rounds SEATNAME won, against the bot in the same rounds and against the rounds SEATNAME lost"""
import json
import sys
from pathlib import Path

import numpy as np

from allen_bot.tendency import IDX
from allen_bot.situations import GRID2 as GRID, Situations


def rounds(hist: str, who: str):
    H = [json.loads(x) for x in open(hist)]
    for x in H:
        if who in x["names"] and x["names"][0] != "You":
            yield x["winner"] == who, x["names"].index(who), json.load(open(Path(hist).parent / x["file"].split("/")[-1])), x


def true_rays(o, a, wh, c, W):
    """The 16 wall rays of both players, as the simulator casts them (walls, poles, the border)."""
    from allen_bot.aimbot import RAY_DIRS, V2_RAY_OFF
    b = a["bounds"]; diag = np.hypot(*wh); e = W.seg_dir * W.seg_len[:, None]
    for s in (0, 1):
        p = c + o[:, s, :2] * wh / 2; best = np.full((len(p), 16), diag)
        for k, u in enumerate(RAY_DIRS):
            den = u[0] * e[:, 1] - u[1] * e[:, 0]; den = np.where(np.abs(den) < 1e-9, np.inf, den); w = W.seg_a[None] - p[:, None]
            t = (w[..., 0] * e[:, 1] - w[..., 1] * e[:, 0]) / den; q = (w[..., 0] * u[1] - w[..., 1] * u[0]) / den; t = np.where((t > 0) & (q >= 0) & (q <= 1) & np.isfinite(den), t, 1e9).min(1)
            w = W.cir_c[None] - p[:, None]; m = w @ u; h = (w ** 2).sum(-1) - m * m; z = np.where((m > 0) & (h < W.cir_r ** 2), m - np.sqrt(np.maximum(W.cir_r ** 2 - h, 0)), 1e9).min(1)
            with np.errstate(divide="ignore"):
                edge = np.minimum(np.where(u[0] > 1e-9, (b["max_x"] - p[:, 0]) / u[0], np.where(u[0] < -1e-9, (b["min_x"] - p[:, 0]) / u[0], 1e9)), np.where(u[1] > 1e-9, (b["max_y"] - p[:, 1]) / u[1], np.where(u[1] < -1e-9, (b["min_y"] - p[:, 1]) / u[1], 1e9)))
            best[:, k] = np.minimum(np.minimum(t, z), np.minimum(edge, diag))
        o[:, s, V2_RAY_OFF:V2_RAY_OFF + 32:2] = best / diag


def saved_log(F, s: int, t: int, crates: int):
    """Tick t of the saved frames F, seat s first -> what situations.terms wants of the game itself: side, dyn, sunk, log"""
    now, old = F[t], F[t - 1] if t else None; P = [now["players"][i] for i in (s, 1 - s)]; O = [old["players"][i] for i in (s, 1 - s)] if t else P; E = now.get("events", []); log = np.zeros((1, 2, 9), bool); side = np.zeros((1, 2, 11))
    ev = lambda k, i, key="killer_id": sum(e["type"] == k and e.get(key) == i for e in E); sw = lambda f: f.get("switch_cooldowns") or [0.0]
    for j, i in enumerate((s, 1 - s)):
        p, o = P[j], O[j]; less = t > 0 and p["boomerangs_held"] < o["boomerangs_held"]; more = t > 0 and p["boomerangs_held"] > o["boomerangs_held"]
        punch = bool(p.get("is_disarming")) and (not o.get("is_disarming") or p["slash_cd"] > o["slash_cd"] + 1e-4)
        log[0, j] = [ev("dash", i), ev("slash", i), ev("throw", i), punch, less and ev("disarm", i, "victim_id"), more and len(now["boomerangs"]) < len(old["boomerangs"]) + sum(e["type"] == "throw" for e in E),
                     any(q["owner_id"] == i and q.get("bounces", 0) > next((z.get("bounces", 0) for z in old["boomerangs"] if z["id"] == q["id"]), 0) for q in now["boomerangs"]) if t else 0, any(e["type"] == "clash" and i in (e["killer_id"], e["victim_id"]) for e in E),
                     any(e["type"] == "kill" and e["killer_id"] == i and e.get("cause") == "boomerang" for e in E) and any(q["owner_id"] == i and q.get("bounces", 0) > 0 and q.get("state") != "dropped" for q in (old or now)["boomerangs"])]
        side[0, j, 4], side[0, j, 5] = bool(now.get("is_shrinking")), bool(p.get("out_of_bounds"))
    n = len(now.get("broken_prop_ids") or []); return side, (np.zeros((1, 1, 2)), np.array([sw(now)]), 1.0 * (np.arange(max(1, crates))[None] < n)), np.array([ev("kill", 1 - s, "victim_id") > 0 and any(e.get("cause") in ("water", "cliff", "out_of_bounds", "squished", "sudden_death") for e in E if e["type"] == "kill" and e.get("victim_id") == 1 - s)]), log


def count(rep: dict, winner: int | None):
    """-> (2 players, terms) in this round"""
    from allen_bot.stylepay import rows
    o, a, wh, c, W = rows(rep); true_rays(o, a, wh, c, W); o = np.concatenate([o, o[-1:]]); out = []; F = rep["frames"]
    at = [i for i, f in enumerate(F) if f["tick"] > 72 and f["players"][0]["alive"] and f["players"][1]["alive"]]; at.append(min(at[-1] + 1, len(F) - 1))  # the frames `rows` takes, and the one of the death
    parry = lambda i, s: np.array([any(e["type"] == "parry" and e.get("killer_id") == s for e in F[i].get("events", []))]); levers = [[(z["x"], z["y"]) for z in a.get("switches") or []]]
    for s in (0, 1):
        ev = Situations(1, wh[None], c[None], [W], start_s=0.0, levers=levers); W1 = T1 = 0.0
        for t in range(len(o)):
            w, x = ev.terms(o[t:t + 1, [s, 1 - s]], np.zeros(1, int), None, np.array([t == len(o) - 1 and winner == s]), parry(at[t], s), *saved_log(F, s, at[t], len(a.get("breakable_props") or []))); W1, T1 = W1 + w[0], T1 + x[0]
        out.append([W1[i] if j < 0 else T1[i, j] for i, j in IDX])
    return np.array(out)


def _one(j):
    won, s, rep, x = j; n = count(rep, x["winner_id"]); return won, n[s], n[1 - s], x["time"]


def main():
    from multiprocessing import get_context
    with get_context("spawn").Pool(6) as P: R = P.map(_one, list(rounds(sys.argv[1], sys.argv[2])), chunksize=1)
    A, B, L = (np.array(x) for x in ([r[1] for r in R if r[0]], [r[2] for r in R if r[0]], [r[1] for r in R if not r[0]])); both = np.concatenate([[r[1] for r in R], [r[2] for r in R]]); sd = both.std(0) + 0.05
    vs_bot, vs_lost = (A.mean(0) - B.mean(0)) / sd, (A.mean(0) - L.mean(0)) / sd; always = (A > B).mean(0) - (A < B).mean(0)
    print(f"{len(A)} won, {len(L)} lost; per round: won | the bot in those | lost")
    score = np.where(np.sign(vs_bot) == np.sign(vs_lost), np.sign(vs_bot) * np.minimum(np.abs(vs_bot), np.abs(vs_lost)), 0.0)
    for tag, order in (("MORE", np.argsort(-score)), ("LESS", np.argsort(score))):
        print(tag); [print(f"  {GRID[i]:24s} {A[:, i].mean():6.2f} | {B[:, i].mean():6.2f} | {L[:, i].mean():6.2f}   in all won {abs(always[i]) == 1}") for i in order[:22] if score[i]]
    if len(sys.argv) > 3: json.dump({"terms": GRID, "score": score.tolist(), "always": always.tolist(), "won": A.tolist(), "bot": B.tolist(), "lost": L.tolist()}, open(sys.argv[3], "w"))


if __name__ == "__main__":
    main()
