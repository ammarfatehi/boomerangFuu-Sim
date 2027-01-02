#!/usr/bin/env python3
"""Post-tournament recap: play every primary bot against every other in the sim, collect stats and clips.

    python scripts/party_recap.py --list party.txt                     # stats + clips -> replays/recap/<date>/
    python scripts/party_recap.py --list party.txt --rounds 60 --workers 12
    python scripts/party_recap_deck.py replays/recap/<date>             # then build the slide deck

Uses the bots that scripts/party_sync.py staged in submissions/ (it stages them itself if needed).
Writes, under --out:
  stats.json   per-bot facts (owner, approach hints, parameter count, model size, lines of code, deps),
               latency (median/p95/p99/max ms), duel win-rate grid, FFA results, style stats, records;
  clips/*.json Replay JSON v1 files for each bot's highlight and blooper rounds (the viewer plays them).
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import datetime as dt
import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # many workers in parallel; latency is measured separately anyway

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HZ = 60
DUEL_ARENAS = ["rooms", "maze", "enclosed", "square", "temple", "pinball"]
FFA_ARENAS = ["big_raft", "temple", "rooms", "square"]
MAX_TICKS = 60 * HZ
STAT_NAMES = ("kills", "self_kills", "deaths", "hazard_deaths", "sd_deaths", "boom_deaths", "slash_deaths",
              "explosion_deaths", "parries", "shield_breaks", "pickups", "falls_saved", "throws", "dashes", "slashes")


# ---------------------------------------------------------------------------- static facts
def count_params_file(p: Path) -> int:
    try:
        suf = p.suffix.lower()
        if suf == ".npz":
            with np.load(p) as z:
                return int(sum(z[k].size for k in z.files if z[k].dtype.kind == "f"))
        if suf == ".onnx":
            try:
                import onnx
                m = onnx.load(str(p))
                return int(sum(int(np.prod(t.dims)) for t in m.graph.initializer))
            except Exception:  # noqa: BLE001 - no onnx package: estimate from float32 bytes
                return p.stat().st_size // 4
        if suf in (".pt", ".pth", ".ts"):
            import torch
            try:
                obj = torch.jit.load(str(p), map_location="cpu")
                return int(sum(t.numel() for t in obj.parameters()))
            except Exception:  # noqa: BLE001
                obj = torch.load(str(p), map_location="cpu", weights_only=False)
            if hasattr(obj, "parameters"):
                return int(sum(t.numel() for t in obj.parameters()))
            sd = obj.get("state_dict", obj.get("model", obj)) if isinstance(obj, dict) else {}
            return int(sum(v.numel() for v in sd.values() if hasattr(v, "numel") and v.is_floating_point()))
    except Exception:  # noqa: BLE001
        return 0
    return 0


def count_params_live(agent: Any) -> int:
    """Float weights reachable from the loaded bot (numpy arrays, torch modules), depth-limited."""
    seen: set[int] = set()
    total = 0

    def walk(o: Any, depth: int) -> None:
        nonlocal total
        if id(o) in seen or depth > 4:
            return
        seen.add(id(o))
        if isinstance(o, np.ndarray):
            if o.dtype.kind == "f" and o.ndim >= 2 and o.size >= 16:  # weight matrices, not constants
                total += int(o.size)
            return
        mod = type(o).__module__ or ""
        if mod.startswith("torch") and hasattr(o, "parameters"):
            total += int(sum(t.numel() for t in o.parameters()))
            return
        if isinstance(o, dict):
            for v in o.values():
                walk(v, depth + 1)
        elif isinstance(o, (list, tuple)):
            for v in o[:2000]:
                walk(v, depth + 1)
        elif hasattr(o, "__dict__") and not isinstance(o, type) and not mod.startswith(("numpy", "builtins")):
            for v in vars(o).values():
                walk(v, depth + 1)

    walk(agent, 0)
    return total


def folder_facts(folder: Path) -> dict[str, Any]:
    py = [p for p in folder.rglob("*.py") if "__pycache__" not in p.parts]
    loc = 0
    imports: set[str] = set()
    for p in py:
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        loc += sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))
        try:
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.Import):
                    imports |= {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    imports.add(node.module.split(".")[0])
        except SyntaxError:
            pass
    local = {p.stem for p in py} | {p.name for p in folder.rglob("*") if p.is_dir()}
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    models = [p for p in folder.rglob("*") if p.suffix.lower() in (".npz", ".onnx", ".pt", ".pth", ".ts")]
    return {
        "py_files": len(py),
        "loc": loc,
        "deps": sorted(i for i in imports if i not in stdlib and i not in local and i != "__future__"),
        "model_files": [str(p.relative_to(folder)).replace("\\", "/") for p in models],
        "model_bytes": int(sum(p.stat().st_size for p in models)),
        "file_params": int(sum(count_params_file(p) for p in models)),
        "folder_bytes": int(sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())),
    }


# ---------------------------------------------------------------------------- bot loading (per process)
_BOTS: dict[str, Any] = {}


def load_bot(entry: dict[str, str]) -> Any:
    if entry["name"] not in _BOTS:
        if entry["path"] not in sys.path:
            sys.path.append(entry["path"])
        from training.agents import load_agent
        _BOTS[entry["name"]] = load_agent(entry["spec"])
    return _BOTS[entry["name"]]


# ---------------------------------------------------------------------------- one round
def play_round(entries: list[dict], arena: str, seed: int, keep_replay: bool) -> dict[str, Any]:
    from bfu_sim.env import BoomerangFuEnv
    from tournament.backends import _clean_action, _reset_agent
    from training.agents import agent_obs_version
    from training.map_info import call_round_start, wants_map_state

    agents = [load_bot(e) for e in entries]
    n = len(agents)
    env = BoomerangFuEnv(arena_id=arena, active_players=n, combat_delay_at_start_s=1.2)
    obs, _ = env.reset(seed=seed, options={"arena_id": arena, "active_players": n, "record_replay": keep_replay,
                                           "spawn_jitter": 1.5})
    map_info = env.get_map_info()
    rng = np.random.default_rng(seed + 17)
    for a in agents:
        _reset_agent(a, int(rng.integers(0, 2**31 - 1)))
        call_round_start(a, map_info)

    lat: list[list[float]] = [[] for _ in range(n)]
    stats = np.zeros((n, len(STAT_NAMES)), np.int64)
    alive_t = [0] * n
    idle_t = [0] * n
    idle_run = [0] * n
    idle_max = [0] * n
    dist = [0.0] * n
    near_sum = [0.0] * n
    near_cnt = [0] * n
    charge_run = [0] * n
    charges: list[list[int]] = [[] for _ in range(n)]
    first_kill_tick = [None] * n
    death_cause: list[str | None] = [None] * n
    killed_by: list[int | None] = [None] * n
    winner = None
    ticks = 0
    while env.agents and ticks < MAX_TICKS:
        need = any(wants_map_state(a) for a in agents)
        ms = env.get_map_state(map_info) if need else None
        by_v: dict[int, Any] = {}
        acts = {}
        for s, a in enumerate(agents):
            aid = f"player_{s}"
            if aid not in env.agents:
                continue
            o = obs[aid]
            v = agent_obs_version(a)
            if v != 1:
                by_v.setdefault(v, env.get_observations_version(v))
                o = by_v[v][aid]
            t0 = time.perf_counter()
            if ms is not None and wants_map_state(a):
                a.observe_map(ms)
            acts[aid] = _clean_action(a.act(np.asarray(o, np.float32)))
            lat[s].append((time.perf_counter() - t0) * 1e3)
        obs, _, terms, truncs, infos = env.step(acts)
        ticks += 1
        for aid, info in infos.items():
            s = int(aid.split("_")[1])
            stats[s] += np.asarray(info["tick_stats"], np.int64)
            if info.get("winner_id") is not None:
                winner = int(info["winner_id"])
        snap = env.get_snapshot()
        players = {int(p["id"]): p for p in snap["players"] if int(p["id"]) < n}
        for ev in snap.get("events", []):
            if ev.get("type") == "kill" and isinstance(ev.get("victim_id"), int) and ev["victim_id"] < n:
                death_cause[ev["victim_id"]] = ev.get("cause")
                k = ev.get("killer_id")
                killed_by[ev["victim_id"]] = k if isinstance(k, int) else None
                if isinstance(k, int) and k < n and k != ev["victim_id"] and first_kill_tick[k] is None:
                    first_kill_tick[k] = ticks
        for s, p in players.items():
            if not p.get("alive") or p.get("spawning"):
                continue
            alive_t[s] += 1
            sp = math.hypot(p["vx"], p["vy"])
            dist[s] += sp / HZ
            if sp < 0.5:
                idle_run[s] += 1
                idle_t[s] += 1
                idle_max[s] = max(idle_max[s], idle_run[s])
            else:
                idle_run[s] = 0
            if p.get("charging") or p.get("is_aiming"):
                charge_run[s] += 1
            elif charge_run[s]:
                charges[s].append(charge_run[s])
                charge_run[s] = 0
            others = [q for t, q in players.items() if t != s and q.get("alive")]
            if others:
                near_sum[s] += min(math.hypot(q["x"] - p["x"], q["y"] - p["y"]) for q in others)
                near_cnt[s] += 1
        if all(terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents[:n]):
            break
    for s in range(n):
        if charge_run[s]:
            charges[s].append(charge_run[s])
    alive_end = [bool(players.get(s, {}).get("alive")) for s in range(n)]
    if winner is None and sum(alive_end) == 1:
        winner = alive_end.index(True)
    out = {
        "arena": arena, "seed": seed, "names": [e["name"] for e in entries], "winner": winner, "ticks": ticks,
        "timeout": ticks >= MAX_TICKS,
        "seats": [{
            "stats": dict(zip(STAT_NAMES, map(int, stats[s]))), "lat": lat[s], "alive_t": alive_t[s],
            "idle_t": idle_t[s], "idle_max": idle_max[s], "dist": dist[s],
            "near_sum": near_sum[s], "near_cnt": near_cnt[s], "charges": charges[s],
            "first_kill_tick": first_kill_tick[s], "death_cause": death_cause[s], "killed_by": killed_by[s],
        } for s in range(n)],
    }
    if keep_replay:
        out["replay"] = env.get_replay_dict()
    env.close()
    return out


def job(args: tuple[list[dict], str, int]) -> dict[str, Any]:
    entries, arena, seed = args
    try:
        return play_round(entries, arena, seed, keep_replay=True)
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-1500:],
                "names": [e["name"] for e in entries], "arena": arena, "seed": seed}


# ---------------------------------------------------------------------------- aggregation
class Agg:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.lat = {n: [] for n in names}
        self.tot = {n: dict.fromkeys(STAT_NAMES, 0) for n in names}
        self.extra = {n: {"rounds": 0, "wins": 0, "alive_t": 0, "idle_t": 0, "idle_max": 0, "dist": 0.0,
                          "near_sum": 0.0, "near_cnt": 0, "charges": [], "first_kill": [], "death_causes": {},
                          "killed_by": {}, "kill_causes": {}, "timeouts": 0} for n in names}
        self.duel = {a: {b: [0, 0] for b in names if b != a} for a in names}  # wins, games
        self.duel_maps = {n: {} for n in names}
        self.ffa = {n: {"rounds": 0, "wins": 0, "kills": 0} for n in names}
        self.clips: dict[str, dict[str, tuple[float, dict]]] = {n: {} for n in names}
        self.errors: list[dict] = []

    def add(self, r: dict, mode: str) -> None:
        if "error" in r:
            self.errors.append(r)
            return
        rep = r.pop("replay", None)
        n = len(r["names"])
        for s, name in enumerate(r["names"]):
            st = r["seats"][s]
            self.lat[name] += st["lat"]
            for k, v in st["stats"].items():
                self.tot[name][k] += v
            ex = self.extra[name]
            ex["rounds"] += 1
            won = r["winner"] == s
            ex["wins"] += won
            ex["timeouts"] += r["timeout"]
            for k in ("alive_t", "idle_t", "dist", "near_sum", "near_cnt"):
                ex[k] += st[k]
            ex["idle_max"] = max(ex["idle_max"], st["idle_max"])
            ex["charges"] += st["charges"]
            if st["first_kill_tick"] is not None:
                ex["first_kill"].append(st["first_kill_tick"])
            if st["death_cause"]:
                c = st["death_cause"]
                if st["killed_by"] == s:
                    c = "self:" + c
                ex["death_causes"][c] = ex["death_causes"].get(c, 0) + 1
            kb = st["killed_by"]
            if isinstance(kb, int) and kb != s and kb < n:
                ex["killed_by"][r["names"][kb]] = ex["killed_by"].get(r["names"][kb], 0) + 1
                kc = self.extra[r["names"][kb]]["kill_causes"]
                kc[st["death_cause"] or "?"] = kc.get(st["death_cause"] or "?", 0) + 1
            if mode == "duel":
                other = r["names"][1 - s]
                self.duel[name][other][1] += 1
                self.duel[name][other][0] += won
                m = self.duel_maps[name].setdefault(r["arena"], [0, 0])
                m[0] += won
                m[1] += 1
            else:
                f = self.ffa[name]
                f["rounds"] += 1
                f["wins"] += won
                f["kills"] += st["stats"]["kills"]
            # clip candidates: one highlight, one blooper per bot
            if rep is not None:
                kills = st["stats"]["kills"]
                hi = kills * 10 + min(r["ticks"], 20 * HZ) / (2 * HZ) if (won and kills) else None
                self_k = st["stats"]["self_kills"] + (st["death_cause"] in ("water", "hazard", "fall") and st["killed_by"] in (None, s))
                lo = None
                if self_k:
                    lo = 50 - r["ticks"] / 600  # quick self-own
                elif st["idle_max"] > 5 * HZ:
                    lo = st["idle_max"] / HZ
                elif max(st["charges"] or [0]) > 4 * HZ:
                    lo = max(st["charges"]) / HZ / 2
                meta = {**{k: r[k] for k in ("arena", "seed", "names", "winner", "ticks")}, "seat": s,
                        "kills": kills, "self_kill": bool(self_k), "idle_max_s": round(st["idle_max"] / HZ, 1),
                        "max_charge_s": round(max(st["charges"] or [0]) / HZ, 1), "mode": mode}
                for kind, score in (("highlight", hi), ("blooper", lo)):
                    if score is not None and score > self.clips[name].get(kind, (-1e9, None))[0]:
                        self.clips[name][kind] = (score, {"meta": meta, "replay": rep})

    def summary(self) -> dict[str, Any]:
        out = {}
        for n in self.names:
            lat = np.asarray(self.lat[n] or [0.0])
            ex, t = self.extra[n], self.tot[n]
            dg = sum(g for _, g in self.duel[n].values())
            dw = sum(w for w, _ in self.duel[n].values())
            ch = np.asarray(ex["charges"] or [0]) / HZ
            fk = np.asarray(ex["first_kill"] or [np.nan]) / HZ
            rounds = max(ex["rounds"], 1)
            out[n] = {
                "latency_ms": {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95)),
                               "p99": float(np.percentile(lat, 99)), "max": float(lat.max()),
                               "mean": float(lat.mean()), "ticks": int(lat.size)},
                "duel": {"wins": dw, "games": dg, "win_rate": dw / dg if dg else None,
                         "by_map": {k: v[0] / v[1] for k, v in self.duel_maps[n].items() if v[1]}},
                "ffa": {**self.ffa[n], "win_rate": (self.ffa[n]["wins"] / self.ffa[n]["rounds"]) if self.ffa[n]["rounds"] else None},
                "per_round": {k: v / rounds for k, v in t.items()},
                "totals": t,
                "rounds": ex["rounds"],
                "timeouts": ex["timeouts"],
                "kill_causes": ex["kill_causes"],
                "idle_frac": ex["idle_t"] / max(ex["alive_t"], 1),
                "longest_idle_s": ex["idle_max"] / HZ,
                "speed_units_s": ex["dist"] / max(ex["alive_t"] / HZ, 1e-9),
                "avg_enemy_dist": ex["near_sum"] / max(ex["near_cnt"], 1),
                "charge_s": {"median": float(np.median(ch)), "max": float(ch.max())},
                "first_kill_s_median": None if np.all(np.isnan(fk)) else float(np.nanmedian(fk)),
                "death_causes": ex["death_causes"],
                "nemesis": max(ex["killed_by"], key=ex["killed_by"].get) if ex["killed_by"] else None,
                "killed_by": ex["killed_by"],
            }
        grid = {a: {b: (w / g if g else None) for b, (w, g) in row.items()} for a, row in self.duel.items()}
        return {"bots": out, "duel_grid": grid, "duel_games": {a: {b: g for b, (_, g) in row.items()} for a, row in self.duel.items()},
                "rating": bradley_terry(self.duel), "errors": self.errors[:20], "n_errors": len(self.errors)}


def bradley_terry(duel: dict[str, dict[str, list[int]]], iters: int = 200) -> dict[str, float]:
    """Elo-scale ratings from the duel win counts (Bradley-Terry, MM updates, 0.5-win prior per pair)."""
    names = list(duel)
    if len(names) < 2:
        return dict.fromkeys(names, 1500.0)
    p = dict.fromkeys(names, 1.0)
    for _ in range(iters):
        newp = {}
        for i in names:
            w = sum(duel[i][j][0] + 0.5 for j in duel[i])
            d = sum((duel[i][j][1] + 1) / (p[i] + p[j]) for j in duel[i])
            newp[i] = w / d if d else p[i]
        g = math.exp(sum(math.log(v) for v in newp.values()) / len(newp))
        p = {k: v / g for k, v in newp.items()}
    return {k: round(1500 + 400 * math.log10(v), 1) for k, v in p.items()}


# ---------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, type=Path, help="same list file as party_sync.py")
    ap.add_argument("--out", type=Path, default=ROOT / "replays" / "recap" / dt.date.today().isoformat())
    ap.add_argument("--rounds", type=int, default=40, help="duel rounds per pair (both seats, all duel maps)")
    ap.add_argument("--ffa-rounds", type=int, default=24)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--seed", type=int, default=20261220)
    a = ap.parse_args()

    from scripts.party_sync import read_list, stage
    from tournament.submissions import find_submissions
    primaries = read_list(a.list)
    staged = stage(primaries)
    found, problems = find_submissions(ROOT / "submissions")
    by_folder = {Path(e["path"]).name: e for e in found}
    entries, facts = [], {}
    for p, folder in staged:
        e = by_folder.get(folder.name)
        if e is None:
            print(f"skipping {p}: not loadable ({problems})")
            continue
        e = {**e, "owner": p.split("/")[0], "entry": p}
        entries.append(e)
        f = folder_facts(folder)
        t0 = time.perf_counter()
        try:
            bot = load_bot(e)
            f["load_s"] = time.perf_counter() - t0
            f["live_params"] = count_params_live(bot)
            f["obs_version"] = int(getattr(bot, "obs_version", 1))
            f["class"] = type(bot).__name__
            f["uses_map_state"] = callable(getattr(bot, "observe_map", None))
        except Exception as exc:  # noqa: BLE001
            f["load_error"] = f"{type(exc).__name__}: {exc}"
        f["params"] = max(f.get("file_params", 0), f.get("live_params", 0))
        f["owner"], f["entry"] = e["owner"], p
        facts[e["name"]] = f
        print(f"  {p}: {f['params']:,} params, {f['loc']} LOC, deps {f['deps']}, load {f.get('load_s', 0):.2f}s")
    if len(entries) < 2:
        sys.exit("need at least 2 loadable bots")

    # Latency: a quiet single-process pass (the parallel games below share the CPU and would inflate it).
    print("measuring latency (one quiet pass per bot) ...", flush=True)
    # Three interleaved trials per bot; each statistic is the median over trials, so a burst of
    # background load during one trial doesn't decide anyone's p99.
    trials: dict[str, list[list[float]]] = {e["name"]: [] for e in entries}
    chaser = {"name": "_chaser", "spec": "bot:chaser", "path": str(ROOT)}
    for trial in range(3):
        for e in entries:
            lat: list[float] = []
            for k, arena in enumerate(("rooms", "temple", "maze")):
                r = play_round([e, chaser], arena, a.seed + k, keep_replay=False)
                lat += r["seats"][0]["lat"]
            trials[e["name"]].append(lat)

    rng = random.Random(a.seed)
    jobs: list[tuple[str, tuple]] = []
    for x, y in itertools.combinations(entries, 2):
        for k in range(a.rounds):
            seats = [x, y] if k % 2 == 0 else [y, x]
            jobs.append(("duel", (seats, DUEL_ARENAS[(k // 2) % len(DUEL_ARENAS)], rng.randrange(2**31))))
    if len(entries) >= 3:
        for k in range(a.ffa_rounds):
            seats = rng.sample(entries, min(6, len(entries)))
            jobs.append(("ffa", (seats, FFA_ARENAS[k % len(FFA_ARENAS)], rng.randrange(2**31))))
    names = [e["name"] for e in entries]
    agg = Agg(names)
    t0 = time.time()
    print(f"playing {len(jobs)} rounds on {a.workers} workers ...", flush=True)
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(job, j): mode for mode, j in jobs}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            agg.add(fut.result(), futs[fut])
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)

    out = a.out
    (out / "clips").mkdir(parents=True, exist_ok=True)
    summary = agg.summary()
    clips = {}
    for n in names:
        clips[n] = {}
        for kind, (_, c) in agg.clips[n].items():
            fn = f"{n}_{kind}.json".replace(" ", "_")
            (out / "clips" / fn).write_text(json.dumps(c["replay"], separators=(",", ":")), encoding="utf-8")
            clips[n][kind] = {**c["meta"], "file": f"clips/{fn}"}
    for n in names:
        summary["bots"][n].update(facts[n])
        per = [np.asarray(t) for t in trials[n]]
        med = lambda f, per=per: float(np.median([f(q) for q in per]))
        summary["bots"][n]["latency_ms"] = {"median": med(np.median), "p95": med(lambda q: np.percentile(q, 95)),
                                            "p99": med(lambda q: np.percentile(q, 99)), "max": med(np.max),
                                            "mean": med(np.mean), "ticks": int(sum(q.size for q in per))}
        summary["bots"][n]["clips"] = clips[n]
    summary["meta"] = {"date": dt.date.today().isoformat(), "duel_rounds_per_pair": a.rounds,
                       "ffa_rounds": a.ffa_rounds if len(entries) >= 3 else 0, "duel_arenas": DUEL_ARENAS,
                       "ffa_arenas": FFA_ARENAS, "seconds": round(time.time() - t0, 1),
                       "order": names, "owners": {n: facts[n]["owner"] for n in names}}
    (out / "stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\nwrote {out / 'stats.json'} and {sum(len(v) for v in clips.values())} clips "
          f"({summary['n_errors']} errored rounds)")
    for n in sorted(names, key=lambda k: -summary["rating"][k]):
        b = summary["bots"][n]
        print(f"  {summary['rating'][n]:7.1f}  {n:28s} duel {b['duel']['win_rate'] or 0:.0%}  "
              f"p99 {b['latency_ms']['p99']:.2f} ms  params {b['params']:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
