"""Mickbot loss loop: find a lost duel round, replay it, ask whether it was survivable, pin it as a scenario.

Runs on the frozen release sim through the same loop as tournament.backends.SimBackend (event settings:
rooms / maze / enclosed, no powerups, 1.2 s combat delay, spawn jitter 1.5, 5400 tick cap).

    python -m allen_bot.mick_loop find juker --start 0 --n 200 --procs 6   # stop at the first loss
    python -m allen_bot.mick_loop bench --n 60 --procs 6                   # fixed-seed win rates, all opponents
    python -m allen_bot.mick_loop triage juker 17                          # replay + survivability search
    python -m allen_bot.mick_loop pin juker 17 --cut 40 --name parry_late  # write a regression scenario

One (opponent, seed) pair fixes arena, seats and spawns, and every bot here is deterministic, so a loss
replays exactly. Scenarios (allen_bot/mick_scenarios/*.npz) store both seats' actions: the test replays
them up to a cut tick with MickBot shadowing (so its cooldown tracking is right), then lets MickBot play
live against the opponent's logged actions and checks the outcome. See test_mick_scenarios.py.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

ARENAS = ("rooms", "maze", "enclosed")
MAX_TICKS = 5400
SCEN_DIR = Path(__file__).resolve().parent / "mick_scenarios"
TRIAGED = Path(__file__).resolve().parent / "mick_scenarios" / "triaged.json"
LOSS_DIR = SCEN_DIR / "_losses"  # raw loss records (kept local): pin from these after the fix changes the replay
DEFAULT_OPPS = ("juker", "d72", "d71", "d66", "juke", "jukehyb", "r5", "aimbot")
LO = np.array([-1, -1, 0, 0, 0], np.float32)


# ------------------------------------------------------------------ bots
def _registry() -> dict:
    p = Path(os.environ.get("BFU_BOTS", Path.home() / ".bfu" / "bots.json"))
    return {b["id"]: b for b in json.loads(p.read_text())["bots"]} if p.exists() else {}


def make_bot(bot_id: str):
    if bot_id == "mick":
        from allen_bot.mickbot import MickBot
        return MickBot(**json.loads(os.environ.get("MICK_KW", "{}")))  # MICK_KW: try a variant without editing code
    if bot_id == "aimbot":
        from allen_bot.aimbot import AimBot
        from allen_bot.features import adapt_obs_277

        class _Aim:
            obs_version = 2

            def __init__(self):
                self.b = AimBot(skill=1.0, seed=0)
                self.wh = np.array([[32, 32]], np.float32)

            def reset(self, seed=None):
                self.b.reset()

            def on_round_start(self, mi):
                self.wh = np.array([mi["size"]], np.float32)

            def act(self, o):
                return self.b.act(adapt_obs_277(o[None], self.wh), self.wh)[0]
        return _Aim()
    if bot_id.startswith("commit:"):  # whiffing-committer MickBot variants (allen_bot/committers.py)
        from allen_bot.committers import make
        return make(bot_id)
    e = _registry().get(bot_id)
    if e is None:
        raise KeyError(f"unknown bot {bot_id!r} (not in ~/.bfu/bots.json)")
    path, cls = e["spec"].rsplit(":", 1)
    if e.get("path") and e["path"] not in sys.path:
        sys.path.append(e["path"])
    name = "bfu_reg_" + hashlib.md5(path.encode()).hexdigest()[:8]
    mod = sys.modules.get(name)
    if mod is None:
        rel = Path(path).resolve()
        root = Path(e.get("path", rel.parent)).resolve()
        try:  # import as a package module when it lives under the bot's root (relative imports work)
            modname = ".".join(rel.relative_to(root).with_suffix("").parts)
            mod = importlib.import_module(modname)
        except Exception:
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
    return getattr(mod, cls)(**e.get("kwargs", {}))


def _reset(a, seed):
    try:
        a.reset(seed=seed)
    except TypeError:
        a.reset()


# ------------------------------------------------------------------ one round
def layout(seed: int) -> tuple[str, int]:
    """Arena and Mickbot's seat for a seed."""
    rng = np.random.default_rng(seed)
    return ARENAS[int(rng.integers(len(ARENAS)))], int(rng.integers(2))


class Round:
    """A duel round stepped tick by tick. Seats without a live agent take actions from `script`."""

    def __init__(self, seed: int, agents: dict[int, object], script: np.ndarray | None = None, arena: str | None = None):
        from bfu_sim.env import BoomerangFuEnv
        from tournament.backends import call_round_start, wants_map_state

        self._wants = wants_map_state
        self.seed = seed
        self.arena, self.seat = layout(seed)
        if arena is not None:  # match mode: the caller picks the arena and seats
            self.arena = arena
        self.env = BoomerangFuEnv(arena_id=self.arena, active_players=2, powerups_enabled=False,
                                  combat_delay_at_start_s=1.2)
        self.env.reset(seed=seed, options={"arena_id": self.arena, "active_players": 2, "powerups_enabled": False,
                                           "spawn_jitter": 1.5})
        self.mi = self.env.get_map_info()
        rng = np.random.default_rng(seed + 17)
        self.agents = dict(agents)
        for s in (0, 1):
            sd = int(rng.integers(0, 2**31 - 1))
            if s in self.agents:
                _reset(self.agents[s], sd)
                call_round_start(self.agents[s], self.mi)
        self.script = script
        self.t = 0
        self.alive = [True, True]
        self.winner = None
        self.kills: list[tuple[int, int, int, str]] = []  # (tick, killer, victim, cause)
        self.done = False
        self.log: list[np.ndarray] = []
        self.obs = None

    def acts(self, override: dict[int, np.ndarray] | None = None, think: bool = True) -> np.ndarray:
        """Actions for this tick: live agents think (unless think=False), scripted seats read the log,
        `override` replaces a seat's action after its agent thought (shadow mode)."""
        env = self.env
        ob2 = env.get_observations_version(2)
        ms = None
        out = np.zeros((2, 5), np.float32)
        for s in (0, 1):
            aid = f"player_{s}"
            if self.script is not None and self.t < len(self.script):
                out[s] = self.script[self.t, s]
            a = self.agents.get(s)
            if a is not None and think and aid in env.agents:
                if self._wants(a):
                    ms = ms if ms is not None else env.get_map_state(self.mi)
                    a.observe_map(ms)
                out[s] = np.clip(np.nan_to_num(np.asarray(a.act(np.asarray(ob2[aid], np.float32)), np.float32)), LO, 1)
            if override and s in override:
                out[s] = override[s]
        self.obs = ob2
        return out

    def step(self, acts: np.ndarray) -> None:
        env = self.env
        self.log.append(acts.copy())
        _, _, terms, truncs, infos = env.step({f"player_{s}": acts[s] for s in (0, 1) if f"player_{s}" in env.agents})
        self.t += 1
        snap = env.get_snapshot()
        for ev in snap.get("events", []):
            if ev.get("type") == "kill":
                self.kills.append((self.t, ev.get("killer_id"), ev.get("victim_id"), str(ev.get("cause"))))
        for p in snap.get("players", []):
            pid = int(p.get("id", -1))
            if 0 <= pid < 2 and not p.get("alive", False):
                self.alive[pid] = False
        for info in infos.values():
            if isinstance(info, dict) and info.get("winner_id") is not None:
                self.winner = int(info["winner_id"])
        if not env.agents or self.t >= MAX_TICKS or all(
                terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents[:2]):
            self.done = True
            if self.winner is None and sum(self.alive) == 1:
                self.winner = self.alive.index(True)

    def state_hash(self) -> str:
        snap = self.env.get_snapshot()
        v = [(round(float(p["x"]), 3), round(float(p["y"]), 3), bool(p.get("alive", False))) for p in snap["players"][:2]]
        v += [(round(float(b["x"]), 3), round(float(b["y"]), 3)) for b in snap.get("boomerangs", [])]
        return hashlib.md5(repr(v).encode()).hexdigest()[:12]

    def outcome(self) -> str:
        if self.winner == self.seat:
            return "win"
        if self.winner is None:
            return "draw"
        return "loss"


def play(opp: str, seed: int, trace: bool = False) -> dict:
    arena, seat = layout(seed)
    mick = make_bot("mick")
    r = Round(seed, {seat: mick, 1 - seat: make_bot(opp)})
    why = []
    while not r.done:
        a = r.acts()
        if trace:
            why.append(getattr(mick, "why", ""))
        r.step(a)
    death = next((k for k in r.kills if k[2] == seat), None)
    return dict(opp=opp, seed=seed, arena=arena, seat=seat, outcome=r.outcome(), ticks=r.t,
                cause=death[3] if death else None, death_tick=death[0] if death else None,
                mick_kills=sum(1 for k in r.kills if k[1] == seat and k[2] != seat),
                actions=np.asarray(r.log, np.float32) if trace else None, why=why if trace else None)


def play_match(job) -> dict:
    """A duel match as the tournament runs it (runner.play_match): one arena, the same two bot instances for every
    round (so a bot that adapts over a match, like BPR+, gets to), seats swapped each round, first to 3 round wins,
    at most 9 rounds. -> round wins and who took the match."""
    opp, seed, *rest = job
    hero = rest[0] if rest else "mick"  # the bot whose results are reported under "mick"
    arena, _ = layout(seed)
    bots = {"mick": make_bot(hero), "opp": make_bot(opp)}
    w = {"mick": 0, "opp": 0}
    rows = []
    for k in range(9):
        seat = k % 2
        r = Round(seed + 1009 * k, {seat: bots["mick"], 1 - seat: bots["opp"]}, arena=arena)
        r.seat = seat
        while not r.done:
            r.step(r.acts())
        out = r.outcome()
        rows.append(out)
        if out != "draw":
            w["mick" if out == "win" else "opp"] += 1
        if max(w.values()) >= 3:
            break
    return dict(opp=opp, seed=seed, arena=arena, rounds=rows, mick=w["mick"], opp_w=w["opp"],
                match="win" if w["mick"] > w["opp"] else "loss" if w["opp"] > w["mick"] else "draw")


def save_loss(rec: dict) -> Path:
    LOSS_DIR.mkdir(parents=True, exist_ok=True)
    p = LOSS_DIR / f"{rec['opp']}_{rec['seed']}.npz"
    meta = {k: v for k, v in rec.items() if k not in ("actions", "why")}
    np.savez_compressed(p, meta=json.dumps(meta), actions=rec["actions"].astype(np.float32), why=np.array(rec["why"], dtype=str))
    return p


def load_loss(opp: str, seed: int) -> dict:
    """The saved record of a loss, or a fresh replay when none was saved."""
    p = LOSS_DIR / f"{opp}_{seed}.npz"
    if not p.exists():
        return play(opp, seed, trace=True)
    z = np.load(p, allow_pickle=False)
    rec = json.loads(str(z["meta"]))
    rec["actions"], rec["why"] = z["actions"], [str(w) for w in z["why"]]
    return rec


def _play_job(a):
    try:
        return play(*a)
    except Exception as e:  # a broken opponent must not hide the rest of the run
        return dict(opp=a[0], seed=a[1], outcome="error", err=repr(e))


# ------------------------------------------------------------------ replay / shadow
def shadow_to(rec: dict, cut: int) -> tuple[Round, object]:
    """Replay the logged round to tick `cut` with a fresh MickBot thinking on every tick (its own outputs
    are discarded for the logged ones). Returns the round and that MickBot, ready to play live."""
    mick = make_bot("mick")
    r = Round(rec["seed"], {rec["seat"]: mick}, script=rec["actions"])
    while r.t < cut and not r.done:
        a = r.acts(override={rec["seat"]: rec["actions"][r.t, rec["seat"]]})
        r.step(a)
    return r, mick


def run_scenario(sc: dict) -> dict:
    """Play a pinned scenario: shadow to the cut, then MickBot live vs the opponent's logged actions."""
    r, mick = shadow_to(sc, int(sc["cut"]))
    stale = sc.get("hash") is not None and r.state_hash() != sc["hash"]
    seat, until = sc["seat"], int(sc["until"])
    why = []
    while r.t < until and not r.done:
        a = r.acts()
        why.append((r.t, getattr(mick, "why", ""), a[seat].round(2).tolist()))
        r.step(a)
    return dict(alive=r.alive[seat], opp_alive=r.alive[1 - seat], t=r.t, stale=stale, why=why, kills=r.kills)


def check_scenario(sc: dict, res: dict) -> str | None:
    exp = sc.get("expect", "alive")
    if exp == "alive" and not res["alive"]:
        return f"mickbot died at tick {res['kills'][-1][0] if res['kills'] else '?'}"
    if exp == "kill" and (res["opp_alive"] or not res["alive"]):
        return "mickbot did not get the kill" if res["alive"] else "mickbot died"
    return None


def load_scenario(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    sc = json.loads(str(z["meta"]))
    sc["actions"] = z["actions"]
    sc["path"] = str(path)
    return sc


def save_scenario(name: str, rec: dict, cut: int, until: int, expect: str, note: str) -> Path:
    r, _ = shadow_to(rec, cut)
    meta = dict(name=name, opp=rec["opp"], seed=rec["seed"], arena=rec["arena"], seat=rec["seat"], cut=cut,
                until=until, expect=expect, note=note, hash=r.state_hash())
    acts = rec["actions"]
    if len(acts) < until:  # the round ended at the death: the opponent keeps its last stick, no buttons
        pad = np.repeat(acts[-1:], until - len(acts), axis=0)
        pad[:, :, 2:] = 0
        acts = np.concatenate([acts, pad])
    SCEN_DIR.mkdir(exist_ok=True)
    p = SCEN_DIR / f"{name}.npz"
    np.savez_compressed(p, meta=json.dumps(meta), actions=acts[:until].astype(np.float32))
    return p


# ------------------------------------------------------------------ triage
DIRS = [(0.0, 0.0)] + [(float(np.cos(a)), float(np.sin(a))) for a in np.arange(8) * np.pi / 4]


def _try(rec: dict, t0: int, plan: np.ndarray, until: int) -> bool:
    """Logged actions to t0, then `plan` (rows of 5) for Mickbot, opponent stays on its log. Alive at `until`?"""
    seat = rec["seat"]
    acts = rec["actions"]
    r = Round(rec["seed"], {}, script=acts)
    while r.t < until and not r.done:
        a = r.acts(think=False)
        if r.t >= len(acts):
            a[1 - seat] = acts[-1, 1 - seat] * np.array([1, 1, 0, 0, 0], np.float32)
        if r.t >= t0:
            k = r.t - t0
            a[seat] = plan[min(k, len(plan) - 1)]
        r.step(a)
    return r.alive[seat]


def survivability(rec: dict, back=(8, 15, 25, 40, 60, 90), grace: int = 45) -> list[dict]:
    """Open-loop search: from `back` ticks before the death, hold one stick direction, optionally pressing
    slash or dash at the first tick (or slash a few ticks in). Reports which simple plans survive."""
    D = rec["death_tick"]
    until = D + grace
    seat = rec["seat"]
    out = []
    for b in back:
        t0 = max(D - b, 0)
        ok = []
        for di, (dx, dy) in enumerate(DIRS):
            for btn, name in ((None, "walk"), (4, "slash"), (3, "dash")):
                for delay in ((0,) if btn != 4 else (0, 3, 6, 10)):
                    if b - delay < 2:
                        continue
                    plan = np.tile(np.array([dx, dy, 0, 0, 0], np.float32), (b + grace, 1))
                    if btn is not None:
                        plan[delay, btn] = 1.0
                    if _try(rec, t0, plan, until):
                        ok.append((name, delay, di))
        out.append(dict(back=b, n_ok=len(ok), ok=ok))
    _ = seat
    return out


def describe(rec: dict, last: int = 45) -> str:
    """Text view of the ticks before the death: distance, flags, MickBot's rule and action."""
    D = rec["death_tick"] or rec["ticks"]
    seat = rec["seat"]
    mick = make_bot("mick")
    r = Round(rec["seed"], {seat: mick}, script=rec["actions"])
    lines = []
    while r.t < D and not r.done:
        a = r.acts(override={seat: rec["actions"][r.t, seat]})
        if r.t >= D - last:
            snap = r.env.get_snapshot()
            me, en = snap["players"][seat], snap["players"][1 - seat]
            d = float(np.hypot(me["x"] - en["x"], me["y"] - en["y"]))
            fl = lambda p: "".join(c for c, k in zip("SDsAh", ("slashing", "dashing", "stunned", "is_aiming", "boomerangs_held")) if p.get(k))
            discs = [(int(b["owner_id"]), b.get("state"), round(float(np.hypot(b["x"] - me["x"], b["y"] - me["y"])), 1))
                     for b in snap.get("boomerangs", [])]
            btn = lambda v: "".join(c for c, f in zip("TDS", v[2:5]) if f > 0.5)
            lines.append(f"t{r.t:5d} d={d:5.2f} me[{fl(me):4s}] cd={max(0.0, mick.my_ready - mick.t):.2f} "
                         f"en[{fl(en):4s}] why={getattr(mick, 'why', '')!s:14s} act=({a[seat][0]:+.1f},{a[seat][1]:+.1f}){btn(a[seat]):3s} "
                         f"en_act=({a[1 - seat][0]:+.1f},{a[1 - seat][1]:+.1f}){btn(a[1 - seat]):3s} discs={discs}")
        r.step(a)
    return "\n".join(lines)


def classify(job) -> dict:
    """One loss -> a row for clustering: MickBot's last rules, which guards cancelled a wanted slash, its
    cooldowns at death and how late a simple plan still survives."""
    opp, seed, search = job
    rec = play(opp, seed, trace=True)
    row = dict(opp=opp, seed=seed, arena=rec["arena"], outcome=rec["outcome"], cause=rec["cause"], D=rec["death_tick"])
    if rec["outcome"] != "loss" or not rec["death_tick"]:
        return row
    D, seat = rec["death_tick"], rec["seat"]
    mick = make_bot("mick")
    r = Round(seed, {seat: mick}, script=rec["actions"])
    whys, guards, pressed = [], {}, 0
    while r.t < D and not r.done:
        st0 = dict(mick.stats)
        a = r.acts()
        if r.t >= D - 20:
            whys.append(str(getattr(mick, "why", "")).split(".")[0])
            for k in ("aim_wait", "face_wait"):
                if mick.stats.get(k, 0) != st0.get(k, 0):
                    guards[k] = guards.get(k, 0) + 1
            pressed += int(a[seat][4] > 0.5)
        if r.t == D - 1:
            snap = r.env.get_snapshot()
            me, en = snap["players"][seat], snap["players"][1 - seat]
            row.update(d=round(float(np.hypot(me["x"] - en["x"], me["y"] - en["y"])), 2),
                       cd=round(max(0.0, mick.my_ready - mick.t), 2), locked=bool(mick.t - mick.my_dash_t < 0.6),
                       me_slashing=bool(me.get("slashing")), me_stunned=bool(me.get("stunned")),
                       me_armed=bool(me.get("boomerangs_held")), en_dashing=bool(en.get("dashing")))
        r.step(a)
    row.update(last=whys[-1] if whys else "", whys="".join(sorted(set(whys))), guards=guards, pressed=pressed)
    if search and rec["cause"] in ("slash", "boomerang"):
        sv = survivability(rec, back=(4, 8, 15, 25, 40))
        row["latest"] = next((x["back"] for x in sv if x["n_ok"]), None)  # latest point a simple plan still survives
        row["kinds"] = {x["back"]: sorted({k for k, _, _ in x["ok"]}) for x in sv if x["n_ok"]}
    return row


# ------------------------------------------------------------------ cli
def _pool(procs):
    from multiprocessing import Pool
    return Pool(procs)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find"); f.add_argument("opp"); f.add_argument("--start", type=int, default=0)
    f.add_argument("--n", type=int, default=200); f.add_argument("--procs", type=int, default=4)
    f.add_argument("--all", action="store_true", help="list every loss in the range instead of stopping at the first")
    b = sub.add_parser("bench"); b.add_argument("--opps", default=",".join(DEFAULT_OPPS)); b.add_argument("--n", type=int, default=60)
    b.add_argument("--procs", type=int, default=4); b.add_argument("--start", type=int, default=100000)
    m = sub.add_parser("match", help="whole matches (first to 3, same bot instances all match)")
    m.add_argument("--opps", default="bpr"); m.add_argument("--hero", default="mick"); m.add_argument("--n", type=int, default=40)
    m.add_argument("--procs", type=int, default=4); m.add_argument("--start", type=int, default=400000)
    t = sub.add_parser("triage"); t.add_argument("opp"); t.add_argument("seed", type=int); t.add_argument("--last", type=int, default=45)
    t.add_argument("--no-search", action="store_true")
    t.add_argument("--saved", action="store_true", help="use the saved loss record (an older MickBot) instead of replaying now")
    p = sub.add_parser("pin"); p.add_argument("opp"); p.add_argument("seed", type=int); p.add_argument("--cut", type=int, required=True,
                                                                                                      help="ticks before the death")
    p.add_argument("--name", required=True); p.add_argument("--grace", type=int, default=45); p.add_argument("--expect", default="alive")
    p.add_argument("--note", default="")
    p.add_argument("--rec-kw", help="MickBot kwargs (JSON) that reproduce the loss, i.e. the behaviour before the fix")
    p.add_argument("--check-fails", action="store_true", help="also show that the scenario fails with --rec-kw")
    s = sub.add_parser("scen"); s.add_argument("name", nargs="?")
    c = sub.add_parser("cluster"); c.add_argument("losses", help="file with a LOSSES [...] line from bench")
    c.add_argument("--procs", type=int, default=4); c.add_argument("--no-search", action="store_true"); c.add_argument("--out")
    a = ap.parse_args()

    if a.cmd == "find":
        done = set(map(tuple, json.loads(TRIAGED.read_text()))) if TRIAGED.exists() else set()
        seeds = [s for s in range(a.start, a.start + a.n) if (a.opp, s) not in done]
        with _pool(a.procs) as pool:
            for r in pool.imap(_play_job, [(a.opp, s) for s in seeds], chunksize=1):
                print(f"{r['opp']} seed {r['seed']} {r.get('arena', '')} {r['outcome']} {r.get('cause') or ''} t={r.get('ticks')} {r.get('err', '')}", flush=True)
                if r["outcome"] == "loss" and not a.all:
                    pool.terminate()
                    break
    elif a.cmd == "bench":
        opps = a.opps.split(",")
        jobs = [(o, a.start + i) for o in opps for i in range(a.n)]
        with _pool(a.procs) as pool:
            R = pool.map(_play_job, jobs, chunksize=1)
        tot = {}
        for o in opps:
            rs = [r for r in R if r["opp"] == o]
            c = {k: sum(r["outcome"] == k for r in rs) for k in ("win", "loss", "draw", "error")}
            causes = {}
            for r in rs:
                if r["outcome"] == "loss":
                    causes[r.get("cause")] = causes.get(r.get("cause"), 0) + 1
            tot[o] = c
            print(f"{o:8s} win {c['win']:3d} loss {c['loss']:3d} draw {c['draw']:3d} err {c['error']:2d}  "
                  f"({c['win'] / max(len(rs), 1):.2f})  loss causes {causes}", flush=True)
        print("LOSSES", json.dumps([(r["opp"], r["seed"]) for r in R if r["outcome"] == "loss"]))
        print("BENCH", json.dumps(tot))
    elif a.cmd == "match":
        for o in a.opps.split(","):
            with _pool(a.procs) as pool:
                R = pool.map(play_match, [(o, a.start + i, a.hero) for i in range(a.n)], chunksize=1)
            mw, ml_ = sum(r["match"] == "win" for r in R), sum(r["match"] == "loss" for r in R)
            rw, rl = sum(r["mick"] for r in R), sum(r["opp_w"] for r in R)
            # round win rate by round number: an opponent that adapts shows up as a falling line
            by = [(sum(r["rounds"][k] == "win" for r in R if len(r["rounds"]) > k), sum(len(r["rounds"]) > k for r in R)) for k in range(9)]
            print(f"{a.hero} vs {o:12s} matches {mw}-{ml_} of {len(R)}  rounds {rw}-{rl} ({rw / max(rw + rl, 1):.2f})  "
                  f"by round {' '.join(f'{w}/{n}' for w, n in by if n)}", flush=True)
            print("MATCH LOSSES", json.dumps([(r["opp"], r["seed"], r["arena"], r["rounds"]) for r in R if r["match"] != "win"]))
    elif a.cmd == "triage":
        rec = load_loss(a.opp, a.seed) if a.saved else play(a.opp, a.seed, trace=True)
        if rec["outcome"] == "loss":
            save_loss(rec)
        print({k: v for k, v in rec.items() if k not in ("actions", "why")})
        print(describe(rec, a.last))
        if rec["death_tick"] and not a.no_search:
            for row in survivability(rec):
                kinds = {}
                for name, delay, di in row["ok"]:
                    kinds.setdefault(name, []).append((delay, di))
                print(f"  from {row['back']:3d} ticks before: {row['n_ok']:3d} surviving plans  " +
                      "  ".join(f"{k}:{len(v)}" for k, v in kinds.items()) +
                      (f"  e.g. {row['ok'][:4]}" if row["ok"] else ""))
    elif a.cmd == "pin":
        if a.rec_kw:
            os.environ["MICK_KW"] = a.rec_kw
            rec = play(a.opp, a.seed, trace=True)
            os.environ.pop("MICK_KW")
        else:
            rec = load_loss(a.opp, a.seed)
        if rec["outcome"] != "loss":
            raise SystemExit(f"not a loss: {rec['outcome']}")
        D = rec["death_tick"] or rec["ticks"]
        path = save_scenario(a.name, rec, D - a.cut, D + a.grace, a.expect, a.note)
        res = run_scenario(load_scenario(path))
        print(path, "->", check_scenario(load_scenario(path), res) or "PASS", "(stale)" if res["stale"] else "")
        if a.rec_kw and a.check_fails:
            os.environ["MICK_KW"] = a.rec_kw
            print("  with", a.rec_kw, "->", check_scenario(load_scenario(path), run_scenario(load_scenario(path))) or "PASS (does not guard the fix!)")
    elif a.cmd == "cluster":
        line = next(l for l in Path(a.losses).read_text().splitlines() if l.startswith("LOSSES "))
        jobs = [(o, sd, not a.no_search) for o, sd in json.loads(line[7:])]
        with _pool(a.procs) as pool:
            rows = pool.map(classify, jobs, chunksize=1)
        if a.out:
            Path(a.out).write_text(json.dumps(rows))
        groups = {}
        for r in rows:
            if r.get("cause") not in ("slash", "boomerang"):
                key = f"cause={r.get('cause')}"
            else:
                state = ("stunned" if r["me_stunned"] else "locked" if r["locked"] else "swinging" if r["me_slashing"]
                         else "cooldown" if r["cd"] > 0 else "unarmed" if not r["me_armed"] else "ready")
                key = f"{r['cause']} | me {state} | last {r['last']} | guards {'+'.join(sorted(r['guards'])) or '-'}"
            groups.setdefault(key, []).append(r)
        for key, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            lat = [r.get("latest") for r in rs]
            print(f"{len(rs):4d}  {key}   latest-survivable {dict((k, lat.count(k)) for k in sorted(set(lat), key=str))}"
                  f"   e.g. {[(r['opp'], r['seed']) for r in rs[:3]]}")
    elif a.cmd == "scen":
        for pth in sorted(SCEN_DIR.glob("*.npz")):
            if a.name and a.name not in pth.stem:
                continue
            sc = load_scenario(pth)
            res = run_scenario(sc)
            print(f"{pth.stem:32s} {check_scenario(sc, res) or 'PASS'}{'  STALE' if res['stale'] else ''}")
            if a.name:
                for w in res["why"]:
                    print("   ", w)


if __name__ == "__main__":
    main()
