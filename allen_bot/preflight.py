"""D126: find the problem before the long run, not after it. xs.sh calls all three parts for every run.

  python -m allen_bot.preflight before OUT -- <the exact train_ppo arguments>
      1. every opponent in the pool does what it is in the pool for (ROLES), measured in the training env
      2. the training env still agrees with the tournament harness (gate.py; remembered until the code changes)
      3. with --menu: every choice on offer does something (choices.py, D180: 80% of our walks did not, and nobody had looked)
      0. with --goals: everything Allen asked for is built (spec.py, D181: we had tested only what we chose to build)
         and every long run names the idea it tests (IDEA=<row of IDEAS.md>, D184)
      4. every new input has a use check (GROUPS), so step "watch" can see whether the net takes it up
  python -m allen_bot.preflight watch OUT --pid TRAINER [--mode stop|warn]
      1. at 1M steps: blank each new input; stop if the net's choices do not change
         and with --menu: he is not locked by his own dashes and slashes most of the time (D195)
      2. win rate over the pool against the run's own best 1M: warn at -.04, stop at -.05 twice in a row (from 5M on)
      3. a loss that is not a number: stop
  python -m allen_bot.preflight backtest [RUN ..]     what rule 2 would have done to past runs

Exit codes: 0 fine, 1 a check failed, 2 the preflight itself broke (never read that as a pass). A stopped run leaves
OUT/STOPPED.txt; whoever waits for a run has to look for that file as well as for final.pt.
Why these numbers: DESIGN_LOG D126.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
USE_AT, USE_MIN = 1_000_000, 0.003  # share of movement choices that change when the input is blanked
LOCK_MAX = 0.75  # D195: decisions in which the stick does nothing because of his own dash or slash. Good nets .45 to .62 at 1M, the ones with the wrong walking pay .80 to .89
DROP_WARN, DROP_STOP, DROP_FROM = 0.04, 0.05, 5  # win rate below the run's best 1M; stop only from this many M on
OLD_INPUTS = {"--path-feats", "--grid-feats", "--oob-feats"}  # in every net since D58, proven long ago
PUT_RIGHT = ("--true-inputs", "--rel-inputs", "--ready-inputs", "--fight-inputs", "--kill-input", "--seat-input", "--shield-input", "--push-input", "--edge-input", "--map-input", "--change-input", "--dash-clock", "--map-truth", "--disc-way", "--body-route", "--portal-foe", "--opp-style")  # no group of their own that could be blanked: they put numbers right that are there anyway, or were judged in a test of their own
GROUPS = {"--recall-feats": "button", "--dash-ahead": "dashes", "--nav-input": "way"}  # new-input flag -> the group that has to be used (see input_use)
ONLY_SAID = {"--map-input": "index", "--change-input": "change"}  # measured the same way and written down, but a net that does without is not stopped (D308: "it cannot hurt")

# What each opponent is in the pool for: (what is measured, at least this much). A new scripted one has to be added here.
ROLES = {
    "mickbot": [("slashes", 3.0)],
    "juker": [("slashes", 3.0)],  # never throws, by design
    "jukers": [("slashes", 3.0)],
    "aimbot:recall": [("throws", 3.0), ("recalling", 0.20)],
    "aimbot": [("throws", 3.0)],
    "net": [("throws+slashes", 1.0)],  # it plays at all
    # D134, about half of what each did in the match harness
    "rival:chiraag": [("slashes", 3.0), ("throws", 1.0)],  # D146
    "rival:ian": [("throws", 3.0), ("dashes", 5.0)],
    "fighter:sniper": [("throws", 6.0)],
    "fighter:gunner": [("throws", 5.0)],
    "fighter:yoyo": [("throws", 6.0), ("recalling", 0.05)],
    "fighter:rusher": [("throws", 8.0), ("dashes", 10.0)],
    "fighter:ambusher": [("throws", 3.0), ("dashes", 5.0)],
    "fighter:slammer": [("dashes", 15.0), ("slashes", 15.0)],
    "fighter:counter": [("slashes", 8.0), ("throws", 0.5)],
}


def role_of(spec: str) -> str | None:
    if spec.partition("@")[0].endswith(".pt"):  # D216: NET@MAPS@START
        return "net"
    if spec.startswith("aimbot:"):
        return "aimbot:recall" if spec.endswith(":recall") else ("aimbot" if spec.count(":") == 1 else None)
    return spec if spec in ROLES else None  # mickbot, juker, fighter:<name>


def judge_opponent(spec: str, m: dict) -> list[str]:
    """Measured behaviour -> what is wrong with it."""
    r = role_of(spec)
    if r is None:
        return [f"{spec}: nobody wrote down what it is for. Add it to ROLES in preflight.py with something to measure"]
    val = {**m, "throws+slashes": m["throws"] + m["slashes"]}
    return [f"{spec}: {k} {val[k]:.2f}, needs at least {lo:g}" for k, lo in ROLES[r] if not val[k] >= lo]


CLEAR = 20  # a net this many times over its bar as an opponent of one run, and never under it in any, is not measured again (Allen, 2026-12-31: "Yeah skip ok")


def times_over(spec: str, m: dict) -> float:
    """How many times over its bar; with several bars the lowest counts. Under 1 = it fails. A net measured for a quarter of the time: less the luck that is in so few (one sigma), so that CLEAR is not reached by luck."""
    val = {**m, "throws+slashes": m["throws"] + m["slashes"]}
    luck = lambda k: (val[k] / m["minutes"]) ** .5 if "minutes" in m and k != "recalling" else 0.0
    return min((val[k] - luck(k)) / lo for k, lo in ROLES[role_of(spec)])


MEASURE = 450, 32  # decisions, matches of each opponent
SIDE = 20  # opponents that one process measures side by side, about


def shares(todo: list, procs: int) -> list[list]:
    """Who measures whom: something for every process, and in a large pool about SIDE at a time."""
    k = min(len(todo), max(procs, round(len(todo) / SIDE)))
    return [todo[i::k] for i in range(k)]


def measure_opponents(a) -> list[dict]:
    """One share of them. What it built goes before the process takes the next share: held in a circle, it stayed beside the next one, and two processes had 2.7 GB (Speed 24)"""
    import gc
    from allen_bot.cardplay import trim
    out = _measured(a)
    gc.collect(); trim()
    return out


def _measured(a) -> list[dict]:
    """Opponents against `net` in the training env, N matches each, all side by side: throws, slashes and dashes per minute alive, share of time its button pulls a disc.
    One after the other, 81 of them took two processes 7 to 12 minutes before every run of gen 1 (Speed 19)."""
    specs, net, steps, N, *part = a
    part = part[0] if part else steps  # so many of the decisions are played
    import torch
    torch.set_num_threads(1); torch.manual_seed(3); torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot.recall import RecallTracker
    M, who = N * len(specs), np.repeat(np.arange(len(specs)), N)
    from allen_bot.cardplay import light
    env, p = _duel(net, specs, M, each=N)
    for x in env.pool.nets:
        light(x)
    tr, c = RecallTracker(M, 1 / 60), {k: np.zeros(M, np.int64) for k in ("throws", "slashes", "dashes", "recalling", "alive")}
    was, wh = np.zeros((M, 2), bool), np.full((M, 2), 32, np.float32)

    last, tick = [np.zeros(M, bool)], env._tick

    def look(acts):  # what every seat is about to do this tick (the hook D94 uses to delay opponents)
        last[0] = acts[:, 1, 2] > 0.5
        return acts

    def ticked(*a, **k):
        live = env.seat_alive[:, 1].copy() if hasattr(env, "seat_alive") else np.ones(M, bool)
        out = tick(*a, **k)
        o, new = out[0][:, 1], np.asarray(out[3]) | np.asarray(out[4])  # new: a new round has begun
        tr.update(o, last[0], wh, live & ~new)
        tr.reset(new | ~live)
        now = np.stack([o[:, 10] > 0.5, o[:, 9] > 0.5], -1) & live[:, None]
        c["throws"] += np.where(live, out[6][:, 1, 12], 0).astype(np.int64)  # the simulator's own count
        c["slashes"] += now[:, 0] & ~was[:, 0]
        c["dashes"] += now[:, 1] & ~was[:, 1]
        c["recalling"] += tr.t_rec > 0.22  # nothing is pulled before that
        c["alive"] += live
        was[:] = now
        return out

    env._late, env._slow_opponents, env._tick = True, look, ticked
    won = np.array(_play(env, p, part, against=(foe := [])), np.float64)
    of, out = np.array(foe, np.int64), []
    for i, spec in enumerate(specs):
        n = {k: int(v[who == i].sum()) for k, v in c.items()}
        per_min, w = 3600 / max(n["alive"], 1), won[of == i]
        out.append(dict(spec=spec, throws=n["throws"] * per_min, slashes=n["slashes"] * per_min, dashes=n["dashes"] * per_min,
                        recalling=n["recalling"] / max(n["alive"], 1), rounds=len(w), win=float(w.mean()) if len(w) else float("nan")))
        if part < steps:
            out[-1] |= {"sure": sure(spec, n, (steps - part) * env.frame_skip * N), "minutes": n["alive"] / 3600}
    return out


def sure(spec: str, n: dict, rest: int) -> bool:
    """Has it done enough for its bars already, even if it did nothing at all in the `rest` ticks that it could still live? Then the whole measuring can only end the same way."""
    val, most = {**n, "throws+slashes": n["throws"] + n["slashes"]}, n["alive"] + rest
    return all(val[k] * (1 if k == "recalling" else 3600) >= lo * most for k, lo in ROLES[role_of(spec)]) and n["alive"] > 0


def measure_all(P, todo: list, net: str, procs: int) -> list[dict]:
    """All of them for a quarter of the time. Who is sure to pass by then is done; the others are measured in full, from the start.
    Before, all played to the end, and on the PC a dozen runs waited 7 minutes each for it (Speed 25)."""
    steps, N = MEASURE
    run = lambda specs, part: [m for ms in P.imap(measure_opponents, [(x, net, steps, N, part) for x in shares(specs, procs)], chunksize=1) for m in ms]
    first = run(todo, max(1, round(steps / 4)))
    left = [m["spec"] for m in first if not m["sure"]]
    return [m for m in first if m["sure"]] + (run(left, steps) if left else [])


def _duel(net: str, opp, N: int, seed: int = 9, early: bool = True, flip: float = .5, each: int = 0):
    """early: the round stops once nothing of the dead one flies any more (as training does); False: 1.45 s more, as the tournament (D220).
    flip: share of the matches in which `net` is the game's second player. Half, as in training and in the tournament (D236: it was 0 until 2026-12-29, and a bot could score 13% as player 1 and 48% as player 2).
    0 only where a saved moment is copied into another match.
    each: opp is a list, and each of them gets this many matches, which are its own to the end."""
    import torch
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy, ckpt_has_rec, ckpt_has_menu, ckpt_has_toggle, ckpt_has_kill, ckpt_has_dash, ckpt_has_goals, ckpt_has_fight, ckpt_has_seat, ckpt_has_clock, ckpt_has_shield, ckpt_has_push, ckpt_has_edge, ckpt_has_nav, ckpt_has_index, ckpt_has_change, ckpt_has_map, ckpt_has_way, ckpt_has_route, ckpt_has_foe, ckpt_has_ready, ckpt_has_true, ckpt_memory
    from allen_bot.snapshot import SnapshotPool, pool_member
    sd = torch.load(net, map_location="cpu", weights_only=True)
    env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=seed, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True,
                      path_feats=True, round_end_early=early, seat_flip=flip, memory=ckpt_memory(sd), recall_feats=ckpt_has_rec(sd), throw_toggle=ckpt_has_toggle(sd), menu=ckpt_has_menu(sd), true_inputs=ckpt_has_true(sd), ready_inputs=ckpt_has_ready(sd), kill_input=ckpt_has_kill(sd), fight_inputs=ckpt_has_fight(sd), seat_input=ckpt_has_seat(sd), dash_clock=ckpt_has_clock(sd), shield_input=ckpt_has_shield(sd), push_input=ckpt_has_push(sd), edge_input=ckpt_has_edge(sd), nav_input=ckpt_has_nav(sd), map_input=ckpt_has_index(sd), change_input=ckpt_has_change(sd), map_truth=ckpt_has_map(sd), disc_way=ckpt_has_way(sd), body_route=ckpt_has_route(sd), portal_foe=ckpt_has_foe(sd), dash_ahead=ckpt_has_dash(sd), goals=ckpt_has_goals(sd))
    env.shaping_scale = 0.0
    p = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, device="cpu", actor_only=True).eval()
    p.set_options(press_min=0.0)
    foes = opp if each else [opp]
    pool = SnapshotPool(None, "cpu", seed=1, max_size=max(8, len(foes)))
    for x in foes:
        pool.add_net(pool_member(x, obs_dim=env.obs_dim, device="cpu"))
    env.pool, env.snapshot_prob = pool, 1.0
    if each:
        draw = env._sample
        env._sample = lambda e: (draw(e), e // each)[1]  # the dice are thrown all the same: one opponent alone gives the numbers it always gave
    for e in range(N):
        env._draw_opponents(e)
    env._refresh_features(np.ones(N, bool))
    from allen_bot.fastnet import attach_all
    attach_all(env, p)  # as in training. Some 35 measuring scripts begin here, and played both nets in torch: 1.4 to 1.6 times as long (Speed 13)
    return env, p


def _play(env, p, steps: int, each=None, against: list | None = None) -> list[float]:
    """-> won or not, round by round; against: gets the opponent of each"""
    import torch
    from allen_bot.lstm import Runner
    from allen_bot.movehold import MoveHold
    W, run, hold = [], Runner(p, env.num_agents, holds=True), MoveHold(env.num_agents, p.hold, p.menu)
    with torch.no_grad():
        for t in range(steps):
            o, was = torch.from_numpy(np.array(env.learner_obs())), run.state
            lg = run.logits(o)
            P = [torch.softmax(x, -1) for x in lg]
            now = run.state
            if each is not None:
                run.state = was  # `each` may ask again with other inputs
                each(t, o, P, run)
                run.state = now
            act = np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1)
            if p.hold > 1:  # D253: as gate.py does, or the watcher beside a held run ends with an error at 2M
                act[:, 0], _ = hold.apply(act[:, 0], logits=lg[0].numpy())
            env.step(act)
            if p.hold > 1:
                hold.reset(env.ended)
            run.reset(env.ended)
            over = env.pop_infos()
            W += [i["win"] for i in over]
            if against is not None:
                against += [i["opp"] for i in over]
    return W


def input_use(net: str, flag: str, opp: str = "mickbot", N: int = 48, steps: int = 300) -> float:
    """Blank the group behind `flag`: average change in the net's movement choice (total variation, 0-1)."""
    import torch
    torch.set_num_threads(1); torch.manual_seed(3); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N)
    from allen_bot.recall import DASH_W, REC_ME, REC_W
    group = (GROUPS | ONLY_SAID)[flag]
    if group not in ("button", "dashes", "way", "index", "change") or not env.obs_dim > REC_W:
        raise RuntimeError(f"no blanking rule for {flag}")
    from allen_bot.recall import split_rec
    if not split_rec(env.obs_dim)[1]:
        raise RuntimeError(f"{net} has no {flag} inputs")
    from allen_bot.features import TOTAL_FEAT_DIM_PATH
    i, j, tv = TOTAL_FEAT_DIM_PATH, TOTAL_FEAT_DIM_PATH + REC_ME, []
    if group == "dashes":  # D175
        i, j = TOTAL_FEAT_DIM_PATH + REC_W, TOTAL_FEAT_DIM_PATH + REC_W + DASH_W
    if group == "way":  # D286
        from allen_bot.navigator import NAV_AT, NAV_W
        i, j = NAV_AT, NAV_AT + NAV_W
    if group == "index":  # D308
        from allen_bot.mapindex import INDEX_AT, INDEX_W
        i, j = INDEX_AT, INDEX_AT + INDEX_W
    if group == "change":  # row 228
        from allen_bot.mapchange import CHANGE_AT, CHANGE_W
        i, j = CHANGE_AT, CHANGE_AT + CHANGE_W

    def each(t, o, P, run):
        if t % 5 == 0:
            q = o.clone(); q[:, i:j] = 0
            tv.append((P[0] - torch.softmax(run.logits(q, peek=True)[0], -1)).abs().sum(-1).numpy()[env.alive[:, 0]] / 2)

    _play(env, p, steps, each)
    return float(np.concatenate(tv).mean())


def locked_share(net: str, opp: str = "mickbot", N: int = 48, steps: int = 300) -> float:
    """D195: share of the decisions in which his own dash or slash has locked the stick. A wrong walking pay made it .80 and nobody looked."""
    import torch
    from allen_bot.menu import stuck
    torch.set_num_threads(1); torch.manual_seed(3); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N); S = []
    _play(env, p, steps, lambda t, o, P, run: S.append(stuck(o.numpy())[env.alive[:, 0].astype(bool)]))
    return float(np.concatenate(S).mean())


# --- the win rate against the run's own best

def pool_win(rec: dict, weights: list[float] | None) -> float | None:
    """Win rate over all opponents at their pool shares; the plain win rate for a pool of one."""
    w = rec.get("opp/win")
    if not w:
        return rec.get("train/win")
    k = weights if weights and len(weights) == len(w) else [1.0] * len(w)
    if any(v is None or v != v for v, q in zip(w, k) if q > 0):
        return None
    return float(sum(q * v for v, q in zip(w, k) if q > 0) / sum(k))


def fixed_weights(a: dict) -> list[float] | None:
    """The run's pool weights without its past selves: they get better with it, so winning less against them is no warning (D142)."""
    w = a.get("pool_weights")
    pool = a.get("pool_ckpts") or []
    return [0.0 if c == "self" else q for c, q in zip(pool, w)] if w and len(w) == len(pool) and any(c != "self" for c in pool) else w


def filled(recs: list[dict], last: dict) -> bool:
    """In a large pool most opponents have had no round in a given window (None): they keep the number they had last, or there would never be a win rate over the pool (D243: a league run was
    never compared with its own best, and nothing said so). last: what is known so far, kept between calls. -> was one filled in?"""
    any_ = False
    for r in recs:
        w = r.get("opp/win")
        if w:
            for i, v in enumerate(w):
                if v is not None and v == v:
                    last[i] = v
                elif i in last:
                    any_ = True
            r["opp/win"] = [last.get(i) for i in range(len(w))]
    return any_


def by_million(recs: list[dict], weights: list[float] | None) -> list[tuple[int, float]]:
    """(end of the window in M, mean win rate) for every finished 1M window."""
    W: dict[int, list[float]] = {}
    for r in recs:
        v = pool_win(r, weights)
        if v is not None:
            W.setdefault(int(r["step"] // 1_000_000), []).append(v)
    last = int(recs[-1]["step"] // 1_000_000) if recs else 0
    return [(k + 1, float(np.mean(v))) for k, v in sorted(W.items()) if len(v) >= 20 and (k < last)]


def drop_verdict(win: list[tuple[int, float]]) -> tuple[str, str]:
    """('ok' | 'warn' | 'stop', text) for the newest window."""
    if len(win) < 2:
        return "ok", ""
    drop = lambda i: max(v for _, v in win[:i]) - win[i][1]
    bm, bv = max(win[:-1], key=lambda x: x[1])
    d, m = drop(len(win) - 1), win[-1][0]
    text = f"win rate {win[-1][1]:.3f} at {m}M, {d:.3f} below its best ({bv:.3f} at {bm}M; ckpt_{bm}M.pt)"
    if len(win) >= 3 and win[-2][0] >= DROP_FROM and d > DROP_STOP and drop(len(win) - 2) > DROP_STOP:
        return "stop", text
    return ("warn" if d > DROP_WARN else "ok"), text


# --- before

def parse_train(args: list[str]) -> dict:
    """The parts of a train_ppo command line that the checks need."""
    def many(flag):
        if flag not in args:
            return []
        i = args.index(flag) + 1; j = i
        while j < len(args) and not args[j].startswith("--"):
            j += 1
        return args[i:j]
    return dict(pool=many("--pool-ckpts"), weights=[float(x) for x in many("--pool-weights")], init=(many("--init") or [None])[0],
                teach=[x.rsplit("@", 1)[0] for x in many("--teach")],
                inputs=sorted({a for a in args if re.fullmatch(r"--[a-z-]+-(feats|inputs?|clocks?|truth|ahead)", a)} - OLD_INPUTS - set(PUT_RIGHT)))


def gates_file() -> Path:
    """The passes of this machine, for all its folders: most experiments get a folder of their own, and each played the same check again."""
    return Path(os.environ.get("ALLEN_GATES_FILE") or Path.home() / ".bfu_gates.json")


def measured_file() -> Path:
    """What the opponents did against a net, for all folders of this machine."""
    return Path(str(gates_file()) + ".opponents")


def opponent_key(code: str, spec: str) -> str:
    """code: gate_key, that is all the code, the maps and the net under test. And the opponent: its file, not its name, and how it plays."""
    from allen_bot.snapshot import bare
    f = Path(bare(spec))
    h = hashlib.md5(code.encode())
    h.update(HERE.joinpath("preflight.py").read_bytes())  # not in gate_key; here it holds the measuring itself
    h.update(spec.replace(str(f), "").encode()); h.update(f.read_bytes() if f.suffix == ".pt" and f.exists() else str(f).encode())
    return h.hexdigest()


def keep_book(book: Path, d: dict) -> None:
    tmp = book.with_suffix(f".{os.getpid()}"); tmp.write_text(json.dumps(dict(list(d.items())[-2000:]))); tmp.replace(book)


def gate_key(net: str | None, arenas: str) -> str:
    """Changes whenever something that could make training differ from the real match changes. net None: the same for every net under test"""
    h = hashlib.md5(arenas.encode())
    files = [f for f in sorted(HERE.glob("*.py")) if not f.name.startswith("test_") and f.name not in ("preflight.py", "train_ppo.py")]
    files += [f for x in ("so", "pyd") for f in sorted((HERE.parent / "bfu_sim").glob(f"_sim_core*.{x}"))] + sorted((HERE.parent / "tournament").glob("*.py")) + ([Path(net)] if net else [])
    files += sorted((HERE.parent / "data").glob("**/*.json")) + sorted((HERE.parent / "bfu_sim").glob("*.py")) + sorted((HERE.parent / "training").glob("*.py")) + sorted(HERE.glob("*.npz"))
    h.update(repr(sorted((k, v) for k, v in os.environ.items() if k.startswith("ALLEN_") and k not in NOT_THE_GAME)).encode())
    for f in files:
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


def kind_key(net: str, arenas: str) -> str:
    """The same for every net with this code that is built alike: the same parts and sizes, the same marks (inputs, rules). Nets of another kind run through other code."""
    import torch
    sd = torch.load(net, map_location="cpu", weights_only=True)
    parts = sorted((k, tuple(v.shape), float(v) if v.ndim == 0 else None) for k, v in sd.items() if not k.startswith("critic"))
    return "kind " + hashlib.md5((gate_key(None, arenas) + repr(parts)).encode()).hexdigest()


NOT_THE_GAME = {"ALLEN_QUEUE", "ALLEN_QUEUE_DIR", "ALLEN_QUEUE_SLOTS", "ALLEN_QUEUE_GB", "ALLEN_GATES_FILE", "ALLEN_ARENAS", "ALLEN_CACHE", "ALLEN_FIELD", "ALLEN_CLIP_REWARD", "ALLEN_SPEEDUPS_FILE", "ALLEN_CORES", "ALLEN_WORKER_THREADS", "ALLEN_ENVS_SCALE", "ALLEN_PFSP_EXP"}  # they say where files are, who plays or what is paid; ARENAS is in the key already
SWITCHES = {"--true-inputs": "true_inputs", "--ready-inputs": "ready_inputs", "--kill-input": "kill_input", "--fight-inputs": "fight_inputs", "--seat-input": "seat_input", "--dash-clock": "dash_clock",
            "--map-truth": "map_truth", "--disc-way": "disc_way", "--body-route": "body_route", "--portal-foe": "portal_foe", "--shield-input": "shield_input", "--push-input": "push_input", "--stick-lock": "lock", "--no-slash": "no_slash", "--hold": "keep"}  # those that need no weights of their own
WITH_MENU = ("--stick-lock", "--no-slash", "--hold", "--push-input")  # of these, the ones a net without the menu refuses
SHAPES = {"--menu": "menu", "--rel-inputs": "rel", "--aim-lock": "aim", "--two-step": "two_step", "--dash-ahead": "dash", "--goals": "goals", "--throw-toggle": "toggle", "--trunk-norm": "norm", "--edge-input": "edge", "--nav-input": "nav", "--map-input": "index", "--change-input": "change", "--own-router": "router", "--opp-label": "label", "--input-scales": "scale"}
NUMBERS = {"--lstm": "lstm", "--attn": "attn", "--router-lstm": "router_lstm", "--style-heads": "style"}


def dressed(sd: dict, args: list[str]) -> tuple[dict, list[str]]:
    """D243: a run from scratch has no net of its own yet, so an older one plays the gate. It gets the switches of the run, or the gate would test other inputs than those the run is trained with.
    -> its weights with them, and what it still lacks or has too much (that needs other weights)."""
    import torch
    from allen_bot.policy import arch_from_state_dict
    a = arch_from_state_dict(sd)
    out = {k: v for k, v in sd.items() if k not in {f"actor_enc.{b}" for b in SWITCHES.values()}}
    out |= {f"actor_enc.{b}": torch.tensor(1.0) for f, b in SWITCHES.items() if f in args and (a["menu"] or f not in WITH_MENU)}
    if "--move-hold" in args:
        out["actor_enc.move_hold"] = torch.tensor(float(args[args.index("--move-hold") + 1]))
        if a["menu"]:  # only a menu net has this mark (D253); an older net without the menu may play the gate for the run
            out["actor_enc.walk_hold"] = torch.tensor(1.0)
    odd = [f for f, k in SHAPES.items() if bool(a[k]) != (f in args)] + [f for f in WITH_MENU if f in args and not a["menu"]]
    n = lambda f, k=1: int(args[args.index(f) + k]) if f in args and args.index(f) + k < len(args) and args[args.index(f) + k].isdigit() else 0
    odd += [f for f, k in NUMBERS.items() if int(a[k]) != n(f)] + ["--seer"] * (bool(a["seer"]) != ("--seer" in args))
    if "--arch" in args and [n("--arch", k) for k in (1, 2, 3, 4)] != [a[k] for k in ("hidden", "emb", "self_w", "depth")]:
        odd.append("--arch")
    return out, odd + [f for f in ("--memory", "--no-history") if f in args]


def run_gate(net: str, opp: str, procs: int, episodes: int, log: Path) -> tuple[bool, str]:
    """gate.py, and once more on other seeds if it fails: ten comparisons at 2.6 standard errors fail by luck now and then.
    Failed = the same comparison fails twice."""
    failed: set[str] | None = None
    for k in range(2):
        r = subprocess.run([sys.executable, "-m", "allen_bot.gate", net, opp, "--episodes", str(episodes), "--procs", str(procs), "--seed", str(20261221 + 50000 * k)],
                           capture_output=True, text=True)
        with open(log, "a") as f:
            f.write(r.stdout + r.stderr)
        line = next((x for x in r.stdout.splitlines() if x.startswith("GATE")), None)
        if line is None:
            raise RuntimeError(f"gate.py printed no verdict (exit {r.returncode}): {r.stderr.strip()[-300:]}")
        if r.returncode == 0:
            return True, line
        now = {x.split()[1] + " " + " ".join(x.split()[2:3]) for x in r.stdout.splitlines() if x.strip().startswith("FAIL")}
        failed = now if failed is None else failed & now
        if not failed:
            return True, line + " (first try and second try failed on different comparisons: luck)"
    return False, line + f" (twice: {', '.join(sorted(failed))})"


def before(out: Path, train_args: list[str], procs: int) -> int:
    from allen_bot.cores import CHECKS, crew
    from allen_bot.snapshot import bare
    c, bad = parse_train(train_args), []
    log = out / "preflight.txt"
    say = lambda s: (print("[preflight] " + s, flush=True), open(log, "a").write(s + "\n"))
    net = c["init"] or (c["teach"] or [bare(x) for x in c["pool"] if bare(x).endswith(".pt")] or [None])[0]
    if net is None:
        raise RuntimeError("no net to test with: the run has no --init, no --teach and no net in its pool")
    arenas = os.environ.get("ALLEN_ARENAS")
    if not arenas:
        bad.append("ALLEN_ARENAS is not set: the simulator would use its own map list")
    if c["weights"] and len(c["weights"]) != len(c["pool"]):
        bad.append(f"{len(c['pool'])} opponents but {len(c['weights'])} weights")
    bad += [f"{f}: new input without a use check. Add it to GROUPS and input_use in preflight.py" for f in c["inputs"] if f not in GROUPS]
    bad += [f"missing file {x}" for x in [c["init"], *c["teach"], *c["pool"]] if x and bare(x).endswith(".pt") and not Path(bare(x)).exists()]
    c["pool"] = [x for x in ((c["init"] if x == "self" else x) for x in c["pool"]) if x]  # D142: a run starts against its own start; from scratch there is nothing to measure
    known = [s for s in dict.fromkeys(c["pool"]) if role_of(s)]
    bad += [judge_opponent(s, {})[0] for s in dict.fromkeys(c["pool"]) if not role_of(s)]
    if not bad:
        book, code = measured_file(), gate_key(net, arenas)  # Speed 10: the arms of a plan share the net and the opponents, and the seeds are fixed: the same rounds again
        old = json.loads(book.read_text()) if book.exists() else {}
        keys = {s: opponent_key(code, s) for s in known}
        ever = gate_key(None, arenas)
        ever = {s: "ever " + opponent_key(ever, s) for s in known}  # what it did against all nets so far: times over its bar, the best and the worst
        far = {s: e for s in known if keys[s] not in old and role_of(s) == "net" and (e := old.get(ever[s])) and e["best"] >= CLEAR and e["worst"] >= 1}
        todo = [s for s in known if keys[s] not in old and s not in far]
        if todo:
            with crew(*CHECKS).Pool(min(max(1, procs), len(todo))) as P:
                fresh = {keys[m["spec"]]: m for m in measure_all(P, todo, net, max(1, procs))}
            old.update(fresh)
            now = json.loads(book.read_text()) if book.exists() else {}  # another check may have written meanwhile
            for s in todo:
                x, e = times_over(s, fresh[keys[s]]), now.pop(ever[s], None)  # to the end of the book: what is used stays in it
                fresh[ever[s]] = {"best": max(x, e["best"]) if e else x, "worst": min(x, e["worst"]) if e else x, "nets": (e["nets"] if e else 0) + 1}
            keep_book(book, {**now, **fresh})
        for s, e in far.items():
            say(f"ok   opponent {s}: not measured again: with this code {e['best']:.0f} times over its bar against another net, and never under it ({e['nets']} nets)")
        for s in [x for x in known if x not in far]:
            m = {**old[keys[s]], "spec": s}
            b = judge_opponent(s, m)
            bad += b
            say(f"{'FAIL' if b else 'ok  '} opponent {s}: per minute {m['throws']:.1f} throws, {m['slashes']:.1f} slashes, {m['dashes']:.1f} dashes; "
                f"recalling {m['recalling']:.0%} of the time; {m['rounds']} rounds" + (", sure after a quarter of the time" if m.get("sure") else "") + ("" if s in todo else " (measured before with this code and net)"))
        if not c["init"]:
            import torch
            sd, odd = dressed(torch.load(net, map_location="cpu", weights_only=True), train_args)
            net = str(out / "preflight_net.pt"); torch.save(sd, net)
            if odd:
                say(f"note the net that plays 'training = real match' has the run's inputs, but not its {', '.join(odd)}: check those once the run has saved a net (python -m allen_bot.gate NET.pt mickbot)")
        key, kind, cache = gate_key(net, arenas), kind_key(net, arenas), gates_file()
        seen = json.loads(cache.read_text()) if cache.exists() else {}
        if key in seen:
            say(f"ok   training = real match: already checked with this code and net ({seen[key]})")
        elif kind in seen:  # Speed 21 (Allen, 2026-12-31: "sure drop")
            say(f"ok   training = real match: not played again, it passed with this code and another net of this kind ({seen[kind]}); the check after the run plays it with the finished net")
        else:
            ok, line = run_gate(net, "mickbot", procs, 400, out / "preflight_gate.log")
            say(f"{'ok  ' if ok else 'FAIL'} training = real match: {line}")
            if ok:
                seen = {**(json.loads(cache.read_text()) if cache.exists() else {}), key: line, kind: line}  # another check may have written meanwhile
                tmp = cache.with_suffix(f".{os.getpid()}"); tmp.write_text(json.dumps(seen, indent=1)); tmp.replace(cache)
            else:
                bad.append("the training env does not match the real match")
    from allen_bot.spec import check as asked
    bad += asked(train_args, say)
    from allen_bot.ideas import check as idea
    bad += idea(train_args, say)
    if "--menu" in train_args:
        from allen_bot.choices import check
        bad += check("--stick-lock" in train_args, "--aim-lock" in train_args, "--goals" in train_args, say=say,
                     inputs={SWITCHES[f]: True for f in ("--dash-clock", "--map-truth", "--seat-input", "--no-slash") if f in train_args})
    for b in bad:
        say("FAIL " + b)
    say("PREFLIGHT " + ("FAIL" if bad else "PASS"))
    return 1 if bad else 0


# --- during

def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _stop(pid: int) -> None:
    """The trainer and its workers, nothing else."""
    kids = lambda p: list(map(int, subprocess.run(["pgrep", "-P", str(p)], capture_output=True, text=True).stdout.split()))
    tree = [pid]
    for p in tree:  # workers can be one step further down (cores.crew)
        tree += kids(p)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for q in tree:
            try:
                os.kill(q, sig)
            except OSError:
                pass
        time.sleep(3)


def began(pid: int) -> float:
    """When the trainer was started: what is older in its folder is from another run. (The watcher itself may come much later.)"""
    x = subprocess.run(["ps", "-o", "etime=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()  # [[days-]hours:]minutes:seconds
    if not x:
        return time.time()
    d, _, r = x.rpartition("-")
    s = 0
    for k in r.split(":"):
        s = 60 * s + int(k)
    return time.time() - s - 86400 * int(d or 0)


def missed(a: dict | None, recs: list, used: bool, windows: int, ck_seen: bool) -> list[str]:
    """The checks of a run that never took place, and why. Silence is not a pass (D243)."""
    if a is None or not recs:
        return ["anything: no args.json or metrics.jsonl of this run was seen"]
    top, out = recs[-1]["step"], []
    if top > USE_AT + 50_000 and not used:
        out.append("the inputs in use and the lock at 1M: " + ("the watcher came too late" if ck_seen else "there was no ckpt_1M.pt (--save-every-steps 1000000)"))
    if top > 2.1e6 and windows < 2:
        n = recs[-1].get("opp/win") or []
        out.append(f"the win rate against its own best: fewer than two windows of 1M have one ({sum(v is None for v in n)} of {len(n)} opponents never had a number)")
    return out


def one_apart():
    """One process for what needs torch: in the watcher it would hold 0.35 GB until the run is over (Speed 12)."""
    from multiprocessing import get_context
    return get_context("spawn").Pool(1)


def watch(out: Path, pid: int, mode: str, every: float) -> int:
    t0, a = began(pid) - 5, None
    ours = lambda f: f.exists() and f.stat().st_mtime > t0  # not left over from an earlier run in the same folder
    log, recs, pos, used, done_m, tail, last, late = out / "preflight.txt", [], 0, False, 0, "", {}, False
    say = lambda s: open(log, "a").write(s + "\n")

    def act(why: str) -> bool:
        if mode == "stop":
            say("STOP " + why)
            (out / "STOPPED.txt").write_text(why + "\n")
            _stop(pid)
            return True
        say("WARN (would stop) " + why)
        return False

    while True:
        live = _alive(pid)
        a = a or (json.loads((out / "args.json").read_text()) if ours(out / "args.json") else None)
        f = out / "metrics.jsonl"
        if a and ours(f):
            if f.stat().st_size < pos:  # the training hung and went on from its saved state (awake.py): what it does again is no longer in there
                recs, pos, tail, last = [], 0, "", {}
            with open(f) as h:
                h.seek(pos); tail += h.read(); pos = h.tell()
            *lines, tail = tail.split("\n")  # the last piece may be half written
            new = [json.loads(x) for x in lines if x.strip()]
            late |= filled(new, last)
            recs += new
            nan = next((k for r in new for k, v in r.items() if k.startswith("loss/") and any(isinstance(x, float) and not math.isfinite(x) for x in (v if isinstance(v, list) else [v]))), None)
            if nan and act(f"{nan} is not a number"):
                return 1
            ck = out / f"ckpt_{USE_AT // 1_000_000}M.pt"
            if not used and ours(ck) and recs and recs[-1]["step"] > USE_AT + 50_000:  # the file is complete by then
                used = True
                with one_apart() as P:
                    for flag in ONLY_SAID:
                        if a.get(flag[2:].replace("-", "_")):
                            say(f"ok   {flag}: blanking it changes {P.apply(input_use, (str(ck), flag)):.2%} of the movement choices at {USE_AT // 1_000_000}M (only written down)")
                    for flag in GROUPS:
                        if not a.get(flag[2:].replace("-", "_")):
                            continue
                        if flag == "--recall-feats" and a.get("menu"):  # the menu needs them to know what is possible (D140): not an input on trial
                            say("ok   --recall-feats: not judged, the menu blocks moves with it")
                            continue
                        u = P.apply(input_use, (str(ck), flag))
                        t = f"{flag}: blanking it changes {u:.2%} of the movement choices at {USE_AT // 1_000_000}M (needs {USE_MIN:.1%})"
                        if u >= USE_MIN:
                            say("ok   " + t)
                        elif act(t + ": the net ignores this input"):
                            return 1
                    if a.get("menu"):
                        u = P.apply(locked_share, (str(ck),)); t = f"locked by his own dashes and slashes in {u:.0%} of the decisions at {USE_AT // 1_000_000}M (at most {LOCK_MAX:.0%})"
                        if u <= LOCK_MAX:
                            say("ok   " + t)
                        elif act(t + ": something pays him for dashing or slashing at nothing"):
                            return 1
            win = by_million(recs, fixed_weights(a))
            for i in range(done_m, len(win)):
                v, t = drop_verdict(win[:i + 1])
                if v == "warn":
                    say("WARN " + t)
                elif v == "stop" and late:  # some of the numbers are old ones: good enough to say so, not to end a run
                    say("WARN (would stop, but not every opponent has played lately) " + t)
                elif v == "stop" and act(t):
                    return 1
            done_m = len(win)
        if not live:
            say(f"watch: trainer ended, {len(recs)} updates seen")
            for t in missed(a, recs, used, done_m, ck_seen=(out / f"ckpt_{USE_AT // 1_000_000}M.pt").exists()):
                say("NOT CHECKED " + t)
            return 0
        time.sleep(every)


def backtest(runs: list[str]) -> int:
    n = 0
    for f in [Path(r) / "metrics.jsonl" for r in runs] if runs else sorted(Path("runs/xs").glob("*/metrics.jsonl")):
        try:
            recs, a = [json.loads(x) for x in open(f)], json.loads((f.parent / "args.json").read_text())
            filled(recs, {})
        except (OSError, ValueError):
            continue
        if not recs or recs[-1]["step"] < 8e6:
            continue
        n += 1
        win = by_million(recs, fixed_weights(a)); V = [(win[i][0], *drop_verdict(win[:i + 1])) for i in range(len(win))]
        st = next((v for v in V if v[1] == "stop"), None)
        if st:
            best, after = max(v for m, v in win if m < st[0]), [v for m, v in win if m > st[0]]
            print(f"stop {f.parent.name:14s} {st[2]} | best afterwards {max(after) if after else float('nan'):.3f}: {'CAME BACK' if after and max(after) > best else 'never came back'}")
        elif any(v[1] == "warn" for v in V):
            print(f"warn {f.parent.name:14s} at " + ", ".join(f"{v[0]}M" for v in V if v[1] == "warn"))
    print(f"{n} runs of 8M steps or more")
    return 0


def main() -> int:
    argv = sys.argv[1:]
    train = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("before"); b.add_argument("out", type=Path); b.add_argument("--procs", type=int, default=4)
    w = sp.add_parser("watch"); w.add_argument("out", type=Path); w.add_argument("--pid", type=int, required=True)
    w.add_argument("--mode", choices=("stop", "warn"), default="stop"); w.add_argument("--every", type=float, default=30.0)
    t = sp.add_parser("backtest"); t.add_argument("runs", nargs="*")
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    try:
        if a.cmd == "before":
            return before(a.out, train, a.procs)
        return watch(a.out, a.pid, a.mode, a.every) if a.cmd == "watch" else backtest(a.runs)
    except Exception:
        traceback.print_exc()
        if a.cmd != "backtest":
            open(a.out / "preflight.txt", "a").write("PREFLIGHT ERROR (the check itself broke, this is not a pass)\n" + traceback.format_exc())
        return 2


if __name__ == "__main__":
    sys.exit(main())
