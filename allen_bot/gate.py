"""Correctness gate (D83): the same net vs the same opponent must score the same inside the training env
and in the real tournament harness (`tournament.backends.SimBackend`, the code the event ran).

Usage: python -m allen_bot.gate CKPT.pt OPP [--episodes 800] [--procs 8] [--greedy] [--tol 0.07]
  OPP: mickbot | juker | rival:<owner> (D146) | another checkpoint (.pt). 1v1, maps from ALLEN_ARENAS.
ALLEN_SD=1.5 in the environment: both sides start sudden death at 1.5 s (D145).
Prints one JSON line per side and a verdict. Exit code 1 when the training env is not measuring the real game:
win rate (overall, per half of the map, per map), draw rate or round length differ by more than a floor (`tol` for
overall / halves) and by more than sampling noise. The halves are compared separately because an average can hide a one-sided error (D83: 49% vs 21%):
the harness's seat 0 is player 0 from spawn points 0/1 and seat 1 is player 1 from 2/3; the training side plays half its
games as each (`seat_flip`). Until D146 it only traded the spawn points and stayed player 0, which hid that nets are worse
as player 1.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile

import numpy as np

from allen_bot.cores import CHECKS, crew


def real_maps(names: str) -> str:
    """"maze,maze~1" -> "maze,maze": a start for practice (eval_bots.at_the_door, D319) is no map of a match. The harness does not know it, so the check played 27 minutes
    in the slow way and then had no verdict (Speed 46)."""
    return ",".join(n.strip().partition("~")[0] for n in names.split(",") if n.strip())


def _train_side(args):
    ck, opp, episodes, seed, greedy, envs, side = args
    import torch

    torch.set_num_threads(1)
    from allen_bot.env import AllenVecEnv
    from allen_bot.lstm import Runner
    from allen_bot.movehold import MoveHold
    from allen_bot.policy import AllenPolicy, ckpt_has_grid, ckpt_has_path, ckpt_has_rec, ckpt_has_menu, ckpt_has_toggle, ckpt_has_kill, ckpt_has_dash, ckpt_has_goals, ckpt_has_fight, ckpt_has_seat, ckpt_has_clock, ckpt_has_shield, ckpt_has_push, ckpt_has_edge, ckpt_has_nav, ckpt_has_index, ckpt_has_change, ckpt_has_map, ckpt_has_way, ckpt_has_route, ckpt_has_foe, ckpt_has_ready, ckpt_has_true, ckpt_memory
    from allen_bot.snapshot import SnapshotPool, pool_member

    g, p = ckpt_has_grid(ck), ckpt_has_path(ck)
    sd = torch.load(ck, map_location="cpu", weights_only=True)
    env = AllenVecEnv(num_envs=envs, learner_seats=1, active_players=2, seed=seed, obs_version=2, frame_skip=2,
                      oob_feats=True, grid_feats=g, path_feats=p, seat_swap=0.0, seat_flip=float(side),
                      sd_curriculum=(1.0, float(os.environ["ALLEN_SD"]), float(os.environ["ALLEN_SD"])) if os.environ.get("ALLEN_SD") else None,
                      memory=ckpt_memory(sd), recall_feats=ckpt_has_rec(sd), throw_toggle=ckpt_has_toggle(sd), menu=ckpt_has_menu(sd), true_inputs=ckpt_has_true(sd), ready_inputs=ckpt_has_ready(sd), kill_input=ckpt_has_kill(sd), fight_inputs=ckpt_has_fight(sd), seat_input=ckpt_has_seat(sd), dash_clock=ckpt_has_clock(sd), shield_input=ckpt_has_shield(sd), push_input=ckpt_has_push(sd), edge_input=ckpt_has_edge(sd), nav_input=ckpt_has_nav(sd), map_input=ckpt_has_index(sd), change_input=ckpt_has_change(sd), map_truth=ckpt_has_map(sd), disc_way=ckpt_has_way(sd), body_route=ckpt_has_route(sd), portal_foe=ckpt_has_foe(sd), dash_ahead=ckpt_has_dash(sd), goals=ckpt_has_goals(sd))
    env.shaping_scale = 0.0
    pa = AllenPolicy.from_checkpoint(ck, obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, device="cpu")
    pa.eval()
    pa.set_options(press_min=0.0)  # practice only: the match bot ignores it
    pool = SnapshotPool(copy.deepcopy(pa), "cpu", seed=seed)
    pool.add_net(pool_member(opp, obs_dim=env.obs_dim, device="cpu"))
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(envs):
        env._draw_opponents(e)
    env._refresh_features(np.ones(env.num_agents, bool))
    obs = env.learner_obs()
    gen = torch.Generator().manual_seed(seed)
    # A fixed number of games per env: "the first N games to finish" would over-count short games.
    quota = math.ceil(episodes / envs)
    done, infos, steps, hold = np.zeros(envs, int), [], 0, MoveHold(envs, pa.hold, pa.menu)
    from allen_bot.fastnet import attach_all
    attach_all(env, pa)  # Speed 10: the nets run as they do in training
    run = Runner(pa, envs, holds=True)
    with torch.no_grad():
        while done.min() < quota and steps < 400000:
            lg = run.logits(torch.as_tensor(obs))
            if greedy:
                act = torch.stack([x.argmax(-1) for x in lg], -1)
            else:
                act = torch.stack([torch.multinomial(torch.softmax(x, -1), 1, generator=gen)[:, 0] for x in lg], -1)
            act = act.numpy()
            act[:, 0], _ = hold.apply(act[:, 0], logits=lg[0].numpy())
            obs, *_ = env.step(act)
            hold.reset(env.ended)
            run.reset(env.ended)
            for i in env.pop_infos():
                if done[i["env"]] < quota:
                    infos.append(i)
                done[i["env"]] += 1
            steps += 1
    return [(i["win"], i.get("draw", 0.0), i.get("ticks", 0), i["kills"], side, i["arena"], i.get("throws", 0.0)) for i in infos]


_H: dict = {}


def _harness_side(args):
    npz, opp, k, seed, greedy, arenas = args
    from tournament.backends import SimBackend
    from allen_bot.field_eval import sd_backend
    from allen_bot.submission_v2 import AllenBotV2

    if "be" not in _H:
        _H["be"] = {}
    arena = arenas[(k // 2) % len(arenas)]  # both seats on every map
    if arena not in _H["be"]:
        _H["be"][arena] = sd_backend(SimBackend(record_replays=False))
    be = _H["be"][arena]
    if "me" not in _H:  # one build per process: map setup (0.3-0.9 s) is cached inside the bots
        os.environ["ALLEN_BOT_NUMPY"] = "1"  # the bot without the Rust code of training, or the two sides would share its mistakes
        _H["me"] = AllenBotV2(weights_path=npz, greedy=greedy)
        if opp == "mickbot":
            from allen_bot.mickbot import MickBot
            _H["ob"] = MickBot()
        elif opp == "juker":
            from allen_bot.juker import Juker
            _H["ob"] = Juker()
        elif opp.startswith("rival:"):
            from allen_bot.rival import load
            _H["ob"] = load(opp[6:])
        else:
            _H["ob"] = AllenBotV2(weights_path=opp)  # pool nets act greedily in training too
    me, ob = _H["me"], _H["ob"]
    me.seed = seed  # reset() at round start reseeds from this
    if not opp.startswith("rival:"):
        ob.seed = seed + 101
    seat = k % 2
    agents = [me, ob] if seat == 0 else [ob, me]
    r = be.play_round(agents, arena, seed)
    return (float(r.winner_seat == seat), float(r.winner_seat is None), r.ticks, r.kills[seat], seat, arena)


SAMPLE = 48  # rounds of the batched way that the tournament harness plays as well: every map from both seats, four times
ODD = 1  # of them that may come out otherwise (the two add the same numbers in another order: 1e-5 in a logit)


def _side_by_side(npz: str, opp: str, n: int, seed: int, greedy: bool, arenas: list[str], procs: int) -> list | None:
    """The harness's own rounds, many at a time (quickexam.py): the same maps, seats, dice and rules for a fraction of the time. Rows as `_harness_side`,
    without who gets the kill.
    None: not on this machine or not against this opponent; ALLEN_OLD_EXAM=1: not wanted."""
    from allen_bot import quickexam as Q
    him = {"mickbot": ("bot", "mick"), "juker": ("bot", "juker")}.get(opp) or (("net", opp, True) if opp.endswith(".npz") else None)
    if him is None or os.environ.get("ALLEN_OLD_EXAM") == "1" or not set(arenas) <= set(Q.MAPS) or not Q.available():
        return None
    jobs = [("me", "him", 2 * Q.MAPS.index(arenas[(k // 2) % len(arenas)]) + k % 2, seed + k) for k in range(n)]
    return [(float(w == k % 2), float(w is None), t, float("nan"), k % 2, Q.MAPS[k // 2])
            for (_, _, k, _), w, _, t in Q.exam({"me": ("net", npz, greedy), "him": him}, jobs, procs)]


def harness_rounds(npz: str, opp: str, n: int, seed: int, greedy: bool, arenas: list[str], procs: int, pool, quick: list | None) -> tuple[list, str]:
    """n rounds of the real match and how they were played. The batched rounds use the input code training uses, so alone they could not show that this code is wrong:
    the harness, with the match bot's own code, plays the first of the same rounds too, and they have to come out the same, to the tick. If not, it plays them all."""
    def play(ks) -> list:
        ks = sorted(ks, key=lambda k: -quick[k][2]) if quick else list(ks)  # the longest first: a round of half a minute that begins last is waited for (Speed 26)
        got = dict(zip(ks, pool.imap(_harness_side, [(npz, opp, k, seed + k, greedy, arenas) for k in ks], chunksize=1)))  # imap: a round that cannot be played is said at once, `map` plays all the others first
        return [got[k] for k in sorted(got)]
    if quick is None:
        return play(range(n)), "all in the harness"
    m = min(SAMPLE, n)
    real = play(range(m))
    odd = sum(a[:3] + a[4:] != b[:3] + b[4:] for a, b in zip(real, quick))  # won, drawn, ticks, seat, map
    if odd > ODD:
        return real + play(range(m, n)), f"all in the harness: side by side {odd} of {m} came out otherwise"
    return real + quick[m:], f"side by side, {m - odd} of {m} the same in the harness"


def _ci(p: float, n: int) -> float:
    p = (p * n + 2) / (n + 4)  # two more wins and two more losses (Agresti-Coull): no win in 48 rounds is not 0 +- 0
    return 1.96 * math.sqrt(p * (1 - p) / (n + 4))


def fair(infos: list[dict], envs: int, need: int = 0) -> list[dict] | None:
    """The same number of rounds from every match, at least `need`; None = not there yet. "The first N rounds to finish" are mostly the short ones."""
    by: list[list] = [[] for _ in range(envs)]
    for i in infos:
        by[i["env"]].append(i)
    k = min(map(len, by))
    return None if k < max(need, 1) else [i for x in by for i in x[:k]]


def _row(label: str, R: list, arenas: list[str], **kw) -> dict:
    X = np.asarray([x[:5] for x in R], float)
    sel = lambda m: X[m, 0].mean() if m.any() else float("nan")
    ar = np.asarray([x[5] for x in R])
    w = X[:, 0].mean()
    return dict(side=label, **kw, n=len(X), win=round(w, 3), ci95=round(_ci(w, len(X)), 3), draw=round(X[:, 1].mean(), 3),
                ticks=round(X[:, 2].mean(), 1), kills=round(float(np.nanmean(X[:, 3])), 3),
                win_seat0=round(sel(X[:, 4] == 0), 3), win_seat1=round(sel(X[:, 4] == 1), 3),
                per_arena={a: round(float(sel(ar == a)), 3) for a in arenas})


def verdict(T: list, H: list, tol: float) -> list[tuple[str, float, float, float, bool]]:
    """(check, training value, harness value, allowed gap, ok). The noise bands are 2.6 (3 per map) standard errors of the
    difference, because one gate run makes about ten comparisons."""
    t, h = np.asarray([x[:5] for x in T], float), np.asarray([x[:5] for x in H], float)
    at, ah = np.asarray([x[5] for x in T]), np.asarray([x[5] for x in H])
    out = []

    def check(name, x, y, floor, z):
        if len(x) < 10 or len(y) < 10:
            return
        lim = max(floor, z * math.sqrt(x.var() / len(x) + y.var() / len(y)))
        out.append((name, float(x.mean()), float(y.mean()), lim, bool(abs(x.mean() - y.mean()) <= lim)))

    check("win", t[:, 0], h[:, 0], tol, 2.6)
    for s in (0, 1):
        check(f"win seat{s}", t[t[:, 4] == s, 0], h[h[:, 4] == s, 0], tol, 2.6)
    for m in sorted(set(at) & set(ah)):
        check(f"win {m}", t[at == m, 0], h[ah == m, 0], 0.10, 3.0)
    check("draw", t[:, 1], h[:, 1], 0.03, 2.6)
    check("ticks", t[:, 2], h[:, 2], 0.05 * h[:, 2].mean(), 2.6)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("opp")
    ap.add_argument("--episodes", type=int, default=800, help="games per side (half from each half of the map)")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--tol", type=float, default=0.07)
    ap.add_argument("--seed", type=int, default=20261221)
    a = ap.parse_args()
    os.environ.setdefault("ALLEN_BIAS_DIR", "1")  # the deployed route input (submission_v2); xs.sh trains with it
    os.environ["ALLEN_ARENAS"] = real_maps(os.environ.get("ALLEN_ARENAS", "rooms,maze,enclosed"))
    from allen_bot.submission_v2 import export

    tmp = tempfile.mkdtemp()
    npz = os.path.join(tmp, "me.npz")
    export(a.ckpt, npz)
    opp_h = a.opp
    if a.opp.endswith(".pt"):
        opp_h = os.path.join(tmp, "opp.npz")
        export(a.opp, opp_h)
    arenas = [x.strip() for x in os.environ["ALLEN_ARENAS"].split(",") if x.strip()]
    parts = 2 * max(2, math.ceil(a.procs / 2))  # up to 4 processes: the same rounds, however many there are
    per = math.ceil(a.episodes / parts)
    quick = _side_by_side(npz, opp_h, a.episodes, a.seed, a.greedy, arenas, a.procs)  # it forks: before the pool and its threads are there
    ctx = crew(*CHECKS)
    with ctx.Pool(a.procs) as pool:
        tr = pool.map_async(_train_side, [(a.ckpt, a.opp, per, a.seed + 7919 * i, a.greedy, 16, i % 2) for i in range(parts)], chunksize=1)
        hr, how = harness_rounds(npz, opp_h, a.episodes, a.seed, a.greedy, arenas, a.procs, pool, quick)  # who is done with the training side begins here
        tr = [x for part in tr.get() for x in part]
    tr = [x[:5] + (arenas[x[5]],) + x[6:] for x in tr]
    name = lambda s: s.split("runs/")[-1]
    print(json.dumps(_row("training_env", tr, arenas, net=name(a.ckpt), opp=name(a.opp), throws=round(float(np.mean([x[6] for x in tr])), 2))), flush=True)
    print(json.dumps(_row("tournament_harness", hr, arenas, how=how)), flush=True)
    V = verdict(tr, hr, a.tol)
    ok = all(v[4] for v in V)
    fmt = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.3f}"
    for n, x, y, lim, o in V:
        print(f"  {'ok  ' if o else 'FAIL'} {n:14s} training {fmt(x)} vs harness {fmt(y)} (allowed gap {fmt(lim)})", flush=True)
    print(f"GATE {'PASS' if ok else 'FAIL'}: training {V[0][1]:.3f} vs harness {V[0][2]:.3f}"
          + ("" if ok else "; failed: " + ", ".join(v[0] for v in V if not v[4])), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
