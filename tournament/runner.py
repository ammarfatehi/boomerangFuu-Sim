"""Tournament runner: schedules matches for a mode, plays them on a backend, keeps standings.

Modes
- duel:    1v1 round robin. Every pair plays `games_per_pair` matches; a match is first to
           `rounds_to_win` round wins (seats swap every round, arena rotates per match).
- ffa:     free-for-all pods of up to 6. A match is `rounds_per_match` rounds on one arena;
           each kill scores a point (the real game's FFA rule); placement is kept as a tiebreak stat.
- bracket: single-elimination 1v1 knockout, first to `rounds_to_win`. Seeded from a previous
           duel run's standings (`--seed-from`) or config order.

Results are appended to `<out>/matches.jsonl` after every match, so re-running the same command
with the same `--out` skips finished matches (important for long live-game runs).
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tournament.backends import RoundResult
from training.agents import load_agent

MAX_SEATS = 6


@dataclass
class Entrant:
    name: str
    spec: str
    owner: str = ""
    agent: Any = None


def load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    names = [e["name"] for e in cfg.get("entrants", [])]
    if len(names) != len(set(names)):
        raise ValueError("entrant names must be unique")
    if len(names) < 2:
        raise ValueError("need at least 2 entrants")
    return cfg


def load_entrants(cfg: dict[str, Any], base_dir: Path, *, validate: bool = False) -> list[Entrant]:
    out: list[Entrant] = []
    for e in cfg["entrants"]:
        spec = str(e["spec"])
        if not spec.lower().startswith("bot:"):
            # paths in the config are relative to the config file
            head, sep, cls = spec.partition(":") if not (len(spec) > 1 and spec[1] == ":") else (spec, "", "")
            p = Path(head)
            if not p.is_absolute() and (base_dir / p).exists():
                spec = str((base_dir / p).resolve()) + (sep + cls if sep else "")
        if e.get("path") and str(e["path"]) not in sys.path:
            sys.path.append(str(e["path"]))  # the bot's package root, after this repo's modules
        ent = Entrant(name=e["name"], spec=spec, owner=e.get("owner", ""))
        ent.agent = load_agent(spec)
        if validate:
            from scripts.validate_agent import validate_agent_instance

            rep = validate_agent_instance(ent.agent, agent_label=ent.name, benchmark_iters=200)
            if not rep.passed:
                raise ValueError(f"entrant {ent.name} failed validation: {rep}")
        out.append(ent)
    return out


# ---------------------------------------------------------------------------- scheduling
def schedule_duel(names: list[str], arenas: list[str], games_per_pair: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    pairs = list(itertools.combinations(names, 2)) * games_per_pair
    order = rng.permutation(len(pairs))
    out = []
    for k, idx in enumerate(order):
        a, b = pairs[int(idx)]
        if rng.random() < 0.5:
            a, b = b, a
        out.append({"id": f"duel_{k:04d}", "players": [a, b], "arena": arenas[k % len(arenas)]})
    return out


def schedule_ffa(names: list[str], arenas: list[str], matches: int | None, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    if len(names) <= MAX_SEATS:
        return [
            {"id": f"ffa_{k:04d}", "players": [names[int(i)] for i in rng.permutation(len(names))], "arena": arena}
            for k, arena in enumerate(arenas)
        ]
    n_matches = matches or math.ceil(len(names) / MAX_SEATS) * len(arenas)
    played = {n: 0 for n in names}
    out = []
    for k in range(n_matches):
        tie = rng.random(len(names))
        pod = sorted(names, key=lambda n: (played[n], tie[names.index(n)]))[:MAX_SEATS]
        for n in pod:
            played[n] += 1
        pod = [pod[int(i)] for i in rng.permutation(len(pod))]
        out.append({"id": f"ffa_{k:04d}", "players": pod, "arena": arenas[k % len(arenas)]})
    return out


def bracket_seed_order(n: int) -> list[int]:
    """Standard bracket positions for seeds 0..size-1 (1v8, 4v5, 2v7, 3v6 ...)."""
    order = [0]
    size = 1
    while size < n:
        size *= 2
        order = [x for s in order for x in (s, size - 1 - s)]
    return order


# ---------------------------------------------------------------------------- matches
class _SeatView:
    """Presents a players-indexed DeathMatchScore to a round whose seats are rotated."""

    def __init__(self, score: Any, seat_of: list[int]) -> None:
        self.score, self.seat_of = score, seat_of
        self.player_of = {s: i for i, s in enumerate(seat_of)}
        self.decided = False

    def shielded_seats(self) -> list[int]:
        return [self.seat_of[i] for i in self.score.shielded_seats()]

    def process_events(self, events: list[dict], alive: list[bool], celebrate: list[bool]) -> bool:
        def pid(x: Any) -> Any:
            return self.player_of.get(x) if isinstance(x, int) else None

        evs = [{**e, "killer_id": pid(e.get("killer_id")), "victim_id": pid(e.get("victim_id"))} for e in events]
        a = [alive[s] for s in self.seat_of]
        c = [celebrate[s] for s in self.seat_of]
        self.decided = self.score.process_events(evs, a, c)
        return self.decided


def play_match(backend: Any, sched: dict, entrants: dict[str, Entrant], mode: str, cfg: dict,
               seed: int, replay_dir: Path | None) -> dict:
    if getattr(backend, "whole_matches", False):
        return _play_live_match(backend, sched, entrants, mode, cfg)
    players: list[str] = sched["players"]
    arena = sched["arena"]
    n = len(players)
    rounds: list[dict] = []
    wins = {p: 0 for p in players}
    points = {p: 0 for p in players}
    kills = {p: 0 for p in players}
    score = None
    if mode == "ffa" and cfg.get("score_goal"):
        # the real game's match: first to `score_goal` kills, with its tiebreaker (bfu_sim.scoring)
        from bfu_sim.scoring import DeathMatchScore

        score = DeathMatchScore(n, int(cfg["score_goal"]), str(cfg.get("victory", "kills")))
        n_rounds = int(cfg.get("max_rounds", 60))
        to_win = None
    elif mode == "ffa":
        n_rounds = int(cfg.get("rounds_per_match", 5))
        to_win = None
    else:
        to_win = int(cfg.get("rounds_to_win", 3))
        n_rounds = 2 * to_win - 1 + int(cfg.get("extra_rounds_for_draws", 4))
    try:
        for r in range(n_rounds):
            # duel: swap seats every round; ffa: rotate seats
            seating = players[r % n:] + players[: r % n]
            absent: list[int] = []
            if score is not None:
                seat_of = [seating.index(p) for p in players]  # scorer is indexed by players order
                seat_score = _SeatView(score, seat_of)
                absent = [seat_of[i] for i in range(n) if i not in score.round_seats()]
                res: RoundResult = backend.play_round([entrants[p].agent for p in seating], arena, seed + 1009 * r,
                                                      scorer=seat_score, absent=absent)
                if not seat_score.decided:
                    ls = res.alive_at_end[0] if len(res.alive_at_end) == 1 else None
                    score.end_round(players.index(seating[ls]) if ls is not None else None)
            else:
                res = backend.play_round([entrants[p].agent for p in seating], arena, seed + 1009 * r)
            places = res.placements(n)
            for s_ in absent:  # sat out a tiebreaker round: ranks last
                places[s_] = n
            row = {
                "round": r + 1,
                "seats": seating,
                "winner": seating[res.winner_seat] if res.winner_seat is not None else None,
                "placements": {seating[s]: places[s] for s in range(n)},
                "kills": {seating[s]: res.kills[s] for s in range(n)},
                "ticks": res.ticks,
                "timed_out": res.timed_out,
                "infer_ms_max": {seating[s]: res.infer_ms_max[s] for s in range(n)} if res.infer_ms_max else {},
            }
            rounds.append(row)
            if row["winner"]:
                wins[row["winner"]] += 1
            for p in players:
                points[p] += row["kills"][p]  # a point per kill, like the real game
                kills[p] += row["kills"][p]
            if replay_dir is not None and res.replay is not None:
                from bfu_sim.replay import save_replay

                save_replay(res.replay, replay_dir / f"{sched['id']}_r{r + 1}.json")
            tag = row["winner"] or "draw"
            print(f"  {sched['id']} {arena} round {r + 1}: {tag} ({res.ticks} ticks)", flush=True)
            if to_win is not None and max(wins.values()) >= to_win:
                break
            if score is not None and score.over:
                break
    finally:
        backend.end_match()

    winner = None
    if score is not None:
        points = {p: score.net(i) for i, p in enumerate(players)}
        winner = players[score.champion] if score.champion is not None else None
    if to_win is not None:
        top = max(wins.values())
        leaders = [p for p in players if wins[p] == top]
        winner = leaders[0] if len(leaders) == 1 else None
        if winner is None:  # still tied after draw rounds: most kills, then lower seed (first listed)
            winner = max(leaders, key=lambda p: (kills[p], -players.index(p)))
    return {**sched, "rounds": rounds, "round_wins": wins, "points": points, "kills": kills, "winner": winner}


def _play_live_match(backend: Any, sched: dict, entrants: dict[str, Entrant], mode: str, cfg: dict) -> dict:
    """One real-game match: the game plays to its own score goal (a point per kill by default)."""
    players: list[str] = sched["players"]
    n = len(players)
    goal = int(cfg.get("score_goal") or cfg.get("rounds_to_win") or 5)
    specs = [entrants[p].spec for p in players]
    try:
        res = backend.play_match(specs, players, sched["arena"], goal)
    except TimeoutError as e:  # a stuck game: replay the match once from scratch (stop_match + start_match)
        print(f"  {e} -- replaying the match once", flush=True)
        res = backend.play_match(specs, players, sched["arena"], goal)
    rounds = []
    wins = {p: 0 for p in players}
    points = {p: 0 for p in players}
    kills = {p: 0 for p in players}
    for k, rd in enumerate(res["rounds"], 1):
        order = list(rd.get("elimination_order") or [])
        # placements: survivor first, then reverse elimination order; anyone unaccounted ties last
        w = rd.get("winner")
        rank = ([w] if w is not None else []) + [s for s in range(n) if s not in order and s != w] + \
            [s for s in order[::-1] if s != w]
        places = {players[s]: i + 1 for i, s in enumerate(rank)}
        winner = players[rd["winner"]] if rd.get("winner") is not None else None
        row = {"round": k, "seats": players, "winner": winner, "placements": places,
               "kills": {players[s]: int(rd["kills"][s]) for s in range(n)},
               "seconds": rd.get("seconds"), "play_seconds": rd.get("play_seconds"), "decided_seconds": rd.get("decided_seconds"), "timed_out": bool(rd.get("timed_out")),
               "game_scores": {players[s]: int(rd["scores"][s]) for s in range(n)}}
        rounds.append(row)
        if winner:
            wins[winner] += 1
        for p in players:
            points[p] += row["kills"][p]  # a point per kill, like the real game
            kills[p] += row["kills"][p]
    return {**sched, "rounds": rounds, "round_wins": wins, "points": points, "kills": kills,
            "game_scores": {players[s]: int(res["scores"][s]) for s in range(n)},
            "winner": players[res["winner"]]}


# ---------------------------------------------------------------------------- standings
def _elo(results: list[dict], names: list[str], k: float = 32.0) -> dict[str, float]:
    rating = {n: 1500.0 for n in names}
    for m in results:
        if len(m["players"]) != 2 or not m.get("winner"):
            continue
        a, b = m["players"]
        ea = 1 / (1 + 10 ** ((rating[b] - rating[a]) / 400))
        sa = 1.0 if m["winner"] == a else 0.0
        rating[a] += k * (sa - ea)
        rating[b] -= k * (sa - ea)
    return {n: round(r, 1) for n, r in rating.items()}


def standings(mode: str, results: list[dict], names: list[str]) -> list[dict]:
    rows = {n: {"name": n, "matches": 0, "match_wins": 0, "rounds": 0, "round_wins": 0, "round_losses": 0,
                "points": 0, "kills": 0, "place_sum": 0, "game_points": 0} for n in names}
    for m in results:
        for p in m["players"]:
            r = rows[p]
            r["matches"] += 1
            r["match_wins"] += int(m.get("winner") == p)
            r["round_wins"] += m["round_wins"][p]
            r["points"] += m["points"][p]
            r["kills"] += m["kills"][p]
            r["game_points"] += int(m.get("game_scores", {}).get(p, 0))
            for rd in m["rounds"]:
                r["rounds"] += 1
                if rd["winner"] is not None and rd["winner"] != p:
                    r["round_losses"] += 1
                r["place_sum"] += rd["placements"][p]
    elo = _elo(results, names) if mode != "ffa" else {}
    out = []
    for r in rows.values():
        r["avg_place"] = round(r["place_sum"] / r["rounds"], 2) if r["rounds"] else None
        if elo:
            r["elo"] = elo[r["name"]]
        del r["place_sum"]
        out.append(r)
    if mode == "ffa":
        # real-game matches have a winner and game points (kills); sim FFA ranks on points = kills
        key = lambda r: (r["match_wins"], r["game_points"], r["points"], r["round_wins"], -(r["avg_place"] or 99))
    else:
        key = lambda r: (r["match_wins"], r["round_wins"] - r["round_losses"], r.get("elo", 0))
    return sorted(out, key=key, reverse=True)


def format_table(mode: str, rows: list[dict], live: bool = False) -> str:
    if mode == "ffa" and not live:
        hdr = "| # | Bot | Points | Round wins | Rounds | Avg place | Kills |\n|---|---|---|---|---|---|---|"
        body = [f"| {i} | {r['name']} | {r['points']} | {r['round_wins']} | {r['rounds']} | {r['avg_place']} | {r['kills']} |"
                for i, r in enumerate(rows, 1)]
    elif mode == "ffa":
        hdr = ("| # | Bot | Match wins | Game pts | Place pts | Round wins | Rounds | Avg place | Kills |\n"
               "|---|---|---|---|---|---|---|---|---|")
        body = [f"| {i} | {r['name']} | {r['match_wins']} | {r['game_points']} | {r['points']} | {r['round_wins']} | "
                f"{r['rounds']} | {r['avg_place']} | {r['kills']} |"
                for i, r in enumerate(rows, 1)]
    else:
        hdr = "| # | Bot | Match W-L | Round W-L | Elo | Kills |\n|---|---|---|---|---|---|"
        body = [f"| {i} | {r['name']} | {r['match_wins']}-{r['matches'] - r['match_wins']} | "
                f"{r['round_wins']}-{r['round_losses']} | {r.get('elo', '')} | {r['kills']} |"
                for i, r in enumerate(rows, 1)]
    return "\n".join([hdr, *body])


# ---------------------------------------------------------------------------- driver
class ResultLog:
    def __init__(self, out_dir: Path) -> None:
        self.path = out_dir / "matches.jsonl"
        self.done: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    m = json.loads(line)
                    self.done[m["id"]] = m

    def add(self, m: dict) -> None:
        self.done[m["id"]] = m
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(m) + "\n")


def make_backend(backend: str, cfg: dict, args: Any) -> Any:
    from tournament.backends import LiveBackend, SimBackend

    common = cfg.get("game", {})
    if backend == "sim":
        return SimBackend(max_ticks=int(common.get("max_ticks", 5400)),
                          powerups=bool(common.get("powerups", False)),
                          record_replays=not args.no_replays,
                          spawn_jitter=float(common.get("spawn_jitter", 1.5)))
    live = cfg.get("live", {})
    extra = [str(e["path"]) for e in cfg.get("entrants", []) if e.get("path")]
    return LiveBackend(host=args.host or live.get("host", "127.0.0.1"),
                       port=int(args.port or live.get("port", 17777)),
                       powerups=bool(common.get("powerups", False)),
                       victory=str(live.get("victory", "kills")),
                       sudden_death=live.get("sudden_death"),  # None: the sim's value (45 s)
                       round_cap=float(live.get("round_cap", 100)),
                       mock=bool(args.mock_bridge), seed=int(cfg.get("seed", 0)), extra_paths=extra)


def run(args: Any) -> dict:
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    mode, backend_name = args.mode, args.backend
    mode_cfg = dict(cfg.get(mode, {}))
    seed = int(cfg.get("seed", 0))
    arenas = list(mode_cfg.get("arenas") or cfg.get("arenas") or ["rooms"])
    if backend_name == "live" and cfg.get("live", {}).get("arenas"):
        arenas = list(cfg["live"]["arenas"])

    out_dir = Path(args.out) if args.out else REPO_ROOT / "replays" / "tournaments" / f"{cfg.get('name', 'tournament')}_{mode}_{backend_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = None if args.no_replays else out_dir / "replays"
    log = ResultLog(out_dir)

    entrants_list = load_entrants(cfg, cfg_path.parent, validate=args.validate)
    if args.only:
        keep = set(args.only.split(","))
        entrants_list = [e for e in entrants_list if e.name in keep]
    entrants = {e.name: e for e in entrants_list}
    names = [e.name for e in entrants_list]
    print(f"[{mode}/{backend_name}] {len(names)} entrants: {', '.join(names)} | arenas: {', '.join(arenas)}")

    backend = make_backend(backend_name, cfg, args)
    results: list[dict] = []
    bracket_rounds: list[list[dict]] = []

    def do(sched: dict, k: int) -> dict:
        previous = log.done.get(sched["id"])
        if (previous and previous.get("backend") == backend_name
                and previous["players"] == sched["players"] and previous["arena"] == sched["arena"]):
            return previous
        print(f"> {sched['id']}: {' vs '.join(sched['players'])} on {sched['arena']}", flush=True)
        m = play_match(backend, sched, entrants, mode, mode_cfg, seed + 7919 * (k + 1), replay_dir)
        m["backend"] = backend_name
        log.add(m)
        print(f"  => winner: {m['winner'] or '-'}  points: {m['points']}", flush=True)
        return m

    try:
        if mode == "duel":
            for k, s in enumerate(schedule_duel(names, arenas, int(mode_cfg.get("games_per_pair", 1)), seed)):
                results.append(do(s, k))
        elif mode == "ffa":
            for k, s in enumerate(schedule_ffa(names, arenas, mode_cfg.get("matches"), seed)):
                results.append(do(s, k))
        elif mode == "bracket":
            seeds = names
            if args.seed_from:
                prior = json.loads((Path(args.seed_from) / "standings.json").read_text(encoding="utf-8"))
                ranked = [r["name"] for r in prior["standings"] if r["name"] in entrants]
                seeds = ranked + [n for n in names if n not in ranked]
            slots = [seeds[i] if i < len(seeds) else None for i in bracket_seed_order(len(seeds))]
            k = 0
            rnd = 1
            while len(slots) > 1:
                nxt, this_round = [], []
                for i in range(0, len(slots), 2):
                    a, b = slots[i], slots[i + 1]
                    if a is None or b is None:
                        nxt.append(a or b)
                        continue
                    s = {"id": f"bracket_r{rnd}_m{i // 2 + 1}", "players": [a, b], "arena": arenas[k % len(arenas)]}
                    m = do(s, k)
                    k += 1
                    results.append(m)
                    this_round.append(m)
                    nxt.append(m["winner"])
                bracket_rounds.append(this_round)
                slots = nxt
                rnd += 1
        else:
            raise ValueError(f"unknown mode {mode}")
    finally:
        backend.close()

    table = standings(mode, results, names)
    payload: dict[str, Any] = {"name": cfg.get("name"), "mode": mode, "backend": backend_name,
                               "arenas": arenas, "standings": table, "matches": len(results)}
    md = [f"# {cfg.get('name', 'Tournament')}: {mode} ({backend_name})", "", format_table(mode, table, live=backend_name == "live")]
    if mode == "bracket":
        champ = results[-1]["winner"] if results else names[0]
        payload["champion"] = champ
        payload["bracket"] = [[{"players": m["players"], "winner": m["winner"], "score": m["round_wins"]}
                               for m in rr] for rr in bracket_rounds]
        sc = lambda m, p: (m.get("game_scores") or m["round_wins"])[p]
        md += ["", f"**Champion: {champ}**", ""]
        for i, rr in enumerate(bracket_rounds, 1):
            md.append(f"Round {i}: " + "; ".join(
                f"{m['players'][0]} {sc(m, m['players'][0])}-{sc(m, m['players'][1])} {m['players'][1]}"
                for m in rr))
    (out_dir / "standings.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "standings.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    print(f"\nResults: {out_dir}")
    return payload
