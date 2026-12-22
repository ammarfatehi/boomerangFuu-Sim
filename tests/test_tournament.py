"""Smoke tests for the tournament runner (sim backend, built-in bots)."""

import json
from types import SimpleNamespace

from tournament.runner import bracket_seed_order, run


def _args(cfg, out, mode, **kw):
    base = dict(config=str(cfg), mode=mode, backend="sim", out=str(out), seed_from=None, only=None,
                validate=False, no_replays=True, host=None, port=None, mock_bridge=False)
    base.update(kw)
    return SimpleNamespace(**base)


def _cfg(tmp_path):
    cfg = {"name": "t", "seed": 1, "arenas": ["rooms"], "game": {"max_ticks": 900},
           "entrants": [{"name": n, "spec": f"bot:{n}"} for n in ("chaser", "spammer", "random")],
           "duel": {"rounds_to_win": 1, "extra_rounds_for_draws": 0}, "ffa": {"rounds_per_match": 2},
           "bracket": {"rounds_to_win": 1, "extra_rounds_for_draws": 0}}
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    return p


def test_seed_order():
    assert bracket_seed_order(4) == [0, 3, 1, 2]
    assert sorted(bracket_seed_order(5)) == list(range(8))


def test_duel_ffa_bracket_and_resume(tmp_path):
    cfg = _cfg(tmp_path)
    duel = run(_args(cfg, tmp_path / "duel", "duel"))
    assert duel["matches"] == 3 and len(duel["standings"]) == 3
    lines = (tmp_path / "duel" / "matches.jsonl").read_text().splitlines()
    run(_args(cfg, tmp_path / "duel", "duel"))  # resume: nothing replayed
    assert (tmp_path / "duel" / "matches.jsonl").read_text().splitlines() == lines
    ffa = run(_args(cfg, tmp_path / "ffa", "ffa"))
    assert sum(r["rounds"] for r in ffa["standings"]) == 6
    br = run(_args(cfg, tmp_path / "br", "bracket", seed_from=str(tmp_path / "duel")))
    assert br["champion"] in {"chaser", "spammer", "random"} and br["matches"] == 2


def test_live_backend_plays_game_scored_matches_on_mock_bridge(tmp_path, monkeypatch):
    """Real-game path (same code as the Bot Match tab) against the game-like mock bridge:
    the game's scoreboard decides the match, and FFA standings follow the game's winner."""
    def no_real_game(*args):
        raise AssertionError("A mock match must not start or focus the real game")

    monkeypatch.setattr("scripts.real_match.ensure_game", no_real_game)
    cfg = tmp_path / "t.json"
    cfg.write_text(json.dumps({
        "name": "livemock", "seed": 3,
        "entrants": [{"name": "a", "spec": "bot:chaser"}, {"name": "b", "spec": "bot:spammer"},
                     {"name": "c", "spec": "bot:chaser"}],
        "arenas": ["rooms"], "duel": {"rounds_to_win": 1}, "ffa": {"score_goal": 2},
        "live": {"round_cap": 20}}), encoding="utf-8")
    for mode in ("duel", "ffa"):
        out = run(_args(cfg, tmp_path / mode, mode, backend="live", mock_bridge=True))
        ms = [json.loads(x) for x in (tmp_path / mode / "matches.jsonl").read_text().splitlines()]
        goal = 1 if mode == "duel" else 2
        for m in ms:
            assert m["winner"] in m["players"]
            assert m["game_scores"][m["winner"]] >= goal
            assert m["rounds"]
        assert out["standings"][0]["match_wins"] >= 1


def test_live_match_does_not_count_a_dash_over_water_as_a_death(monkeypatch):
    """The game reports "Falling" while a player is over water, and they can still dash out. Counting that
    as a death ended the round early and left the last two bots standing still until sudden death."""
    import asyncio

    from scripts import botmatch_server as bm
    from scripts.run_live_game import MockBfuBridgeServer

    truth: dict[int, str] = {}
    fell = set()
    real_tick = MockBfuBridgeServer._snapshot_to_bridge_tick

    def tick_with_splash(self, *args, **kwargs):
        msg = real_tick(self, *args, **kwargs)
        for p in msg["players"]:
            truth[p["slot"]] = p["state"]
            if p["slot"] in (1, 2) and p["state"] == "Alive" and 20 <= seen.setdefault(msg["round"], 0) < 60:
                p["state"] = "Falling"
                fell.add(p["slot"])
        seen[msg["round"]] = seen.get(msg["round"], 0) + 1
        return msg

    seen: dict[int, int] = {}
    monkeypatch.setattr(MockBfuBridgeServer, "_snapshot_to_bridge_tick", tick_with_splash)
    wrong, rounds = [], []

    async def send(m):
        if m.get("type") == "round_end" and not m.get("timed_out"):
            rounds.append(m)
            wrong.extend((m["round"], s) for s in m["elimination_order"] if truth.get(s) == "Alive")

    class NoInbox:
        def poll(self):
            return None

        async def wait_for(self, *types):
            return None

    server = MockBfuBridgeServer(seed=3)
    server.start()
    try:
        cfg = {"players": ["bot:chaser", "bot:spammer", "bot:chaser"], "names": ["a", "b", "c"], "arenas": ["rooms"],
               "score_goal": 1, "backend": "live", "powerups": False, "victory": "survival", "mock": True,
               "bridge_host": server.host, "bridge_port": server.port, "round_cap": 20}
        asyncio.run(asyncio.wait_for(bm._live_match(cfg, send, NoInbox()), 120))
    finally:
        server.stop()
    assert fell == {1, 2} and rounds
    assert not wrong, f"players counted dead while alive (round, slot): {wrong}"


def test_find_submissions_manifest_single_file_and_problems(tmp_path):
    from tournament.submissions import find_submissions

    (tmp_path / "alice").mkdir()
    (tmp_path / "alice" / "alice_bot").mkdir()
    (tmp_path / "alice" / "alice_bot" / "__init__.py").write_text("")
    (tmp_path / "alice" / "bot.json").write_text(json.dumps({"name": "Alice", "spec": "alice_bot/p.py:Bot"}))
    (tmp_path / "bob").mkdir()
    (tmp_path / "bob" / "policy.onnx").write_bytes(b"")
    (tmp_path / "carol").mkdir()
    (tmp_path / "carol" / "a.py").write_text("")
    (tmp_path / "carol" / "b.py").write_text("")
    (tmp_path / "dan").mkdir()
    (tmp_path / "dan" / "alice_bot").mkdir()
    (tmp_path / "dan" / "alice_bot" / "__init__.py").write_text("")
    (tmp_path / "dan" / "bot.json").write_text(json.dumps({"name": "Dan", "spec": "x.onnx"}))
    ents, problems = find_submissions(tmp_path)
    by = {e["name"]: e for e in ents}
    assert by["Alice"]["spec"].endswith("alice/alice_bot/p.py:Bot")
    assert by["Alice"]["path"].endswith("/alice")
    assert by["bob"]["spec"].endswith("bob/policy.onnx")
    assert "carol" not in by
    assert any("carol" in p for p in problems)
    assert any("alice_bot" in p and "dan" in p for p in problems)


def test_round_difference_excludes_draws_and_timeouts():
    from tournament.runner import standings

    players = ["a", "b"]
    rounds = [
        {"winner": w, "timed_out": timeout, "placements": {"a": 1, "b": 2}}
        for w, timeout in [("a", False), (None, True), (None, False)]
    ]
    zero = dict.fromkeys(players, 0)
    match = dict(players=players, winner="a", rounds=rounds, round_wins={"a": 1, "b": 0},
                 kills=zero, points=zero)
    a, b = standings("duel", [match], players)
    assert (a["round_losses"], b["round_losses"]) == (0, 1)
    assert a["rounds"] == b["rounds"] == 3


def test_resume_does_not_reuse_another_arena(tmp_path):
    cfg = _cfg(tmp_path)
    out = tmp_path / "duel"
    run(_args(cfg, out, "duel"))
    params = json.loads(cfg.read_text())
    params["arenas"] = ["maze"]
    cfg.write_text(json.dumps(params))
    run(_args(cfg, out, "duel"))
    results = [json.loads(line) for line in (out / "matches.jsonl").read_text().splitlines()]
    assert [m["arena"] for m in results[-3:]] == ["maze"] * 3


def test_sim_ffa_plays_to_the_game_score_goal(tmp_path):
    """With ffa.score_goal the sim plays the real game's match: first to the goal (bfu_sim.scoring)."""
    raw = json.loads(_cfg(tmp_path).read_text())
    raw["ffa"] = {"score_goal": 1}
    raw["game"] = {"max_ticks": 1800}
    cfg = tmp_path / "goal.json"
    cfg.write_text(json.dumps(raw))
    run(_args(cfg, tmp_path / "ffa_goal", "ffa"))
    m = json.loads((tmp_path / "ffa_goal" / "matches.jsonl").read_text().splitlines()[0])
    if m["winner"] is not None:
        assert m["points"][m["winner"]] >= 1
        assert sum(v >= 1 for v in m["points"].values()) == 1
