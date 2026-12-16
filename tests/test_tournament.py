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


def test_live_backend_plays_game_scored_matches_on_mock_bridge(tmp_path):
    """Real-game path (same code as the Bot Match tab) against the game-like mock bridge:
    the game's scoreboard decides the match, and FFA standings follow the game's winner."""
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
