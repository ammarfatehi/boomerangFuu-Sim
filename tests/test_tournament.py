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
