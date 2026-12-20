"""Regression scenarios for MickBot: each is a real lost round, cut shortly before the mistake.

The round is replayed from its seed with both seats' logged actions up to the cut (MickBot shadows, so its
cooldown tracking is live), then MickBot plays against the opponent's logged actions and must meet the
scenario's expectation (default: still alive at the end tick). ~10 ms each; no opponent weights needed.

Needs the sim build the scenarios were recorded on (frozen release/2026-12-20): a scenario whose state at the
cut no longer matches is skipped as stale - re-record it with `python -m allen_bot.mick_loop pin ...`.

Run it from a checkout of that sim, with this worktree on the path only for allen_bot (this worktree's own
bfu_sim is an older build, and pytest's default import mode would pick it up):

    cd <release-sim checkout>
    PYTHONPATH="<release-sim checkout>;<this worktree>" python -m pytest -q --import-mode=importlib \
        --rootdir . <this worktree>/allen_bot/test_mick_scenarios.py
"""
import pytest

from allen_bot import mick_loop as ml

SCENARIOS = sorted(ml.SCEN_DIR.glob("*.npz"))


@pytest.mark.parametrize("path", SCENARIOS, ids=[p.stem for p in SCENARIOS])
def test_scenario(path):
    sc = ml.load_scenario(path)
    res = ml.run_scenario(sc)
    if res["stale"]:
        pytest.skip("stale: the sim no longer reproduces this scenario's state at the cut; re-record it")
    err = ml.check_scenario(sc, res)
    assert err is None, f"{sc['name']} ({sc['opp']} seed {sc['seed']}, {sc['note']}): {err}\n" + "\n".join(map(str, res["why"][-25:]))
