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


# ---------------------------------------------------------------- portals (Maze), set up directly in the sim
MAZE_SEED = next(s for s in range(200000, 200100) if ml.layout(s)[0] == "maze")


def _maze(kw, mick_at, enemy_at):
    """MickBot in seat 0 on Maze, both idle through the spawn, then placed. -> (bot, round)"""
    from allen_bot.mickbot import MickBot
    bot = MickBot(**kw)
    r = ml.Round(MAZE_SEED, {0: bot})
    for _ in range(80):
        a = r.acts()
        a[:] = 0
        r.step(a)
    r.env._sim.set_player_state(0, {"x": mick_at[0], "y": mick_at[1]})
    r.env._sim.set_player_state(1, {"x": enemy_at[0], "y": enemy_at[1]})
    return bot, r


def _p(r, i):
    return r.env.get_snapshot()["players"][i]


def test_portal_exit_point():
    """The bot's portal table matches the sim: a walk into the right portal comes out at its exit point."""
    bot, r = _maze({}, (0.0, 8.0), (10.5, 2.0))
    tp = next(t for t in bot.portals if t["n"][0] > 0)
    for _ in range(40):
        a = r.acts()
        a[:] = 0
        a[1, 0] = 1.0
        before = _p(r, 1)["x"]
        r.step(a)
        p = _p(r, 1)
        if abs(p["x"] - before) > 8:
            assert abs(p["x"] - tp["X"][0]) < 0.2 and abs(p["y"] - tp["X"][1]) < 0.05
            return
    raise AssertionError("the walker never went through the portal")


@pytest.mark.parametrize("mick_at,enemy_at", [((8.0, 3.5), (-5.0, -5.1)), ((-4.0, -5.1), (9.0, 2.0))])
def test_portal_route(mick_at, enemy_at):
    """The portal is the short way to a far enemy: walk through it (on foot it takes ~95 ticks, through it ~45)."""
    bot, r = _maze({}, mick_at, enemy_at)
    for i in range(70):
        a = r.acts()
        a[1] = 0
        r.step(a)
        p, e = _p(r, 0), _p(r, 1)
        if ((p["x"] - e["x"]) ** 2 + (p["y"] - e["y"]) ** 2) ** 0.5 < 3.0:
            return
    raise AssertionError(f"not at the enemy after 70 ticks (portal_route={bot.stats.get('portal_route')})")


def test_portal_dash_seen():
    """A dash into the far portal comes out next to us: a dash rule answers while the dasher is still on the far side."""
    bot, r = _maze({}, (-6.5, -5.13), (10.9, 2.0))
    for i in range(16):
        a = r.acts()
        if i < 10:
            a[0] = 0
        a[1] = 0
        a[1, 0] = float(i in (9, 10))
        a[1, 3] = float(i == 10)
        if i > 10 and bot.why.startswith("1c"):
            assert _p(r, 1)["x"] > 0, "answered only after the dasher came out of the portal"
            return
        r.step(a)
    raise AssertionError("no dash rule fired")


def test_portal_disc_parried():
    """A charged throw through the far portal lands on us from the near portal: parry it (portal=0 dies here)."""
    bot, r = _maze({}, (-6.5, -5.13), (9.5, 2.0))
    for i in range(120):
        a = r.acts()
        a[0, 0:2] = 0  # stand in its line; slashing is still ours
        a[0, 3] = 0
        a[1] = 0
        a[1, 0] = 1.0 if i < 2 else 0.3 if i < 32 else 0.0
        a[1, 2] = float(2 <= i < 32)
        r.step(a)
        assert _p(r, 0)["alive"], f"killed at tick {i}: {r.kills}"
        if r.done:
            break
    assert bot.stats.get("portal_disc", 0) > 0
