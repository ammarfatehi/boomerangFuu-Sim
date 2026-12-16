"""CLI: python -m tournament --config tournament/example_config.json --mode duel --backend sim"""

from __future__ import annotations

import argparse
import sys

from tournament.runner import run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run a Boomerang Fu bot tournament.")
    p.add_argument("--config", required=True, help="Tournament config JSON (see tournament/example_config.json).")
    p.add_argument("--mode", required=True, choices=["duel", "ffa", "bracket"])
    p.add_argument("--backend", default="sim", choices=["sim", "live"])
    p.add_argument("--out", default=None, help="Results dir (default replays/tournaments/<name>_<mode>_<backend>). Re-run to resume.")
    p.add_argument("--seed-from", default=None, help="bracket: seed from a previous run's results dir (its standings.json).")
    p.add_argument("--only", default=None, help="Comma-separated entrant names to include.")
    p.add_argument("--validate", action="store_true", help="Run validate_agent checks on each entrant first.")
    p.add_argument("--no-replays", action="store_true")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--mock-bridge", action="store_true", help="live backend against an in-process sim-backed fake bridge.")
    args = p.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
