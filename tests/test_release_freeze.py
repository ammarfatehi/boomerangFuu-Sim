"""release/2026-12-20 is frozen: the bot interface and the simulator must match the pinned fingerprint.

If this fails, your change alters what bots see or how the game plays. That is only allowed under
RELEASE.md (critical fix, PR titled [sim change] / [interface change], re-pin with
`python -m tournament.release --write` in the same PR).
"""

from __future__ import annotations

import pytest

from tournament.release import check


def test_release_fingerprint_matches_pinned() -> None:
    errors, _notes = check()
    if errors:
        pytest.fail("frozen release changed:\n  " + "\n  ".join(errors[:10]))
