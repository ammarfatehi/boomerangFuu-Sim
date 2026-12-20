"""Juker as a training-pool member (`--pool-ckpts ... juker`), mirroring mickbot (allen_bot/mick_pool.py).

`snapshot.pool_member("juker")` -> `ScriptOpp("juker:1")`; the env's scripted-seat branch hands the seat to
the shared driver with kind "juker" (mick_pool.SCRIPT_KINDS). JukerDriver is that driver with juker as the
default kind, for driving juker seats directly.
"""

from __future__ import annotations

from allen_bot.mick_pool import MickDriver

JUKER_SPEC = "juker"


class JukerDriver(MickDriver):
    default_kind = "juker"
