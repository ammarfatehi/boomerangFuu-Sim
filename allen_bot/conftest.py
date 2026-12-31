"""The tests take the match bot as the reference for the Rust code, so there it is numpy (fastbot.py). test_fastbot.py turns it on."""
import os
import sys

os.environ.setdefault("ALLEN_BOT_NUMPY", "1")


def pytest_configure(config):
    if sys.platform == "win32" and not os.environ.get("ALLEN_TEST_HERE"):
        import pytest
        raise pytest.UsageError("NOT RUN: tests run on the laptop, where they slow nothing down and take a fraction of the time: `bfu test` for all that you changed, `bfu test edges env.py` for these "
                                "(uncommitted changes go along; bfu help test). ALLEN_TEST_HERE=1: here all the same")
    from allen_bot.cores import aside
    aside()  # Speed 11: on the PC beside the trainings, not over them


def pytest_collection_modifyitems(items):
    """`bfu test` plays a long file in parts, side by side: BFU_PART=1/4 is every fourth test from the second on"""
    i, _, n = os.environ.get("BFU_PART", "0/1").partition("/")
    items[:] = items[int(i)::int(n)]
