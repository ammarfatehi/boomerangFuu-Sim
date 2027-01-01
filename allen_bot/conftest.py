"""The tests take the match bot as the reference for the Rust code, so there it is numpy (fastbot.py). test_fastbot.py turns it on."""
import json
import os
import sys

os.environ.setdefault("ALLEN_BOT_NUMPY", "1")
os.environ.setdefault("ALLEN_RUST_BOTS", "1")  # Speed 14: Mick and Juker compiled, as in every training; test_rust_bots.py holds them against the Python ones
os.environ.setdefault("ALLEN_KEPT", "1")  # route tables from the disk (goals.kept)
os.environ.setdefault("ALLEN_SPEEDUPS_FILE", os.devnull)  # code under test may be older than what this machine has seen: 19 tests that train failed on 2026-12-31 because a speedup arrived meanwhile


def pytest_configure(config):
    if sys.platform == "win32" and not os.environ.get("ALLEN_TEST_HERE"):
        import pytest
        raise pytest.UsageError("NOT RUN: tests run on the laptop, where they slow nothing down and take a fraction of the time: `bfu test` for all that you changed, `bfu test edges env.py` for these "
                                "(uncommitted changes go along; bfu help test). ALLEN_TEST_HERE=1: here all the same")
    from allen_bot.cores import aside
    aside()  # Speed 11: on the PC beside the trainings, not over them
    if sys.platform == "linux" and os.path.isdir(os.path.expanduser("~/.bfu_queue")) and not config.option.collectonly and os.environ.get("ALLEN_QUEUE") != "off" and not os.environ.get("BFU_TESTS_IN_LINE"):
        from allen_bot import trainq
        # Speed 14: a place in the line. On 2026-12-31 three test runs beside two trainings left .3 GB of the PC's 12, and the trainings fell to a tenth of their speed
        from contextlib import nullcontext
        seen = config.pluginmanager.getplugin("capturemanager")
        with seen.global_and_fixture_disabled() if seen else nullcontext():
            trainq.take("check", "tests", os.getpid(), total=1, gb=2.5)  # ends with this process
        os.environ["BFU_TESTS_IN_LINE"] = "1"  # not again for the ones it starts itself


def pytest_collection_modifyitems(items):
    """`bfu test` plays a long file in parts, side by side: BFU_PART=1/4 is the second of four. BFU_PLAN (a file) says which part a test belongs to; every fourth from the second on of those it does not know"""
    i, _, n = os.environ.get("BFU_PART", "0/1").partition("/")
    try: plan = json.loads(open(os.environ["BFU_PLAN"]).read())
    except (KeyError, OSError, ValueError): plan = {}
    items[:] = [x for k, x in enumerate(items) if plan.get(x.nodeid.partition("::")[2], k) % int(n) == int(i)]
