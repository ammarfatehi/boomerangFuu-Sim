"""The tests take the match bot as the reference for the Rust code, so there it is numpy (fastbot.py). test_fastbot.py turns it on."""
import os

os.environ.setdefault("ALLEN_BOT_NUMPY", "1")
