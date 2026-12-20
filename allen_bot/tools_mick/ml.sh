#!/bin/bash
# run mick_loop: frozen release sim (bfu-mick-sim) + allen_bot from the policy worktree
cd /c/Users/Allen/src/bfu-mick-sim
PYTHONPATH="C:/Users/Allen/src/bfu-mick-sim;C:/Users/Allen/src/bfu-bots-allen-rl" /c/Users/Allen/src/bfu-bots/.venv/Scripts/python -m allen_bot.mick_loop "$@"
