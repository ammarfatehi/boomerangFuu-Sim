#!/bin/bash
# mickbot regression scenarios on the frozen release sim
cd /c/Users/Allen/src/bfu-mick-sim
PYTHONPATH="C:/Users/Allen/src/bfu-mick-sim;C:/Users/Allen/src/bfu-bots-allen-rl" /c/Users/Allen/src/bfu-bots/.venv/Scripts/python -m pytest -q --import-mode=importlib --rootdir C:/Users/Allen/src/bfu-mick-sim -p no:cacheprovider C:/Users/Allen/src/bfu-bots-allen-rl/allen_bot/test_mick_scenarios.py "$@"
