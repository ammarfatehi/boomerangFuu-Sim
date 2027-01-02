"""The gate (training = real match) on Maze for saved nets:   bfu run allen_bot/probes/gatemaze.py NET.pt OPP [OPP ..]"""
import os
import subprocess
import sys

if __name__ == "__main__":
    e = dict(os.environ, ALLEN_ARENAS="maze", ALLEN_MENU_OPEN="0", ALLEN_RUST_BOTS="1")
    for opp in sys.argv[2:]: print(opp); subprocess.run([sys.executable, "-W", "ignore", "-m", "allen_bot.gate", os.path.expanduser(sys.argv[1]), os.path.expanduser(opp), "--episodes", "400", "--procs", "4"], env=e)
