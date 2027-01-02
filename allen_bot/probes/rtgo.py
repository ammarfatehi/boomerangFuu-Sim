"""D328: the walkers and enemies of the router's training, and its start.   bfu run allen_bot/probes/rtgo.py OUT MILLIONS PROCS [more for routertrain] --on laptop"""
import os
import runpy
import sys

import torch

from allen_bot.standard import missing, taught

L, W = os.path.expanduser("~/.bfu/league/"), os.path.expanduser("~/rt/w/"); os.makedirs(W, exist_ok=True)
WALK = ("L300_200", "L300_100", "flag3g", "flag4xb")  # kept away for the check afterwards: L300_300, flag2g, flag4x
FOES = {"L300_200": 3, "L300_100": 2, "flag3g": 1, "flag4xb": 1, "flag_new": 1, "PC_s55": 1, **{f"G2_{x}": .5 for x in "SMCO DMCO BMFO CR_many ST_far RB_few WT_near WT_far RB_many MFCO".split()}, **{x: .5 for x in "RMFO GO_far DMCW MMCO2 BMFO RFFO GP_far".split()}}  # never the eight judges, never the tournament's bots
for n in WALK:
    sd = torch.load(f"{L}{n}.pt", map_location="cpu", weights_only=True)
    if not os.path.exists(f"{W}{n}.pt"): torch.save(taught(sd), f"{W}{n}.pt"); print(n, "was taught", missing(sd), flush=True)
gone = [n for n in FOES if not os.path.exists(f"{L}{n}.pt")]; assert not gone, gone
if __name__ == "__main__":
    os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed"); os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1")
    sys.argv = ["routertrain", sys.argv[1], sys.argv[2], ",".join(f"{W}{n}.pt" for n in WALK), ",".join(f"{L}{n}.pt={w}" for n, w in FOES.items()), *sys.argv[3:]]
    from allen_bot import routertrain
    routertrain.main()
