"""The mean of several checkpoints of one run, weight by weight:   python -m allen_bot.avgnet OUT.pt A.pt B.pt ..."""
import sys

import torch

D = [torch.load(f, map_location="cpu", weights_only=True) for f in sys.argv[2:]]
assert all(d.keys() == D[0].keys() for d in D), "not the same net"
torch.save({k: sum(d[k].double() for d in D).div(len(D)).to(v.dtype) if v.is_floating_point() else v for k, v in D[0].items()}, sys.argv[1])
