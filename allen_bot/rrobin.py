# D132: how good is .48? The three unseen bots against each other, and Juker / Mick / one of our nets against them, same rounds as field_eval. DIAGNOSIS ONLY.
import os, sys, numpy as np, tempfile
from multiprocessing import get_context
from pathlib import Path
from allen_bot import field_eval as F
from allen_bot.gate import _ci
if __name__ == "__main__":
    from tournament.submissions import find_submissions
    O = {e["name"]: f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path(os.path.expanduser("~/bfu-field")))[0] if e["owner"] != "allen"}; O.update(Juker="juker", Mick="mick")
    N = int(sys.argv[2]); U = ["Ammar", "Chiraag", "Self-play A"]
    pairs = [(a, b) for i, a in enumerate(U) for b in U[i + 1:]] + [(a, b) for a in ("Juker", "Mick") for b in U]
    with get_context("spawn").Pool(int(sys.argv[1])) as P:
        for a, b in pairs:
            R = P.map(F._round, [(O[a], O[b], k, 20261221 + 7 * k, True) for k in range(N)], chunksize=4)
            w, d = np.mean([r[0] for r in R]), np.mean([r[1] for r in R])
            print(f"{a:12s} vs {b:12s} win {w:.3f} lose {1 - w - d:.3f} draw {d:.3f} +-{_ci(w, N):.3f} n{N} mean {np.mean([r[2] for r in R]) / 60:.1f} s", flush=True)
