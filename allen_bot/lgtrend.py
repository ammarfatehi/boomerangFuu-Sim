"""D156. PYTHONPATH=. python allen_bot/lgtrend.py (on the Mac, in the league folder). How fast does each league bot get stronger? Every bot's version 1 and 3 (5 is known) against our two nets; KC_s1 at 5M for scale."""
import os, numpy as np
from multiprocessing import get_context
from allen_bot.leaguecheck import duel, PAID
H = os.path.expanduser("~/src")
R = {"KC_s1": f"{H}/bfu-rk/runs/xs/KC_s1/final.pt", "ML_s2": f"{H}/bfu-train/runs/xs/ML_s2/final.pt"}
if __name__ == "__main__":
    A = {f"{b}.{g}": f"runs/lg1/{b}/gen_{g}.pt" for g in (1, 3) for b in PAID}
    A["KC_s1@5M"] = f"{H}/bfu-rk/runs/xs/KC_s1/ckpt_5M.pt"
    jobs = [((a, p), (r, q), 128, 9000 + 31 * i + j) for i, (a, p) in enumerate(A.items()) for j, (r, q) in enumerate(R.items())]
    res = {}
    with get_context("spawn").Pool(10) as P:
        for a, r, s, _ in P.imap_unordered(duel, jobs): res[a, r] = np.mean(s)
    for a in A: print(a.ljust(12), *(f"{r} {res[a, r]:.2f}" for r in R))
    for g in (1, 3): print("mean version", g, *(f"{r} {np.mean([res[f'{b}.{g}', r] for b in PAID]):.3f}" for r in R))
    print("mean version 5 KC_s1", np.mean([.28,.26,.27,.29,.26,.28,.34,.17]).round(3), "ML_s2", np.mean([.17,.09,.21,.24,.12,.19,.27,.20]).round(3))
