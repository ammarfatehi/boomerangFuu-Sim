"""THE auto router: the one part that picks the place to walk to (Allen, 2026-12-31: "centralized somewhere, so I don't have multiple copies", "we're just changing the auto router").

    auto router (this file, auto_router.npz)  ->  a place  ->  navigator (navigator.py)  ->  which way to walk  ->  standard input of every bot (standard.py)

There is one, in auto_router.npz beside this file; training, pool, exam and match bot all ask it. It is in no checkpoint, and no bot knows which places there are: a better one takes its place without touching a bot.
A better one:   python -m allen_bot.autorouter put FIT.pt     (FIT.pt from routerfit.py, kind own; then test_navigator.py, and a line in DESIGN_LOG.md)
What it reads: the inputs of a duel (TOTAL_FEAT_DIM_PATH + REC_W) and the places (goals.py). What it says: how good each place is."""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from allen_bot.features import DISC_FEAT_DIM as W, DISC_SLICE_START as D, TOTAL_FEAT_DIM_PATH
from allen_bot.goals import DISC, ENEMY, KEEP, N_GOALS, TAKE, block
from allen_bot.recall import REC_W

FILE = Path(os.path.expanduser(os.environ["ALLEN_ROUTER"])) if os.environ.get("ALLEN_ROUTER") else Path(__file__).with_name("auto_router.npz")  # ALLEN_ROUTER: another one, to compare
READS = TOTAL_FEAT_DIM_PATH + REC_W
LIES = 9  # of a boomerang's numbers: it is on the ground
STICK = float(os.environ.get("ALLEN_STICK", KEEP / 200))  # D187, D328: a place has to be rated this much better (.026) than the one he walks to, or he stays with that
SHARP = KEEP / STICK
FETCH = os.environ.get("ALLEN_FETCH", "")  # D328 (Allen, row 223: "if we're currently unarmed, it should auto route us to the nearest boomerang on the ground [...] And if there's no boomerangs on the ground, then it should just route us to the enemy instead"). lying: unarmed and one he may take lies there: that one, no second thoughts. rule: and the enemy whenever none lies there. "": the ratings decide


def settle(v, seen, places, xp):
    """v (R, N_GOALS): the ratings after goals.block -> with what is not left to them. xp: numpy or torch"""
    if not FETCH: return v
    q = seen[:, D:D + 12 * W].reshape(len(seen), 12, W); sure = xp.zeros_like(v); there = places[:, :4 * N_GOALS:4] > 0.5
    lies = ((q[..., 6] > 0.5) & (q[..., 7] > TAKE) & (q[..., LIES] > 0.5)).any(1) & (seen[:, 6] < 0.5) & there[:, DISC]  # unarmed, and he may take it
    sure[:, DISC] = xp.where(lies, 1e6, 0.0)
    if FETCH == "rule": sure[:, ENEMY] = xp.where(~lies & there[:, ENEMY], 1e6, 0.0)
    return v + sure


class AutoRouter:
    def __init__(self, file: str | Path = FILE):
        from allen_bot import fastbot
        from allen_bot.submission_v2 import AllenBotV2
        self.b = AllenBotV2(file)  # its net is built like that of a bot: the same code reads it, in Rust where there is any, else in numpy
        self.net = fastbot.allen_net(self.b) if fastbot.available() else None

    def rate(self, seen: np.ndarray, places: np.ndarray) -> np.ndarray:
        """seen (R, READS or more), places (R, GOAL_W) from goals.Goals.refresh -> how good each place is (R, N_GOALS)"""
        x = np.ascontiguousarray(np.concatenate([seen[:, :READS], places], 1), np.float32)
        if self.net is None:
            return np.stack([self.b._lin("actor_heads.0", self.b._encode_features(r)) for r in x])
        from allen_bot.fastbot import extras
        return self.net.run(x, extras(self.b, x), None)[0][:, :N_GOALS]

    def pick(self, seen: np.ndarray, places: np.ndarray) -> np.ndarray:
        """(R,): the best place there is"""
        return settle(block(self.rate(seen, places) * SHARP, places, np), seen, places, np).argmax(1)


@lru_cache(1)
def the_router() -> AutoRouter:
    return AutoRouter()


def _like(rel: bool, hidden: int, seer: int, edge: bool):
    """A router of this build, in torch"""
    from allen_bot.policy import AllenPolicy
    from allen_bot.recall import GOAL_W
    return AllenPolicy(obs_dim=READS + GOAL_W, menu=True, true=True, lock=True, rel=rel, goals=True, router=True, lstm=16, hidden=hidden, seer=seer, edge=edge).actor_enc.router


class CardRouter:
    """The same net on a graphics card (Speed 37), for rows of training; it rounds in its own way"""

    def __init__(self, device, file: str | Path = FILE):
        import torch
        z = np.load(file); n = {k: torch.from_numpy(z[k]) for k in z.files}; e = "actor_enc."
        with torch.random.fork_rng(devices=[]):  # a new net throws dice: the run's are not touched
            r = _like(e + "rel" in n, n["actor_heads.0.weight"].shape[1], len(n[e + "seer.b0"]) if e + "seer.b0" in n else 0, e + "edge_input" in n)
        r.load_state_dict({"enc." + k[len(e):]: v for k, v in n.items() if k.startswith(e)} | {"head." + k: n["actor_heads.0." + k] for k in ("weight", "bias")})
        self.r = r.to(device).eval().requires_grad_(False)

    def rate(self, seen, places):
        import torch
        return self.r.head(self.r.enc(torch.cat([seen[:, :READS], places], 1)))

    def pick(self, seen, places):
        import torch
        v = settle(block(self.rate(seen, places) * SHARP, places, torch), seen, places, torch)
        return torch.where(v == v.amax(1, True), torch.arange(N_GOALS, device=v.device), N_GOALS).amin(1)  # of equals the first, as numpy


def put(fit: str, out: str | Path = FILE) -> None:
    """A router taught by routerfit.py takes the place of the one we have."""
    import torch
    from allen_bot.features import SEAT_AT
    from allen_bot.pushes import PUSH_AT
    from allen_bot.router import taught
    r = torch.load(fit, map_location="cpu", weights_only=True)["router"]; new = "enc.edge_input" in r  # taught with the standard inputs (D285)
    w = r["head.weight"].shape[1]; seer = len(r["enc.seer.b0"]) if "enc.seer.b0" in r else 0
    p = _like("enc.rel" in r, w, seer, new)
    taught(p, fit, sharp=1.0, unheard=() if new else (SEAT_AT, *PUSH_AT))  # inputs that are newer than its lessons: it does not listen there
    n = {"actor_enc." + k: v.detach().numpy().astype(np.float32) for k, v in p.enc.state_dict().items()} | {"actor_heads.0.weight": p.head.weight.detach().numpy(), "actor_heads.0.bias": p.head.bias.detach().numpy()}
    for k in (1, 2, 3): n |= {f"actor_heads.{k}.weight": np.zeros((1, w), np.float32), f"actor_heads.{k}.bias": np.zeros(1, np.float32)}
    np.savez_compressed(out, **n)
    print(f"the auto router is now {fit}: {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "put": raise SystemExit(__doc__)
    put(sys.argv[2])
