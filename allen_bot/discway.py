"""D270 (Allen: "we should remove this straight line direction, and it should instead just point to the way to walk", "whether it's on the ground or in the air"): what a net is told about
where its OWN disc is becomes the way to walk there. No new input: the numbers that held the straight line hold the way instead, in that disc's slot:
    where it is from me, now and at the three looks before   -> direction of the way * its length
    distance, direction (2), do I face it                    -> of the way
menu.rel_columns takes its numbers from these, so the same seen from the line to the enemy follows by itself. Nothing is said while the disc is in the hand: it has no slot then.
Where he can walk straight to it nothing changes, to the last bit: the straight line IS the way. It is one when his body gets within reach of the disc without meeting a wall, a gate or a pot as
they are now, or water, and a portal is no shorter way (D318). Else the way comes from ways.py. No way at all (another island): the straight line stays.
Left as they are: how the disc flies (speed, push, the forecast of the next half second) and everything about the enemy's disc. For actor and critic."""
from __future__ import annotations

import numpy as np

from allen_bot import portals
from allen_bot.features import DISC_BASE_W, DISC_ENG_W, DISC_FEAT_DIM, DISC_SLICE_END, DISC_SLICE_START, FRAME_STACK, N_DISC
from allen_bot.ways import Ways

PLACES = [0] + [DISC_BASE_W + DISC_ENG_W + 4 * k for k in range(FRAME_STACK - 1)]  # (x, y) from me in units of the map: now, then the looks before
FAR, DIR, FACE = DISC_BASE_W, DISC_BASE_W + 1, DISC_BASE_W + 6
MINE = sorted([p + i for p in PLACES for i in (0, 1)] + [FAR, DIR, DIR + 1, FACE])  # the numbers of a slot that change


def put_way(feat, obs, nav, ai, walls, rows, wh, center, pb, mw, alive=None) -> np.ndarray:
    """Into the features feat (R, ..), in place. obs (R, 269); nav: ZoneNav and ai (R,) its maps; walls: LiveMap, of which these are the rows; wh, center (R, 2) or (1, 2);
    pb, mw (R, ..): broken pots and gates. Training, pool, quick exam and match bot all call this."""
    D = feat[:, DISC_SLICE_START:DISC_SLICE_END].reshape(len(feat), N_DISC, DISC_FEAT_DIM); own = (D[..., 6] > 0.5) & (D[..., 7] > 0.5)
    r, k = np.nonzero(own if alive is None else own & np.asarray(alive, bool)[:, None])
    if r.size == 0: return feat
    wh, center = np.broadcast_to(wh, (len(feat), 2)), np.broadcast_to(center, (len(feat), 2)); rows, ai = np.asarray(rows, np.int64), np.asarray(ai, np.int64)
    me = (center[r] + obs[r, :2] * wh[r] * np.float32(0.5)).astype(np.float32); off = (D[r, k, :2] * wh[r]).astype(np.float32)
    if getattr(nav, "ways", None) is None: nav.ways = Ways(nav, walls)
    line, n = nav.ways.straight(ai[r], walls, rows[r], me, off), np.linalg.norm(off, axis=-1); low = portals.least(nav.ways.doors, ai[r], me, me + off, n)
    b = np.nonzero(~line | (low < n - 1))[0]
    if b.size == 0: return feat
    u, far = nav.ways.to(ai[r[b]], me[b], me[b] + off[b], pb[r[b]], mw[r[b]], walls, rows[r[b]]); there = np.isfinite(far) & (~line[b] | (far + 1 < n[b])); b, u, far = b[there], u[there], far[there]
    if b.size == 0: return feat
    r = r[b]; far = np.maximum(low[b], far + 1.0).astype(np.float32); at = DISC_SLICE_START + k[b] * DISC_FEAT_DIM  # the way ends about 1 before the disc
    v = u * far[:, None] / wh[r]
    for p in PLACES: feat[r, at + p], feat[r, at + p + 1] = v[:, 0], v[:, 1]
    feat[r, at + FAR] = np.clip(far * 0.05, 0.0, 2.0); feat[r, at + DIR], feat[r, at + DIR + 1] = u[:, 0], u[:, 1]; feat[r, at + FACE] = (feat[r, 4:6] * u).sum(-1)
    return feat
