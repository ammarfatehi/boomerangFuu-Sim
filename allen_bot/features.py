"""Pure-numpy 4-frame stack + engineered features for obs v2 (runs in training and submission).

Uses ONLY legal human-visible obs v2 (269 floats) and static map_info scales (arena width/height).
No LSTM needed (D25):
  - Self: 4-frame stack of self state (4 x 13) + rays/world (36) + engineered timers/geometry (14)
  - Opponents (5 slots): current v2 (14) + spatial/aim features (8) + player_id-tracked cooldowns/timers (4)
                         + player_id-aligned 3 prior frames of (dx, dy, vx, vy) (12)
  - Discs (12 slots): current v2 (10) + spatial/lethality features (7)
                      + disc_tag-aligned 3 prior frames of (dx, dy, vx, vy) (12)

Because opponents and discs are re-sorted nearest-first every tick, aligning history by obs v2's
stable `player_id` and `disc_tag` prevents slot-swapping noise in the 4-frame stack.
"""

from __future__ import annotations

import numpy as np

from allen_bot import killsense
from allen_bot.aimbot import (
    B_VEL,
    LETHAL_SPEED,
    N_DISC,
    N_ENEMY,
    N_RAYS,
    P_VEL,
    SLASH_RANGE,
    V2_DISC_OFF,
    V2_DISC_W,
    V2_ENEMY_OFF,
    V2_ENEMY_W,
    V2_OBS_DIM,
    V2_RAY_OFF,
    V2_WORLD_OFF,
)
from allen_bot import clocks
from allen_bot.physics import (
    ArenaWalls,
    DASH_DUR_S as PHYS_DASH_DUR_S,
    DISC_PHYS_W,
    OPP_PHYS_W,
    SELF_PHYS_W,
    rollout_dash,
    rollout_discs,
)

FRAME_STACK = 4
DASH_CD_S = 0.55
DASH_DUR_S = 0.20
SLASH_CD_S = 0.66
READY_S = {1: 0.012, 2: 0.001}  # D150: our cooldown timer from which the attack is back, by ticks per look (fitted: .3% / 1.1% of looks wrong)
SLASH_DUR_S = 0.20
MAX_ROUND_S = 75.0
MELEE_LUNGE_RANGE = 4.5

SELF_RAW_W = 13
READY_AT = (3 * SELF_RAW_W + 12, 3 * SELF_RAW_W + 7)  # D150: can slash now, can throw now, where "fell" and "aimed" three looks ago were (D147: hardly used)
ENV_RAW_W = 36
SELF_ENG_W = 14
KILL_AT = 2 * SELF_RAW_W + 12  # D151: a slash now kills unless he reacts within this time (0 = whatever he does, 1 = .3 s = no kill), where "fell" two looks ago was
MY_STUN_AT = 1 * SELF_RAW_W + 12  # D153: how long my stun still lasts, where "fell" one look ago was
SEAT_AT = MY_STUN_AT  # D237: does the game move me before (1) or after (-1) the living enemies, in the same place (0 while I live, so an older net can be taught it: widen.add_seat)
MY_DASH_AT = FRAME_STACK * SELF_RAW_W + ENV_RAW_W + 7  # my dash clock, 1 at the start of a dash to 0
MY_SHIELD_AT, OPP_SHIELD = READY_AT[0], 13  # D240: I have a shield, where "fell" three looks ago was; and in each enemy's block: he has one, where "falling" was (.03% of looks)
STUN_MAX = 48.0  # ticks, the longest stun (inputfix.py)
SELF_ENV_DIM = FRAME_STACK * SELF_RAW_W + ENV_RAW_W + SELF_ENG_W + SELF_PHYS_W  # 52 + 36 + 14 + 4 = 106

OPP_BASE_W = 14
OPP_ENG_W = 8
OPP_TRACK_W = 4
OPP_HIST_W = (FRAME_STACK - 1) * 4  # 12
OPP_FEAT_DIM = OPP_BASE_W + OPP_ENG_W + OPP_TRACK_W + OPP_HIST_W + OPP_PHYS_W  # 38 + 6 = 44

# D153: about each enemy, in the place of where he was three looks ago (shown to be no use): how long his stun still lasts, can he slash now,
# is nothing between us, how long I have to react to a slash of his now (as KILL_AT: 0 = nothing saves me, 1 = no danger)
FIGHT_AT = OPP_BASE_W + OPP_ENG_W + OPP_TRACK_W + (FRAME_STACK - 2) * 4  # 34 .. 37

DISC_BASE_W = 10
DISC_ENG_W = 7
DISC_HIST_W = (FRAME_STACK - 1) * 4  # 12
DISC_FEAT_DIM = DISC_BASE_W + DISC_ENG_W + DISC_HIST_W + DISC_PHYS_W  # 29 + 8 = 37

OPP_SLICE_START = SELF_ENV_DIM
OPP_SLICE_END = OPP_SLICE_START + N_ENEMY * OPP_FEAT_DIM
# D97 experiment (--opp-label, duels only): the enemy's pool index, one-hot, in the last enemy slot, which is empty in a duel.
# It sits after that slot's "exists" (4), so every net still sees the slot as empty.
LABEL_DIM = 8
LABEL_START = OPP_SLICE_END - OPP_FEAT_DIM + 5
DISC_SLICE_START = OPP_SLICE_END
DISC_SLICE_END = DISC_SLICE_START + N_DISC * DISC_FEAT_DIM
TOTAL_FEAT_DIM = DISC_SLICE_END  # 106 + 220 + 444 = 770

# --- D48 out-of-bounds tail (appended AFTER the 770 so older models, which slice by fixed offsets, ignore it)
# self: sd_shrinking, live rect (x0, y0, x1, y1; arena-centred, half-size normalized), oob flag, oob time left
# per enemy slot (same order as the opp block): oob flag, oob time left
OOB_SELF_W = 7
OOB_OPP_W = 2
OOB_TAIL_DIM = OOB_SELF_W + N_ENEMY * OOB_OPP_W  # 17
TOTAL_FEAT_DIM_OOB = TOTAL_FEAT_DIM + OOB_TAIL_DIM  # 787
OOB_SELF_START = TOTAL_FEAT_DIM
OOB_OPP_START = TOTAL_FEAT_DIM + OOB_SELF_W
GRID_START = TOTAL_FEAT_DIM_OOB  # D51: egocentric grids appended after the OOB tail
from allen_bot.mapgrid import GRID_DIM  # noqa: E402
TOTAL_FEAT_DIM_GRID = TOTAL_FEAT_DIM_OOB + GRID_DIM  # 2517
PATH_START = TOTAL_FEAT_DIM_GRID  # D58: route-to-zone vector (zonenav) appended after the grids
PATH_DIM = 5  # D61: + slash hint (old 4-wide path ckpts load with a zero column)
TOTAL_FEAT_DIM_PATH = TOTAL_FEAT_DIM_GRID + PATH_DIM  # 2522
OOB_SIDE_W = 6 + N_ENEMY  # raw side channel: rect(4), shrinking, self oob, opp oob x5
OOB_DUR_S = 3.0          # sim.rs OOB_DURATION_S
OOB_DUR_SHRINK_S = 3.75  # sim.rs OOB_SHRINKING_DURATION_S (out while the boundary is shrinking)


def oob_side_277(obs: np.ndarray) -> np.ndarray:
    """Raw obs v2 277 (..., 277) -> (..., 11) fields the 269 adapter drops: rect(4), shrinking, self oob, opp oob x5."""
    o = np.asarray(obs, dtype=np.float32)
    if o.shape[-1] != 277:
        return np.zeros(o.shape[:-1] + (OOB_SIDE_W,), dtype=np.float32)
    opp_oob = o[..., 15:95].reshape(o.shape[:-1] + (N_ENEMY, 16))[..., 14]
    return np.concatenate([o[..., 271:276], o[..., 13:14], opp_oob], axis=-1).astype(np.float32)


def put_seat(feat: np.ndarray, obs: np.ndarray, alive: np.ndarray | None = None, flip: np.ndarray | None = None) -> np.ndarray:
    """D237: SEAT_AT of the inputs feat (M, ...), made from obs (M, 269), in place. The game moves the players in the order of their numbers, one after another, and that decides close fights:
    a dash and slash at an unarmed enemy who slashes in the same tick kills him 56% of the time as the first and 88% as the second (probes/seat.py).
    flip: rows whose numbers were renamed (SeatFlip): there it is the other way round."""
    e = obs[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(len(obs), N_ENEMY, V2_ENEMY_W)
    here = e[:, :, 4] > 0.5
    v = (np.sign(np.rint(e[:, :, 14]) - np.rint(obs[:, 13:14])) * here).sum(1) / np.maximum(here.sum(1), 1)
    if flip is not None:
        v = np.where(flip, -v, v)
    feat[:, SEAT_AT] = v if alive is None else np.where(alive, v, 0.0)
    return feat


def put_shield(feat: np.ndarray, obs: np.ndarray, shields: np.ndarray, alive: np.ndarray | None = None) -> np.ndarray:
    """D240: who has a shield, into the inputs feat (M, ...), in place. obs (M, 269); shields (M, 6) by player number, as obs numbers them. A shield takes one hit; a real match gives one
    to whoever is 4 or more points behind, at the start of the round, powerups on or off."""
    m, e = np.arange(len(obs))[:, None], obs[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(len(obs), N_ENEMY, V2_ENEMY_W)
    his = shields[m, np.clip(np.rint(e[:, :, 14]).astype(np.int64), 0, 5)] & (e[:, :, 4] > 0.5)
    mine = shields[m[:, 0], np.clip(np.rint(obs[:, 13]).astype(np.int64), 0, 5)]
    if alive is not None:
        his, mine = his & alive[:, None], mine & alive
    feat[:, MY_SHIELD_AT] = mine
    feat[:, OPP_SLICE_START + OPP_SHIELD:OPP_SLICE_END:OPP_FEAT_DIM] = his
    return feat


def shields_of(map_state: dict | None) -> np.ndarray:
    """(1, 6), by player number, from what observe_map tells a bot. All False where the harness does not say (before eb593e5)."""
    out = np.zeros((1, 6), bool)
    for p in ((map_state or {}).get("powerups") or {}).get("players", []):
        if 0 <= p["id"] < 6:
            out[0, p["id"]] = "Shield" in p["active"]
    return out


class FeatureExtractor:
    """Stateful vectorized numpy feature extractor (M agents, works for M=1 in submission too)."""
    fast = None  # training: the same in Rust (fastinputs.py)

    def __init__(self, num_agents: int = 1, frame_stack: int = FRAME_STACK, frame_skip: int = 2, oob: bool = False, fix: bool = False, ready: bool = False, kill: bool = False, fight: bool = False) -> None:
        if frame_stack != FRAME_STACK:
            raise ValueError(f"FeatureExtractor expects frame_stack={FRAME_STACK}, got {frame_stack}")
        self.M = int(num_agents)
        self.frame_stack = FRAME_STACK
        self.dt_dec = float(frame_skip) / 60.0
        self.oob = bool(oob)
        self.total_dim = TOTAL_FEAT_DIM_OOB if self.oob else TOTAL_FEAT_DIM
        self.fix = None
        if fix:  # D148: discs, cooldowns and predictions put right (inputfix.py)
            from allen_bot.inputfix import ObsFix
            self.fix = ObsFix(self.M, self.dt_dec)
        self.ready = bool(ready)  # D150: write can_slash / can_throw into the inputs
        if ready and not fix:
            raise ValueError("ready inputs need the right cooldowns: fix=True")
        self.can_slash = self.can_throw = None
        self.kill = bool(kill)  # D151: write kill_now into the inputs
        if kill and not ready:
            raise ValueError("the kill input needs ready=True")
        self.want_kill, self.kill_now, self.kill_x = bool(kill), None, None  # want_kill: work it out even if it is not an input (sense.py)
        self.fight_in = int(fight)  # as asked
        self.fight, self.fight_late = fight == 1, fight == 2  # D153: write MY_STUN_AT and FIGHT_AT into the inputs. 2 (D275): with the seat input, which has MY_STUN_AT: my stun goes to KILL_AT, and all of it is worked out last, from the clocks as they were put right
        if fight and not fix:
            raise ValueError("fight inputs need the stun clocks: fix=True")
        self.raw = None  # the raw obs the inputs were made from (with fix: the corrected one); the recall inputs read it too
        self.reset_all()

    def reset_all(self) -> None:
        M = self.M
        if self.fix is not None:
            self.fix.reset(slice(None))
        self.initialized = np.zeros(M, dtype=bool)
        self.self_hist = np.zeros((M, FRAME_STACK, SELF_RAW_W), dtype=np.float32)
        self.self_dash_cd = np.zeros(M, dtype=np.float32)
        self.self_slash_cd = np.zeros(M, dtype=np.float32)
        self.was_over = np.ones(M, dtype=bool)
        self.rammed = np.zeros((self.M, 6), dtype=np.float32)  # clocks.py: seconds by which a dash that ran into somebody ends early, by player
        self.aimed = np.zeros((self.M, 6), dtype=np.float32)  # clocks.py: 1 + how far charged, 0 = no charge
        self.self_dash_elap = np.zeros(M, dtype=np.float32)
        self.self_slash_elap = np.zeros(M, dtype=np.float32)
        self.self_unarmed_t = np.zeros(M, dtype=np.float32)
        self.round_t = np.zeros(M, dtype=np.float32)
        self.prev_zone_r = np.ones(M, dtype=np.float32)
        self.prev_self_dash = np.zeros(M, dtype=bool)
        self.prev_self_slash = np.zeros(M, dtype=bool)

        # Opponents indexed by stable player_id in 0..5
        self.opp_hist = np.zeros((M, 6, FRAME_STACK, 4), dtype=np.float32)
        self.opp_hist_valid = np.zeros((M, 6), dtype=bool)
        self.opp_dash_cd = np.zeros((M, 6), dtype=np.float32)
        self.opp_slash_cd = np.zeros((M, 6), dtype=np.float32)
        self.opp_dash_elap = np.zeros((M, 6), dtype=np.float32)
        self.opp_slash_elap = np.zeros((M, 6), dtype=np.float32)
        self.opp_prev_dash = np.zeros((M, 6), dtype=bool)
        self.opp_prev_slash = np.zeros((M, 6), dtype=bool)
        self.opp_armed = np.zeros((M, 6), dtype=bool)

        # Discs from previous decision (matched by disc_tag + owner_id)
        self.disc_prev_present = np.zeros((M, N_DISC), dtype=bool)
        self.disc_prev_tag = np.full((M, N_DISC), -1.0, dtype=np.float32)
        self.disc_prev_owner = np.full((M, N_DISC), -1, dtype=np.int32)
        self.disc_hist = np.zeros((M, N_DISC, FRAME_STACK, 4), dtype=np.float32)

        # D48 out-of-bounds timers (seconds out, and the kill duration fixed when the player went out)
        self.self_oob_t = np.zeros(M, dtype=np.float32)
        self.self_oob_dur = np.full(M, OOB_DUR_S, dtype=np.float32)
        self.opp_oob_t = np.zeros((M, 6), dtype=np.float32)
        self.opp_oob_dur = np.full((M, 6), OOB_DUR_S, dtype=np.float32)

    def reset_mask(self, mask: np.ndarray) -> None:
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            return
        if self.fix is not None:
            self.fix.reset(m)
        self.initialized[m] = False
        self.self_hist[m] = 0.0
        self.self_dash_cd[m] = 0.0
        self.self_slash_cd[m] = 0.0
        self.was_over[m] = True
        self.rammed[m] = self.aimed[m] = 0.0
        self.self_dash_elap[m] = 0.0
        self.self_slash_elap[m] = 0.0
        self.self_unarmed_t[m] = 0.0
        self.round_t[m] = 0.0
        self.prev_zone_r[m] = 1.0
        self.prev_self_dash[m] = False
        self.prev_self_slash[m] = False

        self.opp_hist[m] = 0.0
        self.opp_hist_valid[m] = False
        self.opp_dash_cd[m] = 0.0
        self.opp_slash_cd[m] = 0.0
        self.opp_dash_elap[m] = 0.0
        self.opp_slash_elap[m] = 0.0
        self.opp_prev_dash[m] = False
        self.opp_prev_slash[m] = False
        self.opp_armed[m] = False

        self.disc_prev_present[m] = False
        self.disc_prev_tag[m] = -1.0
        self.disc_prev_owner[m] = -1
        self.disc_hist[m] = 0.0
        self.self_oob_t[m] = 0.0
        self.self_oob_dur[m] = OOB_DUR_S
        self.opp_oob_t[m] = 0.0
        self.opp_oob_dur[m] = OOB_DUR_S

    def _kills(self, me, opp, dist, dirn, track, opp_alive, walls, me_world) -> None:
        """D151: kill_ticks (M,): how long the enemy who has least of it has to react to a slash now (18 = no kill); kill_now: the chance that .1 s is too late; kill_x: the rows it was worked out for, for the fit."""
        self.kill_ticks = np.full(self.M, killsense.NEVER, np.float32)
        self.kill_now, self.kill_dir = np.zeros(self.M, np.float32), np.zeros((self.M, 2), np.float32)
        m, k = np.nonzero(opp_alive & (dist < killsense.NEAR) & (self.can_slash & (me[:, 6] > 0.5))[:, None])
        if m.size and me_world is not None and hasattr(walls, "cast"):  # a wall between us
            d, u, o = dist[m, k], dirn[m, k], me_world[m]
            hit, t = walls.cast(m, o[:, 0], o[:, 1], u[:, 0], u[:, 1], np.maximum(d - killsense.BODY, 1e-3).astype(np.float32), killsense.LINE_R)[:2]
            free = ~(hit & (d > killsense.BODY))
            m, k = m[free], k[free]
        self.kill_x = None
        if m.size:
            x = killsense.inputs(dist[m, k], dirn[m, k], me[m], self.self_dash_cd[m], self.self_slash_elap[m], opp[m, k], track[m, k, 0], track[m, k, 1])
            self.kill_x = m, k, x
            if killsense.FILE.exists():
                p = killsense.chance(x)
                left = killsense.ticks_left(p)
                q = np.argsort(-left, kind="stable")  # the best one is written last
                self.kill_ticks[m[q]], self.kill_now[m[q]], self.kill_dir[m[q]] = left[q], p[q, killsense.TENTH], dirn[m[q], k[q]]

    def _fight(self, me, opp, dist, dirn, track, pid, opp_alive, walls, me_world) -> np.ndarray:
        """D153: (M, 5, 4) for FIGHT_AT. The last one is `_kills` with the parts swapped: he slashes, I am the one who has to react."""
        rows = np.arange(self.M)[:, None]
        stun = self.fix.stun_left[rows, pid] / STUN_MAX
        can = (track[:, :, 1] * SLASH_CD_S <= READY_S[1 if self.dt_dec < 0.02 else 2]) & (opp[:, :, 8] < 0.5) & (opp[:, :, 12] < 0.5) & (opp[:, :, 13] < 0.5)
        clear = opp_alive.copy()
        m, k = np.nonzero(opp_alive)
        if m.size and me_world is not None and hasattr(walls, "cast"):
            d, u, o = dist[m, k], dirn[m, k], me_world[m]
            hit = walls.cast(m, o[:, 0], o[:, 1], u[:, 0], u[:, 1], np.maximum(d - killsense.BODY, 1e-3).astype(np.float32), killsense.LINE_R)[0]
            clear[m, k] = ~(hit & (d > killsense.BODY))
        left = np.full(clear.shape, killsense.NEVER, np.float32)
        m, k = np.nonzero(clear & can & (opp[:, :, 7] > 0.5) & (dist < killsense.NEAR))
        if m.size and killsense.FILE.exists():
            him = np.zeros((m.size, 13), np.float32)
            him[:, 2:6], him[:, 6:13] = opp[m, k][:, [2, 3, 5, 6]], opp[m, k, 7:14]
            i = np.zeros((m.size, 14), np.float32)
            i[:, 2:4], i[:, 5:7], i[:, 7:14] = me[m, 2:4], me[m, 4:6], me[m, 6:13]
            left[m, k] = killsense.ticks_left(killsense.chance(killsense.inputs(dist[m, k], -dirn[m, k], him, track[m, k, 0], track[m, k, 3], i, self.self_dash_cd[m], self.self_slash_cd[m])))
        return np.stack([stun, can, clear, left / killsense.NEVER], -1).astype(np.float32)

    def _put_fight(self, out, obs, wh, alive_mask, walls, centers) -> None:
        """D275: `_fight` and my own stun clock into the finished inputs `out`, for the rows that live"""
        rows = np.arange(self.M)
        opp = out[:, OPP_SLICE_START:OPP_SLICE_END].reshape(self.M, N_ENEMY, OPP_FEAT_DIM)  # a view
        alive = np.ones(self.M, bool) if alive_mask is None else np.asarray(alive_mask, bool)
        there = (opp[:, :, 4] > 0.5) & alive[:, None]
        pid = np.clip(np.rint(obs[:, V2_ENEMY_OFF + 14:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W:V2_ENEMY_W]).astype(np.int64), 0, 5)
        way = opp[:, :, 0:2] * wh[:, None]
        dist = np.linalg.norm(way, axis=-1)
        t = OPP_BASE_W + OPP_ENG_W
        f = self._fight(out[:, :SELF_RAW_W], opp[:, :, :OPP_BASE_W], dist, way / np.maximum(dist, 1e-5)[:, :, None], opp[:, :, t:t + OPP_TRACK_W], pid, there, walls,
                        None if centers is None else np.asarray(centers, np.float32) + out[:, 0:2] * wh * 0.5)
        opp[:, :, FIGHT_AT:FIGHT_AT + 4] = np.where(there[:, :, None], f, np.where(alive[:, None, None], 0.0, opp[:, :, FIGHT_AT:FIGHT_AT + 4]))
        me = np.clip(np.rint(obs[:, 13]).astype(np.int64), 0, 5)
        out[:, KILL_AT] = np.where(alive, self.fix.stun_left[rows, me] / STUN_MAX, out[:, KILL_AT])

    def _oob_tail(self, side: np.ndarray, opp_pid: np.ndarray, opp_alive: np.ndarray) -> np.ndarray:
        """side (M, 11) from `oob_side_277` -> tail (M, OOB_TAIL_DIM); advances the per-player OOB timers."""
        M = side.shape[0]
        dt = self.dt_dec
        shrinking = side[:, 4] > 0.5
        dur_new = np.where(shrinking, OOB_DUR_SHRINK_S, OOB_DUR_S).astype(np.float32)
        # self
        out_me = side[:, 5] > 0.5
        went = out_me & (self.self_oob_t <= 0.0)
        self.self_oob_dur = np.where(went, dur_new, self.self_oob_dur)
        self.self_oob_t = np.where(out_me, self.self_oob_t + dt, 0.0).astype(np.float32)
        me_left = np.where(out_me, np.clip(1.0 - (self.self_oob_t - dt) / self.self_oob_dur, 0.0, 1.0), 1.0)
        # enemies, timers keyed by stable player id
        rows = np.repeat(np.arange(M), N_ENEMY)
        pid = opp_pid.reshape(-1)
        out_o = (side[:, 6:6 + N_ENEMY] > 0.5) & opp_alive
        t = self.opp_oob_t[rows, pid].reshape(M, N_ENEMY)
        d = self.opp_oob_dur[rows, pid].reshape(M, N_ENEMY)
        d = np.where(out_o & (t <= 0.0), dur_new[:, None], d)
        t = np.where(out_o, t + dt, 0.0)
        valid = opp_alive.reshape(-1)
        self.opp_oob_t[rows[valid], pid[valid]] = t.reshape(-1)[valid]
        self.opp_oob_dur[rows[valid], pid[valid]] = d.reshape(-1)[valid]
        opp_left = np.where(out_o, np.clip(1.0 - (t - dt) / d, 0.0, 1.0), 1.0) * opp_alive
        opp = np.stack([out_o.astype(np.float32), opp_left.astype(np.float32)], axis=-1).reshape(M, -1)
        me = np.concatenate([side[:, 4:5], side[:, 0:4], out_me[:, None].astype(np.float32), me_left[:, None]], axis=-1)
        return np.concatenate([me, opp], axis=-1).astype(np.float32)

    def _dashes(self, fix, obs, walls, a_idx, wh, me_world, alive, opp_alive, opp_pos_u, opp_base, opp_pid, my_id, self_phys, opp_phys):
        """D148: the dash inputs from dashpath.py. Returns by player id each player's speed (M, 6, 2) and what is left of their dash (M, 6), and what writes them again."""
        M, r = self.M, np.arange(self.M)
        pos, vel, face = (np.zeros((M, 6, 2), np.float32) for _ in range(3))
        dash, here, stun = np.zeros((M, 6), bool), np.zeros((M, 6), bool), np.zeros((M, 6), bool)
        pos[r, my_id], vel[r, my_id], face[r, my_id] = me_world, obs[:, 2:4] * P_VEL, obs[:, 4:6]
        dash[r, my_id], here[r, my_id], stun[r, my_id] = obs[:, 9] > 0.5, alive & (obs[:, 12] < 0.5), obs[:, 11] > 0.5
        m, k = np.nonzero(opp_alive & alive[:, None])
        q = opp_pid[m, k]
        raw = obs[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(M, N_ENEMY, V2_ENEMY_W)[m, k]
        pos[m, q], vel[m, q], face[m, q] = me_world[m] + opp_pos_u[m, k], raw[:, 2:4] * P_VEL, raw[:, 5:7]
        dash[m, q], here[m, q], stun[m, q] = raw[:, 10] > 0.5, raw[:, 13] < 0.5, raw[:, 12] > 0.5
        at, cols, out = fix.dashes.update(pos, vel, face, dash, here, stun, my_id, walls, a_idx)
        left = np.zeros((M, 6), np.float32)

        def write(at, cols, out):
            """Into the inputs of the rows `at`."""
            e, lf, when, near, wall = (np.zeros((M, 6) + x.shape[2:], x.dtype) for x in out)
            for full, x in zip((e, lf, when, near, wall), out):
                full[np.ix_(at, cols)] = x
            now = np.zeros(M, bool)
            now[at] = True
            left[at] = np.where(dash & here, lf, 0.0)[at]
            size = np.maximum(wh, 1e-4)
            a = np.nonzero(now & (dash & here)[r, my_id])[0]
            i = my_id[a]
            self_phys[a, 0:2] = np.clip((e[a, i] - me_world[a]) / size[a], -2.0, 2.0)
            self_phys[a, 2], self_phys[a, 3] = np.clip(lf[a, i] / PHYS_DASH_DUR_S, 0.0, 1.0), wall[a, i]
            m, k = np.nonzero(opp_alive & (alive & now)[:, None])
            q = opp_pid[m, k]
            w = (dash & here)[m, q]
            m, k, q = m[w], k[w], q[w]
            opp_phys[m, k, 0:2] = np.clip((e[m, q] - me_world[m]) / size[m], -2.0, 2.0)
            opp_phys[m, k, 2] = np.clip(lf[m, q] / PHYS_DASH_DUR_S, 0.0, 1.0)
            opp_phys[m, k, 3] = np.clip(when[m, q] / PHYS_DASH_DUR_S, 0.0, 1.0)
            opp_phys[m, k, 4] = np.clip(near[m, q] / 5.0, 0.0, 2.0)
            opp_phys[m, k, 5] = wall[m, q]

        if at.size:
            write(at, cols, out)
        return vel, left, write

    def transform(
        self,
        obs: np.ndarray,
        arena_wh: np.ndarray,
        alive_mask: np.ndarray | None = None,
        reset_mask: np.ndarray | None = None,
        arena_walls: ArenaWalls | list[ArenaWalls] | None = None,
        arena_indices: np.ndarray | None = None,
        arena_centers: np.ndarray | None = None,
        oob_side: np.ndarray | None = None,
        recall=None,  # with fix: the RecallTracker, updated on the way (its inputs: self.rec_out), and whether my button was held
        held=None,
        dash_clock: np.ndarray | None = None,  # D239: rows (M,) whose dash clocks are put right (_give_back)
        true_clocks: np.ndarray | None = None,  # D243: rows whose dash and slash clocks are put right (clocks.py), which covers dash_clock
    ) -> np.ndarray:
        """`_transform`, and for the rows of `dash_clock` and `true_clocks` the clocks as the game runs them."""
        if self.fight_late:
            self.fight_late = False
            try:
                out = self.transform(obs, arena_wh, alive_mask, reset_mask, arena_walls, arena_indices, arena_centers, oob_side, recall, held, dash_clock, true_clocks)
            finally:
                self.fight_late = True
            self._put_fight(out, np.asarray(obs, np.float32), np.asarray(arena_wh, np.float32).reshape(self.M, 2), alive_mask, arena_walls, arena_centers)
            return out
        true_clocks = None if true_clocks is None or not true_clocks.any() else np.asarray(true_clocks, bool)
        if true_clocks is not None:
            if self.fix is None or self.ready or self.want_kill or self.fight:
                raise ValueError("true_clocks needs fix=True, and the ready, kill and fight inputs were not built for it: they are worked out before the clocks are put right")
            if reset_mask is not None:
                self.reset_mask(reset_mask)
            was = clocks.before(self)
            self.fix.strict[:] = true_clocks
            if hasattr(arena_walls, "exact"):
                arena_walls.exact[:] = true_clocks
            out = self.transform(obs, arena_wh, alive_mask, None, arena_walls, arena_indices, arena_centers, oob_side, recall, held, None if dash_clock is None else dash_clock & ~true_clocks)
            self.fix.strict[:] = False
            if hasattr(arena_walls, "exact"):
                arena_walls.exact[:] = False
            clocks.settle(self, out, self.raw, np.asarray(arena_wh, np.float32).reshape(self.M, 2), true_clocks if alive_mask is None else true_clocks & np.asarray(alive_mask, bool), was,
                          (MY_DASH_AT, OPP_SLICE_START + OPP_BASE_W + OPP_ENG_W, OPP_FEAT_DIM))
            return out
        if dash_clock is None or not dash_clock.any():
            return self._transform(obs, arena_wh, alive_mask, reset_mask, arena_walls, arena_indices, arena_centers, oob_side, recall, held)
        if reset_mask is not None:  # first, so that nobody is dashing from the round before
            self.reset_mask(reset_mask)
        was = self.prev_self_dash.copy(), self.self_dash_elap.copy(), self.opp_prev_dash.copy(), self.opp_dash_elap.copy()
        out = self._transform(obs, arena_wh, alive_mask, None, arena_walls, arena_indices, arena_centers, oob_side, recall, held)
        self._give_back(out, np.asarray(obs, dtype=np.float32), np.asarray(dash_clock, bool) if alive_mask is None else dash_clock & np.asarray(alive_mask, bool), *was)
        return out

    def _give_back(self, out, obs, on, my_dash, my_elap, opp_dash, opp_elap) -> None:
        """D239: a slash out of a dash ends it, and the game takes what was left of the dash off its cooldown (`stop_dash` in sim.rs). Seen as: no longer dashing, but slashing.
        A dash that ends on a bump gets nothing back. The last four are how things stood one look ago."""
        share = DASH_DUR_S / DASH_CD_S
        m = np.nonzero(on & my_dash & (obs[:, 9] <= 0.5) & (obs[:, 10] > 0.5))[0]
        self.self_dash_cd[m] = np.maximum(self.self_dash_cd[m] - np.maximum(1.0 - my_elap[m], 0.0) * share, 0.0)
        out[m, MY_DASH_AT] = self.self_dash_cd[m]
        e = obs[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(len(obs), N_ENEMY, V2_ENEMY_W)
        m, k = np.nonzero(on[:, None] & (e[:, :, 4] > 0.5) & (e[:, :, 10] <= 0.5) & (e[:, :, 11] > 0.5))
        i = np.clip(np.rint(e[m, k, 14]).astype(np.int64), 0, 5)
        cut = opp_dash[m, i]
        m, k, i = m[cut], k[cut], i[cut]
        self.opp_dash_cd[m, i] = np.maximum(self.opp_dash_cd[m, i] - np.maximum(1.0 - opp_elap[m, i], 0.0) * share, 0.0)
        out[m, OPP_SLICE_START + k * OPP_FEAT_DIM + OPP_BASE_W + OPP_ENG_W] = self.opp_dash_cd[m, i]

    def _transform(
        self,
        obs: np.ndarray,
        arena_wh: np.ndarray,
        alive_mask: np.ndarray | None = None,
        reset_mask: np.ndarray | None = None,
        arena_walls: ArenaWalls | list[ArenaWalls] | None = None,
        arena_indices: np.ndarray | None = None,
        arena_centers: np.ndarray | None = None,
        oob_side: np.ndarray | None = None,
        recall=None,
        held=None,
    ) -> np.ndarray:
        """Transform raw obs v2 (M, 269) + arena_wh (M, 2) -> engineered stacked + physics features (M, TOTAL_FEAT_DIM).

        When `arena_walls` (single `ArenaWalls` or list indexed by `arena_indices`) and `arena_centers` (M, 2)
        are provided, computes wall-aware disc trajectory rollouts and dashing-player path rollouts in pure numpy.
        """
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim != 2 or obs.shape[1] != V2_OBS_DIM:
            raise ValueError(f"Expected obs shape (M, {V2_OBS_DIM}), got {obs.shape}")
        M = obs.shape[0]
        if M != self.M:
            raise ValueError(f"Batch size mismatch: expected {self.M}, got {M}")

        if reset_mask is not None:
            self.reset_mask(reset_mask)
        if self.fast is not None:
            return self.fast.transform(self, np.ascontiguousarray(obs), arena_wh, alive_mask, arena_indices, arena_centers, oob_side, recall, held)

        alive = np.ones(M, dtype=bool) if alive_mask is None else np.asarray(alive_mask, dtype=bool)
        wh = np.asarray(arena_wh, dtype=np.float32).reshape(M, 2)
        wh3 = wh[:, None, :]
        diag = np.linalg.norm(wh, axis=-1)
        zone_init_r = np.hypot(wh[:, 0] * 0.5, wh[:, 1] * 0.5) + 1.0
        rows = np.arange(M)

        fix = self.fix
        if fix is not None:
            obs = fix.update(obs, wh, alive)
        self.raw = obs
        if fix is not None and recall is not None:  # before the discs are followed: who is recalling now
            self.rec_out = recall.update(obs, held, wh, alive, fix=fix)
            fix.note_recall(recall)
        my_id = np.clip(np.rint(obs[:, 13]).astype(np.int64), 0, 5)
        me = obs[:, 0:13]  # (M, 13)
        rays = obs[:, V2_RAY_OFF : V2_RAY_OFF + 2 * N_RAYS]  # (M, 32)
        zone_r = obs[:, V2_WORLD_OFF]  # (M,)
        zone_c = obs[:, V2_WORLD_OFF + 1 : V2_WORLD_OFF + 3]  # (M, 2)
        players_alive_norm = obs[:, V2_WORLD_OFF + 3 : V2_WORLD_OFF + 4] * (1.0 / 6.0)

        # --- 1. Self 4-frame stack & timers
        first = alive & ~self.initialized
        cont = alive & self.initialized
        if first.any():
            self.self_hist[first] = me[first, None, :]
            self.prev_zone_r[first] = zone_r[first]
            self.prev_self_dash[first] = me[first, 9] > 0.5
            self.prev_self_slash[first] = me[first, 10] > 0.5
            self.initialized[first] = True
        if cont.any():
            had_disc = self.self_hist[cont, 0, 6] > 0.5
            self.self_hist[cont, 1:] = self.self_hist[cont, :-1]
            self.self_hist[cont, 0] = me[cont]

            dt = self.dt_dec
            self.round_t[cont] = np.minimum(self.round_t[cont] + dt / MAX_ROUND_S, 1.5)
            dashing = me[cont, 9] > 0.5
            slashing = me[cont, 10] > 0.5
            armed = me[cont, 6] > 0.5

            self.self_dash_cd[cont] = np.maximum(self.self_dash_cd[cont] - dt / DASH_CD_S, 0.0)
            self.self_slash_cd[cont] = np.maximum(self.self_slash_cd[cont] - dt / SLASH_CD_S, 0.0)
            self.self_dash_cd[cont] = np.where(dashing & ~self.prev_self_dash[cont], 1.0, self.self_dash_cd[cont])
            self.self_slash_cd[cont] = np.where(slashing & ~self.prev_self_slash[cont], 1.0, self.self_slash_cd[cont])
            if fix is not None:
                self.self_slash_cd[cont] = np.where(fix.parried[rows, my_id][cont], fix.PARRY, np.where(armed & ~had_disc, fix.CATCH, self.self_slash_cd[cont]))
            self.self_dash_elap[cont] = np.where(dashing, np.minimum(self.self_dash_elap[cont] + dt / DASH_DUR_S, 1.5), 0.0)
            self.self_slash_elap[cont] = np.where(slashing, np.minimum(self.self_slash_elap[cont] + dt / SLASH_DUR_S, 1.5), 0.0)
            self.self_unarmed_t[cont] = np.where(~armed, np.minimum(self.self_unarmed_t[cont] + dt / 3.0, 1.0), 0.0)
            self.prev_self_dash[cont] = dashing
            self.prev_self_slash[cont] = slashing

        if fix is not None:
            # D150: does a press fire now? The slash cooldown also blocks a throw (sim.rs can_throw_now: attacks_left); a press that
            # fails is remembered by the game for .35 s and fires by itself then.
            over = self.self_slash_cd * SLASH_CD_S <= READY_S[1 if self.dt_dec < 0.02 else 2]
            if self.dt_dec < 0.02:  # one look a tick: the attack is back the tick after the timer runs out
                over, self.was_over = over & self.was_over, over
            free = alive & over & (me[:, 11] < 0.5) & (me[:, 12] < 0.5)
            self.can_slash = free & (me[:, 7] < 0.5)  # empty-handed too: the shove
            self.can_throw = free & (me[:, 6] > 0.5) & ~(recall.dead if recall is not None else np.zeros(M, bool))
            if self.ready:
                self.self_hist_out = self.self_hist.reshape(M, -1).copy()
                self.self_hist_out[:, READY_AT[0]], self.self_hist_out[:, READY_AT[1]] = self.can_slash, self.can_throw

        zone_dr = np.clip((self.prev_zone_r - zone_r) * 100.0, -1.0, 1.0)
        self.prev_zone_r = np.where(alive, zone_r, self.prev_zone_r)

        my_speed_norm = np.linalg.norm(me[:, 2:4], axis=-1)
        min_wall_norm = np.clip(rays[:, 0::2].min(axis=1) * diag * 0.1, 0.0, 2.0)
        min_haz_norm = np.clip(rays[:, 1::2].min(axis=1) * diag * 0.1, 0.0, 2.0)
        dist_zc_u = np.linalg.norm((me[:, 0:2] - zone_c) * (wh * 0.5), axis=-1)
        dist_zc_norm = np.clip(dist_zc_u * 0.05, 0.0, 2.0)
        zone_edge_norm = np.clip((zone_r * zone_init_r - dist_zc_u) * 0.05, -1.0, 2.0)
        zone_shrinking = (zone_r < 0.999).astype(np.float32)
        sd_imminent = np.clip((self.round_t * MAX_ROUND_S - 35.0) / 10.0, 0.0, 1.0)

        self_eng = np.stack(
            [
                my_speed_norm,
                min_wall_norm,
                min_haz_norm,
                dist_zc_norm,
                zone_edge_norm,
                zone_shrinking,
                zone_dr,
                self.self_dash_cd,
                self.self_slash_cd,
                self.self_dash_elap,
                self.self_slash_elap,
                self.self_unarmed_t,
                self.round_t,
                sd_imminent,
            ],
            axis=-1,
        ).astype(np.float32)

        self_env_out = np.concatenate(
            [
                self.self_hist_out if self.ready else self.self_hist.reshape(M, -1),
                rays,
                zone_r[:, None],
                zone_c,
                players_alive_norm,
                self_eng,
            ],
            axis=-1,
        )

        # --- 2. Opponents: ID-aligned 4-frame stack + cooldowns + spatial features
        opp_raw = obs[:, V2_ENEMY_OFF : V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(M, N_ENEMY, V2_ENEMY_W)
        opp_alive = (opp_raw[:, :, 4] > 0.5) & alive[:, None]
        opp_base = opp_raw[:, :, 0:14]  # (M, 5, 14)
        opp_pid = np.clip(np.rint(opp_raw[:, :, 14]).astype(np.int64), 0, 5)

        # Decay opponent cooldowns for alive learner rows
        if cont.any():
            dt = self.dt_dec
            self.opp_dash_cd[cont] = np.maximum(self.opp_dash_cd[cont] - dt / DASH_CD_S, 0.0)
            self.opp_slash_cd[cont] = np.maximum(self.opp_slash_cd[cont] - dt / SLASH_CD_S, 0.0)

        # Scatter updates into ID-keyed tables for every visible alive opponent
        # (M, 5) -> update slot (m, pid)
        am, slot = np.nonzero(opp_alive)
        if am.size > 0:
            pids = opp_pid[am, slot]
            cur_xyv = opp_base[am, slot, 0:4]
            was_valid = self.opp_hist_valid[am, pids]
            # New opponent in this round: fill all 4 history slots
            nv = ~was_valid
            if nv.any():
                self.opp_hist[am[nv], pids[nv]] = cur_xyv[nv, None, :]
                self.opp_hist_valid[am[nv], pids[nv]] = True
                self.opp_prev_dash[am[nv], pids[nv]] = opp_base[am[nv], slot[nv], 10] > 0.5
                self.opp_prev_slash[am[nv], pids[nv]] = opp_base[am[nv], slot[nv], 11] > 0.5
            # Continuing opponent: shift history and update timers
            if was_valid.any():
                am_c, pid_c, sl_c = am[was_valid], pids[was_valid], slot[was_valid]
                self.opp_hist[am_c, pid_c, 1:] = self.opp_hist[am_c, pid_c, :-1]
                self.opp_hist[am_c, pid_c, 0] = cur_xyv[was_valid]
                od = opp_base[am_c, sl_c, 10] > 0.5
                os_ = opp_base[am_c, sl_c, 11] > 0.5
                self.opp_dash_cd[am_c, pid_c] = np.where(od & ~self.opp_prev_dash[am_c, pid_c], 1.0, self.opp_dash_cd[am_c, pid_c])
                self.opp_slash_cd[am_c, pid_c] = np.where(os_ & ~self.opp_prev_slash[am_c, pid_c], 1.0, self.opp_slash_cd[am_c, pid_c])
                if fix is not None:
                    got = (opp_base[am_c, sl_c, 7] > 0.5) & ~self.opp_armed[am_c, pid_c]
                    self.opp_slash_cd[am_c, pid_c] = np.where(fix.parried[am_c, pid_c], fix.PARRY, np.where(got, fix.CATCH, self.opp_slash_cd[am_c, pid_c]))
                self.opp_dash_elap[am_c, pid_c] = np.where(od, np.minimum(self.opp_dash_elap[am_c, pid_c] + self.dt_dec / DASH_DUR_S, 1.5), 0.0)
                self.opp_slash_elap[am_c, pid_c] = np.where(os_, np.minimum(self.opp_slash_elap[am_c, pid_c] + self.dt_dec / SLASH_DUR_S, 1.5), 0.0)
                self.opp_prev_dash[am_c, pid_c] = od
                self.opp_prev_slash[am_c, pid_c] = os_
            self.opp_armed[am, pids] = opp_base[am, slot, 7] > 0.5

        # Gather tracked features back into current nearest-first 5 slots
        opp_hist_prior = self.opp_hist[rows[:, None], opp_pid, 1:, :].reshape(M, N_ENEMY, OPP_HIST_W)
        opp_track = np.stack(
            [
                self.opp_dash_cd[rows[:, None], opp_pid],
                self.opp_slash_cd[rows[:, None], opp_pid],
                self.opp_dash_elap[rows[:, None], opp_pid],
                self.opp_slash_elap[rows[:, None], opp_pid],
            ],
            axis=-1,
        )

        # Engineered spatial features for opponents
        opp_pos_u = opp_base[:, :, 0:2] * wh3
        opp_dist_u = np.linalg.norm(opp_pos_u, axis=-1)
        inv_opp_d = 1.0 / np.maximum(opp_dist_u, 1e-5)
        opp_dir = opp_pos_u * inv_opp_d[:, :, None]
        rel_vel_norm = opp_base[:, :, 2:4] - me[:, None, 2:4]
        opp_closing = -(rel_vel_norm * opp_dir).sum(axis=-1)
        my_face_dot_opp = (me[:, None, 4:6] * opp_dir).sum(axis=-1)
        opp_face_dot_me = -(opp_base[:, :, 5:7] * opp_dir).sum(axis=-1)
        opp_eng = np.stack(
            [
                np.clip(opp_dist_u * 0.05, 0.0, 2.0),
                opp_dir[:, :, 0],
                opp_dir[:, :, 1],
                np.clip(opp_closing, -2.0, 2.0),
                my_face_dot_opp,
                opp_face_dot_me,
                (opp_dist_u < SLASH_RANGE + 0.3).astype(np.float32),
                (opp_dist_u < MELEE_LUNGE_RANGE).astype(np.float32),
            ],
            axis=-1,
        )

        if self.want_kill:
            self._kills(me, opp_base, opp_dist_u, opp_dir, opp_track, opp_alive, arena_walls, me_world=None if arena_centers is None else arena_centers + me[:, 0:2] * wh * 0.5)
            if self.kill:
                self_env_out[:, KILL_AT] = self.kill_ticks / killsense.NEVER

        opp_out = np.concatenate([opp_base, opp_eng, opp_track, opp_hist_prior], axis=-1)
        if self.fight:
            opp_out[:, :, FIGHT_AT:FIGHT_AT + 4] = self._fight(me, opp_base, opp_dist_u, opp_dir, opp_track, opp_pid, opp_alive, arena_walls,
                                                               None if arena_centers is None else arena_centers + me[:, 0:2] * wh * 0.5)
            self_env_out[:, MY_STUN_AT] = fix.stun_left[rows, my_id] / STUN_MAX
        opp_out *= opp_alive[:, :, None]

        # --- 3. Discs: disc_tag-aligned 4-frame stack + spatial/lethality features
        disc_raw = obs[:, V2_DISC_OFF : V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(M, N_DISC, V2_DISC_W)
        disc_present = (disc_raw[:, :, 6] > 0.5) & alive[:, None]
        disc_base = np.concatenate([disc_raw[:, :, 0:8], disc_raw[:, :, 9:11]], axis=-1)  # (M, 12, 10)
        disc_owner = np.rint(disc_raw[:, :, 8]).astype(np.int32)
        disc_tag = disc_raw[:, :, 11]
        cur_d_xyv = disc_raw[:, :, 0:4]  # (M, 12, 4)

        # Match each current disc slot i against previous tick's disc slot j
        # (M, 12, 12) boolean match matrix
        match = (
            disc_present[:, :, None]
            & self.disc_prev_present[:, None, :]
            & (np.abs(disc_tag[:, :, None] - self.disc_prev_tag[:, None, :]) < 1e-4)
            & (disc_owner[:, :, None] == self.disc_prev_owner[:, None, :])
        )
        has_match = match.any(axis=-1)  # (M, 12)
        match_j = np.argmax(match, axis=-1)  # (M, 12)

        new_disc_hist = np.broadcast_to(cur_d_xyv[:, :, None, :], (M, N_DISC, FRAME_STACK, 4)).copy()
        if has_match.any():
            prev_matched = self.disc_hist[rows[:, None], match_j]  # (M, 12, 4, 4)
            new_disc_hist[:, :, 1:, :] = np.where(
                has_match[:, :, None, None], prev_matched[:, :, :-1, :], new_disc_hist[:, :, 1:, :]
            )
        new_disc_hist *= disc_present[:, :, None, None]

        # Persist current disc tracking state for next decision (only update alive rows)
        if alive.any():
            self.disc_hist[alive] = new_disc_hist[alive]
            self.disc_prev_present[alive] = disc_present[alive]
            self.disc_prev_tag[alive] = np.where(disc_present[alive], disc_tag[alive], -1.0)
            self.disc_prev_owner[alive] = np.where(disc_present[alive], disc_owner[alive], -1)

        disc_pos_u = disc_raw[:, :, 0:2] * wh3
        disc_dist_u = np.linalg.norm(disc_pos_u, axis=-1)
        inv_disc_d = 1.0 / np.maximum(disc_dist_u, 1e-5)
        disc_dir = disc_pos_u * inv_disc_d[:, :, None]
        disc_spd_norm = np.linalg.norm(disc_raw[:, :, 2:4], axis=-1)
        disc_spd_u = disc_spd_norm * B_VEL
        disc_dropped = disc_raw[:, :, 10] > 0.5
        disc_mine = disc_raw[:, :, 7] > 0.5
        disc_lethal = disc_present & ~disc_dropped & ((disc_spd_u > LETHAL_SPEED) | (fix is not None))
        disc_enemy_lethal = disc_lethal & ~disc_mine
        my_face_dot_disc = (me[:, None, 4:6] * disc_dir).sum(axis=-1)

        disc_eng = np.stack(
            [
                np.clip(disc_dist_u * 0.05, 0.0, 2.0),
                disc_dir[:, :, 0],
                disc_dir[:, :, 1],
                disc_spd_norm,
                disc_lethal.astype(np.float32),
                disc_enemy_lethal.astype(np.float32),
                my_face_dot_disc,
            ],
            axis=-1,
        )

        disc_hist_prior = new_disc_hist[:, :, 1:, :].reshape(M, N_DISC, DISC_HIST_W)
        disc_out = np.concatenate([disc_base, disc_eng, disc_hist_prior], axis=-1)
        disc_out *= disc_present[:, :, None]

        # --- 4. Pure-numpy disc & dash physics rollouts (using map_info ArenaWalls when provided)
        self_phys = np.zeros((M, SELF_PHYS_W), dtype=np.float32)
        opp_phys = np.zeros((M, N_ENEMY, OPP_PHYS_W), dtype=np.float32)
        disc_phys = np.zeros((M, N_DISC, DISC_PHYS_W), dtype=np.float32)

        if arena_walls is not None:
            walls_list = [arena_walls] if isinstance(arena_walls, ArenaWalls) else arena_walls
            a_idx = np.zeros(M, dtype=np.int64) if arena_indices is None else np.asarray(arena_indices, dtype=np.int64)
            centers = np.zeros((M, 2), dtype=np.float32) if arena_centers is None else np.asarray(arena_centers, dtype=np.float32).reshape(M, 2)
            me_world = centers + me[:, 0:2] * (wh * 0.5)  # (M, 2)
            me_vel_u = me[:, 2:4] * P_VEL

            if fix is not None:
                p_vel, p_left, write = self._dashes(fix, obs, arena_walls if isinstance(arena_walls, ArenaWalls) else walls_list, a_idx, wh, me_world,
                                                    alive, opp_alive, opp_pos_u, opp_base, opp_pid, my_id, self_phys, opp_phys)

            # 4a. Flying lethal disc rollouts (grouped by arena_idx)
            if disc_lethal.any():
                # Build per-agent lookup of player world positions keyed by player_id 0..5 for returning discs
                player_pos = np.zeros((M, 6, 2), dtype=np.float32)
                player_ok = np.zeros((M, 6), dtype=bool)
                my_pid = np.clip(np.rint(obs[:, 13]).astype(np.int64), 0, 5)
                player_pos[rows, my_pid] = me_world
                player_ok[rows, my_pid] = alive
                if am.size > 0:
                    opp_wpos_all = me_world[am] + opp_pos_u[am, slot]
                    player_pos[am, opp_pid[am, slot]] = opp_wpos_all
                    player_ok[am, opp_pid[am, slot]] = True

                dm, dk = np.nonzero(disc_lethal)
                d_a = a_idx[dm]
                d_wpos = me_world[dm] + disc_pos_u[dm, dk]
                d_wvel = disc_raw[dm, dk, 2:4] * B_VEL
                d_wacc = disc_raw[dm, dk, 4:6] * B_VEL
                d_ret = disc_raw[dm, dk, 9] > 0.5
                d_oid = np.clip(disc_owner[dm, dk], 0, 5)
                d_has_o = (disc_owner[dm, dk] >= 0) & player_ok[dm, d_oid]
                d_opos = player_pos[dm, d_oid]
                d_tgt = me_world[dm]

                w_arg = arena_walls if isinstance(arena_walls, ArenaWalls) else walls_list
                aid_arg = None if isinstance(arena_walls, ArenaWalls) else d_a
                if fix is None:
                    pf, _ = rollout_discs(
                        d_wpos, d_wvel, d_wacc, d_ret, d_opos, d_has_o, d_tgt, w_arg, arena_ids=aid_arg
                    )
                else:  # D148: by the disc's clock, its owner's dash and recall, and the map as it is now
                    from allen_bot.inputfix import rollout_steered
                    owner = (d_has_o, d_opos, p_vel[dm, d_oid], fix.dashes.path[dm, d_oid], p_left[dm, d_oid])
                    pf, traj = rollout_steered(d_wpos, d_wvel, d_wacc, fix.phase[dm, dk], fix.age[dm, dk], fix.top[dm, dk], owner, d_tgt,
                                         w_arg, rows=aid_arg, recall=fix.recall[dm, d_oid], return_traj=True)
                    fix.traj = dm, dk, traj
                    # who dashes into their own disc is thrown back by it
                    q = np.nonzero(d_has_o & (p_left[dm, d_oid] > 0) & (fix.phase[dm, dk] != 1) & (fix.aim[dm, dk] > 0.15))[0]
                    if q.size:
                        d_v = np.diff(traj[q], axis=1, prepend=(traj[q, 0] - d_wvel[q] / 60.0)[:, None]) * 60.0
                        for n in range(1, d_v.shape[1]):  # a caught one stays where it is: it was as fast as before
                            still = np.abs(d_v[:, n]).sum(-1) < 1e-3
                            d_v[still, n] = d_v[still, n - 1]
                        again = fix.dashes.catch(dm[q], d_oid[q], traj[q], d_v, 9.0 - fix.hit[dm, dk][q], fix.aim[dm, dk][q])
                        if again is not None:
                            write(*again)
                pf[:, 6:8] = np.clip(pf[:, 6:8] / np.maximum(wh[dm], 1e-4), -2.0, 2.0)
                disc_phys[dm, dk] = pf

            # 4b. Dashing self + opponent path rollouts (grouped by arena_idx)
            self_dashing = alive & (me[:, 9] > 0.5)
            opp_dashing = opp_alive & (opp_base[:, :, 10] > 0.5)
            if fix is None and (self_dashing.any() or opp_dashing.any()):
                sm = np.nonzero(self_dashing)[0]
                om, ok = np.nonzero(opp_dashing)
                n_s = sm.size
                n_o = om.size
                p_all = np.empty((n_s + n_o, 2), dtype=np.float32)
                v_all = np.empty((n_s + n_o, 2), dtype=np.float32)
                el_all = np.empty(n_s + n_o, dtype=np.float32)
                tgt_all = np.empty((n_s + n_o, 2), dtype=np.float32)
                ai_all = np.empty(n_s + n_o, dtype=np.int64)

                if n_s > 0:
                    p_all[:n_s] = me_world[sm]
                    v_all[:n_s] = me_vel_u[sm]
                    el_all[:n_s] = self.self_dash_elap[sm] * PHYS_DASH_DUR_S
                    tgt_all[:n_s] = me_world[sm]
                    ai_all[:n_s] = a_idx[sm]
                if n_o > 0:
                    p_all[n_s:] = me_world[om] + opp_pos_u[om, ok]
                    v_all[n_s:] = opp_base[om, ok, 2:4] * P_VEL
                    el_all[n_s:] = self.opp_dash_elap[om, opp_pid[om, ok]] * PHYS_DASH_DUR_S
                    tgt_all[n_s:] = me_world[om]
                    ai_all[n_s:] = a_idx[om]

                w_arg = arena_walls if isinstance(arena_walls, ArenaWalls) else walls_list
                aid_arg = None if isinstance(arena_walls, ArenaWalls) else ai_all
                end_all, trem_all, tca_all, miss_all, wh_all, _ = rollout_dash(
                    p_all, v_all, el_all, tgt_all, w_arg, arena_ids=aid_arg
                )

                if n_s > 0:
                    rel_end_s = np.clip((end_all[:n_s] - me_world[sm]) / np.maximum(wh[sm], 1e-4), -2.0, 2.0)
                    self_phys[sm, 0:2] = rel_end_s
                    self_phys[sm, 2] = np.clip(trem_all[:n_s] / PHYS_DASH_DUR_S, 0.0, 1.0)
                    self_phys[sm, 3] = wh_all[:n_s].astype(np.float32)
                if n_o > 0:
                    rel_end_o = np.clip((end_all[n_s:] - me_world[om]) / np.maximum(wh[om], 1e-4), -2.0, 2.0)
                    opp_phys[om, ok, 0:2] = rel_end_o
                    opp_phys[om, ok, 2] = np.clip(trem_all[n_s:] / PHYS_DASH_DUR_S, 0.0, 1.0)
                    opp_phys[om, ok, 3] = np.clip(tca_all[n_s:] / PHYS_DASH_DUR_S, 0.0, 1.0)
                    opp_phys[om, ok, 4] = np.clip(miss_all[n_s:] / 5.0, 0.0, 2.0)
                    opp_phys[om, ok, 5] = wh_all[n_s:].astype(np.float32)

        self_env_full = np.concatenate([self_env_out, self_phys], axis=-1)
        opp_full = np.concatenate([opp_out, opp_phys], axis=-1) * opp_alive[:, :, None]
        disc_full = np.concatenate([disc_out, disc_phys], axis=-1) * disc_present[:, :, None]

        out = np.concatenate(
            [self_env_full, opp_full.reshape(M, -1), disc_full.reshape(M, -1)],
            axis=-1,
        ).astype(np.float32, copy=False)
        if self.oob:
            side = np.zeros((M, OOB_SIDE_W), np.float32) if oob_side is None else np.asarray(oob_side, np.float32).reshape(M, OOB_SIDE_W)
            out = np.concatenate([out, self._oob_tail(side, opp_pid, opp_alive)], axis=-1)
        if (~alive).any():
            out[~alive] = 0.0
        return out


# --- obs v2 277 -> 269 adapter (D34) -------------------------------------------------
# main c60afad grew v2 to 277 floats (P block +out_of_bounds, live-bounds rect + shrinking flag
# replace zone radius/center). The net was trained on 269; this maps 277 into that layout so
# trained weights keep working. Rect -> zone: center = rect center, radius = 1.0 until sudden
# death shrinks the rect, then half-diagonal / (initial half-diagonal + 1) capped < 0.999.
OBS277 = 277


def adapt_obs_277(obs: np.ndarray, arena_wh: np.ndarray | None = None) -> np.ndarray:
    o = np.asarray(obs, dtype=np.float32)
    if o.shape[-1] != OBS277:
        return o
    lead = o.shape[:-1]
    o = o.reshape(-1, OBS277)
    n = o.shape[0]
    out = np.zeros((n, 269), dtype=np.float32)
    out[:, 0:13] = o[:, 0:13]          # self pos/vel + P block minus OOB
    out[:, 13] = o[:, 14]              # self id
    opp = o[:, 15:95].reshape(n, 5, 16)
    out[:, 14:89] = np.concatenate([opp[:, :, 0:14], opp[:, :, 15:16]], axis=-1).reshape(n, 75)
    out[:, 89:265] = o[:, 95:271]      # discs + rays
    rect = o[:, 271:275]
    shrinking = o[:, 275] > 0.5
    cx = 0.5 * (rect[:, 0] + rect[:, 2])
    cy = 0.5 * (rect[:, 1] + rect[:, 3])
    hw = 0.5 * (rect[:, 2] - rect[:, 0])  # normalized half sizes (1.0 == full arena)
    hh = 0.5 * (rect[:, 3] - rect[:, 1])
    full = (hw > 0.995) & (hh > 0.995) & ~shrinking
    if arena_wh is None:
        ratio = np.hypot(hw, hh) / np.sqrt(2.0)
    else:
        wh = np.broadcast_to(np.asarray(arena_wh, dtype=np.float32).reshape(-1, 2), (n, 2))
        init = np.hypot(wh[:, 0] * 0.5, wh[:, 1] * 0.5) + 1.0
        ratio = np.hypot(hw * wh[:, 0] * 0.5, hh * wh[:, 1] * 0.5) / init
    out[:, 265] = np.where(full, 1.0, np.minimum(ratio, 0.998))
    out[:, 266] = cx
    out[:, 267] = cy
    out[:, 268] = o[:, 276]
    return out.reshape(*lead, 269)
