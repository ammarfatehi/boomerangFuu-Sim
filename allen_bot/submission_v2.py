"""allen-bot v2 tournament agent: obs v2 MLP + 4-frame stack + physics rollouts (no torch at play time). In numpy, and where our compiled code is there (training folders, a bot
that `bfu play` made) in Rust, ten times faster: fastbot.py. ALLEN_BOT_NUMPY=1: numpy.

Contract (training/README.md on main):
  - Class attribute `obs_version = 2` (269-float human-visible obs)
  - Optional hook `on_round_start(map_info: dict)` receives static arena geometry (walls, size, center)
  - `act(obs: (269,) float32) -> (5,) float32` and `reset() -> None`
  - Strict CPU budget: mean < 5.0 ms and p95 < 5.0 ms (never imports torch or privileged critic state)

Export actor-only weights once:
    python -m allen_bot.submission_v2 export runs/ppo_v2/best.pt allen_bot/weights_v2.npz

Validate:
    python scripts/validate_agent.py --agent allen_bot/submission_v2.py:AllenBotV2 --with-env
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Tiny matrices: BLAS threading only adds overhead/contention. Must be set before numpy loads BLAS.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np


def _pin_blas_one_thread() -> None:
    """If numpy was imported before us (env vars too late), set OpenBLAS threads to 1 at runtime."""
    import ctypes

    libs: list[str] = []
    try:
        with open("/proc/self/maps") as f:
            libs = sorted({ln.split()[-1] for ln in f if "openblas" in ln.lower() and ln.rstrip().endswith((".so", ".dll")) or ".so." in ln and "openblas" in ln.lower()})
    except OSError:
        pass
    if not libs:  # Windows / macOS: numpy ships openblas next to its core module
        import glob

        base = os.path.dirname(np.__file__)
        libs = glob.glob(os.path.join(base, "..", "numpy.libs", "*openblas*")) + glob.glob(os.path.join(base, ".libs", "*openblas*"))
    for path in libs:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for sym in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads", "openblas_set_num_threads64_", "openblas_set_num_threads"):
            fn = getattr(lib, sym, None)
            if fn is not None:
                fn(1)
                break


try:
    _pin_blas_one_thread()
except Exception:  # never let a tuning tweak break the submission
    pass

from allen_bot import portals
from allen_bot.memory import MEM_W
from allen_bot.stylein import STYLE_W, mix_heads, style_of
from allen_bot.aimbot import V2_ENEMY_OFF
from allen_bot.goals import N_GOALS, block as block_goals
from allen_bot.menu import AIM_W, MENU_NVEC, REL_W, aim_inputs, block_np, holding, keep_or_stop, two_step, walk_on, decode as decode_menu, rel_inputs_np
from allen_bot.recall import DASH_W, GOAL_W, REC_DISC, REC_W, REC_ME, REC_OPP, SEER_W, RecallTracker
from allen_bot.features import TOTAL_FEAT_DIM_PATH, GRID_START, PATH_START, TOTAL_FEAT_DIM_OOB, OOB_OPP_START, OOB_OPP_W, OOB_SELF_START, OOB_SELF_W, adapt_obs_277, oob_side_277, put_seat, put_shield, shields_of
from allen_bot.features import (
    DISC_FEAT_DIM,
    DISC_SLICE_END,
    DISC_SLICE_START,
    FeatureExtractor,
    OPP_FEAT_DIM,
    OPP_SLICE_END,
    OPP_SLICE_START,
    SELF_ENV_DIM,
)
from allen_bot.physics import ArenaWalls

N_DIRS = 16
DIRS = np.concatenate(
    [
        np.stack(
            [
                np.cos(np.arange(N_DIRS) * 2.0 * np.pi / N_DIRS),
                np.sin(np.arange(N_DIRS) * 2.0 * np.pi / N_DIRS),
            ],
            axis=1,
        ),
        np.zeros((1, 2)),
    ],
    axis=0,
).astype(np.float32)
NVEC = (17, 2, 2, 2)
OBS_DIM_V2 = 269
N_OPP, N_DISC = 5, 12
NEAR_OPP, NEAR_DISC = 2, 3
ATTN_HEADS = 4  # allen_bot.policy.ATTN_HEADS
DEFAULT_WEIGHTS = Path(__file__).with_name("weights_v2.npz")


def _erf(x: np.ndarray) -> np.ndarray:
    # Abramowitz-Stegun 7.1.26, max abs error 1.5e-7; keep everything float32 (no float64 scalars)
    s = np.sign(x)
    a = np.abs(x)
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * a)
    poly = (
        (
            (
                (np.float32(1.061405429) * t - np.float32(1.453152027)) * t
                + np.float32(1.421413741)
            )
            * t
            - np.float32(0.284496736)
        )
        * t
        + np.float32(0.254829592)
    ) * t
    y = np.float32(1.0) - poly * np.exp(-(a * a))
    return s * y


def _gelu_exact(x: np.ndarray) -> np.ndarray:
    return np.float32(0.5) * x * (np.float32(1.0) + _erf(x * np.float32(0.7071067811865476)))


# Every part and switch a net file can have (actor_enc.NAME) that this file handles. A new one goes here once it is built in below (test_net_switches.py).
KNOWN = set("""self_enc opp_enc disc_enc grid_enc trunk res attn core head router seer move_hold obs_mask press_min trunk_norm throw_toggle menu rel lock aim_lock keep no_slash
two_step dash_ahead goals true_inputs ready_inputs kill_input fight_inputs seat_input dash_clock shield_input push_input edge_input nav_input map_input change_input disc_way body_route portal_foe map_truth style_gate walk_hold""".split())


class AllenBotV2:
    """Pure-numpy obs v2 submission with 4-frame stack, ID-aligned history, and wall-aware physics rollouts."""

    obs_version = 2

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        frame_skip: int = 2,
        greedy: bool = True,
        seed: int = 0,
        temperature: float = 1.0,
    ) -> None:
        self.w: dict[str, np.ndarray] = {}
        with np.load(weights_path) as w:
            for k in w.files:
                v = w[k].astype(np.float32, copy=False)
                # Pre-transpose every 2D Linear weight to a contiguous (in, out) matrix once
                self.w[k] = np.ascontiguousarray(v.T) if k.endswith(".weight") and v.ndim == 2 else np.ascontiguousarray(v)
        if new := {k.split(".")[1] for k in self.w if k.startswith("actor_enc.")} - KNOWN:  # D243: an older copy of this file must not play a newer net without its inputs
            raise ValueError(f"{weights_path} has {', '.join(sorted(new))}, which this copy of the bot does not know: it would play it wrong. Use the code it was trained with, or newer")
        self.frame_skip = int(frame_skip)
        self.greedy = bool(greedy)
        self.temperature = max(float(temperature), 1e-3)  # D74: sampled play (greedy=False) at this temperature
        self.seed = int(seed)

        # Static arena cache keyed by arena_id so repeated rounds compile ArenaWalls once
        self._walls_cache: dict[str, ArenaWalls] = {}
        self._arena_wh = np.array([[32.0, 32.0]], dtype=np.float32)
        self._arena_center = np.array([[0.0, 0.0]], dtype=np.float32)
        self._arena_walls: ArenaWalls | None = None

        # D48: OOB-input weights have a wider self encoder (SELF_ENV_DIM + OOB_SELF_W rows after transpose)
        self.oob = self.w["actor_enc.self_enc.0.weight"].shape[0] in (SELF_ENV_DIM + OOB_SELF_W, SELF_ENV_DIM + OOB_SELF_W + REC_ME)
        self.rec = (RecallTracker(1, int(frame_skip) / 60.0)  # D119: button and recall inputs
                    if self.w["actor_enc.self_enc.0.weight"].shape[0] == SELF_ENV_DIM + OOB_SELF_W + REC_ME else None)
        self.menu, self.rel = "actor_enc.menu" in self.w, "actor_enc.rel" in self.w  # D140
        self.dash_ahead = "actor_enc.dash_ahead" in self.w  # D175
        self.goals_on, self._goals = "actor_enc.goals" in self.w, None  # D177
        self.seer = {k: self.w["actor_enc.seer." + k] for k in ("mu", "sd", "w0", "b0", "w1", "b1", "w2", "b2")} if "actor_enc.seer.b0" in self.w else None  # D178
        self.nvec = MENU_NVEC if self.menu else NVEC
        if self.goals_on:
            self.nvec = (MENU_NVEC[0], N_GOALS, *MENU_NVEC[2:])
        self.toggle = self.w.get("actor_enc.throw_toggle")  # D119: the throw output switches the button
        self._trunk = sorted({k[:-7] for k in self.w if k.startswith("actor_enc.trunk.") and k.endswith(".weight")},
                             key=lambda n: int(n.rsplit(".", 1)[1]))
        self.trunk_norm = "actor_enc.trunk_norm" in self.w  # D116
        self.res = [f"actor_enc.res.{i}." for i in range(sum(k.startswith("actor_enc.res.") and k.endswith(".a.weight") for k in self.w))]  # D235
        self.fe = FeatureExtractor(num_agents=1, frame_skip=self.frame_skip, oob=self.oob, fix="actor_enc.true_inputs" in self.w, ready="actor_enc.ready_inputs" in self.w, kill="actor_enc.kill_input" in self.w, fight=(2 if "actor_enc.seat_input" in self.w else 1) if "actor_enc.fight_inputs" in self.w else 0)
        # D51: egocentric grid inputs (conv weights kept 4D in the npz; pre-reshaped to im2col matrices here)
        self.grid = "actor_enc.grid_enc.near.0.weight" in self.w
        self._cw = {k[:-7]: np.ascontiguousarray(v.reshape(v.shape[0], -1).T) for k, v in self.w.items()
                    if k.endswith(".weight") and v.ndim == 4}
        self.path = False
        if self.grid:  # D58: trunk 4 wider than (self + pools + near slots + grid) -> route-to-zone vector
            emb = self.w["actor_enc.opp_enc.net.0.weight"].shape[1]
            base = (self.w["actor_enc.self_enc.0.weight"].shape[1] + 4 * emb + emb * (NEAR_OPP + NEAR_DISC)
                    + self.w["actor_enc.grid_enc.near_fc.0.weight"].shape[1] + self.w["actor_enc.grid_enc.far_fc.0.weight"].shape[1])
            self.path_w = int(self.w[self._trunk[0] + ".weight"].shape[0] - base - REL_W * self.rel - AIM_W * ("actor_enc.aim_lock" in self.w) - DASH_W * self.dash_ahead - GOAL_W * self.goals_on - SEER_W * (self.seer is not None) - STYLE_W * ("actor_enc.style_gate.weight" in self.w) - 16 * ("actor_enc.edge_input" in self.w) - 7 * ("actor_enc.nav_input" in self.w) - 6 * ("actor_enc.map_input" in self.w) - 2 * ("actor_enc.change_input" in self.w))  # 4: zone route (D58), 5: biased route + slash hint (D61)
            self.path = self.path_w in (4, 5)
        self.move_hold = int(np.ravel(self.w.get("actor_enc.move_hold", 1.0))[0])  # D88: decisions a direction is held
        if self.move_hold > 1 and ("actor_enc.menu" in self.w) != ("actor_enc.walk_hold" in self.w):
            raise ValueError(f"{weights_path}: a menu net that holds its walks has the mark walk_hold, any other has not (D253)")
        self.attn = sum(k.startswith("actor_enc.attn.blocks.") and k.endswith(".qkv.weight") for k in self.w)  # D89: transformer blocks
        self.memory = None
        if "actor_enc.attn.mem_pos" in self.w:  # D91
            from allen_bot.memory import FrameMemory
            self.memory = FrameMemory(1, self.w["actor_enc.attn.mem_pos"].shape[0])
        self.core = "actor_enc.core.out.weight" in self.w  # D158: LSTM; its state lasts one round
        self._hc = self._hc_place = None
        R = "actor_enc.router."  # D185: the auto router's own net, under the names the main net has
        name = lambda k: "actor_enc." + k[len(R):].removeprefix("enc.")
        self._own = ({name(k): v for k, v in self.w.items() if k.startswith(R)}, {name(k): v for k, v in self._cw.items() if k.startswith(R)}) if R + "head.weight" in self.w else None
        m = self.w.get("actor_enc.obs_mask")
        self._obs_mask = m if m is not None and (m != 1.0).any() else None
        self._zonenav = self._index = self._map_info = None
        self._zone_cache: dict = {}
        self._mapgrid = None
        self._truth, self._truth_cache = None, {}  # D243: where the map really ends
        self._look = None  # D318: who is seen through a portal now
        self._live, self._live_cache = None, {}  # D148: gates, pots, portals and floor as they are now
        self._grid_cache: dict = {}
        self._map_state = None
        self._ahead, self._ahead_cache = None, {}
        self._im2col: dict = {}
        from allen_bot import fastbot
        self.fast = fastbot.attach(self)
        self.reset()

    def reset(self) -> None:
        # Re-seed per episode for strict validator determinism after reset()
        self.rng = np.random.default_rng(self.seed)
        self.fe.reset_all()
        if self.memory is not None:
            self.memory.reset()
        if self.rec is not None:
            self.rec.reset()
        self.tick = 0
        self._hold_left = self._hold_dir = 0
        self._held = False  # D140: is the throw button down
        self._hc = self._hc_place = None
        self.last = np.zeros(5, dtype=np.float32)

    def on_round_start(self, map_info: dict) -> None:
        """Receive static arena geometry once per round (training/README.md map_info contract)."""
        if not isinstance(map_info, dict):
            return
        size = map_info.get("size")
        if size is not None and len(size) == 2:
            self._arena_wh = np.array([[float(size[0]), float(size[1])]], dtype=np.float32)
        center = map_info.get("center")
        if center is not None and len(center) == 2:
            self._arena_center = np.array([[float(center[0]), float(center[1])]], dtype=np.float32)
        aid = map_info.get("arena_id")
        if isinstance(aid, str) and aid in self._walls_cache:
            self._arena_walls = self._walls_cache[aid]
        else:
            walls = ArenaWalls.from_map_info(map_info)
            if isinstance(aid, str):
                self._walls_cache[aid] = walls
            self._arena_walls = walls
        if self.grid:
            from allen_bot.mapgrid import MapGrid
            key = aid if isinstance(aid, str) else None
            if key is not None and key in self._grid_cache:
                self._mapgrid = self._grid_cache[key]
            else:
                from allen_bot.maptruth import floor_infos
                self._mapgrid = MapGrid(floor_infos([map_info]) if "actor_enc.map_truth" in self.w else [map_info])
                if key is not None:
                    self._grid_cache[key] = self._mapgrid
        if self.path:
            from allen_bot.zonenav import ZoneNav, true_routes
            if self.fast is not None:
                from allen_bot.fastfeat import FastZoneNav as ZoneNav
            key = aid if isinstance(aid, str) else None
            if key is not None and key in self._zone_cache:
                self._zonenav = self._zone_cache[key]
            else:
                self._zonenav = ZoneNav(true_routes([map_info]) if "actor_enc.map_truth" in self.w else [map_info], cache_size=4096)
                if self.path_w == 5 and self.fast is None:  # D61: precompute every enemy-block route now, not during act()
                    self._zonenav.warm(0, portals.OLD)
                if key is not None:
                    self._zone_cache[key] = self._zonenav
        if self.goals_on:
            from allen_bot.goals import Goals
            self._goals = Goals([map_info], 1, body="actor_enc.body_route" in self.w)
        if "actor_enc.map_input" in self.w:  # D308
            from allen_bot.mapindex import index_rows
            self._index = index_rows([map_info])
        self._map_info = map_info
        self._nav = None
        if "actor_enc.nav_input" in self.w:  # D286
            from allen_bot.navigator import Navigator
            self._nav = Navigator([map_info], 1)
        self._free = np.array([bool(map_info.get("allow_oob"))])
        from allen_bot import ahead  # D320: things that move by themselves
        self._ahead = None
        if ahead.moves(map_info) and {"actor_enc.body_route", "actor_enc.disc_way", "actor_enc.nav_input"} & set(self.w):
            self._ahead = self._ahead_cache.get(aid) or ahead.Ahead(map_info); self._ahead_cache[aid] = self._ahead; self._ahead.forget()
        for g in (self._goals, self._nav and self._nav.goals):
            if g is not None: g.ahead = self._ahead
        self._live = None
        if self.fe.fix is not None:
            from allen_bot.livemap import LiveMap
            key = aid if isinstance(aid, str) else None
            self._live = self._live_cache.get(key) or LiveMap([map_info], 1)
            if key is not None:
                self._live_cache[key] = self._live
        if "actor_enc.body_route" in self.w and self._zonenav is not None:  # D272: worked out now, not in the first decision
            from allen_bot.ways import Ways
            if getattr(self._zonenav, "ways", None) is None:
                self._zonenav.ways = Ways(self._zonenav, self._live)
            for bits in {self._zonenav._state(0, None, None)[1], 0}:
                self._zonenav.ways._full(self._zonenav.ways._edges(0, self._zonenav._state(0, None, None)[0], bits)[0])
            Ways.no_pots(self._live)
        self._truth = None
        if "actor_enc.map_truth" in self.w:  # D243
            from allen_bot.maptruth import MapTruth
            self._truth = self._truth_cache.get(aid) or MapTruth([map_info], 1, fast=self.fast is not None)
            if isinstance(aid, str):
                self._truth_cache[aid] = self._truth
        self._map_state = None
        # Ensure fresh frame stack & tracked timers for the new round
        self.fe.reset_all()
        if self.memory is not None:
            self.memory.reset()
        if self.rec is not None:
            self.rec.reset()
        self.tick = 0
        self._hold_left = self._hold_dir = 0
        self._held = False  # D140: is the throw button down
        self._hc = self._hc_place = None
        self.last = np.zeros(5, dtype=np.float32)
        if self.fast is not None:
            self.fast.round(self, aid if isinstance(aid, str) else None)

    def observe_map(self, map_state: dict) -> None:
        """Per-tick dynamic map state (gates, switch cooldowns, broken boxes) for the D51 grids."""
        self._map_state = map_state

    def _grid_obs(self, raw: np.ndarray) -> np.ndarray:
        from allen_bot.mapgrid import GRID_DIM
        if self._mapgrid is None:
            return np.zeros(GRID_DIM, dtype=np.float32)
        mw, sw, pb = self._mapgrid.dyn_from_map_state(0, self._map_state)
        if self.fast is not None and self.fast.maps is not None:
            return self.fast.grid(raw, mw, sw, pb)
        return self._mapgrid.build(np.zeros(1, np.int64), raw[None], mw[None], sw[None], pb[None])[0]

    def _conv(self, name: str, x: np.ndarray, stride: int) -> np.ndarray:
        """3x3 conv, padding 1, on (C, H, W) -> ReLU(out) (O, H', W'); im2col via a cached gather index."""
        C, H, W = x.shape
        key = (C, H, W, stride)
        g = self._im2col.get(key)
        if g is None:
            Hp, Wp = H + 2, W + 2
            oy = np.arange(0, H, stride)
            ox = np.arange(0, W, stride)
            c, ky, kx = np.meshgrid(np.arange(C), np.arange(3), np.arange(3), indexing="ij")  # (C,3,3) order
            base = (c * Hp * Wp + ky * Wp + kx).reshape(-1)  # C*9
            pos = (oy[:, None] * Wp + ox[None, :]).reshape(-1)  # H'*W'
            g = (pos[:, None] + base[None, :], len(oy), len(ox), np.zeros((C, Hp, Wp), np.float32))
            self._im2col[key] = g
        idx, ho, wo, buf = g
        buf[:, 1:-1, 1:-1] = x
        y = buf.reshape(-1)[idx] @ self._cw[name] + self.w[name + ".bias"]
        return np.maximum(y.T, 0.0).reshape(-1, ho, wo)

    def _grid_embed(self, g: np.ndarray) -> np.ndarray:
        from allen_bot.mapgrid import FAR_N, N_CH, NEAR_N
        nn_ = N_CH * NEAR_N * NEAR_N
        p = "actor_enc.grid_enc."
        n = self._conv(p + "near.2", self._conv(p + "near.0", g[:nn_].reshape(N_CH, NEAR_N, NEAR_N), 1), 2)
        f = self._conv(p + "far.2", self._conv(p + "far.0", g[nn_:].reshape(N_CH, FAR_N, FAR_N), 1), 2)
        return np.concatenate([np.maximum(self._lin(p + "near_fc.0", n.reshape(-1)), 0.0),
                               np.maximum(self._lin(p + "far_fc.0", f.reshape(-1)), 0.0)])

    # --- Pure-numpy layers matching allen_bot.policy.ObsV2Encoder + actor_heads
    def _lin(self, name: str, x: np.ndarray) -> np.ndarray:
        return x @ self.w[name + ".weight"] + self.w[name + ".bias"]

    def _embed(self, prefix: str, x: np.ndarray, exists: np.ndarray) -> np.ndarray:
        h = _gelu_exact(self._lin(prefix + ".net.0", x))
        return _gelu_exact(self._lin(prefix + ".net.2", h)) * exists[:, None]

    def _norm(self, name: str, x: np.ndarray) -> np.ndarray:
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * self.w[name + ".weight"] + self.w[name + ".bias"]

    def _block(self, p: str, t: np.ndarray) -> np.ndarray:
        """One transformer block over the tokens that exist, (K, d) -> (K, d) (allen_bot.policy.AttnBlock)."""
        K, d = t.shape
        q, k, v = self._lin(p + "qkv", self._norm(p + "n1", t)).reshape(K, 3, ATTN_HEADS, d // ATTN_HEADS).transpose(1, 2, 0, 3)
        a = q @ k.transpose(0, 2, 1) / np.float32((d // ATTN_HEADS) ** 0.5)
        a = np.exp(a - a.max(-1, keepdims=True))
        t = t + self._lin(p + "out", (a / a.sum(-1, keepdims=True) @ v).transpose(1, 0, 2).reshape(K, d))
        return t + self._lin(p + "ff2", _gelu_exact(self._lin(p + "ff1", self._norm(p + "n2", t))))

    def _attend(self, me: np.ndarray, opp: np.ndarray, opp_e: np.ndarray, disc: np.ndarray, disc_e: np.ndarray, past: np.ndarray | None):
        """D89: me, enemies and discs attend to each other (allen_bot.policy.EntityAttention)."""
        a, ie, idc = "actor_enc.attn.", np.nonzero(opp_e)[0], np.nonzero(disc_e)[0]
        t = np.concatenate([self._lin(a + "me_in", me)[None], opp[ie], disc[idc]])
        if past is not None:
            ok = past[:, 0] > 0.5
            t = np.concatenate([t, self._lin(a + "mem_in", past[ok]) + self.w[a + "mem_pos"][ok]])
        for i in range(self.attn):
            t = self._block(f"{a}blocks.{i}.", t)
        opp, disc = opp.copy(), disc.copy()
        opp[ie], disc[idc] = t[1:1 + len(ie)], t[1 + len(ie):1 + len(ie) + len(idc)]
        return me + self._lin(a + "me_out", t[0]), opp, disc

    @staticmethod
    def _pool(h: np.ndarray, exists: np.ndarray) -> np.ndarray:
        cnt = max(float(exists.sum()), 1.0)
        mean = h.sum(axis=0) / np.float32(cnt)
        if exists.any():
            mx = np.where(exists[:, None] > 0.0, h, np.float32(-1e4)).max(axis=0)
        else:
            mx = np.zeros(h.shape[1], dtype=np.float32)
        return np.concatenate([mean, mx])

    def _encode_features(self, feat: np.ndarray) -> np.ndarray:
        me_env = feat[:SELF_ENV_DIM]
        opp = feat[OPP_SLICE_START:OPP_SLICE_END].reshape(N_OPP, OPP_FEAT_DIM)
        opp_e = (opp[:, 4] > 0.5).astype(np.float32)
        disc = feat[DISC_SLICE_START:DISC_SLICE_END].reshape(N_DISC, DISC_FEAT_DIM)
        disc_e = (disc[:, 6] > 0.5).astype(np.float32)
        if self.oob:
            me_env = np.concatenate([me_env, feat[OOB_SELF_START:OOB_SELF_START + OOB_SELF_W]])
            opp = np.concatenate([opp, feat[OOB_OPP_START:TOTAL_FEAT_DIM_OOB].reshape(N_OPP, OOB_OPP_W)], axis=-1)
        if self.rec is not None:
            r, a, b = feat[TOTAL_FEAT_DIM_PATH:TOTAL_FEAT_DIM_PATH + REC_W], REC_ME, REC_ME + N_OPP * REC_OPP
            me_env = np.concatenate([me_env, r[:a]])
            opp = np.concatenate([opp, r[a:b].reshape(N_OPP, REC_OPP)], axis=-1)
            disc = np.concatenate([disc, r[b:].reshape(N_DISC, REC_DISC)], axis=-1)

        opp_h, disc_h = self._embed("actor_enc.opp_enc", opp, opp_e), self._embed("actor_enc.disc_enc", disc, disc_e)
        me_h = _gelu_exact(self._lin("actor_enc.self_enc.0", me_env))
        if self.attn:
            me_h, opp_h, disc_h = self._attend(me_h, opp_h, opp_e, disc_h, disc_e,
                                              feat[TOTAL_FEAT_DIM_PATH:].reshape(-1, MEM_W) if self.memory else None)
        x = np.concatenate(
            [me_h, self._pool(opp_h, opp_e), self._pool(disc_h, disc_e), opp_h[:NEAR_OPP].reshape(-1), disc_h[:NEAR_DISC].reshape(-1)]
        )
        if self.grid:
            x = np.concatenate([x, self._grid_embed(feat[GRID_START:PATH_START])])
        if self.path:
            x = np.concatenate([x, feat[PATH_START:PATH_START + self.path_w]])
        if self.rel:
            x = np.concatenate([x, rel_inputs_np(feat[None])[0]])
        if "actor_enc.aim_lock" in self.w:
            x = np.concatenate([x, aim_inputs(feat[None], np)[0]])
        if self.dash_ahead:
            x = np.concatenate([x, feat[TOTAL_FEAT_DIM_PATH + REC_W:TOTAL_FEAT_DIM_PATH + REC_W + DASH_W]])
        if self.goals_on:
            x = np.concatenate([x, feat[-GOAL_W:]])
        if self.seer is not None:
            x = np.concatenate([x, self._ask(feat)])
        if "actor_enc.style_gate.weight" in self.w:  # D255
            x = np.concatenate([x, style_of(feat[None])[0]])
        if "actor_enc.edge_input" in self.w:  # D264
            from allen_bot.edges import edges_of
            x = np.concatenate([x, edges_of(feat[None])[0]])
        if "actor_enc.nav_input" in self.w:  # D286
            from allen_bot.navigator import nav_of
            x = np.concatenate([x, nav_of(feat[None])[0]])
        if "actor_enc.map_input" in self.w:  # D308
            from allen_bot.mapindex import index_of
            x = np.concatenate([x, index_of(feat[None])[0]])
        if "actor_enc.change_input" in self.w:  # row 228
            from allen_bot.mapchange import change_of
            x = np.concatenate([x, change_of(feat[None])[0]])
        for name in self._trunk:  # D50: any depth
            x = self._lin(name, x)
            if self.trunk_norm:  # D116: as torch's layer_norm
                x = x - x.mean()
                x = x / np.sqrt((x * x).mean() + 1e-5)
            x = _gelu_exact(x)
        for p in self.res:  # D235: x + b(relu(a(norm(x))))
            x = x + self._lin(p + "b", np.maximum(self._lin(p + "a", self._norm(p + "norm", x)), 0.0))
        return x.astype(np.float32, copy=False)

    def _ask(self, feat: np.ndarray) -> np.ndarray:
        """D178: the separate net's answers, as Told.forward (seer.py)."""
        s = self.seer
        y = np.clip((np.concatenate([feat[0:150], feat[326:400], feat[TOTAL_FEAT_DIM_PATH:TOTAL_FEAT_DIM_PATH + REC_W]]) - s["mu"]) / s["sd"], -8, 8)
        m = lambda k, v: s["w" + k] @ v + s["b" + k]
        y = m("2", _gelu_exact(m("1", _gelu_exact(m("0", y)))))
        return np.concatenate([1 / (1 + np.exp(-y[:5])), np.clip(y[5:13], -4, 4), 1 / (1 + np.exp(-y[13:]))]).astype(np.float32)

    def _remember(self, x: np.ndarray) -> np.ndarray:
        """One step of allen_bot.lstm.Core."""
        p = "actor_enc.core."
        n = self.w[p + "out.weight"].shape[0]
        h, c = self._hc if self._hc is not None else (np.zeros(n, np.float32), np.zeros(n, np.float32))
        z = (self.w[p + "lstm.weight_ih_l0"] @ x + self.w[p + "lstm.bias_ih_l0"]
             + self.w[p + "lstm.weight_hh_l0"] @ h + self.w[p + "lstm.bias_hh_l0"])
        i, f, o = (np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(z[k * n:(k + 1) * n], -60.0, 60.0))) for k in (0, 1, 3))
        c = f * c + i * np.tanh(z[2 * n:3 * n])
        self._hc = (o * np.tanh(c), c)
        return x + self._lin(p + "out", self._hc[0])

    def _place(self, feat: np.ndarray) -> np.ndarray:
        """D185: the auto router's logits, as router.Router.step."""
        if self.fast is not None and getattr(self.fast, "router", None) is not None:
            return self.fast.place(self, feat)
        main = self.w, self._cw, self._hc, self.res
        self.w, self._cw, self._hc, self.res = *self._own, self._hc_place, ()  # residual blocks belong to the main net alone
        try:
            h = self._encode_features(feat)
            if "actor_enc.core.out.weight" in self.w:
                h = self._remember(h); self._hc_place = self._hc
            return self._lin("actor_enc.head", h)
        finally:
            self.w, self._cw, self._hc, self.res = main

    def logits_from_features(self, feat: np.ndarray) -> list[np.ndarray]:
        seen = feat if self._obs_mask is None else feat * self._obs_mask  # as in training: only the net itself does not see them, the rules of the menu do
        if self.fast is not None and self.fast.net is not None:
            out = self.fast.heads(self, seen)
        else:
            hid = self._encode_features(seen)
            if self.core:
                hid = self._remember(hid)
            out = [self._lin(f"actor_heads.{k}", hid) for k in range(len(NVEC))]
        if self.menu:
            self._charging = holding(feat[None])[0]
            raw = out[0]; n = MENU_NVEC[0]
            if "actor_enc.style_gate.weight" in self.w:  # D255; nobody tells a match bot anything yet: feat holds 0 there, "nothing known"
                raw = mix_heads(raw[None], style_of(feat[None]), self.w["actor_enc.style_gate.weight"].T, np)[0]
            out[0] = block_np(raw[None, :n], feat[None], "actor_enc.lock" in self.w, "actor_enc.no_slash" in self.w, "actor_enc.aim_lock" in self.w)[0]
            if "actor_enc.two_step" in self.w:  # D192
                out[0] = two_step(np.concatenate([out[0], raw[n:]])[None], np)[0]
            if "actor_enc.keep" in self.w:  # D168
                out[0] = keep_or_stop(out[0][None], feat[None], out[1][:1], out[2][:1], np)[0]
        if self.goals_on:
            out[1] = block_goals((self._place(feat) if self._own else out[1])[None], feat[None], np)[0]
        if self.toggle is not None:
            out[1] = out[1] + np.array([0.0, self.toggle[int(feat[TOTAL_FEAT_DIM_PATH] > 0.5)]], np.float32)
        return out

    def logits(self, obs: np.ndarray) -> list[np.ndarray]:
        raw = np.asarray(obs, dtype=np.float32).reshape(-1)
        side = np.nan_to_num(oob_side_277(raw))[None, :] if self.oob else None
        obs = np.clip(
            # D86: no arena size here. The training env (env._adapt) never passed one, so passing it gave the net
            # different zone radius / edge / shrink-rate inputs in sudden death than it was trained on.
            np.nan_to_num(adapt_obs_277(raw), nan=0.0, posinf=10.0, neginf=-10.0),
            -10.0,
            10.0,
        )
        walls = self._arena_walls
        if self._live is not None and self._mapgrid is not None:
            mw, _, pb = self._mapgrid.dyn_from_map_state(0, self._map_state)
            walls = self._live.sync(np.zeros(1, np.int64), mw[None], pb[None])
            if self._truth is not None:
                obs = self._truth.repair(np.zeros(1, np.int64), obs[None], mw[None], pb[None])[0]
        held = np.array([self._held]) if self.menu else self.last[2:3] > 0.5
        if self._ahead is not None: self._ahead.see(self._map_state)
        feat = self.fe.transform(
            obs[None, :],
            self._arena_wh,
            arena_walls=walls,
            arena_centers=self._arena_center,
            oob_side=side,
            recall=self.rec,
            held=held,
            dash_clock=np.ones(1, bool) if "actor_enc.dash_clock" in self.w else None,
            true_clocks=np.ones(1, bool) if self._truth is not None else None,
        )
        if self._truth is not None:
            from allen_bot.maptruth import put_edge
            put_edge(feat, obs[None, :], side, self._arena_wh)
        if "actor_enc.disc_way" in self.w and self._zonenav is not None:  # D270
            from allen_bot.discway import put_way
            put_way(feat, obs[None, :], self._zonenav, np.zeros(1, np.int64), walls, np.zeros(1, np.int64), self._arena_wh, self._arena_center, pb[None], mw[None])
            if self._ahead is not None: self._ahead.put_way(feat, obs[None, :], self._arena_wh, self._arena_center)
        if "actor_enc.push_input" in self.w:  # D262
            from allen_bot.pushes import put_push
            put_push(feat, obs[None, :], side, walls, np.zeros(1, np.int64), self._arena_wh, self._arena_center, self._free)
        self._look, line = None, obs
        if "actor_enc.portal_foe" in self.w and self._truth is not None:  # D318
            from allen_bot.beyond import look
            self._look = look(self._truth.win, obs[None, :], np.zeros(1, np.int64), self._arena_wh, self._arena_center, walls, np.zeros(1, np.int64), np.ones(1, bool), "actor_enc.disc_way" in self.w)
            line = obs if self._look is None else self._look.raw(obs[None, :])[0]
        if "actor_enc.edge_input" in self.w:  # D264
            from allen_bot.edges import put_edges
            put_edges(feat, line[None, :], side, walls, np.zeros(1, np.int64), self._arena_wh, self._arena_center, self._free)
        if "actor_enc.map_input" in self.w and self._index is not None:  # D308
            from allen_bot.mapindex import index_of
            index_of(feat)[:] = self._index
        if "actor_enc.change_input" in self.w and self._map_info is not None:  # row 228
            from allen_bot import mapchange
            mapchange.put_change(feat, np.full(1, mapchange.left(self._map_info, self._map_state), np.float32))
        if "actor_enc.shield_input" in self.w:
            put_shield(feat, obs[None, :], shields_of(self._map_state))
        feat = (put_seat(feat, obs[None, :]) if "actor_enc.seat_input" in self.w else feat)[0]
        if self.grid:
            feat = np.concatenate([feat, self._grid_obs(np.nan_to_num(raw))])
        if self.path:
            if self._zonenav is None:
                pf = np.zeros(self.path_w, np.float32)
            else:
                mw = pb = None
                if self._mapgrid is not None:
                    mw, _, pb = self._mapgrid.dyn_from_map_state(0, self._map_state)
                    mw, pb = mw[None], pb[None]
                r1 = np.nan_to_num(raw)[None]
                if self.path_w == 5:  # D61: zone in sudden death, else nearest enemy; gates/crates/switches aware
                    pf = self._zonenav.biased_feats(np.zeros(1, np.int64), r1, pb=pb, mw=mw, through=portals.OLD)[0][0]
                    if "actor_enc.body_route" in self.w:
                        from allen_bot.bodyroute import put_route
                        pf = put_route(np.array(pf)[None], r1, self._zonenav, np.zeros(1, np.int64), walls, np.zeros(1, np.int64), pb, mw)[0]
                        if self._ahead is not None: pf = self._ahead.put_route(pf[None], r1, self._zonenav.half[0], self._zonenav.centers[0])[0]
                else:
                    pf = self._zonenav.feats(np.zeros(1, np.int64), r1, through=portals.OLD)[0][0][:4]
            feat = np.concatenate([feat, pf])
        if self.memory is not None:
            feat = np.concatenate([feat, self.memory.update(obs[None])[0]])
        if self.rec is not None:
            feat = np.concatenate([feat, (self.fe.rec_out if self.fe.fix is not None else self.rec.update(self.fe.raw, held, self._arena_wh))[0]])
        if self.dash_ahead:
            from allen_bot.dashahead import inputs
            feat = np.concatenate([feat, inputs(walls, feat[None], obs[None], self._arena_wh, self._arena_center, np.ones(1, bool))[0]])
        if self.goals_on:
            feat = np.concatenate([feat, self._goals.refresh(np.zeros(1, np.int64), feat[None], self._arena_wh, self._arena_center, side, [x[None] for x in self._mapgrid.dyn_from_map_state(0, self._map_state)], walls=walls if self._live is not None else None)[0]])
        if "actor_enc.nav_input" in self.w and self._nav is not None:  # last: the router reads all the others
            feat = self._nav.put(np.ascontiguousarray(feat[None], np.float32), np.ones(1, bool), np.zeros(1, np.int64), self._arena_wh, self._arena_center, side,
                                 [x[None] for x in self._mapgrid.dyn_from_map_state(0, self._map_state)], None, walls, False, self._look, self.fe.fight_in)[0]
        elif self._look is not None:
            feat = self._look.put(np.ascontiguousarray(feat[None], np.float32), self.fe.fight_in)[0]
        return self.logits_from_features(feat)

    def _decide(self, obs: np.ndarray) -> np.ndarray:
        out: list[int] = []
        said = self.logits(obs)
        for lg, n in zip(said, self.nvec):
            if self.greedy:
                out.append(int(np.argmax(lg)))
            else:
                z = lg / self.temperature
                p = np.exp(z - z.max())
                cdf = np.cumsum(p)
                out.append(min(int(np.searchsorted(cdf, self.rng.random() * cdf[-1], side="right")), n - 1))
        if self.menu:
            d, k, left, _ = walk_on(np.array(out[:1]), said[0][None], np.array([self._hold_dir]), np.array([self._hold_left]), self.move_hold)
            out[0], self._hold_dir, self._hold_left = int(d[0]), int(k[0]), int(left[0])
        elif self._hold_left > 0:
            out[0], self._hold_left = self._hold_dir, self._hold_left - 1
        else:
            self._hold_dir, self._hold_left = out[0], self.move_hold - 1
        if self.menu:
            o = adapt_obs_277(np.nan_to_num(np.asarray(obs, np.float32).reshape(-1)))[None]
            e = o[:, V2_ENEMY_OFF:V2_ENEMY_OFF + 5]
            to = e[:, :2] * self._arena_wh * (e[:, 4:5] > 0.5)
            self._seq, held = decode_menu(np.array(out[:1]), to if self._look is None else self._look.line(to), self.frame_skip, self._charging)
            self._held = bool(held[0])
            if self.goals_on:
                self._goals.choose(np.array(out[1:2]))
            return self._seq[0, 0].copy()
        if self.toggle is not None:
            out[1] ^= int(self.last[2] > 0.5)
        a = np.zeros(5, dtype=np.float32)
        a[0:2] = DIRS[out[0]]
        a[2:5] = out[1:4]
        return a

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self.tick % self.frame_skip == 0:
            self.last = self._decide(obs)
        elif self.menu:  # D140: a throw presses on the first tick and lets go on the second
            self.last = self._seq[self.tick % self.frame_skip, 0].copy()
        self.tick += 1
        return self.last.copy()


def export(ckpt: str, out: str) -> None:
    """Export ONLY actor weights (`actor_enc.*`, `actor_heads.*`) to a pure-numpy `.npz` archive."""
    import torch

    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    if sd["actor_enc.self_enc.0.weight"].shape[1] > SELF_ENV_DIM + OOB_SELF_W + REC_ME:
        raise ValueError(f"{ckpt} is an oracle actor (D88): it reads hidden sim state and can't play a real match")
    if "actor_enc.label_in.weight" in sd:
        raise ValueError(f"{ckpt} was told who it plays (--opp-label, D97) and can't play a real match")
    from allen_bot.policy import fold_input_scales
    sd = fold_input_scales({k: v for k, v in sd.items() if k.startswith(("actor_enc.", "actor_heads."))})  # D152
    actor_arrays = {
        k: v.detach().cpu().numpy().astype(np.float32)
        for k, v in sd.items()
        if k.startswith(("actor_enc.", "actor_heads."))
    }
    if not actor_arrays:
        raise ValueError(f"No actor_enc/actor_heads tensors found in {ckpt}")
    np.savez(out, **actor_arrays)
    total_params = sum(a.size for a in actor_arrays.values())
    print(f"wrote {out} ({len(actor_arrays)} actor tensors, {total_params:,} params; critic excluded)")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3])
    else:
        print("Usage: python -m allen_bot.submission_v2 export <ckpt.pt> <out.npz>")
        raise SystemExit(1)
