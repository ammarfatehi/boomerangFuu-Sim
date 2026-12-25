"""D149: what the bot knows, worked out in one place (features.py + inputfix.py) and shared: the nets get it as inputs, MickBot reads it here.

One player, once a tick. Everything is relative to me, in units; players by id."""
from __future__ import annotations

import numpy as np

from allen_bot.features import SLASH_CD_S, FeatureExtractor, adapt_obs_277, oob_side_277
from allen_bot.livemap import LiveMap
from allen_bot.mapgrid import MapGrid
from allen_bot.recall import RecallTracker

DT = 1.0 / 60.0


class Sense:
    def __init__(self) -> None:
        self.fe, self.rec, self.maps, self.live = FeatureExtractor(1, frame_skip=1, oob=True, fix=True), RecallTracker(1, DT), {}, None

        self.fe.want_kill = True

    def on_round_start(self, map_info: dict) -> None:
        a = map_info.get("arena_id")
        if a not in self.maps:
            self.maps[a] = (MapGrid([map_info]), LiveMap([map_info], 1))
        self.grid, self.live = self.maps[a]
        self.wh, self.center = np.asarray(map_info["size"], np.float32)[None], np.asarray(map_info["center"], np.float32)[None]
        self.reset()

    def reset(self) -> None:
        self.fe.reset_all()
        self.rec.reset()

    def update(self, obs: np.ndarray, map_state, held: bool) -> "Sense":
        """obs: obs v2 (277); held: was the throw button down in the last tick."""
        raw = np.asarray(obs, np.float32)[None]
        mw, _, pb = self.grid.dyn_from_map_state(0, map_state)
        o = np.clip(np.nan_to_num(adapt_obs_277(raw), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        fix = self.fe.fix
        fix.traj = None
        self.fe.transform(o, self.wh, arena_walls=self.live.sync(np.zeros(1, np.int64), mw[None], pb[None]), arena_indices=np.zeros(1, np.int64),
                          arena_centers=self.center, oob_side=np.nan_to_num(oob_side_277(raw)), recall=self.rec, held=np.array([held]))
        self.me = self.center[0] + raw[0, :2] * self.wh[0] * 0.5
        self.my_slash = float(self.fe.self_slash_cd[0]) * SLASH_CD_S  # seconds until my slash is ready
        self.slash = self.fe.opp_slash_cd[0] * SLASH_CD_S  # the same for each player
        self.can_slash = bool(self.fe.can_slash[0])  # a press now goes off now
        self.kill_dir = self.fe.kill_dir[0]
        self.kill_now = float(self.fe.kill_now[0])  # the chance that a slash now kills if he needs .1 s to react (killsense.py)
        self.kill_s = float(self.fe.kill_ticks[0]) / 60  # it kills unless he reacts within this time
        self.discs = {}  # slot in the observation -> where a disc that can kill is after 0 .. 30 ticks
        if fix.traj is not None:
            _, k, p = fix.traj
            self.discs = {int(a): b - self.me for a, b in zip(k, p)}
        self.owner = np.where(fix.loose[0], -1, fix.own[0])  # by slot; -1 = nobody's (knocked out of a hand)
        return self

    def dash_path(self, pid: int) -> np.ndarray:
        """Where a player who is dashing is after 0 .. 30 ticks."""
        return self.fe.fix.dashes.path[0, pid] - self.me
