"""PettingZoo ParallelEnv wrapper around the Rust 60 Hz Boomerang Fu simulator."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from bfu_sim._sim_core import (
    ACTION_DIM,
    NUM_PLAYERS,
    OBS_DIM,
    OBS_DIM_V2,
    TICK_STATS_DIM,
    SimCore,
)
from bfu_sim.replay import build_replay_dict
from bfu_sim.replay import save_replay as _save_replay

# Module-level caches to avoid re-reading and JSON-parsing 79 arena files per env instantiation
_CONSTANTS_CACHE: dict[Path, tuple[str, dict[str, Any]]] = {}
_ARENAS_CACHE: dict[Path, tuple[dict[str, str], dict[str, dict[str, Any]]]] = {}


def _load_constants_cached(const_file: Path) -> tuple[str, dict[str, Any]]:
    key = const_file.resolve()
    cached = _CONSTANTS_CACHE.get(key)
    if cached is not None:
        return cached
    if not const_file.exists():
        raise FileNotFoundError(f"Game constants not found: {const_file}")
    raw = const_file.read_text(encoding="utf-8")
    parsed = json.loads(raw)
    _CONSTANTS_CACHE[key] = (raw, parsed)
    return raw, parsed


def _load_arenas_cached(arenas_dir: Path) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    key = arenas_dir.resolve()
    cached = _ARENAS_CACHE.get(key)
    if cached is not None:
        return cached
    arena_paths = sorted(arenas_dir.glob("*.json"))
    if not arena_paths:
        raise FileNotFoundError(f"No arena JSON files found in: {arenas_dir}")
    arenas_json: dict[str, str] = {}
    arenas_dict: dict[str, dict[str, Any]] = {}
    for p in arena_paths:
        raw = p.read_text(encoding="utf-8")
        parsed = json.loads(raw)
        aid = parsed["id"]
        arenas_json[aid] = raw
        arenas_dict[aid] = parsed
    _ARENAS_CACHE[key] = (arenas_json, arenas_dict)
    return arenas_json, arenas_dict


def _resolve_default_data_dir() -> Path:
    """Locate the simulator ``data/`` directory across wheel and source installs.

    Checks in order for the first directory containing ``game_constants.json``:
    1. ``$BFU_SIM_DATA_DIR`` (explicit override)
    2. ``<package>/data`` (bundled inside ``bfu_sim/``)
    3. ``<site-packages-or-repo>/data`` (wheel-bundled or source checkout)
    4. ``<cwd>/data`` (working directory fallback)
    """
    candidates: list[Path] = []
    env_dir = os.environ.get("BFU_SIM_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    pkg_dir = Path(__file__).resolve().parent
    candidates.extend(
        [
            pkg_dir / "data",
            Path(__file__).resolve().parents[1] / "data",
            Path.cwd() / "data",
        ]
    )
    for candidate in candidates:
        if (candidate / "game_constants.json").exists():
            return candidate
    return candidates[0]


DEFAULT_DATA_DIR = _resolve_default_data_dir()


class BoomerangFuEnv(ParallelEnv):
    """6-player simultaneous-action Boomerang Fu PettingZoo ParallelEnv."""

    metadata: ClassVar[dict[str, Any]] = {
        "name": "boomerang_fu_v1",
        "render_modes": ["rgb_array"],
        "is_parallelizable": True,
    }

    def __init__(
        self,
        arena_id: str | None = None,
        data_dir: str | Path | None = None,
        record_replay: bool = False,
        render_mode: str | None = None,
        constants_path: str | Path | None = None,
        active_players: int = NUM_PLAYERS,
        powerups_enabled: bool = True,
        merged_dash_slash: bool = False,
        obs_version: int = 1,
        combat_delay_at_start_s: float | None = None,
    ) -> None:
        """``combat_delay_at_start_s``: seconds before players get their disc each round. The real
        game uses 1.2 (Player.combatDelayAtStart); None keeps the constants file's value (0 = armed)."""
        super().__init__()
        self.data_dir = Path(data_dir) if data_dir is not None else _resolve_default_data_dir()
        self.render_mode = render_mode
        self.record_replay = bool(record_replay)
        self.active_players: int = max(1, min(NUM_PLAYERS, int(active_players)))
        self._powerups_enabled: bool = bool(powerups_enabled)
        self._merged_dash_slash: bool = bool(merged_dash_slash)
        if int(obs_version) not in (1, 2):
            raise ValueError(f"obs_version must be 1 or 2, got {obs_version!r}")
        self.obs_version: int = int(obs_version)
        self.obs_dim: int = OBS_DIM if self.obs_version == 1 else OBS_DIM_V2

        const_file = Path(constants_path) if constants_path is not None else self.data_dir / "game_constants.json"
        self._constants_json, self._constants_dict = _load_constants_cached(const_file)
        if combat_delay_at_start_s is not None:
            self._constants_dict = copy.deepcopy(self._constants_dict)
            self._constants_dict["competition_rules"]["combat_delay_at_start_s"] = float(combat_delay_at_start_s)
            self._constants_json = json.dumps(self._constants_dict)

        arenas_dir = self.data_dir / "arenas"
        self._arenas_json, self._arenas_dict = _load_arenas_cached(arenas_dir)

        if arena_id is None:
            arena_id = "rooms" if "rooms" in self._arenas_json else next(iter(self._arenas_json))
        elif arena_id not in self._arenas_json:
            raise ValueError(f"Unknown arena_id {arena_id!r}. Available: {sorted(self._arenas_json)}")

        self.arena_id: str = arena_id
        self.possible_agents: list[str] = [f"player_{i}" for i in range(NUM_PLAYERS)]
        self._agent_to_idx: dict[str, int] = {a: i for i, a in enumerate(self.possible_agents)}
        self.agents: list[str] = []

        self._seed: int = 0
        self._auto_seed_counter: int = 1
        self._sim = SimCore(
            self._constants_json,
            self._arenas_json[self.arena_id],
            self._seed,
            self.active_players,
            self._powerups_enabled,
            self._merged_dash_slash,
            obs_version=self.obs_version,
        )
        self._act_buf = np.zeros((NUM_PLAYERS, ACTION_DIM), dtype=np.float32)
        self._replay_frames: list[dict[str, Any]] = []

        self._obs_space = spaces.Box(
            low=-2.0,
            high=2.0,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )
        self._act_space = spaces.Box(
            low=np.array([-1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            shape=(ACTION_DIM,),
            dtype=np.float32,
        )

    @property
    def sim(self) -> SimCore:
        """Direct access to the underlying Rust SimCore instance."""
        return self._sim

    @property
    def num_players(self) -> int:
        return NUM_PLAYERS

    @property
    def powerups_enabled(self) -> bool:
        """Whether powerup books are enabled in the simulation."""
        return bool(self._sim.powerups_enabled)

    @powerups_enabled.setter
    def powerups_enabled(self, enabled: bool) -> None:
        self.set_powerups_enabled(enabled)

    def set_powerups_enabled(self, enabled: bool) -> None:
        """Enable or disable powerup book spawning (clears uncollected books when disabled)."""
        self._powerups_enabled = bool(enabled)
        self._sim.set_powerups_enabled(self._powerups_enabled)

    @property
    def merged_dash_slash(self) -> bool:
        """Whether dash automatically activates slash when holding a boomerang."""
        return bool(self._sim.merged_dash_slash)

    @merged_dash_slash.setter
    def merged_dash_slash(self, enabled: bool) -> None:
        self.set_merged_dash_slash(enabled)

    def set_merged_dash_slash(self, enabled: bool) -> None:
        """Toggle merged armed dash-slash control mode."""
        self._merged_dash_slash = bool(enabled)
        self._sim.set_merged_dash_slash(self._merged_dash_slash)

    def list_arenas(self) -> list[str]:
        return sorted(self._arenas_json.keys())

    def observation_space(self, agent: str) -> spaces.Box:
        return self._obs_space

    def action_space(self, agent: str) -> spaces.Box:
        return self._act_space

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        if options and "active_players" in options and options["active_players"] is not None:
            self.active_players = max(1, min(NUM_PLAYERS, int(options["active_players"])))

        if options and "powerups_enabled" in options and options["powerups_enabled"] is not None:
            self.set_powerups_enabled(bool(options["powerups_enabled"]))

        if options and "merged_dash_slash" in options and options["merged_dash_slash"] is not None:
            self.set_merged_dash_slash(bool(options["merged_dash_slash"]))

        if options and "arena_id" in options and options["arena_id"] is not None:
            new_aid = str(options["arena_id"])
            if new_aid not in self._arenas_json:
                raise ValueError(f"Unknown arena_id {new_aid!r}. Available: {sorted(self._arenas_json)}")
            if new_aid != self.arena_id:
                self.arena_id = new_aid
                carried = self.powerup_match_state()
                self._sim = SimCore(
                    self._constants_json,
                    self._arenas_json[self.arena_id],
                    self._seed,
                    self.active_players,
                    self._powerups_enabled,
                    self._merged_dash_slash,
                    obs_version=self.obs_version,
                )
                if carried["persist"]:  # the match goes on in the new arena
                    self.set_powerup_match(carried)

        # Powerup match state (sim_core/src/powerups.rs). Absent: keep the current mode. None: the
        # default, every reset is a typical mid-match round with clean players. "new": this reset
        # is round 1 of a fresh match. A dict from powerup_match_state(): the round after that state.
        if options and "powerup_match" in options:
            self.set_powerup_match(options["powerup_match"])

        if options and "record_replay" in options:
            self.record_replay = bool(options["record_replay"])

        if seed is None:
            self._seed = self._auto_seed_counter
            self._auto_seed_counter += 1
        else:
            self._seed = int(seed) & 0xFFFFFFFFFFFFFFFF

        # GameManager.CheckPlayersLeftStanding: the round ends 0.15 + 1.3 s after the LAST death,
        # once <= 1 is standing; deaths in that window still count (and can make it a draw).
        # Off by default (training); match drivers pass round_end_delay_s=1.45.
        delay = float((options or {}).get("round_end_delay_s") or 0.0)
        self._end_delay_ticks = int(round(delay * 60.0))
        self._sim.debug_set_continue_after_done(self._end_delay_ticks > 0)
        self._last_death_tick = 0
        obs_2d = self._sim.reset(self._seed, self.active_players)
        jitter = float((options or {}).get("spawn_jitter") or 0.0)
        if jitter > 0:
            obs_2d = self._jitter_spawns(jitter, obs_2d)
        self.agents = list(self.possible_agents[: self.active_players])
        # Catch-up shields (DeathMatchScore.shielded_seats)
        shielded = [int(i) for i in (options or {}).get("shield_seats") or ()]
        for i in shielded:
            self._sim.debug_grant_powerup(i, "shield")
        if shielded:
            obs_2d = self._sim.get_observations()
        # Seats that sit this round out (the real game's tiebreaker round only spawns the tied
        # leaders, GameManager.cs:1746-1751: everyone else starts Dead).
        absent = {int(i) for i in (options or {}).get("absent_seats") or ()}
        if absent:
            for i in absent:
                if 0 <= i < self.active_players:
                    self._sim.debug_set_player_fields(i, {"alive": False, "boomerangs_held": 0})
            self.agents = [a for a in self.agents if self._agent_to_idx[a] not in absent]
            # Tiebreaker spawns (GameManager.cs:1737-1756): no shuffle; the tied players take points
            # 0, 1, 2... in seat order, or offset + 2k (offset 0/1) when two are tied and the
            # level has more than 3 spawn points.
            arena = self._arenas_json[self.arena_id]
            spawns = (json.loads(arena) if isinstance(arena, str) else arena).get("player_spawns") or []
            tied = [i for i in range(self.active_players) if i not in absent]
            if len(tied) == 2 and len(spawns) > 3:
                off = int(np.random.default_rng(self._seed).integers(0, 2))
                pts = [off, off + 2]
            else:
                pts = list(range(len(tied)))
            carried = {k: move for f, move in self._floor_moves() for k in f.get("spawns", ())}
            for seat, k in zip(tied, pts):
                if k < len(spawns):
                    facing = float(self._sim.get_player_state(seat)["facing"])
                    x, y = float(spawns[k]["x"]), float(spawns[k]["y"])
                    x, y = carried[k](x, y) if k in carried else (x, y)
                    self._sim.debug_set_player_pose(seat, x, y, facing)
            obs_2d = self._sim.get_observations()

        if self.record_replay:
            self._replay_frames = [self._sim.get_snapshot()]
        else:
            self._replay_frames = []

        zero_stats = np.zeros((NUM_PLAYERS, TICK_STATS_DIM), dtype=np.int32)
        observations = {agent: obs_2d[self._agent_to_idx[agent]] for agent in self.agents}
        infos = {
            agent: {
                "alive": True,
                "tick": 0,
                "arena_id": self.arena_id,
                "winner_id": None,
                "tick_stats": zero_stats[self._agent_to_idx[agent]],
            }
            for agent in self.agents
        }
        return observations, infos

    def step(
        self,
        actions: dict[str, np.ndarray],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        if not self.agents:
            return {}, {}, {}, {}, {}

        self._act_buf.fill(0.0)
        for agent in self.agents:
            act = actions.get(agent)
            if act is not None:
                idx = self._agent_to_idx[agent]
                self._act_buf[idx] = np.asarray(act, dtype=np.float32).reshape(ACTION_DIM)

        obs_2d, rew_1d, alive_1d, done, truncated, winner_id = self._sim.step(self._act_buf)
        if self._end_delay_ticks > 0:
            tick_now = int(self._sim.tick)
            if any(not bool(alive_1d[self._agent_to_idx[a]]) for a in self.agents):
                self._last_death_tick = tick_now
            standing = [i for i in range(self.active_players) if bool(alive_1d[i])]
            truncated = bool(truncated) and len(standing) > 1
            done = truncated or (len(standing) <= 1 and tick_now - self._last_death_tick >= self._end_delay_ticks)
            winner_id = standing[0] if done and len(standing) == 1 else None
        tick_stats_2d = self._sim.get_tick_stats()

        if self.record_replay:
            self._replay_frames.append(self._sim.get_snapshot())

        tick = self._sim.tick
        observations: dict[str, np.ndarray] = {}
        rewards: dict[str, float] = {}
        terminations: dict[str, bool] = {}
        truncations: dict[str, bool] = {}
        infos: dict[str, dict[str, Any]] = {}
        next_agents: list[str] = []

        for agent in self.agents:
            idx = self._agent_to_idx[agent]
            is_alive = bool(alive_1d[idx])
            term = (not is_alive) or (done and not truncated)
            trunc = bool(truncated and not term)

            observations[agent] = obs_2d[idx]
            rewards[agent] = float(rew_1d[idx])
            terminations[agent] = term
            truncations[agent] = trunc
            infos[agent] = {
                "alive": is_alive,
                "tick": tick,
                "arena_id": self.arena_id,
                "winner_id": winner_id,
                "tick_stats": tick_stats_2d[idx],
            }
            if not (term or trunc):
                next_agents.append(agent)

        self.agents = next_agents
        return observations, rewards, terminations, truncations, infos

    def get_snapshot(self) -> dict[str, Any]:
        """Return the current tick's Replay JSON v1 frame snapshot."""
        return self._sim.get_snapshot()

    def get_arena_dict(self) -> dict[str, Any]:
        """Return a deep copy of the active arena JSON dictionary."""
        return copy.deepcopy(self._arenas_dict[self.arena_id])

    def _floor_moves(self) -> list[tuple[dict[str, Any], Any]]:
        """Each moving floor, and where a point that lay on it at rest is now (they move before GO already)."""
        out = []
        now = self._sim.get_snapshot().get("moving_floors") or []
        for f, m in zip(self._arenas_dict[self.arena_id].get("moving_floors") or [], now, strict=True):
            c, s = math.cos(m["angle"]), math.sin(m["angle"])

            def move(x: float, y: float, f: Any = f, m: Any = m, c: float = c, s: float = s) -> tuple[float, float]:
                dx, dy = x - f["x"], y - f["y"]
                return m["x"] + dx * c - dy * s, m["y"] + dx * s + dy * c

            out.append(({**f, "angle": m["angle"]}, move))
        return out

    def _arena_as_it_is(self) -> dict[str, Any]:
        """The arena with its moving floors, and all that rides on them, where they are now."""
        moves = self._floor_moves()
        if not moves:
            return self._arenas_dict[self.arena_id]
        arena = self.get_arena_dict()
        for f, move in moves:
            for key, ids in (("floor_shapes", f["floors"]), ("solid_walls", f.get("walls", ())), ("breakable_props", f.get("props", ()))):
                for i in ids:
                    sh = arena[key][i].get("shape", arena[key][i])
                    if "cx" in sh:
                        sh["cx"], sh["cy"] = move(sh["cx"], sh["cy"])
                    if "angle_rad" in sh:
                        sh["angle_rad"] += f["angle"]
                    for part in [sh.get("vertices") or [], *(sh.get("parts") or [])]:
                        for v in part:
                            v["x"], v["y"] = move(v["x"], v["y"])
        return arena

    def _jitter_spawns(self, radius: float, obs_2d: np.ndarray) -> np.ndarray:
        """Move each live player up to `radius` units from its spawn point (see bfu_sim.spawn_jitter).
        Seeded from the reset seed, so a seed still reproduces its round exactly."""
        from bfu_sim.spawn_jitter import jitter_spawns
        from training.map_info import build_map_info

        info = build_map_info(self._arena_as_it_is(), self._constants_dict)
        players = [p for p in self._sim.get_snapshot().get("players", []) if p.get("alive")]
        if not players:
            return obs_2d
        rng = np.random.default_rng((self._seed * 2654435761 + 97) & 0xFFFFFFFF)
        new = jitter_spawns([(float(p["x"]), float(p["y"])) for p in players], info, radius, rng)
        for p, (x, y) in zip(players, new, strict=True):
            self._sim.set_player_state(int(p["id"]), {"x": float(x), "y": float(y)})
        return np.asarray(self._sim.get_observations_version(self.obs_version))

    def get_observations_version(self, version: int) -> dict[str, np.ndarray]:
        """Current-tick observations of obs `version` (1 or 2) for every live agent, whatever `obs_version` is."""
        arr = np.asarray(self._sim.get_observations_version(int(version)), dtype=np.float32)
        return {a: arr[self._agent_to_idx[a]] for a in self.agents}

    _POWERUP_MATCH_KEYS = ("persist", "available", "frequency", "match_index",
                           "last_match_index_before_powerups_spawn", "collected_so_far",
                           "possible", "removed", "players")

    def powerup_match_state(self) -> dict[str, Any]:
        """What the game's powerup system carries from round to round: LevelManager.matchIndex,
        pickups so far, the cycling pool, and each player's powerups (they survive a round).
        Pass it back as reset(options={"powerup_match": state}) to play the next round of that match."""
        st = json.loads(self._sim.powerup_state_json())
        return {k: st[k] for k in self._POWERUP_MATCH_KEYS}

    def powerup_state(self) -> dict[str, Any]:
        """Match state plus this round's spawn bookkeeping ("round") for debugging and parity."""
        return json.loads(self._sim.powerup_state_json())

    def set_powerup_match(self, state: dict[str, Any] | str | None) -> None:
        """None: default mode. "new" (or "rematch"): the next reset starts a match. dict: continue it."""
        if state is None:
            self._sim.set_powerup_state_json("null")
        elif isinstance(state, str):
            if state not in ("new", "rematch"):
                raise ValueError(f"powerup_match must be None, 'new', 'rematch' or a dict, got {state!r}")
            self._sim.set_powerup_state_json(json.dumps({"new_match": True, "rematch": state == "rematch"}))
        else:
            self._sim.set_powerup_state_json(json.dumps({**state, "persist": True}))

    def get_map_info(self) -> dict[str, Any]:
        """Static raw map data for the current arena (see `training/map_info.py`)."""
        from training.map_info import build_map_info

        return build_map_info(self._arenas_dict[self.arena_id], self._constants_dict)

    def get_map_state(self, map_info: dict[str, Any] | None = None) -> dict[str, Any]:
        """Per-tick dynamic map state (broken props, moving walls, switches, zone)."""
        from training.map_info import map_state_from_sim_snapshot

        return map_state_from_sim_snapshot(self._sim.get_snapshot(), map_info or self.get_map_info())

    def get_constants_dict(self) -> dict[str, Any]:
        """Return a deep copy of the loaded game constants dictionary."""
        return copy.deepcopy(self._constants_dict)

    def get_replay_dict(self) -> dict[str, Any]:
        """Build a Replay JSON v1 dictionary from recorded frames."""
        frames = self._replay_frames if self._replay_frames else [self._sim.get_snapshot()]
        return build_replay_dict(
            seed=self._seed,
            arena_id=self.arena_id,
            arena=self.get_arena_dict(),
            frames=frames,
            winner_id=self._sim.winner_id,
            hz=int(self._constants_dict["meta"]["sim_hz"]),
        )

    def save_replay(self, path: str | Path) -> Path:
        """Write the recorded match replay to a Replay JSON v1 file."""
        return _save_replay(self.get_replay_dict(), path)

    def render(self) -> None:
        return None

    def close(self) -> None:
        return None
