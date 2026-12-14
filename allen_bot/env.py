"""allen-bot training env: VecSimCore -> flat multi-agent batch for PufferLib (private policy branch).

Layout: `num_envs` 6-player FFA matches. In every match seats [0, learner_seats) are controlled by the
learning policy; the remaining seats are opponents drawn per match from a mix (aimbot at a random
skill, Rust chaser, Rust spammer). Learner rows = num_envs * learner_seats.

Observation: the stock 179 floats (the tournament contract; see DESIGN_LOG "COMPETITION CONSTRAINT").
Action: MultiDiscrete [17, 2, 2, 2] = stick (16 directions + no-move), throw_hold, dash, slash (D14).
Reward: allen_bot.reward (sparse events + potential-based shaping, D17).
Dead learner seats: their rows get zero obs, zero reward and mask=False until the match resets.
"""

from __future__ import annotations

import numpy as np

from bfu_sim._sim_core import VecSimCore
from allen_bot.aimbot import AimBot
from allen_bot.eval_bots import load_world
from allen_bot.reward import RewardCfg, reward

N_DIRS = 16
DIR_TABLE = np.concatenate(
    [np.stack([np.cos(np.arange(N_DIRS) * 2 * np.pi / N_DIRS), np.sin(np.arange(N_DIRS) * 2 * np.pi / N_DIRS)], 1),
     np.zeros((1, 2))]).astype(np.float32)  # index 16 = no move
ACTION_NVEC = (N_DIRS + 1, 2, 2, 2)
OBS_DIM = 179

OPP_AIMBOT, OPP_CHASER, OPP_SPAMMER = 0, 2, 3


def decode_actions(a: np.ndarray) -> np.ndarray:
    """(M, 4) int -> (M, 5) float sim actions."""
    a = np.asarray(a, dtype=np.int64)
    out = np.zeros((a.shape[0], 5), dtype=np.float32)
    out[:, 0:2] = DIR_TABLE[a[:, 0]]
    out[:, 2:5] = a[:, 1:4]
    return out


class AllenVecEnv:
    def __init__(
        self,
        num_envs: int = 64,
        learner_seats: int = 3,
        opp_mix: tuple[float, float, float] = (0.6, 0.2, 0.2),  # aimbot, chaser, spammer
        aimbot_skill: tuple[float, float] = (0.3, 1.0),
        seed: int = 0,
        reward_cfg: RewardCfg | None = None,
    ) -> None:
        const, jsons, self.arena_wh = load_world()
        self.N, self.L = num_envs, learner_seats
        self.num_agents = num_envs * learner_seats
        self.vec = VecSimCore(const, jsons, num_envs, seed=seed, active_players=6, powerups_enabled=False)
        self.rng = np.random.default_rng(seed)
        self.opp_mix = np.asarray(opp_mix) / np.sum(opp_mix)
        self.skill_rng = aimbot_skill
        self.cfg = reward_cfg or RewardCfg()
        self.shaping_scale = 1.0
        self.opp_seats = list(range(learner_seats, 6))
        self.bot_types = np.zeros((num_envs, 6), dtype=np.int32)
        self.aimbots = [AimBot(skill=s, seed=seed + i) for i, s in enumerate(np.linspace(*aimbot_skill, 4))]
        self.aimbot_bucket = np.zeros((num_envs, 6), dtype=np.int64)  # which skill bucket drives the seat
        for e in range(num_envs):
            self._draw_opponents(e)
        self.obs = np.asarray(self.vec.get_observations()).copy()
        self.alive = np.ones((num_envs, learner_seats), dtype=bool)
        # episode stats for logging
        self.ep_ret = np.zeros((num_envs, learner_seats), dtype=np.float64)
        self.info_buf: list[dict] = []

    # ------------------------------------------------------------------
    def _draw_opponents(self, e: int) -> None:
        for s in self.opp_seats:
            kind = self.rng.choice(3, p=self.opp_mix)
            self.bot_types[e, s] = (OPP_AIMBOT, OPP_CHASER, OPP_SPAMMER)[kind]
            self.aimbot_bucket[e, s] = self.rng.integers(len(self.aimbots))

    def learner_obs(self) -> np.ndarray:
        o = self.obs[:, : self.L].reshape(-1, OBS_DIM).copy()
        o[~self.alive.reshape(-1)] = 0.0
        return o

    def reset(self, seed: int | None = None):
        return self.learner_obs()

    def step(self, learner_actions: np.ndarray):
        N, L = self.N, self.L
        wh = self.arena_wh[np.asarray(self.vec.get_arena_indices())]  # (N, 2)
        acts = np.zeros((N, 6, 5), dtype=np.float32)
        acts[:, :L] = decode_actions(learner_actions).reshape(N, L, 5)
        # python aimbot opponents, grouped by skill bucket
        is_aim = self.bot_types == OPP_AIMBOT
        is_aim[:, :L] = False
        for b, bot in enumerate(self.aimbots):
            m = is_aim & (self.aimbot_bucket == b)
            if m.any():
                e_idx, s_idx = np.nonzero(m)
                acts[e_idx, s_idx] = bot.act(self.obs[e_idx, s_idx], wh[e_idx])
        bt = self.bot_types.copy()
        bt[:, :L] = 0
        bt[is_aim] = 0
        out = self.vec.step(acts, bt)
        obs2, _r, alive2, done, trunc, winner, stats, final_obs = (np.asarray(x) for x in out)
        fin = done | trunc
        nxt = np.where(fin[:, None, None], final_obs, obs2)[:, :L]
        alive_next = alive2[:, :L] & ~fin[:, None]
        won = winner[:, None] == np.arange(L)[None]
        r = reward(
            self.obs[:, :L].reshape(-1, OBS_DIM), nxt.reshape(-1, OBS_DIM),
            np.repeat(wh, L, axis=0), stats[:, :L].reshape(-1, stats.shape[-1]),
            won.reshape(-1), self.alive.reshape(-1), alive_next.reshape(-1), self.cfg, self.shaping_scale,
        ).reshape(N, L)
        r = np.where(self.alive, r, 0.0)  # already-dead rows learn nothing
        died = self.alive & ~alive2[:, :L] & ~fin[:, None]
        terminal = died | (fin[:, None] & self.alive)
        truncated = np.repeat(trunc[:, None], L, axis=1) & self.alive & ~died
        mask = self.alive.copy()  # row carried a real decision this step

        self.ep_ret += r
        for e in np.nonzero(fin)[0]:
            self.info_buf.append({
                "win": float(winner[e] in range(L)),  # any learner seat won
                "learner_return": float(self.ep_ret[e].mean()),
                "kills": float(stats[e, :L, 0].sum()),
            })
            self.ep_ret[e] = 0.0
            self._draw_opponents(e)
        self.alive = np.where(fin[:, None], True, alive2[:, :L])
        self.obs = obs2.copy()
        return self.learner_obs(), r.reshape(-1).astype(np.float32), terminal.reshape(-1), \
            truncated.reshape(-1), mask.reshape(-1)

    def pop_infos(self) -> list[dict]:
        out, self.info_buf = self.info_buf, []
        return out
