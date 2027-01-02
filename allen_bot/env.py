"""allen-bot training env: VecSimCore -> flat multi-agent batch (private policy branch).

Layout: `num_envs` 6-player FFA matches. In every match seats [0, learner_seats) are controlled by the
learning policy; the remaining seats are opponents drawn per match from a mix (aimbot at a random
skill, Rust chaser, Rust spammer). Learner rows = num_envs * learner_seats.

Observation: obs v2 (269 floats, human-visible info only) by default; obs v1 (179) still supported via
`obs_version=1` for evaluating legacy v1 checkpoints/submissions.
Action: MultiDiscrete [17, 2, 2, 2] = stick (16 directions + no-move), throw_hold, dash, slash (D14).
Reward: allen_bot.reward (sparse events + potential-based shaping, D17).
Dead learner seats: their rows get zero obs, zero reward and mask=False until the match resets.
"""

from __future__ import annotations

import json

import os

import numpy as np

from allen_bot import fastfeat, portals
from allen_bot.dashright import DashRight

from bfu_sim._sim_core import VecSimCore
from training.map_info import build_map_info
from allen_bot.events import ONCE, RATES, Events
from allen_bot.situations import LAST, OWN, Situations, game_log, valid
from allen_bot.aimbot import AimBot, DT
from allen_bot.eval_bots import load_world
from allen_bot.aimbot import N_DISC, V2_DISC_OFF, V2_DISC_W, V2_ENEMY_OFF
from allen_bot.beyond import look, mouths
from allen_bot.menu import decode as decode_menu, holding
from allen_bot.maptruth import RAYS, MapTruth, floor_infos, put_edge
from allen_bot.pushes import free_border, put_push
from allen_bot.edges import put_edges
from allen_bot.mapindex import index_of, index_rows
from allen_bot.mapchange import put_change
from allen_bot.navigator import Navigator
from allen_bot.bodyroute import put_route
from allen_bot.discway import put_way
from allen_bot.features import LABEL_DIM, LABEL_START, FeatureExtractor, oob_side_277, put_seat, put_shield
from allen_bot.physics import ArenaWalls
from allen_bot.privileged import PRIV_TOTAL_DIM, PrivilegedTracker, build_arena_meta
from allen_bot.reward import RewardCfg, potential, sparse
from allen_bot.spawns import TOURNAMENT_COMBAT_DELAY_S, TOURNAMENT_ROUND_END_DELAY_S, TOURNAMENT_SPAWN_JITTER, spawn_alts

N_DIRS = 16
DIR_TABLE = np.concatenate(
    [np.stack([np.cos(np.arange(N_DIRS) * 2 * np.pi / N_DIRS), np.sin(np.arange(N_DIRS) * 2 * np.pi / N_DIRS)], 1),
     np.zeros((1, 2))]).astype(np.float32)  # index 16 = no move
ACTION_NVEC = (N_DIRS + 1, 2, 2, 2)
OBS_DIM_V1 = 179
OBS_DIM_V2 = 269
OBS_DIM = OBS_DIM_V2

OPP_AIMBOT, OPP_CHASER, OPP_SPAMMER = 0, 2, 3
DASH_CD_S = 0.55
SLASH_CD_S = 0.66
# D156: pay per kill by disc / by slash, per parry, throw, dash, slash, and per second closer than BIAS_NEAR / further than BIAS_FAR;
# combo (D157): per kill by disc of an enemy that was stunned when it hit;
# back_kill (D157): per kill by our own disc on its way back to us; stun (D208): each time the enemy gets stunned, by whatever
FALL = "fall_kill"  # D262: per kill by water, a cliff or the border of the map; not by the zone (he would wait for it) nor by a gate
CLOSE = ("back_close", "out_close")  # D250: killed by our disc on its way back / on its way out, from up close: all of it within 3.5, nothing from 6 on
WALLS = ("wall_slash", "wall_far", "wall_close", "wall_bank")  # D263: a kill after a second (of the last two) behind a wall with an opening close by: by slash, by our disc on its way out from afar (all of it from 6 on, nothing within 4), the same from up close (CLOSE), by our disc on its way out after a bounce (half of it for that, half for the wall)
# one box of the playstyle grid each: a kill with this weapon, from this far, in the open or from behind a useful wall
BOXES = tuple(f"box_{w}_{r}_{p}" for w in ("slash", "direct", "bounce", "recall", "map", "return", "squish") for r in ("far", "close") for p in ("open", "wall"))
# box_squish_*: the walls of a switch he hit squished the enemy (row 227). box_map_* paid for these too until 2027-01-02, and no bot learned it from that: 0 to 20% of the map killers' kills on Maze
# box_return_*: the other kills with the boomerang on its way back, those it makes by itself (row 217)
# box_recall_* and the recall of "vary" pay only for a recall made with the button (D297). Every disc flies back by itself, and the bots that were paid for "recall" before (RFFO) pressed for 1/30 s at a time, which moves nothing.
PULLS, PULLED = 1.0 - 0.8 ** 0.25, 30  # Disc.CalculateRetrieve: how far the button is charged (0 to 1.4 in 4 s each 1) before it pulls at all, .22 s; and a disc counts as recalled for this many ticks after it was last pulled
CHAIN, THROWN = 90, 180  # ticks: stuns this close together are one chain; a map kill this soon after one began with it
# vary=c (D284, for the MAIN bot, Allen: "teach our bot different play styles ... get rewards from them but still keep a good win rate"): a kill pays the more the rarer its kind has been among his last kills,
# and a common one less, so that all kills together bring exactly what they brought before: only killing in more ways brings more, and there is nothing to farm. The same pay for every kind would be no reason to change anything
VARY, VARY_MOST, VARY_KEEP = ("slash", "direct", "bounce", "recall", "map"), 3.0, 0.998  # the kinds; a kind counts at most as if it were 1 kill of 15; how much of the count is left after a kill (about the last 500, in each worker)
PLACED = (*CLOSE, *WALLS, *BOXES, "vary")  # these need to know how far apart the two were a tick ago
BIASES = ("disc_kill", "slash_kill", "parry", "throw", "dash", "slash", "near", "far", "combo", "back_kill", *PLACED, FALL, "stun", *RATES, *ONCE, "look", "cap", "fade", "pace_many", "pace_few", "pace_now", "vary")  # cap: the most any one of them brings (or costs) in a round; fade=1: they shrink with shaping_scale
BIAS_NEAR, BIAS_FAR = 4.5, 8.0
PACE = dict(pace_many=(0.0, 30.0), pace_few=(40.0, 15.0))  # D268: dashes a minute of this round, nothing at the first and all of it at the second: a BOXES kill pays by it. Pay for each dash made bots that dash 100 times a round and kill nobody
# pace_now=c (D281): c x that share is a potential. A dash pays (or costs) at once what it changes, and all of it is taken back as the round ends: dashing for its own sake brings nothing. c: about what a box kill brings times how often it comes
PACE_SLOTS = [26, 27]  # where the critic reads that share and the dashes so far: PRIV_SELF's counts of living chasers and spammers, always 0 in a duel with nets
MOVES_THAT_COST = OWN  # a price on what a bot does itself has no cap: it can always do without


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
        frame_skip: int = 2,
        snapshot_pool=None,
        snapshot_prob: float = 0.0,
        obs_version: int = 2,
        use_features: bool | None = None,
        active_players: int = 6,
        track_nav: bool = False,
        sd_curriculum: tuple[float, float, float] | None = None,
        oob_feats: bool = False,
        grid_feats: bool = False,
        path_feats: bool = False,
        zone_shaping: float = 0.0,
        bias_dir: bool | None = None,
        dash_cost: float = 0.0,
        slash_bonus: float = 0.0,
        vuln_death: float = 0.0,
        bait_whiff: float = 0.0,
        force_script: str | None = None,
        bait_punish: float = 0.0,
        arena_jsons: list[str] | None = None,
        combat_delay_s: float = TOURNAMENT_COMBAT_DELAY_S,
        spawn_jitter: float = TOURNAMENT_SPAWN_JITTER,
        no_slash: bool = False,
        seat_swap: float = 0.5,
        seat_flip: float = 0.0,  # D146: share of the envs whose learner is the game's second player (allen_bot/seatflip.py)
        round_end_delay_s: float = TOURNAMENT_ROUND_END_DELAY_S,
        round_end_early: bool = False,
        mid_starts: float = 0.0,
        mid_mix: tuple[float, float, float] = (0.5, 0.2, 0.3),
        mid_lag: tuple[float, float] = (0.3, 2.0),
        mid_temp: float = 1.0,
        mid_press: float = 0.0,
        mid_temp_lag: float = 1.25,
        reverse: float = 0.0,
        wild_when: str = "",  # D216: these rounds begin in this situation (wildstart.STARTS)
        wild_starts: float = 0.0,  # D208: share of the rounds that begin with random play of both (wildstart.py)
        memory: int = 0,
        recall_feats: bool = False,
        throw_toggle: bool = False,
        menu: bool = False,
        opp_label: bool = False,
        opp_style: str = "",  # D255: file of playstyles, one row of draws per pool member, in the order of the pool (stylein.py)
        style_unknown: float = 0.15,  # D255: share of the rounds in which nothing is told
        true_inputs: bool = False,
        ready_inputs: bool = False,  # D150: does a slash / a throw pressed now go off at once (with true_inputs)
        kill_input: bool = False,  # D151: how long he has to react to a slash now (with ready_inputs)
        bias: dict | None = None,  # D156: extra pay that gives a PRACTICE opponent its own style (BIASES); never for our own net
        goals: bool = False,  # D177: the net chooses where to walk (goals.py)
        dash_ahead: bool = False,  # D175: where each of the 8 dashes of the menu would end, and who has water behind him (with true_inputs and menu)
        dash_right: bool = False,  # D275: scripted enemies and old button nets turn before they dash (dashright.py)
        fight_inputs: bool = False,  # D153: stun clocks, can he slash, clear line, how long I have to react (with true_inputs)
        body_route: bool = False,  # D272: the arrow to the enemy and the navigator only lead where his body fits (bodyroute.py, routes.py)
        portal_foe: bool = False,  # D318: enemies and discs seen through a portal are where one sees them (beyond.py)
        disc_way: bool = False,  # D270: the direction to my own disc is the way to walk there (discway.py)
        map_input: bool = False,  # D308: which map this is (mapindex.py)
        change_input: bool = False,  # row 228: a switch was hit, the walls are moving (mapchange.py)
        nav_input: bool = False,  # D286: which way the navigator leads, to the place the auto router names (navigator.py)
        edge_input: bool = False,  # D264: where each dash lands and how near a drop it comes (edges.py)
        push_input: bool = False,  # D262: who is thrown into water or over the border if we clash (pushes.py)
        shield_input: bool = False,  # D240: who has a shield (features.put_shield)
        shield_prob: float = 0.0,  # D240: share of the rounds in which one of the players starts with a shield, as real matches give it to whoever is 4+ points behind
        map_truth: bool = False,  # D243: where the map really ends: rays, edge of the zone, hazards in the map picture (maptruth.py), and the dash and slash clocks as the game runs them (clocks.py); with true_inputs
        true_critic: bool = False,  # D243, training only: the critic gets the game's own clocks and the right rays, the reward term for water too (privileged.PrivilegedTracker.see)
        dash_clock: bool = False,  # D239: the dash clocks as the game runs them, after a slash out of a dash too (with true_inputs)
        seat_input: bool = False,  # D237: do I move before the enemy or after him (features.put_seat)
    ) -> None:
        from allen_bot.keep import install
        install()  # Speed 34: what never changes about a map is worked out once per machine
        self.active_players = int(active_players)
        self.opp_label = bool(opp_label)  # D97 experiment: tell the net which pool member it plays
        if self.opp_label and self.active_players != 2:
            raise ValueError("opp_label is for duels: it uses an enemy slot that is empty there")
        self.style_bank = None
        if opp_style:
            if self.active_players != 2 or opp_label:
                raise ValueError("opp_style is for duels, without opp_label: they use the same empty enemy slot")
            from allen_bot.stylein import STYLE_W, Bank
            self.style_bank, self.style_unknown, self.style_rng = Bank(opp_style), float(style_unknown), np.random.default_rng([seed, 255])
            self.style_now = np.zeros((num_envs, STYLE_W), np.float32)
        const, jsons, self.arena_wh = load_world()
        if arena_jsons is not None:  # D51: e.g. solo scenario arenas
            jsons = list(arena_jsons)
            bb = [json.loads(j)["bounds"] for j in jsons]
            self.arena_wh = np.asarray([(b["max_x"] - b["min_x"], b["max_y"] - b["min_y"]) for b in bb], dtype=np.float32)
        if any("scenario" in json.loads(j) for j in jsons):  # D86: fail instead of training on the wrong thing
            raise NotImplementedError("scenario / zone-drill arenas need the sim's `scenario` block (early sudden death, target, "
                                      "round end), which main's sim does not have: port it to sim_core first")
        self.const_dict = json.loads(const)
        # D83: rounds start like the tournament harness (disc handed over after the delay, offset spawns)
        self.combat_delay_s = float(combat_delay_s)
        self.spawn_jitter = float(spawn_jitter)
        self.const_dict.setdefault("competition_rules", {})["combat_delay_at_start_s"] = self.combat_delay_s
        const = json.dumps(self.const_dict)
        self.no_slash = bool(no_slash) or os.environ.get("ALLEN_NO_SLASH") == "1"  # throw-only specialist
        self.arena_infos = [build_map_info(json.loads(j), self.const_dict) for j in jsons]
        self.arena_names = [json.loads(j).get("id", "") for j in jsons]; self.setup = np.full(num_envs, "", dtype="<U10"); self.seed216 = seed; self.wild = None  # D216: how the enemy of this round wants it to begin
        self.arena_walls = [ArenaWalls.from_map_info(mi) for mi in self.arena_infos]
        self.free_border = free_border(self.arena_infos)
        self.arena_centers = np.asarray([mi["center"] for mi in self.arena_infos], dtype=np.float32)
        self.arena_meta = build_arena_meta(self.arena_infos, self.arena_wh)
        self.obs_version = int(obs_version)
        self.raw_obs_dim = OBS_DIM_V2 if self.obs_version == 2 else OBS_DIM_V1
        self.use_features = (self.obs_version == 2) if use_features is None else bool(use_features)
        if self.use_features and self.obs_version != 2:
            raise ValueError("use_features=True requires obs_version=2")
        self.bias = {k: float(v) for k, v in (bias or {}).items()}
        self._was_stunned = np.zeros((num_envs, 6), bool)  # one tick ago, for bias "combo"
        self._stun0 = np.zeros((num_envs, self.active_players - learner_seats), bool)
        self._was_back = np.zeros((num_envs, learner_seats), bool)  # our disc was flying back one tick ago, for "back_kill"
        self._pull_ago = np.full((num_envs, learner_seats), 99, np.int16)  # ticks since our recall button last pulled our disc
        self._off = np.zeros((num_envs, 6), bool)  # who was falling or outside the border one tick ago, for FALL
        self._apart = np.full((num_envs, learner_seats), 99.0, np.float32)  # how far away the nearest enemy was one tick ago, for CLOSE
        self.grid = bool(self.bias.pop("grid", 0))  # D211: every key is a term of situations.py
        if self.grid and not hasattr(VecSimCore, "get_tick_extra"):
            raise RuntimeError("--bias grid=1 needs the simulator of this branch (get_tick_extra, D214): build it")
        if self.grid and not all(k in ("cap", "fade") or valid(k) for k in self.bias):
            raise ValueError(f"unknown terms {[k for k in self.bias if k not in ('cap', 'fade') and not valid(k)]}")
        if not self.grid and set(self.bias) - set(BIASES):
            raise ValueError(f"unknown bias {sorted(set(self.bias) - set(BIASES))}; there are {', '.join(BIASES)}")
        self.N, self.L = num_envs, learner_seats
        self.dash_right = DashRight(num_envs, 6) if dash_right else None
        self._paid: dict[str, np.ndarray] = {}  # per kind of bias: what it brought in this round
        self.look = None
        if "look" in self.bias:  # pay learned from clips (clipreward.py)
            from allen_bot.clipreward import ClipReward
            self.look = ClipReward(os.environ["ALLEN_CLIP_REWARD"], num_envs)
        self._clash = np.full((num_envs, 3), 1e6, np.float32)  # ticks since he was last stunned, and as that chain of stuns began: how far apart we were, the share of the wall
        self._pace = np.zeros((num_envs, 2), np.float32)  # dashes and ticks of this round, for PACE
        if set(self.bias) & set(PACE) and not set(self.bias) & set(BOXES):
            raise ValueError("pace_many and pace_few weigh the pay of a box kill: name a box")
        if "pace_now" in self.bias and not set(self.bias) & set(PACE):
            raise ValueError("pace_now pays pace_many or pace_few at once: name one of them")
        self.sand = None
        self._ways = np.full(len(VARY), 20.0)  # his last kills by kind, for "vary"
        if not 0 <= self.bias.get("vary", 0.0) <= 0.4 or "vary" in self.bias and "cap" in self.bias:
            raise ValueError("vary: 0 to .4, or a common kill could pay less than the .5 by which --foresee knows a kill; and no cap, it is also a price")
        if set(self.bias) & {*WALLS, *BOXES, "vary"}:  # D263
            if learner_seats != 1 or self.active_players != 2:
                raise ValueError("the wall pays are for duels")
            from allen_bot.walltab import Sandwich
            self.sand, self._odd = Sandwich(num_envs, self.arena_infos, self.arena_wh, self.arena_walls), False
        self.events = None
        if self.grid or set(self.bias) & {*RATES, *ONCE}:
            if learner_seats != 1 or self.active_players != 2:
                raise ValueError("these biases are for duels: " + ", ".join(sorted(set(self.bias) & {*RATES, *ONCE})))
            self.events = (Situations(num_envs, self.arena_wh, self.arena_centers, self.arena_walls, levers=[[(s["x"], s["y"]) for s in a.get("switches", [])] for a in self.arena_infos]) if self.grid
                           else Events(num_envs, self.arena_wh, self.arena_centers, self.arena_walls))
            if self.grid:
                self.events.t0 = self.combat_delay_s
        self.num_agents = num_envs * learner_seats
        self.fe = FeatureExtractor(num_agents=self.num_agents, frame_skip=frame_skip, oob=oob_feats, fix=true_inputs, ready=ready_inputs, kill=kill_input, fight=(2 if seat_input else 1) if fight_inputs else 0) if self.use_features else None
        self.seat_input, self.dash_clock = bool(seat_input), bool(dash_clock)
        self.shield_input, self.shield_prob = bool(shield_input), float(shield_prob)
        if self.shield_input and (not true_inputs or ready_inputs):
            raise ValueError("shield_input needs true_inputs and sits in the place of a ready input")
        self.map_truth, self.true_critic = bool(map_truth), bool(true_critic)
        if self.map_truth and not (true_inputs and oob_feats and grid_feats and obs_version == 2):
            raise ValueError("map_truth goes with true_inputs, the zone and map inputs and obs v2")
        if self.true_critic and not (hasattr(VecSimCore, "get_sd_start") and obs_version == 2):
            raise RuntimeError("true_critic needs obs v2 and the simulator of this branch (get_sd_start, D243): build it")
        self.push_input, self.edge_input, self.disc_way = bool(push_input), bool(edge_input), bool(disc_way)
        self.body_route = bool(body_route)
        self.mouths, self._look = mouths(self.arena_infos) if portal_foe else None, None
        if portal_foe and (not (self.map_truth and menu) or goals or dash_ahead):
            raise ValueError("portal_foe needs map_truth and the menu, and does not go with goals or dash_ahead")
        if self.disc_way and not (true_inputs and path_feats):
            raise ValueError("disc_way needs true_inputs and path_feats (the routes)")
        if self.edge_input and (not (true_inputs and menu and oob_feats) or self.active_players > 4):
            raise ValueError("edge_input needs true_inputs, the menu and the zone inputs, and sits in an enemy slot that is empty up to 4 players")
        if self.push_input and (not (true_inputs and menu and oob_feats) or ready_inputs):
            raise ValueError("push_input needs true_inputs, the menu and the zone inputs, and sits in the place of a ready input")
        if self.dash_clock and not true_inputs:
            raise ValueError("dash_clock goes with true_inputs")
        if self.seat_input and (not true_inputs or fight_inputs and kill_input):
            raise ValueError("seat_input needs true_inputs; with it a fight input moves to the place of the kill input")
        if true_inputs and (not self.use_features or memory or reverse > 0):
            raise ValueError("true_inputs needs the feature inputs, and does not go with memory or reverse starts")
        self.live = None
        if true_inputs and self.fe is not None:
            from allen_bot.livemap import LiveMap
            from allen_bot.fastpath import attach
            self.live = attach(LiveMap(self.arena_infos, self.num_agents))
        self.obs_dim = self.fe.total_dim if self.fe is not None else self.raw_obs_dim
        self.mapgrid = None
        if grid_feats:  # D51: egocentric near/far grids appended after the OOB tail
            if self.fe is None or not oob_feats:
                raise ValueError("grid_feats requires use_features and oob_feats")
            from allen_bot.mapgrid import GRID_DIM, MapGrid
            self.mapgrid = MapGrid([*self.arena_infos, *floor_infos(self.arena_infos)])  # D243: map a + n = map a with the hazards of map_truth
            self.obs_dim += GRID_DIM
        self.zonenav = None
        self.path_feats = False
        self.zone_shaping = float(zone_shaping)
        self.bias_dir = (os.environ.get("ALLEN_BIAS_DIR", "1") == "1") if bias_dir is None else bool(bias_dir)  # D61: path vector = route to zone in SD, else to nearest enemy
        if self.body_route and not (true_inputs and path_feats and self.bias_dir):
            raise ValueError("body_route needs true_inputs, path_feats and bias_dir (the arrow)")
        fk, _, fp = (force_script or "").partition(":")  # D75 e.g. "juker:0.3": that share of 1v1 games vs that scripted bot
        self.force_kind, self.force_p = (fk or None), float(fp or 0.0)
        self.bait_whiff = float(bait_whiff)  # D70 bait exploiter: enemy slash ends near us and we're unhurt
        self.bait_punish = float(bait_punish)  # D70: extra per kill of an enemy whose slash/dash was on cooldown
        self.ep_baits = np.zeros((num_envs, learner_seats), dtype=np.int64)
        self.ep_punish = np.zeros((num_envs, learner_seats), dtype=np.int64)
        self.vuln_death = float(vuln_death)  # D67: extra cost for dying while our own slash/dash is on cooldown
        self.slash_bonus = float(slash_bonus)  # D61: paid when a hinted slash breaks a crate / hits a switch
        self.dash_cost = float(dash_cost)  # D61: tiny cost per decision with dash pressed
        if path_feats or zone_shaping:  # D58: walking route to the live zone
            if self.mapgrid is None:
                raise ValueError("path_feats / zone_shaping require grid_feats")
            from allen_bot.zonenav import PATH_DIM, ZoneNav, true_routes
            from allen_bot import fastfeat
            self.zonenav = (fastfeat.FastZoneNav if fastfeat.available() else ZoneNav)([*self.arena_infos, *true_routes(self.arena_infos)])  # D243: map a + n as for the grid
            self.path_feats = bool(path_feats)
            if path_feats:
                self.obs_dim += PATH_DIM
        self.memory = None
        if memory:  # D91: K past frames, after everything else
            if not path_feats or mid_starts > 0 or reverse > 0:
                raise ValueError("memory needs path_feats, and doesn't know the past of a round that starts midway (mid_starts)")
            from allen_bot.memory import MEM_W, FrameMemory
            self.memory = FrameMemory(self.num_agents, memory)
            self.obs_dim += memory * MEM_W
        self.throw_toggle = bool(throw_toggle)
        self.menu = bool(menu)  # D140: actions are whole moves relative to the enemy (menu.py)
        self.dash_cancel = True  # D170: a dash while charging calls the charge off and keeps the disc. False: only to measure what that is worth
        if self.menu and (throw_toggle or not recall_feats):
            raise ValueError("menu needs recall_feats and does not go with throw_toggle")
        self.throw_held = np.zeros(self.num_agents, bool)  # D119: is the learner holding the throw button
        self.rec = None
        if recall_feats:  # D119: that button, and who is recalling which disc
            if not path_feats or memory:
                raise ValueError("recall_feats needs path_feats and does not go with memory")
            from allen_bot.recall import REC_W, RecallTracker
            self.rec = RecallTracker(self.num_agents, frame_skip / 60.0)
            self.obs_dim += REC_W
        elif throw_toggle:
            raise ValueError("throw_toggle needs recall_feats")
        from allen_bot import fastinputs
        fastinputs.attach(self.fe, self.rec if true_inputs else None, self.live, self.arena_walls)  # the inputs in Rust (ALLEN_FAST_INPUTS=0 -> numpy reference)
        if self.rec is not None and not true_inputs:
            fastinputs.attach_recall(self.rec)
        self.dash_ahead = bool(dash_ahead)
        if self.dash_ahead:
            if not (self.menu and true_inputs):
                raise ValueError("dash_ahead needs menu and true_inputs")
            from allen_bot.recall import DASH_W
            self.obs_dim += DASH_W
        self.goals = None
        self.walk_pay = np.zeros(self.num_agents, np.float32)  # D177: did he come closer to the place he chose in this decision
        from allen_bot import goals as places
        places.FROM_DISK = os.environ.get("ALLEN_KEPT") != "0"  # for his own places, the navigator, and the pool's
        if goals:
            if not self.menu or mid_starts > 0 or reverse > 0:
                raise ValueError("goals needs menu and does not go with mid_starts")
            from allen_bot.recall import GOAL_W
            self.goals = places.Goals(self.arena_infos, self.num_agents, body=bool(body_route))
            self.obs_dim += GOAL_W
        self.index_rows = index_rows(self.arena_infos)  # the pool's nets may ask, too
        self.map_input = bool(map_input)
        if map_input and (not (true_inputs and menu) or self.active_players > 4):
            raise ValueError("map_input needs true_inputs and the menu, and sits in an enemy slot that is empty up to 4 players")
        self.change_input = bool(change_input)
        if change_input and (not (true_inputs and menu) or self.active_players > 4):
            raise ValueError("change_input needs true_inputs and the menu, and sits in an enemy slot that is empty up to 4 players")
        self.navigator, self.pick_later = None, False  # pick_later: the graphics card picks the places (cardplay.py, Speed 37)
        self.ask_foes = None  # called in step() as soon as all that the opponents see is there, before our own inputs are made (cardplay.py, Speed 41)
        if nav_input:
            if not (true_inputs and menu and oob_feats and path_feats and grid_feats) or self.goals is not None or self.active_players > 4 or mid_starts > 0 or reverse > 0:
                raise ValueError("nav_input needs true_inputs, the menu and the zone, map and route inputs, sits in an enemy slot that is empty up to 4 players, and does not go with goals or mid_starts")
            self.navigator = Navigator(self.arena_infos, self.num_agents)
        self.fast = None  # D85: Rust grid + route inputs (ALLEN_FAST_FEATS=0 -> numpy reference)
        if self.mapgrid is not None:
            from allen_bot import fastfeat
            if fastfeat.available():
                self.fast = fastfeat.make(self.mapgrid, self.zonenav)
        self._zone_d = np.zeros((num_envs, learner_seats), np.float32)
        self._zone_act = np.zeros((num_envs, learner_seats), bool)
        self.truth = self._rays = None  # D243: the rays (N, active players, 32) as they should be, worked out when somebody asks (seen_rays)
        self._rays_new = False  # they are those of this moment already
        self.priv_dim = PRIV_TOTAL_DIM
        self.priv = PrivilegedTracker(num_envs=num_envs, learner_seats=learner_seats, arena_meta=self.arena_meta)
        self.vec = VecSimCore(
            const,
            jsons,
            num_envs,
            seed=seed,
            active_players=self.active_players,
            powerups_enabled=False,
            obs_version=self.obs_version,
        )
        _re = False
        if sd_curriculum is not None and sd_curriculum[0] > 0:  # D47: early sudden death in some episodes
            self.vec.set_sd_curriculum(*map(float, sd_curriculum))
            _re = True
        if self.spawn_jitter > 0 and arena_jsons is None:  # D83 (scenario/drill arenas keep their exact spawns)
            self.vec.set_spawn_alts(spawn_alts(jsons, self.const_dict, self.spawn_jitter))
            _re = True
        self.round_end_delay_s = float(round_end_delay_s)  # D86: the round goes on 1.45 s after the last death
        if self.round_end_delay_s > 0 and self.active_players >= 2:
            self.vec.set_round_end_delay(int(round(self.round_end_delay_s * 60)), bool(round_end_early))
        self.seat_swap = float(seat_swap)
        if self.seat_swap > 0 and self.active_players == 2:  # D83: the learner (seat 0) starts from either side
            self.vec.set_spawn_swap(self.seat_swap)
            _re = True
        if self.shield_prob > 0:  # D240
            if reverse > 0:
                raise ValueError("shield_prob does not go with reverse starts")
            self.vec.set_shield_prob(self.shield_prob)
            _re = True
        if _re:
            self.vec.reset_all(active_players=self.active_players, powerups_enabled=False)  # resample 1st episodes
        self.seat_flip = np.zeros(num_envs, bool)
        if seat_flip > 0:
            if self.active_players != 2 or learner_seats != 1 or self.obs_version != 2 or reverse > 0:
                raise ValueError("seat_flip is for duels with one learner on obs v2, without reverse starts")
            self.seat_flip[np.random.default_rng([seed, 146]).permutation(num_envs)[:int(round(seat_flip * num_envs))]] = True
            from allen_bot.seatflip import SeatFlip
            self.vec = SeatFlip(self.vec, self.seat_flip)
        self.rng = np.random.default_rng(seed)
        self.opp_mix = np.asarray(opp_mix) / np.sum(opp_mix)
        self.skill_rng = aimbot_skill
        self.cfg = reward_cfg or RewardCfg(gamma=0.998)
        self.frame_skip = int(frame_skip)
        self.shaping_scale = 1.0
        self.opp_seats = list(range(learner_seats, self.active_players))
        self.bot_types = np.zeros((num_envs, 6), dtype=np.int32)
        self.fast_tick = None
        self.aimbots = [AimBot(skill=s, seed=seed + i) for i, s in enumerate(np.linspace(*aimbot_skill, 4))]
        self.n_skills = len(self.aimbots)
        self.aimbots.append(AimBot(skill=1.0, seed=seed + 4, recall=True))  # D121: only as pool member aimbot:1.0:recall
        self._aim_rec = np.zeros((num_envs, 6), dtype=bool)  # it was recalling last tick
        self.aimbot_skills = np.asarray([b.skill for b in self.aimbots], dtype=np.float32)
        self.aimbot_bucket = np.zeros((num_envs, 6), dtype=np.int64)  # which skill bucket drives the seat
        self.pool = snapshot_pool
        self.snapshot_prob = float(snapshot_prob)
        self.is_snap = np.zeros((num_envs, 6), dtype=bool)  # seat driven by a frozen past policy
        self.snap_idx = np.zeros((num_envs, 6), dtype=np.int64)
        self.script_idx = np.full((num_envs, 6), -1, dtype=np.int64)  # D68: pool index of a scripted member
        self.mick = None  # D69: MickDriver, created when the pool first samples `mickbot`
        self.snap_act = np.zeros((num_envs, 6, 5), dtype=np.float32)
        for e in range(num_envs):
            self._draw_opponents(e)
        _raw0 = np.asarray(self.vec.get_observations())
        self.oob_side = oob_side_277(_raw0)  # D48: (N, 6, 11) fields the 269 adapter drops
        self._oob_side_next = self.oob_side
        self.raw277 = _raw0 if self.mapgrid is not None else None  # D51: grids need the live rect
        self._raw277_next = self.raw277
        self.obs = self._adapt(_raw0)
        self.alive = np.ones((num_envs, learner_seats), dtype=bool)
        self.seat_alive = np.zeros((num_envs, 6), dtype=bool)  # D86: dead opponents stop acting, as in the harness
        self.seat_alive[:, : self.active_players] = True
        # In obs v2, cooldowns are hidden; track visible dashing/slashing rising edges for AimBot opponents.
        self._opp_dash_cd = np.zeros((num_envs, 6), dtype=np.float32)
        self._opp_slash_cd = np.zeros((num_envs, 6), dtype=np.float32)
        self._opp_prev_dash = np.zeros((num_envs, 6), dtype=bool)
        self._opp_prev_slash = np.zeros((num_envs, 6), dtype=bool)
        # episode stats for logging
        self.ep_ret = np.zeros((num_envs, learner_seats), dtype=np.float64)
        self.ep_kills = np.zeros((num_envs, learner_seats), dtype=np.int64)
        self.ep_throws = np.zeros((num_envs, learner_seats), dtype=np.int64)
        self.ep_parries = np.zeros((num_envs, learner_seats), dtype=np.int64)
        self.ep_deaths = np.zeros((num_envs, learner_seats), dtype=np.int64)
        self.ep_unarmed_deaths = np.zeros((num_envs, learner_seats), dtype=np.int64)
        self.ep_zone_deaths = np.zeros((num_envs, learner_seats), dtype=np.int64)
        self.ep_vuln_deaths = np.zeros((num_envs, learner_seats), dtype=np.int64)
        self.ep_sd = np.zeros(num_envs, dtype=bool)
        self.ep_idle = np.zeros((num_envs, learner_seats), dtype=np.int64)
        self.ep_alive_dec = np.zeros((num_envs, learner_seats), dtype=np.int64)
        self.info_buf: list[dict] = []
        self.opp_delay = np.zeros((num_envs, 6), dtype=np.int64)  # D94: ticks each enemy seat acts late this round
        self._late: np.ndarray | None = None  # its last decisions, a ring over ticks (only with a ramp)
        self._late_t = 0
        self.start_tick = np.zeros(num_envs, dtype=np.int64)  # D87: sim tick this round started from (0 = a full round)
        self.nav = None
        if self.cfg.w_nav != 0 or self.cfg.idle_pen > 0 or track_nav:
            from allen_bot.nav import NavTable
            self.nav = NavTable.load_or_build(self.arena_infos)
        self._feat_obs: np.ndarray | None = None
        if self.fe is not None:
            self._refresh_features(reset_mask=np.ones(self.num_agents, dtype=bool))
        self.mid = None  # D87: this share of rounds starts from a saved moment (before a death, around a parry)
        if mid_starts > 0:
            from allen_bot.midstart import MidStarts
            self.mid = MidStarts(self, mid_starts, mid_mix, seed=seed, death_lag=mid_lag, temp=mid_temp, press=mid_press, temp_lag=mid_temp_lag)
        if reverse > 0:  # D98: ... or from a while before one of our kills
            if self.mid is not None:
                raise ValueError("reverse and mid_starts both choose where a round starts: use one")
            from allen_bot.reverse import ReverseStarts
            self.mid = ReverseStarts(self, reverse, seed=seed)
        self.wild = self._wild_acts = None; self.built = True
        if wild_starts > 0:
            if self.mid is not None:
                raise ValueError("wild_starts, reverse and mid_starts all choose how a round starts: use one")
            from allen_bot.wildstart import WildStarts
            self.wild = WildStarts(self, wild_starts, seed=seed, when=wild_when)
        elif wild_when:
            raise ValueError("wild_when needs wild_starts")
        elif (self.setup != "").any():
            self._own_wild()
        from allen_bot import fasttick
        self.fast_tick = fasttick.make(self)  # the ticks in Rust (ALLEN_FAST_TICK=0 -> numpy reference)

    # ------------------------------------------------------------------
    def _draw_opponents(self, e: int) -> None:
        if self.dash_right is not None:
            self.dash_right.reset(e)
        self._draw_members(e)
        if self.style_bank is not None:
            s = self.opp_seats[0]
            k = int(self.snap_idx[e, s] if self.is_snap[e, s] else self.script_idx[e, s])
            self.style_now[e] = 0.0 if k < 0 or self.style_rng.random() < self.style_unknown else self.style_bank.draw(k, self.style_rng)
        if getattr(self.pool, "ramp_start", 0) > 0:  # D94
            if self._late is None:
                self._late = np.zeros((self.pool.RAMP_MAX + 1, self.N, 6, 5), np.float32)
            self._late[:, e] = 0.0
            for s in self.opp_seats:
                k = int(self.snap_idx[e, s] if self.is_snap[e, s] else self.script_idx[e, s])
                self.opp_delay[e, s] = self.pool.round_delay(k) if k >= 0 else 0

    def _slow_opponents(self, acts: np.ndarray) -> np.ndarray:
        """D94: every enemy seat does what it decided `opp_delay` ticks ago (nothing before the round began)."""
        h = self._late
        self._late_t = (self._late_t + 1) % len(h)
        h[self._late_t] = acts
        e, s = np.nonzero(self.opp_delay)
        acts[e, s] = h[(self._late_t - self.opp_delay[e, s]) % len(h), e, s]
        return acts

    def _sample(self, e: int) -> int:
        """D216: a member of the pool for the map this round is on; one that plays on some maps only gets its share of the time there."""
        W = [getattr(x, "where", None) for x in getattr(self.pool, "nets", [])]
        if not any(w and w[0] for w in W):
            return self.pool.sample_index()
        here = self.arena_names[int(self.get_arena_indices()[e])]; n = len(self.arena_names)
        fit = np.array([1.0 if not w or not w[0] else n / len(w[0]) if here in w[0] else 0.0 for w in W])
        return self.pool.sample_index(fit if fit.any() else None)

    def _own_setup(self, e: int, member) -> None:
        """D216: this enemy is met in its own circumstances: the round begins the way it was trained for."""
        w = getattr(member, "where", None); self.setup[e] = w[1] if w and w[1] else ""
        if not getattr(self, "built", False):
            return
        if self.setup[e] and self.wild is None:
            self._own_wild()
        elif self.wild is not None and any(getattr(x, "where", None) for x in self.pool.nets):
            self.wild.draw([e])

    def _own_wild(self) -> None:
        if self.mid is not None:
            raise ValueError("enemies with their own start do not go with reverse or mid_starts")
        from allen_bot.wildstart import WildStarts
        self.wild = WildStarts(self, 0.0, seed=self.seed216)

    def _draw_members(self, e: int) -> None:
        self.setup[e] = ""
        use_pool = self.pool is not None and len(self.pool) > 0
        if use_pool:
            self.pool.ensure_state(self.N)
            self.pool.reset_env(e)
        for s in self.opp_seats:
            self.script_idx[e, s] = -1
            if self.mick is not None:
                self.mick.clear(e, s)
            forced = -1
            if use_pool and self.force_kind and self.force_p > 0 and not any(getattr(x, "kind", None) == self.force_kind for x in self.pool.nets):
                raise ValueError(f"--force-script {self.force_kind}: no such scripted bot in the pool")
            if use_pool and self.force_kind and self.active_players == 2 and self.rng.random() < self.force_p:
                _fn = getattr(self.pool, "nets", None) or []
                forced = next((i for i, x in enumerate(_fn) if getattr(x, "kind", None) == self.force_kind), -1)
            self.is_snap[e, s] = use_pool and (forced >= 0 or self.rng.random() < self.snapshot_prob)
            if self.is_snap[e, s]:
                k = forced if forced >= 0 else self._sample(e)
                _nets = getattr(self.pool, "nets", None)
                m = _nets[k] if _nets is not None and 0 <= k < len(_nets) else None
                self._own_setup(e, m)
                if getattr(m, "kind", None) in ("mick", "juker", "jukers") or str(getattr(m, "kind", "")).startswith(("commit_", "f_", "r_")):  # D69 scripted seat (mick_pool.SCRIPT_KINDS)
                    if self.mick is None:
                        from allen_bot.mick_pool import MickDriver
                        self.mick = MickDriver(self)
                    from allen_bot.mick_pool import BANDS
                    self.is_snap[e, s] = False
                    self.script_idx[e, s] = k
                    self.bot_types[e, s] = OPP_AIMBOT  # python-driven seat; excluded from the aimbot path below
                    self.aimbot_bucket[e, s] = int(np.argmax(self.aimbot_skills[:self.n_skills]))  # the critic is told a skill: always the same one, not what the seat had before
                    self.mick.new_round(e, s, m.kind if m.kind != "jukers" else f"juker:{self.rng.uniform(*BANDS):.2f}")
                    continue
                if getattr(m, "kind", None) == "aimbot":  # D68 scripted pool member: env-driven aimbot
                    self.is_snap[e, s] = False
                    self.script_idx[e, s] = k
                    self.bot_types[e, s] = OPP_AIMBOT
                    self.aimbot_bucket[e, s] = self.n_skills if m.recall else int(np.argmin(np.abs(self.aimbot_skills[:self.n_skills] - m.skill)))
                    continue
                self.bot_types[e, s] = OPP_AIMBOT  # code 0 = python-driven seat
                self.snap_idx[e, s] = k
                continue
            kind = self.rng.choice(3, p=self.opp_mix)
            self.bot_types[e, s] = (OPP_AIMBOT, OPP_CHASER, OPP_SPAMMER)[kind]
            self.aimbot_bucket[e, s] = self.rng.integers(self.n_skills)

    def _refresh_features(self, reset_mask: np.ndarray | None = None) -> np.ndarray:
        assert self.fe is not None
        ai = self.get_arena_indices()
        ai_rep = np.repeat(ai, self.L, axis=0)
        wh_rep = self.arena_wh[ai_rep]
        c_rep = self.arena_centers[ai_rep]
        raw = self.obs[:, : self.L].reshape(-1, self.raw_obs_dim)
        self._rays, self._rays_new = self._rays if self._rays_new else None, False
        if self.map_truth:
            raw = raw.copy()
            raw[:, RAYS] = self.seen_rays()[:, : self.L].reshape(len(raw), -1)
        walls, w_idx = self.arena_walls, ai_rep
        now = tuple(np.asarray(x) for x in self.vec.get_map_dynamic())  # once for all of this (Speed 47)
        dyn = now if self.L == 1 else tuple(np.repeat(x, self.L, axis=0) for x in now)
        mw, _, pb = dyn
        if self.live is not None:  # D148: the map as it is now
            walls, w_idx = self.live.sync(ai_rep, mw, pb), np.arange(len(ai_rep))
        if self.mouths is not None:  # D318: what the net hears and the moves it makes are about the same place
            self._look = look(self.mouths, raw, ai_rep, wh_rep, c_rep, walls, w_idx, self.alive.reshape(-1), self.disc_way)
        if reset_mask is not None:
            self.throw_held[reset_mask] = False
            if self.rec is not None:
                self.rec.reset(reset_mask)
        self._feat_obs = self.fe.transform(
            raw,
            wh_rep,
            alive_mask=self.alive.reshape(-1),
            reset_mask=reset_mask,
            arena_walls=walls,
            arena_indices=w_idx,
            arena_centers=c_rep,
            oob_side=self.oob_side[:, : self.L].reshape(-1, self.oob_side.shape[-1]),
            recall=self.rec,
            held=self.throw_held,
            dash_clock=np.ones(len(raw), bool) if self.dash_clock else None,
            true_clocks=np.ones(len(raw), bool) if self.map_truth else None,
        )
        if self.disc_way:
            put_way(self._feat_obs, raw, self.zonenav, ai_rep, walls, w_idx, wh_rep, c_rep, pb, mw, self.alive.reshape(-1))
        if self.seat_input:
            put_seat(self._feat_obs, raw, self.alive.reshape(-1), np.repeat(self.seat_flip, self.L))
        if self.push_input:
            put_push(self._feat_obs, raw, self.oob_side[:, : self.L].reshape(len(raw), -1), walls, w_idx, wh_rep, c_rep, self.free_border[ai_rep], self.alive.reshape(-1))
        if self.edge_input:
            put_edges(self._feat_obs, raw if self._look is None else self._look.raw(raw), self.oob_side[:, : self.L].reshape(len(raw), -1), walls, w_idx, wh_rep, c_rep, self.free_border[ai_rep], self.alive.reshape(-1))
        if self.map_input:
            index_of(self._feat_obs)[:] = self.index_rows[ai_rep]
        if self.change_input:
            put_change(self._feat_obs, np.repeat(self.vec.get_map_moving(), self.L))
        if self.shield_input:
            put_shield(self._feat_obs, raw, np.repeat(self.vec.get_shields(), self.L, axis=0), self.alive.reshape(-1))
        if self.map_truth:
            put_edge(self._feat_obs, raw, self.oob_side[:, : self.L].reshape(len(raw), -1), wh_rep, self.alive.reshape(-1))
        part = [self._feat_obs]  # side by side at the end: they are long
        if self.mapgrid is not None:
            part.append(self.grid_for(0, self.L, self.alive.reshape(-1), self.map_truth, now))
        if self.zonenav is not None:
            pf, d = self.path_for(0, self.L, self.alive.reshape(-1), self.map_truth, now)
            self._zone_d = d.reshape(self.N, self.L)
            self._zone_act = ((pf[:, 0] > 0.5) & (d != 0.0)).reshape(self.N, self.L) if self.bias_dir else (pf[:, 0] > 0.5).reshape(self.N, self.L)
            if self.path_feats:
                part.append(put_route(np.array(pf), self.raw277[:, : self.L].reshape(-1, self.raw277.shape[-1]), self.zonenav, ai_rep, walls, w_idx, pb, mw) if self.body_route else pf)
        if self.memory is not None:
            if reset_mask is not None:
                self.memory.reset(reset_mask)
            part.append(self.memory.update(raw, self.alive.reshape(-1)))
        if self.rec is not None:
            part.append(self.fe.rec_out if self.fe.fix is not None else self.rec.update(self.fe.raw, self.throw_held, wh_rep, self.alive.reshape(-1)))
        if len(part) > 1:
            self._feat_obs = np.concatenate(part, -1)
        if self.dash_ahead:
            from allen_bot.dashahead import inputs
            self._feat_obs = np.concatenate([self._feat_obs, inputs(walls, self._feat_obs, raw, wh_rep, c_rep, self.alive.reshape(-1))], -1)
        if self.goals is not None:
            side = self.oob_side[:, : self.L].reshape(self.num_agents, -1)
            self._feat_obs = np.concatenate([self._feat_obs, self.goals.refresh(ai_rep, self._feat_obs, wh_rep, c_rep, side, dyn, reset_mask, walls if self.live is not None else None)], -1)
        if self.navigator is not None:  # last: the router reads all the others
            side = self.oob_side[:, : self.L].reshape(self.num_agents, -1)
            self.navigator.put(self._feat_obs, self.alive.reshape(-1), ai_rep, wh_rep, c_rep, side, dyn, reset_mask, walls,
                               self.pick_later and not self.opp_label and self.style_bank is None,  # those two write into the inputs after this
                               self._look, self.fe.fight_in)
        elif self._look is not None:
            self._look.put(self._feat_obs, self.fe.fight_in)
        return self._feat_obs

    def path_for(self, s0: int, s1: int, alive: np.ndarray, truth=False, now=None):
        """D58: route-to-zone feats (N*(s1-s0), 4) and walking distance for seats [s0, s1). truth: as in grid_for, the rows whose way starts on their side of the wall.
        now: what get_map_dynamic says at this moment, if the caller has it"""
        ai = np.repeat(self.get_arena_indices(), s1 - s0) + len(self.arena_infos) * np.asarray(truth, np.int64)
        raw = self.raw277[:, s0:s1].reshape(-1, self.raw277.shape[-1])
        if self.fast is not None and getattr(self.zonenav, "_core", None) is not None:
            mw, _, pb = now or self.vec.get_map_dynamic()
            pf, zd, _ = self.fast.route(ai, np.ascontiguousarray(raw, np.float32), np.ascontiguousarray(alive, bool),
                                        pb, mw, s1 - s0, self.bias_dir, *fastfeat.portal())
            return pf, zd
        mw, _, pb = (np.repeat(np.asarray(x), s1 - s0, axis=0) for x in self.vec.get_map_dynamic())  # D61: gates/crates
        if self.bias_dir:
            pf, zd, _ = self.zonenav.biased_feats(ai, raw, alive=alive, pb=pb, mw=mw, through=portals.OLD)
            return pf, zd
        return self.zonenav.feats(ai, raw, alive=alive, pb=pb, mw=mw, through=portals.OLD)

    def seen_rays(self) -> np.ndarray:
        """D243: (N, active players, 32) wall and water rays of this moment, as maptruth.py makes them."""
        if self._rays is None:
            A = self.active_players
            if self.truth is None:
                self.truth = MapTruth(self.arena_infos, self.N * A, fast=True)
            mw, _, pb = (np.repeat(np.asarray(x), A, axis=0) for x in self.vec.get_map_dynamic())
            self._rays = self.truth.rays(np.repeat(self.get_arena_indices(), A), self.obs[:, :A].reshape(self.N * A, -1), mw, pb).reshape(self.N, A, -1)
        return self._rays

    def true_obs(self) -> np.ndarray:
        """D243: a copy of obs (N, 6, 269) with those rays, for the critic"""
        o = self.obs.copy()
        o[:, : self.active_players, RAYS] = self.seen_rays()
        return o

    def grid_for(self, s0: int, s1: int, alive: np.ndarray, truth=False, now=None) -> np.ndarray:
        """D51: (N*(s1-s0), GRID_DIM) egocentric grids for seats [s0, s1) of every env. truth: the rows (or all) that see the hazards of map_truth. now: as in path_for"""
        K = s1 - s0
        ai = np.repeat(self.get_arena_indices(), K) + len(self.arena_infos) * np.asarray(truth, np.int64)
        raw = self.raw277[:, s0:s1].reshape(-1, self.raw277.shape[-1])
        if self.fast is not None:
            mw, sw, pb = now or self.vec.get_map_dynamic()
            return self.fast.grid(np.ascontiguousarray(ai, np.int64), np.ascontiguousarray(raw, np.float32), mw, sw, pb,
                                  np.ascontiguousarray(alive, bool), K)
        mw, sw, pb = (np.repeat(np.asarray(x), K, axis=0) for x in self.vec.get_map_dynamic())
        return self.mapgrid.build(ai, raw, mw, sw, pb, alive=alive)

    def learner_obs(self) -> np.ndarray:
        if self.fe is not None:
            assert self._feat_obs is not None
            o = self._feat_obs.copy()
            if self.opp_label:
                s = self.opp_seats[0]
                k = np.repeat(np.where(self.is_snap[:, s], self.snap_idx[:, s], self.script_idx[:, s]), self.L)
                o[:, LABEL_START:LABEL_START + LABEL_DIM] = (k[:, None] == np.arange(LABEL_DIM)) & self.alive.reshape(-1, 1)
            if self.style_bank is not None:
                from allen_bot.stylein import style_of
                style_of(o)[:] = np.repeat(self.style_now, self.L, 0) * self.alive.reshape(-1, 1)
            return o
        o = self.obs[:, : self.L].reshape(-1, self.raw_obs_dim).copy()
        o[~self.alive.reshape(-1)] = 0.0
        return o

    def set_mid_share(self, share: float) -> None:
        """D87: change the share of rounds that start from a saved moment (training schedules)."""
        if self.mid is not None:
            self.mid.share = float(share)

    def enemy_index(self) -> np.ndarray:
        """(num_agents,) pool number of the enemy in the first enemy seat this round, -1 if it is not from the pool (D102)."""
        s = self.opp_seats[0]
        return np.repeat(np.where(self.is_snap[:, s], self.snap_idx[:, s], self.script_idx[:, s]), self.L).astype(np.int16)

    def decision_temp(self) -> np.ndarray:
        """(num_agents,) sampling temperature for the coming decision (1 except in some mid-round starts, D87)."""
        t = np.ones(self.num_agents, np.float32)
        if self.mid is not None and self.mid.temp != 1.0:
            t[np.repeat(self.mid.hot > 0, self.L)] = self.mid.temp
        return t

    def decision_press(self) -> np.ndarray:
        """(num_agents,) forced minimum chance of dash and slash for the coming decision (0 except in some mid-round starts, D118)."""
        p = np.zeros(self.num_agents, np.float32)
        if self.mid is not None and self.mid.press > 0:
            p[np.repeat(self.mid.hot > 0, self.L)] = self.mid.press
        return p

    def raw_learner_obs(self) -> np.ndarray:
        """Raw (num_agents, raw_obs_dim) obs for the learner seats (used by AimBot teacher in BC/DAgger)."""
        o = self.obs[:, : self.L].reshape(-1, self.raw_obs_dim).copy()
        o[~self.alive.reshape(-1)] = 0.0
        return o

    def learner_cooldown_ready(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact 60 Hz (dash_ready, slash_ready) bool arrays of shape (num_agents,) for AimBot teacher."""
        dr = (self.priv.dash_cd[:, : self.L] <= 0.01).reshape(-1)
        sr = (self.priv.slash_cd[:, : self.L] <= 0.01).reshape(-1)
        return dr, sr

    def worth(self) -> np.ndarray:
        """(5,) for "vary": what a kill of each kind brings on top, before c. Weighed by how often he makes them it is 0"""
        p = self._ways / self._ways.sum()
        w = np.minimum(1.0 / len(VARY) / np.maximum(p, 1e-9), VARY_MOST)
        return w - (p * w).sum()

    def _in_pace(self) -> np.ndarray:
        """(N,) the share of its pay a box kill would bring now, by the dashes a minute of this round so far (PACE)"""
        fits = np.ones(self.N, np.float32)
        for k, (lo, hi) in PACE.items():
            if k in self.bias:
                fits *= np.clip((self._pace[:, 0] * 3600.0 / np.maximum(self._pace[:, 1], 300.0) - lo) / (hi - lo), 0.0, 1.0)  # as if a round had 5 s at least
        return fits

    def privileged_obs(self) -> np.ndarray:
        """Build training-only (num_agents, priv_dim) privileged critic state vector."""
        out = self._privileged_obs()
        if set(PACE) & set(self.bias):  # D280: always, no switch: without it no dash is ever credited with what it changes in the pay of a later kill (D242, D246, D268)
            out[:, PACE_SLOTS] = np.stack([self._in_pace(), np.minimum(self._pace[:, 0] / 20.0, 2.0)], 1) * self.alive[:, :1]
        return out

    def _privileged_obs(self) -> np.ndarray:
        if self.true_critic:
            self.priv.see(self.vec.get_clocks(), self.vec.get_alive(), self.vec.get_sd_start())
        out = self.fast_tick.critic(self) if self.fast_tick is not None else self._critic_np()
        return self.priv.put_sudden_death(out, self.alive) if self.true_critic else out

    def _critic_np(self) -> np.ndarray:
        ai = self.get_arena_indices()
        wh = self.arena_wh[ai]
        obs = self.true_obs() if self.true_critic else self.obs
        raw_l = obs[:, : self.L].reshape(-1, self.raw_obs_dim)
        alive_flat = self.alive.reshape(-1)
        phi = np.where(alive_flat, potential(raw_l, np.repeat(wh, self.L, 0), self.cfg), 0.0).reshape(self.N, self.L)
        return self.priv.build_features(
            all_obs=obs,
            slow_kills=self.true_critic,
            alive_learners=self.alive,
            arena_indices=ai,
            arena_wh=wh,
            bot_types=self.bot_types,
            is_snap=self.is_snap,
            aimbot_bucket=self.aimbot_bucket,
            aimbot_skills=self.aimbot_skills,
            shaping_scale=self.shaping_scale,
            cur_potential=phi,
            ep_ret=self.ep_ret,
        )

    def current_alive(self) -> np.ndarray:
        return self.alive.reshape(-1).copy()

    def get_arena_indices(self) -> np.ndarray:
        return np.asarray(self.vec.get_arena_indices(), dtype=np.int64)

    def reset(self, seed: int | None = None):
        """Current observations. Does NOT restart or reseed anything: games auto-reset, and the constructor's seed counts."""
        return self.learner_obs()

    def _bias_pay(self, stats, obs2, alive2, alive_now, live, wh, fin) -> np.ndarray:
        """(N, L) extra pay of this tick for a practice opponent's style (D156)."""
        L, b = self.L, self.bias
        out = np.zeros((self.N, L), np.float32)

        def add(k, x) -> None:  # x: how much of it happened, never below 0
            x = np.broadcast_to(np.asarray(x, np.float32), out.shape) * b[k]
            if "cap" in b and not (b[k] < 0 and k.partition("@")[0] in MOVES_THAT_COST):
                paid = self._paid.setdefault(k, np.zeros_like(out)); x = np.sign(b[k]) * np.minimum(np.abs(x), np.maximum(b["cap"] - paid, 0.0)); paid += np.abs(x)
            out[:] += x * (self.shaping_scale if b.get("fade") else 1.0)
        killed = (stats[:, :L, 0] > 0) & live[:, None]
        if self.grid:  # D211
            sunk = (stats[:, 1, [3, 4]] > 0).any(1) & live
            ok = alive_now[:, 0] & alive2[:, 0] & alive2[:, 1] & ~fin; terms = [k for k in b if k not in ("cap", "fade")]
            for k, x in self.events.terms(obs2, self.get_arena_indices(), terms, killed[:, 0], stats[:, 0, 8] > 0, self._oob_side_next, self.vec.get_map_dynamic(), sunk, game_log(stats, self.vec.get_tick_extra())).items():
                add(k, (x * (live if k.partition("@")[0] in LAST else ok))[:, None])
            self._new_round(fin)
            return out
        for k, col in (("disc_kill", 5), ("slash_kill", 6)):  # duels: what the enemy died of
            if k in b:
                add(k, killed & (stats[:, L:self.active_players, col] > 0).any(1)[:, None])
        if "combo" in b:
            hit = (stats[:, L:self.active_players, 5] > 0) & self._was_stunned[:, L:self.active_players]
            add("combo", killed & hit.any(1)[:, None])
            self._was_stunned = np.where(live[:, None], obs2[:, :, 11] > 0.5, self._was_stunned)
        if any(k.startswith("box_map") for k in b):  # D266: whom a clash throws is far away when he falls: the kill began where he was stunned first (two dashes that meet are no parry and no event of the game, only a stun)
            hit = (obs2[:, 1, 11] > 0.5) & live & ~fin; self._clash[:, 0] += 1; first = hit & (self._clash[:, 0] > CHAIN)
            if first.any():
                self._clash[first, 1], self._clash[first, 2] = self._apart[first, 0], self.sand.share()[first, 2]
            self._clash[hit, 0] = 0
        if any(k in b for k in PACE):
            self._pace += np.stack([stats[:, 0, 13] * live, live], 1)
        if self.sand is not None and killed.any():  # before the places of this tick go in: what was so until the kill
            disc, far = killed[:, 0] & (stats[:, 1, 5] > 0) & ~self._was_back[:, 0], self._apart[:, 0]; slash, throw, wall = self.sand.share().T
            throw = np.where(self.sand.last(), wall, throw)  # hit him with the wall still between us, off another wall: then this wall was one to use
            for k, x in (("wall_slash", killed[:, 0] * (stats[:, 1, 6] > 0) * slash), ("wall_far", disc * throw * np.clip((far - 4.0) / 2.0, 0.0, 1.0)), ("wall_close", disc * throw * np.clip((6.0 - far) / 2.5, 0.0, 1.0))):
                if k in b:
                    add(k, x[:, None])
            if "vary" in b or any(k in b for k in BOXES):
                one = lambda c: stats[:, 1, c] > 0
                extra = self.vec.get_tick_extra(); bounced, back, flat = extra[:, 0, 6] > 0, self._was_back[:, 0], extra[:, 1, 7] > 0; kill = killed[:, 0]
                how = dict(slash=kill & one(6), direct=disc & ~bounced, bounce=disc & bounced, recall=kill & one(5) & back, map=kill & (one(3) | one(4)) & ~one(5) & ~one(6) & ~flat, squish=kill & flat)
                span = dict(far=np.clip((far - 4.0) / 2.0, 0.0, 1.0), close=np.clip((6.0 - far) / 2.5, 0.0, 1.0)); by = self._clash[:, 0] <= THROWN; at = np.where(by, self._clash[:, 1], far)
                span_map = dict(far=np.clip((at - 4.0) / 2.0, 0.0, 1.0), close=np.clip((6.0 - at) / 2.5, 0.0, 1.0)); fits = self._in_pace()
                behind = dict(slash=slash, direct=throw, bounce=0.3 + 0.7 * throw, recall=0.3 + 0.7 * throw, **{"return": 0.3 + 0.7 * throw}, squish=0.3 + 0.7 * wall, map=0.3 + 0.7 * np.where(by, self._clash[:, 2], wall))
                self.kill_box = how, np.where(how["map"], at, far), np.where(how["map"], np.where(by, self._clash[:, 2], wall), np.where(how["slash"], slash, np.where(flat, wall, throw)))  # for boxes.py: with what, how far apart, how much of a wall between
                self.by_button = self._pull_ago[:, 0] <= PULLED
                paid = how | {"recall": how["recall"] & self.by_button, "return": how["recall"] & ~self.by_button}
                for k in BOXES:
                    if k in b:
                        _, w, r, p = k.split("_"); add(k, (paid[w] * (span_map if w == "map" else span)[r] * (behind[w] if p == "wall" else 1.0) * fits)[:, None])
                if "vary" in b:
                    kinds = np.stack([paid[w] | (w == "map") & paid["squish"] for w in VARY], 1)
                    add("vary", (kinds @ self.worth())[:, None])
                    for i in np.nonzero(kinds)[1]:
                        self._ways *= VARY_KEEP; self._ways[i] += 1.0
            if "wall_bank" in b:
                add("wall_bank", (disc * (self.vec.get_tick_extra()[:, 0, 6] > 0) * (0.5 + 0.5 * throw))[:, None])
        if "back_kill" in b or set(PLACED) & set(b):
            hit, near = killed & (stats[:, L:self.active_players, 5] > 0).any(1)[:, None], np.clip((6.0 - self._apart) / 2.5, 0.0, 1.0)
            for k, x in (("back_kill", hit & self._was_back), ("back_close", hit * self._was_back * near), ("out_close", hit * ~self._was_back * near)):
                if k in b:
                    add(k, x)
            d = obs2[:, :L, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(self.N, L, N_DISC, V2_DISC_W)
            back = ((d[..., 6] > 0.5) & (d[..., 7] > 0.5) & (d[..., 9] > 0.5)).any(-1)
            self._was_back = np.where(live[:, None], back, self._was_back)
            if "vary" in b or any(k.startswith(("box_recall", "box_return")) for k in b):
                pulled = self.vec.get_clocks()[:, :L, 3] > PULLS
                self._pull_ago = np.where(fin[:, None], 99, np.where(live[:, None], np.where(pulled, 0, np.minimum(self._pull_ago + 1, 99)), self._pull_ago)).astype(np.int16)
            if set(PLACED) & set(b):
                pos = obs2[:, :self.active_players, 0:2] * wh[:, None] * 0.5
                self._apart = np.where(live[:, None], np.linalg.norm(pos[:, None, L:] - pos[:, :L, None], axis=-1).min(-1), self._apart)
                if self.sand is not None:
                    self._odd = not self._odd
                    if self._odd:  # 30 looks a second
                        self.sand.add(self.sand.look(self.get_arena_indices(), *(self.arena_centers[self.get_arena_indices()] + pos[:, k] for k in (0, 1))), live & ~fin)
        if FALL in b:  # column 3: water, cliff, border, and crushed by a gate, who does neither fall nor stand outside
            add(FALL, killed & ((stats[:, L:self.active_players, 3] > 0) & self._off[:, L:self.active_players]).any(1)[:, None])
            self._off = np.where(live[:, None], ((obs2[:, :, 12] > 0.5) | (self._oob_side_next[:, :, 5] > 0.5)) & ~fin[:, None], self._off)
        for k, col in (("parry", 8), ("throw", 12), ("dash", 13), ("slash", 14)):
            if k in b:
                add(k, stats[:, :L, col] * alive_now)
        if "stun" in b:
            s = obs2[:, L:self.active_players, 11] > 0.5
            add("stun", (s & ~self._stun0).any(1)[:, None] & alive_now)
            self._stun0 = s
        if "near" in b or "far" in b:
            pos = obs2[:, :self.active_players, 0:2] * wh[:, None] * 0.5
            d = np.where(alive2[:, None, L:self.active_players], np.linalg.norm(pos[:, None, L:] - pos[:, :L, None], axis=-1), np.inf).min(-1)  # a dead one has no place
            ok = alive_now & alive2[:, :L] & alive2[:, L:self.active_players].any(1)[:, None] & ~fin[:, None]  # obs2 is of the next round then
            for k, on in (("near", d < BIAS_NEAR), ("far", d > BIAS_FAR)):
                if k in b:
                    add(k, ok * DT * on)
        if self.events is not None:  # D210
            ok = alive_now[:, 0] & alive2[:, 0] & alive2[:, 1] & ~fin
            for k, x in self.events.look(obs2, self.get_arena_indices(), b, (stats[:, 0, 0] > 0) | (stats[:, 0, 8] > 0)).items():
                if k in b:
                    add(k, (ok & x)[:, None] * (DT if k in RATES else 1.0))
        if self.look is not None:
            add("look", self.look.tick(obs2, wh, killed[:, 0], live, fin, self.wild.left > 0 if self.wild is not None else np.zeros(self.N, bool))[:, None])
        self._new_round(fin)
        return out

    def _new_round(self, fin) -> None:
        """What was paid so far and what the events remember start again."""
        new = fin if self.wild is None else fin | (self.wild.left > 0)  # a new round, or random play before the handover: nothing has been paid yet
        if new.any():
            for x in self._paid.values():
                x[new] = 0.0
            if self.events is not None:
                self.events.reset(fin)
            if self.sand is not None:
                self.sand.reset(new); self._clash[new] = 1e6; self._pace[new] = 0

    def _update_opp_cooldowns(self, obs_next: np.ndarray, fin: np.ndarray) -> None:
        if self.obs_version != 2:
            return
        self._opp_dash_cd = np.maximum(self._opp_dash_cd - DT, 0.0)
        self._opp_slash_cd = np.maximum(self._opp_slash_cd - DT, 0.0)
        dashing = obs_next[:, :, 9] > 0.5
        slashing = obs_next[:, :, 10] > 0.5
        dash_rise = dashing & ~self._opp_prev_dash
        slash_rise = slashing & ~self._opp_prev_slash
        self._opp_dash_cd = np.where(dash_rise, DASH_CD_S, self._opp_dash_cd)
        self._opp_slash_cd = np.where(slash_rise, SLASH_CD_S, self._opp_slash_cd)
        self._opp_prev_dash = dashing
        self._opp_prev_slash = slashing
        if fin.any():
            self._opp_dash_cd[fin] = 0.0
            self._opp_slash_cd[fin] = 0.0
            self._opp_prev_dash[fin] = False
            self._opp_prev_slash[fin] = False

    def _tick(self, learner_acts5: np.ndarray, wh: np.ndarray, held: np.ndarray | None = None):
        """Advance every match one 60 Hz tick. learner_acts5: (N, L, 5) float sim actions. held (N,): matches that stand
        still this tick, so their scripted bots must not see it either."""
        acts, bt, _ = self._buttons(learner_acts5, wh, held)
        out = [np.asarray(x) for x in self.vec.step(acts, bt)]
        self.seat_alive = out[2].copy()
        self.seat_alive[out[3] | out[4], : self.active_players] = True  # auto-reset: a new round
        if self.obs_version == 2:
            self._oob_side_next = oob_side_277(out[0])
            if self.mapgrid is not None:
                self._raw277_next = out[0].copy()
            out[0] = self._adapt(out[0])
            out[7] = self._adapt(out[7])
        return out

    def _buttons(self, learner_acts5: np.ndarray, wh: np.ndarray, held: np.ndarray | None):
        """-> (N, 6, 5) buttons of this tick, (N, 6) who is played by the simulator's own bots, (N, 6) whose scripted bot looks at its own observation again next tick"""
        N, L = self.N, self.L
        acts = np.zeros((N, 6, 5), dtype=np.float32)
        acts[:, :L] = learner_acts5
        is_aim = (self.bot_types == OPP_AIMBOT) & ~self.is_snap
        is_aim[:, :L] = False
        is_aim[:, self.active_players:] = False
        if self.mick is not None:
            is_aim &= ~self.mick.mask
        if self.is_snap.any():
            acts[self.is_snap] = self.snap_act[self.is_snap]
        for b, bot in enumerate(self.aimbots):  # python aimbot opponents, grouped by skill bucket
            m = is_aim & (self.aimbot_bucket == b)
            if m.any():
                if self.fast_tick is not None:
                    self.fast_tick.aimbot(bot, self, wh, m, acts)
                    continue
                e_idx, s_idx = np.nonzero(m)
                if self.obs_version == 2:
                    dr = self._opp_dash_cd[e_idx, s_idx] <= 0.01
                    sr = self._opp_slash_cd[e_idx, s_idx] <= 0.01
                    acts[e_idx, s_idx] = bot.act(self.obs[e_idx, s_idx], wh[e_idx], dash_ready=dr, slash_ready=sr, recalled=self._aim_rec[e_idx, s_idx])
                else:
                    acts[e_idx, s_idx] = bot.act(self.obs[e_idx, s_idx], wh[e_idx], recalled=self._aim_rec[e_idx, s_idx])
                if bot.recall:
                    self._aim_rec[e_idx, s_idx] = bot.recalling
        if self.mick is not None:
            self.mick.act_into(acts, held)
        if self._late is not None:
            acts = self._slow_opponents(acts)
        if self.dash_right is not None:  # D275
            late = is_aim | self.mick.mask if self.mick is not None else is_aim.copy()
            if self.is_snap.any():  # nets from before the menu
                late |= self.is_snap & ~self.pool.which("menu")[self.snap_idx]
            late &= self.seat_alive
            if held is not None:
                late[held] = False
            self.dash_right.apply(acts, late)
        bt = self.bot_types.copy()
        bt[:, :L] = 0
        bt[is_aim | self.is_snap] = 0
        if self._wild_acts is not None:
            (e, a), (k, live) = self._wild_acts, self._wild_k
            acts[e, 1] = a[k][e] * live[e, None]
            bt[e, 1] = 0
        return acts, bt, is_aim | self.mick.mask if self.mick is not None else is_aim

    def _nearest_enemy_path(self, raw: np.ndarray, ai: np.ndarray, wh: np.ndarray) -> np.ndarray:
        """raw (M, raw_obs) learner obs, ai/wh per row -> walking metres to the nearest visible enemy (cap if none)."""
        from allen_bot.reward import N_ENEMY, V2_ENEMY_OFF, V2_ENEMY_W

        M = raw.shape[0]
        cap = self.cfg.nav_cap + self.cfg.nav_free
        me = raw[:, 0:2] * wh * 0.5
        e = raw[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(M, N_ENEMY, V2_ENEMY_W)
        exists = e[:, :, 4] > 0.5
        best = np.full(M, cap, dtype=np.float32)
        for s in range(N_ENEMY):
            m = exists[:, s]
            if m.any():
                q = me[m] + e[m, s, 0:2] * wh[m]
                d = np.minimum(self.nav.path_dist(ai[m], me[m], q), cap)
                best[m] = np.minimum(best[m], d)
        best[~exists.any(1)] = 0.0  # D86: nobody left (the 1.45 s after a win): no pull, not "very far away"
        return best

    def _adapt(self, o: np.ndarray) -> np.ndarray:
        from allen_bot.features import adapt_obs_277
        return adapt_obs_277(o).copy() if self.obs_version == 2 else o.copy()

    def _round_over(self, e: int, winner: int, ticks: int, arena: int, wild: np.ndarray | None) -> dict:
        """Match e finished: its entry for pop_infos (without the return), its counters back to zero, the opponents of the next round."""
        self._aim_rec[e] = False
        L = self.L
        mid_kind = self.mid.finished(int(e), winner in range(L), self.ep_kills[e].sum() > 0) if self.mid is not None else None
        if self.wild is not None and self.wild.on[e]:
            # early: over before the handover. An enemy's own setup (D216) counts like any round: that is how good we are against it
            mid_kind = "wild_early" if wild is not None and wild[e] else None if self.setup[e] or self.wild.when else "wild"
        opp_ids = [int(self.snap_idx[e, _s] if self.is_snap[e, _s] else self.script_idx[e, _s]) for _s in self.opp_seats]
        if self.pool is not None and hasattr(self.pool, "note_ticks"):  # D93
            for _k in opp_ids:
                if _k >= 0:
                    self.pool.note_ticks(_k, ticks - int(self.start_tick[e]))
        if self._late is not None and mid_kind is None:  # D94
            for _k, _s in zip(opp_ids, self.opp_seats):
                if _k >= 0:
                    self.pool.note_ramp(_k, float(winner in range(L)), int(self.opp_delay[e, _s]))
        if mid_kind is None and self.pool is not None and hasattr(self.pool, "record"):  # D66 live PFSP
            _w = float(winner in range(L))
            for _s in self.opp_seats:
                if self.is_snap[e, _s]:
                    self.pool.record(int(self.snap_idx[e, _s]), _w)
                elif self.script_idx[e, _s] >= 0:
                    self.pool.record(int(self.script_idx[e, _s]), _w)
        self.info_buf.append({
            "win": float(winner in range(L)),
            "draw": float(not (0 <= winner < self.active_players)),
            "ticks": ticks,
            "start_tick": int(self.start_tick[e]),
            "mid": mid_kind or "",  # D87: "" = a full round; else what kind of saved moment it started from
            "mid_front": self.mid.front_s(opp_ids[0]) if mid_kind == "kill" else 0.0,  # D98
            "env": int(e),
            "opp": opp_ids[0] if opp_ids else -1,  # D93: pool member in the first enemy seat (-1: not from the pool)
            "opp_delay": int(self.opp_delay[e].max()),  # D94: 0 = the enemy played at full speed
            "arena": arena,  # D51: arena index the episode was played on
            "learner_return": 0.0,
            "kills": float(self.ep_kills[e].sum()),
            "throws": float(self.ep_throws[e].mean()),
            "parries": float(self.ep_parries[e].mean()),
            "unarmed_deaths": float(self.ep_unarmed_deaths[e].sum()),
            "deaths": float(self.ep_deaths[e].sum()),
            "zone_deaths": float(self.ep_zone_deaths[e].sum()),
            "vuln_deaths": float(self.ep_vuln_deaths[e].sum()),
            "baits": float(self.ep_baits[e].sum()),
            "punish_kills": float(self.ep_punish[e].sum()),
            "reached_sd": float(self.ep_sd[e]),
            "idle_far": float(self.ep_idle[e].sum() / max(1, self.ep_alive_dec[e].sum())),
        })
        info = self.info_buf[-1]
        self.start_tick[e] = 0
        self.ep_idle[e] = 0
        self.ep_alive_dec[e] = 0
        self.ep_kills[e] = 0
        self.ep_throws[e] = 0
        self.ep_parries[e] = 0
        self.ep_deaths[e] = 0
        self.ep_unarmed_deaths[e] = 0
        self.ep_zone_deaths[e] = 0
        self.ep_vuln_deaths[e] = 0
        self.ep_baits[e] = 0
        self.ep_punish[e] = 0
        self.ep_sd[e] = False
        self._draw_opponents(e)
        return info

    def step(self, learner_actions: np.ndarray):
        """One policy decision = `frame_skip` sim ticks with the learner action held.
        Sparse rewards are summed over the ticks; the potential-based shaping term is applied once per
        decision (gamma_decision * Phi(s_end) - Phi(s_start)) so it still telescopes exactly."""
        N, L = self.N, self.L
        wh = self.arena_wh[self.get_arena_indices()]
        learner_actions = np.array(learner_actions).reshape(N * L, -1)
        if self.throw_toggle:  # D119: the net said whether to switch the button
            learner_actions[:, 1] = self.throw_held ^ (learner_actions[:, 1] > 0)
        wild = self.wild.left > 0 if self.wild is not None else None  # D208
        if wild is not None and wild.any():
            _wm = self.wild.moves(wh)
            learner_actions[wild, 0] = _wm[wild, 0]
            self._wild_acts = (np.flatnonzero(wild), self.wild.enemy(_wm[:, 1], wh))
        if self.menu:  # D140
            o = self.obs[:, :L].reshape(N * L, -1)
            e = o[:, V2_ENEMY_OFF:V2_ENEMY_OFF + 5]
            to = e[:, :2] * np.repeat(wh, L, 0) * (e[:, 4:5] > 0.5)
            seq, self.throw_held = decode_menu(learner_actions[:, 0], to if self._look is None else self._look.line(to), self.frame_skip,
                                                 holding(self._feat_obs)[0] if self.dash_cancel else None)
            seq = seq.reshape(-1, N, L, 5)
            a5 = seq[0]
            if self.goals is not None:
                self.goals.choose(learner_actions[:, 1])
        else:
            self.throw_held = learner_actions[:, 1] > 0
            a5 = decode_actions(learner_actions).reshape(N, L, 5)
            seq = None
        if getattr(self, "_decode_override", None) is not None:  # eval_submission: raw float actions
            a5 = self._decode_override.reshape(N, L, 5)
            self._decode_override = seq = None
        if self.no_slash:
            a5[..., 4] = 0.0
            if seq is not None:
                seq[..., 4] = 0.0
        if self.is_snap.any():  # snapshot opponents decide at the same rate as the learner and hold
            snap_seq = np.asarray(self.pool.act_env(self))
            snap_seq = snap_seq if snap_seq.ndim == 4 else np.broadcast_to(snap_seq, (self.frame_skip, *snap_seq.shape))
        else:
            snap_seq = None
        obs_start = self.obs[:, :L].reshape(-1, self.raw_obs_dim).copy()
        if self.true_critic:
            obs_start[:, RAYS] = self.seen_rays()[:, :L].reshape(N * L, -1)
        if self.slash_bonus and self.path_feats and self._feat_obs is not None:
            from allen_bot.features import PATH_START
            _hint = (self._feat_obs[:, PATH_START + 4] > 0.5).reshape(N, L)
            _, _sw0, _pb0 = (np.asarray(x).copy() for x in self.vec.get_map_dynamic())
        ai_start = np.repeat(self.get_arena_indices(), L)
        wh_rep = np.repeat(wh, L, 0)
        alive_start = self.alive.copy()
        pace0 = self._in_pace()[:, None] if "pace_now" in self.bias else None
        sparse_r = np.zeros((N, L), dtype=np.float32)
        ended = np.zeros(N, dtype=bool)          # match finished during this decision
        died = np.zeros((N, L), dtype=bool)
        gone = np.zeros((N, L), dtype=bool)
        end_obs = self.obs[:, :L].copy()
        held = np.zeros(N, dtype=bool)  # D86: new round, waiting for the next decision to start
        mid_died, mid_parry, mid_kill = np.zeros(N, dtype=bool), np.zeros(N, dtype=bool), np.zeros(N, dtype=bool)
        fin_infos: list[tuple[int, dict]] = []  # D86: their return is filled in once this decision's reward is known
        tick, now = self.fast_tick if self.fast_tick is not None and self.fast_tick.free(self) else None, dict(ended=ended, died=died, gone=gone, sparse_r=sparse_r, end_obs=end_obs, mid_died=mid_died, mid_parry=mid_parry, mid_kill=mid_kill)
        for k in range(self.frame_skip if tick is not None else 0):  # all of the loop below in Rust (fasttick.py)
            if ended.any():
                held = ended.copy()
            if snap_seq is not None:
                self.snap_act[:] = snap_seq[k]
            self._wild_k = k, ~ended
            acts, bt, look = self._buttons((a5 if seq is None else seq[k]) * ~ended[:, None, None], wh, held)
            live, alive_now = ~ended, self.alive & ~ended[:, None]
            over = tick.tick(self, now, acts, bt, look if k + 1 < self.frame_skip else None)
            if self.bias:  # the extra pay of a practice bot looks at every tick
                fin = np.zeros(N, dtype=bool); fin[over[0]] = True; self._oob_side_next = self.oob_side
                sparse_r += self._bias_pay(now["stats"], self.obs, now["up"], alive_now, live, wh, fin)
            _ep_ticks = np.asarray(self.vec.get_episode_ticks()) if over[0] else None
            for e, w in zip(*over):
                fin_infos.append((e, self._round_over(e, w, int(_ep_ticks[e]), int(ai_start[e * L]), wild)))
        for k in range(self.frame_skip if tick is None else 0):
            live = ~ended
            was_armed = self.obs[:, :L, 6] > 0.5
            was_vuln = (self.priv.slash_cd[:, :L] > 0.0) | (self.priv.dash_cd[:, :L] > 0.0)
            opp_slash0 = self.obs[:, :, 10] > 0.5
            opp_vuln0 = (self._opp_slash_cd > 0.0) | (self._opp_dash_cd > 0.0)
            was_oob = self.oob_side[:, :L, 5] > 0.5  # D57: outside the live zone just before this tick
            was_sd = (self.oob_side[:, :, 4] > 0.5).any(1)  # sudden death shrinking, as any living player sees it (a dead one's row is empty)
            if ended.any():  # D86: the new round starts on a decision (tick 0), as in the harness, not halfway through this one
                held = ended.copy()
                self.vec.hold_next(np.nonzero(held)[0].tolist())
            if snap_seq is not None:  # D142: a menu opponent presses and lets go within one decision
                self.snap_act[:] = snap_seq[k]
            self._wild_k = k, live
            obs2, _r, alive2, done, trunc, winner, stats, final_obs = self._tick((a5 if seq is None else seq[k]) * live[:, None, None], wh, held)
            fin = (done | trunc) & live
            won = (winner[:, None] == np.arange(L)[None]) & fin[:, None]
            tick_r = sparse(
                stats[:, :L].reshape(-1, stats.shape[-1]),
                won.reshape(-1),
                self.cfg,
                shaping_scale=self.shaping_scale,
                was_armed=was_armed.reshape(-1),
            ).reshape(N, L)
            if self.cfg.opp_kill != 0.0:  # D47: every kill by another seat is their points
                k_all = stats[:, :, 0].astype(np.float32)
                tick_r += self.cfg.opp_kill * (k_all.sum(1, keepdims=True) - k_all[:, :L])
            alive_now = self.alive & live[:, None]
            # D68: kills scored after we died (boomerang still flying) still count in the game, so pay them
            sparse_r += np.where(alive_now | won, tick_r, np.where(live[:, None], self.cfg.kill * stats[:, :L, 0].astype(np.float32), 0.0))
            if self.bias:
                sparse_r += self._bias_pay(stats, obs2, alive2, alive_now, live, wh, fin)
            self.ep_kills += np.where(live[:, None], stats[:, :L, 0], 0)
            self.ep_throws += np.where(alive_now, stats[:, :L, 12], 0)
            self.ep_parries += np.where(alive_now, stats[:, :L, 8], 0)
            tick_died = alive_now & (stats[:, :L, 2] > 0)
            self.ep_vuln_deaths += (tick_died & was_vuln).astype(np.int64)
            if self.vuln_death:
                sparse_r += self.vuln_death * (tick_died & was_vuln)
            self.ep_deaths += tick_died.astype(np.int64)
            mid_died |= tick_died.any(1)
            gone |= tick_died
            mid_parry |= live & (stats[:, : self.active_players, 8] > 0).any(1)
            mid_kill |= live & (stats[:, :L, 0] > 0).any(1)
            if self.bait_whiff or self.bait_punish:  # D70 bait exploiter terms
                _wh = wh[:, None, :] * 0.5
                pos = obs2[:, :, 0:2] * _wh
                d = np.linalg.norm(pos[:, None, L:, :] - pos[:, :L, None, :], axis=-1)  # (N, L, opp)
                ended_sl = (opp_slash0 & ~(obs2[:, :, 10] > 0.5))[:, L:] & alive2[:, L:]
                me_ok = alive_now & alive2[:, :L] & ~tick_died
                whiff = me_ok & (ended_sl[:, None, :] & (d < 7.0)).any(-1)
                opp_died_vuln = ((stats[:, L:, 2] > 0) & opp_vuln0[:, L:]).any(-1)
                punish = alive_now & (stats[:, :L, 0] > 0) & opp_died_vuln[:, None]
                self.ep_baits += np.where(live[:, None], whiff, 0)
                self.ep_punish += np.where(live[:, None], punish, 0)
                sparse_r += np.where(live[:, None], self.bait_whiff * whiff + self.bait_punish * punish, 0.0)
            self.ep_unarmed_deaths += (tick_died & ~was_armed).astype(np.int64)
            self.ep_zone_deaths += (tick_died & was_oob).astype(np.int64)
            self.ep_sd |= was_sd & live
            newly_dead = alive_now & ~alive2[:, :L] & ~fin[:, None]
            died |= newly_dead
            nxt = np.where(fin[:, None, None], final_obs, obs2)[:, :L]
            end_obs = np.where(live[:, None, None], nxt, end_obs)
            _ep_ticks = np.asarray(self.vec.get_episode_ticks()) if fin.any() else None
            for e in np.nonzero(fin)[0]:
                fin_infos.append((int(e), self._round_over(int(e), int(winner[e]), int(_ep_ticks[e]), int(ai_start[e * L]), wild)))
            self.alive = np.where(fin[:, None], self.alive, np.where(live[:, None], alive2[:, :L], self.alive))
            self.alive &= ~newly_dead
            ended |= fin
            self.obs = obs2.copy()
            self.oob_side = self._oob_side_next
            self.raw277 = self._raw277_next
            self._update_opp_cooldowns(obs2, fin)
            self.priv.on_tick(obs2, alive2, stats, fin, live)
        alive_end = self.alive & ~ended[:, None]
        if pace0 is not None:
            sparse_r += self.bias["pace_now"] * (self.cfg.gamma * self._in_pace()[:, None] * alive_end - pace0 * alive_start).astype(np.float32)
        if self.goals is not None or self.navigator is not None:
            now = self.arena_centers[ai_start] + end_obs.reshape(-1, self.raw_obs_dim)[:, :2] * wh_rep * 0.5
            self.walk_pay = np.where((alive_start & alive_end).reshape(-1), (self.navigator or self.goals).pay(now, *(np.repeat(np.asarray(x), L, axis=0) for x in self.vec.get_map_dynamic()[1:])), 0.0).astype(np.float32)
        self._rays = None
        if self.true_critic:  # the water term of the reward; matches that are over don't count here
            end_obs[:, :, RAYS] = self.seen_rays()[:, :L]
            self._rays_new = self.mid is None  # else saved moments may be put in before the inputs are made
        phi = potential if tick is None else tick.potential
        phi0 = np.where(alive_start.reshape(-1), phi(obs_start, np.repeat(wh, L, 0), self.cfg), 0.0)
        phi1 = np.where(alive_end.reshape(-1), phi(end_obs.reshape(-1, self.raw_obs_dim), np.repeat(wh, L, 0), self.cfg), 0.0)
        _hold = (gone if self.true_critic else died & ~ended[:, None]).reshape(-1)  # D68: dying must not cash in a negative potential (D243: nor when it ends the round)
        idle_r = np.zeros((N, L), dtype=np.float32)
        if self.nav is not None:
            end_flat = end_obs.reshape(-1, self.raw_obs_dim)
            d0 = self._nearest_enemy_path(obs_start, ai_start, wh_rep)
            d1 = self._nearest_enemy_path(end_flat, ai_start, wh_rep)
            if self.cfg.w_nav != 0:  # below 0: a practice bot that pays for walking up (D210)
                f = lambda d: -self.cfg.w_nav * np.clip(d - self.cfg.nav_free, 0.0, self.cfg.nav_cap) / self.cfg.nav_cap
                phi0 = phi0 + np.where(alive_start.reshape(-1), f(d0), 0.0)
                phi1 = phi1 + np.where(alive_end.reshape(-1), f(d1), 0.0)
            moved = np.linalg.norm((end_flat[:, 0:2] - obs_start[:, 0:2]) * wh_rep * 0.5, axis=-1)
            speed = moved / (self.frame_skip / 60.0)
            idle = (alive_start & alive_end).reshape(-1) & (d0 > self.cfg.idle_far) & (speed < self.cfg.idle_speed)
            idle = idle.reshape(N, L)
            self.ep_idle += idle
            self.ep_alive_dec += alive_start
            idle_r = -self.cfg.idle_pen * idle.astype(np.float32)
        phi1 = np.where(_hold, phi0 / self.cfg.gamma, phi1)
        shaped = (self.cfg.gamma * phi1 - phi0).reshape(N, L) * self.shaping_scale
        pressed = a5 if seq is None else seq.max(0)  # a menu move presses from its second tick on (D243: these two never paid with the menu)
        if self.slash_bonus and self.path_feats and self._feat_obs is not None:
            _, _sw1, _pb1 = (np.asarray(x) for x in self.vec.get_map_dynamic())
            ev = (_pb1.reshape(N, -1).sum(1) > _pb0.reshape(N, -1).sum(1)) | (_sw1.reshape(N, -1) > _sw0.reshape(N, -1) + 0.05).any(1)
            ev &= ~ended
            idle_r = idle_r + self.slash_bonus * (_hint & (pressed[:, :, 4] > 0.5) & ev[:, None])
        if self.dash_cost:
            idle_r = idle_r - self.dash_cost * (pressed[:, :, 3] > 0.5)
        r = np.where(alive_start, sparse_r + shaped + idle_r, sparse_r)  # dead rows carry only post-death kill pay
        terminal = alive_start & (died | ended[:, None])
        truncated = np.zeros_like(terminal)
        mask = alive_start
        if wild is not None:  # D208: random play teaches nothing and earns nothing
            mask = mask & ~wild[:, None]
            r = np.where(wild[:, None], 0.0, r)
            self._wild_acts = None
            self.wild.over(wild, ended)
            for x in (self.ep_throws, self.ep_parries, self.ep_unarmed_deaths, self.ep_baits, self.ep_punish, self.ep_idle, self.ep_alive_dec):
                x[wild & ~ended] = 0  # and is not what the learner did
        self.ep_ret += r
        for e, inf in fin_infos:
            inf["learner_return"] = float(self.ep_ret[e].mean())
            self.ep_ret[e] = 0.0
        self.alive = np.where(ended[:, None], True, self.alive)  # matches that ended auto-reset
        self.ended = ended  # D88: (N,) matches whose next decision is the first of a new round
        self.died = gone  # D159: (N, L) learners that died in this decision, also when that ended the round
        if self.fe is not None:
            prev_d, prev_act = self._zone_d.copy(), self._zone_act.copy()
            fresh = ended
            if self.mid is not None:
                fresh = ended & ~self.mid.after_step(mid_died, mid_parry, ended, mid_kill)
            if self.ask_foes is not None:
                self._rays, self._rays_new = self._rays if self._rays_new else None, True  # the rays they ask for are good for ours too
                self.ask_foes()
            self._refresh_features(reset_mask=np.repeat(fresh, L))
            if self.zone_shaping:  # D58: potential shaping on walking distance to the live zone
                cap = 40.0
                ok = prev_act & self._zone_act & alive_start & ~ended[:, None] & self.alive
                dd = np.minimum(prev_d, cap) - np.minimum(self._zone_d, cap)
                r = r + np.where(ok & np.isfinite(dd), self.zone_shaping * dd, 0.0).astype(r.dtype)
        return self.learner_obs(), r.reshape(-1).astype(np.float32), terminal.reshape(-1), \
            truncated.reshape(-1), mask.reshape(-1)

    def pop_infos(self) -> list[dict]:
        out, self.info_buf = self.info_buf, []
        return out
