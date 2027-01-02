"""Frozen past-policy opponents (self-play pool) for AllenVecEnv (D36).

Snapshot seats run the same feature pipeline as the learner: the pool owns a FeatureExtractor over every
opponent seat (N * (6 - L) rows), refreshed once per decision while any seat is snapshot-driven. A seat's
history is reset when its match is redrawn. Snapshots are sampled with a recency bias; the oldest is kept
as an anchor against forgetting. Actions are greedy.
"""

from __future__ import annotations

import os

import copy

import numpy as np
import torch

from allen_bot import fastinputs
from allen_bot.cardplay import widths
from allen_bot.env import decode_actions
from allen_bot.features import FeatureExtractor, put_seat, put_shield
from allen_bot.pushes import put_push
from allen_bot.edges import put_edges
from allen_bot.mapindex import INDEX_AT, INDEX_W
from allen_bot.mapchange import put_change
from allen_bot.bodyroute import put_route
from allen_bot.discway import put_way
from allen_bot.zonenav import PATH_DIM
from allen_bot.maptruth import RAYS, put_edge
from allen_bot.memory import split_memory
from allen_bot.menu import decode as decode_menu, holding
from allen_bot.recall import REC_W, RecallTracker, split_rec
from allen_bot.movehold import MoveHold
from allen_bot.reward import V2_ENEMY_OFF
from allen_bot.styles import Styles


class ScriptOpp:
    """D68: a scripted pool member (e.g. 'aimbot:1.0'); the env drives the seat itself, the pool only weights it."""

    def __init__(self, spec: str):
        self.spec = spec
        self.kind, _, sk = spec.partition(":")
        sk, _, how = sk.partition(":")  # D121: 'aimbot:1.0:recall' holds the button to pull its disc back
        if how not in ("", "recall") or (how and float(sk) != 1.0):
            raise ValueError(f"unknown scripted opponent {spec}")
        self.skill, self.recall = float(sk or 1.0), how == "recall"


SELF = "self"  # D142, pool member: a past version of the net in training. The trainer hands out the weights (train_ppo, SelfPlay)


def self_net(sd: dict, obs_dim: int, device="cpu"):
    """A past self: full inputs, and it draws its moves like the learner does instead of always taking the likeliest."""
    from allen_bot.policy import AllenPolicy
    net = AllenPolicy.from_checkpoint({k: torch.as_tensor(v) for k, v in sd.items()}, obs_dim=obs_dim, device=device, actor_only=True)
    net.draws = True
    return net


def pick_selves(n: int, slots: int) -> list[int]:
    """Which of n saved versions (0 = oldest) play: half the slots the newest ones, the rest spread evenly over all before them."""
    new = (slots + 1) // 2
    late = [max(0, n - 1 - i) for i in range(new)]
    return late + [int(round(x)) for x in np.linspace(0, max(0, n - 1 - new), slots - new)]


def bare(ck: str) -> str:
    """The file of a pool member: without "past:", "style:" and its circumstances."""
    return ck.removeprefix("past:").removeprefix("style:").partition("@")[0]


def where_of(ck: str) -> tuple[tuple[str, ...], str]:
    """D216: NET@MAPS@START, "all" and "any" for no limit -> (maps, start), empty for no limit"""
    maps, start = (ck.split("@") + ["", ""])[1:3]
    return tuple(m for m in maps.split(",") if m and m != "all"), "" if start == "any" else start


def pool_member(ck: str, **kw):
    if "@" in ck:
        net = pool_member(ck.partition("@")[0], **kw); net.where = where_of(ck); net.gift = float((ck.split("@") + ["0"] * 3)[3]) / 100; return net  # NET@MAPS@START@GIFT: points its start is worth
    if "obs_dim" in kw:  # the learner's memory (D91) and recall inputs (D119) are not part of its opponents' inputs
        kw["obs_dim"] = split_rec(split_memory(kw["obs_dim"])[0])[0]
    if ck.startswith("aimbot:"):
        return ScriptOpp(ck)
    if ck == "mickbot":  # scripted mickbot seat (allen_bot/mick_pool.py)
        return ScriptOpp("mick:1")
    if ck == "juker":  # scripted bait-and-punish seat (allen_bot/juker.py, driven by mick_pool's driver)
        return ScriptOpp("juker:1")
    if ck == "jukers":  # D225: Juker, every round with another distance that it keeps
        return ScriptOpp("jukers:1")
    if ck.startswith("commit:"):  # whiffing-committer MickBot variants (allen_bot/committers.py)
        return ScriptOpp(ck.replace(":", "_", 1) + ":1")
    if ck.startswith("fighter:"):  # D134: scripted, each its own way to win (allen_bot/fighters.py)
        from allen_bot.fighters import NAMES
        if ck[8:] not in NAMES:
            raise ValueError(f"unknown fighter {ck}; there are {', '.join(NAMES)}")
        return ScriptOpp(f"f_{ck[8:]}:1")
    if ck.startswith("rival:"):  # D146: a submitted bot, for nets that are meant to be overfitted to it (allen_bot/rival.py)
        from allen_bot.rival import entry
        entry(ck[6:])
        return ScriptOpp(f"r_{ck[6:]}:1")
    from allen_bot.policy import AllenPolicy
    past = ck.startswith("past:")  # D156: a saved net that draws its moves like in its own training, instead of always the likeliest
    ck = ck.removeprefix("past:")
    styled = ck.startswith("style:")  # D133: a net that plays a new style every round (allen_bot/styles.py)
    from allen_bot.policy import ckpt_has_rec
    sd = torch.load(ck.removeprefix("style:"), map_location="cpu", weights_only=True)
    if "obs_dim" in kw and ckpt_has_rec(sd):  # D142
        kw["obs_dim"] += REC_W
    net = AllenPolicy.from_checkpoint(sd, actor_only=True, **kw)
    net.styled = styled
    net.draws = past
    return net


class SnapshotPool:
    def __init__(self, policy_template, device, max_size: int = 8, recency: float = 2.0, seed: int = 0):
        self.template = policy_template
        self.device = device
        self.max_size = max_size
        self.recency = recency
        self.nets: list[torch.nn.Module] = []
        self.rng = np.random.default_rng(seed)
        self.fe: FeatureExtractor | None = None
        self._pending: set[int] = set()
        self.mv: MoveHold | None = None
        self.styles: Styles | None = None  # D133
        self.seed = seed
        self.rec: RecallTracker | None = None  # D142: opponents with recall inputs, and which seats hold the throw button
        self.held = np.zeros(0, bool)
        self.mem: dict[int, torch.Tensor] = {}  # D169: memory of the nets with an LSTM, one row per seat, by net (places in the pool shift)
        self.fixed_weights: list[float] | None = None  # PFSP: per-net sampling weights (league)
        # D66 live PFSP: running learner win rate per pool net (EMA over ~window games), weight max(floor, (1-p)^2)
        self.live = False
        self.live_window = 200.0
        self.live_floor = 0.05
        self.p_win: list[float] = []
        self.n_games: list[int] = []
        self.keep = self.keep_as = self.split = None
        # D93: the learner trains on decisions, not rounds. by_time: the weights are shares of time played, so the
        # chance to be drawn is weight / average round length (4 s vs Mick, 20-30 s vs a net that hides).
        self.by_time = False
        self.avg_ticks: list[float] = []
        self.n_timed: list[int] = []
        # D94: an opponent we never beat teaches nothing. With a ramp each member starts out reacting late and gets
        # faster as we win: {member: [delay in ticks, wins, rounds at this delay]}.
        # D156: a big league. Only `active` members play at a time (each worker draws its own few, so small batches don't
        # slow it down); a new few after `active_rounds` rounds.
        self.active = 0
        self.active_rounds = 400
        self._few: np.ndarray | None = None
        self._few_left = 0
        self.mouths = None  # D318
        self.nav, self._later = None, ()  # D286: the navigator of the opponents that have --nav-input; the nets for which the card picks the place (Speed 37)
        self.fe_t: FeatureExtractor | None = None  # D156: opponents with the corrected inputs (--true-inputs) have their own
        self.rec_t: RecallTracker | None = None
        self.live_map = None
        self._kinds: list = []
        self._ahead: np.ndarray | None = None  # act_ahead
        self._which_of, self._which = None, {}  # which
        self._asked: dict | None = None  # cardplay.py: the question of the coming decision, if it was asked ahead
        self._told: tuple = None, ()  # and the answers: (seats, logits), the members they are for
        self.ramp_start = 0
        self.ramp: dict[int, list[int]] = {}

    RAMP_FULL = 0.25  # share of rounds at full speed whatever the ramp says: keeps the logged win rates honest
    RAMP_ROUNDS = 25  # rounds per step
    RAMP_MAX = 30  # half a second

    def round_delay(self, idx: int) -> int:
        """D94: how many ticks late this member acts in the round that starts now (0 = full speed)."""
        if self.ramp_start <= 0:
            return 0
        d = self.ramp.setdefault(idx, [min(self.ramp_start, self.RAMP_MAX), 0, 0])[0]
        return 0 if d == 0 or self.rng.random() < self.RAMP_FULL else d

    def note_ramp(self, idx: int, win: float, delay: int) -> None:
        """D94: win over 60% of a block of slowed rounds -> one tick faster (two over 80%); under 35% -> one tick slower."""
        r = self.ramp.get(idx)
        if r is None or delay != r[0] or delay == 0:
            return
        r[1], r[2] = r[1] + (win > 0.5), r[2] + 1
        if r[2] >= self.RAMP_ROUNDS:
            p = r[1] / r[2]
            step = -2 if p > 0.8 else -1 if p > 0.6 else 1 if p < 0.35 else 0
            r[:] = [int(np.clip(r[0] + step, 0, self.RAMP_MAX)), 0, 0]

    def __len__(self):
        return len(self.nets)

    def add(self, state_dict) -> None:
        net = copy.deepcopy(self.template)
        net.load_state_dict(state_dict)
        self.add_net(net)

    def add_net(self, net) -> None:
        """D50: add an already-built net (pool members may differ in width/depth from the learner)."""
        if not isinstance(net, ScriptOpp):
            if getattr(getattr(net, "actor_enc", None), "mem", 0):
                raise NotImplementedError("a pool opponent with --memory: act_env doesn't track its past frames yet")
            if getattr(net, "menu", False) and getattr(net, "hold", 1) > 1:
                raise NotImplementedError("a pool opponent with --menu and --move-hold: act_env would not hold its moves")
            if getattr(net, "toggle", False):
                raise NotImplementedError("a pool opponent with --throw-toggle: act_env doesn't switch its button")
            if getattr(getattr(net, "actor_enc", None), "label_in", None) is not None:
                raise NotImplementedError("a pool opponent trained with --opp-label: nobody tells it who it plays")
            if getattr(net, "style", 0):
                raise NotImplementedError("a pool opponent trained with --opp-style: nobody tells it how we play")
            if getattr(net, "true", False) and any((getattr(net, "arch", None) or {}).get(k) for k in ("ready", "kill", "fight")):
                raise NotImplementedError("a pool opponent with --ready-inputs, --kill-input or --fight-inputs: act_env knows only --true-inputs")
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            if getattr(net, "press_c", 0.0) > 0:
                net.set_options(press_min=0.0)  # practice only: the match bot ignores it
        self._kinds = []
        self.nets.append(net)
        if len(self.nets) > self.max_size:
            self.nets.pop(1)  # keep the oldest as an anchor, drop the 2nd oldest

    def enable_live(self, init_p: list[float] | None = None, window: float = 200.0, floor: float = 0.05, keep=None, keep_as=None, split=None, groups=None, family=None) -> None:
        """D66: sampling weights follow the learner's CURRENT win rate vs each pool net (updated every game)."""
        n = len(self.nets); self.keep = (int(keep[0]), float(keep[1])) if keep else None; self.keep_as = None if keep_as is None else np.asarray(keep_as, np.float64)
        assert self.keep_as is None or (self.keep and len(self.keep_as) == self.keep[0] and (self.keep_as > 0).all()), "--pool-keep-as: one weight for every one of the N"
        assert self.keep is None or 0 < self.keep[0] < n and 0 < self.keep[1] < 1, "--pool-keep N SHARE: some of the pool, some of the time"
        self.live, self.live_window, self.live_floor = True, float(window), float(floor)
        self.p_win = list(init_p) if init_p is not None and len(init_p) == n else [0.5] * n
        self.n_games = [0] * n
        self.split = None if split is None else tuple(map(float, split))
        if self.split is not None:  # D303
            a, b = map(int, groups)
            assert self.keep is None, "--pool-split and --pool-keep both say how the time is shared"
            assert len(self.split) == 4 and min(self.split) >= 0 and abs(sum(self.split) - 1) < 1e-6, "--pool-split: practice, strong, rest, slipping, together 1"
            assert a >= 0 and b > 0 and a + b <= n, "--pool-groups: how many practice bots and how many strong ones the pool begins with"
            self.groups = [slice(0, a), slice(a, a + b), slice(a + b, n)]
            assert all(s == 0 or g.stop > g.start for s, g in zip(self.split, self.groups)), "--pool-split: a group without bots gets 0"
        self.kin = None  # row 230: how many of its own family sit in the same part of the pool
        if family:
            assert len(family) == n, "--pool-family: one number for every one of the pool"
            cuts = [0, *((g.stop for g in self.groups) if self.split is not None else ([self.keep[0], n] if self.keep else [n]))]
            self.kin = np.concatenate([[float(list(part).count(x)) for x in part] for a, b in zip(cuts, cuts[1:]) for part in [family[a:b]]])
        self.carry_slip()

    SLIP_GAMES, SLIP_GAP, SLIP_FULL, SLIP_FROM = 50, 0.05, 0.3, 60  # D303, simulated: see there

    def carry_slip(self, was=None) -> None:
        """D303: the win rate over the last games and the best one ever, per member; was: from resume.pt. Without it from p_win as it is now"""
        ok = was is not None and len(was[0]) == len(self.p_win)
        self.p_last = list(was[0]) if ok else list(self.p_win)
        self.p_best = list(was[1]) if ok else [p if g >= self.SLIP_FROM else 0.0 for p, g in zip(self.p_win, self.n_games)]
        self.slip = self.slipping()

    def slipping(self) -> list[float]:
        """How far we fell back against each member, beyond what luck does"""
        return [max(0.0, b - q - self.SLIP_GAP) for b, q in zip(self.p_best, self.p_last)]

    def record(self, idx: int, win: float) -> None:
        if not self.live or idx >= len(self.p_win):
            return
        a = 1.0 / min(self.live_window, self.n_games[idx] + 20.0)  # prior of ~20 games at the start
        self.p_win[idx] += a * (float(win) - self.p_win[idx])
        if self.split is not None:
            self.p_last[idx] += (float(win) - self.p_last[idx]) / min(self.SLIP_GAMES, self.n_games[idx] + 20.0)
        self.n_games[idx] += 1
        if self.split is not None:
            if self.n_games[idx] >= self.SLIP_FROM:
                self.p_best[idx] = max(self.p_best[idx], self.p_win[idx])
            self.slip[idx] = max(0.0, self.p_best[idx] - self.p_last[idx] - self.SLIP_GAP)

    def note_ticks(self, idx: int, ticks: float) -> None:
        """D93: running average round length (sim ticks) per pool member, over ~100 rounds; starts at 10 s."""
        while len(self.avg_ticks) <= idx:
            self.avg_ticks.append(600.0)
            self.n_timed.append(0)
        self.avg_ticks[idx] += (max(1.0, float(ticks)) - self.avg_ticks[idx]) / min(100.0, self.n_timed[idx] + 5.0)
        self.n_timed[idx] += 1

    def _per_round(self, w: np.ndarray) -> np.ndarray:
        """Weights -> chance that the next round is against each member."""
        if self.by_time:
            w = w / np.asarray(self.avg_ticks + [600.0] * (len(w) - len(self.avg_ticks)))
        return w / w.sum()

    def live_weights(self) -> np.ndarray:
        p = np.asarray(self.p_win, dtype=np.float64)
        if any(getattr(n, "gift", 0) for n in self.nets):  # D216: losing from a start in which our net loses to itself too is no reason to play it more
            p = np.clip(p + [getattr(n, "gift", 0.0) for n in self.nets], 0.0, 1.0)
        exp = float(os.environ.get("ALLEN_PFSP_EXP", "2"))  # D76: 4 = sharper (AlphaStar-style hard PFSP)
        w = np.maximum(self.live_floor, (1.0 - p) ** exp)
        if self.kin is not None:  # row 230: a family together weighs what its members weigh on average; inside it those we lose to most get more
            w = w / self.kin
        if self.keep:  # D218: the first k members keep their share of the time together, however many bots join behind them
            k, s = self.keep; w = w if self.keep_as is None else np.concatenate([self.keep_as, w[k:]])  # D222: among themselves by fixed weights, however often we beat them
            w = np.concatenate([w[:k] * s / w[:k].sum(), w[k:] * (1 - s) / w[k:].sum()])
        if self.split:  # D303: every group its share, however many bots join one of them
            e = np.asarray(self.slip, np.float64) / (1.0 if self.kin is None else self.kin); used = self.split[3] * min(1.0, e.sum() / self.SLIP_FULL)
            share = [self.split[0], self.split[1] + self.split[3] - used, self.split[2]]
            w = np.concatenate([w[g] * s / w[g].sum() if g.stop > g.start else w[g] for g, s in zip(self.groups, share)])
            if used > 0:
                w = w + used * e / e.sum()
        return w

    def _draw(self, w: np.ndarray, fit: np.ndarray | None = None) -> int:
        """One member by weight; with `active`, only out of the few that play now. fit: D216, 0 for a member that does not play on this map"""
        n = len(w)
        if fit is not None:
            if 0 < self.active < n:
                raise ValueError("--pool-active does not go with members that have their own maps")
            w = w * fit
        if 0 < self.active < n:
            if self._few is None or self._few_left <= 0:
                self._few, self._few_left = self.rng.choice(n, size=self.active, replace=False, p=w / w.sum()), self.active_rounds
            self._few_left -= 1
            few = np.zeros(n)
            few[self._few] = 1.0  # the weights already chose who plays (D243: without by_time they counted twice). Nobody gets more than 1 / active
            w = few
        return int(self.rng.choice(n, p=self._per_round(w)))

    def sample_index(self, fit: np.ndarray | None = None) -> int:
        n = len(self.nets)
        if self.live and len(self.p_win) == n:
            return self._draw(self.live_weights(), fit)
        if self.fixed_weights is not None and len(self.fixed_weights) == n:
            return self._draw(np.asarray(self.fixed_weights, dtype=np.float64) + 1e-6, fit)
        w = np.arange(1, n + 1, dtype=np.float64) ** self.recency
        return int(self.rng.choice(n, p=w / w.sum()))

    def ensure_state(self, N: int) -> None:  # kept for the env's call sites
        pass

    def reset_env(self, e: int) -> None:
        self._pending.add(int(e))

    def which(self, name: str, arch: bool = False) -> np.ndarray:
        """Per net: does it have this (in its `arch`)? Asked a dozen times a decision, of up to 90 nets that stay as they are (Speed 33)"""
        if self._which_of != self.nets:
            self._which_of, self._which = list(self.nets), {}
        if (name, arch) not in self._which:
            self._which[name, arch] = np.array([bool((getattr(n, "arch", None) or {}).get(name) if arch else getattr(n, name, False)) for n in self.nets])
        return self._which[name, arch]

    def ask_card(self, env, box: dict, nets: set) -> None:
        """cardplay.py: the question of the decision that comes, written down for the graphics card. nets: the members it answers for."""
        box["net"][:], box["new"][:] = -1, False
        if "foe_spots" in box:
            box["foe_spots"][:, -1] = 0.0
        if not env.is_snap.any():  # then act_env is not asked either
            return
        self._later = nets if "foe_spots" in box else ()
        self._asked = q = self._ask(env)
        self._later = ()
        if self.nav is not None and self.nav.open is not None:
            self.nav.ask(box["foe_spots"])
            self._picked = box["foe_pick"]
        on = np.isin(q["idx"], list(nets))
        r = q["rows"][on]
        box["net"][r], box["new"][:] = q["idx"][on], q["reset"].reshape(-1)
        if len(r):
            d = min(box["x"].shape[1], q["feat"].shape[1])
            box["x"][r, :d] = q["feat"][r, :d]
        self._told = box.get("opp"), nets

    @torch.no_grad()
    def act_ahead(self, env) -> None:
        """What act_env will be asked next, worked out now: the card is busy with our net's answer meanwhile"""
        if self._asked is not None:
            self._ahead = self.act_env(env)

    def _ask(self, env) -> dict:
        """What the nets have to know for this decision. Moves the histories on: once per decision."""
        N, L = env.N, env.L
        K = max(1, env.active_players - L)  # D156: only the seats that play (was all five)
        if self.fe is None or self.fe.M != N * K:
            self.fe = FeatureExtractor(num_agents=N * K, frame_skip=env.frame_skip,
                                       oob=bool(env.fe is not None and env.fe.oob))
            fastinputs.attach(self.fe, walls=env.arena_walls)
            self._pending = set(range(N))
        reset = np.zeros((N, K), dtype=bool)
        for e in self._pending:
            reset[e] = True
        self._pending.clear()
        if self.mv is None or len(self.mv.left) != N * K:
            self.mv = MoveHold(N * K, 1)
        self.mv.reset(reset.reshape(-1))
        styled = self.which("styled")
        if styled.any():  # D133
            if self.styles is None or self.styles.m != N * K:
                self.styles = Styles(N * K, seed=self.seed + 7919)
            if reset.any():
                self.styles.draw(np.nonzero(reset.reshape(-1))[0])
        snap = env.is_snap[:, L:L + K] & env.seat_alive[:, L:L + K]
        is_true = self.which("true")
        tru = is_true[np.clip(env.snap_idx[:, L:L + K], 0, len(self.nets) - 1)] & snap  # D156
        ai = np.repeat(env.get_arena_indices(), K, axis=0)
        raw = env.obs[:, L:L + K].reshape(-1, env.raw_obs_dim)
        feat = np.zeros((N * K, self.fe.total_dim), np.float32) if is_true.all() else self.fe.transform(
            raw,
            env.arena_wh[ai],
            alive_mask=(snap & ~tru).reshape(-1),
            reset_mask=reset.reshape(-1),
            arena_walls=env.arena_walls,
            arena_indices=ai,
            arena_centers=env.arena_centers[ai],
            oob_side=env.oob_side[:, L:L + K].reshape(N * K, -1),
        )
        own = feat.shape[1]  # the part the two kinds of inputs differ in; the pictures and the route after it are the same
        told = self.which("map", arch=True)  # D243
        told = tru.reshape(-1) & told[np.clip(env.snap_idx[:, L:L + K], 0, len(self.nets) - 1)].reshape(-1)
        if getattr(env, "mapgrid", None) is not None:  # D51
            feat = np.concatenate([feat, env.grid_for(L, L + K, snap.reshape(-1), *([told] if told.any() else []))], -1)
        if getattr(env, "zonenav", None) is not None and getattr(env, "path_feats", False):  # D58
            feat = np.concatenate([feat, env.path_for(L, L + K, snap.reshape(-1), *([told] if told.any() else []))[0]], -1)
        base = feat.shape[1]
        if any(getattr(n, "obs_dim", base) > base for n in self.nets):  # D142
            if self.rec is None or self.rec.M != N * K:
                self.rec, self.held = fastinputs.attach_recall(RecallTracker(N * K, env.frame_skip / 60.0)), np.zeros(N * K, bool)
            self.rec.reset(reset.reshape(-1))
            self.held[reset.reshape(-1)] = False
            feat = np.concatenate([feat, self.rec.update(raw, self.held, env.arena_wh[ai], snap.reshape(-1))], -1)
        if is_true.any():
            see = self._true_inputs(env, feat, own, base, raw, ai, tru.reshape(-1), reset.reshape(-1), L, K, told)
            raw = raw if see is None else see.raw(raw)  # the moves are angles from the line to the enemy
        rows = np.nonzero(snap.reshape(-1))[0]
        return dict(feat=feat, base=base, raw=raw, ai=ai, reset=reset, styled=styled, rows=rows, idx=env.snap_idx[:, L:L + K].reshape(-1)[rows])

    def _together(self, feat, base, rows, idx) -> tuple:
        """Speed 28: the nets that can be asked side by side on this CPU (fastnet.together) -> (seats, logits) like the card's answer, and which nets that are"""
        if os.environ.get("ALLEN_TOGETHER", "1") == "0":
            return None, ()
        from allen_bot.fastnet import company, together
        kinds: dict = {}
        for k in np.unique(idx):
            n = self.nets[k]
            if not getattr(n, "styled", False) and (c := company(n) if hasattr(n, "actor_heads") else None) is not None:
                kinds.setdefault(c, []).append(int(k))
        if not kinds:
            return None, ()
        told = np.zeros((len(feat), max(sum(c[0]) for c in kinds)), np.float32)
        for c, ks in kinds.items():
            at = np.flatnonzero(np.isin(idx, ks))
            at = at[np.argsort(idx[at], kind="stable")]
            r, nets = rows[at], [self.nets[k] for k in ks]
            o = np.ascontiguousarray(feat[r] if nets[0].obs_dim > base else feat[r, :base], np.float32)
            z = together(nets, o, np.cumsum(np.bincount(idx[at], minlength=ks[-1] + 1)[ks]).tolist(), [self.mem[id(n)].numpy() if n.lstm else None for n in nets], r)
            told[r, :z.shape[1]] = z  # fewer than the heads say with --two-step (cardplay.widths)
        return told, {k for ks in kinds.values() for k in ks}

    def _all_at_once(self, env, feat, raw, ai, rows, idx, told, by_card, sub) -> set:
        """What the loop in act_env does for the nets the card answered and that play from the menu, two dozen of them in one go. The same dice: a net that draws takes
        them for all its heads, net after net, although only the first head counts with the menu. -> the nets that are done"""
        kind = self._kinds
        if len(kind) != len(self.nets):
            wide = lambda n: tuple(widths(n))
            self._kinds = kind = [wide(n) if hasattr(n, "actor_heads") and getattr(n, "menu", False) else None for n in self.nets]
        here = np.unique(idx)
        ours = [k for k in here if k in by_card and kind[k]]
        if not ours or len({kind[k] for k in ours}) > 1 or any(getattr(self.nets[k], "draws", False) for k in here if k not in ours):
            return set()
        w, W = kind[ours[0]][0], sum(kind[ours[0]])
        at = np.flatnonzero(np.isin(idx, ours))
        at = at[np.argsort(idx[at], kind="stable")]
        r, k = rows[at], idx[at]
        lg = told[r, :w].copy()
        dice = self.which("draws")[k]
        if dice.any():
            kd = k[dice]
            n = np.bincount(kd)
            first = np.cumsum(n) - n  # rows before this net's
            start = first[kd] * W + (np.arange(len(kd)) - first[kd]) * w
            lg[dice] += self.rng.gumbel(size=len(kd) * W)[start[:, None] + np.arange(w)].astype(np.float32)
        e = raw[r, V2_ENEMY_OFF:V2_ENEMY_OFF + 5]
        sub[:, r], held = decode_menu(lg.argmax(-1), e[:, :2] * env.arena_wh[ai[r]] * (e[:, 4:5] > 0.5), env.frame_skip, holding(feat[r])[0])
        if self.rec is not None:
            self.held[r] = held
        return set(ours)

    @torch.no_grad()
    def act_env(self, env) -> np.ndarray:
        """(ticks, N, 6, 5) sim actions for every snapshot-driven seat of `env` (other rows are zeros). Greedy, except past selves."""
        if self._ahead is not None:
            out, self._ahead = self._ahead, None
            return out
        N, L = env.N, env.L
        K = max(1, env.active_players - L)
        q, self._asked = self._asked or self._ask(env), None
        feat, base, raw, ai, reset, styled, rows, idx = (q[k] for k in ("feat", "base", "raw", "ai", "reset", "styled", "rows", "idx"))
        told, by_card = self._told
        self._told = None, ()
        if self.nav is not None and self.nav.open is not None:
            self.nav.told(self._picked, feat)
        self.mem = {id(n): self.mem.get(id(n)) for n in self.nets if getattr(n, "lstm", 0)}
        over = reset.any()
        for k, n in enumerate(self.nets):  # D169: a new round forgets
            if getattr(n, "lstm", 0) and k not in by_card:
                if self.mem[id(n)] is None or self.mem[id(n)].shape != (2, N * K, n.mem_w):
                    self.mem[id(n)] = torch.zeros(2, N * K, n.mem_w, device=self.device)
                elif over:
                    self.mem[id(n)][:, torch.as_tensor(reset.reshape(-1), device=self.device)] = 0.0
        if not by_card:
            told, by_card = self._together(feat, base, rows, idx)
        out = np.zeros((env.frame_skip, N, 6, 5), np.float32)
        sub = np.zeros((env.frame_skip, N * K, 5), np.float32)
        done = self._all_at_once(env, feat, raw, ai, rows, idx, told, by_card, sub) if by_card else ()
        for k in np.unique(idx):
            if k in done:
                continue
            r = rows[idx == k]
            net = self.nets[k]
            if k not in by_card:
                x = torch.as_tensor(feat[r] if getattr(net, "obs_dim", base) > base else feat[r, :base], device=self.device)
            if k in by_card:  # cardplay.py
                w = widths(net)
                logits = list(torch.from_numpy(told[r, :sum(w)]).split(w, -1))
            elif getattr(net, "lstm", 0):  # D169
                i = torch.as_tensor(r, device=self.device)
                logits, self.mem[id(net)][:, i] = net.step(x, self.mem[id(net)][:, i])
            else:
                logits = net.actor_logits(x)
            if getattr(net, "draws", False):
                logits = [lg + torch.as_tensor(self.rng.gumbel(size=tuple(lg.shape)), dtype=lg.dtype, device=lg.device) for lg in logits]
            a = torch.stack([lg.argmax(-1) for lg in logits], -1).cpu().numpy()
            if getattr(net, "menu", False):  # D142
                e = raw[r, V2_ENEMY_OFF:V2_ENEMY_OFF + 5]
                sub[:, r], held = decode_menu(a[:, 0], e[:, :2] * env.arena_wh[ai[r]] * (e[:, 4:5] > 0.5), env.frame_skip, holding(feat[r])[0])
                if self.rec is not None:
                    self.held[r] = held
                continue
            if styled[k]:
                a = self._styled(env, r, a, logits, L, K)
            self.mv.hold = getattr(self.nets[k], "hold", 1)  # D88: opponents walk the way they were trained to
            a[:, 0], _ = self.mv.apply(a[:, 0], r)
            sub[:, r] = decode_actions(a)
            if self.rec is not None:
                self.held[r] = a[:, 1] > 0
        out[:, :, L:L + K] = sub.reshape(-1, N, K, 5)
        return out

    def _true_inputs(self, env, feat, own, base, raw, ai, tru, reset, L, K, mapped=None):
        """D156: overwrite the rows of opponents trained with --true-inputs, the way AllenVecEnv._refresh_features makes them. -> beyond.Look, who is seen through a portal, or None"""
        M = len(raw)
        if self.fe_t is None or self.fe_t.M != M:
            from allen_bot.livemap import LiveMap
            self.fe_t = FeatureExtractor(num_agents=M, frame_skip=env.frame_skip, oob=self.fe.oob, fix=True)
            from allen_bot.fastpath import attach
            self.live_map = attach(LiveMap(env.arena_infos, M))
            self.rec_t = RecallTracker(M, env.frame_skip / 60.0)
            fastinputs.attach(self.fe_t, self.rec_t, self.live_map)
            reset = np.ones(M, bool)
        mw, _, pb = (np.repeat(np.asarray(x), K, axis=0) for x in env.vec.get_map_dynamic())
        self.rec_t.reset(reset)
        at = np.clip(env.snap_idx[:, L:L + K], 0, len(self.nets) - 1).reshape(-1)  # which net sits there
        q = np.nonzero(mapped)[0] if mapped is not None else ()  # D243
        if len(q):
            raw = raw.copy()
            raw[q, RAYS] = env.seen_rays()[:, L:L + K].reshape(M, -1)[q]
        f = self.fe_t.transform(raw, env.arena_wh[ai], alive_mask=tru, reset_mask=reset, arena_walls=self.live_map.sync(ai, mw, pb),
                                arena_indices=np.arange(M), arena_centers=env.arena_centers[ai], oob_side=env.oob_side[:, L:L + K].reshape(M, -1),
                                recall=self.rec_t, held=self.held, dash_clock=tru & self.which("clock", arch=True)[at], true_clocks=mapped)
        if len(q):
            f[q] = put_edge(f[q], raw[q], env.oob_side[:, L:L + K].reshape(M, -1)[q], env.arena_wh[ai[q]])
        wy = self.which("way", arch=True)  # D270
        if wy.any():
            q = np.nonzero(tru & wy[at])[0]
            f[q] = put_way(f[q], raw[q], env.zonenav, ai[q], self.live_map, q, env.arena_wh[ai[q]], env.arena_centers[ai[q]], pb[q], mw[q])
        told = self.which("seat", arch=True)  # D237
        if told.any():
            q = np.nonzero(tru & told[at])[0]
            f[q] = put_seat(f[q], raw[q], None, np.repeat(env.seat_flip, K)[q])
        pu = self.which("push", arch=True)  # D262
        if pu.any():
            q = np.nonzero(tru & pu[at])[0]
            f[q] = put_push(f[q], raw[q], env.oob_side[:, L:L + K].reshape(M, -1)[q], self.live_map, q, env.arena_wh[ai[q]], env.arena_centers[ai[q]], env.free_border[ai[q]])
        fo, see = self.which("foe", arch=True), None  # D318
        if fo.any():
            if self.mouths is None or self.mouths[0] is not env.arena_infos:
                from allen_bot.beyond import mouths
                self.mouths = env.arena_infos, mouths(env.arena_infos)
            from allen_bot.beyond import look
            see = look(self.mouths[1], raw, ai, env.arena_wh[ai], env.arena_centers[ai], self.live_map, np.arange(M), tru & fo[at], wy[at])
        eg = self.which("edge", arch=True)  # D264
        if eg.any():
            q = np.nonzero(tru & eg[at])[0]
            f[q] = put_edges(f[q], (raw if see is None else see.raw(raw))[q], env.oob_side[:, L:L + K].reshape(M, -1)[q], self.live_map, q, env.arena_wh[ai[q]], env.arena_centers[ai[q]], env.free_border[ai[q]])
        ix = self.which("index", arch=True)  # D308
        if ix.any():
            q = np.nonzero(tru & ix[at])[0]
            f[q, INDEX_AT:INDEX_AT + INDEX_W] = env.index_rows[ai[q]]
        ch = self.which("change", arch=True)  # row 228
        if ch.any():
            q = np.nonzero(tru & ch[at])[0]
            f[q] = put_change(f[q], np.repeat(env.vec.get_map_moving(), K)[q])
        sh = self.which("shield", arch=True)  # D240
        if sh.any():
            q = np.nonzero(tru & sh[at])[0]
            f[q] = put_shield(f[q], raw[q], np.repeat(env.vec.get_shields(), K, axis=0)[q])
        feat[tru, :own] = f[tru]
        ro = self.which("route", arch=True)  # D272
        if ro.any():
            q = np.nonzero(tru & ro[at])[0]
            feat[q, base - PATH_DIM:base] = put_route(feat[q, base - PATH_DIM:base], env.raw277[:, L:L + K].reshape(M, -1)[q], env.zonenav, ai[q], self.live_map, q, pb[q], mw[q])
        if feat.shape[1] > base:
            feat[tru, base:] = self.fe_t.rec_out[tru]
        led = self.which("nav", arch=True)  # D286, last: the router reads all the others
        if led.any():
            if self.nav is None or self.nav.goals.M != M:
                from allen_bot.navigator import Navigator
                self.nav, reset = Navigator(env.arena_infos, M), np.ones(M, bool)
            self.nav.put(feat, tru & led[at], ai, env.arena_wh[ai], env.arena_centers[ai], env.oob_side[:, L:L + K].reshape(M, -1), (mw, _, pb), reset, self.live_map,
                         bool(self._later) and bool(np.isin(at[tru & led[at]], list(self._later)).all()), see)
        elif see is not None:
            see.put(feat)
        return see

    def _styled(self, env, r: np.ndarray, a: np.ndarray, logits: list, L: int, K: int) -> np.ndarray:
        """D133: the net's choices a (n, 4) for rows r, played in each row's style of this round."""
        st, e, s = self.styles, r // K, r % K + L
        T = st.temps(r)
        hot = np.nonzero(T > 0)[0]
        if len(hot):
            z = [lg.cpu().numpy()[hot] / T[hot, None] for lg in logits]
            a[hot] = np.stack([(q + st.rng.gumbel(size=q.shape)).argmax(-1) for q in z], -1)
        wh = env.arena_wh[env.get_arena_indices()[e]] * 0.5
        return st.apply(r, a, env.obs[e, s, :2] * wh, env.obs[e, 0, :2] * wh, env.obs[e, s, 6] > 0.5, env.alive[e, 0])
