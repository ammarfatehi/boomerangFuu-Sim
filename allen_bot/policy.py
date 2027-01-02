"""allen-bot policy network (private policy branch, obs v2 MLP + 4-frame stack + engineered features).

Supports:
  - Stacked + engineered feature layout from `allen_bot.features` (`obs_dim == TOTAL_FEAT_DIM`, default)
  - Raw obs v2 layout (`obs_dim == 269`) for ablations/tests

No LSTM (D25): 4-frame stack + ID-aligned opponent/disc history + engineered features make the
policy pure feed-forward MLP with shared per-entity encoders (opponents, discs) + masked mean/max
pooling + nearest-slot embeddings -> trunk MLP(256->256).

Actor and critic use separate encoders/trunks so extra critic epochs never perturb actor logits,
and to prepare cleanly for the privileged critic (step 5).
Heads: MultiDiscrete [17, 2, 2, 2] logits + scalar value.
"""

from __future__ import annotations

import functools
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from allen_bot.env import ACTION_NVEC, OBS_DIM_V2
from allen_bot.mapgrid import FAR_N, N_CH, NEAR_N
from allen_bot.features import (
    DISC_BASE_W,
    DISC_ENG_W,
    DISC_FEAT_DIM,
    DISC_HIST_W,
    DISC_SLICE_END,
    DISC_SLICE_START,
    LABEL_DIM,
    LABEL_START,
    OPP_BASE_W,
    OPP_ENG_W,
    OPP_FEAT_DIM,
    OPP_HIST_W,
    OPP_TRACK_W,
    OPP_SLICE_END,
    OPP_SLICE_START,
    SELF_ENV_DIM,
    TOTAL_FEAT_DIM,
    TOTAL_FEAT_DIM_OOB,
    TOTAL_FEAT_DIM_GRID,
    TOTAL_FEAT_DIM_PATH,
    PATH_START,
    PATH_DIM,
    GRID_START,
    OOB_SELF_W,
    OOB_OPP_W,
    OOB_SELF_START,
    OOB_OPP_START,
)
from allen_bot import metal_pictures
from allen_bot.memory import MEM_W, split_memory
from allen_bot.goals import N_GOALS, block as block_goals
from allen_bot.stylein import STYLE_W, mix_heads, style_of
from allen_bot.edges import EDGE_W, edges_of
from allen_bot.navigator import NAV_W, nav_of
from allen_bot.mapindex import INDEX_W, index_of
from allen_bot.mapchange import CHANGE_W, change_of
from allen_bot.menu import CHARGE_I, GROUPS, MENU_NVEC, N_MOVES, two_step, walked_on, AIM_W, REL_W, aim_inputs, block, holding, keep_or_stop, ckpt_has_menu, ckpt_has_rel, rel_inputs
from allen_bot.recall import DASH_W, GOAL_W, REC_DISC, REC_ME, REC_OPP, REC_W, SEER_W, split_rec
from allen_bot.privileged import (
    PRIV_DISC_DIM,
    PRIV_DISC_END,
    PRIV_DISC_START,
    PRIV_OPP_DIM,
    PRIV_OPP_END,
    PRIV_OPP_START,
    PRIV_SELF_DIM,
    PRIV_TOTAL_DIM,
)

N_OPP, OPP_RAW_W, OPP_RAW_FEAT_W = 5, 15, 14
N_DISC, DISC_RAW_W, DISC_RAW_FEAT_W = 12, 12, 10
SELF_RAW_W = 13
ENV_RAW_W = 36
EMB = 64
HIDDEN = 256
NEAR_OPP, NEAR_DISC = 2, 3
SELF_W = 128
DEPTH = 2


@functools.lru_cache(None)
def _draw():
    try:
        from bfu_sim._sim_core import allen_draw
    except ImportError:
        return None
    return allen_draw if os.environ.get("ALLEN_DRAW", "1") != "0" else None


def draw(logits: list[torch.Tensor]) -> np.ndarray:
    """torch.distributions.Categorical(logits=x).sample() of every head, side by side: without the checks and objects around them.
    In Rust where it is there (Speed 47): the same odds, but one die a row, where torch rolls one for every move of the table. ALLEN_DRAW=0: torch's dice, for comparing bit for bit."""
    out = np.empty((len(logits[0]), len(logits)), np.int64); rust = _draw()
    for j, x in enumerate(logits):
        if rust is not None and x.dtype is torch.float32 and x.device.type == "cpu":
            out[:, j] = rust(np.ascontiguousarray(x.detach().numpy()), torch.rand(len(x), dtype=torch.float64).numpy())
            continue
        p = torch.ones_like(x) if x.shape[1] == 1 else torch.softmax(x - x.logsumexp(-1, keepdim=True), -1)
        out[:, j] = torch.multinomial(p, 1, True)[:, 0].numpy()
    return out


class _ClampIn(torch.autograd.Function):
    """D117: clamp to [-c, c]. Outside, only gradients that lead back in are passed on, so a score neither runs away
    further nor gets stuck out there (a plain clamp has no gradient outside at all)."""

    @staticmethod
    def forward(ctx, x, c):
        ctx.save_for_backward(x)
        ctx.c = c
        return x.clamp(-c, c)  # c: a number, or one per row

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        out = ((x > ctx.c) & (g < 0)) | ((x < -ctx.c) & (g > 0))  # descent moves x against g
        return g.masked_fill(out, 0.0), None


def charge_floor(logits: torch.Tensor, obs: torch.Tensor, c: float) -> torch.Tensor:
    """D170, the menu's version of the minimum chance: not charging yet and charging is open -> its odds against the rest are at least exp(-c)."""
    mine = logits[:, CHARGE_I]
    rest = torch.cat([logits[:, :CHARGE_I], logits[:, CHARGE_I + 1:]], -1).logsumexp(-1)
    on = (mine > -1e6) & (rest > -1e6) & ~holding(obs)[0]
    new = torch.where(on, rest + _ClampIn.apply(mine - rest, c), mine)
    return torch.cat([logits[:, :CHARGE_I], new[:, None], logits[:, CHARGE_I + 1:]], -1)


def force_press(logits: list[torch.Tensor], press: torch.Tensor) -> list[torch.Tensor]:
    """D118: per row, dash and slash keep at least chance press (B,) of being pressed, and of not being pressed; 0 = as they are."""
    c = torch.log((1.0 - press) / press)  # press 0 -> inf: no bound
    out = list(logits)
    for k in (2, 3):
        gap = _ClampIn.apply(out[k][:, 1] - out[k][:, 0], c)
        out[k] = torch.stack([torch.zeros_like(gap), gap], -1)
    return out


class NormLinear(nn.Linear):
    """D116: a Linear whose output is brought to mean 0 and size 1 for every row (LayerNorm without weights of its own),
    so the hidden layers cannot grow with training. The numpy bot does the same (submission_v2)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.layer_norm(super().forward(x), (self.out_features,))


class ScaledLinear(nn.Linear):
    """D152: a first layer that sees every input with mean 0 and spread 1. The numbers are fixed (measured beforehand, `measure_input_scales`),
    so nothing drifts between playing and learning; `export` folds them into the weights and the match bot needs no change."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward((x - self.in_mu) / self.in_sd)


FIRST_LAYERS = [f"{e}.{l}" for e in ("actor_enc", "critic_enc") for l in ("self_enc.0", "opp_enc.net.0", "disc_enc.net.0")]
SCALE_FLOOR = 0.1  # an input that hardly moves is not blown up more than ten times


def measure_input_scales(policy: "AllenPolicy", batches) -> dict[str, np.ndarray]:
    """Mean and spread of what goes into each first layer while `policy` looks at `batches` of (obs, priv); enemies and discs only where one is.
    An input that never changes keeps mean 0, spread 1."""
    got: dict[str, list] = {n: [] for n in FIRST_LAYERS}
    alive = {"opp_enc.net.0": 4, "disc_enc.net.0": 6}  # the column that says somebody / something is in this slot

    def hook(n):
        def f(_m, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1])
            c = next((v for k, v in alive.items() if n.endswith(k)), None)
            got[n].append(x if c is None else x[x[:, c] > 0.5])
        return f
    if getattr(policy, "mem_w", 0):
        raise ValueError("--norm-inputs is not measured for a net with a memory (--lstm)")
    hs = [policy.get_submodule(n).register_forward_pre_hook(hook(n)) for n in FIRST_LAYERS]
    with torch.no_grad():
        for obs, priv in batches:
            policy.actor_logits(obs)
            policy.get_value(obs, priv)
    for h in hs:
        h.remove()
    out = {}
    for n, xs in got.items():
        x = torch.cat(xs).double()
        mu, sd = x.mean(0), x.std(0)
        still = sd < 1e-6
        out[n + ".in_mu"] = torch.where(still, 0.0, mu).float().numpy()
        out[n + ".in_sd"] = torch.where(still, 1.0, sd.clamp(min=SCALE_FLOOR)).float().numpy()
    return out


def fold_input_scales(sd: dict) -> dict:
    """The same net without ScaledLinear: W (x - mu) / sd + b = (W / sd) x + (b - W mu / sd)."""
    sd = dict(sd)
    for k in [k for k in sd if k.endswith(".in_mu")]:
        n = k[: -len(".in_mu")]
        mu, s = sd.pop(k), sd.pop(n + ".in_sd")
        w = sd[n + ".weight"] / s
        sd[n + ".weight"], sd[n + ".bias"] = w, sd[n + ".bias"] - w @ mu
    return sd


def make_trunk(i: int, hidden: int, depth: int) -> nn.Sequential:
    """depth x (Linear, GELU); keys trunk.0, trunk.2, ... so depth-2 checkpoints load unchanged (D50)."""
    mods: list[nn.Module] = []
    for d in range(depth):
        mods += [layer(i if d == 0 else hidden, hidden), nn.GELU()]
    return nn.Sequential(*mods)


class Res(nn.Module):
    """D235: a residual block behind the trunk, x + b(relu(a(norm(x)))), as in SimBa (Lee et al. 2024, arXiv 2410.09754). b starts at zero, so a net that gets one plays on as before."""

    def __init__(self, h: int, wide: int = 4):
        super().__init__()
        self.norm, self.a, self.b = nn.LayerNorm(h), layer(h, wide * h), nn.Linear(wide * h, h)
        nn.init.zeros_(self.b.weight), nn.init.zeros_(self.b.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.b(F.relu(self.a(self.norm(x))))


class GridEncoder(nn.Module):
    """D51: near (5x15x15) + far (5x11x11) egocentric grids -> conv, conv/2, flatten, linear."""
    quick = None  # beside.quick: both pairs of layers in large steps, for a net that learns on the processor

    def __init__(self, out_near: int = 128, out_far: int = 64, small: bool = False):
        super().__init__()
        if small:  # D85 critic-only: both convs stride 2 and half the channels (~10x fewer multiplies), same output size
            self.near = nn.Sequential(nn.Conv2d(N_CH, 8, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU())
            self.far = nn.Sequential(nn.Conv2d(N_CH, 8, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU())
            self.near_fc = nn.Sequential(layer(16 * 4 * 4, out_near), nn.ReLU())
            self.far_fc = nn.Sequential(layer(16 * 3 * 3, out_far), nn.ReLU())
            self.out_dim = out_near + out_far
            return
        # ReLU (not GELU) in this branch: exact-erf GELU on ~8k conv activations costs ~0.4 ms in the numpy submission
        self.near = nn.Sequential(nn.Conv2d(N_CH, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU())
        self.far = nn.Sequential(nn.Conv2d(N_CH, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU())
        self.near_fc = nn.Sequential(layer(32 * 8 * 8, out_near), nn.ReLU())
        self.far_fc = nn.Sequential(layer(32 * 6 * 6, out_far), nn.ReLU())
        self.out_dim = out_near + out_far

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        B = g.shape[0]
        nn_ = N_CH * NEAR_N * NEAR_N
        # copied out of the long rows first: over a view with gaps the backward pass of a convolution takes four times as long on Apple's chip. This is faster than the
        # channels_last layout that got around it before (D85): 30 against 45 ms for the actor's trunk (Speed 8)
        n = g[:, :nn_].contiguous().reshape(B, N_CH, NEAR_N, NEAR_N)
        f = g[:, nn_:].contiguous().reshape(B, N_CH, FAR_N, FAR_N)
        two = lambda net, x: metal_pictures.run(net, x) if metal_pictures.fits(net, x) else net(x)  # Speed 31: both layers as one job on Apple's chip
        near, far = (q(x) for q, x in zip(self.quick, (n, f))) if self.quick else (two(self.near, n), two(self.far, f))
        return torch.cat([self.near_fc(near.flatten(1)), self.far_fc(far.flatten(1))], -1)


GRID_DIM_ = PATH_START - GRID_START
GRID_EMB_DIM = 128 + 64  # GridEncoder.out_dim


TOGGLE_PRIOR = (-1.1, -1.1)  # D119 --throw-toggle: a fresh net switches the button 25% of the time: charges as often as a hold net (2%/10% threw 13x less)


def ckpt_has_rec(sd: dict) -> bool:
    """D119: does this checkpoint read the button and recall inputs (allen_bot.recall)?"""
    k = "actor_enc.self_enc.0.weight"
    return k in sd and sd[k].shape[1] == SELF_ENV_DIM + OOB_SELF_W + REC_ME


def ckpt_has_toggle(sd: dict) -> bool:
    """D119: is its throw output "switch the button" instead of "hold it"?"""
    return "actor_enc.throw_toggle" in sd


def ckpt_has_true(sd: dict) -> bool:
    """D148: was it trained on the corrected inputs (inputfix.py)?"""
    return "actor_enc.true_inputs" in sd


def ckpt_has_ready(sd: dict) -> bool:
    """D150: is it told whether a slash / a throw pressed now goes off at once (features.READY_AT)?"""
    return "actor_enc.ready_inputs" in sd


def ckpt_has_fight(sd: dict) -> bool:
    """D153: has it the stun clocks and the enemy's side of the fight (features.FIGHT_AT)?"""
    return "actor_enc.fight_inputs" in sd


def ckpt_has_seat(sd: dict) -> bool:
    """D237: is it told whether it moves before the enemy or after him (features.SEAT_AT)?"""
    return "actor_enc.seat_input" in sd


def ckpt_has_clock(sd: dict) -> bool:
    """D239: does it know the dash clocks as the game runs them (FeatureExtractor.transform, dash_clock)?"""
    return "actor_enc.dash_clock" in sd


def ckpt_has_route(sd: dict) -> bool:
    """D272: do the arrow to the enemy and the navigator only lead where its body fits (bodyroute.py)?"""
    return "actor_enc.body_route" in sd


def ckpt_has_foe(sd: dict) -> bool:
    """D318: does it see enemies and discs through a portal where they seem to be (beyond.py)?"""
    return "actor_enc.portal_foe" in sd


def ckpt_has_way(sd: dict) -> bool:
    """D270: is the direction to its own disc the way to walk there (discway.py)?"""
    return "actor_enc.disc_way" in sd


def ckpt_has_map(sd: dict) -> bool:
    """D243: does it see where the map really ends (maptruth.py)?"""
    return "actor_enc.map_truth" in sd


def ckpt_has_push(sd: dict) -> bool:
    """D262: is it told who is thrown into water or over the border if we clash (pushes.py)?"""
    return "actor_enc.push_input" in sd


def ckpt_has_nav(sd: dict) -> bool:
    """D286: is it told which way the navigator leads (navigator.py)?"""
    return "actor_enc.nav_input" in sd


def ckpt_has_index(sd: dict) -> bool:
    """D308: is it told which map this is (mapindex.py)?"""
    return "actor_enc.map_input" in sd


def ckpt_has_change(sd: dict) -> bool:
    """Row 228: is it told that the walls are moving (mapchange.py)?"""
    return "actor_enc.change_input" in sd


def ckpt_has_edge(sd: dict) -> bool:
    """D264: is it told where each dash lands and how near a drop it comes (edges.py)?"""
    return "actor_enc.edge_input" in sd


def ckpt_has_shield(sd: dict) -> bool:
    """D240: is it told who has a shield (features.put_shield)?"""
    return "actor_enc.shield_input" in sd


def ckpt_has_dash(sd: dict) -> bool:
    """D175: does it see where each dash would end (dashahead.py)?"""
    return "actor_enc.dash_ahead" in sd


def ckpt_has_goals(sd: dict) -> bool:
    """D177: does it choose where to walk (goals.py)?"""
    return "actor_enc.goals" in sd


def ckpt_lstm(sd: dict) -> int:
    """D158: width of its LSTM, 0 = none."""
    k = "actor_enc.core.out.weight"
    return int(sd[k].shape[1]) if k in sd else 0


def ckpt_has_kill(sd: dict) -> bool:
    """D151: is it told the chance that a slash now kills (features.KILL_AT)?"""
    return "actor_enc.kill_input" in sd


def _own_inputs(sd: dict) -> int:
    """How many of the inputs of the actor's trunk are made in the actor itself."""
    return REL_W * ckpt_has_rel(sd) + AIM_W * ("actor_enc.aim_lock" in sd) + DASH_W * ckpt_has_dash(sd) + GOAL_W * ckpt_has_goals(sd) + SEER_W * ("actor_enc.seer.b0" in sd) + STYLE_W * ("actor_enc.style_gate.weight" in sd) + EDGE_W * ckpt_has_edge(sd) + NAV_W * ckpt_has_nav(sd) + INDEX_W * ckpt_has_index(sd) + CHANGE_W * ckpt_has_change(sd)


def ckpt_has_path(sd_or_path) -> bool:
    """D58: does this checkpoint take the route-to-zone vector (trunk input 4 wider than a grid net)?"""
    sd = torch.load(sd_or_path, map_location="cpu", weights_only=True) if isinstance(sd_or_path, str) else sd_or_path
    if not ckpt_has_grid(sd):
        return False
    a = arch_from_state_dict(sd)
    base = a["self_w"] + 4 * a["emb"] + a["emb"] * (NEAR_OPP + NEAR_DISC) + GridEncoder().out_dim
    base += _own_inputs(sd)
    return int(sd["actor_enc.trunk.0.weight"].shape[1]) in (base + 4, base + PATH_DIM)  # D61: 4 = zone-only D58/D60


def ckpt_obs_dim(sd_or_path) -> int:
    """Feature width a checkpoint expects (oob / grid / path)."""
    sd = torch.load(sd_or_path, map_location="cpu", weights_only=True) if isinstance(sd_or_path, str) else sd_or_path
    if ckpt_has_path(sd):
        return TOTAL_FEAT_DIM_PATH + MEM_W * ckpt_memory(sd) + REC_W * ckpt_has_rec(sd) + DASH_W * ckpt_has_dash(sd) + GOAL_W * ckpt_has_goals(sd)
    return TOTAL_FEAT_DIM_GRID if ckpt_has_grid(sd) else TOTAL_FEAT_DIM_OOB


def ckpt_memory(sd: dict) -> int:
    """D91: how many past frames this net looks back over (0 = none)."""
    k = "actor_enc.attn.mem_pos"
    return int(sd[k].shape[0]) if k in sd else 0


def ckpt_has_grid(sd_or_path) -> bool:
    """D51: does this checkpoint use the egocentric grid inputs?"""
    sd = torch.load(sd_or_path, map_location="cpu", weights_only=True) if isinstance(sd_or_path, str) else sd_or_path
    return any("grid_enc." in k for k in sd)


def arch_from_state_dict(sd: dict, prefix: str = "actor_enc.") -> dict:
    """D50: read (hidden, emb, self_w, depth) from checkpoint shapes."""
    depth = sum(1 for k in sd if k.startswith(prefix + "trunk.") and k.endswith(".weight"))
    return {
        "hidden": int(sd[prefix + "trunk.0.weight"].shape[0]),
        "emb": int(sd[prefix + "opp_enc.net.0.weight"].shape[0]),
        "self_w": int(sd[prefix + "self_enc.0.weight"].shape[0]),
        "depth": int(depth),
        "attn": sum(1 for k in sd if k.startswith(prefix + "attn.blocks.") and k.endswith(".qkv.weight")),
        "label": prefix + "label_in.weight" in sd,
        "style": int(sd[prefix + "style_gate.weight"].shape[0]) if prefix + "style_gate.weight" in sd else 0,
        "norm": prefix + "trunk_norm" in sd,
        "toggle": prefix + "throw_toggle" in sd,
        "menu": prefix + "menu" in sd,
        "rel": prefix + "rel" in sd,
        "keep": prefix + "keep" in sd,
        "true": prefix + "true_inputs" in sd,
        "ready": prefix + "ready_inputs" in sd,
        "kill": prefix + "kill_input" in sd,
        "fight": prefix + "fight_inputs" in sd,
        "seat": prefix + "seat_input" in sd,
        "clock": prefix + "dash_clock" in sd,
        "shield": prefix + "shield_input" in sd,
        "push": prefix + "push_input" in sd,
        "edge": prefix + "edge_input" in sd,
        "nav": prefix + "nav_input" in sd,
        "index": prefix + "map_input" in sd,
        "change": prefix + "change_input" in sd,
        "map": prefix + "map_truth" in sd,
        "way": prefix + "disc_way" in sd,
        "route": prefix + "body_route" in sd,
        "foe": prefix + "portal_foe" in sd,
        "dash": prefix + "dash_ahead" in sd,
        "goals": prefix + "goals" in sd,
        "lock": prefix + "lock" in sd,
        "aim": prefix + "aim_lock" in sd,
        "no_slash": prefix + "no_slash" in sd,
        "two_step": prefix + "two_step" in sd,
        "walks": prefix + "walk_hold" in sd,
        "seer": int(sd[prefix + "seer.b0"].shape[0]) if prefix + "seer.b0" in sd else 0,
        "scale": prefix + "self_enc.0.in_mu" in sd,
        "router": prefix + "router.head.weight" in sd,
        "router_lstm": int(sd[prefix + "router.core.out.weight"].shape[1]) if prefix + "router.core.out.weight" in sd else 0,
        "lstm": int(sd[prefix + "core.out.weight"].shape[1]) if prefix + "core.out.weight" in sd else 0,
        "res": sum(1 for k in sd if k.startswith(prefix + "res.") and k.endswith(".a.weight")),
    }


def joint_logp_entropy(dists: list, action: torch.Tensor, decided: torch.Tensor | None = None, button_ent: float = 1.0):
    """Log-prob and entropy of one decision; the direction (head 0) only counts where it was chosen (menu: `walked_on`). button_ent (D90):
    weight of the throw / dash / slash entropies next to the direction's."""
    lp, en = [d.log_prob(action[:, i]) for i, d in enumerate(dists)], [d.entropy() for d in dists]
    if decided is not None and dists[0].logits.shape[-1] == N_MOVES:
        lp[0], en[0] = walked_on(dists[0].logits, action[:, 0], decided, lp[0], en[0])
    elif decided is not None:
        lp[0], en[0] = lp[0] * decided, en[0] * decided
    return sum(lp), en[0] + button_ent * sum(en[1:])


def history_inputs() -> np.ndarray:
    """Indices of the older frames (t-1 .. t-3) in the feature vector: own state, enemies, discs. Timers stay."""
    ix = list(range(SELF_RAW_W, 4 * SELF_RAW_W))
    for s in range(N_OPP):
        o = OPP_SLICE_START + s * OPP_FEAT_DIM + OPP_BASE_W + OPP_ENG_W + OPP_TRACK_W
        ix += range(o, o + OPP_HIST_W)
    for s in range(N_DISC):
        o = DISC_SLICE_START + s * DISC_FEAT_DIM + DISC_BASE_W + DISC_ENG_W
        ix += range(o, o + DISC_HIST_W)
    return np.asarray(ix, np.int64)


def is_oracle(sd: dict) -> bool:
    k = "actor_enc.self_enc.0.weight"
    return k in sd and sd[k].shape[1] >= SELF_ENV_DIM + PRIV_SELF_DIM


DEFAULT_CRITIC_GRID = "small"  # D86: 3 seeds x 5M decisions: no worse than "own", ~20% faster on the Mac


def critic_grid_of(sd: dict) -> str | None:
    """D85: which map-grid input a saved critic used (AllenPolicy.critic_grid), or None if there is no critic in `sd`."""
    if "critic_enc.trunk.0.weight" not in sd:
        return None
    k = "critic_enc.grid_enc.near.0.weight"
    if k in sd:
        return "small" if sd[k].shape[0] == 8 else "own"
    if "actor_enc.grid_enc.near.0.weight" not in sd:
        return "own"  # no grid inputs at all
    return "actor" if sd["critic_enc.trunk.0.weight"].shape[1] == sd["actor_enc.trunk.0.weight"].shape[1] - _own_inputs(sd) + GOAL_W * ("critic_enc.goals" in sd) else "none"


_loaded_next = False  # from_checkpoint sets it: the weights this net starts with are overwritten at once


def orthogonal(w: torch.Tensor, std: float = 1.0) -> None:
    """nn.init.orthogonal_. For a net that is loaded right after: only its dice, so that everything thrown later stays the same, without the sorting out,
    which was a third of the time to load an opponent (Speed 17; a league has 78, for the trainer and for each of its workers)."""
    if _loaded_next:
        with torch.no_grad():
            w.normal_()
    else:
        nn.init.orthogonal_(w, std)


def layer(i: int, o: int, std: float = 2.0 ** 0.5) -> nn.Linear:
    lin = nn.Linear(i, o)
    orthogonal(lin.weight, std)
    nn.init.zeros_(lin.bias)
    return lin


class EntityEncoder(nn.Module):
    def __init__(self, in_dim: int, emb: int = EMB):
        super().__init__()
        self.net = nn.Sequential(layer(in_dim, emb), nn.GELU(), layer(emb, emb), nn.GELU())

    def embed(self, x: torch.Tensor, exists: torch.Tensor) -> torch.Tensor:
        """x (B, K, in), exists (B, K) bool -> per-slot (B, K, emb), zeros where nothing exists."""
        return self.net(x) * exists.unsqueeze(-1)

    @staticmethod
    def pool(h: torch.Tensor, exists: torch.Tensor) -> torch.Tensor:
        """Per-slot (B, K, emb) -> mean and max over the existing slots (B, 2*emb)."""
        cnt = exists.sum(1, keepdim=True).clamp(min=1)
        mean = h.sum(1) / cnt
        mx = h.masked_fill(~exists.unsqueeze(-1), -1e4).max(1).values
        mx = torch.where(exists.any(1, keepdim=True), mx, torch.zeros_like(mx))
        return torch.cat([mean, mx], -1)


ATTN_HEADS = 4


class AttnBlock(nn.Module):
    """D89: one pre-norm transformer block. Both output layers start at zero, so a new block changes nothing until trained."""

    def __init__(self, d: int):
        super().__init__()
        self.n1, self.qkv, self.out = nn.LayerNorm(d), layer(d, 3 * d, 1.0), nn.Linear(d, d)
        self.n2, self.ff1, self.ff2 = nn.LayerNorm(d), layer(d, 2 * d), nn.Linear(2 * d, d)
        for m in (self.out, self.ff2):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, exists: torch.Tensor) -> torch.Tensor:
        B, K, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, K, 3, ATTN_HEADS, d // ATTN_HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=exists[:, None, None, :])
        x = x + self.out(a.transpose(1, 2).reshape(B, K, d))
        return x + self.ff2(F.gelu(self.ff1(self.n2(x))))


class EntityAttention(nn.Module):
    """D89 (--attn N): N transformer blocks over [me, 5 enemies, 12 discs], so each one's embedding can depend on the others
    before they are pooled. Untrained it returns its inputs unchanged; the trunk's input size stays the same.
    D91 (--memory K): the K past frames of allen_bot.memory join the same token list."""

    def __init__(self, self_w: int, emb: int, layers: int, memory: int = 0):
        super().__init__()
        if memory:
            self.mem_in, self.mem_pos = layer(MEM_W, emb, 1.0), nn.Parameter(torch.randn(memory, emb) * 0.02)
        self.me_in, self.me_out = layer(self_w, emb, 1.0), nn.Linear(emb, self_w)
        nn.init.zeros_(self.me_out.weight), nn.init.zeros_(self.me_out.bias)
        self.blocks = nn.ModuleList([AttnBlock(emb) for _ in range(layers)])

    def forward(self, me: torch.Tensor, opp: torch.Tensor, opp_e: torch.Tensor, disc: torch.Tensor, disc_e: torch.Tensor,
                past: torch.Tensor | None = None):
        if opp.device.type == "cpu":  # rollouts: skip the slots that are empty in every row (a duel uses 3 of 17)
            no, nd = (int(e.any(0).nonzero().max()) + 1 if e.any() else 0 for e in (opp_e, disc_e))
        else:
            no, nd = opp.shape[1], disc.shape[1]
        ex = torch.cat([torch.ones_like(opp_e[:, :1]), opp_e[:, :no], disc_e[:, :nd]], 1)
        t = torch.cat([self.me_in(me)[:, None], opp[:, :no], disc[:, :nd]], 1)
        if past is not None:
            t, ex = torch.cat([t, self.mem_in(past) + self.mem_pos], 1), torch.cat([ex, past[:, :, 0] > 0.5], 1)
        for b in self.blocks:
            t = b(t, ex)
        t = t * ex.unsqueeze(-1)
        return (me + self.me_out(t[:, 0]), torch.cat([t[:, 1:1 + no], opp[:, no:]], 1), torch.cat([t[:, 1 + no:1 + no + nd], disc[:, nd:]], 1))


class EntityTrunk(nn.Module):
    """The part both encoders share: embed me / enemies / discs, let them attend to each other (optional), pool."""

    def add_attention(self, self_w: int, emb: int, attn: int) -> None:
        if self.mem and not attn:
            raise ValueError("--memory needs --attn: the past frames are only read by attention")
        self.attn = EntityAttention(self_w, emb, attn, self.mem) if attn else None
        self.label_in = None  # D97: see add_label
        self.res = None  # D235: residual blocks behind the trunk (AllenPolicy, res=N)

    def add_label(self, self_w: int, width: int = LABEL_DIM) -> None:
        """D97: read the enemy's pool index. Starts at zero, so an older net first plays exactly as before."""
        self.label_in = nn.Linear(width, self_w, bias=False)
        nn.init.zeros_(self.label_in.weight)

    def with_rec(self, me, opp, disc, obs):
        """D119: button and recall inputs, last on each part (so older nets load with zero columns)."""
        if not self.rec:
            return me, opp, disc
        r, B = obs[:, TOTAL_FEAT_DIM_PATH:TOTAL_FEAT_DIM_PATH + REC_W], obs.shape[0]
        a, b = REC_ME, REC_ME + N_OPP * REC_OPP
        return (torch.cat([me, r[:, :a]], -1), torch.cat([opp, r[:, a:b].reshape(B, N_OPP, REC_OPP)], -1),
                torch.cat([disc, r[:, b:].reshape(B, N_DISC, REC_DISC)], -1))

    def entities(self, me, opp, opp_e, disc, disc_e, obs) -> torch.Tensor:
        B = me.shape[0]
        past = obs[:, self.base_dim:].reshape(B, self.mem, MEM_W) if self.mem else None
        me_h, opp_h, disc_h = self.self_enc(me), self.opp_enc.embed(opp, opp_e), self.disc_enc.embed(disc, disc_e)
        if self.label_in is not None:
            me_h = me_h + self.label_in(obs[:, LABEL_START:LABEL_START + self.label_in.in_features])
        if self.attn is not None:
            me_h, opp_h, disc_h = self.attn(me_h, opp_h, opp_e, disc_h, disc_e, past)
        return torch.cat([me_h, EntityEncoder.pool(opp_h, opp_e), EntityEncoder.pool(disc_h, disc_e),
                          opp_h[:, :NEAR_OPP].reshape(B, -1), disc_h[:, :NEAR_DISC].reshape(B, -1)], dim=-1)


def single(x: torch.Tensor) -> torch.Tensor:
    """Half to single precision. Double stays: cardplay checks in double that nets answered together say the same as one by one"""
    return x if x.dtype is torch.float64 else x.float()


class ObsV2Encoder(EntityTrunk):
    """Entity-MLP encoder supporting both stacked engineered features (default) and raw obs v2 (269)."""

    def __init__(self, hidden: int = HIDDEN, emb: int = EMB, obs_dim: int = TOTAL_FEAT_DIM,
                 self_w: int = SELF_W, depth: int = DEPTH, attn: int = 0):
        super().__init__()
        self.obs_dim = obs_dim
        obs_dim, self.mem = split_memory(obs_dim)  # D91: past frames come last
        obs_dim, self.rec = split_rec(obs_dim)
        self.base_dim = obs_dim
        self.is_raw_v2 = obs_dim == OBS_DIM_V2
        self.oob = False
        self.grid = False
        self.path = False
        if self.is_raw_v2:
            self_in = SELF_RAW_W + ENV_RAW_W
            opp_in = OPP_RAW_FEAT_W
            disc_in = DISC_RAW_FEAT_W
        else:
            if obs_dim not in (TOTAL_FEAT_DIM, TOTAL_FEAT_DIM_OOB, TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_PATH):
                raise ValueError(f"Unsupported obs_dim={obs_dim}")
            self.oob = obs_dim in (TOTAL_FEAT_DIM_OOB, TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_PATH)
            self.grid = obs_dim in (TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_PATH)
            self.path = obs_dim == TOTAL_FEAT_DIM_PATH
            self_in = SELF_ENV_DIM + (OOB_SELF_W if self.oob else 0)
            opp_in = OPP_FEAT_DIM + (OOB_OPP_W if self.oob else 0)
            disc_in = DISC_FEAT_DIM

        if self.rec:
            self_in, opp_in, disc_in = self_in + REC_ME, opp_in + REC_OPP, disc_in + REC_DISC
        self.opp_enc = EntityEncoder(opp_in, emb)
        self.disc_enc = EntityEncoder(disc_in, emb)
        self.self_enc = nn.Sequential(layer(self_in, self_w), nn.GELU())
        self.add_attention(self_w, emb, attn)
        trunk_in = self_w + 2 * emb * 2 + emb * (NEAR_OPP + NEAR_DISC)
        if self.grid:  # D51: grid embedding is the LAST trunk input (zero columns on warm start)
            self.grid_enc = GridEncoder()
            trunk_in += self.grid_enc.out_dim
        if self.path:  # D58: route-to-zone vector, after the grid embedding (zero columns on warm start)
            trunk_in += PATH_DIM
        self.trunk = make_trunk(trunk_in, hidden, depth)
        self.masked = False  # D88: True once `obs_mask` hides something (set by AllenPolicy)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = single(obs)
        if self.masked:
            obs = obs * self.obs_mask
        B = obs.shape[0]
        if self.is_raw_v2:
            me_env = torch.cat([obs[:, 0:13], obs[:, 233:268], obs[:, 268:269] * (1.0 / 6.0)], dim=-1)
            opp_raw = obs[:, 14:89].reshape(B, N_OPP, OPP_RAW_W)
            opp_exists = opp_raw[:, :, 4] > 0.5
            opp = opp_raw[:, :, 0:14]

            disc_raw = obs[:, 89:233].reshape(B, N_DISC, DISC_RAW_W)
            disc_exists = disc_raw[:, :, 6] > 0.5
            disc = torch.cat([disc_raw[:, :, 0:8], disc_raw[:, :, 9:11]], dim=-1)
        else:
            me_env = obs[:, :SELF_ENV_DIM]
            opp = obs[:, OPP_SLICE_START:OPP_SLICE_END].reshape(B, N_OPP, OPP_FEAT_DIM)
            opp_exists = opp[:, :, 4] > 0.5
            disc = obs[:, DISC_SLICE_START:DISC_SLICE_END].reshape(B, N_DISC, DISC_FEAT_DIM)
            disc_exists = disc[:, :, 6] > 0.5
            if self.oob:  # D48: OOB tail appended last on each entity input (zero-init columns on warm start)
                me_env = torch.cat([me_env, obs[:, OOB_SELF_START:OOB_SELF_START + OOB_SELF_W]], dim=-1)
                opp = torch.cat([opp, obs[:, OOB_OPP_START:TOTAL_FEAT_DIM_OOB].reshape(B, N_OPP, OOB_OPP_W)], dim=-1)

        me_env, opp, disc = self.with_rec(me_env, opp, disc, obs)
        x = self.entities(me_env, opp, opp_exists, disc, disc_exists, obs)
        if self.grid:
            x = torch.cat([x, self.grid_enc(obs[:, GRID_START:GRID_START + GRID_DIM_])], dim=-1)
        if self.path:
            x = torch.cat([x, obs[:, PATH_START:PATH_START + PATH_DIM]], dim=-1)
        if hasattr(self, "rel"):  # D140
            x = torch.cat([x, rel_inputs(obs)], dim=-1)
        if hasattr(self, "aim_lock"):  # D197
            x = torch.cat([x, aim_inputs(obs, torch)], dim=-1)
        if hasattr(self, "dash_ahead"):  # D175
            x = torch.cat([x, obs[:, TOTAL_FEAT_DIM_PATH + REC_W:TOTAL_FEAT_DIM_PATH + REC_W + DASH_W]], dim=-1)
        if hasattr(self, "goals"):  # D177
            x = torch.cat([x, obs[:, -GOAL_W:]], dim=-1)
        if hasattr(self, "seer"):  # D178: a finished net says what happens next
            x = torch.cat([x, self.seer(obs)], dim=-1)
        if hasattr(self, "style_gate"):  # D255
            x = torch.cat([x, style_of(obs)], dim=-1)
        if hasattr(self, "edge_input"):  # D264
            x = torch.cat([x, edges_of(obs)], dim=-1)
        if hasattr(self, "nav_input"):  # D286
            x = torch.cat([x, nav_of(obs)], dim=-1)
        if hasattr(self, "map_input"):  # D308
            x = torch.cat([x, index_of(obs)], dim=-1)
        if hasattr(self, "change_input"):  # row 228
            x = torch.cat([x, change_of(obs)], dim=-1)
        return self.trunk(x) if self.res is None else self.res(self.trunk(x))


class PrivilegedObsV2Encoder(EntityTrunk):
    """Training-only critic encoder fusing actor obs (stacked+physics) with privileged full-sim state.

    Never used by the actor and never exported to tournament submissions.
    """

    def __init__(
        self,
        hidden: int = HIDDEN,
        emb: int = EMB,
        obs_dim: int = TOTAL_FEAT_DIM,
        priv_dim: int = PRIV_TOTAL_DIM,
        self_w: int = SELF_W,
        depth: int = DEPTH,
        attn: int = 0,
        grid_mode: str = "own",
    ):
        super().__init__()
        if grid_mode not in ("own", "small", "actor", "none"):
            raise ValueError(f"grid_mode={grid_mode!r}")
        # D85: "own" = the critic's own conv grid encoder; "small" = its own, ~10x cheaper; "actor" = it reads the actor's grid embedding (no gradient,
        # no conv backward for the critic); "none" = no map grid (privileged state only)
        self.grid_mode = grid_mode
        self.obs_dim = obs_dim
        obs_dim, self.mem = split_memory(obs_dim)
        obs_dim, self.rec = split_rec(obs_dim)
        self.base_dim = obs_dim
        self.priv_dim = priv_dim
        self.is_raw_v2 = obs_dim == OBS_DIM_V2
        self.oob = False
        self.grid = False
        self.path = False
        if priv_dim != PRIV_TOTAL_DIM:
            raise ValueError(f"Unsupported priv_dim={priv_dim}; expected {PRIV_TOTAL_DIM}")
        if self.is_raw_v2:
            self_in = SELF_RAW_W + ENV_RAW_W + PRIV_SELF_DIM
            opp_in = OPP_RAW_FEAT_W + PRIV_OPP_DIM
            disc_in = DISC_RAW_FEAT_W + PRIV_DISC_DIM
        else:
            if obs_dim not in (TOTAL_FEAT_DIM, TOTAL_FEAT_DIM_OOB, TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_PATH):
                raise ValueError(f"Unsupported obs_dim={obs_dim}")
            self.oob = obs_dim in (TOTAL_FEAT_DIM_OOB, TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_PATH)
            self.grid = obs_dim in (TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_PATH)
            self.path = obs_dim == TOTAL_FEAT_DIM_PATH
            self_in = SELF_ENV_DIM + PRIV_SELF_DIM + (OOB_SELF_W if self.oob else 0)
            opp_in = OPP_FEAT_DIM + PRIV_OPP_DIM + (OOB_OPP_W if self.oob else 0)
            disc_in = DISC_FEAT_DIM + PRIV_DISC_DIM

        if self.rec:
            self_in, opp_in, disc_in = self_in + REC_ME, opp_in + REC_OPP, disc_in + REC_DISC
        self.opp_enc = EntityEncoder(opp_in, emb)
        self.disc_enc = EntityEncoder(disc_in, emb)
        self.self_enc = nn.Sequential(layer(self_in, self_w), nn.GELU())
        self.add_attention(self_w, emb, attn)
        trunk_in = self_w + 2 * emb * 2 + emb * (NEAR_OPP + NEAR_DISC)
        self.grid = self.grid and grid_mode != "none"
        if self.grid:  # D51: grid embedding is the LAST trunk input (zero columns on warm start)
            if grid_mode in ("own", "small"):
                self.grid_enc = GridEncoder(small=grid_mode == "small")
            trunk_in += GRID_EMB_DIM
        if self.path:  # D58: route-to-zone vector, after the grid embedding (zero columns on warm start)
            trunk_in += PATH_DIM
        self.trunk = make_trunk(trunk_in, hidden, depth)

    def forward(self, obs: torch.Tensor, priv: torch.Tensor, grid_emb: torch.Tensor | None = None) -> torch.Tensor:
        obs = obs.float()
        priv = priv.float()
        B = obs.shape[0]
        if self.is_raw_v2:
            me_env = torch.cat([obs[:, 0:13], obs[:, 233:268], obs[:, 268:269] * (1.0 / 6.0)], dim=-1)
            opp_raw = obs[:, 14:89].reshape(B, N_OPP, OPP_RAW_W)
            opp_exists = opp_raw[:, :, 4] > 0.5
            opp = opp_raw[:, :, 0:14]

            disc_raw = obs[:, 89:233].reshape(B, N_DISC, DISC_RAW_W)
            disc_exists = disc_raw[:, :, 6] > 0.5
            disc = torch.cat([disc_raw[:, :, 0:8], disc_raw[:, :, 9:11]], dim=-1)
        else:
            me_env = obs[:, :SELF_ENV_DIM]
            opp = obs[:, OPP_SLICE_START:OPP_SLICE_END].reshape(B, N_OPP, OPP_FEAT_DIM)
            opp_exists = opp[:, :, 4] > 0.5
            disc = obs[:, DISC_SLICE_START:DISC_SLICE_END].reshape(B, N_DISC, DISC_FEAT_DIM)
            disc_exists = disc[:, :, 6] > 0.5

        priv_self = priv[:, :PRIV_SELF_DIM]
        priv_opp = priv[:, PRIV_OPP_START:PRIV_OPP_END].reshape(B, N_OPP, PRIV_OPP_DIM)
        priv_disc = priv[:, PRIV_DISC_START:PRIV_DISC_END].reshape(B, N_DISC, PRIV_DISC_DIM)

        opp_cat = torch.cat([opp, priv_opp], dim=-1)
        disc_cat = torch.cat([disc, priv_disc], dim=-1)
        me_cat = torch.cat([me_env, priv_self], dim=-1)
        if self.oob:  # D48: appended after priv so warm-start padding is the last columns
            me_cat = torch.cat([me_cat, obs[:, OOB_SELF_START:OOB_SELF_START + OOB_SELF_W]], dim=-1)
            opp_cat = torch.cat([opp_cat, obs[:, OOB_OPP_START:TOTAL_FEAT_DIM_OOB].reshape(B, N_OPP, OOB_OPP_W)], dim=-1)

        me_cat, opp_cat, disc_cat = self.with_rec(me_cat, opp_cat, disc_cat, obs)
        x = self.entities(me_cat, opp_cat, opp_exists, disc_cat, disc_exists, obs)
        if self.grid:
            x = torch.cat([x, self.grid_enc(obs[:, GRID_START:GRID_START + GRID_DIM_]) if grid_emb is None else grid_emb], dim=-1)
        if self.path:
            x = torch.cat([x, obs[:, PATH_START:PATH_START + PATH_DIM]], dim=-1)
        if hasattr(self, "goals"):  # D177
            x = torch.cat([x, obs[:, -GOAL_W:]], dim=-1)
        return self.trunk(x) if self.res is None else self.res(self.trunk(x))


def _use_fast(p, obs: torch.Tensor) -> bool:
    f = getattr(p, "fast", None)
    return f is not None and len(obs) <= f.most and not torch.is_grad_enabled() and not p.actor_heads[0]._forward_hooks  # a hook wants to see the last hidden layer, and only torch has it


class AllenPolicy(nn.Module):
    def __init__(self, hidden: int = HIDDEN, obs_dim: int = TOTAL_FEAT_DIM, critic_priv_dim: int = 0,
                 emb: int = EMB, self_w: int = SELF_W, depth: int = DEPTH, critic_grid: str = DEFAULT_CRITIC_GRID,
                 oracle_actor: bool = False, attn: int = 0, label: bool = False, norm: bool = False, toggle: bool = False,
                 menu: bool = False, rel: bool = False, true: bool = False, ready: bool = False, kill: bool = False, scale: bool = False, fight: bool = False, lstm: int = 0, keep: bool = False, no_slash: bool = False, two_step: bool = False, dash: bool = False, goals: bool = False, seer: int = 0, lock: bool = False, aim: bool = False, router: bool = False, router_lstm: int = 0, res: int = 0, seat: bool = False, clock: bool = False, shield: bool = False, map: bool = False, style: int = 0, walks: bool = False, push: bool = False, edge: bool = False, way: bool = False, route: bool = False, foe: bool = False, nav: bool = False, index: bool = False, change: bool = False):
        super().__init__()
        self.oracle_actor = bool(oracle_actor)
        self.critic_grid = critic_grid
        self.hidden_size = hidden
        self.obs_dim = obs_dim
        self.critic_priv_dim = int(critic_priv_dim)
        self.arch = {"two_step": bool(two_step), "no_slash": bool(no_slash), "hidden": hidden, "emb": emb, "self_w": self_w, "depth": depth, "attn": int(attn), "label": bool(label), "norm": bool(norm), "toggle": bool(toggle), "menu": bool(menu), "rel": bool(rel), "true": bool(true), "ready": bool(ready), "kill": bool(kill), "scale": bool(scale), "fight": bool(fight), "lstm": int(lstm), "keep": bool(keep), "dash": bool(dash), "goals": bool(goals), "router": bool(router), "router_lstm": int(router_lstm), "seer": int(seer), "lock": bool(lock), "aim": bool(aim), "res": int(res), "seat": bool(seat), "clock": bool(clock), "shield": bool(shield), "map": bool(map), "style": int(style), "walks": bool(walks), "push": bool(push), "edge": bool(edge), "way": bool(way), "route": bool(route), "foe": bool(foe), "nav": bool(nav), "index": bool(index), "change": bool(change)}
        ak = {"emb": emb, "self_w": self_w, "depth": depth, "attn": int(attn)}
        # D88 experiment only: an actor that also sees the critic's hidden state. It can't be deployed; it bounds what
        # better state (or memory) could ever buy.
        self.actor_enc: nn.Module = PrivilegedObsV2Encoder(hidden, obs_dim=obs_dim, priv_dim=PRIV_TOTAL_DIM, **ak) if oracle_actor \
            else ObsV2Encoder(hidden, obs_dim=obs_dim, **ak)
        self.actor_enc.register_buffer("move_hold", torch.tensor(1.0))  # decisions a direction is held (movehold.py)
        if walks:
            self._walks()
        self.actor_enc.register_buffer("obs_mask", torch.ones(obs_dim))  # inputs the actor may see
        self.actor_enc.register_buffer("press_min", torch.tensor(0.0))  # D117, training only: the numpy bot ignores it
        self.press_c = 0.0
        self.true = bool(true)
        if true:  # D148: trained on the corrected inputs (inputfix.py); the buffer is how a checkpoint and the match bot know
            self.actor_enc.register_buffer("true_inputs", torch.tensor(1.0))
        self.ready = bool(ready)
        if ready:  # D150
            if not true:
                raise ValueError("--ready-inputs needs --true-inputs: they come from the right cooldowns")
            self.actor_enc.register_buffer("ready_inputs", torch.tensor(1.0))
        if kill:  # D151
            if not ready:
                raise ValueError("--kill-input needs --ready-inputs")
            self.actor_enc.register_buffer("kill_input", torch.tensor(1.0))
        if fight:  # D153
            if not true:
                raise ValueError("--fight-inputs needs --true-inputs")
            self.actor_enc.register_buffer("fight_inputs", torch.tensor(1.0))
        if seat:  # D237
            if not true or fight and kill:
                raise ValueError("--seat-input needs --true-inputs; with --fight-inputs my stun goes to the place of --kill-input (D275), so not all three")
            self.actor_enc.register_buffer("seat_input", torch.tensor(1.0))
        if clock:  # D239
            if not true:
                raise ValueError("--dash-clock needs --true-inputs")
            self.actor_enc.register_buffer("dash_clock", torch.tensor(1.0))
        if map:  # D243
            if not true:
                raise ValueError("--map-truth needs --true-inputs")
            self.actor_enc.register_buffer("map_truth", torch.tensor(1.0))
        if route:  # D272
            if not true:
                raise ValueError("--body-route needs --true-inputs")
            self.actor_enc.register_buffer("body_route", torch.tensor(1.0))
        if foe:  # D318
            if not map or goals or dash:
                raise ValueError("--portal-foe needs --map-truth and does not go with --goals or --dash-ahead")
            self.actor_enc.register_buffer("portal_foe", torch.tensor(1.0))
        if way:  # D270
            if not true:
                raise ValueError("--disc-way needs --true-inputs")
            self.actor_enc.register_buffer("disc_way", torch.tensor(1.0))
        if push:  # D262
            if not true or not menu or ready:
                raise ValueError("--push-input needs --true-inputs and --menu and does not go with --ready-inputs (the same place)")
            self.actor_enc.register_buffer("push_input", torch.tensor(1.0))
        if shield:  # D240
            if not true or ready:
                raise ValueError("--shield-input needs --true-inputs and does not go with --ready-inputs (the same place)")
            self.actor_enc.register_buffer("shield_input", torch.tensor(1.0))
        if norm:  # D116, actor only; the buffer is how a checkpoint says so
            self.actor_enc.register_buffer("trunk_norm", torch.tensor(1.0))
            for m in self.actor_enc.trunk:
                if isinstance(m, nn.Linear):
                    m.__class__ = NormLinear
        self.toggle = bool(toggle)
        if toggle:  # D119: throw output = [leave the button as it is, switch it]
            if not split_rec(obs_dim)[1]:
                raise ValueError("--throw-toggle needs --recall-feats: the net must see whether the button is held")
            self.actor_enc.register_buffer("throw_toggle", torch.tensor(TOGGLE_PRIOR))
        self.menu, self.rel = bool(menu), bool(rel)
        if (menu or rel) and (not split_rec(obs_dim)[1] or toggle or oracle_actor):
            raise ValueError("--menu / --rel-inputs need --recall-feats, and do not go with --throw-toggle or an oracle actor")
        if menu:  # D140: one whole move instead of a direction and three buttons
            self.actor_enc.register_buffer("menu", torch.tensor(1.0))
        self.lock = bool(lock)
        if lock:  # D179: no walks on offer while the stick does nothing
            if not menu:
                raise ValueError("--stick-lock needs --menu")
            self.actor_enc.register_buffer("lock", torch.tensor(1.0))
        self.aim = bool(aim)
        if aim:  # D197: only the aim that will happen is on offer while he cannot turn
            if not menu:
                raise ValueError("--aim-lock needs --menu")
            self.actor_enc.register_buffer("aim_lock", torch.tensor(1.0))
            old = self.actor_enc.trunk[0]
            self.actor_enc.trunk[0] = new = layer(old.in_features + AIM_W, old.out_features)
            new.__class__ = old.__class__
        self.two_step = bool(two_step)
        if two_step:  # D192
            if not menu:
                raise ValueError("--two-step needs --menu")
            self.actor_enc.register_buffer("two_step", torch.tensor(1.0))
        self.no_slash = bool(no_slash)
        if no_slash:  # D191: a thrower
            if not menu:
                raise ValueError("no_slash needs --menu")
            self.actor_enc.register_buffer("no_slash", torch.tensor(1.0))
        self.keep = bool(keep)
        if keep:  # D168: "keep holding, or stop?" from the second and third output, which the menu leaves without a job
            if not menu:
                raise ValueError("--hold needs --menu")
            self.actor_enc.register_buffer("keep", torch.tensor(1.0))
        if rel:
            self.actor_enc.register_buffer("rel", torch.tensor(1.0))
            old = self.actor_enc.trunk[0]
            self.actor_enc.trunk[0] = new = layer(old.in_features + REL_W, old.out_features)
            new.__class__ = old.__class__
        if split_rec(obs_dim)[1] and obs_dim != TOTAL_FEAT_DIM_PATH + REC_W + DASH_W * dash + GOAL_W * goals:
            raise ValueError("--dash-ahead / --goals: the inputs and the net do not agree")
        if dash:  # D175, actor only
            if not (menu and true):
                raise ValueError("--dash-ahead needs --menu and --true-inputs")
            self.actor_enc.register_buffer("dash_ahead", torch.tensor(1.0))
            old = self.actor_enc.trunk[0]
            self.actor_enc.trunk[0] = new = layer(old.in_features + DASH_W, old.out_features)
            new.__class__ = old.__class__
        self.goals = bool(goals)
        if goals:  # D177: the second output, which the menu leaves without a job, chooses the place
            if not menu or keep or not split_rec(obs_dim)[1]:
                raise ValueError("--goals needs --menu and does not go with --hold")
            self.actor_enc.register_buffer("goals", torch.tensor(1.0))
            old = self.actor_enc.trunk[0]
            self.actor_enc.trunk[0] = new = layer(old.in_features + GOAL_W, old.out_features)
            new.__class__ = old.__class__
        if seer:  # D178, actor only: its answers join the trunk's inputs
            if not split_rec(obs_dim)[1] or oracle_actor:
                raise ValueError("--seer needs --recall-feats")
            from allen_bot.seer import Told
            self.actor_enc.seer = Told(seer)
            old = self.actor_enc.trunk[0]
            self.actor_enc.trunk[0] = new = layer(old.in_features + SEER_W, old.out_features)
            new.__class__ = old.__class__
        self.lstm = int(lstm)
        if lstm:  # D158, actor only
            if oracle_actor:
                raise ValueError("--lstm does not go with an oracle actor")
            from allen_bot.lstm import Core
            rng = torch.get_rng_state()  # the rest of the net starts as it would without it
            self.actor_enc.core = Core(hidden, lstm)
            torch.set_rng_state(rng)
        self.router, self.mem_w = bool(router), int(lstm) + int(router_lstm)  # mem_w: width of the memory a player carries along
        if router:  # D185: the places are chosen by a net of its own (router.py)
            if not (goals and lstm) or norm or scale or label or aim:
                raise ValueError("--own-router needs --goals and --lstm, and does not go with --actor-norm, --norm-inputs, --opp-label or --aim")
            from allen_bot.router import Router
            rng = torch.get_rng_state()
            enc = ObsV2Encoder(hidden, obs_dim=obs_dim, **ak)
            for n in ("rel", "dash_ahead", "goals"):
                if hasattr(self.actor_enc, n):
                    enc.register_buffer(n, torch.tensor(1.0))
            if seer:
                enc.seer = self.actor_enc.seer  # the same finished net
            enc.trunk[0] = layer(self.actor_enc.trunk[0].in_features, hidden)
            self.actor_enc.router = Router(enc, hidden, router_lstm)
            torch.set_rng_state(rng)
        self.actor_heads = nn.ModuleList([layer(hidden, n, std=0.01) for n in ((MENU_NVEC[0] + len(GROUPS) * two_step, N_GOALS if goals else 1, *MENU_NVEC[2:]) if menu else ACTION_NVEC)])
        if self.critic_priv_dim > 0:
            self.critic_enc: nn.Module = PrivilegedObsV2Encoder(hidden, obs_dim=obs_dim, priv_dim=self.critic_priv_dim,
                                                                  grid_mode=self.critic_grid, **ak)
        else:
            self.critic_enc = ObsV2Encoder(hidden, obs_dim=obs_dim, **ak)
        if goals:  # what a moment is worth depends on where he is going
            self.critic_enc.register_buffer("goals", torch.tensor(1.0))
            old = self.critic_enc.trunk[0]
            self.critic_enc.trunk[0] = layer(old.in_features + GOAL_W, old.out_features)
        self.critic_head = layer(hidden, 1, std=1.0)
        if res:  # D235, actor and critic
            if oracle_actor:
                raise ValueError("residual blocks do not go with an oracle actor")
            rng = torch.get_rng_state()  # the rest of the net starts as it would without them
            self.actor_enc.res, self.critic_enc.res = (nn.Sequential(*[Res(hidden) for _ in range(res)]) for _ in range(2))
            torch.set_rng_state(rng)
        self.scale = bool(scale)
        if scale:  # D152: the numbers themselves come from set_input_scales or a checkpoint
            for n in FIRST_LAYERS:
                m = self.get_submodule(n)
                m.__class__ = ScaledLinear
                m.register_buffer("in_mu", torch.zeros(m.in_features))
                m.register_buffer("in_sd", torch.ones(m.in_features))
        if label:
            self.actor_enc.add_label(self_w)
            self.critic_enc.add_label(self_w)
        self.style = int(style)
        if style:  # D255: told how the enemy plays, K more move heads mixed by it (stylein.py); the critic reads it as D97's label
            if not menu or label or seer or goals or dash or router or scale or oracle_actor:
                raise ValueError("--opp-style needs --menu and does not go with --opp-label, --seer, --goals, --dash-ahead, --own-router, --input-scales or an oracle actor")
            rng = torch.get_rng_state()
            t, h = self.actor_enc.trunk[0], self.actor_heads[0]
            self.actor_enc.trunk[0] = layer(t.in_features + STYLE_W, t.out_features)
            self.actor_heads[0] = layer(hidden, h.out_features * (1 + style), std=0.01)
            self.actor_enc.style_gate = nn.Linear(STYLE_W, style, bias=False)
            nn.init.zeros_(self.actor_enc.style_gate.weight)
            with torch.no_grad():
                self.actor_enc.trunk[0].weight[:, t.in_features:] = 0
            self.critic_enc.add_label(self_w, STYLE_W)
            torch.set_rng_state(rng)
        if edge:  # D264, actor only, last in the trunk; the weights start at 0
            if not (true and menu) or scale or oracle_actor:
                raise ValueError("--edge-input needs --true-inputs and --menu and does not go with --input-scales or an oracle actor")
            rng = torch.get_rng_state()
            for enc in [self.actor_enc] + ([self.actor_enc.router.enc] if self.router else []):  # D269: the auto router's net reads the same inputs
                t = enc.trunk[0]; new = layer(t.in_features + EDGE_W, t.out_features)
                with torch.no_grad():
                    new.weight[:, :t.in_features], new.weight[:, t.in_features:] = t.weight, 0
                    new.bias.copy_(t.bias)
                new.__class__ = t.__class__; enc.trunk[0] = new
                enc.register_buffer("edge_input", torch.tensor(1.0))
            torch.set_rng_state(rng)
        if nav:  # D286, actor only, behind the edges; the weights start at 0
            if not (true and menu) or scale or oracle_actor or goals:
                raise ValueError("--nav-input needs --true-inputs and --menu and does not go with --input-scales, an oracle actor or --goals (places inside the net)")
            rng = torch.get_rng_state(); t = self.actor_enc.trunk[0]; new = layer(t.in_features + NAV_W, t.out_features)
            with torch.no_grad():
                new.weight[:, :t.in_features], new.weight[:, t.in_features:] = t.weight, 0
                new.bias.copy_(t.bias)
            new.__class__ = t.__class__; self.actor_enc.trunk[0] = new
            self.actor_enc.register_buffer("nav_input", torch.tensor(1.0)); torch.set_rng_state(rng)
        if index:  # D308, actor only, the last of all; the weights start at 0
            if not (true and menu) or scale or oracle_actor:
                raise ValueError("--map-input needs --true-inputs and --menu and does not go with --input-scales or an oracle actor")
            rng = torch.get_rng_state(); t = self.actor_enc.trunk[0]; new = layer(t.in_features + INDEX_W, t.out_features)
            with torch.no_grad():
                new.weight[:, :t.in_features], new.weight[:, t.in_features:] = t.weight, 0
                new.bias.copy_(t.bias)
            new.__class__ = t.__class__; self.actor_enc.trunk[0] = new
            self.actor_enc.register_buffer("map_input", torch.tensor(1.0)); torch.set_rng_state(rng)
        if change:  # row 228, as the map's number, behind it
            if not (true and menu) or scale or oracle_actor:
                raise ValueError("--change-input needs --true-inputs and --menu and does not go with --input-scales or an oracle actor")
            rng = torch.get_rng_state(); t = self.actor_enc.trunk[0]; new = layer(t.in_features + CHANGE_W, t.out_features)
            with torch.no_grad():
                new.weight[:, :t.in_features], new.weight[:, t.in_features:] = t.weight, 0
                new.bias.copy_(t.bias)
            new.__class__ = t.__class__; self.actor_enc.trunk[0] = new
            self.actor_enc.register_buffer("change_input", torch.tensor(1.0)); torch.set_rng_state(rng)
        self._sync_options()

    @classmethod
    def from_checkpoint(cls, sd_or_path, obs_dim: int, critic_priv_dim: int = 0, device="cpu", actor_only: bool = False):
        """D50: build a policy whose width/depth match the checkpoint, then load it. With actor_only its critic is noise: nobody may ask or train it."""
        global _loaded_next
        sd = torch.load(sd_or_path, map_location=device, weights_only=True) if isinstance(sd_or_path, (str, bytes)) or hasattr(sd_or_path, "__fspath__") else sd_or_path
        cg = (critic_grid_of(sd) if critic_priv_dim > 0 else None) or DEFAULT_CRITIC_GRID
        _loaded_next = actor_only  # else a critic that the file does not have starts as it always did
        try:
            pol = cls(obs_dim=obs_dim, critic_priv_dim=critic_priv_dim, critic_grid=cg, oracle_actor=is_oracle(sd),
                      **arch_from_state_dict(sd)).to(device)
        finally:
            _loaded_next = False
        if actor_only:
            pol.load_actor_state_dict(sd)
        else:
            try:
                pol.load_state_dict(sd, strict=True)
            except RuntimeError:
                pol.load_actor_state_dict(sd)
        return pol

    def actor_parameters(self):
        """Without the auto router's own net: that one has its own training (router.Coach)."""
        return [p for n, p in self.actor_enc.named_parameters() if not n.startswith("router.")] + list(self.actor_heads.parameters())

    def critic_parameters(self):
        return list(self.critic_enc.parameters()) + list(self.critic_head.parameters())

    def actor_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if k.startswith(("actor_enc.", "actor_heads."))}

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """D48: transparently zero-pad 770-input checkpoints into an OOB-input (787) policy."""
        sd = widen_state_dict_oob(dict(state_dict), self)
        for k in ("move_hold", "obs_mask", "press_min", *(("walk_hold",) if hasattr(self.actor_enc, "walk_hold") else ())):  # D88: checkpoints from before these existed
            sd.setdefault(f"actor_enc.{k}", getattr(self.actor_enc, k))
        self.fast = None  # its twin in Rust has the weights of before
        out = super().load_state_dict(sd, strict=strict, assign=assign)
        self._sync_options()
        return out

    def set_input_scales(self, z) -> None:
        for n in FIRST_LAYERS:
            m = self.get_submodule(n)
            for k in ("in_mu", "in_sd"):
                v = torch.as_tensor(np.asarray(z[f"{n}.{k}"]))
                if v.shape != getattr(m, k).shape:
                    raise ValueError(f"input scales for {n}: {tuple(v.shape)}, the net has {tuple(getattr(m, k).shape)}")
                getattr(m, k).copy_(v)

    def _walks(self) -> None:
        """D253: with the menu a held walk lets an attack through (menu.walk_on). Older code knows move_hold and would hold the attacks too, so such a net has a mark that it refuses."""
        self.actor_enc.register_buffer("walk_hold", torch.tensor(1.0, device=self.actor_enc.move_hold.device))
        self.arch["walks"] = True

    def _sync_options(self) -> None:
        self.hold = int(self.actor_enc.move_hold.item())
        if self.arch["menu"] and self.hold > 1 and not hasattr(self.actor_enc, "walk_hold"):
            raise RuntimeError("a menu net with move_hold and without walk_hold: set it with set_options")
        pm = float(self.actor_enc.press_min.item())
        self.press_c = float(np.log((1.0 - pm) / pm)) if pm > 0 else 0.0
        if not self.oracle_actor:
            self.actor_enc.masked = bool((self.actor_enc.obs_mask != 1.0).any())

    def set_options(self, move_hold: int | None = None, hide_history: bool = False, press_min: float | None = None) -> None:
        """D88 training options that travel inside the checkpoint."""
        if move_hold is not None:
            if self.arch["menu"] and move_hold > 1 and not hasattr(self.actor_enc, "walk_hold"):
                self._walks()
            self.actor_enc.move_hold.fill_(float(move_hold))
        if press_min is not None:
            self.actor_enc.press_min.fill_(float(press_min))
        if hide_history:
            self.actor_enc.obs_mask[torch.as_tensor(history_inputs(), device=self.actor_enc.obs_mask.device)] = 0.0
        self._sync_options()

    def load_actor_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        """Load actor weights from either an actor-only dict or a full AllenPolicy state_dict."""
        sd = widen_state_dict_oob(sd, self)
        actor_sd = {k: v for k, v in sd.items() if k.startswith(("actor_enc.", "actor_heads."))}
        if not actor_sd:
            raise ValueError("No actor_enc / actor_heads keys found in checkpoint")
        missing, unexpected = self.load_state_dict(actor_sd, strict=False)
        bad_missing = [k for k in missing if k.startswith(("actor_enc.", "actor_heads."))]
        if bad_missing or unexpected:
            raise RuntimeError(f"Actor load mismatch: missing={bad_missing}, unexpected={unexpected}")

    def critic_bundle(self, critic_opt: torch.optim.Optimizer | None = None, steps_trained: int = 0) -> dict:
        """Serialize long-lived critic weights + optimizer state for warm-starting across runs."""
        bundle: dict = {
            "format": "allen_critic_v1",
            "hidden": self.hidden_size,
            "arch": dict(self.arch),
            "obs_dim": self.obs_dim,
            "critic_priv_dim": self.critic_priv_dim,
            "critic_grid": self.critic_grid,
            "steps_trained": int(steps_trained),
            "critic_enc": self.critic_enc.state_dict(),
            "critic_head": self.critic_head.state_dict(),
        }
        if critic_opt is not None:
            bundle["critic_opt"] = critic_opt.state_dict()
        return bundle

    def load_critic_bundle(
        self,
        bundle: dict,
        critic_opt: torch.optim.Optimizer | None = None,
        load_opt: bool = True,
    ) -> int:
        """Warm-start critic weights (and optionally optimizer state) from a saved critic bundle."""
        if "critic_enc" in bundle and "critic_head" in bundle:
            b_obs = bundle.get("obs_dim", self.obs_dim)
            b_priv = bundle.get("critic_priv_dim", self.critic_priv_dim)
            b_hid = bundle.get("hidden", self.hidden_size)
            if bundle.get("critic_grid", "own") != self.critic_grid:
                raise ValueError(f"Critic bundle uses map input {bundle.get('critic_grid', 'own')!r}, this model {self.critic_grid!r} (--critic-grid)")
            widen = b_obs in (TOTAL_FEAT_DIM, TOTAL_FEAT_DIM_OOB, TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_GRID + 4) and self.obs_dim > b_obs  # D48/D51/D61 zero-pad warm start
            if widen:
                b_obs, load_opt = self.obs_dim, False  # Adam moments no longer match the padded shapes
                bundle = dict(bundle, critic_enc=widen_state_dict_oob(bundle["critic_enc"], self.critic_enc))
            if (b_obs, b_priv, b_hid) != (self.obs_dim, self.critic_priv_dim, self.hidden_size):
                raise ValueError(
                    f"Critic checkpoint shape mismatch: ckpt=(obs={b_obs}, priv={b_priv}, hid={b_hid}) "
                    f"vs model=(obs={self.obs_dim}, priv={self.critic_priv_dim}, hid={self.hidden_size})"
                )
            self.critic_enc.load_state_dict(bundle["critic_enc"])
            self.critic_head.load_state_dict(bundle["critic_head"])
            if load_opt and critic_opt is not None and "critic_opt" in bundle:
                try:
                    critic_opt.load_state_dict(bundle["critic_opt"])
                except Exception:
                    pass
            return int(bundle.get("steps_trained", 0))
        # Fallback: full policy state_dict
        bundle = widen_state_dict_oob(bundle, self)
        crit_sd = {k: v for k, v in bundle.items() if k.startswith(("critic_enc.", "critic_head."))}
        if not crit_sd:
            raise ValueError("No critic weights found in checkpoint")
        missing, unexpected = self.load_state_dict(crit_sd, strict=False)
        bad_missing = [k for k in missing if k.startswith(("critic_enc.", "critic_head."))]
        if bad_missing or unexpected:
            raise RuntimeError(f"Critic load mismatch: missing={bad_missing}, unexpected={unexpected}")
        return 0

    def actor_logits(self, obs: torch.Tensor, priv: torch.Tensor | None = None) -> list[torch.Tensor]:
        if self.oracle_actor:
            if priv is None:
                raise ValueError("an oracle actor needs the privileged state: it only runs inside the training env")
            h = self.actor_enc(obs, priv)
        else:
            if self.lstm:
                raise RuntimeError("this net has a memory: play it with allen_bot.lstm.Runner")
            if _use_fast(self, obs):
                return self.rules(self.fast.run(obs)[0], obs)
            h = self.actor_enc(obs)
        return self.heads(h, obs)

    def step(self, obs: torch.Tensor, state: torch.Tensor, e: torch.Tensor | None = None):
        """One decision of a net with a memory: state (2, n, mem_w) -> logits, state. e: actor_enc(obs), if it is there already."""
        if e is None and _use_fast(self, obs):
            out, s = self.fast.run(obs, state)
            place = out.pop() if self.router else None
            out = self.rules(out, obs)
            if place is not None:
                out[1] = block_goals(place, obs, torch)
            return out, s
        x, s = self.actor_enc.core((self.actor_enc(obs) if e is None else e)[None], state[..., :self.lstm])
        out = self.heads(x[0], obs)
        if self.router:
            out[1], r = self.actor_enc.router.step(obs, state[..., self.lstm:])
            s = torch.cat([s, r], -1) if self.mem_w > self.lstm else s
        return out, s

    def heads(self, h: torch.Tensor, obs: torch.Tensor) -> list[torch.Tensor]:
        """From the last hidden layer to the logits of the moves."""
        return self.rules([head(h) for head in self.actor_heads], obs)

    fast = None  # fastnet.py, rollout workers: the same net in Rust. It has the weights of the moment it was attached

    def rules(self, out: list[torch.Tensor], obs: torch.Tensor) -> list[torch.Tensor]:
        """From what the heads say to the logits: what is open now, the two-step menu, minimum chances."""
        if self.menu:  # D140: only moves that can work now
            raw, n = out[0], MENU_NVEC[0]
            if self.style:
                raw = mix_heads(raw, style_of(single(obs)), self.actor_enc.style_gate.weight, torch)
            out[0] = block(raw[:, :n], single(obs), self.lock, self.no_slash, self.aim)
            if self.two_step:
                out[0] = two_step(torch.cat([out[0], raw[:, n:]], -1), torch)
            if self.keep:
                out[0] = keep_or_stop(out[0], obs, out[1][:, 0], out[2][:, 0], torch)
            if self.press_c > 0:  # D170: starting a charge keeps a minimum chance wherever it is open; what comes after is his own choice
                out[0] = charge_floor(out[0], obs, self.press_c)
            if self.goals:  # with a router of its own the main net has no say in the place: the same for all, so it cancels out in PPO
                out[1] = block_goals(out[1].detach() * 0 if self.router else out[1], obs, torch)
            return out
        if self.toggle:
            t, held = self.actor_enc.throw_toggle, obs[:, TOTAL_FEAT_DIM_PATH]
            out[1] = out[1] + torch.stack([torch.zeros_like(held), t[0] + (t[1] - t[0]) * held], -1)
        if self.press_c > 0:  # D117: dash and slash
            for k in (2, 3):
                gap = _ClampIn.apply(out[k][:, 1] - out[k][:, 0], self.press_c)
                out[k] = torch.stack([torch.zeros_like(gap), gap], -1)
        return out

    def get_value(self, obs: torch.Tensor, priv: torch.Tensor | None = None) -> torch.Tensor:
        if (here := next(self.critic_head.parameters()).device) != obs.device:  # beside.Critic: it lives on the processor
            return self.get_value(obs.to(here), None if priv is None else priv.to(here)).to(obs.device)
        if self.critic_priv_dim > 0:
            if priv is None:
                raise ValueError("Privileged critic requires `priv` tensor")
            ge = None
            if self.critic_grid == "actor" and self.critic_enc.grid:  # D85: forward only, never trains the actor
                with torch.no_grad():
                    ge = self.actor_enc.grid_enc(obs[:, GRID_START:GRID_START + GRID_DIM_].float())
            h = self.critic_enc(obs, priv, ge)
        else:
            h = self.critic_enc(obs)
        return self.critic_head(h).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        greedy: bool = False,
        priv: torch.Tensor | None = None,
        temp: torch.Tensor | None = None,
        decided: torch.Tensor | None = None,
        press: torch.Tensor | None = None,
    ):
        """press (B,): forced minimum chance of dash and slash per row (D118).
        temp (B,): sampling temperature per row (D87); log-probs and entropy are those of the tempered policy.
        decided (B,): False where the direction was held (D88), so it was not this decision's choice."""
        logits = self.actor_logits(obs, priv)
        if temp is not None:
            logits = [lg / temp[:, None] for lg in logits]
        if press is not None:
            logits = force_press(logits, press)
        dists = [Categorical(logits=lg) for lg in logits]
        if action is None:
            if greedy:
                action = torch.stack([lg.argmax(dim=-1) for lg in logits], dim=-1)
            else:
                action = torch.stack([d.sample() for d in dists], dim=-1)
        log_prob, entropy = joint_logp_entropy(dists, action, decided)
        value = self.get_value(obs, priv=priv)
        return action, log_prob, entropy, value

    def forward(self, obs: torch.Tensor, priv: torch.Tensor | None = None):
        return self.actor_logits(obs, priv), self.get_value(obs, priv=priv)


def widen_state_dict_oob(sd: dict, model: nn.Module) -> dict:
    """D48 warm start: pad an old (770-input) state dict to `model`'s wider OOB input layers with ZERO columns,
    so the widened net computes exactly the old function until training uses the new inputs."""
    tgt = model.state_dict()
    out = {}
    for k, v in sd.items():
        if k in tgt and tgt[k].shape != v.shape and v.dim() == 2 and tgt[k].shape[0] == v.shape[0] \
                and tgt[k].shape[1] > v.shape[1]:
            pad = torch.zeros(v.shape[0], tgt[k].shape[1] - v.shape[1], dtype=v.dtype, device=v.device)
            out[k] = torch.cat([v, pad], dim=1)
        elif k.endswith("obs_mask") and k in tgt and tgt[k].shape[0] > v.shape[0]:  # D119: new inputs are visible
            out[k] = torch.cat([v, torch.ones(tgt[k].shape[0] - v.shape[0], dtype=v.dtype, device=v.device)])
        else:
            out[k] = v
    if not any("grid_enc." in k for k in sd):  # D51: grid-less checkpoint -> keep the model's fresh grid encoder
        for k, v in tgt.items():
            if "grid_enc." in k and k not in out:
                out[k] = v
    if not any(".attn." in k for k in sd):  # D89: attention added to an older net starts out changing nothing
        for k, v in tgt.items():
            if ".attn." in k:
                out[k] = v
    if not any(".core." in k for k in sd):  # D158: same for the LSTM
        out.update({k: v for k, v in tgt.items() if ".core." in k})
    if not any("label_in." in k for k in sd):  # D97: same for the enemy label
        out.update({k: v for k, v in tgt.items() if "label_in." in k})
    return out
