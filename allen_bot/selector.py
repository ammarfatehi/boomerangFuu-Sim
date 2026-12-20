"""Selector: a mixture-of-experts submission bot that picks, per round, which expert plays (obs v2 only).

Experts: the RL net (`AllenBotV2`, weights npz), `Juker` (scripted bait-and-punish) and `MickBot` (scripted
aggressive / parry). They form a rock-paper-scissors loop (net < juker < mick <~ net), so no single expert is
safe against an unknown entrant; the selector learns, within a match, which one wins against this opponent.

Bandit (phase 1): Thompson sampling over a Beta posterior per expert, reset to the prior at every new match.
  * Choice: at the first act() of a round, draw p_e ~ Beta(a_e / explore, b_e / explore), play argmax.
  * Reward of a finished round, inferred from our own observations only:
      duel: 1 won, 0 lost, 0.5 timeout draw. FFA: placement = share of opponents that died before us
      (the tournament scores FFA by kills; placement is the observable, dense proxy: a dead bot scores no more
      kills, and each opponent we outlive is one that can no longer kill us).
    A round ends on the same tick as its last kill, so the last obs the winner and the loser see are
    identical in kind (both alive, both opponents present). Who died on that final tick is predicted by a small
    MLP (`selector_outcome.npz`, trained on sim rounds: allen_bot/sel_outcome.py) from our last two obs. The
    Beta update uses the soft probability (a += r, b += 1 - r), so an unsure call moves the posterior little.
  * Rounds shorter than MIN_TICKS (1.5 s: nobody is armed for the first 1.2 s) are discarded, which also keeps
    the validator's reset / 10 probes / reset / same 10 probes determinism check stable.

Lifecycle (see allen_bot/DESIGN_LOG.md, D77): one bot object lives for the whole sim tournament (runner.py loads
each entrant once and plays all its matches with it); the real game spawns a fresh worker process per match.
Hooks give no match id, so a new match is declared when any of these holds at a round's first act():
  * the arena changed (map_info arena_id, else a geometry hash): consecutive matches cycle the arena list;
  * the number of opponents changed (duel vs FFA, or a different pod size);
  * duel: our inferred score reached first-to-3 (us or them) after the previous round;
  * FFA: 5 rounds played (runner.py rounds_per_match); duel: 9 rounds played (2*3-1+4 cap).
Per-round expert state: every expert gets reset / on_round_start / observe_map; only the chosen expert gets
act(). That is enough because all three rebuild their per-round state (frame stacks, cooldown trackers, throw
phase) in reset() / on_round_start() and the choice is fixed for the whole round.
"""
from __future__ import annotations

import math
import os
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_NET = "C:/Users/Allen/.bfu/models/d71.npz"
OUTCOME_MODEL = HERE / "selector_outcome.npz"
EXPERTS = ("net", "juker", "mick")
MIN_TICKS = 90
TIMEOUT_TICKS = 5390  # tournament SimBackend max_ticks 5400 (90 s); the real game's round timer is 90 s too

# independent-Beta priors (pseudo-counts a = wins, b = losses), for prior="flat" / "net". Default prior="mix": MixPrior.
PRIORS = {
    "flat": {"net": (1.0, 1.0), "juker": (1.0, 1.0), "mick": (1.0, 1.0)},
    "net": {"net": (2.0, 1.0), "juker": (1.0, 1.0), "mick": (1.0, 1.0)},
}

# obs v2 scales (mickbot.py)
P_VEL, B_VEL, LETHAL, SLASH_RANGE, PLAYER_R = 33.0277, 38.4484, 5.6961, 1.916, 0.5


def outcome_feats(prev: np.ndarray | None, last: np.ndarray, size) -> np.ndarray:
    """Symmetric features of the final tick of a round, from our own last two observations.
    Order: [me as victim block, opponent as victim block, shared]. Each victim block describes how exposed that
    side is: its state flags, the other side's attack state and aim at it, lethal discs closing on it, and how
    far outside the live (sudden-death) bounds it is."""
    o = np.nan_to_num(np.asarray(last, np.float32).reshape(-1))
    p = o if prev is None else np.nan_to_num(np.asarray(prev, np.float32).reshape(-1))
    size = np.asarray(size, np.float32).reshape(2)
    half = size * 0.5
    E = o[15:95].reshape(5, 16)
    Ep = p[15:95].reshape(5, 16)
    my_id = int(round(o[14]))
    have = E[0, 4] > 0.5
    rel = E[0, 0:2] * size if have else np.array([30.0, 0.0], np.float32)  # opp - me, arena units
    d = float(np.linalg.norm(rel))
    u = rel / max(d, 1e-4)
    opp_id = int(round(E[0, 15])) if have else -9
    # previous-tick row of the same opponent
    k_prev = [k for k in range(5) if Ep[k, 4] > 0.5 and int(round(Ep[k, 15])) == opp_id]
    ep = Ep[k_prev[0]] if k_prev else E[0]
    me_v = o[2:4] * P_VEL
    op_v = E[0, 2:4] * P_VEL
    me_P, op_P = o[4:14], E[0, 5:15]
    me_Pp, op_Pp = p[4:14], ep[5:15]
    me_pos = o[0:2] * half
    op_pos = me_pos + rel
    lb = o[271:275]
    lo, hi = lb[0:2] * half, lb[2:4] * half

    def zone(pos):
        out = np.maximum(lo - pos, 0) + np.maximum(pos - hi, 0)
        margin = float(np.min(np.concatenate([pos - lo, hi - pos])))
        return float(np.linalg.norm(out)), float(np.clip(margin, -5, 5))

    Dk = o[95:239].reshape(12, 12)

    def discs(victim_rel, victim_id):
        """min current / predicted (4 ticks) distance of a lethal disc not owned by the victim, and its speed."""
        best_now, best_pred, spd = 9.0, 9.0, 0.0
        for k in range(12):
            if Dk[k, 6] < 0.5 or Dk[k, 10] > 0.5:
                continue
            if int(round(Dk[k, 8])) == victim_id:
                continue
            v = Dk[k, 2:4] * B_VEL
            s = float(np.linalg.norm(v))
            if s < LETHAL:
                continue
            q = Dk[k, 0:2] * size - victim_rel
            now = float(np.linalg.norm(q))
            pred = min(float(np.linalg.norm(q + v * t / 60.0)) for t in (1, 2, 3, 4))
            if min(now, pred) < min(best_now, best_pred):
                best_now, best_pred, spd = now, pred, s
        return [min(best_now, 9.0), min(best_pred, 9.0), spd / B_VEL]

    def block(vP, vPp, aP, aPp, v_to_a, a_vel, v_vel, v_rel, v_id, v_pos, hazard):
        # victim flags: dashing, slashing, stunned, falling, oob, armed, charging (now + prev for the action ones)
        vf = [vP[5], vP[6], vP[7], vP[8], vP[9], vP[2], vP[3], vPp[5], vPp[6], vPp[7]]
        af = [aP[5], aP[6], aP[7], aP[2], aPp[5], aPp[6]]  # attacker dashing, slashing, stunned, armed, prev
        a_aim = float(np.dot(aP[0:2], -v_to_a))  # attacker facing towards the victim
        v_aim = float(np.dot(vP[0:2], v_to_a))  # victim facing towards the attacker
        close_a = float(np.dot(a_vel, -v_to_a)) / P_VEL  # attacker moving at victim
        close_v = float(np.dot(v_vel, v_to_a)) / P_VEL
        zo, zm = zone(v_pos)
        return vf + af + [a_aim, v_aim, close_a, close_v, zo, zm, hazard] + discs(v_rel, v_id)

    hz = o[239:271].reshape(16, 2)[:, 1]
    my_haz = float(np.min(hz)) if hz.size else 1.0
    f_me = block(me_P, me_Pp, op_P, op_Pp, u, op_v, me_v, np.zeros(2, np.float32), my_id, me_pos, my_haz)
    f_op = block(op_P, op_Pp, me_P, me_Pp, -u, me_v, op_v, rel, opp_id, op_pos, 1.0)
    shared = [min(d, 20.0) / 10.0, float(d < SLASH_RANGE + 2 * PLAYER_R + 0.6), float(o[275]), float(o[276]) / 6.0, float(have)]
    return np.asarray(f_me + f_op + shared, np.float32)


# Mean round reward (win 1, draw 0.5) of each expert (net=D71, juker, mick) against each opponent of the eval pool,
# sel_eval matrix, 150 first-to-3 matches = 450-750 rounds per cell (DESIGN_LOG D77). Opponent archetypes for the
# mixture prior.
ARCHETYPES = {
    "d71": (0.501, 0.767, 0.482), "d64": (0.531, 0.835, 0.502), "d66": (0.530, 0.804, 0.520),
    "juker": (0.227, 0.501, 0.992), "mick": (0.520, 0.024, 0.485), "aimbot_1.0": (0.764, 0.611, 0.738),
}


def _lbeta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


class MixPrior:
    """Thompson sampling with a mixture-of-Betas prior. The RPS loop makes the experts' win rates strongly
    correlated through the opponent's style (losing with the net says "juker-like", so try mick, not juker);
    independent Betas cannot express that. Each component is an archetype opponent (Beta(s*m, s*(1-m)) per expert,
    m from ARCHETYPES) plus a flat Beta(1,1) 'unknown style' component for bots unlike any we have. Evidence
    (fractional wins S_e / losses F_e) reweights components by their marginal likelihood; a choice samples a
    component from the posterior, then each expert's win rate from that component's updated Beta, and plays the
    argmax. Round 1 of a match plays `opening` (the maximin expert over the archetypes) instead of a draw."""

    def __init__(self, names, strength: float = 8.0, unknown_w: float = 0.25, exclude=None, opening="mick",
                 explore: float = 1.0, base: dict | None = None):
        idx = {"net": 0, "juker": 1, "mick": 2}
        self.names = list(names)
        comps = []
        arch = {k: v for k, v in ARCHETYPES.items() if k != exclude}
        for k, m in arch.items():
            ab = {}
            for n in self.names:
                mm = min(max(m[idx[n]], 0.03), 0.97) if n in idx else 0.5
                ab[n] = (strength * mm, strength * (1 - mm))
            if unknown_w < 1.0:
                comps.append(((1 - unknown_w) / len(arch), ab))
        comps.append((unknown_w, {n: tuple((base or {}).get(n, (1.0, 1.0))) for n in self.names}))
        self.comps = comps
        self.S = {n: 0.0 for n in self.names}
        self.F = {n: 0.0 for n in self.names}
        self.opening = opening if opening in self.names else None
        self.explore = explore
        self.n = 0

    def update(self, name, r):
        self.S[name] += r
        self.F[name] += 1 - r
        self.n += 1

    def weights(self):
        lw = []
        for w0, ab in self.comps:
            l = math.log(w0)
            for n in self.names:
                a, b = ab[n]
                l += _lbeta(a + self.S[n], b + self.F[n]) - _lbeta(a, b)
            lw.append(l)
        lw = np.array(lw)
        w = np.exp(lw - lw.max())
        return w / w.sum()

    def choose(self, rng, gru_p=None, gru_s: float = 4.0):
        if self.n == 0 and self.opening and gru_p is None:
            return self.opening
        if gru_p is not None:  # phase 2: the GRU's opinion replaces the archetype mixture; the evidence stays
            d = {n: rng.beta((0.5 + gru_s * gru_p[n] + self.S[n]) / self.explore,
                             (0.5 + gru_s * (1 - gru_p[n]) + self.F[n]) / self.explore) for n in self.names}
            return max(self.names, key=lambda n: d[n])
        w = self.weights()
        c = int(rng.choice(len(w), p=w))
        ab = self.comps[c][1]
        d = {n: rng.beta((ab[n][0] + self.S[n]) / self.explore, (ab[n][1] + self.F[n]) / self.explore) for n in self.names}
        return max(self.names, key=lambda n: d[n])

    def state(self):
        return {"S": {k: round(v, 2) for k, v in self.S.items()}, "F": {k: round(v, 2) for k, v in self.F.items()},
                "w": [round(float(x), 3) for x in self.weights()]}


BW_DIM = 17

class BehaviourStream:
    """Opponent behaviour, aggregated per 0.5 s window from our own obs (nearest opponent). Phase-2 GRU input.
    Window features (BW_DIM): distance mean / min, their closing speed and speed, share of ticks dashing /
    slashing / armed / charging / disc in flight / facing us, dash and slash starts, slash starts from beyond
    reach (whiffs, early commits), dash starts from far, share of ticks within 4 units, our own dash + slash
    starts, sudden death."""
    WIN = 30

    def __init__(self):
        self.windows: list = []
        self.acc = np.zeros(BW_DIM, np.float64)
        self.acc[1] = 9.9
        self.n = 0
        self.prev = {}
        self.my_prev = (False, False)

    def update(self, o: np.ndarray, size: np.ndarray) -> None:
        E = o[15:95].reshape(5, 16)
        f = np.zeros(BW_DIM, np.float64)
        f[16] = o[275]
        sd, ss = o[9] > 0.5, o[10] > 0.5
        f[15] = float(sd and not self.my_prev[0]) + float(ss and not self.my_prev[1])
        self.my_prev = (sd, ss)
        if E[0, 4] > 0.5:
            rel = E[0, 0:2] * size
            d = float(np.linalg.norm(rel))
            u = rel / max(d, 1e-4)
            v = E[0, 2:4] * P_VEL
            pid = int(round(E[0, 15]))
            da, sl = E[0, 10] > 0.5, E[0, 11] > 0.5
            pda, psl = self.prev.get(pid, (False, False))
            self.prev[pid] = (da, sl)
            D = o[95:239].reshape(12, 12)
            fly = any(D[k, 6] > 0.5 and int(round(D[k, 8])) == pid and D[k, 10] < 0.5 for k in range(12))
            f[0:16] = [min(d, 30.0) / 10.0, min(d, 30.0) / 10.0, float(np.dot(v, -u)) / P_VEL, float(np.linalg.norm(v)) / P_VEL,
                       float(da), float(sl), float(da and not pda), float(sl and not psl), E[0, 7], E[0, 8], float(fly),
                       float(np.dot(E[0, 5:7], -u) > 0.8), float(sl and not psl and d > 3.5), float(da and not pda and d > 8.0),
                       float(d < 4.0), f[15]]
            self.acc[1] = min(self.acc[1], f[1])
            f[1] = 0.0
        self.acc += f
        self.n += 1
        if self.n >= self.WIN:
            self.flush()

    def flush(self) -> None:
        if self.n == 0:
            return
        w = self.acc / self.n
        w[1] = self.acc[1] if self.acc[1] < 9.9 else 3.0
        for i in (6, 7, 12, 13, 15):  # counts per window, not means
            w[i] = self.acc[i]
        self.windows.append(w.astype(np.float32))
        self.acc[:] = 0
        self.acc[1] = 9.9
        self.n = 0


class OutcomeModel:
    """P(we died on the round's last tick | our last two obs): numpy MLP from selector_outcome.npz."""

    def __init__(self, path=OUTCOME_MODEL):
        self.ok = False
        try:
            with np.load(path) as w:
                self.w = {k: w[k].astype(np.float32) for k in w.files}
            self.ok = True
        except (OSError, KeyError, ValueError):
            pass

    def p_died(self, prev, last, size) -> float:
        f = outcome_feats(prev, last, size)
        if not self.ok:  # crude fallback: whoever is more exposed
            return 0.5
        x = (f - self.w["mu"]) / self.w["sd"]
        # symmetric: average P(me died) and 1 - P(opp died) using the swapped blocks
        n = (x.shape[0] - 5) // 2
        xs = np.concatenate([x[n:2 * n], x[:n], x[2 * n:]])
        return 0.5 * (self._f(x) + 1.0 - self._f(xs))

    def _f(self, x):
        h = x
        i = 0
        while f"W{i}" in self.w:
            h = h @ self.w[f"W{i}"] + self.w[f"b{i}"]
            if f"W{i + 1}" in self.w:
                h = np.maximum(h, 0.0)
            i += 1
        return float(1.0 / (1.0 + np.exp(-float(np.clip(h.reshape(-1)[0], -30, 30)))))


class Selector:
    obs_version = 2

    def __init__(self, weights: str | None = None, prior: str | dict = "mix", explore: float = 1.0, seed: int = 0,
                 experts: str = "net,juker,mick", fixed: str | None = None, first_to: int = 3, ffa_rounds: int = 5,
                 outcome_model: str | None = None, record: bool = False, gru: str | None = None,
                 gru_s: float = 4.0, opening: str | None = "mick", strength: float = 8.0, unknown_w: float = 0.25,
                 switch_t: float | None = None, switch_margin: float = 0.2, shadow: str = "juker") -> None:
        from allen_bot.juker import Juker
        from allen_bot.mickbot import MickBot
        from allen_bot.submission_v2 import AllenBotV2

        w = weights or DEFAULT_NET
        if not os.path.exists(w):  # repo-local fallback for other machines
            w = str(HERE / "weights_v2.npz")
        names = [e for e in experts.split(",") if e]
        self.names = names
        mk = {"net": lambda: AllenBotV2(weights_path=w, seed=seed), "juker": lambda: Juker(seed=seed),
              "mick": lambda: MickBot(seed=seed)}
        self.ex = {n: mk[n]() for n in names}
        if "juker" in self.ex and "mick" in self.ex:  # share the per-arena nav / grid / wall caches (built once)
            j, m = self.ex["juker"], self.ex["mick"]
            j._nav_cache, j._grid_cache, j._walls_cache = m._nav_cache, m._grid_cache, m._walls_cache
        if prior == "mix":
            mk_kw = dict(strength=strength, unknown_w=unknown_w)
        else:  # independent Betas: only the 'unknown' component, with the given pseudo-counts
            pr = PRIORS[prior] if isinstance(prior, str) else prior
            mk_kw = dict(unknown_w=1.0, base={n: tuple(float(x) for x in pr.get(n, (1.0, 1.0))) for n in names})
        self.explore = max(float(explore), 1e-3)
        self._mp_kw = dict(opening=opening, explore=self.explore, **mk_kw)
        self.seed = int(seed)
        self.fixed = fixed
        self.first_to = int(first_to)
        self.ffa_rounds = int(ffa_rounds)
        self.om = OutcomeModel(outcome_model or OUTCOME_MODEL)
        self.size = np.array([32.0, 32.0], np.float32)
        self.record = bool(record)
        self.gru = None
        self.gru_s = float(gru_s)
        if gru:
            from allen_bot.opp_gru import OppGRU
            gp = gru if os.path.isabs(gru) else str(HERE / gru)
            self.gru = OppGRU(gp)
        self.gru_p = None
        # phase 2 mid-round switch: shadow experts get every act() while inactive (their trackers stay valid), and
        # once the round is switch_t s old the GRU may hand the round to one of them (once, if it beats the active
        # expert's predicted win rate by switch_margin)
        self.switch_t = None if switch_t is None else float(switch_t)
        self.switch_margin = float(switch_margin)
        self.shadow = [n for n in shadow.split(",") if n in self.ex] if self.switch_t is not None else []
        self.matches = 0
        self.log: list = []
        self._new_match(None, None)
        self.arena_key = None
        self.round_seed = None
        self._round_reset()

    # ------------------------------------------------------------------ bookkeeping
    def _new_match(self, arena_key, n_opp):
        self.mp = MixPrior(self.names, **self._mp_kw)
        self.m_arena, self.m_nopp = arena_key, n_opp
        self.m_rounds = 0
        self.W = self.L = 0
        self.matches += 1
        if getattr(self, "gru", None) is not None:
            self.gru.reset()

    def _round_reset(self):
        self.n_acts = 0
        self.prev = self.last = None
        self.cur = None
        self.cur_name = None
        self.n_opp0 = None
        self.bs = BehaviourStream()
        self.switched = None

    def _close_round(self):
        """Score the round that just ended (if it was real) and update the match posterior."""
        if self.n_acts == 0:
            return
        if self.n_acts < MIN_TICKS or self.cur_name is None:
            self._round_reset()
            return
        o = self.last
        n0 = max(int(self.n_opp0 or 1), 1)
        k = int(round(float(np.clip(o[276], 0, 6)))) - 1  # opponents alive on our last tick
        timeout = self.n_acts >= TIMEOUT_TICKS - 5
        p_died = None
        if timeout:
            r = 0.5 if n0 == 1 else 1.0 - 0.5 * k / n0
            draw = True
        elif k >= 2:  # the round would still be running if we were alive: we died with k opponents left
            r = (n0 - k) / n0
            draw = False
            p_died = 1.0
        elif k <= 0:
            r, draw, p_died = 1.0, False, 0.0
        else:  # final 1v1 exchange: same last obs for winner and loser -> outcome model
            p_died = self.om.p_died(self.prev, o, self.size)
            r = 1.0 - p_died / n0
            draw = False
        self.mp.update(self.cur_name, float(r))
        if n0 == 1 and not draw:
            if p_died is not None and p_died >= 0.5:
                self.L += 1
            else:
                self.W += 1
        self.m_rounds += 1
        self.log.append((self.matches, self.cur_name, round(float(r), 3), self.n_acts, self.switched))
        del self.log[:-64]
        self._round_reset()

    def _begin_round(self, obs):
        n_opp = max(int(round(float(np.clip(obs[276], 0, 6)))) - 1, 1)
        new = (self.m_rounds > 0 and (
            (self.arena_key is not None and self.m_arena is not None and self.arena_key != self.m_arena)
            or n_opp != self.m_nopp
            or (n_opp == 1 and (max(self.W, self.L) >= self.first_to or self.m_rounds >= 2 * self.first_to - 1 + 4))
            or (n_opp > 1 and self.m_rounds >= self.ffa_rounds)))
        if new:
            self._new_match(self.arena_key, n_opp)
        else:
            self.m_arena = self.arena_key if self.m_arena is None else self.m_arena
            self.m_nopp = n_opp
        self.n_opp0 = n_opp
        self.gru_p = None
        if self.gru is not None and n_opp == 1:
            from allen_bot.opp_gru import OppGRU
            self.gru.step(OppGRU.sep_input())
            self.gru_p = self.gru.probs()
        self.cur_name = self._choose()
        self.cur_idx = EXPERTS.index(self.cur_name) if self.cur_name in EXPERTS else None
        self.fed = 0
        self.cur = self.ex[self.cur_name]

    def _choose(self) -> str:
        if self.fixed == "random":  # data generation: uniform expert per round
            rng = np.random.default_rng(zlib.crc32(repr((self.round_seed, self.seed, self.matches, self.m_rounds)).encode()))
            return self.names[int(rng.integers(len(self.names)))]
        if self.fixed:
            return self.fixed
        # deterministic per (reset seed, match state): a discarded short round leaves the choice unchanged
        key = repr((self.round_seed if self.round_seed is not None else self.seed, self.matches, self.m_rounds,
                    [(round(self.mp.S[n], 4), round(self.mp.F[n], 4)) for n in self.names]))
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        gp = None
        if self.gru_p is not None:
            gp = {n: float(self.gru_p[EXPERTS.index(n)]) for n in self.names}
        return self.mp.choose(rng, gru_p=gp, gru_s=self.gru_s)

    # ------------------------------------------------------------------ hooks
    def reset(self, seed: int | None = None) -> None:
        self._close_round()
        self.round_seed = seed
        for n, e in self.ex.items():
            try:
                e.reset(seed=seed)
            except TypeError:
                e.reset()

    def on_round_start(self, map_info: dict) -> None:
        self._close_round()
        if isinstance(map_info, dict):
            if map_info.get("size") is not None:
                self.size = np.asarray(map_info["size"], np.float32).reshape(2)
            aid = map_info.get("arena_id")
            if not isinstance(aid, str):
                aid = zlib.crc32(repr((map_info.get("bounds"), len(map_info.get("solid_walls") or []))).encode())
            self.arena_key = aid
        for e in self.ex.values():
            e.on_round_start(map_info)

    def observe_map(self, map_state: dict) -> None:
        for e in self.ex.values():
            fn = getattr(e, "observe_map", None)
            if fn is not None:
                fn(map_state)

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, np.float32).reshape(-1)
        if self.n_acts == 0:
            self._begin_round(np.nan_to_num(o))
        self.n_acts += 1
        self.prev, self.last = self.last, np.nan_to_num(o).copy()
        if self.record or self.gru is not None:
            self.bs.update(self.last, self.size)
            if self.gru is not None and self.n_opp0 == 1:
                from allen_bot.opp_gru import OppGRU
                while self.fed < len(self.bs.windows):
                    self.gru.step(OppGRU.window_input(self.bs.windows[self.fed], self.cur_idx))
                    self.fed += 1
                    if self.shadow and self.switched is None and self.n_acts >= self.switch_t * 60:
                        p = self.gru.probs()
                        cands = [n for n in self.shadow if n != self.cur_name]
                        if cands and self.cur_idx is not None:
                            best = max(cands, key=lambda n: p[EXPERTS.index(n)])
                            if p[EXPERTS.index(best)] - p[self.cur_idx] > self.switch_margin:
                                self.switched = (self.cur_name, best, self.n_acts)
                                self.cur_name, self.cur = best, self.ex[best]
                                self.cur_idx = EXPERTS.index(best)
        if self.shadow and self.n_opp0 == 1:
            for n in self.shadow:
                if n != self.cur_name:
                    self.ex[n].act(o)
        a = np.asarray(self.cur.act(o), np.float32).reshape(-1)
        if a.shape[0] != 5:
            a = np.zeros(5, np.float32)
        a = np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(a, [-1, -1, 0, 0, 0], [1, 1, 1, 1, 1]).astype(np.float32)

    def debug_state(self):
        return dict(matches=self.matches, mp=self.mp.state(), W=self.W, L=self.L, log=self.log[-12:])
