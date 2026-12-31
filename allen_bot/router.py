"""D185 (Allen): the auto router as a net of its own. It picks the place, the navigator (routes.py, goals.py) leads there, the main net picks the moves.

  sees     what the main net sees, and what the prediction net says (--seer); own encoder, own memory if wanted (--router-lstm W)
  learns   apart from the main net (Coach): only from moments up to NEAR decisions before a kill or a death, once it is known how they ended.
           "We shouldn't train the auto router on that type of data because that just adds noise." No pay for walking: that is the main net's.
It lives at actor_enc.router, so checkpoints, the workers and the match bot carry it along; the main net's update never touches it."""
from __future__ import annotations

import torch
import torch.nn as nn

from allen_bot.edges import EDGE_W
from allen_bot.goals import N_GOALS, block, spread

AHEAD, NEAR, LAM = 96, 90, 0.99  # decisions (30 a second)
SHARP = 200.0  # how a rating becomes odds (taught)


class Router(nn.Module):
    def __init__(self, enc: nn.Module, hidden: int, lstm: int = 0):
        """enc: an ObsV2Encoder with the main net's extra inputs."""
        super().__init__()
        from allen_bot.policy import layer
        self.enc, self.lstm, self.head = enc, int(lstm), layer(hidden, N_GOALS, std=0.01)
        if lstm:
            from allen_bot.lstm import Core
            self.core = Core(hidden, lstm)

    def step(self, obs: torch.Tensor, state: torch.Tensor | None):
        x = self.enc(obs)
        if self.lstm:
            x, state = self.core(x[None], state)
            x = x[0]
        return block(self.head(x), obs, torch), state

    def run(self, obs: torch.Tensor, fresh: torch.Tensor, state: torch.Tensor | None) -> torch.Tensor:
        """obs (T, B, D), fresh (T, B): first row of a round -> logits (T*B, places)"""
        T, B = fresh.shape
        f = obs.reshape(T * B, -1).float(); x = self.enc(f)
        if self.lstm:
            y, out = x.reshape(T, B, -1), []
            for t in range(T):
                h, state = self.core(y[t:t + 1], state * (~fresh[t]).float()[None, :, None]); out.append(h[0])
            x = torch.stack(out).reshape(T * B, -1)
        return block(self.head(x), f, torch)


def near_the_end(event: torch.Tensor, fresh: torch.Tensor, near: int = NEAR) -> torch.Tensor:
    """(T, B): does a kill or a death come within `near` decisions, in the same round?"""
    out, left = torch.zeros_like(event), torch.full_like(event[0], near + 1, dtype=torch.long)
    for t in reversed(range(len(event))):
        left = torch.where(event[t], 0, left + 1)
        out[t] = left <= near
        left = torch.where(fresh[t], near + 1, left)  # the row before belongs to another round
    return out


def taught(router: Router, path: str, sharp: float = SHARP, unheard: tuple = ()) -> None:
    """D187: puts in a router that learned from rated places (routerfit.py, kind own). It says ratings, the game draws from odds: a place rated .01
    better gets e^2 times the odds, so the best one nearly always wins, as in the rounds that were tested. No training afterwards.
    unheard: places of the first layer where the net it goes into hears more than the router did when it was taught (D269): their weights become 0."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    if d["kind"] != "own":
        raise ValueError(f"{path}: kind {d['kind']}, only a net of its own can be put into another bot")
    sd, k = dict(d["router"]), "enc.trunk.0.weight"; late = 0
    if hasattr(router.enc, "edge_input") and "enc.edge_input" not in sd:  # D269: taught before the dash edges, which are the last of all
        late, sd["enc.edge_input"] = EDGE_W, torch.tensor(1.0)
    old, want = sd[k], router.enc.trunk[0].weight.shape[1] - late
    if want - old.shape[1] == N_GOALS and not hasattr(router.enc, "style_gate"):  # taught before D204: the last inputs of the places (does a dash there fit) are new to him and stay without a word
        from allen_bot.recall import SEER_W
        i = old.shape[1] - SEER_W * hasattr(router.enc, "seer"); sd[k] = torch.cat([old[:, :i], old.new_zeros(len(old), N_GOALS), old[:, i:]], 1)
    sd[k] = torch.cat([sd[k], old.new_zeros(len(old), late)], 1); router.load_state_dict(sd)
    with torch.no_grad():
        router.enc.self_enc[0].weight[:, list(unheard)] = 0
        if hasattr(router.enc, "seer"): router.enc.seer.deaf(unheard)  # it came in anew with the file
        router.head.weight.mul_(sharp); router.head.bias.mul_(sharp)
    for p in router.parameters():
        p.requires_grad_(False)


class Coach:
    """The router's own training: every AHEAD decisions, on the AHEAD decisions before those, whose ends are known by now."""

    def __init__(self, router: Router, T: int, gamma: float, ent: float, lr: float = 1e-3, epochs: int = 2, seats: int = 16, clip: float = 0.2, kl: float = 0.01):
        """kl: how far one lesson should move him; the learning rate follows it, as the main net's does. Fixed at 3e-4 he moved 60 times less than the main net."""
        if AHEAD % T:
            raise ValueError(f"--num-steps must divide {AHEAD}")
        self.r, self.n, self.gamma, self.ent, self.epochs, self.seats, self.clip, self.kl = router, AHEAD // T, gamma, ent, epochs, seats, clip, kl
        seer = {id(p) for p in router.enc.seer.parameters()} if hasattr(router.enc, "seer") else set()
        self.params = [p for p in router.parameters() if id(p) not in seer]; self.opt = torch.optim.Adam(self.params, lr, eps=1e-5); self.past: list[dict] = []

    @torch.no_grad()
    def add(self, obs, place, val, rew, term, mask, died, fresh, state) -> None:
        """One rollout (T, B, ..), with the net that played it: call before update(). rew: what the judge learns from (kills and deaths only)."""
        T, B = fresh.shape; lg = []
        lp = torch.empty(T, B, device=obs.device)
        for i in range(0, B, 128):
            j = slice(i, i + 128); d = torch.distributions.Categorical(logits=self.r.run(obs[:, j], fresh[:, j], state[:, j] if self.r.lstm else None), validate_args=False)
            lp[:, j] = d.log_prob(place[:, j].reshape(-1)).reshape(T, -1)
        self.past.append(dict(obs=obs.half(), place=place.clone(), logp=lp, val=val.clone(), rew=rew.clone(), term=term.clone(), mask=mask.clone(), event=(died | (rew > 0.5)) & mask, fresh=fresh.clone(), state=state.clone() if self.r.lstm else None))

    def update(self, next_val: torch.Tensor) -> dict:
        if len(self.past) < 2 * self.n:
            return {}
        from allen_bot.train_ppo import adapt_lr_for_kl, compute_masked_gae
        P, old = self.past, self.past[:self.n]; c = lambda k, q=P: torch.cat([p[k] for p in q])
        adv = compute_masked_gae(c("rew"), c("val"), c("term"), c("mask"), next_val, gamma=self.gamma, gae_lambda=LAM)[0][:AHEAD]
        use = near_the_end(c("event"), c("fresh"))[:AHEAD] & c("mask", old); self.past = P[self.n:]
        if int(use.sum()) < 64:
            return {"used": float(use.float().mean())}
        adv = (adv - adv[use].mean()) / (adv[use].std() + 1e-8)
        fresh, place, logp, state = c("fresh", old), c("place", old), c("logp", old), old[0]["state"]; B = fresh.shape[1]; kls, ents = [], []
        self.r.train()
        for _ in range(self.epochs):
            for s in torch.randperm(B, device=adv.device).split(self.seats):
                u = use[:, s].reshape(-1)
                if len(s) < self.seats or not bool(u.any()):
                    continue
                o = torch.cat([p["obs"][:, s] for p in old]); lg = self.r.run(o, fresh[:, s], state[:, s] if self.r.lstm else None)
                d = torch.distributions.Categorical(logits=lg, validate_args=False); lr_ = d.log_prob(place[:, s].reshape(-1)) - logp[:, s].reshape(-1); a = adv[:, s].reshape(-1); q = lr_.exp(); w = u.float() / u.sum()
                ent = (spread(lg, o.reshape(-1, o.shape[-1])) * mask_mean(c("mask", old)[:, s])).sum()
                loss = (torch.max(-a * q, -a * q.clamp(1 - self.clip, 1 + self.clip)) * w).sum() - self.ent * ent
                self.opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(self.params, 0.5); self.opt.step()
                kls.append((((q - 1) - lr_) * w).sum().detach()); ents.append(ent.detach())
            if float(torch.stack(kls[-(B // self.seats):]).mean()) > self.kl * 2.5:
                break
        kl = float(torch.stack(kls).mean()); g = self.opt.param_groups[0]
        g["lr"] = adapt_lr_for_kl(g["lr"], kl, self.kl, lr_min=1e-5, lr_max=3e-3, factor=1.5)
        return {"used": float(use.float().mean()), "lr": g["lr"], "kl": kl, "entropy": float(torch.stack(ents).mean())}


def mask_mean(m: torch.Tensor) -> torch.Tensor:
    m = m.reshape(-1).float()
    return m / m.sum().clamp(min=1)
