"""D228: a bigger net that plays exactly like the small one:   python -m allen_bot.widen OUT.pt IN.pt HIDDEN LSTM   (D235: OUT.pt IN.pt res N: N residual blocks)
The old weights stay where they were. New units listen (their own weights are a fresh net's), but nothing old listens to them yet (zeros),
so every move and every value is the same until training finds a use for them."""
import sys

import torch

from allen_bot.mapchange import CHANGE_W
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_obs_dim


def widen(sd: dict, hidden: int, lstm: int, seed: int = 0) -> dict:
    a = arch_from_state_dict(sd); h0, w0 = a["hidden"], a["lstm"]
    if not (hidden >= h0 and lstm >= w0 > 0): raise ValueError(f"from {h0}/{w0} only upwards, and only nets with an LSTM")
    if a["depth"] < 1 or a["norm"] or a["router"] or a["attn"] or a["res"]: raise ValueError("not built for trunk norm, own router, attention or residual blocks: they mix the units")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed); fresh = AllenPolicy(obs_dim=ckpt_obs_dim(sd), **{**a, "hidden": hidden, "lstm": lstm}).state_dict()
        out = {}
        for k, v in sd.items():
            if not any(x in k for x in ("_enc.trunk.", "_enc.core.", "actor_heads.", "critic_head.")): out[k] = v.clone(); continue  # the encoders keep their size
            n = fresh.get(k)
            if k.startswith("critic_enc.trunk.") or k.startswith("critic_head."):  # another input width than a fresh one without private inputs
                i, o = (v.shape[1] if ".trunk.0." in k else hidden, 1 if "head" in k else hidden) if v.dim() == 2 else (1, 1 if "head" in k else hidden)
                n = torch.nn.init.orthogonal_(torch.empty(o, i), 2 ** .5) if v.dim() == 2 else torch.zeros(o)
            if n is None or n.shape == v.shape: out[k] = v.clone(); continue
            n = n.clone()
            if ".lstm." in k:  # four gates one below the other, each w wide
                for g in range(4):
                    if v.dim() == 1: n[g * lstm:g * lstm + w0] = v[g * w0:(g + 1) * w0]
                    else: n[g * lstm:g * lstm + w0] = 0; n[g * lstm:g * lstm + w0, :v.shape[1]] = v[g * w0:(g + 1) * w0]
            elif v.dim() == 1: n[:len(v)] = v
            else: n[:v.shape[0]] = 0; n[:v.shape[0], :v.shape[1]] = v
            if k == "actor_enc.core.out.weight": n[h0:] = 0  # the memory adds nothing to the new units either, as in a fresh net
            out[k] = n
    return out


def add_res(sd: dict, n: int, seed: int = 0) -> dict:
    """D235: n residual blocks behind both trunks. Their last layer is zero, so nothing changes until training finds a use for them."""
    a = arch_from_state_dict(sd); out = {k: v.clone() for k, v in sd.items()}
    if a["res"]: raise ValueError("it has residual blocks already")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed); fresh = AllenPolicy(obs_dim=ckpt_obs_dim(sd), **{**a, "res": n}).state_dict()
    has = {k.split(".")[0] for k in sd}  # an actor alone gets no critic blocks
    return out | {k: v for k, v in fresh.items() if "_enc.res." in k and k.split(".")[0] in has}


def _deaf_seer(out: dict, inputs) -> None:
    """D269: the finished prediction net (seer.py) learned without these inputs: it does not listen there. The auto router's net holds the same one under its own name."""
    from allen_bot.seer import places
    for k in out:
        if k.startswith("actor_enc.") and k.endswith("seer.w0"): out[k][:, places(inputs)] = 0


def add_seat(sd: dict) -> dict:
    """D237: the same net, told whether it moves before the enemy. The weights at that place, where nothing but 0 ever came in, start at 0, so nothing changes (but for a look or two while he falls) until training finds a use for it."""
    from allen_bot.features import SEAT_AT
    a = arch_from_state_dict(sd); out = {k: v.clone() for k, v in sd.items()}
    if a["seat"] or a["fight"] or not a["true"]: raise ValueError("it is told already, or it has the fight inputs, or not the true ones")
    for k in ["actor_enc"] + ["critic_enc"] * any(x.startswith("critic_enc.") for x in out):  # a name that is not there is an error, never skipped
        out[f"{k}.self_enc.0.weight"][:, SEAT_AT] = 0
    if a["router"]: out["actor_enc.router.enc.self_enc.0.weight"][:, SEAT_AT] = 0  # it reads the same inputs
    out["actor_enc.seat_input"] = torch.tensor(1.0); _deaf_seer(out, [SEAT_AT])
    return out


def add_shield(sd: dict) -> dict:
    """D240: the same net, told who has a shield. The weights at those two places start at 0: it plays as before (but for a look or two while somebody falls) until training finds a use for them."""
    from allen_bot.features import MY_SHIELD_AT, OPP_SHIELD
    a = arch_from_state_dict(sd); out = {k: v.clone() for k, v in sd.items()}
    if a["shield"] or a["ready"] or not a["true"]: raise ValueError("it is told already, or it has the ready inputs, or not the true ones")
    for k in ["actor_enc"] + ["critic_enc"] * any(x.startswith("critic_enc.") for x in out):
        out[f"{k}.self_enc.0.weight"][:, MY_SHIELD_AT] = 0
        out[f"{k}.opp_enc.net.0.weight"][:, OPP_SHIELD] = 0
    if a["router"]: out["actor_enc.router.enc.self_enc.0.weight"][:, MY_SHIELD_AT] = 0; out["actor_enc.router.enc.opp_enc.net.0.weight"][:, OPP_SHIELD] = 0
    out["actor_enc.shield_input"] = torch.tensor(1.0)
    return out


def add_push(sd: dict) -> dict:
    """D262: the same net, told who is thrown into water or over the border if we clash. Nothing but 0 came in at those places unless it charges; their weights start at 0, so it plays as before."""
    from allen_bot.pushes import PUSH_AT
    a = arch_from_state_dict(sd); out = {k: v.clone() for k, v in sd.items()}
    if a["push"] or a["ready"] or not (a["true"] and a["menu"]): raise ValueError("it is told already, or it has the ready inputs, or not the true inputs, or not the menu")
    for k in ["actor_enc"] + ["critic_enc"] * any(x.startswith("critic_enc.") for x in out): out[f"{k}.self_enc.0.weight"][:, PUSH_AT] = 0
    if a["router"]: out["actor_enc.router.enc.self_enc.0.weight"][:, PUSH_AT] = 0
    out["actor_enc.push_input"] = torch.tensor(1.0); _deaf_seer(out, PUSH_AT)
    return out


def _room(w: torch.Tensor, n: int, sd: dict, enc: str, later: dict) -> torch.Tensor:
    """n new inputs of the trunk, with weights of 0, in front of those that come later in ObsV2Encoder.forward (name of the input -> how many) if the net has them already"""
    at = w.shape[1] - sum(k for name, k in later.items() if enc + name in sd)
    return torch.cat([w[:, :at], torch.zeros(w.shape[0], n), w[:, at:]], 1)


def add_edge(sd: dict) -> dict:
    """D264: the same net, told where each dash lands. The weights of the new inputs start at 0: move for move as before."""
    from allen_bot.edges import EDGE_W
    from allen_bot.mapindex import INDEX_W
    from allen_bot.navigator import NAV_W
    if "actor_enc.edge_input" in sd: raise ValueError("it is told already")
    out = {k: v.clone() for k, v in sd.items()}
    for e in ["actor_enc."] + ["actor_enc.router.enc."] * ("actor_enc.router.head.weight" in sd):  # the auto router's net reads the same inputs
        t = e + "trunk.0.weight"; out[t] = _room(sd[t], EDGE_W, sd, e, {"nav_input": NAV_W, "map_input": INDEX_W, "change_input": CHANGE_W}); out[e + "edge_input"] = torch.tensor(1.0)
    return out


def add_nav(sd: dict) -> dict:
    """D286: the same net, told which way the navigator leads. The weights of the new inputs start at 0: move for move as before."""
    from allen_bot.mapindex import INDEX_W
    from allen_bot.navigator import NAV_W
    if "actor_enc.nav_input" in sd or "actor_enc.goals" in sd: raise ValueError("it is told already, or it has places of its own (--goals)")
    out = {k: v.clone() for k, v in sd.items()}; t = "actor_enc.trunk.0.weight"
    out[t] = _room(sd[t], NAV_W, sd, "actor_enc.", {"map_input": INDEX_W, "change_input": CHANGE_W}); out["actor_enc.nav_input"] = torch.tensor(1.0)
    return out


def add_index(sd: dict) -> dict:
    """D308: the same net, told which map this is. The weights of the new inputs start at 0: move for move as before."""
    from allen_bot.mapindex import INDEX_W
    if "actor_enc.map_input" in sd: raise ValueError("it is told already")
    out = {k: v.clone() for k, v in sd.items()}; t = "actor_enc.trunk.0.weight"
    out[t] = _room(sd[t], INDEX_W, sd, "actor_enc.", {"change_input": CHANGE_W}); out["actor_enc.map_input"] = torch.tensor(1.0)
    return out


def add_change(sd: dict) -> dict:
    """Row 228: the same net, told that the walls are moving. The weights of the new inputs start at 0: move for move as before."""
    if "actor_enc.change_input" in sd: raise ValueError("it is told already")
    out = {k: v.clone() for k, v in sd.items()}; t = "actor_enc.trunk.0.weight"
    out[t] = torch.cat([sd[t], torch.zeros(sd[t].shape[0], CHANGE_W)], 1); out["actor_enc.change_input"] = torch.tensor(1.0)
    return out


CHARGE_START = -6.0  # with menu.KEEP = 3: a charge goes on with 5%, about as rarely as before


def add_hold(sd: dict) -> dict:
    """D297: the same net with "keep holding, or stop?" (--hold). Everything that starts a recall or a charge is as before. A recall that has begun goes on with 95% a
    decision, .7 s on average: nothing moves before .22 s, and a net that draws anew 30 times a second never got there. A charge goes on with 5%: it hardly charges, and a habit of it is nothing to start with."""
    a = arch_from_state_dict(sd)
    if not a["menu"] or a["keep"] or a["goals"] or a["walks"]: raise ValueError("it has the question already, no menu, places of its own (--goals), or walks it holds (--move-hold)")
    out = {k: v.clone() for k, v in sd.items()} | {"actor_enc.keep": torch.tensor(1.0)}
    for i, start in ((1, CHARGE_START), (2, 0.0)):  # outputs the menu left without a job: what they hold is what a fresh net had
        out[f"actor_heads.{i}.weight"].zero_(); out[f"actor_heads.{i}.bias"].fill_(start)
    return out


def add_style(sd: dict, heads: int = 4, seed: int = 0) -> dict:
    """D255: the same net, told how the enemy plays, with `heads` more move heads mixed by it. Gates and the new inputs' weights start at 0: move for move as before."""
    a = arch_from_state_dict(sd)
    if a["style"] or not any(k.startswith("critic_enc.") for k in sd): raise ValueError("it is told already, or it is an actor alone")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed); fresh = AllenPolicy(obs_dim=ckpt_obs_dim(sd), **{**a, "style": heads}).state_dict()
    out = {k: v.clone() for k, v in sd.items()}; t = "actor_enc.trunk.0.weight"
    out[t] = torch.cat([sd[t], torch.zeros(sd[t].shape[0], fresh[t].shape[1] - sd[t].shape[1])], 1)
    for k in ("actor_heads.0.weight", "actor_heads.0.bias"): out[k] = torch.cat([sd[k], fresh[k][len(sd[k]):]])
    for k in ("actor_enc.style_gate.weight", "critic_enc.label_in.weight"): out[k] = torch.zeros_like(fresh[k])
    return out


if __name__ == "__main__":
    if sys.argv[3] == "hold":  # OUT.pt IN.pt hold
        torch.save(add_hold(torch.load(sys.argv[2], map_location="cpu", weights_only=True)), sys.argv[1]); print("asked whether it keeps holding:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "style":  # OUT.pt IN.pt style HEADS
        torch.save(add_style(torch.load(sys.argv[2], map_location="cpu", weights_only=True), int(sys.argv[4])), sys.argv[1]); print("told how the enemy plays:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "change":  # OUT.pt IN.pt change
        torch.save(add_change(torch.load(sys.argv[2], map_location="cpu", weights_only=True)), sys.argv[1]); print("told that the walls are moving:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "index":  # OUT.pt IN.pt index
        torch.save(add_index(torch.load(sys.argv[2], map_location="cpu", weights_only=True)), sys.argv[1]); print("told which map this is:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "nav":  # OUT.pt IN.pt nav
        torch.save(add_nav(torch.load(sys.argv[2], map_location="cpu", weights_only=True)), sys.argv[1]); print("told which way the navigator leads:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "edge":  # OUT.pt IN.pt edge
        torch.save(add_edge(torch.load(sys.argv[2], map_location="cpu", weights_only=True)), sys.argv[1]); print("told where each dash lands:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "push":  # OUT.pt IN.pt push
        torch.save(add_push(torch.load(sys.argv[2], map_location="cpu", weights_only=True)), sys.argv[1]); print("told who falls if we clash:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "shield":  # OUT.pt IN.pt shield
        torch.save(add_shield(torch.load(sys.argv[2], map_location="cpu", weights_only=True)), sys.argv[1]); print("told who has a shield:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "map":  # OUT.pt IN.pt map: the same weights, from now on with the map as it really ends (D243). It plays a little differently at open borders until it has learned them
        src = torch.load(sys.argv[2], map_location="cpu", weights_only=True); assert "actor_enc.true_inputs" in src and "actor_enc.map_truth" not in src
        torch.save(src | {"actor_enc.map_truth": torch.tensor(1.0)}, sys.argv[1]); print("sees where the map ends:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "route":  # OUT.pt IN.pt route: the same weights, from now on the arrow to the enemy and the navigator only lead where his body fits (D272)
        src = torch.load(sys.argv[2], map_location="cpu", weights_only=True); assert "actor_enc.true_inputs" in src and "actor_enc.body_route" not in src
        torch.save(src | {"actor_enc.body_route": torch.tensor(1.0)}, sys.argv[1]); print("led only where its body fits:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "way":  # OUT.pt IN.pt way: the same weights, from now on the direction to its own disc is the way to walk there (D270). It plays differently from the start wherever a wall or water is between
        src = torch.load(sys.argv[2], map_location="cpu", weights_only=True); assert "actor_enc.true_inputs" in src and "actor_enc.disc_way" not in src
        torch.save(src | {"actor_enc.disc_way": torch.tensor(1.0)}, sys.argv[1]); print("shown the way to its disc:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "clock":  # OUT.pt IN.pt clock: the same weights, from now on with the repaired dash clocks (D239)
        src = torch.load(sys.argv[2], map_location="cpu", weights_only=True); assert "actor_enc.true_inputs" in src and "actor_enc.dash_clock" not in src
        torch.save(src | {"actor_enc.dash_clock": torch.tensor(1.0)}, sys.argv[1]); print("repaired dash clocks:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "seat":  # OUT.pt IN.pt seat
        torch.save(add_seat(torch.load(sys.argv[2], map_location="cpu", weights_only=True)), sys.argv[1]); print("told its seat:", sys.argv[1]); sys.exit()
    if sys.argv[3] == "res":  # OUT.pt IN.pt res N
        src = torch.load(sys.argv[2], map_location="cpu", weights_only=True); new = add_res(src, int(sys.argv[4])); torch.save(new, sys.argv[1])
        n = lambda s, w: sum(v.numel() for k, v in s.items() if k.startswith(w) and k != "actor_enc.obs_mask"); print(*(f"{w} {n(src, w):,} -> {n(new, w):,}" for w in ("actor", "critic")), sys.argv[1]); sys.exit()
    src = torch.load(sys.argv[2], map_location="cpu", weights_only=True); new = widen(src, int(sys.argv[3]), int(sys.argv[4])); torch.save(new, sys.argv[1])
    n = lambda s: sum(v.numel() for k, v in s.items() if k.startswith("actor") and k != "actor_enc.obs_mask"); print(f"actor {n(src):,} -> {n(new):,} weights, {sys.argv[1]}")
