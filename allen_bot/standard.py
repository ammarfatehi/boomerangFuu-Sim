"""Every net we train gets the same inputs (Allen, 2026-12-31: "every single bot we train from now on needs to have these unified inputs. [...] these bots should all be given everything that they need").
This list is the only place that says which. xs.sh, the one door to a training, passes its arguments through here; a start net that lacks one of them is taught it first (widen.py: it plays as before until it learns to use it).
   python -m allen_bot.standard FOLDER ARGS...   -> the arguments, one a line; what was done goes to stderr. Exit 1: this training cannot have them, and it does not start.
A new input that proved true and harmless: one line in INPUTS, and the test of it in test_standard.py runs by itself. Until this file, D239 and D243 had decided "goes into the next net", and no recipe ever said so.
--hold is no input but a way to choose (D297): a start net without it is taught it here as well, so that two arms can have the same INIT.
Going around it: OLD_INPUTS="why" in the plan (a control against a net without them). Without a reason it is refused.
Not in the list: --shield-input (needs training rounds with shields, D240), --disc-way (D270 decides), --ready-inputs, --kill-input (no gain, and they sit in the same places), --fight-inputs (D275 decides), --dash-ahead (--edge-input says it better)."""
import sys
from pathlib import Path

import torch


def _mark(key):
    return lambda sd: sd | {f"actor_enc.{key}": torch.tensor(1.0)}


def _w(name):
    def f(sd):
        from allen_bot import widen
        return getattr(widen, name)(sd)
    return f


# flag: (what the net carries, how an older net is taught it, arguments it cannot be together with, what it says)
INPUTS = {
    "--map-truth": ("map_truth", _mark("map_truth"), (), "where the map, the water and the zone really end (D243)"),
    "--dash-clock": ("dash_clock", _mark("dash_clock"), (), "the dash clocks as the game runs them (D239)"),
    "--seat-input": ("seat_input", _w("add_seat"), ("--no-history",), "who moves first (D237)"),
    "--push-input": ("push_input", _w("add_push"), ("--ready-inputs", "--no-history"), "who is thrown into a drop if we clash (D262)"),
    "--edge-input": ("edge_input", _w("add_edge"), ("--no-history", "--input-scales"), "where each dash would land, and what it flies over (D264)"),
    "--nav-input": ("nav_input", _w("add_nav"), ("--no-history", "--input-scales"), "which way to walk to the place the auto router names (D286)"),
    "--map-input": ("map_input", _w("add_index"), ("--no-history", "--input-scales"), "which map this is (D308)"),
    "--change-input": ("change_input", _w("add_change"), ("--no-history", "--input-scales"), "a switch was hit, the walls are moving (row 228)"),
    "--body-route": ("body_route", _mark("body_route"), (), "the arrow to the enemy, and the navigator, never lead into a corner (D272)"),
    "--portal-foe": ("portal_foe", _mark("portal_foe"), (), "enemies and discs seen through a portal are where one sees them (D318)"),
}
NOT_WITH = {"--nav-input": ("--goals",), "--portal-foe": ("--goals", "--dash-ahead")}  # left out beside these: the places inside the net (D177 to D285) have a navigator of their own, and both turn by the line to the enemy themselves
NEED = ("--true-inputs", "--menu")
TRAINING = {"--true-critic": "the critic reads the game's own clocks (D243)"}  # not an input of the net: it plays without


def missing(sd: dict) -> list[str]:
    """the standard inputs a net does not have"""
    return [f for f, (key, *_) in INPUTS.items() if f"actor_enc.{key}" not in sd and not any(f"actor_enc.{x[2:].replace('-', '_')}" in sd for x in NOT_WITH.get(f, ()))]


def taught(sd: dict, but=()) -> dict:
    for f in [f for f in missing(sd) if f not in but]:
        sd = INPUTS[f][1](sd)
    return sd


def standard(args: list[str], folder: str) -> tuple[list[str], str]:
    if why := [k for k in NEED if k not in args]:
        raise ValueError(f"the standard inputs need {' and '.join(why)}")
    if why := sorted({x for f, (_, _, no, _) in INPUTS.items() for x in no if x in args}):
        raise ValueError(f"the standard inputs do not go with {', '.join(why)}")
    out = [f for f, no in NOT_WITH.items() if any(x in args for x in no)]
    later = []  # a run that goes on (RESUME) keeps the inputs it began with: its net and its optimizer are as wide as they were
    if "--no-resume" not in args and (state := Path(folder) / "resume.pt").exists():
        later = [f for f in missing(torch.load(state, map_location="cpu", weights_only=False)["policy"]) if f not in args and f not in out]
    args = args + [f for f in (*INPUTS, *TRAINING) if f not in args and f not in later and f not in out]
    say = f"all {len(INPUTS)} standard inputs" + "".join(f" but {f} (not with {' or '.join(NOT_WITH[f])})" for f in out) + f" but {', '.join(later)}: this run goes on, and began without" * bool(later)
    if "--init" not in args:
        return args, f"{say}, from scratch"
    i = args.index("--init") + 1
    sd = torch.load(args[i], map_location="cpu", weights_only=True)
    lacks, ask = [f for f in missing(sd) if f not in later], "--hold" in args and "actor_enc.keep" not in sd
    if not lacks and not ask:
        return args, f"{say}, its start net had them"
    sd = taught(sd, later)
    if ask:
        sd = _w("add_hold")(sd)
    out = Path(folder) / "start_standard.pt"
    torch.save(sd, out)
    return args[:i] + [str(out)] + args[i + 1:], f"{say}, its start net was taught {', '.join([x[2:] for x in lacks] + ['to be asked whether it keeps holding (--hold)'] * ask)}: {out}"


if __name__ == "__main__":
    try:
        a, said = standard(sys.argv[2:], sys.argv[1])
    except ValueError as e:
        print(f"NOT STARTED: {e}. OLD_INPUTS=\"why\" trains without them", file=sys.stderr)
        sys.exit(1)
    print("inputs:", said, file=sys.stderr)
    print("\n".join(a))
