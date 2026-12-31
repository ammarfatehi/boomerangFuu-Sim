"""Every new net is told where a clash throws (D262; Allen: "we should make sure all bots are getting these hazard inputs").
xs.sh gives the arguments of a training and takes these instead: with --push-input, and with a start net that knows them. PUSH=0: leave them as they are (a comparison with an older net).
   python -m allen_bot.pushdefault FOLDER ARGS...   -> the arguments, one a line; what was done goes to stderr
Left alone, and said so: nets without --true-inputs or --menu, and nets with --ready-inputs (the same place) or --no-history."""
import sys
from pathlib import Path


def told(args: list[str], folder: str) -> tuple[list[str], str]:
    if "--push-input" in args: return args, "asked for"
    why = [k for k in ("--true-inputs", "--menu") if k not in args]
    if why: return args, "NOT told, it has no " + " and no ".join(why)
    why = [k for k in ("--ready-inputs", "--no-history") if k in args]
    if why: return args, f"NOT told, it does not go with {why[0]}"
    args = args + ["--push-input"]
    if "--init" not in args: return args, "told, from scratch"
    import torch
    from allen_bot.policy import ckpt_has_push
    from allen_bot.widen import add_push
    i = args.index("--init") + 1; sd = torch.load(args[i], map_location="cpu", weights_only=True)
    if ckpt_has_push(sd): return args, "told, and so was its start net"
    out = Path(folder) / "start_push.pt"; torch.save(add_push(sd), out); args[i] = str(out)
    return args, f"told, its start net was taught the places first: {out}"


if __name__ == "__main__":
    a, say = told(sys.argv[2:], sys.argv[1]); print("where a clash throws:", say, file=sys.stderr); print("\n".join(a))
