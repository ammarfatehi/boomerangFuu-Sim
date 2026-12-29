"""D210: which exploiters beat the frozen net? Every finished one (and those stopped as good) plays about 300 rounds or more against it.   python -m allen_bot.rwscore PROCS FROZEN.pt [NAME=NET.pt ...]
60% or more = kept (Allen); who also plays differently is for playstyle.py."""
import sys
from multiprocessing import get_context
from pathlib import Path

SEEDS, STEPS, BAR = (11, 12, 13), 2000, 60.0


def nets() -> dict[str, str]:
    out = {}
    for d in sorted(Path("runs/xs").glob("RW_*[0-9]"), key=lambda p: (len(p.name), p.name)):
        s = d / "STOPPED.txt"; why = s.read_text() if s.exists() else ""; f = d / "final.pt"
        if not f.exists() and why.startswith("GOOD"):
            f = max(d.glob("ckpt_*M.pt"), key=lambda p: int(p.stem[5:-1]))
        if f.exists(): out[d.name] = str(f)
    return out


def main() -> None:
    from allen_bot.playstyle import FEATS, play
    from allen_bot.randpay import temper
    N = dict(x.split("=") for x in sys.argv[3:]) or nets(); win = FEATS.index("win %")
    with get_context("spawn").Pool(int(sys.argv[1])) as P:
        R = P.map(play, [(n, f, "past:" + sys.argv[2], s, STEPS) for n, f in N.items() for s in SEEDS], chunksize=1)
    for n in N:
        r = [x for x in R if x[0] == n]; t = max(sum(x[5] for x in r), 1); w = sum(x[5] * x[3][win] for x in r) / t; m = [sum(x[3][k] for x in r) / len(r) for k in range(4)]
        print(f"{n:7s} {temper(int(n.split('_')[1])):16s} {'KEEP' if w >= BAR else '    '} win {w:5.1f}% of {t:4.0f} rounds, a minute: throws {m[0]:3.0f} recalls {m[1]:3.0f} dashes {m[2]:3.0f} slashes {m[3]:3.0f}", flush=True)


if __name__ == "__main__":
    main()
