"""Rounds between two of our nets into the replay list of the viewer Allen looks at (laptop, port 8765). On the laptop, in the folder with the nets:
  python -m allen_bot.addreplays "Edge bot"=n/MK_push.pt "New main bot"=n/EM_1.pt --win 1 --count 3 --maps rooms,square,maze
The first is Coffee, the second Carrot. --win 1 or 2: only rounds that one wins (else as they come). Each map is used once before any comes again. Two or more at once: other --seed."""
import argparse
import json
import re
import shutil
import tempfile
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bots", nargs=2, metavar="NAME=NET"); ap.add_argument("--win", type=int, choices=(1, 2)); ap.add_argument("--count", type=int, default=3); ap.add_argument("--seed", type=int, default=9_720_000)
    ap.add_argument("--maps", default="rooms,maze,enclosed,square,temple,pinball"); ap.add_argument("--most", type=int, default=90, help="rounds played at most"); ap.add_argument("--to", default=str(Path.home() / "src/bfu-play/replays/played"))
    a = ap.parse_args()
    from allen_bot.submission_v2 import AllenBotV2, export
    from tournament.backends import SimBackend
    names, nets = zip(*(x.split("=", 1) for x in a.bots)); to, maps = Path(a.to), a.maps.split(","); tmp = Path(tempfile.mkdtemp()); play = []
    if not (to / "history.jsonl").exists(): raise SystemExit(f"no replay list in {to}")
    for i, p in enumerate(nets):
        if p.endswith(".pt"): export(p, str(tmp / f"{i}.npz")); p = str(tmp / f"{i}.npz")
        play.append(AllenBotV2(weights_path=p, greedy=False))
    be, chars, left, kept, t0 = SimBackend(), ["coffee", "carrot"], list(maps), [], time.time()
    for n in range(a.most):
        if len(kept) == a.count: break
        m = left[n % len(left)]; be.play_round(play, m, a.seed + n); rep = be._env.get_replay_dict(); win = rep.get("winner_id")
        how = [e.get("cause") for f in rep["frames"] for e in f.get("events", []) if e.get("type") == "kill"]; print(n, m, "winner", names[win] if win in (0, 1) else "nobody", how, flush=True)
        if a.win and win != a.win - 1: continue
        left.remove(m); left = left or list(maps); t = time.localtime(t0 + len(kept)); last = rep["frames"][-1]; kills = [int(p.get("kills", 0)) for p in last["players"]]; rep["characters"], rep["names"] = chars, list(names)
        f = f"{time.strftime('%Y%m%d_%H%M%S', t)}_{m}_botmatch_r{len(kept) + 1}_{'_vs_'.join(re.sub('[^A-Za-z0-9]+', '_', x).strip('_') for x in names)}.json"; (to / f).write_text(json.dumps(rep))
        kept.append(dict(source="botmatch", arena=m, names=list(names), characters=chars, bot_mode=" vs ".join(names), round=len(kept) + 1, winner_id=win, winner=names[win] if win in (0, 1) else None, human=None, humans=[], human_won=False, end="finished",
                         round_kills=kills[:2], file=f"/replays/played/{f}", time=time.strftime("%Y-%m-%d %H:%M:%S", t), ticks=int(last.get("tick", len(rep["frames"]))), kills=kills, alive=[bool(p.get("alive")) for p in last["players"]]))
    with open(to / "history.jsonl", "a") as g: g.write("".join(json.dumps(k) + "\n" for k in kept))
    shutil.rmtree(tmp); print(f"ADDED {len(kept)} of {a.count} wanted:", [(k["arena"], k["winner"], f"{k['ticks'] / 60:.0f} s") for k in kept])


if __name__ == "__main__":
    main()
