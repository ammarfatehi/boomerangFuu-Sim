"""Row 227: what do enemies die of on each map, by the game's own cause (squished by a gate, cliff, zone ...)? Reads saved quickexam files, plays nothing.
   python allen_bot/probes/causes.py 'GLOB OF JSON FILES' [GLOB ..]
A first try told squished from fallen by the training's inputs one tick before and found 0 of 250; the exam's causes say 3% of all deaths on Maze. Count with the cause."""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

name = lambda s: os.path.basename(s.split("past:")[-1]).replace(".pt", "").strip()
kills, rounds = defaultdict(Counter), Counter()
for f in sorted({f for g in sys.argv[1:] for f in glob.glob(os.path.expanduser(g))}):
    try: d = json.load(open(f))
    except ValueError: continue
    for pair, x in d.items() if isinstance(d, dict) else ():
        if not (isinstance(x, dict) and isinstance(x.get("games"), list)): continue
        a, _, b = pair.partition(" vs ")
        for g in x["games"]:
            if not isinstance(g, dict) or "their_death" not in g: continue
            for who, death in ((name(a), g["their_death"]), (name(b), g["my_death"])):
                for w in (who, "ALL"):
                    rounds[w, g["map"]] += 1
                    if death: kills[w, g["map"]][death] += 1
for (who, m), n in sorted(rounds.items()):
    c = kills[who, m]; t = sum(c.values())
    if t: print(f"{who:16s} {m:9s} {n:6d} rounds, {t:5d} enemies died: " + ", ".join(f"{k} {100 * v / t:.0f}%" for k, v in c.most_common()))
