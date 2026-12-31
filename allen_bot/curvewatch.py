"""Stop a run whose curve is clearly under the curves of runs that turned out well (Allen, 2026-12-30: "If they are clearly worse than our existing ones, then we should just kill the run").

  python curvewatch.py ref OUT.json RUN_DIR ...       lowest win rate of these good runs at every half million steps
  python curvewatch.py test REF.json RUN_DIR ...      where each finished run would have been stopped
  python curvewatch.py watch REF.json RUN_DIR PID     follows the run as long as PID lives; stops its trainer and writes RUN_DIR/STOPPED.txt

Win rate = the mean over the opponents (`opp/win`), each the same share, averaged over the last quarter million steps before the mark.
Only for runs with the same opponents and settings as the reference. Stops at 3 points or more under the lowest good run at two marks in a row from 2.5M on, or 10 points under at one mark from 1.5M on."""
import json, os, signal, subprocess, sys, time

HALF, FIRST, FROM, UNDER, FAR = 500_000, 1_500_000, 2_500_000, 3.0, 10.0


def curve(run):
    """mark -> win rate in percent, only marks that are complete"""
    v, last = {}, 0
    with open(os.path.join(run, "metrics.jsonl")) as f:
        for x in f:
            if not x.endswith("\n"): break  # half written
            r = json.loads(x); last = r["step"]; w = r.get("opp/win"); m = -(-last // HALF) * HALF
            if w and None not in w and m - HALF / 2 < last <= m: v.setdefault(m, []).append(100 * sum(w) / len(w))
    return {m: sum(x) / len(x) for m, x in v.items() if last >= m}


def verdict(c, ref):
    """why to stop, or None"""
    low = 0
    for m in sorted(m for m in c if m in ref and m >= FIRST):
        d = ref[m] - c[m]; low = low + 1 if d >= UNDER and m >= FROM else 0
        if d >= FAR or low == 2: return f"at {m / 1e6:.1f}M: wins {c[m]:.1f}%, the worst good run had {ref[m]:.1f}% there" + (", the second mark in a row" if low == 2 else "")


def trainers(run):
    """pids of the trainer of this run folder (not of its helpers), seen from its --out"""
    name = "/".join(os.path.abspath(run).split("/")[-3:]); out = []
    L = [l.split(None, 2) for l in subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,args="], capture_output=True, text=True).stdout.splitlines()]
    for p, _, a in (l for l in L if len(l) == 3):
        if "allen_bot.train_ppo" in a and f"--out {name} " in a + " " and a.split()[0].rsplit("/", 1)[-1].lower().startswith("python"): out.append(p)
    return [int(p) for p in out + [l[0] for l in L if l[1] in out and l[0] not in out]]  # and its workers


if __name__ == "__main__":
    what, f, *runs = sys.argv[1:]
    if what == "ref":
        C = [curve(r) for r in runs]; ref = {m: min(c[m] for c in C) for m in sorted(set.intersection(*map(set, C)))}
        json.dump(ref, open(f, "w")); print({m / 1e6: round(v, 1) for m, v in ref.items()}); sys.exit()
    ref = {int(k): v for k, v in json.load(open(f)).items()}
    if what == "test":
        for r in runs: print(os.path.basename(r.rstrip("/")), "stop", verdict(curve(r), ref))
    elif what == "watch":
        run, pid = runs[0], int(runs[1])
        while True:
            try: os.kill(pid, 0)
            except OSError: break
            if os.path.exists(os.path.join(run, "metrics.jsonl")) and (why := verdict(curve(run), ref)) and (P := trainers(run)):
                open(os.path.join(run, "STOPPED.txt"), "w").write("clearly worse " + why + "\n"); print(time.strftime("%H:%M"), run, why, flush=True)
                for p in P: os.kill(p, signal.SIGTERM)
                break
            time.sleep(20)
