"""Kill-point gate. Exit 0 = pass, 3 = KILL (below bar), 4 = GATE ERROR (gate itself broke: never silent)."""
import json, os, subprocess, sys, traceback

Q = os.environ.get("GATE_QUICK") == "1"  # preflight: tiny sizes, only checks that every gate step runs


def run(args):
    p = subprocess.run([sys.executable, "-m"] + args, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{args[0]} failed: " + p.stderr[-1500:])
    return p.stdout


try:
    from allen_bot.reach import reach_eval
    ck, rmin, smin, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    r = reach_eval(ck, 16 if Q else 160)
    print("GATE reach", json.dumps(r), flush=True)
    run(["allen_bot.league_eval_v2", "--ckpts", ck, "--envs", "24", "--min-episodes", "12" if Q else "120", "--out", out])
    m = json.load(open(out))["ckpts"][0]["metrics"]
    s = sum(m[k]["kills_per_seat"] for k in ("aimbot_g", "chaser_g"))
    for l in run(["allen_bot.duel_eval", "--a", ck, "--b", "runs/d64/M/ckpt_4M.pt", "runs/league/r5/M/final.pt",
                  "runs/league_grid/r2/LE/final.pt", "--episodes", "10" if Q else "150", "--envs", "16"]).splitlines():
        if l.startswith("{"):
            d = json.loads(l)
            print(f"GATE 1v1 vs {d['b']}: {d['a_win']}", flush=True)
    print(f"GATE {ck} reach {r['reach']} (min {rmin}) kills6p {s:.2f} (min {smin})", flush=True)
    rc = 0 if (r["reach"] >= rmin and s >= smin) else 3
except Exception:
    print("GATE ERROR " + traceback.format_exc()[-2000:].replace("\n", " | "), flush=True)
    rc = 4
sys.exit(rc)
