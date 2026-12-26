"""D157: why do we lose to a bot that opens with a dash (Self-play A)? The same rounds again, with one thing in our play forced. DIAGNOSIS ONLY.
  python -m allen_bot.openwhy PROCS ROUNDS OPP "mode,mode,.." net.npz [...]      FLD=field folder, SEED0
Until the first contact (somebody stunned or dead):
  net      nothing forced          nodash   we may not dash
  slashR   nodash, and a slash at him once he dashes within R units    (R = 3, 4, 5, 6)
After every contact that stunned us, on the first tick we can move again:
  aslash   slash at him     athrow   shortest throw at him     aaway / aside   dash away / sideways     ahold   nothing for .3 s
           with X at the end (athrowX, aawayX): only if his disc is out at that moment
Any time:
  parryN   slash at his disc once it is N ticks from hitting us (if our slash is ready)      dodgeN   dash across its path instead
  noparry  our slash is never pressed while his disc is out
While his disc is out:
  punR     shortest throw at him when he is within R units and we have ours      punsR   the same, only while he is stunned or his dash is spent
  calm     we may not dash      calmR   not while he is within R units      hitR   slash at him when he dashes within R units
  sideR    dash sideways when he dashes within R units      onlycrash   we may not dash towards him (within 45 degrees)
  rslash   slash at him on the tick he lets go of his disc (a perfect reaction), any time after the first contact
"""
import os
import sys
from collections import Counter
from multiprocessing import get_context

import numpy as np

from allen_bot import field_eval as F
from allen_bot.mickbot import MickBot


def eta(b, m):
    """Ticks until disc b reaches player m if both keep their speed (999 = not coming, or passing by more than 1.2 units)."""
    q = np.array([m["x"] - b["x"], m["y"] - b["y"]])
    u = np.array([b["vx"] - m.get("vx", 0), b["vy"] - m.get("vy", 0)])
    D, V = np.hypot(*q), np.hypot(*u)
    if V < 3 or q @ u <= 0:
        return 999.0
    return 999.0 if abs(q[0] * u[1] - q[1] * u[0]) / V > 1.2 else max(0.0, D - 0.9) / V * 60


def go(a):
    v, opp, mode, k, seed = a
    from tournament.backends import SimBackend
    C = F._C
    be = C.setdefault("be", None) or SimBackend(record_replays=False)
    C["be"] = be
    F.sd_backend(be)
    for key, spec, sd, g in ((("m", v), v, seed, False), (("o", opp), opp, seed + 101, True)):
        if key not in C:
            C[key] = MickBot(seed=sd) if spec == "mick" else F._make(spec, sd, g and not spec.endswith(".npz"))
    A, B = C[("m", v)], C[("o", opp)]
    A.seed = seed
    ar, s = F.EVENT_DUEL_MAPS[(k // 2) % 6], k % 2
    if be._env is None:
        be.play_round([A, B], ar, 1)
    env = be._env
    if not hasattr(env, "_snap0"):
        env._snap0 = env.get_snapshot
    if not hasattr(A, "_act0"):
        A._act0 = A.act
    T, st = [], dict(met=False, was=False, go=-1, forced=0, held=False, rel=-1, left=0, after=[], on=True)

    def snap():
        x = env._snap0()
        T.append({p["id"]: p for p in x["players"]} | {"ev": x.get("events", []), "b": [b for b in x["boomerangs"] if b["owner_id"] == 1 - s]})
        return x
    env.get_snapshot = snap

    def act(obs):
        x = np.array(A._act0(obs), np.float32)
        if len(T) < 2:
            return x
        n, m, h = len(T), T[-1][s], T[-1][1 - s]
        d = np.array([h["x"] - m["x"], h["y"] - m["y"]])
        D = float(np.hypot(*d))
        d = d / max(D, 1e-6)
        st["met"] |= m["is_stunned"] or h["is_stunned"] or not h["alive"]
        if st["was"] and not m["is_stunned"]:
            st["go"] = n
            st["on"] = not mode.endswith("X") or bool(T[-1]["b"])
        st["was"] = m["is_stunned"]
        if T[-2][1 - s]["boomerangs_held"] > 0 and h["boomerangs_held"] == 0:
            st["rel"] = n
        y = x.copy()
        if not st["met"]:
            if mode == "nodash" or mode.startswith("slash"):
                y[3] = 0
            if mode.startswith("slash") and h["dashing"] and D < float(mode[5:]) and m["slash_cd"] <= 0:
                y[:2], y[2], y[4] = d, 0, 1
        if mode.startswith(("parry", "dodge")) and T[-1]["b"]:
            b, N = min(T[-1]["b"], key=lambda b: eta(b, m)), float(mode[5:])
            if eta(b, m) < N and m["slash_cd" if mode[0] == "p" else "dash_cd"] <= 0 and not m["is_stunned"]:
                q, u = np.array([b["x"] - m["x"], b["y"] - m["y"]]), np.array([b["vx"], b["vy"]])
                if mode[0] == "p":
                    y[:2], y[2], y[3], y[4] = q / max(np.hypot(*q), 1e-6), 0, 0, 1
                else:
                    z = np.array([-u[1], u[0]]) / max(np.hypot(*u), 1e-6)
                    y[:2], y[2], y[3], y[4] = z * (1 if z @ -q >= 0 else -1), 0, 1, 0
        if mode == "noparry" and T[-1]["b"]:
            y[4] = 0
        if T[-1]["b"] and not m["is_stunned"]:
            if mode == "calm" or mode.startswith("calm") and D < float(mode[4:] or 99):
                y[3] = 0
            if mode == "onlycrash" and np.hypot(*y[:2]) > .1 and y[:2] @ d > .7 * np.hypot(*y[:2]):
                y[3] = 0
            if mode.startswith("hit") and h["dashing"] and D < float(mode[3:]) and m["slash_cd"] <= 0:
                y[:2], y[2], y[3], y[4] = d, 0, 0, 1
            if mode.startswith("side") and h["dashing"] and D < float(mode[4:]) and m["dash_cd"] <= 0:
                z = np.array([-d[1], d[0]])
                y[:2], y[2], y[3], y[4] = z * (1 if z @ x[:2] >= 0 else -1), 0, 1, 0
        if mode.startswith("pun") and not m["is_stunned"]:
            R, only = float(mode.lstrip("puns")), mode.startswith("puns")
            if st["left"] <= 0 and T[-1]["b"] and D < R and m["boomerangs_held"] > 0 and not x[4] and (not only or h["is_stunned"] or h["dash_cd"] > .15):
                st["left"] = 10
            if st["left"] > 0:
                st["left"] -= 1
                q = d * D + np.array([h["vx"], h["vy"]]) * min(D / 25, .4) * .6
                y[:2], y[2], y[3], y[4] = q / max(np.hypot(*q), 1e-6), float(st["left"] > 1), 0, 0
        w = n - st["go"]
        if st["go"] > 0 and st["on"]:
            mode_ = mode.rstrip("X")
            if mode_ == "aslash" and w < 2:
                y[:2], y[2], y[3], y[4] = d, 0, 0, 1
            elif mode_ == "athrow" and w < 10 and m["boomerangs_held"] > 0:
                y[:2], y[2], y[3], y[4] = d, float(w < 8), 0, 0
            elif mode_ in ("aaway", "aside") and w < 10:
                y[:2], y[2], y[4] = -d if mode_ == "aaway" else np.array([-d[1], d[0]]), 0, 0
                y[3] = float(w < 2)
            elif mode_ == "ahold" and w < 18:
                y[:] = 0
        if mode == "rslash" and st["met"] and 0 <= n - st["rel"] < 2 and st["rel"] > 0:
            y[:2], y[2], y[3], y[4] = d, 0, 0, 1
        if st["go"] > 0 and w == 0:
            st["after"].append(dict(D=D, disc=m["boomerangs_held"] > 0, he=h["boomerangs_held"] > 0, did="walk", at=99))
        if st["go"] > 0 and w < 30 and st["after"] and st["after"][-1]["did"] == "walk" and (y[3] > .5 or y[4] > .5 or y[2] > .5):
            c = float(y[:2] @ d) / max(float(np.hypot(*y[:2])), 1e-6)
            st["after"][-1].update(at=w, did="slash" if y[4] > .5 else "throw button" if y[2] > .5 else "dash at him" if c > .7 else "dash away" if c < -.3 else "dash sideways")
        if (y != x).any():
            st["forced"] += 1
            A.last = y.copy()
        return y
    A.act = act
    r = be.play_round([A, B] if s == 0 else [B, A], ar, seed)
    out = dict(v=v, mode=mode, k=k, win=float(r.winner_seat == s), draw=float(r.winner_seat is None), forced=st["forced"], open="no contact", died=None)
    n = len(T)
    out["back"], out["out"], out["stun"] = (float(np.mean([f(x) for x in T])) for f in (lambda x: any(b["returning"] for b in x["b"]), lambda x: bool(x["b"]), lambda x: bool(x[s]["is_stunned"])))
    out["after"] = st["after"]
    out["crash"] = [dict(out=bool(T[t]["b"]), back=any(b["returning"] for b in T[t]["b"]), me=any(T[z][s]["dashing"] for z in range(max(t - 3, 0), t)), he=any(T[z][1 - s]["dashing"] for z in range(max(t - 3, 0), t)),
                         dies=any(not T[z][s]["alive"] for z in range(t, min(t + 60, n))), he_dies=any(not T[z][1 - s]["alive"] for z in range(t, min(t + 60, n))))
                    for t in range(1, n) if T[t][s]["is_stunned"] and not T[t - 1][s]["is_stunned"] and T[t][s]["alive"]]
    dead = next((t for t in range(n) if not T[t][s]["alive"]), None)
    out["died"] = next((str(e["cause"]) for x in T for e in x["ev"] if e["type"] == "kill" and e["victim_id"] == s), None)
    for t in range(1, n):
        m, h = T[t][s], T[t][1 - s]
        if m["is_stunned"] or h["is_stunned"] or not (m["alive"] and h["alive"]):
            w = range(max(t - 20, 0), t + 1)
            did = lambda i, q: any(T[z][i][q] for z in w)
            mine = "slash" if did(s, "slashing") else "dash" if did(s, "dashing") else "walk"
            his = "slash" if did(1 - s, "slashing") else "dash" if did(1 - s, "dashing") else "walk"
            res = "I die" if not m["alive"] else "he dies" if not h["alive"] else "both stunned" if m["is_stunned"] and h["is_stunned"] else "he is stunned" if h["is_stunned"] else "I am stunned"
            out["open"] = f"me {mine}, he {his}: {res}"
            if res == "both stunned":
                up = [next((z for z in range(t, n) if not T[z][i]["is_stunned"]), n - 1) for i in (s, 1 - s)]
                a, b = T[up[0]][s], T[up[0]][1 - s]
                out["up"] = dict(he_later=up[1] - up[0], dist=float(np.hypot(a["x"] - b["x"], a["y"] - b["y"])), me_disc=a["boomerangs_held"] > 0, he_disc=b["boomerangs_held"] > 0,
                                 me_charge=float(a["charge_level"]), he_charge=float(b["charge_level"]), me_slash=a["slash_cd"] <= 0, he_slash=b["slash_cd"] <= 0, me_dash=a["dash_cd"] <= 0, he_dash=b["dash_cd"] <= 0)
                rel = {i: next((z for z in range(t, n) if T[z - 1][i]["boomerangs_held"] > 0 and T[z][i]["boomerangs_held"] == 0), None) for i in (s, 1 - s)}
                out["up"].update(me_throws=None if rel[s] is None else rel[s] - up[0], he_throws=None if rel[1 - s] is None else rel[1 - s] - up[0], i_die=None if dead is None else dead - up[0])
            break
    if dead is not None and out["died"] == "boomerang":  # the throw that killed us
        z = next((z for z in range(dead, 0, -1) if T[z - 1][1 - s]["boomerangs_held"] > 0 and T[z][1 - s]["boomerangs_held"] == 0), None)
        if z is not None:
            m, h = T[z][s], T[z][1 - s]
            out["kill"] = dict(flight=dead - z, dist=float(np.hypot(m["x"] - h["x"], m["y"] - h["y"])), stunned=bool(m["is_stunned"]), slash_ready=m["slash_cd"] <= 0, slashing=bool(m["slashing"]), dash_ready=m["dash_cd"] <= 0,
                               dashing=bool(m["dashing"]), disc=m["boomerangs_held"] > 0, at=z / 60, charge=float(max(T[q][1 - s]["charge_level"] for q in range(max(z - 40, 0), z + 1))))
        B = [min(T[q]["b"], key=lambda b: np.hypot(b["x"] - T[q][s]["x"], b["y"] - T[q][s]["y"])) if T[q]["b"] else None for q in range(dead)]
        if B[-1]:
            x = out["hit"] = dict(returning=bool(B[-1]["returning"]), speed=float(np.hypot(B[-1]["vx"], B[-1]["vy"])), he_away=float(np.hypot(T[dead - 1][s]["x"] - T[dead - 1][1 - s]["x"], T[dead - 1][s]["y"] - T[dead - 1][1 - s]["y"])))
            back = next((q for q in range(dead - 1, 0, -1) if not (B[q] and B[q]["returning"])), 0) + 1
            if x["returning"]:
                x.update(back_for=dead - back, disc_was_away=float(np.hypot(B[min(back, dead - 1)]["x"] - T[back][s]["x"], B[min(back, dead - 1)]["y"] - T[back][s]["y"])) if back < dead else 0.)
            seen = next((q for q in range(dead - 1, 0, -1) if not (B[q] and eta(B[q], T[q][s]) < 999)), 0) + 1
            x["on_line_for"] = dead - seen
            for L in (20, 10, 5, 2):
                m = T[max(dead - L, 0)][s]
                x[f"slash_ready_{L}"], x[f"dash_ready_{L}"], x[f"stunned_{L}"] = m["slash_cd"] <= 0, m["dash_cd"] <= 0, bool(m["is_stunned"])
            x["slashed_20"] = any(T[q][s]["slashing"] for q in range(max(dead - 20, 0), dead))
            x["dashed_20"] = any(T[q][s]["dashing"] for q in range(max(dead - 20, 0), dead))
            h = T[dead - 1][s]
            x["from_front"] = bool(np.cos(np.arctan2(B[-1]["y"] - h["y"], B[-1]["x"] - h["x"]) - h["facing"]) > 0)
            x["we_attack_him"] = bool(any(T[q][s]["dashing"] or T[q][s]["slashing"] for q in range(max(dead - 30, 0), dead)) and x["he_away"] < 4)
    return out


if __name__ == "__main__":
    from pathlib import Path
    from tournament.submissions import find_submissions
    opp = sys.argv[3]
    if opp != "mick" and not opp.endswith(".npz"):
        opp = next(f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path(os.environ["FLD"]))[0] if opp in e["name"].lower())
    modes, nets, s0 = sys.argv[4].split(","), sys.argv[5:], int(os.environ.get("SEED0", 35000000))
    J = [(v, opp, m, k, s0 + 7 * k) for k in range(int(sys.argv[2])) for v in nets for m in modes]
    G = {}
    with get_context("spawn").Pool(int(sys.argv[1])) as Q:
        for r in Q.imap_unordered(go, J, chunksize=2):
            G.setdefault((r["v"], r["mode"]), {})[r["k"]] = r
    for v in nets:
        base = G.get((v, "net"))
        for m in modes:
            R = G[v, m]
            sc = lambda r: r["win"] + .5 * r["draw"]
            x = np.array([sc(R[k]) for k in sorted(R)])
            line = f"{os.path.basename(v)[:-4]:10s} {m:7s} score {x.mean():.3f}"
            if base and m != "net":
                d = np.array([sc(R[k]) - sc(base[k]) for k in sorted(R)])
                line += f"  {d.mean():+.3f} +-{1.96 * d.std() / len(d) ** .5:.3f}"
            print(line, f" forced in {np.mean([r['forced'] > 0 for r in R.values()]):.0%} of rounds; deaths {dict(Counter(r['died'] for r in R.values() if r['died']).most_common(3))}")
        if base:
            R = list(base.values())
            print("  his disc is out {:.0%} of the time, flying back {:.0%}; we are stunned {:.0%}".format(*(np.mean([r[q] for r in R]) for q in ("out", "back", "stun"))))
            U = [c for r in R for c in r["after"]]
            if U:
                print(f"  after a crash (n{len(U)}, {len(U) / len(R):.1f} a round), first press within half a second: " + ", ".join(f"{k} {q / len(U):.0%} (after {np.median([c['at'] for c in U if c['did'] == k]):.0f} ticks)" for k, q in Counter(c["did"] for c in U).most_common()))
            U = [c for r in R for c in r["crash"]]
            for nm, f in (("his disc in his hand", lambda c: not c["out"]), ("his disc on the way out or lying", lambda c: c["out"] and not c["back"]), ("his disc flying back", lambda c: c["back"])):
                V = [c for c in U if f(c)]
                if V:
                    print(f"  we get stunned with {nm}: {len(V) / len(R):.2f} a round; we were dashing {np.mean([c['me'] for c in V]):.0%}, he {np.mean([c['he'] for c in V]):.0%}, both {np.mean([c['me'] and c['he'] for c in V]):.0%}; within 1 s we die {np.mean([c['dies'] for c in V]):.0%}, he dies {np.mean([c['he_dies'] for c in V]):.0%}")
            for c, q in Counter(r["open"] for r in R).most_common(8):
                print(f"    {c:42s} {q / len(R):4.0%} of rounds, score {np.mean([r['win'] + .5 * r['draw'] for r in R if r['open'] == c]):.2f}")
            for name in ("up", "kill", "hit"):
                U = [r[name] for r in R if name in r]
                if U and name == "hit":
                    for back in (True, False):
                        V = [u for u in U if u["returning"] == back]
                        if V:
                            print(f"  killed by his disc {'flying back to him' if back else 'on the way out'}: {len(V)} of {len(U)}: " + ", ".join(f"{q} {np.mean([u[q] for u in V]):.0%}" if isinstance(V[0][q], (bool, np.bool_)) else f"{q} {np.median([u[q] for u in V]):.1f}" for q in V[0]))
                elif U:
                    print(f"  {'after both were stunned, when we can move' if name == 'up' else 'the throw that killed us'} (n{len(U)}): " + ", ".join(f"{q} {np.median([float(u[q]) for u in U if u[q] is not None]):.2f}" if not isinstance(U[0][q], (bool, np.bool_)) else f"{q} {np.mean([u[q] for u in U]):.0%}" for q in U[0]))
