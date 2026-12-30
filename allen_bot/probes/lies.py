"""Allen: "anything else we're not representing / misrepresenting?" What D147 and D148 never held against the simulator: does a move that the menu blocks really not work, does an open one,
is the critic told the truth, how far is the edge of the zone, and the wall rays on every map.
  python -m allen_bot.probes.lies play OUT.json SECONDS SEED NET FOE [FOE ...]   real rounds; at one decision in six every kind of move is tried in a copy of the game (ALLEN_SD=3: sudden death from 3 s)
  python -m allen_bot.probes.lies rays                                           the 16 wall rays against the shapes of the map
  python -m allen_bot.probes.lies fight OUT.json SECONDS SEED                    what two moves the menu does not have are worth: a charge held through a stun, a throw out of a dash
  python -m allen_bot.probes.lies recalls SECONDS SEED NET FOE [FOE ...]         when "he recalls" is wrong
  python -m allen_bot.probes.lies border [ROUNDS.pkl ...]                        can he walk out where the rays say wall?
  python -m allen_bot.probes.lies deaths ROUNDS.pkl [...]                        my deaths in rounds recorded by hidden.py: outside the zone, falling, in sudden death
  python -m allen_bot.probes.lies show OUT.json [OUT.json ...]"""
import json, os, struct, sys, tempfile, time, numpy as np
from collections import defaultdict

LOOK = 80; EVERY = 6; KINDS = ("walk", "dash", "slash", "throw", "charge", "recall")


def trial(sim, acts, seat):
    """Two ticks in a copy of this process (the simulator cannot be copied) -> what became of me"""
    a, b = os.pipe(); pid = os.fork()
    if pid == 0:
        try:
            for x in acts: sim.step_fast(x)
            p = sim.get_player_state(seat); d = [q for k in range(4) if (q := sim.get_boomerang_state(k))["active"] and q["owner_id"] == seat and q["state"] in ("flying", "returning", "free")]; v = (d[0]["vx"], d[0]["vy"]) if d else (0., 0.)
            os.write(b, struct.pack("14d", *map(float, (p["x"], p["y"], p["dashing"], p["slashing"] or p["is_disarming"], p["boomerangs_held"], p["charge_timer"], p["retrieve_charge"], p["stun_timer"], p["facing"], p["dash_dir_x"], p["dash_dir_y"], *v, p["alive"]))))
        finally: os._exit(0)
    os.close(b); x = os.read(a, 112); os.close(a); os.waitpid(pid, 0)
    return struct.unpack("14d", x)


def play(out, secs, seed, net, foes):
    import bfu_sim._sim_core as core
    from allen_bot import quickexam as Q
    from allen_bot.features import adapt_obs_277
    from allen_bot.menu import KIND, MOVES, decode, holding, open_moves, stuck
    from allen_bot.privileged import PrivilegedTracker
    tmp = tempfile.mkdtemp(); name = lambda x: os.path.splitext(os.path.basename(x))[0]; side = lambda x: ("net", Q.as_npz(x, tmp), False) if x.endswith((".pt", ".npz")) else ("bot", x)
    who = {"me": side(net), **{name(f): side(f) for f in foes}}; foes = [name(f) for f in foes]; Q.CAP = 1500 if "ALLEN_SD" not in os.environ else 900; jobs = [("me", f, k, 8700000 + 7 * k + 100000 * seed) for k in range(500) for f in foes]
    T = Q.Table(who, 8); T.warm(jobs); todo = iter(jobs); live, S, M, t0, rng = {}, defaultdict(list), [], time.time(), np.random.default_rng(seed); real, begin, decide, logits = core.exam_step, T._start, Q.Seats.decide, Q.Net.logits; new = {}

    def start(i, job):
        s = begin(i, job); live[i] = dict(foe=job[1], me=job[2] % 2, row=s.rows[job[2] % 2], map=s.map, t=0, priv=PrivilegedTracker(1, 1, np.zeros((6, 8)))); return s

    def logits_(self, f, state):
        if self is T.nets["me"]: new["f"] = f.copy()
        return logits(self, f, state)

    def decide_(self, r, *a, **k):
        decide(self, r, *a, **k); mine = [i for i in r if self.net[i] is T.nets["me"]]; new["rows"] = dict(zip(mine, new["f"])) if mine else {}

    def look(sim, r, f, act):
        me, he = r["me"], 1 - r["me"]; P = [sim.get_player_state(i) for i in (0, 1)]; m, h = P[me], P[he]
        if not (m["alive"] and h["alive"]) or r["t"] < LOOK: return
        gap = float(np.hypot(m["x"] - h["x"], m["y"] - h["y"])); near = gap <= 6
        p = r["priv"]  # what the critic is told
        for w, q, s in (("own", m, me), ("enemy", h, he)):
            for c, full in (("dash_cd", .55), ("slash_cd", .66)):
                x, y = float(getattr(p, c)[0, s]), max(q[c], 0.); S[f"critic: {w} {c}, off by over .05 s"].append(abs(x - y) > .05); S[f"critic: {w} {c}, says ready, is not"].append(x <= .001 and y > .034); S[f"critic: {w} {c}, says not ready, is"].append(x > .034 and y <= .001)
        x = float(f[2522 + 3] > .5); S["I recall, wrong"].append(x != (m["retrieve_charge"] > 0)); S["he recalls, wrong"].append((f[2522 + 5] > .5) != (h["retrieve_charge"] > 0))
        a = T.world.info[r["map"]]; c, wh = np.array(a["center"], float), np.array(a["size"], float); lb = f[771:775]
        lo, hi = c + lb[:2] * wh / 2, c + lb[2:] * wh / 2; edge = float(min(m["x"] - lo[0], hi[0] - m["x"], m["y"] - lo[1], hi[1] - m["y"])); S["edge of the zone, told minus real (units)" + (", shrinking or shrunk" if f[93] > .5 else "")].append(float(f[92]) * 20 - edge)
        if rng.integers(EVERY): return
        ok = open_moves(f[None], "actor_enc.lock" in T.nets["me"].b.w, False, np)[0]; charging = holding(f[None])[0]; u = np.array([[h["x"] - m["x"], h["y"] - m["y"]]], np.float32); foe = act[he].copy(); foe2 = foe.copy(); foe2[3:] = 0
        def go(move):
            b, _ = decode(np.array([move]), u, 2, charging); x = np.zeros((2, 6, 5), np.float32); x[:, me] = b[:, 0]; x[0, he], x[1, he] = foe, foe2; return trial(sim, x, me), b[1, 0, :2]
        still = go(16)[0]
        for k in KINDS:
            i = int(rng.choice([j for j, (q, _) in enumerate(MOVES) if q == k])); x, asked = go(i)
            if x[7] > 0 and m["stun_timer"] <= 0 or not x[13]: continue  # hit in these two ticks
            works = {"walk": np.hypot(x[0] - still[0], x[1] - still[1]) > .003, "dash": x[2] > 0 and not m["dashing"], "slash": x[3] > 0 and not (m["slashing"] or m["is_disarming"]), "throw": x[4] < m["boomerangs_held"], "charge": x[5] > m["charge_timer"], "recall": x[6] > m["retrieve_charge"]}[k]
            way = {"dash": x[9:11], "slash": (np.cos(x[8]), np.sin(x[8])), "throw": x[11:13]}.get(k); off = None if way is None or not works else float(np.degrees(np.arccos(np.clip(np.dot(way, asked) / max(np.hypot(*way) * np.hypot(*asked), 1e-6), -1, 1))))
            why = [n for n, v in (("charging", charging[0]), ("dashing", m["dashing"]), ("dash cooling", m["dash_cd"] > 0), ("in a swing", m["slashing"] or m["is_disarming"] or m["is_lunging"]), ("slash cooling", m["slash_cd"] > 0), ("stunned", m["stun_timer"] > 0), ("button dead", f[2522 + 4] > .5), ("disc just caught or thrown", (f[6] > .5) != (f[45] > .5))) if v]
            M.append((r["foe"], k, bool(ok[i]), bool(works), off, near, bool(stuck(f[None])[0]), "+".join(why) or "nothing"))

    def step(sims, busy, act):
        rows = new.pop("rows", {})
        for sim, i in zip(sims, busy):
            f = rows.get(live[i]["row"])
            if f is not None: look(sim, live[i], f, act[i])
        x = real(sims, busy, act)
        for sim, i in zip(sims, busy):
            r = live[i]; r["t"] += 1; o = adapt_obs_277(np.asarray(sim.get_observations_version(2), np.float32)); r["priv"].on_tick(o[None], np.array([[sim.get_player_state(s)["alive"] if s < 2 else False for s in range(6)]]), np.asarray(sim.get_tick_stats())[None], np.zeros(1, bool), np.ones(1, bool))
        return x
    T._start, core.exam_step, Q.Seats.decide, Q.Net.logits = start, step, decide_, logits_; n = 0
    for _ in T.play(lambda: next(todo, None) if time.time() - t0 < secs else None): n += 1
    json.dump(dict(rounds=n, S={k: [float(v) for v in x] for k, x in S.items()}, M=M), open(out, "w")); show([out])


def show(files):
    S, M, n = defaultdict(list), [], 0
    for f in files:
        x = json.load(open(f)); n += x["rounds"]; M += x["M"]
        for k, v in x["S"].items(): S[k] += v
    print(n, "rounds")
    for k, v in S.items():
        v = np.array(v); print(f"{k:60s} n {len(v):6d}  " + (f"{100 * v.mean():6.2f}%" if set(np.unique(v)) <= {0., 1.} else f"middle {np.median(v):.1f}, 10% to 90%: {np.quantile(v, .1):.1f} to {np.quantile(v, .9):.1f}"))
    print(f"\n{'move':8s} tries | open, works  open, does nothing  blocked, would work  blocked, right | works, off the asked way by over 20 degrees: open | blocked, would work: when")
    for k in KINDS:
        x = [m for m in M if m[1] == k]; c = lambda o, w: 100 * np.mean([m[2] == o and m[3] == w for m in x]); off = [m[4] > 20 for m in x if m[2] and m[4] is not None]; why = defaultdict(int)
        for m in x: why[m[7]] += (not m[2]) and m[3]
        print(f"{k:8s} {len(x):5d} | {c(True, True):9.1f}%  {c(True, False):14.1f}%  {c(False, True):18.1f}%  {c(False, False):12.1f}% | {100 * np.mean(off) if off else float('nan'):5.1f}% | " + ", ".join(f"{q} {100 * v / len(x):.1f}%" for q, v in sorted(why.items(), key=lambda q: -q[1])[:5] if v))


# my move -> what I press k ticks after the stun is over (k < 0: still stunned) or, without a stun, from the start: (stick: 1 at him, -1 away, 2 aside, 0 nowhere; throw button; dash; slash)
AFTER = {"throw at once": lambda k: (1, k == 0, 0, 0), "charge in the stun, throw at once": lambda k: (1, k <= 0, 0, 0), "charge in the stun, .2 s more": lambda k: (1, k <= 12, 0, 0), "charge .2 s, throw": lambda k: (1, 0 <= k <= 12, 0, 0),
         "slash": lambda k: (1, 0, 0, k == 1), "dash, slash early": lambda k: (1, 0, k == 1, k == 4), "dash, slash late": lambda k: (1, 0, k == 1, k == 8), "dash away": lambda k: (-1, 0, k == 1, 0), "dash aside": lambda k: (2, 0, k == 1, 0), "stand": lambda k: (0, 0, 0, 0)}
DASH = {"throw at once": AFTER["throw at once"], "dash at him, throw in the dash": lambda k: (1, k == 3, k == 1, 0), "dash at him, throw late in the dash": lambda k: (1, k == 9, k == 1, 0), "dash at him, throw after it": lambda k: (1, k == 14, k == 1, 0),
        "dash at him": lambda k: (1, 0, k == 1, 0), "slash": AFTER["slash"], "dash, slash early": AFTER["dash, slash early"], "dash, slash late": AFTER["dash, slash late"], "dash away": AFTER["dash away"], "dash aside": AFTER["dash aside"], "stand": AFTER["stand"]}
# The first dash after a stun. The menu opens it at the first look after the stun and presses on that look's second tick: 1 or 2 ticks after the end, by chance. The game remembers a dash pressed up to .25 s before.
FIRST = {"dash, slash: menu, lucky look": lambda k: (1, 0, k == 1, k == 4), "dash, slash: menu, unlucky look": lambda k: (1, 0, k == 2, k == 5), "dash, slash: pressed in the stun": lambda k: (1, 0, k == -3, k == 3),
         "slash: menu, lucky look": lambda k: (1, 0, 0, k == 1), "slash: menu, unlucky look": lambda k: (1, 0, 0, k == 2), "slash: pressed in the stun": lambda k: (1, 0, 0, k == -3)}
HIS = ("stand", "slash", "throw at once", "dash, slash early", "dash, slash late", "dash away", "dash aside", "charge in the stun, throw at once")


def duel(sim, at, u, gap, stun, mine, his, late):
    """One fight, both armed; stun: ticks both are stunned (0: not at all). -> (I am dead, he is dead) 1.2 s after it"""
    from allen_bot.probes.hidden import rot
    f = float(np.arctan2(u[1], u[0])); sim.debug_clear_boomerangs(); sim.debug_set_tick(100)
    for w, p, ang in ((0, at, f), (1, at + u * gap, f + np.pi)):
        sim.debug_set_player_kinematics(w, float(p[0]), float(p[1]), 0., 0., float(ang), True, True, False); sim.set_player_state(w, dict(dead_time=0., dead_wait=0, killer=w, shield=False, disarms_left=0))
    a = np.zeros((6, 5), np.float32); way = {0: u * 0, 1: u, -1: rot(u, 4), 2: rot(u, 2)}
    for t in range(12): sim.step_fast(a)
    if stun:
        for w in (0, 1): sim.set_player_state(w, dict(stun_timer=stun / 60))
    for t in range(stun + 72):
        a[:] = 0
        for w, plan, k, s in ((0, mine, t - stun, 1), (1, AFTER[his], t - stun - late, -1)):
            b = plan(k); a[w] = (*(way[b[0]] * s if k <= 14 or b[0] == -1 else u * 0), b[1], b[2], b[3])
        sim.step_fast(a)
    return tuple(int(not sim.get_player_state(w)["alive"]) for w in (0, 1))


def fight(out, secs, seed):
    from bfu_sim._sim_core import SimCore
    from training.bridge_obs import load_arena_dict
    from allen_bot.probes.frameperfect import C
    from allen_bot.probes.hidden import go, rot
    rng, t0, sims, R, again = np.random.default_rng(seed), time.time(), [], [], [0, 0]
    for m in ("rooms", "temple"):
        sim = SimCore(C, json.dumps(load_arena_dict(m)), 0, 2, False, False, obs_version=2); sim.reset(1); sim.debug_set_continue_after_done(True); mid = np.array([[p["x"], p["y"]] for p in sim.get_snapshot()["players"][:2]]).mean(0)
        for _ in range(LOOK): sim.step(np.zeros((6, 5), np.float32))
        sims.append((sim, mid))
    while time.time() - t0 < secs:
        sim, mid = sims[int(rng.integers(2))]; at = (mid + rng.uniform(-8, 8, 2)).astype(np.float32); u = rot(np.array([1., 0.]), rng.uniform(0, 8))
        if any(go(sim, at, w * u, g, "he has none", np.full((2, 2), 9.), my, "stand", 0, None)[0][1] != 1 for w, g, my in ((1, 3., "slash"), (1, 6., "throw"), (-1, 3., "slash"))): continue
        for stun, moves in ((25, AFTER), (41, AFTER), (0, DASH), (24, FIRST), (40, FIRST)):
            gap, his, late = float(rng.choice((3., 4.5, 6.))), str(rng.choice(HIS[:7] if not stun else HIS)), int(rng.choice((-1, 0, 1, 2) if moves is FIRST else (0, 2, 5, 9))); x = {n: duel(sim, at, u, gap, stun, q, his, late) for n, q in moves.items()}; R.append((stun, gap, his, late, x))
            if rng.random() < .2: n = str(rng.choice(list(moves))); again[0] += 1; again[1] += duel(sim, at, u, gap, stun, moves[n], his, late) != x[n]
    json.dump(dict(fights=R), open(out, "w")); print(len(R), "fights, each with every move;", again[0], "played again, other end:", again[1]); show_fights([out])


def border(files=()):
    """Walk out over the border of every map: is it a wall, as the wall rays say? With recorded rounds (hidden.py rec): how often a wall ray that ends at an open border is the nearest thing that way within 5 units"""
    from bfu_sim._sim_core import SimCore
    from training.bridge_obs import load_arena_dict
    from training.map_info import build_map_info
    from allen_bot.probes.frameperfect import C
    from allen_bot.aimbot import RAY_DIRS, V2_RAY_OFF
    from allen_bot.features import adapt_obs_277
    from allen_bot.mapgrid import _pts_in_shape
    maps = ("rooms", "maze", "enclosed", "square", "temple", "pinball"); OPEN = {}
    for mi_, m in enumerate(maps):
        A = load_arena_dict(m); mi = build_map_info(A, json.loads(C)); mid, wh = np.array(mi["center"], float), np.array(mi["size"], float); told_all = []
        sim = SimCore(C, json.dumps(A), 0, 2, False, False, obs_version=2); sim.reset(1); sim.debug_set_continue_after_done(True)
        for _ in range(LOOK): sim.step(np.zeros((6, 5), np.float32))
        for side, d in (("right", (1, 0)), ("left", (-1, 0)), ("top (y+)", (0, 1)), ("bottom (y-)", (0, -1))):
            d = np.array(d, float); along = d[::-1]; ray = int(np.argmax(np.asarray(RAY_DIRS) @ d)); n = got = fell = dead = 0; told = []; free = []
            for k in np.linspace(-.49, .49, 60):
                p = mid + d * (wh / 2 - 1.) + np.abs(along) * k * wh
                if any(_pts_in_shape(p[:1], p[1:], q).any() for q in mi["solid_walls"] + mi["breakable_props"]): n += 1; free.append(False); continue
                sim.debug_clear_boomerangs(); sim.debug_set_tick(100); sim.set_player_state(0, dict(oob_timer=0., oob_duration=0.)); sim.debug_set_player_kinematics(0, float(p[0]), float(p[1]), 0., 0., 0., True, True, False)
                o = adapt_obs_277(np.asarray(sim.get_observations_version(2), np.float32))[0]; t = float(o[V2_RAY_OFF + 2 * ray]) * np.hypot(*wh); a = np.zeros((6, 5), np.float32); a[0, :2] = d; far = 0.; f = False
                for _ in range(90):
                    sim.step_fast(a); q = sim.get_player_state(0); far = max(far, float(np.dot([q["x"] - p[0], q["y"] - p[1]], d))) if q["alive"] else far; f |= bool(q["is_falling"])
                    if not q["alive"] or f: break
                out = far > t + .75; n += 1; got += out; fell += out and f; dead += out and not q["alive"]; free.append(out); told += [t] if out else []
                if not q["alive"] or f: sim.reset(1); [sim.step(np.zeros((6, 5), np.float32)) for _ in range(LOOK)]
            OPEN[mi_, side] = np.array(free); print(f"{m:9s} {side:12s} {n} spots: walks out through a 'wall' {100 * got / n:5.1f}%" + (f", told a wall {np.mean(told):.1f} ahead; falls {100 * fell / got:.0f}%" if got else ""))
    if not files: return
    import pickle
    from allen_bot.probes.hidden import Again
    A, K = Again(), defaultdict(lambda: [0, 0, 0, 0]); D = np.asarray(RAY_DIRS)
    info = [(np.array(x["center"], float), np.array(x["size"], float)) for x in (build_map_info(load_arena_dict(m), json.loads(C)) for m in maps)]
    for r in [r for f in files for r in pickle.load(open(f, "rb"))]:
        sim = A.start(r); a = np.zeros((6, 5), np.float32); mid, wh = info[r["map"]]
        for t in range(len(r["a"])):
            if t % 6 == 0 and t >= LOOK:
                m = sim.get_player_state(r["me"]); p = np.array([m["x"], m["y"]]) - mid
                if m["alive"]:
                    k = K[maps[r["map"]]]; k[0] += 1; k[3] += (np.abs(p) > wh / 2).any(); o = adapt_obs_277(np.asarray(sim.get_observations_version(2), np.float32))[r["me"]]; w = o[V2_RAY_OFF:V2_RAY_OFF + 32:2] * np.hypot(*wh); e = p + D * w[:, None]; lie = False
                    for j in range(16):
                        for side, ax, sg in (("right", 0, 1), ("left", 0, -1), ("top (y+)", 1, 1), ("bottom (y-)", 1, -1)):
                            if abs(e[j, ax] * sg - wh[ax] / 2) < .02 and w[j] < 5: lie |= bool(OPEN[r["map"], side][int(np.clip(round((e[j, 1 - ax] / wh[1 - ax] + .49) / .98 * 59), 0, 59))])
                    k[1] += lie
            a[:2] = r["a"][t][:2]; sim.step_fast(a)
    for m, k in K.items(): print(f"{m:9s} {k[0]:6d} moments: a wall ray under 5 long ends at an open border {100 * k[1] / k[0]:5.1f}%, I am outside {100 * k[3] / k[0]:4.1f}%")


def recalls(secs, seed, net, foes):
    """When is "he recalls" wrong? Every decision of real rounds: what we say, the truth, how long he has been at it, and his state"""
    import bfu_sim._sim_core as core
    from allen_bot import quickexam as Q
    tmp = tempfile.mkdtemp(); name = lambda x: os.path.splitext(os.path.basename(x))[0]; side = lambda x: ("net", Q.as_npz(x, tmp), False) if x.endswith((".pt", ".npz")) else ("bot", x)
    who = {"me": side(net), **{name(f): side(f) for f in foes}}; foes = [name(f) for f in foes]; Q.CAP = 1500; jobs = [("me", f, k, 8800000 + 7 * k + 100000 * seed) for k in range(500) for f in foes]
    T = Q.Table(who, 8); T.warm(jobs); todo = iter(jobs); live, t0, real, begin, decide, logits, new = {}, time.time(), core.exam_step, T._start, Q.Seats.decide, Q.Net.logits, {}; R = []

    def start(i, job): s = begin(i, job); live[i] = dict(foe=job[1], me=job[2] % 2, row=s.rows[job[2] % 2], t=0, since=0, gone=99, id=(job[1], job[2])); return s
    def logits_(self, f, state):
        if self is T.nets["me"]: new["f"] = f.copy()
        return logits(self, f, state)
    def decide_(self, r, *a, **k): decide(self, r, *a, **k); mine = [i for i in r if self.net[i] is T.nets["me"]]; new["rows"] = dict(zip(mine, new["f"])) if mine else {}
    def step(sims, busy, act):
        rows = new.pop("rows", {})
        for sim, i in zip(sims, busy):
            r = live[i]; f = rows.get(r["row"]); h, m = sim.get_player_state(1 - r["me"]), sim.get_player_state(r["me"]); on = h["retrieve_charge"] > 0
            r["since"], r["gone"] = (r["since"] + 1, 0) if on else (0, r["gone"] + 1)
            if f is None or not (h["alive"] and m["alive"]): continue
            state = "dashing" if h["dashing"] else "stunned" if h["stun_timer"] > 0 else "in a swing" if h["slashing"] or h["is_disarming"] else "falling" if h["is_falling"] else "armed" if h["boomerangs_held"] else "free"
            out = [d for k in range(12) if (d := sim.get_boomerang_state(k))["active"] and d["owner_id"] == 1 - r["me"]] if r["foe"] else []
            R.append((r["foe"], bool(on), bool(f[2522 + 5] > .5), float(f[2522 + 6]), float(h["retrieve_charge"]), r["since"], min(r["gone"], 99), state, len(out), out[0]["state"] if out else "-", bool(act[i][1 - r["me"], 2] > .5), float(np.hypot(h["vx"], h["vy"]))))
        x = real(sims, busy, act)
        for i in busy: live[i]["t"] += 1
        return x
    T._start, core.exam_step, Q.Seats.decide, Q.Net.logits = start, step, decide_, logits_; n = 0
    for _ in T.play(lambda: next(todo, None) if time.time() - t0 < secs else None): n += 1
    print(n, "rounds,", len(R), "decisions; he recalls", f"{100 * np.mean([r[1] for r in R]):.1f}%")
    for f in foes:
        x = [r for r in R if r[0] == f]; print(f"{f:10s} {len(x):6d}  recalls {100 * np.mean([r[1] for r in x]):5.1f}%  missed {100 * np.mean([r[1] and not r[2] for r in x]):5.2f}%  false alarm {100 * np.mean([r[2] and not r[1] for r in x]):5.2f}%")
    for title, pick in (("MISSED", lambda r: r[1] and not r[2]), ("FALSE ALARM", lambda r: r[2] and not r[1])):
        x = [r for r in R if pick(r)]; C = defaultdict(int); print(f"{title}: {len(x)} = {100 * len(x) / len(R):.2f}% of the decisions")
        for r in x: age = r[5] if r[1] else r[6]; C[("at it for" if r[1] else "stopped") + " " + next(q for u, q in ((6, "1-6 ticks"), (14, "7-14"), (24, "15-24"), (60, "25-60"), (98, "61-98"), (9e9, "99+ / never")) if age <= u), r[7], "disc " + str(r[9]), "button down" if r[10] else "button up"] += 1
        for k, v in sorted(C.items(), key=lambda q: -q[1])[:14]: print(f"   {100 * v / len(x):5.1f}%  " + ", ".join(k))


def deaths(files):
    """My deaths in recorded rounds (hidden.py rec): how many outside the zone, in water, in sudden death"""
    import pickle
    from allen_bot.probes.hidden import Again
    A, C, late = Again(), defaultdict(int), []
    for r in [r for f in files for r in pickle.load(open(f, "rb"))]:
        sim = A.start(r); a = np.zeros((6, 5), np.float32); C["rounds"] += 1; me = r["me"]; C["rounds that reach sudden death (45 s)"] += len(r["a"]) >= 2700; was = sim.get_player_state(me)
        for t in range(len(r["a"])):
            a[:2] = r["a"][t][:2]; sim.step_fast(a); m = sim.get_player_state(me)
            if t % 2 == 0 and m["alive"]: C["my decisions"] += 1; C["my decisions outside the zone"] += m["oob_timer"] > 0
            if was["alive"] and not m["alive"]: C["I die"] += 1; C["I die outside the zone"] += was["oob_timer"] > 0; C["I die falling"] += bool(was["is_falling"]); C["I die in sudden death"] += t >= 2700; C[f"map {r['map']}: I die"] += 1; C[f"map {r['map']}: I die falling"] += bool(was["is_falling"])
            if m["is_falling"] and not was["is_falling"]: late.append((r["map"], round(was["x"], 1), round(was["y"], 1), t, r["foe"]))
            was = m
    for k in sorted(C): print(f"{k:45s} {C[k]}")
    print("I fall: map, x, y, tick, enemy", late)


def show_fights(files):
    R = [r for f in files for r in json.load(open(f))["fights"]]
    for stun, base in ((25, "dash, slash early"), (41, "dash, slash early"), (0, "dash at him, throw after it"), (24, "dash, slash: menu, lucky look"), (40, "dash, slash: menu, lucky look")):
        x = [r for r in R if r[0] == stun]; print(f"\nboth stunned for {stun / 60:.2f} s" if stun else "\nnobody stunned", f"({len(x)} fights): he dies / I die / he dies minus I die, per 100 fights; at 3, 4.5 and 6 apart; against '{base}'")
        for n in x[0][4]:
            v = np.array([r[4][n] for r in x], float); d = v[:, 1] - v[:, 0]; b = np.array([r[4][base][1] - r[4][base][0] for r in x], float); g = np.array([r[1] for r in x])
            print(f"  {n:36s} {100 * v[:, 1].mean():5.1f} / {100 * v[:, 0].mean():5.1f} / {100 * d.mean():+6.1f} | " + "  ".join(f"{100 * d[g == q].mean():+6.1f}" for q in (3., 4.5, 6.)) + f" | {100 * (d - b).mean():+6.1f} +- {196 * (d - b).std() / len(d) ** .5:.1f}")


def rays():
    from bfu_sim._sim_core import SimCore
    from training.bridge_obs import load_arena_dict
    from training.map_info import build_map_info
    from allen_bot.mapgrid import _pts_in_shape
    from allen_bot.probes.frameperfect import C
    from allen_bot.aimbot import RAY_DIRS, V2_RAY_OFF
    from allen_bot.features import adapt_obs_277
    rng = np.random.default_rng(0); s = np.arange(0, 60, .05)
    for m in ("rooms", "maze", "enclosed", "square", "temple", "pinball"):
        A = load_arena_dict(m); mi = build_map_info(A, json.loads(C)); sim = SimCore(C, json.dumps(A), 0, 2, False, False, obs_version=2); sim.reset(1); mid, wh = np.array(mi["center"], float), np.array(mi["size"], float); E = defaultdict(list); snap = {"moving_walls": [w.get("shape", w) for w in sim.get_snapshot().get("moving_walls", [])]}
        for _ in range(150):
            p = mid + rng.uniform(-.45, .45, 2) * wh; sim.debug_set_player_kinematics(0, float(p[0]), float(p[1]), 0., 0., 0., True, True, False); o = adapt_obs_277(np.asarray(sim.get_observations_version(2), np.float32))[0]; told = o[V2_RAY_OFF:V2_RAY_OFF + 32].reshape(16, 2) * np.hypot(*wh)
            for col, key in ((0, "walls and crates"), (1, "water")):
                if any(_pts_in_shape(p[:1], p[1:], q).any() for q in mi["solid_walls"]): continue
                for j, d in enumerate(np.asarray(RAY_DIRS)):
                    x, y = p[0] + s * d[0], p[1] + s * d[1]; hit = (np.abs(np.stack([x, y], 1) - mid) >= wh / 2).any(1) if col == 0 else np.zeros(len(s), bool)  # the border of the arena ends a wall ray
                    for q in (mi["solid_walls"] + mi["breakable_props"] + snap["moving_walls"] if col == 0 else mi["lethal_hazards"]): hit |= _pts_in_shape(x, y, q.get("shape", q))
                    E[key].append((float(told[j, col]), float(s[hit.argmax()]) if hit.any() else np.inf))
        for key, v in E.items():
            v = np.array(v); top = v[:, 0].max(); real = np.minimum(v[:, 1], top); e = v[:, 0] - real; print(f"{m:9s} {key:15s} rays {len(v):5d}  longest told {top:5.1f}  off by over .5 unit: too far {100 * (e > .5).mean():5.2f}%  too near {100 * (e < -.5).mean():5.2f}%")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "play": play(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6:])
    elif w == "rays": rays()
    elif w == "fight": fight(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
    elif w == "recalls": recalls(float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5:])
    elif w == "deaths": deaths(sys.argv[2:])
    elif w == "border": border(sys.argv[2:])
    elif w == "fights": show_fights(sys.argv[2:])
    else: show(sys.argv[2:])
