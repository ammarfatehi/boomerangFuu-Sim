"""Row 138 (Allen: "it seems like we're missing game data"): which facts of the game does the bot not see, how much do they change a fight, how often do they come up?
  python -m allen_bot.probes.hidden rec OUT.pkl SECONDS NET FOE [FOE ...]   real rounds, of 25 s at most (NET, FOE: .pt, .npz, mick or juker): the buttons, and the four clocks our inputs show
  python -m allen_bot.probes.hidden count ROUNDS.pkl [ROUNDS.pkl ...]       played again to the tick: how often each fact is there, how wrong our clocks are
  python -m allen_bot.probes.hidden fight OUT.json SECONDS SEED [FACT ...]  as seat.py: the same fight twice, only ONE fact changed, at open spots, with random moves of both
  python -m allen_bot.probes.hidden show OUT.json [OUT.json ...]"""
import json, os, pickle, sys, tempfile, time, numpy as np
from collections import defaultdict

MAPS = ["rooms", "maze", "enclosed", "square", "temple", "pinball"]; FLY = ("flying", "returning"); LOOK = 80  # the first 1.2 s nobody can attack
DASH_CD, SLASH_CD, DASH_S = .55, .66, .2; LOW = np.array([-1, -1, 0, 0, 0], np.float32)


# ------------------------------------------------------------------------------------------------------------------ rec
def rec(out, secs, net, foes):
    import bfu_sim._sim_core as core
    seed = os.environ.get("SEED", 0); t0 = time.time()
    from allen_bot import quickexam as Q
    tmp = tempfile.mkdtemp(); name = lambda x: os.path.splitext(os.path.basename(x))[0]; side = lambda x: ("net", Q.as_npz(x, tmp), False) if x.endswith((".pt", ".npz")) else ("bot", x)
    who = {"me": side(net), **{name(f): side(f) for f in foes}}; foes = [name(f) for f in foes]; Q.CAP = 1500; jobs = [("me", f, k, 8300000 + 7 * k + 100000 * int(seed)) for k in range(500) for f in foes]
    T = Q.Table(who, 8); T.warm(jobs); todo = iter(jobs); live, done, real = {}, [], core.exam_step; begin = T._start

    def start(i, job):
        s = begin(i, job); live[i] = dict(foe=job[1], me=job[2] % 2, map=s.map, seed=job[3], a=[], clock=[], rows=list(s.rows), gone=[None, None]); return s

    def step(sims, busy, act):
        fe = T.all.fe
        for i in busy:
            r = live[i]; r["a"].append(np.clip(np.nan_to_num(act[i, :2]), LOW, 1))  # as exam_step cuts them
            if len(r["a"]) % 2 == 1:
                r["clock"].append([None if w is None else (float(fe.self_dash_cd[w]), float(fe.self_slash_cd[w]), float(fe.opp_dash_cd[w, 1 - s]), float(fe.opp_slash_cd[w, 1 - s])) for s, w in enumerate(r["rows"])])
        x = real(sims, busy, act)
        for i in busy:
            for s in (0, 1):
                if not x[1][i, s] and live[i]["gone"][s] is None: live[i]["gone"][s] = len(live[i]["a"])
        return x
    T._start, core.exam_step = start, step
    for job, win, cause, ticks in T.play(lambda: next(todo, None) if time.time() - t0 < secs else None):
        i = next(i for i, r in live.items() if r["seed"] == job[3] and r["foe"] == job[1]); r = live.pop(i); r.update(win=win, cause=cause, ticks=ticks, dead=r.pop("gone"), a=np.array(r["a"], np.float32)); done.append(r)
    pickle.dump(done, open(out, "wb"))
    for f in foes: print(f, len([r for r in done if r["foe"] == f]), "rounds, won", round(float(np.mean([r["win"] == r["me"] for r in done if r["foe"] == f])), 2), "ticks", round(float(np.mean([r["ticks"] for r in done if r["foe"] == f]))))


# ------------------------------------------------------------------------------------------------------------------ playing again
class Again:
    def __init__(self):
        from allen_bot.quickexam import World
        self.w = World(); self.env = [self.w.free[a][0] for a in range(6)]

    def start(self, r):
        e = self.env[r["map"]]
        e.reset(seed=r["seed"], options={"arena_id": MAPS[r["map"]], "active_players": 2, "powerups_enabled": False, "record_replay": False, "spawn_jitter": self.w.be.spawn_jitter, "absent_seats": [], "shield_seats": [], "round_end_delay_s": 1.45})
        return e._sim


def discs(sim): return [(k, d) for k in range(4) if (d := sim.get_boomerang_state(k))["active"]]


# ------------------------------------------------------------------------------------------------------------------ count
def count(files):
    A, R = Again(), [r for f in files for r in pickle.load(open(f, "rb"))]; C, near, err, PAR, bad = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int)), defaultdict(list), defaultdict(list), 0
    for r in R:
        sim = A.start(r); a = np.zeros((6, 5), np.float32); me, he = r["me"], 1 - r["me"]; was, wait, par, bump, odd, before, dash = [None, None], [-99, -99], [], -99, [-1, -1], [False, False], [[None, 0.], [None, 0.]]
        for t in range(len(r["a"])):
            P = [sim.get_player_state(i) for i in (0, 1)]; al = P[0]["alive"] and P[1]["alive"]
            if al and t >= LOOK:
                D = discs(sim); m, h = P[me], P[he]; gap = float(np.hypot(m["x"] - h["x"], m["y"] - h["y"])); fight = gap <= 6
                for i in (0, 1):  # a swing that starts: was the button pressed in the tick before, or did the game remember an older press?
                    on = P[i]["slashing"] or P[i]["is_disarming"]
                    if on and was[i] is False:
                        w = "me" if i == me else "he"; C[f"{w} swings"][r["foe"]] += 1; C[f"{w} swings, remembered press"][r["foe"]] += int(r["a"][t - 1, i, 4] <= .5)
                    was[i] = on; now = on or P[i]["dashing"]; odd[i] = t if now and not before[i] else odd[i]; before[i] = now
                    if on or P[i]["dashing"]: wait[i] = -99  # any success empties the memory
                if t % 2 == 0:
                    his = [d for _, d in D if d["owner_id"] == he]; mine = [d for _, d in D if d["owner_id"] == me]; fly = lambda d: d["state"] in FLY + ("free",)
                    out_h = h["boomerangs_held"] == 0
                    f = {"all": True, "he recalls": h["retrieve_charge"] > 0, "he is stunned": h["stun_timer"] > 0, "I am stunned": m["stun_timer"] > 0, "he walks slowly after a throw": h["aim_move_lag"] > 0, "I walk slowly after a throw": m["aim_move_lag"] > 0,
                         "he walks as one disarmed": h["disarmed"], "I walk as one disarmed": m["disarmed"], "he is pushed": h["push_timer"] > 0, "I am pushed": m["push_timer"] > 0, "his disc flies": any(map(fly, his)), "my disc flies": any(map(fly, mine)),
                         "his disc, full charge": any(fly(d) and d["aim_power"] >= 1 for d in his), "his disc just parried": any(d["was_just_deflected"] for d in his), "his disc lies": any(d["state"] == "dropped" for d in his), "a slash press of his waits": t - wait[he] <= 20, "a slash press of mine waits": t - wait[me] <= 20, "he falls": h["is_falling"], "I fall": m["is_falling"],
                         "his disc is soon nobody's": any(0 < d["public_timer"] < 1 for d in his), "he recalls, not to be seen yet": 0 < h["retrieve_charge"] <= .055, "he is armed, I am not": not out_h and m["boomerangs_held"] == 0,
                         "I am armed, he is not": out_h and m["boomerangs_held"] > 0, "both armed": not out_h and m["boomerangs_held"] > 0, "he began a dash or swing at the odd tick": odd[he] == t - 1, "a parry or clash in the last 10 ticks": t - bump < 10, "he charges": h["charge_timer"] > 0, "he charges, not shown yet": 0 < h["charge_timer"] < .1, "stored speed differs": np.hypot(h["vs_x"] - h["vx"], h["vs_y"] - h["vy"]) > .5}
                    if r["map"] in (1, 3):
                        g = sim.get_snapshot().get("moving_walls", []); f["a gate moves"] = any(w["state"] != "Static" for w in g); f["a gate moves within 4"] = any(w["state"] != "Static" and min(np.hypot(w["x"] - p["x"], w["y"] - p["y"]) for p in P) < 4 for w in g)
                    ck = r["clock"][t // 2][me]
                    for i in (0, 1):  # a dash that a swing cuts short is ready again earlier by what it did not use (one that a bump ends is not): the two flags in the observation show it
                        if P[i]["dashing"] and dash[i][0] is None: dash[i] = [t, 0.]
                        elif not P[i]["dashing"] and dash[i][0] is not None: dash[i] = [None, max(DASH_S - (t - dash[i][0]) / 60, 0.) * bool(P[i]["slashing"] or P[i]["is_disarming"] or P[i]["is_lunging"])]
                    if ck is not None:
                        for name, x, w, p in (("my dash clock, put right", ck[0], me, m), ("his dash clock, put right", ck[2], he, h)): err[name].append(max(x * DASH_CD - dash[w][1], 0) - max(p["dash_cd"], 0))
                        for name, x, y in (("my dash clock", ck[0] * DASH_CD, max(m["dash_cd"], 0)), ("my slash clock", ck[1] * SLASH_CD, max(m["slash_cd"], 0)), ("his dash clock", ck[2] * DASH_CD, max(h["dash_cd"], 0)), ("his slash clock", ck[3] * SLASH_CD, max(h["slash_cd"], 0))):
                            e = x - y; err[name].append(e)
                            f[f"{name} wrong by over .05 s"] = abs(e) > .05; f[f"{name} says not ready, he is" if name[1] != "y" else f"{name} says not ready, I am"] = x > .05 and y <= .017
                    for k, v in f.items():
                        if v:
                            C[k][r["foe"]] += 1; near[k][r["foe"]] += int(fight)
            if al and t >= LOOK:
                for i in (0, 1):
                    if r["a"][t, i, 4] > .5 and P[i]["slash_cd"] > .034: wait[i] = t  # too early: the game keeps it for .35 s
            a[:2] = r["a"][t]; sim.step_fast(a)
            if al and t >= LOOK:
                ev = sim.get_snapshot()["events"]; bump = t + 1 if any("parry" in str(e.get("type")) or "clash" in str(e.get("type")) for e in ev) else bump
                for i in {e["killer_id"] for e in ev if e.get("type") == "parry" and e.get("cause") == "slash_parry" and e.get("killer_id") in (0, 1)}:
                    par.append((i == me, t, sim.get_player_state(i)["stun_timer"] > .7))
        for mine_, t, stun in par:  # who parried, and was it a full disc: then he stands stunned for .8 s
            d = next((k for k in range(t, min(t + 60, len(r["a"]))) if r["dead"][me if mine_ else he] is not None and r["dead"][me if mine_ else he] <= k), None)
            PAR["me" if mine_ else "he"].append((bool(stun), d is not None))
        end = [bool(sim.get_player_state(i)["alive"]) for i in (0, 1)]; bad += (end[0] and not end[1], end[1] and not end[0]) != (r["win"] == 0, r["win"] == 1)
    for w, x in PAR.items():
        x = np.array(x); print(w, "parried", len(x), "discs;", int(x[:, 0].sum()), "of them stunned the one who parried; dead within 1 s: stunned", round(float(x[x[:, 0], 1].mean()), 2) if x[:, 0].any() else "-", " not stunned", round(float(x[~x[:, 0], 1].mean()), 2) if (~x[:, 0]).any() else "-")
    foes = list(C["all"]); part = lambda X, k: 100 * float(np.mean([X[k][f] / max(X["all"][f], 1) for f in foes]))  # every opponent counts the same, however long his rounds are
    print(len(R), "rounds,", bad, "end differently when played again; decisions", {f: C["all"][f] for f in foes}, "within 6:", {f: near["all"][f] for f in foes}); share = {k: (part(C, k), part(near, k)) for k in C if "swings" not in k}
    for k in sorted(share, key=lambda k: -share[k][1]): print(f"{k:45s} {share[k][0]:6.2f}% of all   {share[k][1]:6.2f}% within 6", {f: round(100 * near[k][f] / max(near["all"][f], 1), 1) for f in foes})
    for w in ("me", "he"): print(w, "swings", sum(C[f"{w} swings"].values()), "from a remembered press", dict(C[f"{w} swings, remembered press"]))
    for k, e in err.items(): e = np.array(e); print(k, "error: mean", round(float(np.abs(e).mean()), 4), "s; over .05 s:", round(100 * float((np.abs(e) > .05).mean()), 2), "%; too long", round(100 * float((e > .05).mean()), 2), "too short", round(100 * float((e < -.05).mean()), 2), "; when wrong, by", round(float(np.abs(e[np.abs(e) > .05]).mean()), 3) if (np.abs(e) > .05).any() else "-", "s")


# ------------------------------------------------------------------------------------------------------------------ fight
T, WATCH, GAPS = 12, 42, (2.5, 4., 5.5)  # the look is at tick T; ticks watched after it
PLAN = {  # tick of the dash, of the slash, of the throw (press, let go one tick later); where the stick points: at him, away, aside, nowhere
    "stand": (None, None, None, 0), "slash": (None, 1, None, 1), "throw": (None, None, 0, 1), "dash at him": (1, None, None, 1), "dash, slash early": (1, 4, None, 1), "dash, slash late": (1, 8, None, 1),
    "dash away": (1, None, None, -1), "dash aside": (1, None, None, 2), "walk away": (None, None, None, -1), "walk at him": (None, None, None, 1), "wait, slash": (None, 8, None, 1), "parry": (None, None, None, 0)}
MINE = [p for p in PLAN if p not in ("walk at him", "wait, slash")]; HIS = ["stand", "slash", "throw", "dash at him", "dash, slash early", "dash, slash late", "dash away", "walk at him"]; LATE = (0, 1, 2, 4, 7, 10); LONG = (6, 12, 18, 24, 30)  # when he begins, in ticks after the look; LONG: he recalls until then (nobody can walk while recalling)
STATE = {"both armed": (1, 1), "he has none": (1, 0), "I have none": (0, 1), "his disc flies at me": (1, 1)}  # who holds a disc (me, he)
ANY = "both armed, he has none, I have none"; STUCK = dict(dash_cd=.15, can_dash=False, can_walk=False, can_rotate=False)
FACTS = {  # name -> (states, what is so at tick T, what is so instead). A dict goes to him, ("me", dict) to me, a word is handled in `go`
    "yardstick: he stands .05 aside": (ANY, None, "aside"),
    "yardstick: my button one tick later": (ANY, None, "late"),
    "who moves first (D237)": (ANY, None, "seat"),
    "a shield on him": (ANY, None, "shield"),
    "he recalls, and stands for it": ("he has none", None, "recall"),
    "his dash is back .15 s earlier": (ANY, STUCK, None),
    "my dash is back .15 s earlier": (ANY, ("me", STUCK), None),
    "my dash is back .1 s earlier": (ANY, ("me", {**STUCK, "dash_cd": .1}), None),
    "his stun: .6 s left, not .15 (D153)": ("both armed, he has none", dict(stun_timer=.15), dict(stun_timer=.6)),
    "a slash press of his waits": ("both armed", "cooling", "cooling, pressed"),
    "safe from each other after a parry or clash": (ANY, None, "safe"),
    "his disc is fully charged": ("his disc flies at me", None, "charged"),
    "his disc turns back .1 s sooner": ("his disc flies at me", None, "clock"),
    "he walks as one disarmed": ("he has none", dict(disarmed=False), dict(disarmed=True)),
    "his move began one tick later (the odd tick)": (ANY, None, "odd"),
    "order of the hits in a tick": (ANY, None, "order"),
    "contacts of one tick the other way round": (ANY + ", his disc flies at me", None, "contacts"),
}


def rot(u, k): c, s = np.cos(np.pi / 4 * k), np.sin(np.pi / 4 * k); return np.array([u[0] * c - u[1] * s, u[1] * c + u[0] * s], np.float32)


def press(a, w, plan, k, u):
    """the buttons of player w, k ticks after he began"""
    d, s, th, way = PLAN[plan]
    if k < 0: return
    if k <= 14 or way == -1: a[w, :2] = 0 if way == 0 else u if way == 1 else rot(u, 4) if way == -1 else rot(u, 2)
    for tick, b in ((th, 2), (d, 3), (s, 4)):
        if tick is not None and k == tick: a[w, b] = 1


def go(sim, me_at, u, gap, state, lie, my, his, late, fact):
    """One fight. -> (I am dead, he is dead, I was stunned, he was stunned, I hold a disc, he holds one), and where everything was on the way"""
    who, x = fact if isinstance(fact, tuple) else ("he", fact); word = x if isinstance(x, str) else ""; armed = STATE[state]; me, he = (1, 0) if word == "seat" else (0, 1); at = [me_at, me_at + u * gap]; f = float(np.arctan2(u[1], u[0]))
    sim.debug_clear_boomerangs(); sim.debug_set_tick(100)
    if word == "aside": at[1] = at[1] + rot(u, 2) * .05
    for w, p, ang, h in ((me, at[0], f, armed[0]), (he, at[1], f + np.pi, armed[1])):
        sim.debug_set_player_kinematics(w, float(p[0]), float(p[1]), 0., 0., float(ang), h, True, False); sim.set_player_state(w, dict(dead_time=0., dead_wait=0, killer=w, shield=False, disarms_left=1 - h))
    for w, h, p, q in ((me, armed[0], at[0], lie[0]), (he, armed[1], at[1], lie[1])):
        if not h: sim.debug_set_boomerang(w, w, "Dropped", dict(x=float(p[0] + q[0]), y=float(p[1] + q[1])))
    a, stun, path = np.zeros((6, 5), np.float32), [False, False], []
    for t in range(T + WATCH):
        a[:] = 0; k = t - T
        if state == "his disc flies at me":
            if t < 4: a[he, :2] = -u
            if t == 2: a[he, 2] = 1
        if t == T - 3 and word.startswith("cooling"): sim.set_player_state(he, dict(slash_cd=.15)); a[he, 4] = "pressed" in word; a[he, :2] = -u
        if t == T:
            if isinstance(x, dict): sim.set_player_state(me if who == "me" else he, x)
            elif word == "shield": sim.debug_grant_powerup(he, "shield")
            elif word == "recall": sim.set_player_state(he, dict(retrieve_charge=.05, prev_throw_hold=True))
            elif word == "safe": sim.set_player_state(me, dict(deflected_player_frames=[(he, 9)])); sim.set_player_state(he, dict(deflected_player_frames=[(me, 9)]))
            if word in ("charged", "clock"):
                for i, d in discs(sim):
                    if d["owner_id"] == he: sim.set_boomerang_state(i, dict(aim_power=1.) if word == "charged" else dict(throw_timer=d["throw_timer"] + .1))
        if k >= 0:
            if my == "parry":
                m = sim.get_player_state(me); near = [(float(np.hypot(d["x"] - m["x"], d["y"] - m["y"])), d["x"] - m["x"], d["y"] - m["y"]) for _, d in discs(sim) if d["owner_id"] == he and d["state"] in FLY]
                if near and k < 25: g, dx, dy = min(near); a[me, :2] = dx / max(g, 1e-5), dy / max(g, 1e-5); a[me, 4] = g < 3.2 and k > 0
            else: press(a, me, my, k - (word == "late"), u)
        j = k - late - (word == "odd") + 1; press(a, he, his, j, -u)
        if word == "recall" and k >= 0 and (j < 1 or his == "stand"): a[he] = 0; a[he, 2] = 1
        if word == "order": sim.debug_set_callback_order(player_order=[0, 1, 2, 3, 4, 5])
        if word == "contacts" and k >= 0: sim.debug_set_callback_order(parry_before_slash_mask=63, parry_before_dmg_mask=63, catch_before_parry_mask=63, catch_before_death_mask=63, charge_before_parry_mask=63)
        sim.step_fast(a)
        if k >= 0 and k % 3 == 2:
            P = sim.get_player_state(me), sim.get_player_state(he); stun = [s or p["stun_timer"] > 0 for s, p in zip(stun, P)]; dead = [not p["alive"] for p in P]
            path += [round(float(p[c]), 3) for p in P for c in ("x", "y")] + [round(float(d[c]), 3) for _, d in discs(sim) for c in ("x", "y")]
            if all(dead) or (any(dead) and k > 25): break
    P = sim.get_player_state(me), sim.get_player_state(he)
    return tuple(int(v) for v in (not P[0]["alive"], not P[1]["alive"], *stun, P[0]["boomerangs_held"] > 0, P[1]["boomerangs_held"] > 0)), path


def fight(out, secs, seed, only):
    from bfu_sim._sim_core import SimCore
    from training.bridge_obs import load_arena_dict
    from allen_bot.probes.frameperfect import C
    rng = np.random.default_rng(seed); names = only or list(FACTS); X = {n: [] for n in names}; t0 = time.time(); z = np.zeros((6, 5), np.float32); again, sims, spots, far = [0, 0], [], 0, np.full((2, 2), 9.)
    for m in ("rooms", "temple"):  # no gates and no crates there: nothing of a fight stays behind
        sim = SimCore(C, json.dumps(load_arena_dict(m)), 0, 2, False, False, obs_version=2); sim.reset(1); sim.debug_set_continue_after_done(True); mid = np.array([[p["x"], p["y"]] for p in sim.get_snapshot()["players"][:2]]).mean(0)
        for _ in range(LOOK): sim.step(z)
        sims.append((m, sim, mid))
    while time.time() - t0 < secs:
        m, sim, mid = sims[int(rng.integers(2))]; at = (mid + rng.uniform(-8, 8, 2)).astype(np.float32); u = rot(np.array([1., 0.]), rng.uniform(0, 8))
        if any(go(sim, at, w * u, g, "he has none", far, my, "stand", 0, None)[0][1] != 1 for w, g, my in ((1, 3., "slash"), (1, 6., "throw"), (-1, 3., "slash"))): continue  # open ground before me and behind me
        spots += 1
        for n in names * 3:
            where, one, two = FACTS[n]; state = str(rng.choice(where.split(", "))); gap = float(rng.choice(GAPS)) + 3 * ("flies" in state); my, his, late = str(rng.choice(MINE)), str(rng.choice(HIS)), int(rng.choice(LONG if two == "recall" else LATE)); lie = [rot(u, rng.uniform(0, 8)) * rng.uniform(2.5, 7) for _ in (0, 1)]
            (f1, p1), (f2, p2) = (go(sim, at, u, gap, state, lie, my, his, late, x) for x in (one, two)); X[n].append((m, state, gap, my, his, late, f1, f2, int(p1 != p2)))
            if rng.random() < .05: again[0] += 1; again[1] += go(sim, at, u, gap, state, lie, my, his, late, one) != (f1, p1)
    json.dump(X, open(out, "w")); print(spots, "spots,", sum(map(len, X.values())), "pairs of fights,", again[0], "played a third time, other path or end:", again[1]); show([out])


def worth(D):
    """D: (state and gap, my move, v one, v two), v = +1 he dies, -1 I die. How much more per 100 fights does the best move bring if I know the fact? The move is picked on one half of the fights and paid on the other."""
    g, p, v = np.array([d[0] for d in D]), np.array([d[1] for d in D]), np.array([d[2:] for d in D], float); half = np.arange(len(D)) % 2; got = []
    mean = lambda h, x: np.array([v[m].mean(0) if (m := (half == h) & (g == x) & (p == q)).any() else (np.nan, np.nan) for q in range(len(MINE))])
    for x in np.unique(g):
        for A, B in ((mean(0, x), mean(1, x)), (mean(1, x), mean(0, x))):
            ok = ~np.isnan(A + B).any(1); A, B = A[ok], B[ok]
            if len(A): got.append(np.mean([B[A[:, i].argmax(), i] for i in (0, 1)]) - B[A.mean(1).argmax()].mean())
    return 100 * float(np.mean(got))


def show(files):
    X = defaultdict(list)
    for f in files:
        for n, x in json.load(open(f)).items(): X[n] += x
    print(f"{'':46s} fights other path | another death / any other end | he dies | I die | worth knowing, per 100 fights | the pair of moves it changes most")
    for n, x in X.items():
        a, b = np.array([r[6] for r in x]), np.array([r[7] for r in x]); dead, other = (a[:, :2] != b[:, :2]).any(1), (a != b).any(1); D = [(f"{r[1]} {r[2]}", MINE.index(r[3]), r[6][1] - r[6][0], r[7][1] - r[7][0]) for r in x]
        boot = [worth([D[i] for i in 2 * np.random.default_rng(s).integers(0, len(D) // 2, len(D)) + np.arange(len(D)) % 2]) for s in range(20)] if len(D) > 400 else [0]; cells = defaultdict(list)
        for r, p, q in zip(x, a, b): cells[r[1], r[3], r[4]].append((p[1], q[1], p[0], q[0]))
        top = max(((k, 100 * np.mean(v, 0), len(v)) for k, v in cells.items() if len(v) >= 12), key=lambda q: abs(q[1][1] - q[1][0]) + abs(q[1][3] - q[1][2]), default=None); A, B = 100 * a.mean(0), 100 * b.mean(0)
        print(f"{n:46s} {len(x):5d} {100 * np.mean([r[8] for r in x]) if len(x[0]) > 8 else -1:5.0f}% | {100 * dead.mean():5.1f} +- {196 * dead.std() / len(x) ** .5:.1f}% {100 * other.mean():5.1f}% | {A[1]:4.1f} > {B[1]:4.1f} | {A[0]:4.1f} > {B[0]:4.1f} | {worth(D):5.1f} +- {2 * np.std(boot):.1f} |", "" if top is None else f"{top[0]}: he dies {top[1][0]:.0f} > {top[1][1]:.0f}, I die {top[1][2]:.0f} > {top[1][3]:.0f} ({top[2]})")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "rec": rec(sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5:])
    elif w == "count": count(sys.argv[2:])
    elif w == "show": show(sys.argv[2:])
    else: fight(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
