"""Duel / 6p eval for mickbot vs agents. Usage:
  python mick_eval.py MODE OPP N PROCS  (MODE duel|ffa; OPP aimbot|path/to/weights.npz|mick; ffa: 1 mick + 5 opp)
Prints JSON: win rate, kills/deaths per ep, mick death causes, mick vulnerable-at-death, slash use."""
import json
import sys
from multiprocessing import Pool

import numpy as np

ARENAS = None


def make(opp):
    if opp == "aimbot":
        from allen_bot.aimbot import AimBot
        from allen_bot.features import adapt_obs_277

        class A:
            obs_version = 2

            def __init__(self):
                self.b = AimBot(skill=1.0, seed=0)
                self.wh = np.array([[32, 32]], np.float32)

            def reset(self, seed=None):
                self.b.reset()

            def on_round_start(self, mi):
                self.wh = np.array([mi["size"]], np.float32)

            def act(self, o):
                return self.b.act(adapt_obs_277(o[None], self.wh), self.wh)[0]
        return A()
    if opp == "mick":
        from allen_bot.mickbot import MickBot
        return MickBot()
    from allen_bot.submission_v2 import AllenBotV2
    return AllenBotV2(weights_path=opp)


def play(args):
    mode, opp, seed = args
    from bfu_sim.env import BoomerangFuEnv
    from tournament.backends import call_round_start, wants_map_state
    import glob, os
    arenas = sorted(os.path.basename(p)[:-5] for p in glob.glob("data/arenas/*.json"))
    rng = np.random.default_rng(seed)
    arena = arenas[int(rng.integers(len(arenas)))]
    n = 2 if mode == "duel" else 6
    agents = [make("mick")] + [make(opp) for _ in range(n - 1)]
    seat_m = int(rng.integers(n))
    agents[0], agents[seat_m] = agents[seat_m], agents[0]
    env = BoomerangFuEnv(arena_id=arena, active_players=n, powerups_enabled=False, combat_delay_at_start_s=1.2)
    obs, _ = env.reset(seed=seed, options={"arena_id": arena, "active_players": n, "powerups_enabled": False})
    mi = env.get_map_info()
    for a in agents:
        a.reset()
        call_round_start(a, mi)
    m = agents[seat_m]
    kills = [0] * n
    died = [False] * n
    cause = None
    trace = []
    tr_out = None
    vuln = None
    winner = None
    ticks = 0
    while env.agents and ticks < 6000:
        ms = env.get_map_state(mi)
        ob2 = env.get_observations_version(2)
        acts = {}
        for s, a in enumerate(agents):
            aid = f"player_{s}"
            if aid not in env.agents:
                continue
            if wants_map_state(a):
                a.observe_map(ms)
            acts[aid] = np.clip(np.nan_to_num(np.asarray(a.act(ob2[aid]), np.float32)), [-1, -1, 0, 0, 0], 1)
        mo = ob2.get(f"player_{seat_m}")
        if mo is not None and f"player_{seat_m}" in acts:
            E = mo[15:95].reshape(5, 16)
            ne = [(round(float(np.linalg.norm(E[k, 0:2] * m.size)), 1), "".join(c for c, f in zip("ACDSs", (E[k, 7], E[k, 8], E[k, 10], E[k, 11], E[k, 12])) if f > 0.5)) for k in range(5) if E[k, 4] > 0.5][:2]
            a = acts[f"player_{seat_m}"]
            trace.append((ticks, m.why, round(max(0.0, m.my_ready - m.t), 2), int(mo[6] > 0.5), ne,
                          "".join(c for c, f in zip("TDS", a[2:5]) if f > 0.5)))
            del trace[:-30]
        pre_vuln = (m.prev_slashing or (m.my_ready - m.t) > 0) or ob2.get(f"player_{seat_m}", np.ones(277))[6] < 0.5
        obs, _, terms, truncs, infos = env.step(acts)
        ticks += 1
        snap = env.get_snapshot()
        for ev in snap.get("events", []):
            if ev.get("type") == "kill":
                k, v = ev.get("killer_id"), ev.get("victim_id")
                if isinstance(k, int) and 0 <= k < n and k != v:
                    kills[k] += 1
                if v == seat_m and cause is None:
                    cause = str(ev.get("cause"))
                    vuln = bool(pre_vuln)
                    tr_out = trace[::3] + trace[-2:]
        for p in snap.get("players", []):
            pid = int(p.get("id", -1))
            if 0 <= pid < n and not p.get("alive", True):
                died[pid] = True
        for info in infos.values():
            if isinstance(info, dict) and info.get("winner_id") is not None:
                winner = int(info["winner_id"])
        if all(terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents[:n]):
            break
    if died[seat_m] and cause is None:
        cause = "other"
    return dict(arena=arena, win=winner == seat_m, k=kills[seat_m], d=died[seat_m], cause=cause, vuln=vuln,
                ok=sum(kills) - kills[seat_m], ticks=ticks, st=m.stats, tr=tr_out, seed=seed)


if __name__ == "__main__":
    mode, opp, N, P = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    base = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    with Pool(P) as pool:
        R = pool.map(play, [(mode, opp, base + i) for i in range(N)], chunksize=1)
    c = {}
    for r in R:
        if r["d"]:
            key = r["cause"] + ("/vuln" if r["vuln"] else "")
            c[key] = c.get(key, 0) + 1
    st = {}
    for r in R:
        for k, v in r["st"].items():
            st[k] = st.get(k, 0) + v
    out = dict(mode=mode, opp=opp.split("/")[-1], n=N, win=round(np.mean([r["win"] for r in R]), 3),
               kills=round(np.mean([r["k"] for r in R]), 3), deaths=round(np.mean([r["d"] for r in R]), 3),
               opp_kills_on_others=round(np.mean([r["ok"] for r in R]), 3), ticks=int(np.mean([r["ticks"] for r in R])),
               causes=dict(sorted(c.items(), key=lambda x: -x[1])), per_ep={k: round(v / N, 2) for k, v in st.items()})
    print("RESULT", json.dumps(out), flush=True)
    for r in R:
        if r["d"]:
            print("DEATH", out["opp"], mode, "seed", r["seed"], r["arena"], r["cause"], "vuln" if r["vuln"] else "")
            for x in (r["tr"] or []):
                print("   ", x)
