"""D180: does every choice we offer do something? The check that would have found the dead walks (D179) before any training.

  python -m allen_bot.choices [--stick-lock] [--aim-lock] [--goals] [--net NET.pt]
One moment is played again with every move that is on the menu, all else equal (saved simulator state, the enemy stands still). A choice is
  dead       if it ends exactly like standing still
  a double   if it ends exactly like another choice of its own kind (another direction)
Dead or double choices teach nothing: the net is graded for what happens anyway. With --goals also the places: a double is a place whose next
step is the same as another's (that is allowed: two places can lie in one direction; it is only shown).
Without --net the moves are random, every kind equally often, so that every state is seen; with it the net plays itself.
FAIL: more than MAX of the offered choices of a kind are dead, or of the slashes or throws doubles (looked at from MIN moments on). Not 0: a throw at a wall he stands against comes
straight back, and that he can see."""
from __future__ import annotations

import sys

import numpy as np

AIMED = ('slash', 'throw')  # D197: 'the same as another direction' was only shown until Dec 28, and that is how the dead aim got through
MAX, MIN, LOOKS, TAIL = 0.20, 30, 90, 6  # TAIL: ticks with nothing pressed afterwards, so that late effects count too


def outcomes(env, S, move, foe, busy):
    """(N, inputs) after this move and TAIL idle ticks; the matches are put back afterwards."""
    from allen_bot.menu import decode
    act, _ = decode(move, foe, **({"charging": busy} if getattr(env, "dash_cancel", None) else {})); buttons = np.zeros((env.N, 6, 5), np.float32)
    for t in range(len(act) + TAIL):
        buttons[:, 0] = act[t] if t < len(act) else 0
        out = env.vec.step(buttons)
    x = np.asarray(out[0]).reshape(env.N, -1).copy(); gone = np.asarray(out[3]) | np.asarray(out[4])
    for e in range(env.N): env.vec.load_state(e, S, e)
    return x, gone


def look(env, lock: bool, aim: bool = False):
    """-> offered, dead, double: (N, moves) of bool"""
    from allen_bot.menu import KIND, N_MOVES, STAND_I, holding, open_moves
    from allen_bot.reward import V2_ENEMY_OFF as ENEMY_AT
    f = np.array(env.learner_obs()); ok = open_moves(f, lock, aim, np) & env.alive[:, 0][:, None]
    e = env.obs[:, 0, ENEMY_AT:ENEMY_AT + 5]; foe = e[:, :2] * env.arena_wh[env.get_arena_indices()] * (e[:, 4:5] > 0.5); busy = holding(f)[0]
    S, auto = env.vec.save_states(), env.vec.auto_reset; env.vec.auto_reset = False
    R = [outcomes(env, S, np.full(env.N, m), foe, busy) for m in range(N_MOVES)]; env.vec.auto_reset = auto
    X, over = np.stack([r[0] for r in R], 1), np.stack([r[1] for r in R], 1).any(1); ok &= ~over[:, None]
    same = lambda a, b: np.abs(a - b).max(-1) < 1e-6
    dead = np.stack([same(X[:, m], X[:, STAND_I]) for m in range(N_MOVES)], 1); double = np.zeros_like(dead)
    for m in range(N_MOVES):
        for q in range(N_MOVES):
            if q != m and KIND[q] == KIND[m]: double[:, m] |= ok[:, q] & same(X[:, m], X[:, q])
    return ok, dead & ok & (KIND != KIND[STAND_I]), double & ok, f


def check(lock: bool = False, aim: bool = False, goals: bool = False, net: str | None = None, N: int = 32, say=print, seed: int = 5, looks: int = LOOKS, inputs: dict | None = None) -> list:
    """-> what is wrong, as sentences"""
    from allen_bot.menu import KIND, STAND
    rng = np.random.default_rng(seed); run = p = None
    if net:
        import torch
        from allen_bot.lstm import Runner
        from allen_bot.preflight import _duel
        torch.set_num_threads(1); torch.manual_seed(seed); env, p = _duel(net, "juker", N, seed, flip=0); run = Runner(p, N) if p.lstm else None; goals = p.goals
    else:
        from allen_bot.env import AllenVecEnv
        env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=seed, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, bias_dir=True, recall_feats=True, menu=True, true_inputs=True, goals=goals, **(inputs or {}))  # inputs: the run's other switches
    O, D, B, F, places = [], [], [], [], []
    for t in range(looks * 5):
        if t % 5 == 0:
            o, d, b, f = look(env, lock, aim); O.append(o); D.append(d); B.append(b); F.append(f)
            if goals:
                g = env.goals; gap = np.linalg.norm(g.next[:, :, None] - g.next[:, None], axis=-1) + 99 * np.eye(g.next.shape[1]); gap = np.where(g.ok[:, None], gap, 99); places.append(np.stack([g.ok, g.ok & (gap.min(-1) < .3)]))
        if net:
            with torch.no_grad(): L = run.logits(torch.from_numpy(np.array(env.learner_obs()))) if run else p.actor_logits(torch.from_numpy(np.array(env.learner_obs())))
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)
        else:
            from allen_bot.menu import open_kinds
            k = np.stack(open_kinds(np.array(env.learner_obs()), lock), -1); kind = (rng.random(k.shape) * k).argmax(1); a = np.zeros((N, 4), np.int64)
            a[:, 0] = [rng.choice(np.nonzero(KIND == q)[0]) for q in kind]
            if goals: a[:, 1] = (rng.random(env.goals.ok.shape) * env.goals.ok).argmax(1)
        env.step(a); env.pop_infos()
        if run: run.reset(env.ended)
    O, D, B = map(np.concatenate, (O, D, B)); bad = []
    for k, name in enumerate(("walk", "stand", "dash", "slash", "throw", "charge", "recall")):
        m = KIND == k; n = O[:, m].sum()
        if k == STAND: continue
        if not n:  # D243: this passed without a word
            asked = bool((inputs or {}).get("no_slash")) and name == "slash"
            say(f"{'ok  ' if asked else 'FAIL'} {name:7} never offered" + (" (--no-slash)" if asked else ""))
            if not asked: bad.append(f"'{name}' was never offered")
            continue
        dead, dbl = D[:, m].sum() / n, B[:, m].sum() / n; few = O[:, m].any(1).sum() < MIN; twin = dbl > MAX and not few and name in AIMED; wrong = twin or dead > MAX and not few
        say(f"{'FAIL' if wrong else 'few ' if few else 'ok  '} {name:7} offered in {O[:, m].any(1).mean():4.0%} of moments; of those choices {dead:4.0%} dead, {dbl:4.0%} the same as another direction")
        if twin: bad.append(f"{dbl:.0%} of the offered '{name}' directions do the same as another")
        if dead > MAX and not few: bad.append(f"{dead:.0%} of the offered '{name}' choices do nothing")
    if goals:
        q = np.concatenate(places, 1); say("     places with the same next step as another: " + ", ".join(f"{g} {q[1, :, i].sum() / max(q[0, :, i].sum(), 1):.0%}" for i, g in enumerate(__import__("allen_bot.goals", fromlist=["GOALS"]).GOALS)))
    check.data = O, D, B, np.concatenate(F)
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]; bad = check("--stick-lock" in a, "--aim-lock" in a, "--goals" in a, a[a.index("--net") + 1] if "--net" in a else None)
    print("CHOICES " + ("FAIL: " + "; ".join(bad) if bad else "PASS")); sys.exit(bool(bad))
