"""routertrain.py (D328): the router that learns is the router that plays, and it learns what pays."""
import os

import numpy as np
import pytest
import torch

from allen_bot import goals as G, routertrain as RT
from allen_bot.autorouter import FILE, READS, SHARP, AutoRouter
from allen_bot.goals import block


def moments(n: int, seed: int = 0) -> tuple:
    g = np.random.default_rng(seed); x = np.zeros((n, READS), np.float32); x[:, :2] = g.uniform(-.8, .8, (n, 2)); x[:, 6] = g.random(n) < .5
    o = 106; x[:, o:o + 2] = g.uniform(-.4, .4, (n, 2)); x[:, o + 4] = 1; q = np.zeros((n, G.GOAL_W), np.float32); each = q[:, :52].reshape(n, 13, 4); each[..., 0] = g.random((n, 13)) < .7; each[:, G.CENTER, 0] = 1
    a = g.uniform(-np.pi, np.pi, (n, 13)); each[..., 1], each[..., 2], each[..., 3] = np.cos(a) * each[..., 0], np.sin(a) * each[..., 0], g.random((n, 13)) * each[..., 0]; q[:, G.CHOOSE] = 1
    return x, q


def test_written_down_it_says_the_same(tmp_path):
    """the torch router, its file, and the router of the matches rate alike, before and after it was changed"""
    r = RT.torch_router(str(FILE), "cpu"); x, q = moments(200); xq = torch.from_numpy(np.concatenate([x, q], 1))
    for change in (False, True):
        if change:
            with torch.no_grad():
                for p in r.parameters():
                    if p.requires_grad: p.add_(torch.randn_like(p) * .02 * p.std().nan_to_num(0))
        RT.write(r, str(FILE), str(tmp_path / "r.npz")); a = AutoRouter(tmp_path / "r.npz").rate(x, q); b = (r.head(r.enc(xq)) / SHARP).detach().numpy()
        assert np.abs(a - b).max() < 1e-4, np.abs(a - b).max()
        assert (np.abs(a - AutoRouter(FILE).rate(x, q)).max() > 1e-3) == change


def test_the_draw_follows_the_odds(tmp_path):
    """never a place that is not there; drawn as often as the odds say, and those are what is written down"""
    d = RT.Draw(str(FILE), 3); x, q = moments(40); n = np.zeros((40, 13))
    for _ in range(600):
        to = d.pick(x, q); n[np.arange(40), to] += 1
    _, last, lp = d.last; v = block(d.r.rate(x, q) * SHARP, q, np); p = torch.softmax(torch.from_numpy(v).double(), -1).numpy()
    assert not n[q[:, 0:52:4] < .5].any() and np.abs(n / 600 - p).max() < .09 and np.allclose(np.exp(lp), p[np.arange(40), last], atol=1e-5)


def test_a_lesson_is_what_was_played():
    """one worker, one lesson: everybody alive was asked, the pay comes with the end of a round, and the net says to the recorded inputs what the worker's said"""
    import threading
    from multiprocessing import Pipe
    from allen_bot.test_navigator import KW  # noqa: F401  (the settings of the matches)
    nets = [f for f in (os.path.expanduser(f"~/.bfu/league/{x}.pt") for x in ("L300_200", "SK_117", "PC_s55")) if os.path.exists(f)]
    if len(nets) < 3: pytest.skip("needs the league's nets")
    os.environ["ALLEN_ARENAS"] = "rooms,maze,enclosed"; here, there = Pipe(); room = bytearray((RT.T + 1) * 12 * (READS + G.GOAL_W) * 2); threading.Thread(target=RT.worker, args=(there, 0, nets[0], nets[1:], [1, 1], 12, 5, str(FILE), room), daemon=True).start()
    r = RT.torch_router(str(FILE), "cpu"); won = 0
    for _ in range(3):
        here.send(str(FILE)); A, P, R, E, M, F, W, last = here.recv(); X = RT.seen(room, 12).copy(); won += len(W)
        x = torch.from_numpy(X[:RT.T][M]).float()
        with torch.no_grad(): lp = torch.log_softmax(RT.logits(r, x), -1).gather(1, torch.from_numpy(A[M].astype(np.int64))[:, None])[:, 0].numpy()
        assert np.abs(lp - P[M]).mean() < .02, np.abs(lp - P[M]).mean()
        assert set(np.unique(F)) <= {0, 1} and (R[~M] == 0).sum() >= (~M).sum() - 1  # paid after his death: moved to his last decision, unless that was in the lesson before
        assert (np.isin(np.round(R[M & E], 3), (-.5, 0, .5))).all() and (R[M & ~E] >= -1e-6).all()  # who dies is at his end
    here.send(None); assert won > 5


def test_a_kill_is_worth_what_it_should_be():
    """.5 in 90 decisions is worth .5 x .997^90 now; nothing goes back over the end of a round or to somebody dead"""
    T = 128; rew, on, end = torch.zeros(T, 2), torch.ones(T, 2, dtype=torch.bool), torch.zeros(T, 2, dtype=torch.bool); rew[90, 0], end[90] = .5, True
    v = torch.zeros(T + 1, 2); want = .5 * RT.GAMMA ** (90 - torch.arange(91.)); v[:91, 0] = want
    a, ret = RT.worth(rew, v, end, on); assert abs(float(ret[0, 0]) - .3815) < 1e-3 and a[:91].abs().max() < 1e-5  # the judge had it right: nothing was better than thought
    a, _ = RT.worth(rew, torch.zeros(T + 1, 2), end, on); assert abs(float(a[80, 0]) - .5 * (RT.GAMMA * RT.LAM) ** 10) < 1e-5 and not a[91:].any() and not a[:, 1].any()
    a, _ = RT.worth(torch.zeros(T, 2), torch.cat([torch.zeros(T, 2), torch.ones(1, 2)]), torch.zeros(T, 2, dtype=torch.bool), on); assert abs(float(a[-1, 0]) - RT.GAMMA) < 1e-5  # the last one asks the judge


def test_the_pull():
    """PPO's: towards what was good, not further than the clip, and always back from a step the wrong way"""
    for ad, ratio, want in ((1, 1, -1), (1, 1.5, 0), (1, .5, -1), (-1, .5, 0), (-1, 1.5, 1), (-1, 1, 1)):
        q = torch.tensor([float(ratio)], requires_grad=True); RT.pull(q.log(), torch.tensor([float(ad)])).backward(); assert abs(float(q.grad) - want) < 1e-5, (ad, ratio)


def test_when_the_judge_learns_changes_nothing(tmp_path):
    """while the workers play, or batch by batch in turns with the router before they begin: the same router, judge, Adams and log to the bit (on the processor; Apple's chip does not repeat itself)"""
    import json
    import subprocess
    import sys
    a, b = (os.path.expanduser(f"~/.bfu/league/{x}.pt") for x in ("L300_200", "SK_117"))
    if not os.path.exists(a) or not os.path.exists(b): pytest.skip("needs the league's nets")
    from allen_bot.standard import taught
    torch.save(taught(torch.load(a, map_location="cpu", weights_only=True)), tmp_path / "w.pt")
    run = lambda w: subprocess.Popen([sys.executable, "-W", "ignore", "-m", "allen_bot.routertrain", str(tmp_path / w), ".008", str(tmp_path / "w.pt"), f"{b}=1", "2", "--envs", "12", "--warm", "1", "--device", "cpu"],
                                     env={**os.environ, "ALLEN_JUDGE_IN_TURNS": w, "OMP_NUM_THREADS": "2"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    P = [run(w) for w in "01"]; said = [p.communicate()[0] for p in P]; assert not any(p.returncode for p in P), said[0][-900:] + said[1][-900:]
    x, y = (torch.load(tmp_path / w / "state.pt", map_location="cpu", weights_only=True) for w in "01"); flat = lambda d: {k: v for n in ("r", "J") for k, v in ((n + k, v) for k, v in d[n].items())} | {(n, i, k): v for n in ("opt", "jopt") for i, s in d[n]["state"].items() for k, v in s.items()}
    x, y = flat(x), flat(y); assert x.keys() == y.keys() and len(x) > 200 and all(torch.equal(x[k], y[k]) for k in x)
    L = [[{**json.loads(z), "sps": 0} for z in open(tmp_path / w / "log.jsonl")] for w in "01"]; assert L[0] == L[1] and sum(z["lr"] is not None and z["off"] is not None for z in L[0]) >= 2


def test_the_whole_program(tmp_path):
    """It runs, is stopped and goes on; the prediction part stays, the rest learns, also where the old router was deaf; a worker plays with the new weights"""
    import json
    import subprocess
    import sys
    a, b = (os.path.expanduser(f"~/.bfu/league/{x}.pt") for x in ("L300_200", "SK_117"))
    if not os.path.exists(a) or not os.path.exists(b): pytest.skip("needs the league's nets")
    from allen_bot.standard import taught
    torch.save(taught(torch.load(a, map_location="cpu", weights_only=True)), tmp_path / "w.pt")
    for m in (.012, .02):
        p = subprocess.run([sys.executable, "-W", "ignore", "-m", "allen_bot.routertrain", str(tmp_path / "o"), str(m), str(tmp_path / "w.pt"), f"{b}=1", "2", "--envs", "12", "--warm", "1"], capture_output=True, text=True); assert p.returncode == 0, p.stderr[-2000:]
    L = [json.loads(x) for x in open(tmp_path / "o/log.jsonl")]; s = [z["steps"] for z in L]; assert "goes on from" in p.stdout and s == sorted(s) and s[-1] >= 20000
    assert all(z["off"] is None or z["off"] < .02 for z in L) and sum(z["off"] is not None for z in L) >= 3  # the worker's odds are those of the net here, also after it changed
    old, new = np.load(FILE), np.load(tmp_path / "o/now.npz"); assert set(old.files) == set(new.files)
    for k in old.files:
        if "seer" in k: assert (old[k] == new[k]).all(), k
    k = "actor_enc.self_enc.0.weight"; dead = (old[k] == 0).all(0); assert (not dead.any() or (new[k][:, dead] != 0).any()) and (old["actor_heads.0.weight"] != new["actor_heads.0.weight"]).any()
