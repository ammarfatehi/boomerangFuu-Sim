"""D126: the preflight says yes to what works, no to what does not, and never takes its own crash for a pass."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from allen_bot import preflight as p


def test_opponent_must_do_its_job():
    idle, busy = dict(throws=0.0, slashes=0.0, recalling=0.0), dict(throws=45.0, slashes=20.0, recalling=0.37)
    for s in ("mickbot", "juker", "aimbot:1.0", "aimbot:1.0:recall", "runs/x/final.pt"):
        assert p.judge_opponent(s, idle) and not p.judge_opponent(s, busy), s
    assert p.judge_opponent("aimbot:1.0:recall", {**busy, "recalling": 0.0})  # D121: threw well, never recalled
    assert "ROLES" in p.judge_opponent("commit:early", busy)[0]  # nobody said what it is for


def _win(*v):
    return [(i + 1, x) for i, x in enumerate(v)]


def test_drop_rule():
    good = [.2, .6, .7, .75, .8, .85]
    assert p.drop_verdict(_win(*good))[0] == "ok"
    assert p.drop_verdict(_win(*good, .805))[0] == "warn"
    assert p.drop_verdict(_win(*good, .79))[0] == "warn"  # once is not enough to stop
    assert p.drop_verdict(_win(*good, .79, .78))[0] == "stop"
    assert p.drop_verdict(_win(*good, .79, .84))[0] == "ok"
    assert p.drop_verdict(_win(.7, .6, .6))[0] == "warn"  # HP_s1: warm starts dip early and come back
    assert p.drop_verdict(_win(.7))[0] == "ok"


def test_windows_use_pool_shares_and_skip_the_unfinished_one():
    r = [dict(step=int(i * 5e4), **{"opp/win": [1.0, 0.0]}) for i in range(50)]  # to 2.45M
    w = p.by_million(r, [3.0, 1.0])
    assert [m for m, _ in w] == [1, 2] and all(abs(v - .75) < 1e-9 for _, v in w)


def test_command_line():
    c = p.parse_train("--init a.pt --recall-feats --path-feats --smell-feats --pool-ckpts mickbot b.pt --pool-weights 2 0.5 --teach c.pt@0,1 --seed 3".split())
    assert c == dict(pool=["mickbot", "b.pt"], weights=[2.0, .5], init="a.pt", teach=["c.pt"], inputs=["--recall-feats", "--smell-feats"])
    assert p.parse_train(["--map-truth", "--smell-input"])["inputs"] == ["--smell-input"]


def test_before_refuses_and_says_why(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLEN_ARENAS", raising=False)
    a = "--init nope.pt --smell-feats --pool-ckpts mickbot commit:early --pool-weights 1".split()
    assert p.before(tmp_path, a, 1) == 1
    t = (tmp_path / "preflight.txt").read_text()
    for x in ("ALLEN_ARENAS", "--smell-feats", "commit:early", "2 opponents but 1 weights", "nope.pt", "PREFLIGHT FAIL"):
        assert x in t, x


def _run(tmp_path, wins, mode, recall=False, nan=False):
    """A stand-in trainer that writes metrics and then keeps running."""
    trainer = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (tmp_path / "args.json").write_text(json.dumps(dict(pool_weights=[1.0], recall_feats=recall)))
    rec = [{"step": int((m + i / 25) * 1e6), "train/win": w, "loss/v_loss": float("nan") if nan else 0.1} for m, w in enumerate(wins) for i in range(25)]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rec) + '{"step": 99')  # half a line
    w = subprocess.Popen([sys.executable, "-m", "allen_bot.preflight", "watch", str(tmp_path), "--pid", str(trainer.pid), "--mode", mode, "--every", "0.2"])
    try:
        rc = w.wait(25)
    except subprocess.TimeoutExpired:
        rc = None
    dead = trainer.poll() is not None
    for q in (w, trainer):
        q.kill(); q.wait()
    return rc, dead, (tmp_path / "preflight.txt").read_text() if (tmp_path / "preflight.txt").exists() else ""


@pytest.mark.skipif(sys.platform == "win32", reason="signals and pgrep")
@pytest.mark.parametrize("case", ["collapse", "nan", "warn"])
def test_watch_stops_the_trainer(tmp_path, case):
    wins = [.3, .7, .8, .85, .86, .86, .78, .77, .77]
    rc, dead, t = _run(tmp_path, [.5, .5] if case == "nan" else wins, "warn" if case == "warn" else "stop", nan=case == "nan")
    if case == "warn":
        assert rc is None and not dead and "would stop" in t and not (tmp_path / "STOPPED.txt").exists()
    else:
        assert rc == 1 and dead and (tmp_path / "STOPPED.txt").exists(), t


def test_a_broken_check_is_not_a_pass(tmp_path):
    r = subprocess.run([sys.executable, "-m", "allen_bot.preflight", "before", str(tmp_path), "--", "--pool-ckpts", "mickbot"], capture_output=True, text=True)
    assert r.returncode == 2 and "not a pass" in (tmp_path / "preflight.txt").read_text()


def test_a_large_pool_has_a_win_rate_too():
    """87 opponents, 8 of them playing: in any one window most have no number (D243: there was never a verdict)."""
    import random
    r, last, recs = random.Random(0), {}, []
    for i in range(260):
        few = r.sample(range(20), 4); recs.append({"step": int(i * 5e4), "opp/win": [(.8 if i < 160 else .5) if k in few else None for k in range(20)]})
    assert not p.by_million([dict(x) for x in recs], [1.0] * 20)
    assert p.filled(recs, last) and p.drop_verdict(p.by_million(recs, [1.0] * 20))[0] == "stop"


def test_what_was_never_checked_is_said():
    r = [{"step": int(i * 5e4), "opp/win": [None, .5]} for i in range(60)]
    t = p.missed({}, r, False, 0, False); assert len(t) == 2 and "no ckpt_1M.pt" in t[0] and "1 of 2" in t[1]
    assert p.missed(None, [], False, 0, False) and not p.missed({}, r, True, 2, True)


def test_the_gate_is_asked_again_when_a_switch_of_the_code_changes(tmp_path, monkeypatch):
    f = tmp_path / "n.pt"; f.write_bytes(b"x"); k = p.gate_key(str(f), "rooms"); monkeypatch.setenv("ALLEN_FAST_TICK", "0"); assert p.gate_key(str(f), "rooms") != k


def test_the_opponents_are_measured_once_for_a_code_and_a_net(tmp_path, monkeypatch):
    """Speed 10: the arms of a plan share both. The second time gives the same words without playing; another net or another opponent is played."""
    import multiprocessing

    import torch

    from allen_bot.policy import AllenPolicy
    monkeypatch.setenv("ALLEN_GATES_FILE", str(tmp_path / "gates.json"))
    monkeypatch.setenv("ALLEN_ARENAS", "maze,square")
    monkeypatch.setattr(p, "run_gate", lambda *a: (True, "GATE PASS"))
    monkeypatch.setattr(p, "MEASURE", (60, 4))
    nets = []
    for i in range(2):
        torch.manual_seed(i)
        nets.append(str(tmp_path / f"n{i}.pt")); torch.save(AllenPolicy(obs_dim=_obs_dim()).state_dict(), nets[-1])
    real, pools = multiprocessing.get_context, []

    def ctx(how):
        pools.append(how)
        return real(how)
    monkeypatch.setattr(multiprocessing, "get_context", ctx)

    def look(net, name, pool="mickbot"):
        out = tmp_path / name; out.mkdir()
        p.before(out, ["--init", net, "--pool-ckpts", *pool.split()], 2)
        return [x.replace(" (measured before with this code and net)", "") for x in (out / "preflight.txt").read_text().splitlines() if " opponent " in x]
    a = look(nets[0], "a")
    assert len(a) == 1 and len(pools) == 1
    assert look(nets[0], "b") == a and len(pools) == 1
    assert len(look(nets[1], "c")) == 1 and len(pools) == 2
    assert look(nets[0], "d", "mickbot juker")[0] == a[0] and len(pools) == 3
    assert "measured before" in (tmp_path / "d/preflight.txt").read_text()


def test_a_net_that_was_far_over_its_bar_is_not_measured_again(tmp_path, monkeypatch):
    """Speed 20: against another net under test. One that ever was under its bar is measured every time, and so is every bot that is not a net."""
    import json

    import torch

    from allen_bot.policy import AllenPolicy
    monkeypatch.setenv("ALLEN_GATES_FILE", str(tmp_path / "gates.json"))
    monkeypatch.setenv("ALLEN_ARENAS", "maze,square")
    monkeypatch.setattr(p, "run_gate", lambda *a: (True, "GATE PASS"))
    monkeypatch.setattr(p, "MEASURE", (60, 4))
    nets = []
    for i in range(4):
        torch.manual_seed(i)
        nets.append(str(tmp_path / f"n{i}.pt")); torch.save(AllenPolicy(obs_dim=_obs_dim()).state_dict(), nets[-1])
    foe, book = nets[3], p.measured_file()

    def look(i, **now):
        d = json.loads(book.read_text()) if book.exists() else {}
        for k, v in d.items():
            v.update(now if k.startswith("ever ") else {})
        book.write_text(json.dumps(d))
        out = tmp_path / f"{i}{now}".replace("'", "").replace(":", ""); out.mkdir()
        p.before(out, ["--init", nets[i], "--pool-ckpts", foe, "mickbot"], 2)
        said = [x for x in (out / "preflight.txt").read_text().splitlines() if " opponent " in x]
        assert len(said) == 2 and sum("mickbot" in x and "per minute" in x for x in said) == 1
        return ["not measured again" in x for x in said if foe in x][0], [v for k, v in json.loads(book.read_text()).items() if k.startswith("ever ")]
    skipped, ever = look(0)
    assert not skipped and len(ever) == 2 and all(e["nets"] == 1 and e["best"] == e["worst"] for e in ever)
    assert look(1, best=p.CLEAR, worst=1.0)[0]
    skipped, ever = look(1, best=p.CLEAR, worst=0.9)
    assert not skipped and [e["nets"] for e in ever] == [2, 2]  # Mick was not played twice against one net
    assert not look(2, best=p.CLEAR - 1, worst=5.0)[0]
    m = {"spec": foe, "throws": 0.5, "slashes": 0.25, "dashes": 0}
    assert (p.times_over(foe, m) >= 1) == (not p.judge_opponent(foe, m))


def test_the_match_check_is_played_once_for_a_kind_of_net(tmp_path, monkeypatch):
    """Speed 21: not again for another net that is built alike; for one with another mark or part, after a failure and with other code it is."""
    import torch

    from allen_bot import features as F
    from allen_bot.policy import AllenPolicy
    from allen_bot.recall import REC_W
    monkeypatch.setenv("ALLEN_GATES_FILE", str(tmp_path / "gates.json"))
    monkeypatch.setenv("ALLEN_ARENAS", "maze,square")
    monkeypatch.setattr(p, "MEASURE", (10, 2))
    played, good = [], [False]
    monkeypatch.setattr(p, "run_gate", lambda net, *a: (played.append(Path(net).stem), (good[0], "GATE " + ("PASS" if good[0] else "FAIL")))[1])

    def look(seed, **kw):
        torch.manual_seed(seed)
        name = f"n{seed}{len(kw)}"; out = tmp_path / f"{name}_{len(played)}_{good[0]}"; out.mkdir(exist_ok=True)
        torch.save(AllenPolicy(obs_dim=F.TOTAL_FEAT_DIM_PATH + REC_W, menu=True, rel=True, true=True, **kw).state_dict(), tmp_path / f"{name}.pt"); before = len(played)
        p.before(out, ["--init", str(tmp_path / f"{name}.pt"), "--pool-ckpts", "mickbot"], 1)
        said = [x for x in (out / "preflight.txt").read_text().splitlines() if "training = real match" in x]
        assert "not played again" in said[-1] or len(played) > before
        return played[before:]
    assert look(0) == ["n00"] and look(1) == ["n10"]  # a failure is no pass for anybody
    good[0] = True
    assert look(1) == ["n10"] and look(0) == [] and look(2) == []
    assert look(3, keep=True) == ["n31"] and look(4, keep=True) == [] and look(5, keep=True, lstm=16) == ["n52"]
    monkeypatch.setenv("ALLEN_FAST_TICK", "0")
    assert look(2) == ["n20"]


def _obs_dim() -> int:
    from allen_bot.env import AllenVecEnv
    return AllenVecEnv(num_envs=1, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True).obs_dim


def test_every_process_gets_opponents():
    for n, procs, sizes in ((81, 2, [21, 20, 20, 20]), (10, 4, [3, 3, 2, 2]), (1, 4, [1]), (3, 1, [3]), (200, 4, [20] * 10)):
        s = p.shares(list(range(n)), procs)
        assert [len(x) for x in s] == sizes and sorted(sum(s, [])) == list(range(n))


def test_who_is_sure_after_a_quarter_passes_in_full_too(tmp_path):
    """Speed 25: the rest of the time cannot change it. Who is not sure is measured in full."""
    import torch

    from allen_bot.policy import AllenPolicy
    n = dict(throws=5, slashes=3, dashes=0, recalling=0, alive=3600)
    assert p.sure("x.pt", n, 7 * 3600) and not p.sure("x.pt", n, 7 * 3600 + 1) and not p.sure("mickbot", n, 3600) and not p.sure("x.pt", {**n, "alive": 0}, 0)
    r = {**n, "throws": 60, "recalling": 1800}; assert p.sure("aimbot:recall", r, 5400) and not p.sure("aimbot:recall", r, 5401) and not p.sure("aimbot:recall", {**r, "throws": 7}, 5400)
    m = dict(spec="x.pt", throws=20.0, slashes=5.0, dashes=0.0, recalling=0.0); assert p.times_over("x.pt", m) == 25 and abs(p.times_over("x.pt", {**m, "minutes": 1.0}) - 20) < 1e-9
    nets = []
    for i in range(3):
        torch.manual_seed(i); nets.append(str(tmp_path / f"n{i}.pt")); torch.save(AllenPolicy(obs_dim=_obs_dim()).state_dict(), nets[-1])
    foes = ["juker", "aimbot:1.0", "mickbot", *nets[1:]]
    full, part = p.measure_opponents((foes, nets[0], 120, 4)), p.measure_opponents((foes, nets[0], 120, 4, 40))
    assert all("sure" not in m for m in full) and any(m["sure"] for m in part)
    assert all(not p.judge_opponent(f["spec"], f) for f, m in zip(full, part) if m["sure"]) and all(m["minutes"] * 3600 <= 40 * 2 * 4 for m in part)
    asked = []

    class Pool:
        def imap(self, f, todo, chunksize):
            for specs, net, steps, N, part in todo:
                asked.append((sorted(specs), part)); yield [dict(spec=s, throws=1, slashes=1, **({"sure": s != "c"} if part < steps else {})) for s in specs]
    out = p.measure_all(Pool(), list("abcd"), "net", 2)
    assert asked == [(["a", "c"], 112), (["b", "d"], 112), (["c"], 450)] and sorted(m["spec"] for m in out) == list("abcd") and "sure" not in [m for m in out if m["spec"] == "c"][0]


def test_opponents_side_by_side_are_counted_apart(tmp_path):
    """Speed 19: each has matches of its own to the end, whatever the others do, and the numbers are its own."""
    import numpy as np
    import torch

    from allen_bot.policy import AllenPolicy
    from allen_bot.preflight import _duel, _play, measure_opponents
    torch.manual_seed(1)
    net = str(tmp_path / "net.pt")
    torch.save(AllenPolicy(obs_dim=_obs_dim()).state_dict(), net)
    foes = ["juker", "aimbot:1.0", "past:" + net]
    j, a, n = measure_opponents((foes, net, 240, 6))
    assert [x["spec"] for x in (j, a, n)] == foes and j["throws"] == 0 and a["throws"] > 3
    env, p = _duel(net, foes, 12, each=4)
    W = _play(env, p, 300, against=(foe := []))
    assert len(W) == len(foe) > 0 and set(foe) <= {0, 1, 2}
    now = np.where(env.is_snap[:, 1], env.snap_idx[:, 1], env.script_idx[:, 1])
    assert now.tolist() == [0] * 4 + [1] * 4 + [2] * 4
