"""bfu move: a plan goes to the other machine with all it has, and if that breaks it goes on where it was. Two home folders play the two machines."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bfu
import bfu_move as M
import bfu_speedup

unix = pytest.mark.skipif(os.name == "nt", reason="bash and tar of the training machines")


def plan(**env):
    return dict(name="x", where="pc", steps=20, runs={f"A_{i}": dict(arm="A", seed=i, pool={"mickbot": 2, "~/.bfu/league/L.pt": 1}, env=dict(ENVS=384, **env), args=[]) for i in (1, 2, 3)})


@pytest.fixture
def two(tmp_path, monkeypatch):
    """PC: A_1 is done, A_2 trains and has saved, A_3 waits"""
    home = {m: tmp_path / m for m in bfu.MACHINES}
    for h in home.values():
        (h / ".bfu_runs").mkdir(parents=True), (h / ".bfu/league").mkdir(parents=True), (h / "src").mkdir()
    d = home["pc"] / "src/bfu-x"
    for f, b in {"runs/xs/A_1/final.pt": b"one", "runs/xs/A_1/resume.pt": b"r1", "runs/xs/A_2/resume.pt": os.urandom(300_000), "runs/xs/A_2/metrics.jsonl": b"{}", "runs/xs/A_2/preflight_net.pt": b"no", "out/pick.json": b"{}",
                 "n/S_1.pt": b"start", "allen_bot/COMMIT": b"abc1234+37", "plan.json": json.dumps(plan()).encode()}.items():
        (d / f).parent.mkdir(parents=True, exist_ok=True), (d / f).write_bytes(b)
    (home["pc"] / ".bfu/league/L.pt").write_bytes(b"league")
    (home["pc"] / ".bfu_runs/x.json").write_text(json.dumps(dict(name="x", state="runs", say="3 runs", runs={"A_2": {}})))
    did = []

    def on(m, script, data=None, t=60):
        return subprocess.run(["bash", "-s"] if data is None else ["bash", "-c", script], input=script.encode() if data is None else data, capture_output=True, env={**os.environ, "HOME": str(home[m])}, timeout=t)

    def there(m, what, *a, t=60):
        f = home[m] / ".bfu_runs/x.json"
        p = json.loads(f.read_text()) if f.exists() else None
        if what == "stop":
            did.append(f"stop {m}")
            if p:
                f.write_text(json.dumps({**p, "state": "failed", "say": "stopped by hand"}))
            return "stopped x"
        p = [] if p is None else [{**p, "alive": p["state"] == "runs", "look": []}]
        return dict(plans=p, runs=[dict(name="A_2", folder="bfu-x", state="trains")] if p and p[0]["alive"] and m == "pc" else [], empty=False, battery=None, look=[])

    def runner(m, folder, B):
        did.append(f"run {m}")
        if m not in broken:
            (home[m] / ".bfu_runs/x.json").write_text(json.dumps(dict(name="x", state="runs", say="goes on", runs={})))
    broken = set()
    for k, v in dict(on=on, there=there, ask_all=lambda *a: {m: there(m, *a) for m in bfu.MACHINES}, until_trains=lambda p, m, t, say: did.append(f"trains {m}") or 0, _league=lambda: types.SimpleNamespace(sync=lambda *a: None)).items():
        monkeypatch.setattr(bfu, k, v)
    monkeypatch.setattr(M, "argv", lambda m, cmd: ["env", f"HOME={home[m]}", "bash", "-c", cmd])
    monkeypatch.setattr(M, "runner", runner)
    monkeypatch.setattr(M, "code_to", lambda to, name, code, B: (home[to] / f"src/bfu-{name}/allen_bot").mkdir(parents=True))

    def sleep(s):  # the training that is asked to save does so
        if (ask := d / "runs/xs/A_2/save_now").exists():
            did.append("asked"), ask.unlink(), (d / "runs/xs/A_2/resume.pt").write_bytes(b"saved later")
    monkeypatch.setattr(M.time, "sleep", sleep)
    monkeypatch.setattr(bfu_speedup, "speedups", lambda root: {37: "c37", 38: "c38"})
    monkeypatch.setattr(bfu_speedup, "with_speedups", lambda root, base, cs: f"{base}:{cs}")
    monkeypatch.setattr(bfu_speedup, "bring", lambda m, r, B, say: did.append(f"speedups {m} {[p['name'] for p in r['plans']]}") or [])
    return types.SimpleNamespace(home=home, did=did, broken=broken, go=lambda **k: M.move(types.SimpleNamespace(**{**dict(plan="x", to=None, check=False, minutes=1), **k}), bfu))


@unix
def test_a_plan_goes_to_the_other_machine_with_all_it_has(two):
    old, new = (two.home[m] / "src/bfu-x" for m in bfu.MACHINES)
    assert two.go(check=True) == 0 and two.did == [] and not new.exists()
    assert two.go() == 0 and two.did == ["speedups laptop ['x']", "asked", "stop pc", "run laptop", "trains laptop"]
    for f in ("runs/xs/A_1/final.pt", "runs/xs/A_2/resume.pt", "runs/xs/A_2/metrics.jsonl", "out/pick.json", "n/S_1.pt"):
        assert (new / f).read_bytes() == (old / f).read_bytes(), f
    assert (new / "runs/xs/A_2/resume.pt").read_bytes() == b"saved later" and not (new / "runs/xs/A_2/preflight_net.pt").exists()
    assert (two.home["laptop"] / ".bfu/league/L.pt").read_bytes() == b"league" and (new / "allen_bot/COMMIT").read_bytes() == b"abc1234+37"
    p = json.loads((new / "plan.json").read_text())
    assert p["where"] == "laptop" and [r["env"].get("RESUME") for r in p["runs"].values()] == [None, 1, None]  # done, goes on, begins
    assert "went to the laptop by hand (bfu move)" in (two.home["pc"] / ".bfu_runs/x.json").read_text() and bfu.find_plan("x")[0] == "laptop"
    with pytest.raises(bfu.Bad, match="it is on the laptop already"):
        two.go(to="laptop")
    two.did.clear(), (new / "runs/xs/A_2/resume.pt").write_bytes(b"further")
    assert two.go(to="pc") == 0 and two.did[1:] == ["stop laptop", "run pc", "trains pc"]  # and back: the old copy there is put aside, not mixed in
    assert (old / "runs/xs/A_2/resume.pt").read_bytes() == b"further" and len(list((two.home["pc"] / "src").glob("bfu-x.old*"))) == 1


@unix
def test_if_it_breaks_it_goes_on_where_it_was(two):
    two.broken.add("laptop")
    with pytest.raises(bfu.Bad, match="it goes on where it was, on the pc"):
        two.go()
    assert two.did[-3:] == ["run laptop", "stop laptop", "run pc"] and bfu.find_plan("x")[0] == "pc"
    assert json.loads((two.home["pc"] / "src/bfu-x/plan.json").read_text())["runs"]["A_2"]["env"]["RESUME"] == 1  # not from nothing
    two.broken.clear(), two.did.clear()
    assert two.go() == 0 and two.did[-1] == "trains laptop"  # the half copy of the first try is not in the way


@unix
def test_folders_of_others_are_left_alone(two):
    (two.home["laptop"] / "src/bfu-x/runs").mkdir(parents=True)
    with pytest.raises(bfu.Bad, match="exists on the laptop already"):
        two.go()
    assert two.did == []


def test_what_does_not_move():
    p = dict(state="runs", say="", alive=True)
    assert M.why_not(p, plan(), "pc", "laptop") == "" and "already" in M.why_not(p, plan(), "pc", "pc") and "done" in M.why_not({**p, "state": "done"}, plan(), "pc", "laptop")
    assert "in some minutes" in M.why_not({**p, "state": "scores"}, plan(), "pc", "laptop") and M.why_not({**p, "state": "failed", "alive": False}, plan(), "pc", "laptop") == ""
    big = plan()
    big["runs"]["A_2"]["env"]["ENVS"] = 1536
    assert "too many for the PC" in M.why_not(p, big, "laptop", "pc") and M.why_not(p, big, "pc", "laptop") == ""


def report(*plans, runs=(), **k):
    return dict(empty=False, plans=list(plans), runs=list(runs), **k)


def waiting(name, kind, *todo, trains=False, **k):
    """A plan as bfu_there.report gives it, with so many million steps left for each of its runs"""
    now = {f"{name}{i}": dict(size=20_000_000, step=20_000_000 - int(n * 1e6), state="trains" if trains else "waits") for i, n in enumerate(todo)}
    return {**dict(name=name, kind=kind, envs=384, alive=True, state="runs", steps=20_000_000, size=20_000_000, stop_at=None, keep_best_at=None, keep_best=None, now=now, runs={x: {} for x in now}), **k}


def test_how_long_the_rest_takes():
    r = M.RATE["pc"]["1x"]
    assert M.takes("pc", []) == 0 and M.takes("pc", [(6e6, "1x")]) == pytest.approx(6e6 / r[0]) and M.takes("pc", [(6e6, "1x")] * 2) == pytest.approx(6e6 / r[1])
    assert M.takes("pc", [(6e6, "1x")] * 3) == pytest.approx(6e6 / r[1] + 6e6 / r[0])
    for m in ("pc", "laptop"):  # two flagships at once, on the PC's card since Speed 40
        assert M.takes(m, [(6e6, "4x")] * 2) == pytest.approx(6e6 / M.RATE[m]["4x"][1]) and 2 * M.RATE[m]["4x"][1] > M.RATE[m]["4x"][0]


def test_what_a_plan_has_still_to_train():
    """The case of 2027-01-01: after the pick the rest of the chosen ones was counted twice"""
    p = waiting("SQ", "4x256", 17, 17, keep_best_at=3_000_000, keep_best=2)
    p["now"]["cut"], p["runs"]["cut"] = dict(size=3_000_000, step=3_000_000, state="cut"), dict(size=3_000_000)
    assert M.left(p) == [(17_000_000, "4x256")] * 2
    before = {**p, "now": {x: dict(size=3_000_000, step=0, state="waits") for x in "abc"}, "runs": {x: dict(size=3_000_000) for x in "abc"}}
    assert M.left(before) == [(3_000_000, "4x256")] * 3 + [(17_000_000, "4x256")] * 2
    assert M.left({**before, "now": None}) == M.left(before)  # as `bfu start` asks, before anything runs


def test_status_says_which_plan_goes_over():
    sh, sq = waiting("smallbatch2", "4x512", 11.1, 11.9, trains=True), waiting("smallbatch4", "4x256", 17, 17)
    full, free = report(sh, sq), report()
    assert "the laptop has room" in (x := M.hint(dict(pc=full, laptop=free), bfu)) and "bfu move smallbatch2 " in x  # not the one that waits: the PC is the faster one for it
    for r in ({**free, "empty": True}, {**free, "game": ["Allen"]}, "asleep", report(waiting("c", "1x", 20, 20, trains=True))):
        assert M.hint(dict(pc=full, laptop=r), bfu) == ""
    assert M.hint(dict(pc=report(sh), laptop=free), bfu) == ""  # both of it train: nothing waits
    assert M.hint(dict(pc=report({**sh, "state": "scores"}, {**sq, "state": "trial"}), laptop=free), bfu) == ""  # what cannot move now
    assert M.hint(dict(pc=report(waiting("a", "1x", 1, 1, trains=True), waiting("b", "1x", 1)), laptop=free), bfu) == ""  # minutes only
    big = waiting("b", "4x", 20, 20, envs=1536)
    assert M.hint(dict(pc=free, laptop=report(waiting("a", "4x", 20, 20, trains=True, envs=1536), big)), bfu) == ""  # too many games for the PC
    assert "bfu move" in M.hint(dict(pc=free, laptop=report(waiting("a", "4x", 20, 20, trains=True), {**big, "envs": 384})), bfu)
    old = dict(name="old", folder="bfu-dq", state="trains", step=1, total=20_000_000, halted=True)
    assert M.hint(dict(pc=full, laptop=report(runs=[old])), bfu)  # halted by hand: that place is free


def test_start_says_when_the_other_machine_is_sooner():
    new = dict(where="pc", steps=20_000_000, stop_at=None, keep_best_at=None, keep_best=None, kind="1x", envs=384, runs={"a": {}, "b": {}})
    full, free = report(waiting("x", "1x", 20, 20, trains=True)), report()
    assert "on the laptop" in M.sooner(new, dict(pc=full, laptop=free), bfu) and M.sooner(new, dict(pc=free, laptop=full), bfu) == M.sooner(new, dict(pc=free, laptop=free), bfu) == M.sooner(new, dict(pc=full, laptop="asleep"), bfu) == ""
    assert M.sooner({**new, "where": "laptop", "envs": 1536}, dict(pc=free, laptop=full), bfu) == ""


def test_the_kind_of_a_plan_comes_from_its_settings():
    import bfu_there
    k = lambda args=(), **env: bfu_there.size_of(dict(runs=dict(a=dict(env=env, args=list(args)))))
    big = ["--arch", "768", "64", "128", "2"]
    assert k() == dict(kind="1x", envs=384) and k(big) == dict(kind="4x", envs=384) and k(big, MB=512, ENVS=192) == dict(kind="4x512", envs=192) and k(big, MB="256", ENVS="96") == dict(kind="4x256", envs=96)
    assert bfu_there.size_of({}) == {} and k(MB=256)["kind"] == "1x"


def test_a_laptop_that_is_too_hot_counts_as_slow():
    hot, sh = dict(level=2, shut=True), waiting("smallbatch2", "4x", 12, 12, 12, trains=True)
    sq = waiting("smallbatch4", "4x", 15, 15, 15)
    assert M.takes("laptop", [(18e6, "4x")], hot) > 2 * M.takes("laptop", [(18e6, "4x")]) == 2 * M.takes("laptop", [(18e6, "4x")], None)
    cool, warm = (M.hint(dict(pc=report(sh, sq), laptop=report(hot=h)), bfu) for h in (None, hot))
    told = lambda x: int(x.split("trained in about ")[1].split()[0]) if x else 10 ** 9
    assert "the laptop has room" in cool and told(warm) > told(cool)
