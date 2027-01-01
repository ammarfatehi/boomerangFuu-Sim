"""The fast exam (quickexam.py) against the tournament harness: the same rounds, whoever plays, and the pieces it does in its own way."""
import json
import os
import sys

import numpy as np
import pytest
import torch

from allen_bot import fastfeat, fastnet
from allen_bot import features as F
from allen_bot import quickexam as Q
from allen_bot import submission_v2 as S
from allen_bot.policy import AllenPolicy
from allen_bot.recall import REC_W
from allen_bot.testshare import once

pytestmark = pytest.mark.skipif(not fastnet.available() or not fastfeat.available(), reason="simulator without the Rust inputs or net")
FULL = F.TOTAL_FEAT_DIM_PATH + REC_W
RECIPE = dict(menu=True, rel=True, true=True, lock=True, two_step=True, keep=True, lstm=128)


def test_an_exam_on_some_maps_plays_the_same_rounds():
    """Row 218: the main 3 maps are a part of the old exam, so that old scores can be set beside new ones"""
    assert Q.numbers_on("", 48) == list(range(48))
    k = Q.numbers_on("rooms,maze,enclosed", 24)
    assert len(k) == 24 and k[:8] == [0, 1, 2, 3, 4, 5, 12, 13] and {Q.MAPS[(x // 2) % 6] for x in k} == {"rooms", "maze", "enclosed"}
    assert all(sum((x // 2) % 6 == m and x % 2 == s for x in k) == 4 for m in range(3) for s in (0, 1))
    with pytest.raises(SystemExit, match="volcano"):
        Q.numbers_on("rooms,volcano", 12)


def test_the_old_exam_on_some_maps_too(monkeypatch, tmp_path):
    """Row 218: field_eval --maps plays those rounds of the six-map exam, with their own seeds; without it nothing changed"""
    from allen_bot import field_eval as F
    asked = []

    class Pool:
        __enter__ = lambda s: s
        __exit__ = lambda s, *a: None

        def map(s, f, jobs, chunksize):
            asked.extend(jobs)
            return [(float(k % 3 == 0), 0.0, 9, F.EVENT_DUEL_MAPS[(k // 2) % 6], k % 2, False) for _, _, k, _, _ in jobs]
    monkeypatch.setattr(F, "get_context", lambda how: type("C", (), dict(Pool=lambda s, n: Pool()))())

    def run(*more):
        asked.clear(); monkeypatch.setattr("sys.argv", ["field_eval", "mick", "--field", str(tmp_path / "none"), "--opps", "juker", "--seed", "5", "--out", str(tmp_path / "o.json"), *more])
        assert F.main() == 0
        return list(asked), json.loads((tmp_path / "o.json").read_text())["modes"]["scripted"]["rows"]["Juker (ours)"]
    six, a = run("--rounds", "48"); three, b = run("--rounds", "24", "--maps", "rooms,maze,enclosed")
    assert [x[2] for x in six] == list(range(48)) and all(x[3] == 5 + 7 * x[2] for x in six + three) and set(three) < set(six) and list(a["maps"]) == F.EVENT_DUEL_MAPS
    assert len(three) == 24 and b["maps"] == {m: a["maps"][m] for m in ("rooms", "maze", "enclosed")}


def save(folder, name: str, seed: int, **kw) -> str:
    """A net that has learned nothing, but with a memory that counts and clear wishes, so that its rounds are not all alike."""
    torch.manual_seed(seed)
    p = AllenPolicy(obs_dim=FULL, **{**RECIPE, **kw}).eval() if name != "old" else AllenPolicy(obs_dim=F.TOTAL_FEAT_DIM_PATH).eval()  # as they were before the menu and the memory
    with torch.no_grad():
        if p.lstm:
            torch.nn.init.normal_(p.actor_enc.core.out.weight, std=0.1)
        for r in p.actor_enc.res or []:
            torch.nn.init.normal_(r.b.weight, std=0.05)
        if p.arch["seat"]:  # D237: it plays differently as the first and as the second
            p.actor_enc.self_enc[0].weight[:, F.SEAT_AT].normal_(std=1.0)
        for h in p.actor_heads:
            h.weight.normal_(std=0.3)
    path = str(folder / f"{name}.pt")
    torch.save(p.state_dict(), path)
    return path


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    d = tmp_path_factory.mktemp("nets")
    out = {}
    for name, seed, kw in (("a", 1, dict(clock=True)), ("b", 2, dict(aim=True, no_slash=True, res=2, seat=True)), ("alone", 3, dict(lstm=0, attn=1)), ("old", 4, {}), ("stun", 5, dict(clock=True, seat=True, fight=True))):
        out[name] = str(d / f"{name}.npz")
        S.export(save(d, name, seed, **kw), out[name])
    return out


def by_harness(who: dict, jobs: list) -> dict:
    from allen_bot import field_eval
    from tournament.backends import SimBackend
    be, bots, out = SimBackend(record_replays=False), {}, {}
    for a, b, k, seed in jobs:
        pair = []
        for side, (x, s) in enumerate(((a, seed), (b, seed + 101))):
            if (side, x) not in bots:
                bots[side, x] = field_eval._make(who[x][1], s, bool(who[x][2:] and who[x][2]))
            pair.append(bots[side, x])
            pair[-1].seed = s
        r = be.play_round(pair if k % 2 == 0 else pair[::-1], Q.MAPS[(k // 2) % 6], seed)
        out[a, b, k, seed] = (r.winner_seat, r.ticks)
    return out


def quick(who: dict, jobs: list, slots: int, exact: bool = False) -> dict:
    it = iter(jobs)
    return {j: (w, t) for j, w, _, t in Q.Table(who, slots, exact).play(lambda: next(it, None))}


def same_rounds(tag: str, who: dict, jobs: list, part: int, parts: int, slots: int) -> list:
    """Each of the parts plays its share of the jobs in the harness; the quick exam plays them all in one go, for all parts together (testshare.py), with the small steps of a real match and in big ones"""
    old = by_harness(who, jobs[part * len(jobs) // parts:(part + 1) * len(jobs) // parts]); assert old
    for exact in (False, True)[:: 1 if part % 2 else -1]:  # the parts do not wait for the same one
        new = once(f"{tag}-{exact}", lambda: quick(who, jobs, slots, exact)); assert len(new) == len(jobs)
        assert {j: new[j] for j in old} == old, (exact, part)
    return list(new.values())


@pytest.fixture(scope="module")
def harness(nets):
    who = {"a": ("net", nets["a"], False), "b": ("net", nets["b"], False), "a@g": ("net", nets["a"], True), "old": ("net", nets["old"], False), "old@g": ("net", nets["old"], True), "stun": ("net", nets["stun"], False), "mick": ("bot", "mick"), "juker": ("bot", "juker")}
    pairs = [("a", "b"), ("a", "mick"), ("b", "juker"), ("a@g", "mick"), ("a", "a"), ("old", "b"), ("old@g", "mick"), ("stun", "a")]
    jobs = [(a, b, k, 4000 + 7 * k + 100 * p) for p, (a, b) in enumerate(pairs) for k in range(p, 12, 3)]  # 4 rounds a pair, over the pairs all maps from both seats
    return who, jobs


@pytest.mark.parametrize("part", range(4))
def test_the_rounds_are_those_of_the_harness(harness, part):
    new = same_rounds("harness", *harness, part, 4, 7)
    assert len({t for _, t in new}) > 12 and {w for w, _ in new} >= {0, 1}  # rounds of all kinds


@pytest.fixture(scope="module")
def routed(nets, tmp_path_factory):
    """Bots that choose where to walk, with an auto router and a prediction net of their own; one is also told where a dash ends, and its router remembers"""
    from allen_bot.test_fastbot import with_places
    d, who = tmp_path_factory.mktemp("routed"), {"a": ("net", nets["a"], False), "mick": ("bot", "mick")}
    for seed, name in enumerate(("router", "router_all")):
        S.export(with_places(d, name, 11 + seed), str(d / f"{name}.npz"))
        who[name], who[name + "@g"] = ("net", str(d / f"{name}.npz"), False), ("net", str(d / f"{name}.npz"), True)
    jobs = [(x, y, k, 7000 + 11 * k + 100 * i) for i, (x, y) in enumerate((("router", "mick"), ("router_all", "a"), ("router_all@g", "router"))) for k in range(i, 12, 3)]
    return who, jobs


@pytest.mark.parametrize("part", range(3))
def test_router_bots_play_the_rounds_of_the_harness(routed, part, capsys):
    """Speed 15: they played one row at a time, 400 rounds of a check and all of an exam"""
    who, jobs = routed; new = same_rounds("routed", who, jobs, part, 3, 5); assert len({t for _, t in new}) > 8
    assert not any(Q.Table(who, 5, e).alone(j) for j in jobs for e in (False, True)) and "one row at a time" not in capsys.readouterr().out


def test_a_net_with_a_part_that_is_not_ported_plays_alone(nets, capsys):
    who = {"a": ("net", nets["a"], False), "alone": ("net", nets["alone"], False)}
    jobs = [("alone", "a", k, 900 + k) for k in range(2)]
    assert quick(who, jobs, 3) == by_harness(who, jobs)
    assert "one row at a time" in capsys.readouterr().out


@pytest.mark.skipif(not Q.available(), reason="no fork here")
def test_the_old_commands_say_the_same(nets, tmp_path):
    """mickcheese by the fast way and by its old one; only the order inside the lists of deaths is left to chance."""
    import subprocess
    out = []
    for old in "10":
        env = {**os.environ, "ALLEN_OLD_EXAM": old, "FLD": str(tmp_path), "SEED0": "9700000", "PYTHONPATH": os.getcwd()}
        r = subprocess.run([sys.executable, "-m", "allen_bot.mickcheese", "3", "12", "Mick,Juker", nets["a"]], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        out.append(sorted("".join(c if c.isalnum() or c in "._" else " " for c in r.stdout).split()))
    assert out[0] == out[1] and len(out[0]) > 20


@pytest.mark.skipif(not Q.available(), reason="no fork here")
def test_mick_and_juker_compiled_play_the_same_rounds(nets, monkeypatch):
    who = {"a": ("net", nets["a"], False), "b": ("net", nets["b"], False), "mick": ("bot", "mick"), "juker": ("bot", "juker")}
    jobs = [(x, y, k, 300 + 7 * k) for x, y in (("a", "mick"), ("juker", "b"), ("mick", "juker")) for k in range(12)]
    T = Q.Table(who, 7)
    assert T.compiled == {"mick", "juker"} and not any(T.alone(j) for j in jobs)
    it = iter(jobs)
    fast = {r[0]: r[1:] for r in T.play(lambda: next(it, None))}
    assert not T.shelf  # no Python bot was made
    monkeypatch.setenv("ALLEN_RUST_BOTS", "0")
    T, it = Q.Table(who, 7), iter(jobs)
    assert not T.compiled and T.alone(jobs[0])
    assert {r[0]: r[1:] for r in T.play(lambda: next(it, None))} == fast and len({r[2] for r in fast.values()}) > 20


def test_any_number_of_processes_and_places(nets):
    who = {"a": ("net", nets["a"], False), "mick": ("bot", "mick")}
    jobs = [("a", "mick", k, 50 + 3 * k) for k in range(24)]
    one = Q.exam(who, jobs, 1, 2)
    assert [r[0] for r in one] == jobs
    assert Q.exam(who, jobs, 1, 16) == one and Q.exam(who, jobs, 3, 5) == one


def test_nets_of_a_team_say_what_each_says_alone(nets, tmp_path):
    """Speed 35: what goes before and after the sums is done once for all nets that are made alike."""
    from allen_bot.test_fastnet import rows
    S.export(save(tmp_path, "c", 7, clock=True), str(tmp_path / "c.npz"))
    a, c, b = (Q.Net(x, False) for x in (nets["a"], str(tmp_path / "c.npz"), nets["b"]))
    assert a.team == c.team != b.team  # b's menu has other rules
    f, s = rows(17, FULL, 3).numpy(), np.random.default_rng(1).normal(size=(2, 17, 128)).astype(np.float32)
    z, (p, q), to = Q.together([a, c], [5, 17], f, [s[:, :5], s[:, 5:]])
    (x, u, _), (y, v, _) = a.logits(f[:5], s[:, :5]), c.logits(f[5:], s[:, 5:])
    assert to is None and np.array_equal(z, np.concatenate([x, y])) and np.array_equal(p, u) and np.array_equal(q, v) and not np.array_equal(x, c.logits(f[:5], s[:, :5])[0])


def test_a_round_starts_the_same_from_memory():
    """Speed 35: the start positions of a round are worked out once."""
    W = Q.World()
    for a in range(len(Q.MAPS)):
        for shields in ([], [1]):
            (e, x), (g, y) = W.start(a, 11, shields), W.start(a, 11, shields)
            (h, z) = Q.World().start(a, 11, shields) if a < 2 else (g, y)
            assert e is not g and np.array_equal(x, y) and np.array_equal(x, z) and e._sim.get_snapshot() == g._sim.get_snapshot() == h._sim.get_snapshot()
    assert len(W.spots) == len(Q.MAPS) and not np.array_equal(x, W.start(a, 12)[1])


def test_old_nets_play_in_company_too(nets, capsys):
    T = Q.Table({"a": ("net", nets["a"], False), "old": ("net", nets["old"], False)}, 4)
    assert not T.alone(("a", "old", 0, 1)) and T._net("old").old and not T._net("a").old and "one row" not in capsys.readouterr().out


def test_the_parts_of_an_exam(nets, monkeypatch):
    """Every round once, a part is one pairing, no process is left without work, and what plays alone comes first."""
    monkeypatch.setenv("ALLEN_RUST_BOTS", "0")  # Mick stands for any submitted bot here
    T = Q.Table({"a": ("net", nets["a"], False), "b": ("net", nets["b"], False), "old": ("net", nets["old"], False), "mick": ("bot", "mick")}, 64)
    jobs = [("a", v, k, 7 * k) for k in range(96) for v in ("b", "mick", "old")]
    for procs, most in ((1, 64), (4, 18), (12, 6)):
        P = Q.parts(T, jobs, procs)
        assert sorted(j for p in P for j in p) == sorted(jobs) and all(len({j[1] for j in p}) == 1 and len(p) <= most for p in P) and len(P) >= 4 * procs * (procs > 1)
        assert [p[0][1] for p in P] == sorted((p[0][1] for p in P), key=["mick", "b", "old"].index)
    two = [(x, v, k, 7 * k) for x in ("a", "b") for k in range(12) for v in ("old", "a", "b") if v != x]  # one opponent after the other, whoever is under test
    assert [j[1] for p in Q.parts(T, two, 1) for j in p] == ["old"] * 24 + ["b"] * 12 + ["a"] * 12


def test_few_objects_of_bots_that_play_alone(nets, monkeypatch):
    """However many places there are, and the rounds are the same."""
    monkeypatch.setenv("ALLEN_RUST_BOTS", "0")
    who = {"a": ("net", nets["a"], False), "mick": ("bot", "mick")}
    jobs = [("a", v, k, 60 + 3 * k) for k in range(5) for v in ("mick", "a")]
    want = quick(who, jobs, 3)
    monkeypatch.setattr(Q, "LONE", 2)
    T, it = Q.Table(who, 16), iter(jobs)
    assert {j: (w, t) for j, w, _, t in T.play(lambda: next(it, None))} == want and len(T.shelf["mick"]) <= 2


def test_the_look_of_a_map_is_the_snapshots():
    from bfu_sim._sim_core import ACTION_DIM, NUM_PLAYERS, exam_look, exam_step
    from training.map_info import MAP_INFO_SCHEMA_VERSION, map_state_from_sim_snapshot
    W = Q.World()
    G, rng, seen = W.maps(), np.random.default_rng(0), 0
    for a in range(6):
        for seed in range(3):
            e, _ = W.start(a, 10 * a + seed)
            for t in range(1200 if seed else 3300):  # one of them into sudden death, where the zone closes
                mw, sw, pb = G.mw_home[[a]].copy(), np.zeros((1, G.n_sw), np.float32), np.zeros((1, G.n_pr), np.float32)
                if t % 25 == 0:
                    new = exam_look([e._sim], [0], [True], [float(W.info[a]["zone"]["initial_radius"])], MAP_INFO_SCHEMA_VERSION, mw, sw, pb)[0]
                    if new is not None:
                        old = map_state_from_sim_snapshot(e._sim.get_snapshot(), W.info[a])
                        assert json.dumps(new) == json.dumps(old)  # the order of the keys too
                        seen += 1
                act = np.zeros((1, NUM_PLAYERS, ACTION_DIM), np.float32)
                act[0, :2] = rng.uniform(-1, 1, (2, ACTION_DIM))
                _, alive, cut, _ = exam_step([e._sim], [0], act)
                if cut[0] or not alive[0].any():
                    break
    assert seen > 200


def test_weights_are_read_without_torch(tmp_path):
    for name, kw in (("x", {}), ("y", dict(lstm=0, scale=True)), ("z", dict(res=1))):
        pt = save(tmp_path, name, 5, **kw)
        for k, v in torch.load(pt, map_location="cpu").items():
            assert np.array_equal(Q.read_pt(pt)[k], v.numpy()), k
        S.export(pt, str(tmp_path / "old.npz"))
        (tmp_path / name).mkdir()
        old, new = np.load(tmp_path / "old.npz"), np.load(Q.as_npz(pt, str(tmp_path / name)))
        assert set(old.files) == set(new.files)
        for k in old.files:
            assert old[k].dtype == new[k].dtype and np.allclose(old[k], new[k], rtol=1e-6, atol=0), k


def test_players_and_table(nets, tmp_path):
    who, mine, vs = Q.players([nets["a"], nets["a"] + "@g"], ["mick", nets["b"]], str(tmp_path), str(tmp_path))
    assert mine == ["a", "a@g"] and vs == ["mick", "b"] and who["a@g"][2] is True and who["mick"] == ("bot", "mick")
    rows = [(("a", "mick", k, k), (k % 2, None, 1 - k % 2)[k % 3], [None, None], 60 * (k + 1)) for k in range(12)]
    text, num = Q.table(rows, ["a"], ["mick"])
    got = num["a vs mick"]
    assert got["rounds"] == 12 and got["win"] == round(4 / 12, 4) and got["draw"] == round(4 / 12, 4) and got["seconds"] == 6.5 and "33%" in text
    with pytest.raises(SystemExit):
        Q.players(["nowhere.pt"], ["mick"], str(tmp_path), str(tmp_path))


def test_a_pt_is_read_as_it_is_exported(tmp_path):
    """Also a net whose inputs are scaled (--norm-inputs): the scales are folded into the weights the same way."""
    pt, npz = save(tmp_path, "scaled", 4, scale=True), str(tmp_path / "scaled.npz"); sd = torch.load(pt); r = np.random.default_rng(0)
    for k in sd:
        if k.endswith(".in_mu"): sd[k] = torch.from_numpy(r.normal(size=sd[k].shape).astype(np.float32))
        if k.endswith(".in_sd"): sd[k] = torch.from_numpy(r.uniform(.1, 3, sd[k].shape).astype(np.float32))
    assert any(k.endswith(".in_mu") for k in sd); torch.save(sd, pt); S.export(pt, npz); (tmp_path / "q").mkdir(); a, b = np.load(npz), np.load(Q.as_npz(pt, str(tmp_path / "q")))
    assert set(a.files) == set(b.files)
    for k in a.files: np.testing.assert_allclose(a[k], b[k], rtol=1e-4, atol=1e-5, err_msg=k)


def test_a_net_with_the_old_button_plays_alone(tmp_path):
    pt = save(tmp_path, "button", 5, lstm=0, menu=False, two_step=False, lock=False, keep=False, rel=False, toggle=True); S.export(pt, str(tmp_path / "button.npz"))
    with pytest.raises(NotImplementedError): Q.Net(str(tmp_path / "button.npz"), False)


def test_held_moves_end_with_the_round(tmp_path):
    """A net that keeps its moves (--move-hold): in a seat that is used again it does not go on with the last one's move."""
    pt = save(tmp_path, "held", 6); sd = torch.load(pt); sd["actor_enc.move_hold"] = torch.tensor(5.); sd["actor_enc.walk_hold"] = torch.tensor(1.); torch.save(sd, pt); npz = str(tmp_path / "held.npz"); S.export(pt, npz)
    assert S.AllenBotV2(npz).move_hold == 5; who = {"held": ("net", npz, False), "juker": ("bot", "juker")}; jobs = [("held", "juker", k, 700 + 3 * k) for k in range(10)]; assert quick(who, jobs, 1) == by_harness(who, jobs)


def test_a_bot_that_reads_other_inputs_is_refused(tmp_path, monkeypatch):
    """The quick exam shows every bot version 2 of the inputs; the harness shows each bot the one it asks for."""
    from allen_bot import field_eval
    pt = save(tmp_path, "one", 7); npz = str(tmp_path / "one.npz"); S.export(pt, npz)
    class Old:
        obs_version = 1
        def act(self, o): return np.zeros(5, np.float32)
    real = field_eval._make; monkeypatch.setattr(field_eval, "_make", lambda spec, *a: Old() if spec == "old" else real(spec, *a))
    with pytest.raises(SystemExit, match="another version"): Q.Table({"net": ("net", npz, False), "old": ("bot", "old")}, 1)._bot("old", 1)


def test_a_bot_that_dashes_right(tmp_path):
    """D275: NAME+right is the same bot behind dashright.py, next to the plain one, and plays the rounds the tournament harness plays with it."""
    from allen_bot import field_eval
    from allen_bot.dashright import DashRight
    from tournament.backends import SimBackend
    who, mine, vs = Q.players(["mick"], ["juker+right", "juker"], "none", str(tmp_path))
    assert vs == ["juker+right", "juker"] and who["juker+right"] == who["juker"] and "juker" in who
    assert "juker" not in Q.players(["mick"], ["juker+right"], "none", str(tmp_path))[0]

    class First:
        def __init__(self, b): self.b, self.d = b, DashRight(1)
        def __getattr__(self, k): return getattr(self.__dict__["b"], k)
        def reset(self, *a, **k): self.d.reset(0); return self.b.reset(*a, **k)
        def act(self, *x, **k):
            a = np.array(self.b.act(*x, **k), np.float32)[None]
            self.d.apply(a, np.ones(1, bool)); return a[0]
    jobs = [("mick", v, k, 9700000 + 7 * k) for k in range(12) for v in vs]
    fast = {(j[1], j[2]): (w, t) for j, w, _, t in Q.exam(who, jobs, 2)}
    be, right = SimBackend(record_replays=False), 0
    for _, v, k, seed in jobs:
        a, b = field_eval._make("mick", seed, False), field_eval._make("juker", seed + 101, False)
        b = First(b) if v.endswith("+right") else b
        r = be.play_round([a, b] if k % 2 == 0 else [b, a], Q.MAPS[(k // 2) % 6], seed)
        right += (r.winner_seat, r.ticks) == fast[v, k]
    assert right == len(jobs)
