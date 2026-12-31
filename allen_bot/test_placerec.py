"""D285: rated places recorded with many bots."""
import json
import os

import numpy as np
import pytest

from allen_bot import placerec as R
from allen_bot.goals import DISC, ENEMY, N_GOALS


def test_what_is_tried():
    g = np.random.default_rng(1); l = g.normal(size=(300, N_GOALS)); l[g.random(l.shape) < .4] = -1e8; l[:, 2] = np.maximum(l[:, 2], -5.)
    for k in (6, 0):
        M = R.pick(l, g, k); assert M.shape == (300, k or N_GOALS)
        for x, m in zip(l, M):
            t = m[m >= 0]; ok = np.nonzero(x > -1e6)[0]
            assert len(set(t)) == len(t) == min(k or N_GOALS, len(ok)) and set(t) <= set(ok) and x.argmax() in t and all(c in t for c in (ENEMY, DISC) if c in ok)
    seen = np.bincount(R.pick(np.zeros((4000, N_GOALS)), g, 6).ravel(), minlength=N_GOALS) / 4000
    assert (np.abs(np.delete(seen, [ENEMY, DISC]) - 4 / 11) < .04).all()  # the others as often as each other


def test_the_exams_bots_are_refused_and_every_net_meets_everybody(tmp_path):
    foes = [f"f{i}.pt" for i in range(20)]; plan = lambda o: (tmp_path / "plan.json").write_text(json.dumps({"learn": dict(nets=["a.pt", "b.pt"], opps=o, rounds=2), "test": dict(nets=["c.pt"], opps=o, rounds=1, tries=0)}))
    plan(foes); J = R.jobs(tmp_path, [])
    assert len(J) == 2 * 2 * 3 + 3 and len({j[0] for j in J}) == len(J) == len({j[3] for j in J}) and [j[4] for j in J[-3:]] == [0] * 3 and J[0][4] == R.TRY and R.jobs(tmp_path, []) == J
    for n in ("a", "b"): assert sorted(x for j in J if f"{n}_0_" in j[0] for x in j[2]) == sorted(foes)
    assert len(R.jobs(tmp_path, ["test"])) == 3
    plan(foes + ["bots/Chiraag.py"])
    with pytest.raises(SystemExit): R.jobs(tmp_path, [])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_recording(tmp_path):
    """The numbers of a moment belong together, a second time gives the same, and the router can learn from the file."""
    import torch
    from allen_bot import routerfit
    from allen_bot.features import TOTAL_FEAT_DIM_PATH
    from allen_bot.policy import AllenPolicy
    from allen_bot.recall import DASH_W, GOAL_W, REC_W
    from allen_bot.standard import taught
    os.environ.setdefault("ALLEN_ARENAS", "rooms,maze"); torch.manual_seed(2)
    from allen_bot.env import AllenVecEnv
    kw = dict(menu=True, rel=True, true=True, lstm=8, hidden=32, goals=True, router=True)
    e = AllenVecEnv(num_envs=2, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, menu=True, recall_feats=True, true_inputs=True, goals=True)
    p = AllenPolicy(obs_dim=e.obs_dim, critic_priv_dim=e.privileged_obs().shape[-1], **kw); torch.save(p.state_dict(), tmp_path / "old.pt")
    R.ready(tmp_path / "std", [str(tmp_path / "old.pt")]); net = str(tmp_path / "std/old.pt")
    n = [R.record(str(tmp_path / f"{i}.npz"), net, ["juker", "mickbot"], 5, k, pauses=2, each=4) for i, k in enumerate((6, 6, 0))]; a, b, c = (np.load(tmp_path / f"{i}.npz") for i in range(3))
    assert n[0] == len(a["m"]) > 0 and all(np.array_equal(a[k], b[k]) for k in ("o", "m", "q", "l", "foe", "arena")) and a["m"].shape[1] == 6 and c["m"].shape[1] == N_GOALS
    assert (np.take_along_axis(a["l"], np.maximum(a["m"], 0).astype(int), 1)[a["m"] >= 0] > -1e6).all() and set(a["foe"]) <= {0, 1} and np.isfinite(a["q"][a["m"] >= 0]).all()
    routerfit.fit(str(tmp_path / "r.pt"), net, [str(tmp_path / "0.npz")], [str(tmp_path / "2.npz")], "own", epochs=1); assert torch.load(tmp_path / "r.pt", weights_only=True)["kind"] == "own"
    # and into a finished net: the same weights but for the router, and it goes where the new one says
    R.swap(str(tmp_path / "s.pt"), net, str(tmp_path / "r.pt")); x, y = (torch.load(f, weights_only=True) for f in (net, tmp_path / "s.pt")); assert all(torch.equal(x[k], y[k]) for k in x if not k.startswith("actor_enc.router."))
    q, r = AllenPolicy.from_checkpoint(y, obs_dim=c["o"].shape[1], actor_only=True).eval(), routerfit.Own(net, True).eval(); r.load_state_dict(torch.load(tmp_path / "r.pt", weights_only=True)["router"]); o = torch.from_numpy(c["o"]).float()
    with torch.no_grad(): v, z = r.score(r.hid(o, None), o) * 200, q.actor_enc.router.step(o, None)[0]
    from allen_bot.router import block
    assert torch.allclose(block(v, o, torch), z, atol=1e-2)
    # rated on the recording: as the fit itself says, and a router against itself is 0
    (tmp_path / "t").mkdir(); (tmp_path / "2.npz").rename(tmp_path / "t/old_0_0.npz"); (tmp_path / "r2.pt").write_bytes((tmp_path / "r.pt").read_bytes()); got = R.rate(tmp_path / "t", [str(tmp_path / "r.pt"), str(tmp_path / "r2.pt")])
    _, _, Q, L = routerfit.load([tmp_path / "t/old_0_0.npz"]); assert abs(got["r"][0] - routerfit.judge("x", z, Q, L)) < 1e-4 and got["r against r2"] == (0, 0)


def test_the_fit_begins_with_what_another_net_knows(tmp_path, monkeypatch, capsys):
    import torch
    from allen_bot import routerfit as F
    from allen_bot.test_router import D, _net
    a, b = _net(), _net()
    with torch.no_grad(): [x.add_(.01 * torch.randn_like(x)) for x in b.actor_enc.parameters()]
    for k, p in (("a", a), ("b", b)): torch.save(p.state_dict(), tmp_path / f"{k}.pt")
    r = F.Own(str(tmp_path / "a.pt"), True); h = r.head.weight.clone(); F.begin(r, str(tmp_path / "b.pt")); eyes = b.actor_enc.state_dict()
    assert all(torch.equal(v, eyes[k]) for k, v in r.enc.state_dict().items()) and torch.equal(h, r.head.weight)
    s = b.state_dict(); s["actor_enc.trunk.0.weight"] = s["actor_enc.trunk.0.weight"][:, :-1]; torch.save(s, tmp_path / "c.pt")
    with pytest.raises(ValueError): F.begin(r, str(tmp_path / "c.pt"))
    # an eighth of the enemies stays out of the lessons; a router that was fitted goes on where it stopped (learning rate 0: it stays what it was)
    g = np.random.default_rng(0); n = 160; foe = np.arange(n) % 16
    for i in range(2): np.savez(tmp_path / f"N_{i}_0.npz", foes=np.array([f"/x/f{j}.pt" for j in range(16)]), net="n", o=g.random((n, D)).astype(np.float16), m=np.tile(np.arange(N_GOALS, dtype=np.int8), (n, 1)), q=g.random((n, N_GOALS)).astype(np.float32), l=np.zeros((n, N_GOALS), np.float32), foe=foe, arena=foe)
    x = [str(tmp_path / f"N_{i}_0.npz") for i in range(2)]; assert (F.enemies(x) == [f"f{j}" for j in np.tile(foe, 2)]).all()
    monkeypatch.setenv("START", str(tmp_path / "b.pt")); monkeypatch.setenv("LR", "1e-9"); F.fit(str(tmp_path / "r.pt"), str(tmp_path / "a.pt"), x[:1], x[1:], epochs=1); assert "%, 20 moments)" in capsys.readouterr().out
    one = torch.load(tmp_path / "r.pt", weights_only=True)["router"]; assert torch.allclose(one["enc.trunk.0.weight"], eyes["trunk.0.weight"], atol=1e-5)
    monkeypatch.setenv("START", str(tmp_path / "r.pt")); r = F.Own(str(tmp_path / "a.pt"), True); F.begin(r, str(tmp_path / "r.pt")); assert all(torch.equal(v, one[k]) for k, v in r.state_dict().items())


def test_the_summary_counts_the_plans_folders_only(tmp_path, capsys):
    """Other files lie in the same folder (2026-12-31: it stopped at one of them)."""
    (tmp_path / "plan.json").write_text(json.dumps({"learn": {}, "test": {}}))
    for d in ("learn", "other"): (tmp_path / d).mkdir()
    np.savez(tmp_path / "learn/NT_7_0_0.npz", m=np.zeros((5, 6))); np.savez(tmp_path / "learn/NT_7_0_1.npz.part.npz", m=np.zeros((5, 6))); np.savez(tmp_path / "other/NT_7_0_0.npz", Q=np.zeros(3))
    R.show(tmp_path); assert capsys.readouterr().out == "learn: 5 moments; NT_7 5\n"


def test_only_some_enemies(tmp_path):
    from allen_bot import routerfit
    foe = np.array([0, 1, 1, 2]); np.savez(tmp_path / "a.npz", foes=np.array(["/x/A.pt", "juker", "/x/B.pt"]), net="n", o=np.arange(8.).reshape(4, 2).astype(np.float16), m=np.zeros((4, 1), np.int8), q=np.arange(4.)[:, None], l=np.zeros((4, N_GOALS)), foe=foe, arena=foe)
    assert routerfit.load([tmp_path / "a.npz"], only=("juker", "B"))[2][:, 0].tolist() == [1, 2, 3] and len(routerfit.load([tmp_path / "a.npz"])[0]) == 4
