"""The actor net in Rust (fastnet.py) against torch: every kind of net that plays in training, rows as they come up in play, and the parts that must not matter."""
import sys

import numpy as np
import pytest
import torch

from allen_bot import fastnet
from allen_bot import features as F
from allen_bot.edges import EDGE_W
from allen_bot.goals import N_GOALS
from allen_bot.policy import AllenPolicy
from allen_bot.recall import DASH_W, GOAL_W, REC_W

pytestmark = pytest.mark.skipif(not fastnet.available(), reason="simulator without AllenNet")
FULL, OLD = F.TOTAL_FEAT_DIM_PATH + REC_W, F.TOTAL_FEAT_DIM_PATH
unit = lambda: getattr(__import__("bfu_sim._sim_core", fromlist=["AllenNet"]).AllenNet, "unit", bool)()  # Speed 45: our own programs on Apple's matrix unit
KINDS = {"recipe": (FULL, dict(menu=True, rel=True, true=True, lock=True, lstm=128)), "aim": (FULL, dict(menu=True, rel=True, true=True, lock=True, aim=True, lstm=128)),
         "res": (FULL, dict(menu=True, rel=True, true=True, lock=True, lstm=128, res=2)), "res_wide": (FULL, dict(menu=True, rel=True, true=True, lock=True, lstm=128, hidden=768, res=1)),
         "two_step": (FULL, dict(menu=True, rel=True, lock=True, two_step=True, keep=True, lstm=128)), "old": (OLD, {}), "wide": (OLD, dict(hidden=512, emb=128, self_w=256, depth=3)),
         "dash": (FULL + DASH_W, dict(menu=True, rel=True, true=True, lock=True, dash=True, lstm=128)), "seer": (FULL, dict(menu=True, rel=True, true=True, lock=True, seer=64, lstm=128)),
         "places": (FULL + GOAL_W, dict(menu=True, rel=True, true=True, lock=True, goals=True, lstm=128, res=1)),
         "router": (FULL + GOAL_W, dict(menu=True, rel=True, true=True, lock=True, goals=True, lstm=128, router=True, seer=64, edge=True)),  # as plan router3 trains them
         "router_all": (FULL + DASH_W + GOAL_W, dict(menu=True, rel=True, true=True, lock=True, goals=True, dash=True, lstm=128, router=True, router_lstm=32, seer=64, hidden=384, edge=True))}


@pytest.fixture(autouse=True)
def any_size(monkeypatch):
    monkeypatch.setattr(fastnet, "MOST", 1 << 30)


def net(kind: str, seed: int = 0):
    torch.manual_seed(seed)
    d, kw = KINDS[kind]
    p = AllenPolicy(obs_dim=d, **kw).eval()
    if p.lstm:
        torch.nn.init.normal_(p.actor_enc.core.out.weight, std=0.1)  # starts at zero otherwise, and the LSTM would not be tested
    for r in p.actor_enc.res or []:
        torch.nn.init.normal_(r.b.weight, std=0.05), torch.nn.init.normal_(r.norm.weight, 1.0, 0.2), torch.nn.init.normal_(r.norm.bias, std=0.2)
    e = p.actor_enc
    if hasattr(e, "seer"):
        with torch.no_grad():
            e.seer.sd.fill_(1.0)
            for k in ("w0", "w1", "w2"):
                getattr(e.seer, k).normal_(0, 0.1)
    if hasattr(e, "edge_input"):
        for t in (e.trunk[0], *([e.router.enc.trunk[0]] if p.router else [])):
            torch.nn.init.normal_(t.weight[:, -EDGE_W:], std=0.05)
    if p.router:
        torch.nn.init.normal_(e.router.head.weight, std=0.2)
        if e.router.lstm:
            torch.nn.init.normal_(e.router.core.out.weight, std=0.1)
    return p


def rows(n: int, d: int, seed: int = 0, filled: float = 0.2) -> torch.Tensor:
    g = np.random.default_rng(seed)
    x = (g.normal(size=(n, d)) * g.choice([0.05, 0.5, 2.0], size=(n, 1))).astype(np.float32)
    x[:, F.GRID_START:F.PATH_START] = g.random((n, F.PATH_START - F.GRID_START)) < filled
    for k in range(5):
        x[:, F.OPP_SLICE_START + k * F.OPP_FEAT_DIM + 4] = g.random(n) < (0.8, 0.5, 0.2, 0.0, 0.1)[k]  # nobody there, a gap, all of them
    for k in range(12):
        x[:, F.DISC_SLICE_START + k * F.DISC_FEAT_DIM + 6] = g.random(n) < 0.3
    if d > FULL + DASH_W:  # the places that there are: the first always
        x[:, -GOAL_W:][:, 0:4 * N_GOALS:4] = np.where(np.arange(N_GOALS) == 0, 1, g.random((n, N_GOALS)) < 0.6)
    return torch.from_numpy(x)


def both(p, x, s=None):
    with torch.no_grad():
        p.fast = None
        a = p.step(x, s) if p.lstm else (p.actor_logits(x), None)
        assert fastnet.attach(p).fast is not None
        b = p.step(x, s) if p.lstm else (p.actor_logits(x), None)
    return a, b


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [1, 5, 6, 7, 64])
def test_same_answers_as_torch(kind, n):
    p = net(kind, n)
    s = torch.randn(2, n, p.mem_w) if p.lstm else None
    for seed in range(3):
        x = rows(n, KINDS[kind][0], seed)
        (a, sa), (b, sb) = both(p, x, s)
        for u, v in zip(a, b):
            assert u.shape == v.shape and torch.equal(u < -1e6, v < -1e6)  # the same moves are open
            assert (u - v).abs()[u > -1e6].max() < 2e-5 * max(1.0, float(u[u > -1e6].abs().max()))
        if p.lstm:
            assert (sa - sb).abs().max() < (1e-5 if kind == "res_wide" else 5e-6)  # longer sums round more: 768 wide without blocks is at 4.8e-6 already
            s = sa  # and on from there


def test_who_looks_inside_or_loads_weights_gets_torch():
    """Speed 13: every measuring script starts with the net in Rust. Six of them read the last hidden layer through a hook"""
    p, x, s, seen = net("recipe", 1), rows(4, FULL, 1), torch.zeros(2, 4, 128), []
    fastnet.attach(p)
    with torch.no_grad():
        a = p.step(x, s)[0]
        h = p.actor_heads[0].register_forward_hook(lambda m, i, o: seen.append(i[0]))
        b = p.step(x, s)[0]
        assert len(seen) == 1 and p.fast is not None and (a[0] - b[0])[b[0] > -1e6].abs().max() < 1e-4
        h.remove()
        p.step(x, s)
        assert len(seen) == 1
        q = net("recipe", 2)
        p.load_state_dict(q.state_dict())
        assert p.fast is None and torch.equal(p.step(x, s)[0][0], q.step(x, s)[0][0])


@pytest.mark.parametrize("filled", [0.0, 0.003, 0.05, 0.6, 1.0])
def test_map_pictures_from_empty_to_full(filled):
    """Only what is not zero in a picture is multiplied."""
    p, x = net("recipe", 3), rows(9, FULL, 4, filled)
    x[:, F.GRID_START:F.PATH_START] *= torch.randn(9, F.PATH_START - F.GRID_START)
    x[0, F.GRID_START:F.PATH_START] = -0.0
    (a, _), (b, _) = both(p, x, torch.zeros(2, 9, 128))
    for u, v in zip(a, b):
        assert (u - v).abs()[u > -1e6].max() < 2e-5 * max(1.0, float(u[u > -1e6].abs().max()))


def test_memory_stays_together_over_a_long_round():
    p, x = net("recipe"), [rows(8, FULL, i) for i in range(300)]
    s = t = torch.zeros(2, 8, 128)
    with torch.no_grad():
        for o in x:
            p.fast = None
            _, s = p.step(o, s)
            fastnet.attach(p) if o is x[0] else setattr(p, "fast", f)
            f = p.fast
            _, t = p.step(o, t)
    assert (s - t).abs().max() < 1e-5


@pytest.mark.parametrize("kind", ["recipe", "wide"])
def test_a_row_does_not_depend_on_its_batch(kind, monkeypatch):
    monkeypatch.setattr(fastnet, "BLAS", 0)  # Apple's matrix unit adds up small layers in another order for another number of rows; exams use it only for the others
    p = fastnet.attach(net(kind))
    x, s = rows(13, KINDS[kind][0]), torch.randn(2, 13, 128) if KINDS[kind][1].get("lstm") else None
    all_, _ = p.fast.run(x, s)
    for i in range(13):
        one, _ = p.fast.run(x[i:i + 1], None if s is None else s[:, i:i + 1])
        assert all(torch.equal(a[i:i + 1], b) for a, b in zip(all_, one))


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple's matrix unit")
@pytest.mark.parametrize("kind", ["recipe", "res_wide"])
def test_the_matrix_unit_says_the_same(kind, monkeypatch):
    x, s = rows(40, FULL, 2), torch.randn(2, 40, 128)
    b = fastnet.attach(net(kind)).fast.run(x, s)
    assert b is not None and fastnet.attach(net(kind)).fast.most > 40
    monkeypatch.setattr(fastnet, "BLAS", 0)
    a = fastnet.attach(net(kind)).fast.run(x, s)
    for u, v in zip([*a[0], a[1]], [*b[0], b[1]]):
        assert (u - v).abs().max() < 2e-5 * max(1.0, float(u.abs().max()))
    assert any(not torch.equal(u, v) for u, v in zip(a[0], b[0])) != unit()  # it really was in use; used directly (Speed 45) it has our own bits


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple's matrix unit")
def test_the_matrix_unit_behind_the_pictures(monkeypatch):
    """The auto router in a rollout worker: the layer behind the map pictures goes there too; few rows take the old way, to the bit."""
    monkeypatch.setattr(fastnet, "BLAS", 0)
    x, s = rows(40, FULL, 2), torch.randn(2, 40, 128)
    a, b = (fastnet.attach(net("recipe")).fast for _ in range(2))
    assert b.core.blas(8, True)  # whether it is in use shows in the time only (23.6 -> 15.9 us a row): for this layer it adds up in our order, the bits are the same
    for p, q in zip(a.run(x, s)[0], b.run(x, s)[0]):
        assert (p - q).abs().max() < 2e-5 * max(1.0, float(p.abs().max()))
    assert all(torch.equal(p, q) for p, q in zip(a.run(x[:3], s[:, :3])[0], b.run(x[:3], s[:, :3])[0]))


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple's matrix unit")
@pytest.mark.parametrize("kind", ["recipe", "res_wide"])
def test_the_matrix_unit_with_our_own_bits(kind, monkeypatch):
    """Speed 35: exams use it too, but only where a layer is big enough for it to add up in our order. Then no answer depends on how many ask."""
    monkeypatch.setattr(fastnet, "BLAS", 0)
    own, same, any_ = (fastnet.attach(net(kind)).fast for _ in range(3))
    assert same.core.blas(8, True, True) and any_.core.blas(8, True)
    x, s = rows(70, FULL, 4), torch.randn(2, 70, 128)
    other = 0
    for n in (*range(1, 35), 48, 64, 70):
        a, b, c = (f.run(x[:n], s[:, :n]) for f in (own, same, any_))
        assert all(torch.equal(u, v) for u, v in zip([*a[0], a[1]], [*b[0], b[1]])), n
        other += any(not torch.equal(u, v) for u, v in zip(a[0], c[0]))
        assert not (unit() and other), n
    assert other or unit()  # without that care some of them round in another way


@pytest.mark.parametrize("n", [1, 2, 3, 5, 6, 7, 13])
def test_any_number_of_rows(n):
    """One row goes through the layers another way than several, and six rows at once another way than the rest."""
    p = net("recipe", 5)
    x, s = rows(n, FULL, n), torch.randn(2, n, 128)
    (a, _), (b, _) = both(p, x, s)
    for u, v in zip(a, b):
        assert (u - v).abs()[u > -1e6].max() < 2e-5 * max(1.0, float(u[u > -1e6].abs().max()))


def test_new_weights_need_a_new_twin_and_gradients_go_through_torch():
    p, x = net("old"), rows(4, OLD)
    fastnet.attach(p)
    out = p.actor_logits(x)  # gradients on: torch
    assert out[0].requires_grad
    with torch.no_grad():
        before = p.actor_logits(x)[0]
        for w in p.parameters():
            w.mul_(1.1)
        assert torch.equal(p.actor_logits(x)[0], before)
        assert not torch.allclose(fastnet.attach(p).actor_logits(x)[0], before)


def test_a_net_with_a_part_that_is_not_ported_stays_on_torch(capsys, monkeypatch):
    p = AllenPolicy(obs_dim=OLD, attn=1)
    assert fastnet.attach(p).fast is None and "attn" in capsys.readouterr().out
    from allen_bot.privileged import PRIV_TOTAL_DIM
    others = [dict(obs_dim=OLD, critic_priv_dim=PRIV_TOTAL_DIM, oracle_actor=True), dict(obs_dim=269), dict(obs_dim=F.TOTAL_FEAT_DIM), dict(obs_dim=F.TOTAL_FEAT_DIM_GRID), dict(obs_dim=OLD, norm=True), dict(obs_dim=OLD, label=True), dict(obs_dim=OLD, scale=True)]
    for kw in others:
        assert fastnet.attach(AllenPolicy(**kw)).fast is None, kw
    p = AllenPolicy(obs_dim=OLD); p.set_options(hide_history=True)
    assert fastnet.attach(p).fast is None
    monkeypatch.setenv("ALLEN_FAST_NET", "0")
    assert fastnet.attach(net("old")).fast is None


def test_wrong_sizes_are_refused():
    p = fastnet.attach(net("recipe"))
    with pytest.raises(ValueError):
        p.fast.core.run(np.zeros((2, 100), np.float32), np.zeros((2, p.fast.n_extra), np.float32), np.zeros((2, 2, 128), np.float32))
    with pytest.raises(ValueError):
        p.fast.run(rows(2, FULL), None)


@pytest.mark.skipif(not unit(), reason="a Mac with SME2")
@pytest.mark.parametrize("kind", ["wide", "router_all"])
def test_our_own_programs_on_the_matrix_unit(kind, monkeypatch):
    """Speed 45: every batch size gives the bits of the plain loop, whatever the widths, and also from threads that have not used the unit before."""
    from concurrent.futures import ThreadPoolExecutor
    d, kw = KINDS[kind]
    monkeypatch.setattr(fastnet, "BLAS", 0)
    own = fastnet.attach(net(kind)).fast
    monkeypatch.setattr(fastnet, "BLAS", 8)
    p = net(kind)
    w = p.lstm + (p.actor_enc.router.lstm if p.router else 0)
    jobs = [(n, rows(n, d, n), torch.randn(2, n, w) if w else None, fastnet.attach(net(kind)).fast) for n in (1, 2, 5, 15, 16, 17, 33, 130)]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda j: j[3].run(j[1], j[2]), jobs))
    for (n, x, s, _), b in zip(jobs, got):
        a = own.run(x, s)
        assert all(torch.equal(u, v) for u, v in zip([*a[0], *([] if a[1] is None else [a[1]])], [*b[0], *([] if b[1] is None else [b[1]])])), n


@pytest.mark.skipif(not unit() or "ALLEN_SME" in __import__("os").environ, reason="a Mac with SME2")
def test_older_macs():
    """Without the unit (ALLEN_SME=0) Accelerate does the big batches as before."""
    import os
    import subprocess
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", __file__, "-k", "matrix_unit_says or own_bits"], env={**os.environ, "ALLEN_SME": "0", "BFU_PART": "0/1"}, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "...." in r.stdout, r.stdout[-2000:] + r.stderr[-500:]
