"""metal_lstm.py is nn.LSTM: outputs and all gradients. The plain version runs anywhere, the Metal one needs an Apple chip, cuda_lstm.py an NVIDIA card."""
import os

import numpy as np
import pytest
import torch

from allen_bot import metal_lstm as L

mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple's graphics chip")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="an NVIDIA card")


USUAL = L.HALF


@pytest.fixture(autouse=True)
def _whole_numbers(monkeypatch):
    """The tests here hold the programs against torch's own to 1e-4 and less; those of the 16 bits switch them on themselves"""
    monkeypatch.setattr(L, "HALF", False)


@pytest.mark.skipif("ALLEN_LSTM_HALF" in os.environ, reason="switched by hand")
def test_sixteen_bits_are_the_rule():
    assert USUAL


def both(device, dtype, H, N, seed, longest=60):
    """The same sequences through nn.LSTM (each one alone, at its length) and through `run` -> outputs, gradients of each."""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    lstm = torch.nn.LSTM(24, H).to(device, dtype)
    ln = g.integers(0, longest, N)
    ln[0], ln[-1] = 0, longest
    data = [torch.randn(int(n), 24, device=device, dtype=dtype) for n in ln]
    s = torch.randn(2, N, H, device=device, dtype=dtype) * torch.from_numpy(g.integers(0, 2, N)).to(device, dtype)[:, None]
    w = [torch.randn(int(n), H, device=device, dtype=dtype) for n in ln]  # what is asked of every output
    ends = []
    for way in ("torch", "ours"):
        xs = [x.clone().requires_grad_() for x in data]
        lstm.zero_grad()
        if way == "torch":
            ys = [lstm(x[:, None], (s[:1, n:n + 1].contiguous(), s[1:, n:n + 1].contiguous()))[0][:, 0] if len(x) else x.new_zeros(0, H) for n, x in enumerate(xs)]
        else:
            lay = L.layout(ln, 64)
            t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
            grid = torch.stack([torch.cat([x, x.new_zeros(longest - len(x), 24)]) for x in xs], 1)
            h = L.run(lstm, grid[t(lay["step"]), t(lay["who"])], s[0][t(lay["order"])], s[1][t(lay["order"])], t(lay["seq"]), t(L.before(lay)))
            ys = [h[a:a + n] for a, n in zip(lay["first"], ln)]
        sum((y * v).sum() for y, v in zip(ys, w)).backward()
        ends.append([torch.cat(ys).detach(), torch.cat([x.grad if x.grad is not None else x.detach() * 0 for x in xs]), *[p.grad.clone() for p in lstm.parameters()]])
    return ends


def close(a, b, tol):
    for x, y, name in zip(a, b, ("outputs", "inputs' gradient", "weight_ih", "weight_hh", "bias_ih", "bias_hh")):
        assert (x - y).abs().max() <= tol * y.abs().max(), name


@pytest.mark.parametrize("N,seed", [(5, 1), (19, 2)])
def test_plain_version(N, seed):
    a, b = both("cpu", torch.float64, 16, N, seed)
    close(a, b, 1e-12)


SIZES = [(16, 5, 1, 60), (128, 19, 2, 60), (128, 96, 3, 256), (192, 9, 8, 60), (256, 40, 4, 100), (384, 19, 5, 60), (384, 70, 6, 256), (512, 13, 7, 60)]


@mps
@pytest.mark.parametrize("unit", [True, False])
@pytest.mark.parametrize("H,N,seed,longest", SIZES)
def test_metal_version(H, N, seed, longest, unit, monkeypatch):
    if unit and L.unit(H) is None:
        pytest.skip("no matrix unit")
    if not unit:
        monkeypatch.setattr(L, "unit", lambda H, half=False: None)
    a, b = both("mps", torch.float32, H, N, seed, longest)
    close(a, b, 1e-4)


@mps
def test_the_matrix_unit_is_in_use_and_gives_the_same_bits():
    if L.unit(128) is None:
        pytest.skip("no matrix unit")
    for H in (16, 128, 192, 256, 384, 512):
        assert L.unit(H) is not None and L._apart(H, L.unit(H)) < 1e-6
    assert L._apart(128, L.unit(128)) == L._apart(384, L.unit(384)) == 0.0


@mps
@pytest.mark.parametrize("N,seed,longest", [(19, 5, 60), (70, 6, 256)])
def test_sixteen_bits_in_the_products(N, seed, longest, monkeypatch):
    """Speed 43: as near as the PC's card was with cuDNN in all trainings before Speed 40 (7e-4 of the largest number), gradients a million times smaller included; nets of up to 256 cells and a switch that is off: as ever"""
    if L.unit(384, True) is None:
        pytest.skip("no matrix unit")
    small = [both("mps", torch.float32, 128, N, seed, longest)[1], both("mps", torch.float32, 384, N, seed, longest)[1]]
    monkeypatch.setattr(L, "HALF", True)
    a, b = both("mps", torch.float32, 384, N, seed, longest)
    close(b, a, 7e-4)
    assert not all(torch.equal(x, y) for x, y in zip(b, small[1])), "it was not in use"
    for x, y in ((a[2], b[2]), (a[3], b[3])):  # every gate of every cell by itself
        assert ((x - y).norm(dim=1) <= 2e-3 * x.norm(dim=1)).all()
    assert all(torch.equal(x, y) for x, y in zip(small[0], both("mps", torch.float32, 128, N, seed, longest)[1]))


@mps
def test_sixteen_bits_with_gates_of_very_different_gradients():
    """What one gate gets is a billionth of what the other does: both right, nothing falls to nought or runs over"""
    torch.manual_seed(0)
    dz = (torch.randn(4096, 64) * torch.logspace(-12, 2, 64)).to("mps")
    x = (torch.randn(4096, 48) * 20).to("mps")
    got, want = L._grads(dz, x.half())[0].cpu().double(), dz.cpu().double().t() @ x.cpu().double()
    assert ((got - want).norm(dim=1) <= 2e-3 * want.norm(dim=1)).all()
    assert torch.equal(L._grads(dz * 0, x.half())[0], torch.zeros(64, 48, device="mps"))


@mps
def test_sixteen_bits_and_a_gradient_that_grows_on_its_way_back():
    """Weights that triple it at every step: too big for 16 bits after ten of them. It stops there and stays a number"""
    if L.unit(384, True) is None:
        pytest.skip("no matrix unit")
    H, n = 384, 40
    w, gates = torch.eye(H).repeat(4, 1).to("mps") * 12, torch.full((n, 4 * H), .5, device="mps")
    dz = L._steps_back(L.unit(H, True), torch.ones(n, H, device="mps"), w, torch.zeros(1, H, device="mps"), torch.tensor([[0, n]], device="mps"), gates, torch.zeros(n, H, device="mps"))
    plain = L._steps_back(None, torch.ones(n, H, device="mps"), w, torch.zeros(1, H, device="mps"), torch.tensor([[0, n]], device="mps"), gates, torch.zeros(n, H, device="mps"))
    assert plain.abs().max() > 1e5 and torch.isfinite(dz).all() and (dz[-3:] - plain[-3:]).abs().max() <= 1e-3 * plain[-3:].abs().max()


@mps
@pytest.mark.parametrize("unit", [True, False])
@pytest.mark.parametrize("H", [128, 384])
def test_what_lay_in_the_memory_before_does_not_matter(H, unit, monkeypatch):
    """The gates of rows that only fill up are never written: neither the check at the start nor a gradient may look at them"""
    if unit and L.unit(H) is None:
        pytest.skip("no matrix unit")
    lib = L.unit(H)
    monkeypatch.setattr(L, "unit", lambda H, half=False: lib if unit and not half else None)
    a = both("mps", torch.float32, H, 19, 2)[1]
    empty = torch.empty_like
    monkeypatch.setattr(torch, "empty_like", lambda x, *k, **w: empty(x, *k, **w).fill_(float("nan")))
    b = both("mps", torch.float32, H, 19, 2)[1]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not lib or L._apart(H, lib) < 1e-6


@mps
@pytest.mark.parametrize("H,right,wrong", [(128, "c = keep * c + in * what;", "c = keep * c + in * what * 1.001f;"), (384, "dc = all * keep;", "dc = all * keep * 1.001f;"), (32, "times.run(A, W, R);", "times.run(A, W, Q);")])
def test_wrong_programs_are_not_used(H, right, wrong, monkeypatch, capfd):
    """A sum off by a thousandth, or a program that does not compile: the plain one goes on, and says so."""
    assert right in L.UNIT
    monkeypatch.setattr(L, "_units", {}), monkeypatch.setattr(L, "UNIT", L.UNIT.replace(right, wrong))
    assert L.unit(H) is None and "without the matrix unit" in capfd.readouterr().err
    a, b = both("mps", torch.float32, H, 9, 3)
    close(a, b, 1e-4)


@cuda
@pytest.mark.parametrize("H,N,seed,longest", [(64, 5, 1, 60), (128, 19, 2, 60), (128, 96, 3, 256), (256, 40, 4, 100), (384, 19, 5, 60), (384, 70, 6, 256)])
def test_the_card_s_version(H, N, seed, longest, monkeypatch):
    """Against torch's own in 64 bits on the processor: closer than 1e-5 of the largest number"""
    from allen_bot import cuda_lstm as C
    assert C.available(H)
    calls = []
    for f in ("forward", "backward"):
        monkeypatch.setattr(C, f, lambda *a, was=getattr(C, f), f=f: calls.append(f) or was(*a))
    draw = torch.randn
    monkeypatch.setattr(torch, "randn", lambda *s, device=None, dtype=None: draw(*s).to(device, dtype))  # the same numbers on both
    a, b = both("cpu", torch.float64, H, N, seed, longest)[0], both("cuda", torch.float32, H, N, seed, longest)[1]
    assert calls == ["forward", "backward"]
    close([x.float() for x in a], [x.cpu() for x in b], 1e-5)


@cuda
@pytest.mark.parametrize("right,wrong", [("const float cn = keep * was + in * what", "const float cn = keep * was + in * what * 1.001f"), ("*dcp = all * keep;", "*dcp = all * keep * 1.001f;"), ("SWAP(32, 16)", "SWAP(32, 17x)")])
def test_wrong_programs_for_the_card_are_not_used(right, wrong, monkeypatch, capfd):
    from allen_bot import cuda_lstm as C
    assert right in C.SOURCE
    monkeypatch.setattr(C, "_made", {}), monkeypatch.setattr(C, "SOURCE", C.SOURCE.replace(right, wrong))
    assert not C.available(128) and "with cuDNN, slower" in capfd.readouterr().err


@cuda
def test_the_card_s_version_can_be_recorded():
    """Recorded once (graphed.py), then other numbers and other lengths in the same buffers: what an unrecorded run says, to the bit"""
    from allen_bot import cuda_lstm as C
    assert C.available(128)
    g, t = np.random.default_rng(1), lambda a: torch.from_numpy(np.ascontiguousarray(a)).cuda()
    lstm = torch.nn.LSTM(24, 128).cuda()

    def draw():
        lay = L.layout(g.integers(0, 40, 32), 1024)
        return [torch.randn(len(lay["who"]), 24).cuda(), torch.randn(32, 128).cuda(), torch.randn(32, 128).cuda(), t(lay["seq"]), t(L.before(lay))]

    def go(x, h0, c0, seq, prev):
        for p in lstm.parameters():
            p.grad = None
        h = L.run(lstm, x, h0, c0, seq, prev, steps=40)
        h.square().sum().backward()
        return [h.detach(), *[p.grad for p in lstm.parameters()]]

    fixed = draw()
    go(*fixed)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = go(*fixed)
    for _ in range(3):
        new = draw()
        for a, b in zip(fixed, new):
            a.copy_(b)
        graph.replay()
        said = [x.clone() for x in out]
        assert all(torch.equal(a, b) for a, b in zip(said, go(*new)))


def test_layout():
    ln = np.array([3, 0, 7, 1, 7])
    lay = L.layout(ln, 8)
    assert len(lay["who"]) == 24 and lay["used"] == 18 and list(lay["order"]) == [2, 4, 0, 3, 1]
    for n, k in enumerate(ln):
        r = slice(lay["first"][n], lay["first"][n] + k)
        assert (lay["who"][r] == n).all() and (lay["step"][r] == np.arange(k)).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=mps), pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("foresee", [0.0, 0.05])
def test_a_batch_of_learning(device, foresee):
    """Replay with rounds that end anywhere: the same logits, question losses and gradients as with nn.LSTM."""
    from allen_bot import foresee as Q
    from allen_bot.lstm import Replay
    from allen_bot.policy import REC_W, TOTAL_FEAT_DIM_PATH, AllenPolicy
    torch.manual_seed(5), np.random.seed(5)
    g, T, B, W = np.random.default_rng(5), 16, 12, 64 if device == "cuda" else 16
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, lstm=W, menu=True).to(device)
    torch.nn.init.normal_(p.actor_enc.core.out.weight, std=0.1)
    rnn = Replay(p, T, 3 * T, foresee)
    for _ in range(6):
        rnn.add(torch.from_numpy(g.random((T, B, p.obs_dim)).astype(np.float32)).to(device), g.random((T, B)) < 0.08, torch.from_numpy(g.random((2, B, W)).astype(np.float32)).to(device),
                g.random((T, B, Q.N_FACTS)).astype(np.float32))
    ends = []
    for packed in (False, True):
        rnn.packed = packed
        np.random.seed(6)
        p.zero_grad()
        cut = rnn.prepare([(np.arange(1, 9), np.arange(T * 8))])[0]
        assert ("rows" in cut) == packed
        out = rnn.logits(cut)
        (sum((x.clamp(-30, 30) ** 2).mean() for x in out) + (rnn.aux_loss() if foresee else 0)).backward()
        with torch.no_grad():
            ends.append([*rnn.behaviour(), *([rnn.aux] if foresee else []), *out, *[q.grad.clone() for q in p.actor_parameters() if q.grad is not None]])
    assert len(ends[0]) == len(ends[1]) > 10
    for x, y in zip(*ends):
        assert torch.allclose(x, y, rtol=1e-3, atol=1e-5)
