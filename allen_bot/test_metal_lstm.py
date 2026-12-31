"""metal_lstm.py is nn.LSTM: outputs and all gradients. The plain version runs anywhere, the Metal one needs an Apple chip."""
import numpy as np
import pytest
import torch

from allen_bot import metal_lstm as L

mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple's graphics chip")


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


@mps
@pytest.mark.parametrize("H,N,seed,longest", [(16, 5, 1, 60), (128, 19, 2, 60), (128, 96, 3, 256), (256, 40, 4, 100), (384, 19, 5, 60), (384, 70, 6, 256), (512, 13, 7, 60)])
def test_metal_version(H, N, seed, longest):
    a, b = both("mps", torch.float32, H, N, seed, longest)
    close(a, b, 1e-4)


def test_layout():
    ln = np.array([3, 0, 7, 1, 7])
    lay = L.layout(ln, 8)
    assert len(lay["who"]) == 24 and lay["used"] == 18 and list(lay["order"]) == [2, 4, 0, 3, 1]
    for n, k in enumerate(ln):
        r = slice(lay["first"][n], lay["first"][n] + k)
        assert (lay["who"][r] == n).all() and (lay["step"][r] == np.arange(k)).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=mps)])
@pytest.mark.parametrize("foresee", [0.0, 0.05])
def test_a_batch_of_learning(device, foresee):
    """Replay with rounds that end anywhere: the same logits, question losses and gradients as with nn.LSTM."""
    from allen_bot import foresee as Q
    from allen_bot.lstm import Replay
    from allen_bot.policy import REC_W, TOTAL_FEAT_DIM_PATH, AllenPolicy
    torch.manual_seed(5), np.random.seed(5)
    g, T, B, W = np.random.default_rng(5), 16, 12, 16
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, lstm=W, menu=True).to(device)
    torch.nn.init.normal_(p.actor_enc.core.out.weight, std=0.1)
    rnn = Replay(p, T, 3 * T, foresee)
    for _ in range(6):
        rnn.add(torch.from_numpy(g.random((T, B, p.obs_dim)).astype(np.float32)).to(device), g.random((T, B)) < 0.08, torch.from_numpy(g.random((2, B, W)).astype(np.float32)).to(device),
                g.random((T, B, Q.N_FACTS)).astype(np.float32))
    ends = []
    for packed in (False, True):
        rnn.metal = packed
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
