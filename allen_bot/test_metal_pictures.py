"""metal_pictures.py is the two picture layers of GridEncoder: output and the gradients of all weights."""
import pytest
import torch

from allen_bot import metal_pictures as P
from allen_bot.policy import GridEncoder

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple's graphics chip")


def pictures(N, side, seed, filled=0.6):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(N, 5, side, side, generator=g) < filled) * torch.randn(N, 5, side, side, generator=g)


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("which,side", [("near", 15), ("far", 11)])
@pytest.mark.parametrize("N", [1, 7, 16, 131])
def test_same_as_torch_in_double_precision(small, which, side, N):
    torch.manual_seed(N)
    enc = GridEncoder(small=small)
    net, true = getattr(enc, which), getattr(GridEncoder(small=small), which).double()
    true.load_state_dict({k: v.double() for k, v in net.state_dict().items()})
    net.to("mps")
    x = pictures(N, side, N)
    assert P.fits(net, x.to("mps"))
    want, got = true(x.double()), P.run(net, x.to("mps"))
    assert got.shape == want.shape and (got.cpu().double() - want).abs().max() < 2e-6 * max(1.0, float(want.abs().max()))
    d = torch.randn_like(want)
    want.backward(d), got.backward(d.float().to("mps"))
    for (k, a), b in zip(net.named_parameters(), true.parameters()):
        assert (a.grad.cpu().double() - b.grad).abs().max() < 5e-6 * b.grad.abs().max(), k


@pytest.mark.parametrize("small", [False, True])
def test_the_encoder_uses_it_and_says_the_same(small, monkeypatch):
    """The whole encoder with and without: the same answer, and the same gradients where the pictures come out of longer rows"""
    torch.manual_seed(2)
    enc = GridEncoder(small=small).to("mps")
    g = torch.cat([pictures(40, 15, 1).reshape(40, -1), pictures(40, 11, 2).reshape(40, -1), torch.randn(40, 9)], 1).to("mps")[:, :5 * (225 + 121)]
    used, run = [], P.run
    monkeypatch.setattr(P, "run", lambda *a: used.append(1) or run(*a))
    ends = []
    for on in ("1", "0"):
        monkeypatch.setenv("ALLEN_METAL_PICTURES", on)
        enc.zero_grad()
        y = enc(g)
        (y ** 2).sum().backward()
        ends.append([y.detach(), *[p.grad.clone() for p in enc.parameters()]])
        assert len(used) == 2
    for a, b in zip(*ends):
        assert (a - b).abs().max() < 2e-5 * b.abs().max()


def test_many_nets_at_once_stay_with_torch():
    """cardplay.Together: one call for several nets, through vmap. It must work, and say what each net says alone"""
    from torch.func import functional_call, stack_module_state
    nets = [GridEncoder(small=True).to("mps") for _ in range(3)]
    par, buf = stack_module_state(nets)
    g = pictures(6, 15, 1).reshape(6, -1)[:, :1].repeat(1, 5 * (225 + 121)).to("mps")
    with torch.no_grad():
        got = torch.func.vmap(lambda p, b: functional_call(nets[0], (p, b), (g,)))(par, buf)
        for y, n in zip(got, nets):
            assert torch.allclose(y, n(g), rtol=1e-4, atol=1e-5)


def test_other_nets_and_inputs_with_a_gradient_stay_with_torch():
    enc = GridEncoder().to("mps")
    x = pictures(3, 15, 1).to("mps")
    assert P.fits(enc.near, x) and not P.fits(enc.near, x.clone().requires_grad_()) and not P.fits(enc.near, x.cpu()) and not P.fits(enc.near, x[:0])
    enc.near[1] = torch.nn.GELU()
    assert not P.fits(enc.near, x)
