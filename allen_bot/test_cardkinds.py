"""Speed 18: which opponents the card answers in one go. Nets that differ only in what they were told (cardplay.MARKS) do the same sums; everything else keeps them apart."""
import pytest
import torch

from allen_bot import cardplay as C
from allen_bot.features import TOTAL_FEAT_DIM_PATH
from allen_bot.policy import AllenPolicy
from allen_bot.recall import REC_W

DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None  # on the processor the menu goes through numpy, which cannot be batched over nets
SAME = [dict(), dict(push=True), dict(seat=True, clock=True), dict(ready=True), dict(ready=True, kill=True), dict(fight=True), dict(map=True), dict(shield=True)]
OTHER = [dict(lock=True), dict(aim=True), dict(two_step=True), dict(no_slash=True), dict(keep=True), dict(rel=False), dict(hidden=64), dict(lstm=64), dict(lstm=0), dict(norm=True), dict(edge=True)]


def net(i: int, k_dev="cpu", obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, **k):
    torch.manual_seed(i)
    p = AllenPolicy(obs_dim=obs_dim, **{**dict(hidden=128, menu=True, rel=True, true=True, lstm=32), **k}).eval()
    with torch.no_grad():
        for h in p.actor_heads:
            h.weight.normal_(0, .15)
    return p.requires_grad_(False).to(k_dev)


@pytest.mark.skipif(DEV is None, reason="needs a graphics card")
def test_marks_do_not_keep_nets_apart():
    nets = [net(i, DEV, **k) for i, k in enumerate(SAME)]
    assert len({C._kind(n) for n in nets}) == 1
    t = C.Together(list(range(len(nets))), nets, 20)
    assert t.one is not None  # its own look against one by one, before anybody asks
    t.room, x = 3, torch.rand(len(nets) * 3, nets[0].obs_dim, device=DEV)
    who, new = torch.arange(len(x), device=DEV) % 20, torch.zeros(21, dtype=torch.bool, device=DEV)
    for _ in range(3):  # the memory goes along
        mem = t.mem.clone()
        got = t.say(x, who, new).view(len(nets), 3, -1)
        for i, n in enumerate(nets):
            want, _ = n.step(x[3 * i:3 * i + 3], mem[:, i, who[3 * i:3 * i + 3]])
            assert torch.allclose(got[i], torch.cat(want, -1), rtol=1e-4, atol=1e-4)
    assert all(hasattr(nets[1].actor_enc, k) for k in ("push_input", "true_inputs"))  # the nets themselves keep their marks


@pytest.mark.parametrize("k", OTHER, ids=lambda k: next(iter(k)) + str(next(iter(k.values()))))
def test_everything_else_does(k):
    assert C._kind(net(1)) != C._kind(net(1, **k))
