"""D117: dash and slash keep a minimum chance while training, the greedy choice stays the same, and a dead button can come back."""
import torch

from allen_bot.features import TOTAL_FEAT_DIM_PATH
from allen_bot.policy import AllenPolicy


def _net(press_min=None):
    torch.manual_seed(1)
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH).eval()
    with torch.no_grad():
        for h in p.actor_heads:
            torch.nn.init.orthogonal_(h.weight, 40.0)
    if press_min is not None:
        p.set_options(press_min=press_min)
    return p


def test_chance_is_bounded_choice_and_other_buttons_unchanged():
    torch.manual_seed(0)  # without it p0 came out too big now and then
    x = torch.randn(64, TOTAL_FEAT_DIM_PATH)
    a, b = _net().actor_logits(x), _net(0.01).actor_logits(x)
    for k in (0, 1):
        assert torch.equal(a[k], b[k])
    for k in (2, 3):
        p0, p1 = torch.softmax(a[k], -1)[:, 1], torch.softmax(b[k], -1)[:, 1]
        assert p0.min() < 1e-4 and p1.min() >= 0.0099 and p1.max() <= 0.9901
        assert torch.equal(p0 > 0.5, p1 > 0.5)
        ok = (p0 > 0.011) & (p0 < 0.989)
        assert torch.allclose(p0[ok], p1[ok], atol=1e-5)


def test_travels_with_the_checkpoint_and_older_ones_load(tmp_path):
    p = _net(0.01)
    q = AllenPolicy.from_checkpoint(p.actor_state_dict(), obs_dim=TOTAL_FEAT_DIM_PATH, actor_only=True)
    x = torch.randn(4, TOTAL_FEAT_DIM_PATH)
    assert q.press_c == p.press_c > 4 and torch.equal(p.actor_logits(x)[2], q.actor_logits(x)[2])
    old = {k: v for k, v in p.state_dict().items() if k != "actor_enc.press_min"}
    assert AllenPolicy.from_checkpoint(old, obs_dim=TOTAL_FEAT_DIM_PATH).press_c == 0.0


def test_a_dead_dash_only_comes_back_when_it_pays():
    for pays, press_min, comes_back in ((1.0, 0.01, True), (-1.0, 0.01, False), (1.0, None, False)):
        p = _net()
        with torch.no_grad():
            p.actor_heads[2].weight.zero_()
            p.actor_heads[2].bias.copy_(torch.tensor([20.0, -20.0]))  # logit -40
        if press_min:
            p.set_options(press_min=press_min)
        x = torch.randn(256, TOTAL_FEAT_DIM_PATH)
        h = p.actor_enc(x[:1]).detach().expand(256, -1)
        p.actor_enc.forward = lambda _x, h=h: h  # only the dash head learns here: no need to run the net 1500 times
        opt = torch.optim.SGD([p.actor_heads[2].bias], lr=2.0)
        for _ in range(1500):
            d = torch.distributions.Categorical(logits=p.actor_logits(x)[2])
            a = d.sample()
            adv = pays * a.float()
            loss = -(d.log_prob(a) * (adv - adv.mean())).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        b = p.actor_heads[2].bias
        gap = (b[1] - b[0]).item()
        assert (gap > 0) == comes_back, (pays, press_min, gap)
        if not comes_back:
            assert gap >= -41
