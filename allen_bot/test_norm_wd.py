"""D116: the normalised trunk and the actor's weight decay."""
import numpy as np
import torch

from allen_bot.features import TOTAL_FEAT_DIM_PATH
from allen_bot.policy import AllenPolicy, NormLinear, arch_from_state_dict
from allen_bot.submission_v2 import AllenBotV2, export
from allen_bot.train_ppo import make_actor_opt


def _net(**kw):
    torch.manual_seed(3)
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH, **kw).eval()
    for h in p.actor_heads:  # heads start near zero: make differences visible
        torch.nn.init.orthogonal_(h.weight, 1.0)
    return p


def test_norm_survives_saving_and_the_numpy_bot_plays_the_same(tmp_path):
    p = _net(norm=True)
    torch.save(p.state_dict(), tmp_path / "n.pt")
    q = AllenPolicy.from_checkpoint(str(tmp_path / "n.pt"), obs_dim=TOTAL_FEAT_DIM_PATH, actor_only=True).eval()
    assert arch_from_state_dict(p.state_dict())["norm"] and not arch_from_state_dict(_net().state_dict())["norm"]
    assert sum(isinstance(m, NormLinear) for m in q.actor_enc.trunk) == 2
    export(str(tmp_path / "n.pt"), str(tmp_path / "n.npz"))
    bot = AllenBotV2(weights_path=tmp_path / "n.npz", frame_skip=2)
    x = np.random.default_rng(0).normal(0, 0.5, (8, TOTAL_FEAT_DIM_PATH)).astype(np.float32)
    with torch.no_grad():
        a, b = p.actor_logits(torch.from_numpy(x)), q.actor_logits(torch.from_numpy(x))
        plain = _net().actor_logits(torch.from_numpy(x))
    for i in range(8):
        for h, y in enumerate(bot.logits_from_features(x[i])):
            np.testing.assert_allclose(y, a[h][i].numpy(), atol=2e-3)
            assert torch.equal(a[h][i], b[h][i])
    assert not torch.allclose(a[0], plain[0], atol=1e-2)


def test_norm_keeps_the_hidden_layers_from_growing():
    out = {}
    for norm in (False, True):
        p = _net(norm=norm)
        with torch.no_grad():
            for m in p.actor_enc.trunk:
                if isinstance(m, torch.nn.Linear):
                    m.weight *= 5
            out[norm] = p.actor_enc(torch.randn(16, TOTAL_FEAT_DIM_PATH)).abs().max().item()
    assert out[True] < 10 < out[False]


def test_weight_decay_is_on_matrices_only_and_off_by_default():
    p = _net()
    assert type(make_actor_opt(p, 1e-3, 0.0)) is torch.optim.Adam
    opt = make_actor_opt(p, 1e-2, 0.5)
    assert sum(len(g["params"]) for g in opt.param_groups) == len(p.actor_parameters())
    w, b = p.actor_enc.trunk[0].weight, p.actor_enc.trunk[0].bias
    torch.nn.init.ones_(b)
    w0 = w.norm().item()
    for q in p.actor_parameters():
        q.grad = torch.zeros_like(q)
    opt.step()
    assert abs(w.norm().item() / w0 - 0.995) < 1e-4 and torch.equal(b, torch.ones_like(b))
