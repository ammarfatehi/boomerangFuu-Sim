"""D89: attention between me, the enemies and the discs: harmless when new, same in the submission, and trainable."""
import numpy as np
import pytest
import torch

from allen_bot.features import DISC_FEAT_DIM, DISC_SLICE_START, OPP_FEAT_DIM, OPP_SLICE_START, TOTAL_FEAT_DIM_PATH
from allen_bot.policy import N_DISC, N_OPP, AllenPolicy, arch_from_state_dict
from allen_bot.privileged import PRIV_TOTAL_DIM
from allen_bot.submission_v2 import AllenBotV2, export


def feats(n, enemies, discs, seed=0):
    f = np.random.default_rng(seed).normal(0, 0.5, (n, TOTAL_FEAT_DIM_PATH)).astype(np.float32)
    for s in range(N_OPP):
        f[:, OPP_SLICE_START + s * OPP_FEAT_DIM + 4] = s < enemies
    for s in range(N_DISC):
        f[:, DISC_SLICE_START + s * DISC_FEAT_DIM + 6] = s < discs
    return f


def scrambled(attn=2, seed=1, **kw):
    """An attention net whose zero-initialised layers are filled, as after training."""
    torch.manual_seed(seed)
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH, attn=attn, **kw).eval()
    with torch.no_grad():
        for enc in (p.actor_enc, p.critic_enc):
            for m in [enc.attn.me_out, *(x for b in enc.attn.blocks for x in (b.out, b.ff2))]:
                m.weight.normal_(0, 0.1), m.bias.normal_(0, 0.1)
        for h in p.actor_heads:
            h.weight.mul_(200.0)
    return p


def test_new_attention_changes_nothing_and_old_nets_load():
    old = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH, critic_priv_dim=PRIV_TOTAL_DIM).eval()
    assert "attn" not in "".join(old.state_dict()) and arch_from_state_dict(old.state_dict())["attn"] == 0
    new = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH, critic_priv_dim=PRIV_TOTAL_DIM, attn=2).eval()
    new.load_state_dict(old.state_dict(), strict=True)
    o, pv = torch.from_numpy(feats(6, 1, 2)), torch.rand(6, PRIV_TOTAL_DIM)
    for a, b in zip(old.actor_logits(o), new.actor_logits(o)):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
    torch.testing.assert_close(old.get_value(o, pv), new.get_value(o, pv), atol=1e-5, rtol=0)


@pytest.mark.parametrize("enemies,discs", [(1, 2), (1, 0), (0, 0), (0, 1), (5, 12), (3, 7)])
def test_submission_matches(tmp_path, enemies, discs):
    p = scrambled()
    torch.save(p.state_dict(), tmp_path / "a.pt")
    q = AllenPolicy.from_checkpoint(str(tmp_path / "a.pt"), obs_dim=TOTAL_FEAT_DIM_PATH, actor_only=True)
    assert len(q.actor_enc.attn.blocks) == 2
    export(str(tmp_path / "a.pt"), str(tmp_path / "a.npz"))
    bot = AllenBotV2(weights_path=tmp_path / "a.npz")
    assert bot.attn == 2
    f = feats(4, enemies, discs)
    t = [x.detach().numpy() for x in q.actor_logits(torch.from_numpy(f))]
    assert np.abs(t[0]).max() > 0.5, "the net must have an opinion, or this proves nothing"
    for i in range(4):
        for x, y in zip(t, bot.logits_from_features(f[i])):
            np.testing.assert_allclose(x[i], y, atol=5e-4)


def test_empty_slots_are_ignored_and_real_ones_interact():
    p = scrambled()
    f = feats(4, 1, 2)
    g = f.copy()
    for s in range(2, N_DISC):  # garbage in empty slots
        i = DISC_SLICE_START + s * DISC_FEAT_DIM
        g[:, i:i + 6] += 9.0
    a, b = (p.actor_enc(torch.from_numpy(x)) for x in (f, g))
    torch.testing.assert_close(a, b)
    enc = p.actor_enc
    opp, oe = torch.rand(1, N_OPP, 64), torch.tensor([[True] + [False] * 4])
    disc, de = torch.rand(1, N_DISC, 64), torch.tensor([[True, True] + [False] * 10])
    me = torch.rand(1, 128)
    _, o1, _ = enc.attn(me, opp, oe, disc, de)
    d2 = disc.clone()
    d2[0, 1] = torch.rand(64) * 3  # (a constant shift would vanish in the layer norm)
    _, o2, _ = enc.attn(me, opp, oe, d2, de)
    assert (o1[0, 0] - o2[0, 0]).abs().max() > 1e-3, "what the net thinks of the enemy depends on the discs"


def test_trimmed_and_full_token_lists_agree():
    """Rollouts (CPU) drop empty slots, updates (GPU) mask them: log-probs must match."""
    enc = scrambled().actor_enc
    o = torch.from_numpy(feats(8, 1, 2))
    from allen_bot.policy import AttnBlock
    seen = []
    h = [b.register_forward_hook(lambda m, i, out: seen.append(i[0].shape[1])) for b in enc.attn.blocks if isinstance(b, AttnBlock)]
    a = enc(o)
    assert seen == [4, 4], seen
    o2 = o.clone()  # one row with every slot filled forces the full list for the whole batch
    o2 = torch.cat([o2, torch.from_numpy(feats(1, 5, 12))])
    b = enc(o2)[:8]
    assert seen[2:] == [18, 18]
    [x.remove() for x in h]
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_every_attention_weight_learns():
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH, critic_priv_dim=PRIV_TOTAL_DIM, attn=1)
    opt = torch.optim.Adam(p.parameters(), 1e-3)
    o, pv = torch.from_numpy(feats(32, 1, 2)), torch.rand(32, PRIV_TOTAL_DIM)
    y = torch.randint(0, 17, (32,))
    for _ in range(3):
        opt.zero_grad()
        (torch.nn.functional.cross_entropy(p.actor_logits(o)[0], y) + ((p.get_value(o, pv) - y / 17) ** 2).mean()).backward()
        opt.step()
    dead = [k for k, v in p.named_parameters() if ".attn." in k and (v.grad is None or v.grad.abs().max() == 0)]
    assert not dead, dead
