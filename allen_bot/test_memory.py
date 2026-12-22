"""D91: the past frames hold what was seen, when it was seen, and the net really looks at them."""
import numpy as np
import pytest
import torch

from allen_bot.features import TOTAL_FEAT_DIM_PATH
from allen_bot.memory import MEM_EVERY, MEM_W, FrameMemory, split_memory
from allen_bot.policy import AllenPolicy, ckpt_memory, ckpt_obs_dim
from allen_bot.privileged import PRIV_TOTAL_DIM
from allen_bot.submission_v2 import AllenBotV2, export
from allen_bot.test_attention import feats, scrambled  # noqa: F401

K = 4
DIM = TOTAL_FEAT_DIM_PATH + K * MEM_W


def raw(n, t):
    o = np.zeros((n, 269), np.float32)
    o[:, 0] = t  # me.x = the time it was seen
    o[:, 14:16], o[:, 18] = -t, 1.0  # enemy
    for s, mine in ((0, 0.0), (1, 1.0), (2, 1.0)):  # nearest disc is the enemy's, then two of mine
        d = 89 + 12 * s
        o[:, d], o[:, d + 6], o[:, d + 7] = 100 * s + t, 1.0, mine
    return o


def test_frames_are_newest_first_with_their_age():
    m = FrameMemory(2, K)
    for t in range(1, 23):  # decisions 1..22; frames are stored at 1, 5, 9, 13, 17, 21
        f = m.update(raw(2, t), np.array([True, t <= 3])).reshape(2, K, MEM_W)
        if t == 1:
            assert not f.any(), "nothing is known before the first decision"
    a = f[0]
    assert a[:, 0].tolist() == [1, 1, 1, 1] and a[:, 2].tolist() == [21, 17, 13, 9]
    np.testing.assert_allclose(a[:, 1] * K * MEM_EVERY, [1, 5, 9, 13], atol=1e-5)
    assert a[0, 15] == -21 and a[0, 29] == 121 and a[0, 39] == 21, "enemy, my nearest disc, the enemy's disc"
    assert not f[1].any(), "a dead player remembers nothing new"
    m.reset(np.array([True, False]))
    assert not m.update(raw(2, 50))[0].any() and m.update(raw(2, 51)).reshape(2, K, MEM_W)[0, 0, 2] == 50


def test_no_discs_or_enemy_is_all_zero():
    m, o = FrameMemory(1, K), np.zeros((1, 269), np.float32)
    o[0, 14:18] = 3.0  # leftovers in an empty enemy slot
    m.update(o)
    assert m.update(o).reshape(K, MEM_W)[0, 2:].any() == False  # noqa: E712


def _net(seed=1):
    torch.manual_seed(seed)
    p = AllenPolicy(obs_dim=DIM, attn=2, critic_priv_dim=PRIV_TOTAL_DIM).eval()
    with torch.no_grad():
        for enc in (p.actor_enc, p.critic_enc):
            for m in [enc.attn.me_out, *(x for b in enc.attn.blocks for x in (b.out, b.ff2))]:
                m.weight.normal_(0, 0.1), m.bias.normal_(0, 0.1)
        for h in p.actor_heads:
            h.weight.mul_(200.0)
    return p


def _obs(n, seen):
    past = np.random.default_rng(3).normal(0, 0.5, (n, K, MEM_W)).astype(np.float32)
    past[:, :, 0] = np.arange(K) < seen
    past[:, seen:] = 0
    return np.concatenate([feats(n, 1, 2), past.reshape(n, -1)], -1)


@pytest.mark.parametrize("seen", [0, 1, K])
def test_submission_matches_and_memory_matters(tmp_path, seen):
    p = _net()
    torch.save(p.state_dict(), tmp_path / "a.pt")
    sd = torch.load(tmp_path / "a.pt", weights_only=True)
    assert ckpt_memory(sd) == K and ckpt_obs_dim(sd) == DIM and split_memory(DIM) == (TOTAL_FEAT_DIM_PATH, K)
    q = AllenPolicy.from_checkpoint(str(tmp_path / "a.pt"), obs_dim=DIM, critic_priv_dim=PRIV_TOTAL_DIM)
    export(str(tmp_path / "a.pt"), str(tmp_path / "a.npz"))
    bot, o = AllenBotV2(weights_path=tmp_path / "a.npz"), _obs(3, seen)
    t = [x.detach().numpy() for x in q.actor_logits(torch.from_numpy(o))]
    for i in range(3):
        for x, y in zip(t, bot.logits_from_features(o[i])):
            np.testing.assert_allclose(x[i], y, atol=5e-4)
    g = o.copy()
    g[:, TOTAL_FEAT_DIM_PATH + 2:TOTAL_FEAT_DIM_PATH + 10] += np.linspace(-2, 2, 8)
    changed = np.abs(q.actor_logits(torch.from_numpy(g))[0].detach().numpy() - t[0]).max()
    assert changed > 1e-2 if seen else changed < 1e-5, changed
    assert q.get_value(torch.from_numpy(o), torch.rand(3, PRIV_TOTAL_DIM)).shape == (3,)


def test_memory_without_attention_is_refused():
    with pytest.raises(ValueError, match="--attn"):
        AllenPolicy(obs_dim=DIM)
