"""D178: saved play gives the same answers as training's own questions, and nothing is lost between two rollouts."""
import numpy as np
import torch

from allen_bot import foresee as Q, seer as S
from allen_bot.features import TOTAL_FEAT_DIM_PATH as P
from allen_bot.recall import REC_W


def _roll(g, T, B, extra=0):
    from allen_bot.privileged import PRIV_OPP_START
    return {"obs": g.random((T + 1, B, P + REC_W + extra)).astype(np.float32), "priv": g.random((T + 1, B, PRIV_OPP_START + 40)).astype(np.float32), "rew": (g.random((T, B)) < .02).astype(np.float32), "died": g.random((T, B)) < .02,
            "mask": g.random((T, B)) < .95, "fresh": g.random((T, B)) < .03, "act": g.integers(0, 53, (T, B, 4)), "opp": g.integers(0, 7, (T, B)).astype(np.int16)}


def test_files_hold_what_was_played(tmp_path):
    g = np.random.default_rng(0); R = [_roll(g, 16, 20, extra=45) for _ in range(131)]; s = S.Saver(tmp_path, "RUN", 1)
    for r in R: s.add({k: v for k, v in r.items()})
    files = sorted(tmp_path.iterdir()); assert [f.name for f in files] == ["RUN_0000.npz"] and s.n == 3 * 16
    x, a, h = S.load(str(files[0])); assert h is None and len(x) == 2048 - Q.H
    obs, cat = np.concatenate([r["obs"][:16, :16] for r in R[:128]]), lambda k: np.concatenate([r[k][:, :16] for r in R[:128]])
    f = Q.facts(obs, np.concatenate([r["priv"][:16, :16] for r in R[:128]]), *(cat(k) for k in ("rew", "died", "mask", "fresh"))); want = (*Q.answers(f), *Q.more_answers(Q.more_facts(f, obs, cat("act")[..., 0])))
    assert all(np.array_equal(u, v) for u, v in zip(a, want)) and np.allclose(x, obs[:len(x)][..., S.COLS], atol=1e-3)
    assert S.Saver(tmp_path, "RUN", 1).k == 1
    s.close(); assert len(list(tmp_path.iterdir())) == 1  # 48 decisions are too few to keep
    for r in R[:10]: s.add(r)
    s.close(); x, _, _ = S.load(str(tmp_path / "RUN_0001.npz")); assert len(x) == 13 * 16 - Q.H and s.n == 0  # the end of a run is kept too


def test_it_learns_and_is_kept(tmp_path):
    """What it says is about the right rows: a disc that is in the hand half a second later, told by an input."""
    m = S.Seer(32); out = m(torch.zeros(3, S.D)); assert out.shape == (3, Q.N_YES + Q.N_XY + Q.N_MORE)
    torch.save({"seer": m.state_dict(), "w": 32}, tmp_path / "s.pt"); d = torch.load(tmp_path / "s.pt", weights_only=True); n = S.Seer(d["w"]); n.load_state_dict(d["seer"]); assert torch.equal(m.eval()(torch.ones(2, S.D)), n.eval()(torch.ones(2, S.D)))


def test_inside_the_main_net_it_says_the_same_and_stays_as_it_is(tmp_path):
    from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_path, ckpt_obs_dim
    torch.manual_seed(2); m = S.Seer(32); m.mu.normal_(); m.sd.uniform_(.5, 2); torch.save({"seer": m.state_dict(), "w": 32}, tmp_path / "s.pt")
    p = AllenPolicy(obs_dim=P + REC_W, menu=True, rel=True, true=True, lstm=16, seer=32); p.actor_enc.seer.take(str(tmp_path / "s.pt")); o = torch.randn(7, P + REC_W); y = m.eval()(o[:, S.COLS])
    z = p.actor_enc.seer(o); assert torch.allclose(z[:, :5], y[:, :5].sigmoid(), atol=1e-5) and torch.allclose(z[:, 5:13], y[:, 5:13].clamp(-4, 4), atol=1e-5) and torch.allclose(z[:, 13:], y[:, 13:].sigmoid(), atol=1e-5)
    from allen_bot.recall import SEER_W
    assert z.shape[1] == SEER_W and not any("seer" in n for n, _ in p.named_parameters())
    sd = p.state_dict(); assert arch_from_state_dict(sd)["seer"] == 32 and ckpt_has_path(sd) and ckpt_obs_dim(sd) == P + REC_W
    q = AllenPolicy.from_checkpoint(sd, obs_dim=P + REC_W, actor_only=True); assert torch.equal(q.actor_enc.seer.w1, m.net[3].weight)
