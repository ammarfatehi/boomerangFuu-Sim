"""The critic in a thread on the processor (beside.py) learns what it learns on the graphics chip, and its rewritten layers are torch's."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from allen_bot import beside as by
from allen_bot.lstm import Replay
from allen_bot.menu import MENU_NVEC
from allen_bot.policy import REC_W, TOTAL_FEAT_DIM_PATH, AllenPolicy, GridEncoder, joint_logp_entropy
from allen_bot.privileged import PRIV_TOTAL_DIM
from allen_bot.train_ppo import make_actor_opt, ppo_update

MPS = torch.backends.mps.is_available()
mps = pytest.mark.skipif(not MPS, reason="Apple's graphics chip")
T, B, W = 16, 48, 16


def near(a, b, tol):
    assert a.shape == b.shape and float((a - b).abs().max()) <= tol * float(b.abs().max()), f"{float((a - b).abs().max() / b.abs().max()):.1e}"


@pytest.mark.parametrize("shape", [(40, 768), (40, 12, 64)])
def test_gelu(shape):
    torch.manual_seed(1)
    x = (torch.randn(shape, dtype=torch.float64) * 4).requires_grad_()
    g = torch.randn(shape, dtype=torch.float64)
    a, b = by.Gelu()(x), nn.GELU()(x)
    near(a, b, 1e-9), near(torch.autograd.grad(a, x, g)[0], torch.autograd.grad(b, x, g)[0], 1e-9)


@pytest.mark.parametrize("small", [True, False])
def test_pictures(small):
    torch.manual_seed(2)
    a = GridEncoder(small=small).double()
    b = GridEncoder(small=small).double()
    b.load_state_dict(a.state_dict())
    names = list(b.state_dict())
    by.quick(nn.Sequential(b))
    assert b.quick and not a.quick and list(b.state_dict()) == names, "its weights keep their names"
    x = (torch.rand(30, 5 * (15 * 15 + 11 * 11), dtype=torch.float64) < 0.3) * torch.rand(30, 5 * (15 * 15 + 11 * 11), dtype=torch.float64)
    ya, yb = a(x), b(x)
    near(yb, ya, 1e-12)
    g = torch.randn_like(ya)
    ya.backward(g), yb.backward(g)
    for p, q in zip(a.parameters(), b.parameters()):
        assert p.grad.abs().max() > 0
        near(q.grad, p.grad, 1e-12)


def learn(dev: str, beside: bool, n: int = 3, seed: int = 3):
    """n updates on made-up rollouts -> the policy, the critic's optimizer, the numbers of every update"""
    torch.distributions.Distribution.set_default_validate_args(False)
    torch.manual_seed(seed), np.random.seed(seed)
    g = np.random.default_rng(seed)
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, critic_priv_dim=PRIV_TOTAL_DIM, critic_grid="small", lstm=W, menu=True).to(dev)
    start = {k: v.detach().cpu().clone() for k, v in p.state_dict().items()}
    ao, co = make_actor_opt(p, 1e-3, 0.0), torch.optim.Adam(p.critic_parameters(), 1e-3, eps=1e-5)
    rnn, out, c = Replay(p, T, 2 * T, 0.0), [], None
    for k in range(n):
        if beside and k == 1:  # the optimizer has a past by then
            c = by.Critic(p, co, T * B, p.obs_dim, 0.5)
            co = c.opt
        obs, priv, last, last_priv = (torch.from_numpy(g.random(s).astype(np.float32)) for s in ((T, B, p.obs_dim), (T, B, PRIV_TOTAL_DIM), (B, p.obs_dim), (B, PRIV_TOTAL_DIM)))
        rnd = lambda *s: torch.from_numpy(g.random(s).astype(np.float32)).to(dev)
        fresh, mask, state = g.random((T, B)) < 0.06, rnd(T, B) > 0.05, rnd(2, B, W)
        rnn.add(obs.to(dev), fresh, state)
        act = torch.stack([torch.from_numpy(g.integers(0, k_, (T, B))) for k_ in MENU_NVEC], -1).to(dev)
        act[..., 0] = rnn.behaviour()[0].argmax(-1).reshape(T, B)
        logp = joint_logp_entropy([torch.distributions.Categorical(logits=x) for x in rnn.behaviour()], act.reshape(T * B, -1))[0].reshape(T, B).detach()
        with torch.no_grad():
            if c is None:
                said = p.get_value(obs.reshape(T * B, -1).to(dev), priv=priv.reshape(T * B, -1).to(dev)).reshape(T, B), p.get_value(last.to(dev), priv=last_priv.to(dev))
            else:
                keep = obs.clone(), priv.clone()
                c.look(*keep, last, last_priv)
                said = c.values()
                [x.fill_(9.0) for x in keep]  # the workers write over theirs
        r = ppo_update(p, ao, co, obs.to(dev), act, logp, rnd(T, B) - 0.5, rnd(T, B), mask, b_priv=priv.to(dev), update_epochs=2, critic_extra_epochs=0, minibatch_size=256,
                       target_kl=0.01, ent_coef=0.003, rnn=rnn, beside=c)
        if "later" in r:
            r.update(r.pop("later").finish())
        out.append({**r, "said": [x.cpu() for x in said]})
    return p, co, out, start


@pytest.mark.parametrize("dev", ["cpu", pytest.param("mps", marks=mps)])
def test_the_same_learning(dev):
    (a, ca, xa, start), (b, cb, xb, _) = learn(dev, False), learn(dev, True)
    a, b = ({k: v.detach().cpu() for k, v in p.state_dict().items()} for p in (a, b))
    flat = lambda d, part: torch.cat([v.double().reshape(-1) for k, v in d.items() if k.startswith(part) and v.is_floating_point()])
    for part, tol in (("critic_", 2e-3), ("actor_", 2e-3 if dev == "mps" else 1e-9)):
        moved = (flat(a, part) - flat(start, part)).norm()
        assert moved > 0 and (flat(a, part) - flat(b, part)).norm() <= tol * moved, part
    for x, y in zip(xa, xb):
        assert x["v_loss"] > 0 and y["v_loss"] == pytest.approx(x["v_loss"], rel=1e-3) and y["explained_variance"] == pytest.approx(x["explained_variance"], abs=2e-3)
        for s, t in zip(x["said"], y["said"]):
            near(t, s, 1e-3)
    steps = [float(next(iter(c.state_dict()["state"].values()))["step"]) for c in (ca, cb)]
    assert steps[0] == steps[1] == 3 * 2 * -(-sum(1 for _ in range(T * B)) // 256) or steps[0] == steps[1] > 12  # its optimizer went on counting


def test_what_goes_wrong_in_the_thread_is_raised():
    class Bad:
        def __init__(self): self.n = 0

        def step(self, rows):
            self.n += 1
            if self.n == 2:
                raise ValueError("no such row")
            return torch.tensor(1.0)
    c = Bad()
    s = by.Steps(c, torch.zeros(3))
    s.end = lambda losses: {"v_loss": len(losses)}
    for _ in range(4):
        s.append(torch.zeros(1))
    with pytest.raises(ValueError, match="no such row"):
        s.finish()
    assert c.n == 2 and not s.thread.is_alive(), "nothing is learnt after it"


@mps
def test_others_may_still_ask_it():
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, critic_priv_dim=PRIV_TOTAL_DIM, critic_grid="small", lstm=W, menu=True).to("mps")
    o, q = torch.rand(20, p.obs_dim, device="mps"), torch.rand(20, PRIV_TOTAL_DIM, device="mps")
    with torch.no_grad():
        a = p.get_value(o, priv=q)
        by.Critic(p, torch.optim.Adam(p.critic_parameters(), 1e-3), 20, p.obs_dim, 0.5)
        b = p.get_value(o, priv=q)
    assert b.device == o.device and next(p.actor_parameters().__iter__()).device.type == "mps"
    near(b.cpu(), a.cpu(), 1e-4)


@mps
def test_a_training_goes_on_from_a_state_of_either_kind(tmp_path):
    """Saved with the critic on the chip, continued with it on the processor, and back"""
    from allen_bot.speedtest import launch
    U, out = 16 * 8, tmp_path / "A"

    def go(updates: int, way: str) -> str:
        argv = launch("K2", str(out), 8, 214, ["--save-play", "none", "--device", "mps", "--resume-every-steps", str(4 * U), "--stop-at", str(updates * U)], 2, 40 * U)
        i, j = argv.index("--pool-ckpts"), argv.index("--pool-weights")
        argv = argv[:i] + ["--pool-ckpts", "mickbot", "juker"] + argv[j:j + 3] + argv[j + 8:]
        argv[argv.index("--lstm-context") + 1] = "32"
        r = subprocess.run([sys.executable, "-m", "allen_bot.train_ppo", *[x for x in argv if x != "--no-resume"]], capture_output=True, text=True, timeout=200,
                           env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent), "ALLEN_ARENAS": "rooms,maze", "ALLEN_RUST_BOTS": "1", "ALLEN_CRITIC_BESIDE": way})
        assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
        (out / "final.pt").unlink()  # it says that the run is finished: nothing would go on
        assert ("the critic learns on the processor" in r.stdout) == (way == "1")
        return r.stdout
    go(5, "0")
    assert "resume: continuing" in go(10, "1") and "resume: continuing" in go(15, "0")
    rows = [json.loads(x) for x in open(out / "metrics.jsonl")]
    assert [r["step"] for r in rows] == [U * k for k in range(1, 16)] and all(r["loss/v_loss"] > 0 for r in rows)
    assert ["loss/explained_variance" in r for r in rows] == [r["update"] % 5 == 0 or r["update"] == 1 for r in rows]
