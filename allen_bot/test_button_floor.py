"""D115: a dash that is never sampled cannot be brought back by the entropy bonus; the button floor does it."""
import math

import torch

from allen_bot.train_ppo import button_floor


def _p_dash_after(use_floor: bool, start: float = -40.0, steps: int = 1500) -> float:
    x = torch.tensor([[0.0, start]], requires_grad=True)
    opt = torch.optim.SGD([x], lr=1.0)
    for _ in range(steps):
        d = torch.distributions.Categorical(logits=x)
        loss = -0.003 * d.entropy().mean()
        if use_floor:
            loss = loss + 0.02 * button_floor([None, None, x, torch.zeros(1, 2)], 0.01)[0]
        opt.zero_grad()
        loss.backward()
        opt.step()
    return torch.softmax(x, -1)[0, 1].item()


def test_floor_brings_a_dead_button_back_and_entropy_does_not():
    assert _p_dash_after(False) < 1e-15
    assert 0.009 < _p_dash_after(True) < 0.05


def test_floor_is_silent_above_the_floor_and_acts_on_both_sides():
    ok = torch.tensor([[0.0, math.log(0.02 / 0.98)]])
    assert button_floor([None, None, ok, -ok], 0.01)[0].item() == 0.0
    stuck_on = torch.tensor([[0.0, 30.0]])
    loss, low = button_floor([None, None, stuck_on, ok], 0.01)
    assert loss.item() > 20 and low.tolist() == [0.0, 0.0]
