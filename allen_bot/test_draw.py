"""policy.draw in Rust (Speed 47): one of the moves by its odds, one die a row. torch rolls one for every move of the table: other numbers, the same odds"""
import numpy as np
import pytest
import torch

from allen_bot import policy

pytestmark = pytest.mark.skipif(policy._draw() is None, reason="a simulator from before Speed 47")


def table(rows, n, seed):
    """Odds of all kinds, hot and cold, some moves shut (-1e9)"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, n, generator=g) * (torch.rand(rows, 1, generator=g) * 12)
    if n > 2:
        shut = torch.rand(x.shape, generator=g) < 0.4
        shut[:, 0] = False
        x = x.masked_fill(shut, -1e9)
    return x


@pytest.mark.parametrize("n", [1, 2, 17, 61, 180])
def test_the_move_the_die_points_at(n):
    """Against the odds of torch added up in double: on a border, in the last digit, a pick may be the neighbour's, one in 50,000 at most"""
    x = table(100_000, n, n)
    torch.manual_seed(5)
    a = policy.draw([x, x[:, :1]])
    torch.manual_seed(5)
    die = torch.rand(len(x), dtype=torch.float64).numpy()
    c = np.cumsum(torch.softmax(x.double(), -1).numpy(), 1)
    b = (c[:, :-1] / c[:, -1:] < die[:, None]).sum(1)
    assert a.dtype == np.int64 and a.shape == (len(x), 2) and (a[:, 1] == 0).all()
    assert (a[:, 0] != b).sum() <= 2
    assert (x.gather(1, torch.from_numpy(a[:, :1])) > -1e8).all()


def test_as_often_as_with_torch(monkeypatch):
    """The same table a million times: how often each move comes, with both and by the odds"""
    x = table(1, 30, 3)[0] * 0.3
    x[x < -1e7] = -1e9
    p = torch.softmax(x.double(), -1).numpy()
    rows = x.expand(1_000_000, 30)
    torch.manual_seed(1)
    share = [np.bincount(policy.draw([rows])[:, 0], minlength=30) / len(rows)]
    monkeypatch.setattr(policy, "_draw", lambda: None)
    share.append(np.bincount(policy.draw([rows])[:, 0], minlength=30) / len(rows))
    for s in share:
        assert (np.abs(s - p) <= 4.5 * np.sqrt(p * (1 - p) / len(rows)) + 1e-9).all()


def test_nonsense_is_not_played():
    for bad in (float("nan"), float("inf")):
        x = torch.zeros(3, 5)
        x[1, 2] = bad
        with pytest.raises(RuntimeError):
            policy.draw([x])
