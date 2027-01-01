"""Two copies of a bot come out as the same, two different ones as far apart as they are, in spite of the luck"""
import json

import numpy as np

from allen_bot import twins as T


def test_every_pair_once():
    for n in (2, 5, 8, 75):
        p = [tuple(sorted((i, j))) for i in range(n) for j in T.foes(n, i)]
        assert len(p) == len(set(p)) == n * (n - 1) // 2


def test_same_and_different(tmp_path):
    rng = np.random.default_rng(3)
    n = 60
    skill, plane = rng.normal(0, .6, n), rng.normal(0, .8, (n, 2))
    skill[1], plane[1] = skill[0], plane[0]  # the same bot
    skill[3], plane[3] = skill[2], -plane[2]  # as strong, beats others
    x = skill[:, None] - skill[None] + plane[:, :1] * plane[None, :, 1] - plane[:, 1:] * plane[None, :, 0]
    p = 1 / (1 + np.exp(-x))
    f = []
    for k in range(2):
        rows = [dict(a=f"b{i}", b=f"b{j}", rounds=60, won=int(rng.binomial(60, p[i, j])), drawn=0) for i in range(n) for j in T.foes(n, i)]
        f.append(tmp_path / f"{k}.json")
        f[-1].write_text(json.dumps(dict(names=[f"b{i}" for i in range(n)], rows=rows)))
    (N, a), (_, b) = T.table(f[0]), T.table(f[1])
    M, S = T.apart(a, b)
    true = 100 * np.sqrt(np.mean((p[2] - p[3])[[k for k in range(n) if k not in (2, 3)]] ** 2))
    assert abs(M[0, 1]) < 4 and abs(M[2, 3] - true) < 3 and true > 8 and np.isnan(a[5, 5]) and abs(a[5, 9] + a[9, 5] - 100) < 1e-9
    naive = np.sqrt(np.nanmean((a[0] - a[1]) ** 2))
    assert naive > 7  # luck alone, without the second run
