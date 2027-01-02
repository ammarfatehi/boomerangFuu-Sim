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
    rows = [dict(run=k, a=f"b{i}", b=f"b{j}", rounds=60, won=int(rng.binomial(60, p[i, j])), drawn=0) for k in range(2) for i in range(n) for j in T.foes(n, i)]
    f = tmp_path / "r.json"
    f.write_text(json.dumps(dict(names=[f"b{i}" for i in range(n)], rows=rows)))
    (N, a), (_, b) = T.table(f, 0), T.table(f, 1)
    M, S = T.apart(a, b)
    true = 100 * np.sqrt(np.mean((p[2] - p[3])[[k for k in range(n) if k not in (2, 3)]] ** 2))
    assert abs(M[0, 1]) < 4 and abs(M[2, 3] - true) < 3 and true > 8 and np.isnan(a[5, 5]) and abs(a[5, 9] + a[9, 5] - 100) < 1e-9
    naive = np.sqrt(np.nanmean((a[0] - a[1]) ** 2))
    assert naive > 7  # luck alone, without the second run


def test_a_few_against_a_panel(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps(dict(names=["A", "B"], rows=[dict(run=k, a=a, b=b, rounds=10, won=w, drawn=2) for k in range(2) for a, b, w in (("A", "X", 7), ("B", "X", 2), ("A", "Y", 3), ("B", "Y", 8))])))
    (N, a), (_, b) = T.table(f, 0), T.table(f, 1)
    M, S = T.apart(a, b)
    assert N == ["A", "B"] and a.shape == (2, 4) and round(M[0, 1]) == 50 and round(S[0, 1]) == 50


def test_goes_on():
    jobs, run = [(f"/x/{a}.pt", [], 1200, s + i, 8) for s in (100, 200) for i, a in enumerate("AB")], {100: 0, 101: 0, 200: 1, 201: 1}
    assert [j[3] for j in T.left(jobs, run, [dict(run=0, a="B"), dict(run=1, a="A")])] == [100, 201]


def test_a_pair_without_rounds(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps(dict(names=["A", "B"], rows=[dict(run=k, a=a, b=b, rounds=0 if (k, a, b) == (1, "A", "Y") else 10, won=0 if b == "Y" else w, drawn=0) for k in range(2) for a, w in (("A", 8), ("B", 5)) for b in "XYZ"])))
    (_, a), (_, b) = T.table(f, 0), T.table(f, 1)
    assert round(T.apart(a, b)[0][0, 1]) == 30  # Y is left out


def test_a_name_or_a_file():
    from pathlib import Path
    assert T.net("N1") == str(Path.home() / ".bfu/league/N1.pt") and T.net("~/x/K5_1.pt") == str(Path.home()) + "/x/K5_1.pt"
