"""D210: the early stop on made-up curves shaped like the first five runs."""
from allen_bot.earlystop import M, replay


def _run(points, rounds=None):
    out = []
    for s in range(0, points[-1][0] + 1, 20_000):
        a = max(p for p in points if p[0] <= s); b = min((p for p in points if p[0] >= s), default=a); w = a[1] if a[0] == b[0] else a[1] + (b[1] - a[1]) * (s - a[0]) / (b[0] - a[0])
        out.append({"step": s, "train/win": w, "train/episodes_window": min(400, s // 1000 if rounds is None else rounds * s // M)})
    return out


def test_normal():
    assert replay(_run([(0, .5), (M, .6), (2 * M, .75)]), "normal") is None
    assert replay(_run([(0, .5), (M // 2, .5), (int(1.3 * M), .1)]), "normal").startswith("BAD")       # clearly going down
    assert replay(_run([(0, .5), (M // 2, .3), (2 * M, .3)]), "normal").startswith("BAD")               # low and stays there
    assert replay(_run([(0, .5), (M // 2, .2), (2 * M, .5)]), "normal") is None                         # low but climbing
    assert "stands off" in replay(_run([(0, .5), (2 * M, .5)], rounds=100), "normal")
    spike = _run([(0, .5), (2 * M, .5)]); spike[60]["train/win"] = .43; assert replay(spike, "normal") is None


def test_long_may_fall_first():
    up = _run([(0, .5), (M // 2, .04), (2 * M, .24), (3 * M, .33), (5 * M, .55)]); assert replay(up, "long") is None and replay(up[:60], "long") is None
    assert replay(_run([(0, .5), (M, .08), (3 * M, .09)]), "long").startswith("BAD")
    assert replay(_run([(0, .5), (M, .1), (4 * M, .8)]), "long").startswith("GOOD")


def test_who_still_climbs_gets_a_second_leg():
    from allen_bot.earlystop import rising
    assert rising(_run([(0, .5), (M, .6), (2 * M, .73)]))              # RW_67
    assert not rising(_run([(0, .5), (M, .57), (2 * M, .57)]))         # RW_72: stays where it is
    assert not rising(_run([(0, .5), (M, .3), (2 * M, .45)]))          # climbs, but loses more than it wins
    assert rising(_run([(0, .5), (M, .1), (5 * M, .47), (6 * M, .56)]))  # RW_70
    assert not rising(_run([(0, .5), (2 * M, .8)], rounds=100)) and not rising([])
