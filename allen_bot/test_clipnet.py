"""The rules that name a kill, on made-up clips; that turning takes out place, direction and side; and the group scores."""
import numpy as np

from allen_bot.clipgroups import CH, TICKS
from allen_bot.clipnet import C, KINDS, ari, catches, facts, nmi, turned


def clip(path=None, throw=60, clash=None, slash=False, back=False):
    x = np.zeros((TICKS, len(CH)), np.float32); x[:, C["me_x"]] = -4; x[:, C["me_armed"]] = x[:, C["he_armed"]] = 1
    if path is not None:
        t = np.arange(throw, TICKS); x[t, C["medisc_fly"]] = 1; x[t, C["me_armed"]] = 0; x[t, C["medisc_x"]], x[t, C["medisc_y"]] = np.array([path((s - throw) / (TICKS - 1 - throw)) for s in t]).T; x[t, C["medisc_back"]] = back
    if clash is not None: x[clash:, C["me_stun"]] = x[clash:, C["he_stun"]] = 1
    if slash: x[-3:, C["me_slash"]] = 1
    return x


STRAIGHT, BANK = (lambda s: (-4 + 4 * s, 0)), (lambda s: (-4 + 14 * s, 0) if s < .5 else (3 - 6 * (s - .5), 0))


def test_facts():
    X = np.stack([clip(slash=True), clip(STRAIGHT), clip(BANK, throw=60, clash=63), clip(BANK, throw=60), clip(STRAIGHT, back=True), clip(BANK, throw=50, clash=63)]); kind, trick, stunned, since = facts(X)
    assert [KINDS[k] for k in kind] == ["slash", "disc straight", "disc after a bounce", "disc after a bounce", "disc called back", "disc after a bounce"]
    assert trick.tolist() == [False, False, True, False, False, False] and stunned.tolist() == [False, False, True, False, False, True] and since[1] == 30


def test_a_bounce_with_a_tick_of_rest_counts_once_it_moves_on():
    x = clip(BANK, throw=60); i = [C["medisc_x"], C["medisc_y"]]; x[75:, i] = x[74:-1, i]; assert KINDS[facts(x[None])[0][0]] == "disc after a bounce"


def test_place_direction_and_side_are_gone():
    rng = np.random.default_rng(1); a = clip(BANK, clash=63); a[:, C["me_y"]] = np.linspace(2, 0, TICKS); a[:, C["he_y"]] = np.linspace(1, 0, TICKS); r, s = 1.1, np.array([5.0, -3.0]); b = a.copy(); c = a.copy()
    for w in ("me", "he", "medisc"):
        i = [C[w + "_x"], C[w + "_y"]]; p = a[:, i]; b[:, i] = p @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]]) + s; c[:, i] = p * [1, -1]
    T, part = turned(np.stack([a, b, c])); assert T.shape == (3, 45, 24) == (3, 45, len(part)) and np.allclose(T[0], T[1], atol=1e-3) and np.allclose(T[0], T[2], atol=1e-3)


def test_scores():
    rng = np.random.default_rng(0); a = rng.integers(0, 5, 4000); b = (a + 2) % 5; assert ari(a, b) > .999 and nmi(a, b) > .999 and abs(ari(a, rng.permutation(a))) < .01 and nmi(a, rng.permutation(a)) < .01
    t = np.zeros(4000, bool); t[np.flatnonzero(a == 3)[:40]] = True; j, share, times = catches(a, t); assert j == 3 and share == 1 and times > 4


def test_density_finds_how_many_and_leaves_out_what_fits_nowhere():
    from allen_bot.density import hdbscan
    rng = np.random.default_rng(2); c = rng.normal(size=(4, 10)) * 4; n = (500, 300, 120, 60); a = np.concatenate([np.full(m, i) for i, m in enumerate(n)] + [np.full(150, 9)]); z = np.concatenate([rng.normal(size=(m, 10)) * s + c[i] for i, (m, s) in enumerate(zip(n, (.5, 1, .4, .6)))] + [rng.uniform(-12, 12, (150, 10))])
    g = hdbscan(z, size=40); assert g.max() == 3 and ari(g[a < 9], a[a < 9]) > .95 and (g[a == 9] == -1).mean() > .9
    t = np.linspace(0, np.pi, 400); moon = np.concatenate([np.stack([np.cos(t), np.sin(t)], 1), np.stack([1 - np.cos(t), .5 - np.sin(t)], 1)]) + rng.normal(size=(800, 2)) * .05; g = hdbscan(moon, size=40); assert g.max() == 1 and ari(g, np.repeat([0, 1], 400)) > .95


def test_density_finds_nothing_in_one_even_cloud():
    from allen_bot.density import hdbscan
    g = hdbscan(np.random.default_rng(3).normal(size=(1200, 10)), size=60); assert (g >= 0).mean() < .5
