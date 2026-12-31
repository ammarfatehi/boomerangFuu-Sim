"""The match bot on the compiled code (fastbot.py) against itself in numpy: the same rounds, every input, answer and button."""
import pickle

import numpy as np
import pytest
import torch

from allen_bot import bottest, fastbot, fastnet
from allen_bot import submission_v2 as S
from allen_bot.test_quickexam import save  # nets that have learned nothing, but remember and want something
from allen_bot.edges import EDGE_W
from allen_bot.pushes import PUSH_AT
from allen_bot.widen import add_edge, add_push

KINDS = {"recipe": {}, "blocks": dict(res=2), "greedy": {}, "falls": {}, "told": dict(seer=64), "router": dict(keep=False, goals=True, router=True, seer=64), "router_all": dict(keep=False, goals=True, dash=True, router=True, router_lstm=32, seer=64, res=1)}


def with_places(folder, kind: str, seed: int) -> str:
    """Nets with inputs beside the usual ones and an auto router of their own (Speed 13), as test_fastnet makes them"""
    from allen_bot.policy import AllenPolicy
    from allen_bot.recall import DASH_W, GOAL_W
    from allen_bot.test_quickexam import FULL, RECIPE
    kw = {**RECIPE, **KINDS[kind]}
    torch.manual_seed(seed)
    p = AllenPolicy(obs_dim=FULL + DASH_W * kw.get("dash", False) + GOAL_W * kw.get("goals", False), **kw).eval(); e = p.actor_enc; r = e.router if p.router else None
    with torch.no_grad():
        e.core.out.weight.normal_(std=.1), e.seer.sd.fill_(1.0)
        for m, s in ((e.seer.w0, .1), (e.seer.w1, .1), (e.seer.w2, .1), *((h.weight, .3) for h in p.actor_heads), *([(r.head.weight, .3)] if r else []), *([(r.core.out.weight, .1)] if r and r.lstm else []), *((b.b.weight, .05) for b in e.res or [])):
            m.normal_(std=s)
    path = str(folder / f"{kind}.pt")
    torch.save(p.state_dict(), path)
    return path


def make(folder, kind: str, seed: int) -> str:
    pt = with_places(folder, kind, seed) if "seer" in KINDS[kind] else save(folder, kind, seed, **KINDS[kind])
    if kind == "falls":  # told about falling, and it matters to it
        sd = add_edge(add_push(torch.load(pt, weights_only=True)))
        torch.manual_seed(seed)
        torch.nn.init.normal_(sd["actor_enc.trunk.0.weight"][:, -EDGE_W:], std=.2), torch.nn.init.normal_(sd["actor_enc.self_enc.0.weight"][:, PUSH_AT], std=.5)
        torch.save(sd, pt)
    npz = str(folder / f"{kind}.npz")
    S.export(pt, npz)
    return npz


@pytest.fixture(scope="module", autouse=True)
def compiled():
    with pytest.MonkeyPatch.context() as m:
        m.setenv("ALLEN_BOT_NUMPY", "0")
        if not fastbot.available():
            pytest.skip("simulator without the Rust code")
        yield


def bots(npz, monkeypatch, greedy=False):
    new = S.AllenBotV2(npz, greedy=greedy)
    monkeypatch.setenv("ALLEN_BOT_NUMPY", "1")
    old = S.AllenBotV2(npz, greedy=greedy)
    assert new.fast is not None and old.fast is None
    return new, old


@pytest.fixture(scope="module")
def rounds(tmp_path_factory):
    """Rounds of a net against itself on six maps, as its bot saw them"""
    d = tmp_path_factory.mktemp("rounds")
    npz = str(d / "me.npz")
    S.export(save(d, "a", 5), npz)
    bottest.record(npz, str(d / "r.pkl"), 6, 77)
    log = pickle.load(open(d / "r.pkl", "rb"))
    return [dict(r, obs=r["obs"][:240], state=r["state"][:240]) for r in log]


@pytest.mark.parametrize("kind", KINDS)
def test_the_same_inputs_answers_and_buttons(kind, rounds, tmp_path, monkeypatch):
    new, old = bots(make(tmp_path, kind, 9), monkeypatch, kind == "greedy")
    assert new.fast.net is not None and (new.fast.router is not None) == ("router" in kind)
    seen = {}
    acts = {k: bottest.replay(b, rounds, seen.setdefault(k, [])) for k, b in (("new", new), ("old", old))}
    x, y = ([np.stack([s[i] for s in seen[k]]) for i in (0, 1)] for k in ("new", "old"))
    assert len(x[0]) > 300 and np.array_equal(x[0], y[0])  # the bits
    there = y[1] > -1e6
    assert np.array_equal(there, x[1] > -1e6) and np.abs(x[1] - y[1])[there].max() < 2e-4
    assert (np.asarray(acts["new"]) != np.asarray(acts["old"])).any(-1).mean() < .002


def test_a_round_does_not_remember_the_one_before(rounds, tmp_path, monkeypatch):
    new, _ = bots(make(tmp_path, "recipe", 3), monkeypatch, True)
    first = np.asarray(bottest.replay(new, rounds[:1]))
    bottest.replay(new, rounds[1:4])
    assert np.array_equal(np.asarray(bottest.replay(new, rounds[:1])), first)


def test_an_old_net_plays_with_the_part_that_is_there(rounds, tmp_path, monkeypatch):
    """No menu, no memory: its net stays numpy, its buttons are the same"""
    npz = str(tmp_path / "old.npz")
    S.export(save(tmp_path, "old", 4), npz)
    new, old = bots(npz, monkeypatch, True)
    assert new.fast.net is None
    a, b = (np.asarray(bottest.replay(x, rounds[:3])) for x in (new, old))
    assert np.array_equal(a, b)
