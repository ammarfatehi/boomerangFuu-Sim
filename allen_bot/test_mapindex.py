"""D308: a bot is told which map it plays on: the right one, the same in training, as a pool opponent, in the quick exam and in a match; whoever has not learned it plays as before."""
import numpy as np
import pytest
import torch

from allen_bot.edges import EDGE_W
from allen_bot.mapindex import INDEX_AT, INDEX_W, MAPS, index_rows
from allen_bot.navigator import NAV_AT, NAV_W
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_index
from allen_bot.test_shield import KW
from allen_bot.test_widen import nets, play
from allen_bot.widen import add_index

HERE = slice(INDEX_AT, INDEX_AT + INDEX_W)


def test_the_list_of_maps_stays_as_it_is():
    """It is in the weights of every net: only ever add to the end, and that makes another input"""
    from allen_bot.features import OPP_FEAT_DIM, OPP_SLICE_START
    assert MAPS == ("rooms", "maze", "enclosed", "square", "temple", "pinball") and INDEX_AT == NAV_AT + NAV_W
    assert (INDEX_AT - OPP_SLICE_START) // OPP_FEAT_DIM == (INDEX_AT + INDEX_W - 1 - OPP_SLICE_START) // OPP_FEAT_DIM == 3  # all in the slot that is empty in a duel
    assert index_rows([{"arena_id": "maze"}, {"arena_id": "volcano"}, {}]).tolist() == [[0, 1, 0, 0, 0, 0], [0] * 6, [0] * 6]


def test_a_taught_net_plays_as_before_until_it_learns():
    a, _, obs, priv = nets(); sd = a.state_dict(); w = add_index(sd); assert ckpt_has_index(w) and arch_from_state_dict(w)["index"] and not ckpt_has_index(sd)
    b = AllenPolicy.from_checkpoint(w, obs_dim=obs, critic_priv_dim=priv).eval(); b.load_state_dict(w, strict=True); X = torch.randn(8, 6, obs); X[..., NAV_AT - 1 - EDGE_W] = 0; Y = X.clone(); Y[..., HERE] = 1  # he is not there, as in a duel
    with torch.no_grad(): assert torch.allclose(play(a, X, 16), play(b, X, 16), atol=1e-5) and torch.equal(play(b, X, 16), play(b, Y, 16))
    L = play(b, Y, 16); L[L > -1e6].pow(2).mean().backward(); assert b.actor_enc.trunk[0].weight.grad[:, -INDEX_W:].abs().max(0).values.min() > 0
    with pytest.raises(ValueError): add_index(w)


def test_training_and_the_pool_are_told_the_right_map(monkeypatch):
    """Also after the map changed; the opponent without the input gets 0; and nothing else changes for anybody"""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square"); from allen_bot.env import AllenVecEnv; from allen_bot.snapshot import SnapshotPool
    envs = [AllenVecEnv(num_envs=32, map_input=t, **KW) for t in (True, False)]; env = envs[0]; arch = dict(obs_dim=env.obs_dim, menu=True, rel=True, true=True, lstm=16)
    torch.manual_seed(1); told = AllenPolicy(index=True, **arch); plain = AllenPolicy(**arch)
    for e in envs:
        torch.manual_seed(5); e.pool, e.snapshot_prob = SnapshotPool(None, "cpu", seed=1), 1.; e.pool.add_net(told); e.pool.add_net(plain)
        for i in range(32): e._draw_opponents(i)
        e._refresh_features(np.ones(e.num_agents, bool))
    heard, was = [], env.pool._true_inputs

    def listen(env_, feat, own, base, raw, ai, tru, reset, *a):
        was(env_, feat, own, base, raw, ai, tru, reset, *a); heard.append((feat.copy(), np.array(ai), env_.snap_idx[:, 1].copy(), tru.copy()))
    env.pool._true_inputs = listen; r = np.random.default_rng(0); keep = np.delete(np.arange(env.obs_dim), np.arange(INDEX_AT, INDEX_AT + INDEX_W)); n, seen = 0, set()
    name = lambda ai: [env.arena_infos[i]["arena_id"] for i in ai]
    for t in range(250):
        o = env.learner_obs(); np.testing.assert_array_equal(o[:, keep], envs[1].learner_obs()[:, keep]); assert not envs[1].learner_obs()[:, HERE].any()
        ai = env.get_arena_indices(); assert (o[:, HERE].sum(1) == 1).all() and [MAPS[k] for k in o[:, HERE].argmax(1)] == name(ai); seen |= {(i, int(a)) for i, a in enumerate(ai)}
        x = np.stack([r.integers(0, 53, 32)] + [np.zeros(32, np.int64)] * 3, -1)
        for e in envs: torch.manual_seed(t); e.step(x); e.pop_infos()
        f, ai, who, tru = heard[-1]; assert not f[tru & (who == 1)][:, HERE].any(); k = tru & (who == 0); n += k.sum()
        assert (f[k][:, HERE].sum(1) == 1).all() and [MAPS[i] for i in f[k][:, HERE].argmax(1)] == name(ai[k])
    assert n > 500 and len(seen) > 40  # many games went on to another map
    with pytest.raises(ValueError): AllenVecEnv(num_envs=4, map_input=True, **{**KW, "menu": False})


@pytest.mark.parametrize("part", range(4))
def test_the_quick_exam_and_a_match_see_the_same(tmp_path, part):
    from allen_bot import submission_v2 as S, testshare
    from allen_bot.test_quickexam import FULL, RECIPE
    who = {}
    for name, seed, on in (("a", 1, dict(index=True)), ("b", 2, dict(index=True, nav=True, edge=True)), ("deaf", 1, {})):
        torch.manual_seed(seed); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, **on}).eval()
        with torch.no_grad():
            torch.nn.init.normal_(p.actor_enc.core.out.weight, std=.1)
            if on: p.actor_enc.trunk[0].weight[:, -INDEX_W:].normal_(std=2.)
            torch.manual_seed(seed + 9)
            for h in p.actor_heads: h.weight.normal_(std=.3)
        torch.save(p.state_dict(), tmp_path / f"{name}.pt"); S.export(str(tmp_path / f"{name}.pt"), str(tmp_path / f"{name}.npz")); who[name] = ("net", str(tmp_path / f"{name}.npz"), False)
    testshare.as_before("mapindex", part, 4, who)


def test_the_match_bot_hears_the_map_of_the_round(tmp_path, monkeypatch):
    """Two rounds on two maps with the same bot, as in a tournament, with the fast sums and without"""
    from allen_bot import field_eval, submission_v2 as S
    from allen_bot.test_quickexam import FULL, RECIPE
    from tournament.backends import SimBackend
    from bfu_sim.scoring import DeathMatchScore
    torch.manual_seed(1); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, "index": True}).eval(); torch.save(p.state_dict(), tmp_path / "a.pt"); S.export(str(tmp_path / "a.pt"), str(tmp_path / "a.npz"))
    got, was = [], S.AllenBotV2.logits_from_features; monkeypatch.setattr(S.AllenBotV2, "logits_from_features", lambda self, f, *a: (got.append(np.array(f[HERE])), was(self, f, *a))[1])
    be = SimBackend(record_replays=False); bots = [field_eval._make(str(tmp_path / "a.npz"), s, False) for s in (0, 1)]
    for m in ("maze", "rooms"):
        got.clear(); be.play_round(bots, m, 5, scorer=DeathMatchScore(2, 60)); assert got and all(MAPS[g.argmax()] == m and g.sum() == 1 for g in got)


def test_the_checks_see_who_listens(tmp_path, monkeypatch):
    from allen_bot.preflight import GROUPS, ONLY_SAID, input_use, parse_train
    from allen_bot.standard import INPUTS
    from allen_bot.test_quickexam import FULL, RECIPE
    assert "--map-input" in INPUTS and not parse_train(["--map-input"])["inputs"] and "--map-input" in ONLY_SAID and "--map-input" not in GROUPS  # a net that does without is not stopped
    use = []; monkeypatch.setenv("ALLEN_ARENAS", "rooms")
    for std in (0.0, 3.0):
        torch.manual_seed(1); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, "index": True}).eval()
        with torch.no_grad(): p.actor_enc.trunk[0].weight[:, -INDEX_W:].normal_(std=std) if std else p.actor_enc.trunk[0].weight[:, -INDEX_W:].zero_()
        torch.save(p.state_dict(), tmp_path / "a.pt"); use.append(input_use(str(tmp_path / "a.pt"), "--map-input", N=8, steps=40))
    assert use[0] == 0 < use[1]
