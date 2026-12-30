"""D243: what the reviewers of round 1 found outside the inputs: one test each."""
import os

import numpy as np
import pytest
import torch

os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
from allen_bot import menu as M, preflight, submission_v2 as S
from allen_bot.policy import AllenPolicy, arch_from_state_dict
from allen_bot.test_clocks import wild
from allen_bot.test_maptruth import new_sim, pool_env


@pytest.mark.parametrize("two", (False, True))
def test_a_net_without_the_past_keeps_the_rules_of_the_menu(monkeypatch, tmp_path, two):
    """--no-history hides old frames from the net, not from the rules that say which moves are open: training, match bot and quick exam agree on both."""
    from allen_bot import quickexam as Q
    new_sim(); e = pool_env(monkeypatch, True, n=8); torch.manual_seed(2); r = np.random.default_rng(0)
    p = AllenPolicy(obs_dim=e.obs_dim, menu=True, rel=True, true=True, two_step=two, keep=True, lock=True); p.set_options(hide_history=True); p.eval()
    with torch.no_grad():
        for h in p.actor_heads: h.weight.normal_(std=.3)
    torch.save(p.state_dict(), tmp_path / "a.pt"); S.export(str(tmp_path / "a.pt"), str(tmp_path / "a.npz")); b, q = S.AllenBotV2(tmp_path / "a.npz"), Q.Net(str(tmp_path / "a.npz"), True); shut = 0
    for t in range(80):
        x = np.array(e.learner_obs())
        with torch.no_grad(): want = p.actor_logits(torch.from_numpy(x))[0].numpy()
        exam = q.logits(x, None)[0]; match = np.stack([np.asarray(b.logits_from_features(y)[0]) for y in x]); opened = M.open_moves(x, True, False, np) if not two else want > -1e6
        for got in (exam, match):
            np.testing.assert_array_equal(got > -1e6, want > -1e6); np.testing.assert_allclose(np.where(want > -1e6, got, 0), np.where(want > -1e6, want, 0), atol=2e-3)
        shut += int((want <= -1e6).sum()); e.step(wild(x, r)); e.pop_infos()
    assert shut > 1000


def test_how_wide_an_answer_is():
    from allen_bot.cardplay import widths
    from allen_bot.test_quickexam import FULL
    for two in (False, True):
        p = AllenPolicy(obs_dim=FULL, menu=True, rel=True, true=True, two_step=two, lstm=8).eval()
        with torch.no_grad(): assert widths(p) == [x.shape[1] for x in p.step(torch.zeros(2, FULL), torch.zeros(2, 2, 8))[0]]


def test_the_gate_plays_with_the_inputs_of_the_run():
    from allen_bot.test_quickexam import FULL
    sd = AllenPolicy(obs_dim=FULL, menu=True, rel=True, true=True, seat=True, lstm=8).state_dict(); run = "--menu --rel-inputs --true-inputs --map-truth --stick-lock --lstm 8 --path-feats".split()
    new, odd = preflight.dressed(sd, run); a = arch_from_state_dict(new); assert odd == [] and a["map"] and a["lock"] and a["true"] and not a["seat"] and not a["clock"]
    AllenPolicy.from_checkpoint(new, obs_dim=FULL); assert preflight.dressed(sd, run + ["--two-step"])[1] == ["--two-step"] and preflight.dressed(sd, run[:-3])[1] == ["--lstm"]


def test_the_gate_is_played_again_when_something_changed(tmp_path, monkeypatch):
    net = tmp_path / "n.pt"; net.write_bytes(b"1"); a = preflight.gate_key(str(net), "rooms"); assert a == preflight.gate_key(str(net), "rooms")
    monkeypatch.setenv("ALLEN_BIAS_DIR", "9"); assert preflight.gate_key(str(net), "rooms") != a


def test_no_win_is_not_a_certain_zero():
    from allen_bot import field_eval, gate
    assert .02 < gate._ci(0., 48) < .1 and abs(gate._ci(0., 48) - gate._ci(1., 48)) < 1e-9 and abs(gate._ci(.5, 1000) - 1.96 * .5 / 1000 ** .5) < 1e-3 and field_eval._ci is gate._ci


def test_a_walk_is_judged_against_the_rows_that_count():
    from allen_bot.goals import walk_advantage
    r = torch.Generator().manual_seed(1); pay, end = torch.randn(16, 4, generator=r), torch.rand(16, 4, generator=r) < .1; live = torch.rand(16, 4, generator=r) < .6; pay[~live] = 5.
    assert abs(float(walk_advantage(pay, end, live=live)[live].mean())) < 1e-5 < .1 < abs(float(walk_advantage(pay, end)[live].mean()))


def test_a_parry_is_not_a_swing_he_makes():
    from allen_bot import foresee as Q
    f = np.zeros((Q.H + 6, 2, Q.N_FACTS), np.float32); f[..., 10] = f[..., 12] = 1.; f[0, :, 11] = 1.
    for t in range(3, len(f)): f[t, 0, 6] = max(1.17 - .05 * (t - 3), 0); f[t, 1, 6] = max(.97 - .05 * (t - 3), 0)  # .. his clock jumps: a parry, a swing
    f[:3, 0, 6] = .6, .55, .5; yes, ok, *_ = Q.answers(f); assert ok[0, :, 0].all() and yes[0, :, 0].tolist() == [0., 1.]
