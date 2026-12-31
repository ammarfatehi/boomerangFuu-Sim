"""D243: what the reviewers of round 1 found outside the inputs: one test each."""
import json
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
    held, odd = preflight.dressed(sd, run + ["--move-hold", "8"]); assert odd == [] and AllenPolicy.from_checkpoint(held, obs_dim=FULL).hold == 8 and AllenPolicy.from_checkpoint(new, obs_dim=FULL).hold == 1
    AllenPolicy.from_checkpoint(new, obs_dim=FULL); assert preflight.dressed(sd, run + ["--two-step"])[1] == ["--two-step"] and preflight.dressed(sd, run[:-3])[1] == ["--lstm"]
    # D264: --push-input became the default, the oldest practice net has no menu to go with it, and the check before every run from scratch broke for hours with nothing but a line in a file
    plain = {k: v for k, v in AllenPolicy(obs_dim=FULL, true=True).state_dict().items()}; out, odd = preflight.dressed(plain, run + ["--push-input"])
    assert "--push-input" in odd and not {"actor_enc.push_input", "actor_enc.lock"} & set(out); assert "actor_enc.push_input" in preflight.dressed(sd, run + ["--push-input"])[0]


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
    for t in range(3, len(f)): f[t, 0, 6] = max(1.17 - .05 * (t - 3), 0); f[t, 1, 6] = max(.97 - .05 * (t - 3), 0)  # .. his clock jumps: a parry in the middle of a swing (it is over .69 then), a swing
    f[:3, 0, 6] = .85, .8, .75; yes, ok, *_ = Q.answers(f); assert ok[0, :, 0].all() and yes[0, :, 0].tolist() == [0., 1.]


# ---- round 2
def _infos():
    from allen_bot.env import load_world
    from training.map_info import build_map_info
    const, jsons, _ = load_world(); return [build_map_info(json.loads(j), json.loads(const)) for j in jsons]


def test_a_lever_that_was_hit_is_done_without_the_pay():
    """A match never calls pay(): the place must be given up in refresh()."""
    from allen_bot import goals as G
    infos = _infos(); a = next(i for i, m in enumerate(infos) if m.get("switches")); g = G.Goals([infos[a]], 1); wh, mid = np.array([infos[a]["size"]], np.float32), np.array([infos[a]["center"]], np.float32)
    x, side, n = np.zeros((1, 800), np.float32), np.array([[-1, -1, 1, 1, 0, 0]], np.float32), len(infos[a]["switches"]); s = infos[a]["switches"][0]; x[0, :2] = (np.array([s["x"], s["y"]]) - mid[0]) / wh[0] * 2  # he stands at it
    from allen_bot.mapgrid import MapGrid
    home = MapGrid(infos).dyn_from_map_state(a, None)[0][None]; dyn = lambda cd: (home, np.full((1, n), cd, np.float32), np.zeros((1, max(1, len(infos[a].get("props", [])))), np.float32))
    g.refresh(np.zeros(1, int), x, wh, mid, side, dyn(0.), np.ones(1, bool)); assert g.ok[0, G.LEVER]; g.choose(np.array([G.LEVER]))
    g.refresh(np.zeros(1, int), x, wh, mid, side, dyn(0.)); assert g.seen[0] == G.LEVER == g.goal[0] and g.lever[0, G.LEVER] >= 0; g.choose(np.array([G.LEVER])); g.refresh(np.zeros(1, int), x, wh, mid, side, dyn(1.)); assert g.goal[0] == -1 and g.ask[0]


def test_it_makes_no_difference_which_number_the_enemy_has():
    """He stands still, his disc lies out and nothing pulls on it: after SURE_S it is no recall, and stays none. An empty slot carries the id of player 0 and wiped that."""
    from types import SimpleNamespace as NS
    from allen_bot import recall as R
    from allen_bot.seatflip import DISC, OPP, OPP_W
    told = {}
    for his in (0, 1):
        o = np.zeros((1, 277), np.float32); o[0, 14] = 1 - his; o[0, OPP:OPP + 2] = .3; o[0, OPP + 4] = 1; o[0, OPP + 15] = his; o[0, DISC:DISC + 2] = .2; o[0, DISC + 6] = 1; o[0, DISC + 8] = his
        from allen_bot.features import adapt_obs_277
        raw = adapt_obs_277(o); tr, fix = R.RecallTracker(1, 2 / 60), NS(pull_ok=np.ones((1, 6), bool), pull=np.zeros((1, 6), np.float32)); told[his] = [bool(tr.update(raw, np.zeros(1), np.full((1, 2), 32., np.float32), None, fix)[0, R.REC_ME]) for _ in range(60)]
    assert told[0] == told[1] and any(told[1][:12]) and not any(told[1][12:])


def test_every_match_counts_with_as_many_rounds():
    from allen_bot.gate import fair
    x = [dict(env=e, n=k) for k in range(3) for e in (0, 1, 1)]  # match 1 finishes twice as many
    y = fair(x, 2); assert [i["env"] for i in y].count(0) == [i["env"] for i in y].count(1) == 3 and fair(x, 2, 4) is None and fair(x[1:], 3) is None


def test_a_vote_forgets_with_every_net(monkeypatch):
    from allen_bot import field_eval, submission_v2
    done = []

    class Bot:
        rec = toggle = memory = None
        def __init__(self, weights_path, **k): self.w = weights_path
        def logits_from_features(self, f): return []
        def reset(self, *a, **k): done.append(self.w)
    monkeypatch.setattr(submission_v2, "AllenBotV2", Bot); b = field_eval._make("a.npz+b.npz", 0, False); b.reset(); assert sorted(done) == ["a.npz", "b.npz"]


def test_a_wall_without_a_number_is_no_crash():
    from allen_bot.mapgrid import MapGrid
    g = MapGrid(_infos()); np.testing.assert_array_equal(g.dyn_from_map_state(0, {"moving_walls": [{"wall_index": None, "x": 1., "y": 1.}]})[0], g.mw_home[0])


def _pay(menu: bool, **kw):
    from allen_bot.env import AllenVecEnv
    from allen_bot.menu import MOVES
    new_sim(); e = AllenVecEnv(num_envs=24, learner_seats=1, active_players=2, seed=3, obs_version=2, oob_feats=True, path_feats=True, grid_feats=True, recall_feats=True, true_inputs=menu, menu=menu, opp_mix=(1, 0, 0), **kw); r = np.random.default_rng(0)
    return e, r, [i for i, m in enumerate(MOVES) if m[0] == "dash"]


@pytest.mark.parametrize("menu", (True, False))
def test_a_dash_costs_what_it_says(menu):
    """A move of the menu presses from its second tick on: --dash-cost looked at the first."""
    paid = {}
    for cost in (0., .5):
        e, r, dash = _pay(menu, dash_cost=cost); total, n = 0., 0
        for t in range(60):
            a = np.zeros((24, 4), np.int64); now = r.random(24) < .3
            if menu: a[:, 0] = np.where(now, dash[0], 0)
            else: a[:, 2] = now
            up = e.alive[:, 0].copy(); total += float(e.step(a)[1][up].sum()); n += int((now & up).sum()); e.pop_infos()
        paid[cost] = total, n
    assert paid[0.][1] == paid[.5][1] > 100 and abs(paid[0.][0] - paid[.5][0] - .5 * paid[.5][1]) < .01, paid


def test_a_dead_enemy_is_not_near():
    from allen_bot.env import AllenVecEnv
    q = AllenVecEnv(num_envs=2, learner_seats=1, active_players=3, seed=3, obs_version=2, opp_mix=(1, 0, 0)); q.bias = {"near": 1.}; o = np.zeros_like(q.obs); o[:, 0, 0] = .1; o[:, 2, 0] = .9
    up = np.zeros((2, o.shape[1]), bool); up[:, [0, 2]] = True; up[1, 1] = True; got = q._bias_pay(np.zeros((2, o.shape[1], 16)), o, up, np.ones((2, 1), bool), np.ones(2, bool), np.full((2, 2), 40., np.float32), np.zeros(2, bool))
    assert got[0, 0] == 0 and got[1, 0] > 0  # the dead one's row is zeros, the middle of the map: 2 from me


def test_sudden_death_is_reported_whoever_died_first():
    from allen_bot.env import AllenVecEnv
    for fast in ("1", "0"):
        os.environ["ALLEN_FAST_TICK"] = fast
        try: e = AllenVecEnv(num_envs=48, learner_seats=1, active_players=4, seed=4, obs_version=2, oob_feats=True, path_feats=True, grid_feats=True, opp_mix=(1, 0, 0), sd_curriculum=(1., 3., 3.)); r = np.random.default_rng(1); early = late = 0
        finally: os.environ.pop("ALLEN_FAST_TICK")
        assert (e.fast_tick is not None) == (fast == "1")
        for t in range(700):
            e.step(np.stack([r.integers(0, 17, 48), r.integers(0, 2, 48), r.random(48) < .1, r.random(48) < .2], -1).astype(np.int64))
            for i in e.pop_infos():
                if i["ticks"] > 3 * 60 + 30: late += 1; assert i["reached_sd"] == 1, (fast, i)
                early += i["ticks"] < 3 * 60 - 5 and i["reached_sd"] == 0
        assert late > 20, (late, early)


def test_the_copies_meet_other_dice(monkeypatch):
    from allen_bot import rewind
    from allen_bot.snapshot import pool_member
    e = pool_env(monkeypatch, True, n=4, nets=(pool_member("aimbot:0.5"),)); was = [b.rng.bit_generator.state for b in e.aimbots]; rewind.dice(e, 5); now = [b.rng.bit_generator.state for b in e.aimbots]; assert all(a != b for a, b in zip(was, now))
