"""D243: the learner itself: train_ppo.main() on the CPU with one worker as a thread. What it takes for the chance of a move is what the worker drew it with, also with --overlap and
after a restart; the evaluation; and flags that do not go together."""
import importlib
import json
import multiprocessing as mp
import sys
import threading
import time

import numpy as np
import pytest
import torch

N, T = 6, 16
RECIPE = "--two-step --hold --map-truth --true-critic --dash-clock --lr 1e-3 --mid-starts 0.6 --mid-mix 1 0 0 --mid-lag 0.5 2 --mid-temp 2 --mid-temp-lag 4"


class Stop(Exception):
    pass


@pytest.fixture
def trainer(monkeypatch):
    """-> (run(folder, updates, extra flags, stop after so many, go on where it stopped), what the workers drew with, what the updates got)"""
    from allen_bot import lstm, parallel_env as PE, policy as PO
    from allen_bot.speedtest import launch
    TP = importlib.import_module("allen_bot.train_ppo"); drawn, got = [], []
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square")

    class Thread:
        Pipe = staticmethod(mp.Pipe)
        Process = staticmethod(lambda target, args, daemon: threading.Thread(target=target, args=args, daemon=True))

    class One(PE.ParallelAllenEnv):
        def __init__(self, workers, num_envs, **k): super().__init__(workers=1, num_envs=num_envs, **k)

    core, draw, update = lstm.Core.__init__, PO.draw, TP.ppo_update

    def loud(self, h, w): core(self, h, w); torch.nn.init.normal_(self.out.weight, std=.5)  # a memory that counts from the start

    def listen(lg): a = draw(lg); drawn.append(([x.clone() for x in lg], a.copy())); return a

    def see(policy, ao, co, obs, act, logp, *a, **k):
        got.append((act.clone(), logp.clone())); out = update(policy, ao, co, obs, act, logp, *a, **k); see.kl.append(abs(out["approx_kl"]))
        if see.stop and len(got) >= see.stop: raise Stop
        return out
    see.kl = []

    for o, k, v in ((PE, "ParallelAllenEnv", One), (PE, "mp", type("M", (), {"get_context": staticmethod(lambda _: Thread)})), (lstm.Core, "__init__", loud), (PO, "draw", listen), (TP, "ppo_update", see)):
        monkeypatch.setattr(o, k, v)

    def run(folder, updates, extra="", stop=None, again=False, plain=False, alone=False):
        see.stop = stop and len(got) + stop
        argv = launch("K2", str(folder), N, 214, ["--save-play", "none", "--device", "cpu", *RECIPE.split(), *extra.split()], 2, updates * T * N)
        i, j = argv.index("--pool-ckpts"), argv.index("--pool-weights")
        argv = argv[:i] + ["--pool-ckpts", "mickbot", "juker", "aimbot:1.0", "--pool-weights", "1", "1", "1"] + argv[j + 8:]
        argv[argv.index("--lstm-context") + 1] = "48"
        if plain:  # five buttons, no memory
            for f, n in (("--menu", 0), ("--rel-inputs", 0), ("--stick-lock", 0), ("--two-step", 0), ("--hold", 0), ("--lstm", 1), ("--lstm-context", 1), ("--foresee", 1)): i = argv.index(f); del argv[i:i + 1 + n]
        if alone:  # no workers: the trainer plays itself, and that needs a net without memory
            argv[argv.index("--workers") + 1] = "1"
            for f in ("--lstm", "--lstm-context", "--foresee"): i = argv.index(f); del argv[i:i + 2]
        if again: argv.remove("--no-resume")
        monkeypatch.setattr(sys, "argv", ["train_ppo", *argv])
        try: TP.main()
        except Stop: time.sleep(2)  # a worker that plays ahead finishes its rollout
    return run, drawn, got, TP, monkeypatch


def gaps(drawn, got):
    from allen_bot.policy import joint_logp_entropy
    out = []
    for u, (act, logp) in enumerate(got):
        for t in range(T):
            lg, a = drawn[u * T + t]; np.testing.assert_array_equal(a, act[t].numpy())
            out.append(float((joint_logp_entropy([torch.distributions.Categorical(logits=x) for x in lg], torch.from_numpy(a))[0] - logp[t]).abs().max()))
    return max(out)


@pytest.mark.parametrize("overlap", ("", "--overlap"))
def test_it_learns_from_what_was_played(trainer, tmp_path, overlap):
    run, drawn, got, *_ = trainer
    run(tmp_path, 9, overlap + " --resume-every-steps 192", stop=4, again=True); assert len(got) == 4 and gaps(drawn, got) < 1e-4
    drawn.clear(); got.clear(); run(tmp_path, 9, overlap + " --resume-every-steps 192", stop=2, again=True)
    assert len(got) == 2 and gaps(drawn, got) < 1e-4  # after a restart too, from the first rollout on
    steps = [json.loads(x)["step"] for x in open(tmp_path / "metrics.jsonl")]; assert steps == sorted(set(steps)), steps  # and no update stands in the log twice


@pytest.mark.parametrize("extra", ("", "--overlap"))
def test_a_net_that_stays_as_it_is_has_not_moved(trainer, tmp_path, extra):
    """Learning rate 0: the KL that steers the learning rate and ends an update early is 0, whatever temperature the moves were drawn at."""
    run, *_, TP, _m = trainer; run(tmp_path, 8, extra + " --lr 0 --lr-min 0 --lr-max 0"); assert len(TP.ppo_update.kl) == 8 and max(TP.ppo_update.kl) < 1e-6


def test_an_evaluation_it_does_well_in(trainer, tmp_path):
    run, drawn, got, TP, mp_ = trainer; mp_.setattr(TP, "evaluate_vs", lambda *a, **k: {"episodes": 1, "win_per_seat": .4, "kills_per_seat": 0.})
    run(tmp_path, 4, "--eval-every-steps 96", plain=True); assert len(got) == 4


@pytest.mark.parametrize("flags, why", (("--eval-every-steps 96", "evaluations"), ("--ent-buttons .1", "--ent-buttons"), ("--route-bc .1", "--route-bc")))
def test_what_a_menu_net_cannot_do_is_refused(trainer, tmp_path, flags, why):
    run, _, got, *_ = trainer
    with pytest.raises(SystemExit, match=why): run(tmp_path, 2, flags)
    assert not got


def test_a_slowed_enemy_does_not_go_with_starts_midway(trainer, tmp_path):
    run, _, got, *_ = trainer
    with pytest.raises(SystemExit, match="opp-ramp"): run(tmp_path, 2, "--opp-ramp 1000")
    assert not got


def test_pay_after_a_death_is_learned_from(trainer, tmp_path):
    """D68: what comes in once a seat is dead goes to its last live row, also on the way from the workers to the update."""
    from allen_bot import parallel_env as PE
    run, _, got, TP, mp_ = trainer; old, late, seen = PE.ParallelAllenEnv.finish_rollout, [], []

    def finish(self):
        roll, s = old(self); m = roll["mask"]; m[5:8, 0] = False; r = np.zeros_like(roll["rew"]); at = np.argwhere(m[:-1] & ~m[1:]); r[at[:, 0] + 1, at[:, 1]] = 7.; roll["rew"][:] = r; late.append((at, m.copy())); return roll, s
    gae = TP.compute_masked_gae
    def look(rews, *a, **k): seen.append(rews.clone().cpu().numpy()); return gae(rews, *a, **k)
    mp_.setattr(PE.ParallelAllenEnv, "finish_rollout", finish); mp_.setattr(TP, "compute_masked_gae", look); run(tmp_path, 3)  # seat 0 is dead for three looks in every rollout: by itself it seldom happens in a few updates
    n = 0
    for (at, m), r in zip(late, seen): n += len(at); assert (r[at[:, 0], at[:, 1]] == 7).all() and not r[~m].any()
    assert n > 0


def test_a_menu_net_without_rollout_workers(trainer, tmp_path):
    """The log line asked the workers' buffers, which are not there (D243)."""
    run, *_ = trainer; run(tmp_path, 3, alone=True); rows = [json.loads(x) for x in open(tmp_path / "metrics.jsonl")]
    assert rows and all(0 <= r["menu/one"] <= 1 for r in rows)


def test_foresee_needs_half_a_second(trainer, tmp_path):
    run, *_ = trainer
    with pytest.raises(SystemExit, match="num-steps"): run(tmp_path, 2, "--num-steps 12")


def test_where_a_life_ends_and_where_a_round_begins(trainer, tmp_path):
    """On the way from the worker to the update: a life ends with the death, also while the round goes on; and every new round is a fresh one with an empty memory, also one that is played on from a saved moment."""
    from allen_bot import parallel_env as PE
    from allen_bot.env import AllenVecEnv
    run, _, got, TP, mp_ = trainer; old, rolls, ends, midway = PE.ParallelAllenEnv.finish_rollout, [], [], []; step = AllenVecEnv.step

    def finish(self):
        roll, s = old(self); played = {k: roll[k].copy() for k in ("end", "fresh")}; roll["term"][4, 0], roll["end"][4, 0] = True, False; rolls.append({**played, "term": roll["term"].copy()}); return roll, s
    gae = TP.compute_masked_gae
    def look(rews, vals, terms, *a, **k): ends.append(terms.clone().cpu().numpy()); return gae(rews, vals, terms, *a, **k)
    def stepped(self, *a): out = step(self, *a); midway.append(int((self.ended & (self.start_tick > 0)).sum())); return out
    mp_.setattr(PE.ParallelAllenEnv, "finish_rollout", finish); mp_.setattr(TP, "compute_masked_gae", look); mp_.setattr(AllenVecEnv, "step", stepped); run(tmp_path, 40)
    assert sum(midway) > 0 and len(rolls) == len(ends)
    for x, y in zip(rolls, ends): np.testing.assert_array_equal(x["term"], y); np.testing.assert_array_equal(x["fresh"][1:], x["end"][:-1])
    for x, y in zip(rolls, rolls[1:]): np.testing.assert_array_equal(y["fresh"][0], x["end"][-1])
