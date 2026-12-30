"""D243: the learner itself: train_ppo.main() on the CPU with one worker as a thread. What it takes for the chance of a move is what the worker drew it with, also with --overlap and
after a restart; the evaluation; and flags that do not go together."""
import importlib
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
        got.append((act.clone(), logp.clone())); out = update(policy, ao, co, obs, act, logp, *a, **k)
        if see.stop and len(got) >= see.stop: raise Stop
        return out

    for o, k, v in ((PE, "ParallelAllenEnv", One), (PE, "mp", type("M", (), {"get_context": staticmethod(lambda _: Thread)})), (lstm.Core, "__init__", loud), (PO, "draw", listen), (TP, "ppo_update", see)):
        monkeypatch.setattr(o, k, v)

    def run(folder, updates, extra="", stop=None, again=False):
        see.stop = stop and len(got) + stop
        argv = launch("K2", str(folder), N, 214, ["--save-play", "none", "--device", "cpu", *RECIPE.split(), *extra.split()], 2, updates * T * N)
        i, j = argv.index("--pool-ckpts"), argv.index("--pool-weights")
        argv = argv[:i] + ["--pool-ckpts", "mickbot", "juker", "aimbot:1.0", "--pool-weights", "1", "1", "1"] + argv[j + 8:]
        argv[argv.index("--lstm-context") + 1] = "48"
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


def test_an_evaluation_it_does_well_in(trainer, tmp_path):
    run, drawn, got, TP, mp_ = trainer; mp_.setattr(TP, "evaluate_vs", lambda *a, **k: {"episodes": 1, "win_per_seat": .4, "kills_per_seat": 0.})
    run(tmp_path, 4, "--eval-every-steps 96"); assert len(got) == 4


def test_a_slowed_enemy_does_not_go_with_starts_midway(trainer, tmp_path):
    run, _, got, *_ = trainer
    with pytest.raises(SystemExit, match="opp-ramp"): run(tmp_path, 2, "--opp-ramp 1000")
    assert not got
