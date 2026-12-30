"""A run that carries on from resume.pt: new rounds, against the mix of opponents that it had reached."""
import json
import sys

import torch

from allen_bot import parallel_env, train_ppo
from allen_bot.speedtest import launch

U = 16 * 8  # decisions in an update


def go(out, monkeypatch, stop: int):
    argv = launch("K2", str(out), 8, 214, ["--save-play", "none", "--device", "cpu", "--pool-live", "--resume-every-steps", str(U), "--stop-at", str(stop * U)], 2, 40 * U)
    i, j = argv.index("--pool-ckpts"), argv.index("--pool-weights")
    argv = argv[:i] + ["--pool-ckpts", "mickbot", "juker"] + argv[j:j + 3] + argv[j + 8:]  # scripted opponents only: no files needed
    argv.remove("--no-resume")
    argv[argv.index("--lstm-context") + 1] = "32"
    monkeypatch.setattr(sys, "argv", ["train_ppo", *argv])
    for k, v in {"ALLEN_ARENAS": "rooms,maze", "ALLEN_RUST_BOTS": "1"}.items():
        monkeypatch.setenv(k, v)
    told, boards, Env = [], [], parallel_env.ParallelAllenEnv

    class Spy(Env):
        def __init__(self, *a, **k):
            told.append(k["seed"]), super().__init__(*a, **k)

        def set_pool(self, pool, spec):
            told.append({"p_win": list(spec["p_win"]), "ticks": [list(x) for x in spec["ticks"]]}), super().set_pool(pool, spec)

        def rollout(self, sd):
            r = super().rollout(sd)
            boards.append(r[0]["obs"].copy())
            return r
    monkeypatch.setattr(parallel_env, "ParallelAllenEnv", Spy)
    train_ppo.main()
    monkeypatch.setattr(parallel_env, "ParallelAllenEnv", Env)
    return told, boards


def test_a_run_that_carries_on(tmp_path, monkeypatch):
    (seed, first), play = go(tmp_path, monkeypatch, 16)
    assert seed == 214 and first["ticks"] == [[], []]  # a run from the start: as ever
    (tmp_path / "final.pt").unlink()
    was = torch.load(tmp_path / "resume.pt", weights_only=False)
    n = was["global_step"] // U
    assert sum(was["pool_ticks"][1]) == len(was["recent"][1]) > 2 and any(t != 600 for t in was["pool_ticks"][0])
    (seed2, spec), play2 = go(tmp_path, monkeypatch, n + 2)
    assert seed2 != seed and spec["p_win"] == list(was["pool_live"][0]) != first["p_win"] and spec["ticks"] == [list(x) for x in was["pool_ticks"]]
    assert (play2[0][0] != play[0][0]).any(1).mean() > 0.5  # not the rounds of its start again
    rec = [json.loads(x) for x in open(tmp_path / "metrics.jsonl")]
    assert rec[-1]["step"] == (n + 2) * U and rec[-1]["train/episodes_window"] >= len(was["recent"][0])
