"""A run that carries on from resume.pt: new rounds, against the mix of opponents that it had reached."""
import json
import sys

import torch

from allen_bot import parallel_env, train_ppo
from allen_bot.speedtest import launch

U = 16 * 8  # decisions in an update


def go(out, monkeypatch, stop: int, foes=("mickbot", "juker"), more=()):
    argv = launch("K2", str(out), 8, 214, ["--save-play", "none", "--device", "cpu", "--pool-live", "--resume-every-steps", str(U), "--stop-at", str(stop * U)], 2, 40 * U)
    i, j = argv.index("--pool-ckpts"), argv.index("--pool-weights")
    argv = argv[:i] + ["--pool-ckpts", *foes] + argv[j:j + 1 + len(foes)] + argv[j + 8:] + [*more]  # scripted opponents only: no files needed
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
            told.append({"p_win": list(spec["p_win"]), "ticks": [list(x) for x in spec["ticks"]], **({"split": spec["split"], "groups": spec["groups"], "slip": list(spec["slip"]), "family": spec["family"]} if spec.get("split") else {})}), super().set_pool(pool, spec)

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


def test_the_four_groups_carry_on_too(tmp_path, monkeypatch):
    """D303: --pool-split through a real training with workers, and what it knew about slipping comes back with resume.pt"""
    foes, more = ("mickbot", "juker", "aimbot:1.0", "aimbot:0.5"), ["--pool-split", "0.35", "0.35", "0.2", "0.1", "--pool-groups", "1", "1", "--pool-family", "0", "1", "2", "2"]
    (_, first), _ = go(tmp_path, monkeypatch, 32, foes, more)
    assert first["split"] == [.35, .35, .2, .1] and first["groups"] == [1, 1] and first["slip"] == [0.0] * 4 and first["family"] == [0, 1, 2, 2]  # row 230
    (tmp_path / "final.pt").unlink(); was = torch.load(tmp_path / "resume.pt", weights_only=False); n = was["global_step"] // U
    last, best = map(list, was["pool_slip"]); last[2], best[2] = .2, .7; was["pool_slip"] = (last, best); torch.save(was, tmp_path / "resume.pt")  # as if it had lost a lot lately
    (_, spec), _ = go(tmp_path, monkeypatch, n + 2, foes, more)
    assert abs(spec["slip"][2] - .45) < 1e-9 and spec["p_win"] == list(was["pool_live"][0])
