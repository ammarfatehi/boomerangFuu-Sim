"""Every net gets the same inputs (standard.py): from scratch, taught to an old one, and nothing gets past it unsaid."""
import itertools
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from allen_bot import standard as S
from allen_bot.features import TOTAL_FEAT_DIM_PATH
from allen_bot.policy import AllenPolicy, arch_from_state_dict
from allen_bot.recall import REC_W

HERE = Path(__file__).parent
OK = ["--true-inputs", "--menu", "--seed", "1"]


def net(**k):
    torch.manual_seed(3)
    return AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, menu=True, rel=True, true=True, lstm=8, hidden=32, **k).state_dict()


def test_a_net_from_scratch_gets_all_of_them_once(tmp_path):
    a, say = S.standard(OK, str(tmp_path))
    assert a == OK + [*S.INPUTS, *S.TRAINING] and "from scratch" in say and S.standard(a, str(tmp_path))[0] == a


def test_a_net_with_places_of_its_own_gets_no_second_navigator(tmp_path):
    a, say = S.standard(OK + ["--goals"], str(tmp_path)); assert "--nav-input" not in a and "--edge-input" in a and "--goals" in say
    assert "--nav-input" not in S.missing(net() | {"actor_enc.goals": torch.tensor(1.0)}) and "--nav-input" in S.missing(net())


def test_an_old_net_is_taught_what_it_lacks_whatever_it_has(tmp_path):
    keys = dict(map="--map-truth", clock="--dash-clock", seat="--seat-input", push="--push-input", edge="--edge-input", nav="--nav-input", route="--body-route")
    assert set(keys.values()) == set(S.INPUTS)
    for n in (0, 1, 2, len(keys)):
        for has in itertools.combinations(keys, n):
            sd = net(**dict.fromkeys(has, True)); f = tmp_path / f"{'_'.join(has) or 'none'}.pt"; torch.save(sd, f)
            assert set(S.missing(sd)) == set(S.INPUTS) - {keys[k] for k in has}
            a, _ = S.standard(OK + ["--init", str(f)], str(tmp_path)); new = a[a.index("--init") + 1]
            assert (new == str(f)) == (n == len(keys))
            got = torch.load(new, weights_only=True); arch = arch_from_state_dict(got)
            assert not S.missing(got) and all(arch[k] for k in keys), has
            AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, **arch).load_state_dict(got)  # nothing missing, nothing too many
            assert not S.missing(torch.load(new, weights_only=True)) and set(S.missing(torch.load(f, weights_only=True))) == set(S.INPUTS) - {keys[k] for k in has}  # the old file stays


def test_the_match_bot_plays_a_net_with_all_of_them(tmp_path):
    from allen_bot import submission_v2 as M
    sd = S.taught(net()); np.savez(tmp_path / "n.npz", **{k: v.numpy() for k, v in sd.items() if k.startswith(("actor_enc.", "actor_heads."))})
    M.AllenBotV2(tmp_path / "n.npz")
    assert {key for key, *_ in S.INPUTS.values()} <= M.KNOWN


@pytest.mark.parametrize("bad", [["--menu"], ["--true-inputs"], OK + ["--ready-inputs"], OK + ["--no-history"]])
def test_what_cannot_have_them_does_not_start(bad, tmp_path):
    with pytest.raises(ValueError):
        S.standard(bad, str(tmp_path))


def test_xs_sh_has_no_other_way_past_it():
    s = (HERE / "xs.sh").read_text(encoding="utf-8")
    assert "allen_bot.standard" in s and "OLD_INPUTS" in s and not re.search(r"PUSH", s)
    before, after = s.split("allen_bot.standard", 1)
    assert "allen_bot.train_ppo" not in before and 'allen_bot.train_ppo "${ARGS[@]}"' in after
    known = subprocess.run(["git", "ls-files", "*.sh"], cwd=HERE, capture_output=True, text=True).stdout.split() or ["xs.sh"]  # a synced folder keeps scripts that are long gone
    others = [f.name for f in map(HERE.joinpath, known) if f.name != "xs.sh" and re.search(r"-m allen_bot\.train_ppo", f.read_text(encoding="utf-8", errors="replace"))]
    assert not others, f"{others} start trainings without it"


def test_a_plan_without_them_has_to_say_why():
    import sys
    sys.path.insert(0, str(HERE))
    import bfu
    p = lambda **e: bfu.plan_of(dict(name="xx", where="pc", why="w", title="Some test", about="What it tests", steps=1000, pool={"mickbot": 1}, all=e, arms=dict(A=dict(seeds=[1])), score=False))
    p()
    for bad in (dict(PUSH=0), dict(OLD_INPUTS="1"), dict(OLD_INPUTS="")):
        with pytest.raises(bfu.Bad):
            p(**bad)
    assert p(OLD_INPUTS="control for the old L80")["runs"]["A_1"]["env"]["PUSH"] == 0
