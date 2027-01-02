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
    assert "--portal-foe" not in a and "--portal-foe" not in S.standard(OK + ["--dash-ahead"], str(tmp_path))[0] and "--portal-foe" in S.standard(OK, str(tmp_path))[0]


def test_an_old_net_is_taught_what_it_lacks_whatever_it_has(tmp_path):
    keys = dict(map="--map-truth", clock="--dash-clock", seat="--seat-input", push="--push-input", edge="--edge-input", nav="--nav-input", index="--map-input", change="--change-input", route="--body-route", foe="--portal-foe")
    assert set(keys.values()) == set(S.INPUTS)
    for n in (0, 1, 2, len(keys)):
        for has in itertools.combinations(keys, n):
            if "foe" in has and "map" not in has: continue  # there is no such net
            sd = net(**dict.fromkeys(has, True)); f = tmp_path / f"{'_'.join(has) or 'none'}.pt"; torch.save(sd, f)
            assert set(S.missing(sd)) == set(S.INPUTS) - {keys[k] for k in has}
            a, _ = S.standard(OK + ["--init", str(f)], str(tmp_path)); new = a[a.index("--init") + 1]
            assert (new == str(f)) == (n == len(keys))
            got = torch.load(new, weights_only=True); arch = arch_from_state_dict(got)
            assert not S.missing(got) and all(arch[k] for k in keys), has
            AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, **arch).load_state_dict(got)  # nothing missing, nothing too many
            assert not S.missing(torch.load(new, weights_only=True)) and set(S.missing(torch.load(f, weights_only=True))) == set(S.INPUTS) - {keys[k] for k in has}  # the old file stays


def test_a_new_input_goes_in_front_of_the_later_ones():
    """The trunk reads them in one fixed order, whichever the net was taught first"""
    from allen_bot.edges import EDGE_W
    from allen_bot.mapindex import INDEX_W
    from allen_bot.navigator import NAV_W
    t = "actor_enc.trunk.0.weight"; sd = net(index=True); sd[t][:, -INDEX_W:] = 7.0; old = sd[t].clone(); got = S._w("add_edge")(S._w("add_nav")(sd))[t]; n = EDGE_W + NAV_W
    assert got.shape[1] == old.shape[1] + n and (got[:, -INDEX_W:] == 7).all() and not got[:, -INDEX_W - n:-INDEX_W].any() and torch.equal(got[:, :-INDEX_W - n], old[:, :-INDEX_W])
    sd = net(nav=True); sd[t][:, -NAV_W:] = 5.0; got = S._w("add_edge")(sd)[t]; assert (got[:, -NAV_W:] == 5).all() and not got[:, -n:-NAV_W].any()


def test_a_run_that_goes_on_keeps_the_inputs_it_began_with(tmp_path):
    """Its saved optimizer knows the net as wide as it was (long300 and split went on from nets of before the map's number)"""
    sd = S.taught(net(), ["--map-input"]); assert S.missing(sd) == ["--map-input"]
    torch.save(dict(policy=sd), tmp_path / "resume.pt"); f = tmp_path / "start.pt"; torch.save(net(), f)
    a, say = S.standard(OK, str(tmp_path)); assert "--map-input" not in a and "--nav-input" in a and "began without" in say
    a, _ = S.standard(OK + ["--init", str(f)], str(tmp_path)); assert "--map-input" not in a and S.missing(torch.load(a[a.index("--init") + 1], weights_only=True)) == ["--map-input"]
    assert "--map-input" in S.standard(OK + ["--no-resume"], str(tmp_path))[0]  # a new run in the same folder gets all


def test_a_finished_net_is_asked_whether_it_keeps_holding(tmp_path):
    """D297: --hold on a net that never had it: nothing changes until he holds; then a recall goes on with 95%, a charge with 5%, and the net that trains on learns both"""
    from allen_bot import menu as M
    sd = S.taught(net()); sd["actor_heads.2.weight"][:] = 7.0; f = tmp_path / "old.pt"; torch.save(sd, f)  # whatever those two outputs held before
    a, say = S.standard(OK + ["--init", str(f), "--hold"], str(tmp_path)); got = torch.load(a[a.index("--init") + 1], weights_only=True); assert "keeps holding" in say
    assert S.standard(OK + ["--init", str(f)], str(tmp_path))[0].count(str(f)) == 1 and S.standard(OK + ["--init", a[a.index("--init") + 1], "--hold"], str(tmp_path))[1].endswith("had them")  # the other arm keeps its net; asked once is enough
    assert set(got) == set(sd) | {"actor_enc.keep"} and all(torch.equal(v, got[k]) for k, v in sd.items() if not k.startswith(("actor_heads.1.", "actor_heads.2.")))
    D = TOTAL_FEAT_DIM_PATH + REC_W; old, new = (AllenPolicy(obs_dim=D, **arch_from_state_dict(x)) for x in (sd, got)); old.load_state_dict(sd); new.load_state_dict(got)
    o = torch.rand(300, D); o[:, M._R + 4] = o[:, 9] = o[:, 10] = o[:, 11] = o[:, 12] = 0; o[:, M._CD] = 0; o[:, 6] = (torch.arange(300) < 100).float(); o[:, M._R] = (torch.arange(300) < 200).float(); o[:, M._R + 3] = ((torch.arange(300) >= 100) & (torch.arange(300) < 200)).float(); o[:, M._D + 6] = o[:, M._D + 7] = 1
    s = [torch.zeros(2, 300, n.mem_w) for n in (old, new)]; p, q = (torch.softmax(n.step(o, x)[0][0], -1) for n, x in zip((old, new), s))
    torch.testing.assert_close(p[200:], q[200:]); torch.testing.assert_close(q[100:200, M.RECALL_I], torch.full((100,), 1 / (1 + np.exp(-3.0))).float()); torch.testing.assert_close(q[:100, M.CHARGE_I], torch.full((100,), 1 / (1 + np.exp(3.0))).float())
    (-torch.log(q[100:200, M.RECALL_I]).mean() - torch.log(q[:100, M.CHARGE_I]).mean()).backward(); assert all(new.actor_heads[i].weight.grad.abs().sum() > 0 for i in (1, 2))
    for bad in (got, sd | {"actor_enc.goals": torch.tensor(1.0)}):
        with pytest.raises(ValueError): S._w("add_hold")(bad)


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
