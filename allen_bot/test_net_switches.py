"""D243: a net with a switch or a part that the code does not know is refused, by the match bot, the quick exam and torch, and the match bot's list is complete."""
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from allen_bot import submission_v2 as S
from allen_bot.features import TOTAL_FEAT_DIM_PATH
from allen_bot.policy import AllenPolicy
from allen_bot.recall import REC_W

HERE = Path(__file__).parent


def _net(**kw):
    return AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, menu=True, rel=True, true=True, lstm=8, hidden=32, **kw).state_dict()


def _bot(sd, path):
    np.savez(path, **{k: v.numpy() for k, v in sd.items() if k.startswith(("actor_enc.", "actor_heads."))})
    return S.AllenBotV2(path)


def test_a_switch_or_part_nobody_knows_is_refused(tmp_path):
    sd = _net(seat=True, clock=True, shield=True, push=True, map=True); _bot(sd, tmp_path / "ok.npz")
    for k, v in (("actor_enc.smell_input", torch.tensor(1.0)), ("actor_enc.nose.0.weight", torch.ones(2, 2))):
        with pytest.raises(ValueError, match="does not know"):
            _bot(sd | {k: v}, tmp_path / "new.npz")
        for only in (True, False):
            with pytest.raises(RuntimeError, match="nexpected"):
                AllenPolicy.from_checkpoint(sd | {k: v}, obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, actor_only=only)


def test_the_match_bot_handles_every_switch_a_net_can_have():
    made = set(re.findall(r'self\.actor_enc\.register_buffer\("(\w+)"', (HERE / "policy.py").read_text(encoding="utf-8")))
    assert len(made) > 20 and made <= S.KNOWN, made - S.KNOWN
    text = (HERE / "submission_v2.py").read_text(encoding="utf-8")
    used = set(re.findall(r"actor_enc\.(\w+)", text))
    assert S.KNOWN - used == {"press_min"}, "listed as known but never looked at"  # press_min is for training only


def test_the_real_nets_still_load():
    seen = 0
    for p in [*HERE.glob("*.npz"), *(Path.home() / ".bfu").glob("*.npz")]:
        with np.load(p) as w:
            parts = {k.split(".")[1] for k in w.files if k.startswith("actor_enc.")}
        assert parts <= S.KNOWN, (p, parts - S.KNOWN); seen += bool(parts)
    if not seen:
        pytest.skip("no net files here")
