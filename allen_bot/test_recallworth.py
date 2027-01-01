"""recallworth.py: is the recall counted that the button makes, and is it really gone in the blocked games?"""
import sys

import torch

from allen_bot import recallworth as W
from allen_bot import standard as S
from allen_bot.menu import RECALL_I
from allen_bot.test_standard import net


def test_a_recall_is_counted_by_the_button_and_blocked_when_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,square"); monkeypatch.setenv("ALLEN_MENU_OPEN", "0"); monkeypatch.setenv("ALLEN_RUST_BOTS", "1"); sd = S._w("add_hold")(S.taught(net())); sd["actor_heads.0.bias"][RECALL_I] += 4; sd["actor_heads.2.bias"][:] = 3.0; f = str(tmp_path / "x.pt"); torch.save(sd, f)
    (_, _, _, won, c), (_, _, _, _, b) = (W.play(("x", f, [f], 500, 1, k), most=300) for k in (False, True))
    print(c, b); assert c["rec"] > 200 and c["pull"] > 100 and c["holds"] > 5 and c["throws"] > 5 and c["pull_unpressed"] == 0 and c["held_no_pull"] < .03 * c["rec"] and len(won) == W.EACH and ((0 <= won) & (won <= 1)).all()  # held and no pull: pressed while a slash still carried him, the game starts the recall after it
    assert b["rec"] == b["pull"] == b["holds"] == 0 and b["out"] > 100
