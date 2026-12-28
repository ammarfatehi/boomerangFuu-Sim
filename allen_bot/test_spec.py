import re
from pathlib import Path

from allen_bot.spec import HERE, SPECS, check, problems, rows

T = "| 1 | \"jump water\" | {} | {} |"


def test_what_counts_as_done():
    assert "not built" in problems(T.format("open", ""))[0]
    assert "no such test" in problems(T.format("done", "looked fine"))[0]
    assert "no such test" in problems(T.format("done", "test_spec.py::test_nope"))[0]
    assert problems(T.format("done", "test_spec.py::test_what_counts_as_done")) == []
    assert "without Allen" in problems(T.format("later", "saves only 8%"))[0]  # D172: my own reason is not an agreement
    assert problems(T.format("later", 'Allen: "ok, later"')) == []
    assert problems("no table") != []


def test_a_long_run_is_refused_and_a_short_one_is_not(monkeypatch, tmp_path):
    import allen_bot.spec as s
    (tmp_path / "S.md").write_text(T.format("open", ""), encoding="utf8")
    monkeypatch.setattr(s, "HERE", tmp_path); monkeypatch.setattr(s, "SPECS", {"--goals": "S.md"})
    quiet = lambda x: None
    assert check(["--goals", "--total", "20000000"], quiet) and check(["--goals"], quiet)
    assert not check(["--goals", "--total", "2000000"], quiet) and not check(["--total", "20000000"], quiet)


def test_the_real_tables_can_be_read():
    for name in SPECS.values():
        r = rows((HERE / name).read_text(encoding="utf8"))
        assert len(r) >= 10 and [int(x[0]) for x in r] == list(range(1, len(r) + 1))
        assert not [p for p in problems((HERE / name).read_text(encoding="utf8")) if "no such test" in p or "unknown" in p]


def test_no_pay_for_the_enemy_beside_the_router():
    src = (Path(__file__).parent / "train_ppo.py").read_text(encoding="utf8")
    assert re.search(r"if args\.goals and env\.cfg\.w_nav > 0:\s+raise SystemExit", src)
