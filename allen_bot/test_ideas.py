from allen_bot.ideas import HERE, check, problems, rows

T = "| 1 | a | {} | {} | {} |\n| 2 | b | in | D1 | |\n"


def test_the_list_itself_is_in_order():
    t = (HERE / "IDEAS.md").read_text(encoding="utf8"); assert len(rows(t)) >= 62 and problems(t, (HERE / "DESIGN_LOG.md").read_text(encoding="utf8")) == []


def test_what_is_refused():
    log = "D1 D2"
    assert problems(T.format("open", "", "build it"), log) == [] and problems(T.format("out", "D2", ""), log) == []
    for a in (("open", "", ""), ("out", "", ""), ("in", "D9", ""), ("later", "", "x")): assert len(problems(T.format(*a), log)) == 1, a
    assert "went missing" in problems("| 2 | b | in | D1 | |\n", log)[0]


def test_a_long_run_names_its_idea():
    long, short = ["--total", "20000000"], ["--total", "2000000"]
    assert check(short, idea="") == [] and check(long, idea="1") == []
    assert "which idea" in check(long, idea="")[0] and "already" in check(long, idea="28")[0]
