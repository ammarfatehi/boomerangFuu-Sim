"""Every name used in allen_bot exists (Dec 28: preflight used LOCK_MAX, which nobody had defined; it broke a million steps into two long runs)."""
import ast
import builtins
import symtable
from pathlib import Path

import pytest

FILES = sorted(p for p in Path(__file__).parent.glob("*.py"))


def missing(src: str, name: str) -> set:
    top = symtable.symtable(src, name, "exec"); known = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(ast.parse(src))): return set()
    known |= set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__package__", "__class__"}; out = set()

    def look(t):
        for s in t.get_symbols():
            if s.is_global() and s.is_assigned(): known.add(s.get_name())  # `global x` in a function
        for c in t.get_children(): look(c)

    def find(t):
        for s in t.get_symbols():
            if s.is_referenced() and (s.is_global() or t is top) and s.get_name() not in known: out.add(s.get_name())
        for c in t.get_children(): find(c)
    look(top); find(top); return out


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_every_name_exists(path):
    assert not missing(path.read_text(encoding="utf8"), str(path))


def test_it_would_have_caught_it():
    assert missing("def f(u):\n    return u <= LOCK_MAX\n", "x") == {"LOCK_MAX"} and not missing("A = 1\ndef f(u):\n    global B\n    B = A\n    return [i for i in u if i < B]\n", "x")
