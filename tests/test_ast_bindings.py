"""Stage 3 additions to Stage 2 extraction: bindings, references, __all__."""

from __future__ import annotations

import textwrap

from projecttrans_rl.analyzer import extract_module
from projecttrans_rl.analyzer.ast_models import BindingKind

P = "m.py"


def ok(src: str):
    m = extract_module(textwrap.dedent(src), P)
    assert m.status.value == "ok", m.diagnostics
    return m


def kinds(m, scope_suffix: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for b in m.bindings:
        if b.scope_id.endswith(scope_suffix):
            out.setdefault(b.name, set()).add(b.kind.value)
    return out


def test_all_binding_kinds_are_recorded():
    m = ok(
        """
        import os.path, json as js
        from x import a as b
        from y import *
        def f(p, /, q=1, *args, k, **kw):
            v = 1
            w: int
            v += 1
            if (n := 2): pass
            for i, (j, *rest) in pairs: pass
            with ctx() as (c1, c2): pass
            try: pass
            except E as err: pass
            match q:
                case [h, *t]: pass
                case {"x": mv, **others}: pass
                case Point(x=px) as whole: pass
            del v
        class C: pass
        """
    )
    mod = kinds(m, "module:m.py")
    assert mod == {"os": {"import"}, "js": {"import"}, "b": {"import"}, "*": {"wildcard_import"},
                   "f": {"function"}, "C": {"class"}}
    fn = kinds(m, "::f")
    assert fn["p"] == fn["q"] == fn["args"] == fn["k"] == fn["kw"] == {"parameter"}
    assert fn["v"] == {"assignment", "aug_assignment", "delete"}
    assert fn["w"] == {"annotation"}
    assert fn["n"] == {"named_expr"}
    assert fn["i"] == fn["j"] == fn["rest"] == {"for_target"}
    assert fn["c1"] == fn["c2"] == {"with_target"}
    assert fn["err"] == {"except_target"}
    for name in ("h", "t", "mv", "others", "px", "whole"):
        assert fn[name] == {"match_capture"}, name
    imports = {b.name: b.imported_name for b in m.bindings if b.kind is BindingKind.IMPORT}
    assert imports == {"os": "os.path", "js": "json", "b": "a"}
    assert all(b.import_id and b.import_id.startswith("import:m.py:") for b in m.bindings if b.kind is BindingKind.IMPORT)
    assert {i.import_id for i in m.imports} == {b.import_id for b in m.bindings if b.import_id}


def test_definition_bindings_carry_ids_and_guards():
    m = ok(
        """
        if X:
            def f(): pass
        else:
            def f(): pass
        """
    )
    fb = [b for b in m.bindings if b.name == "f"]
    assert [b.definition_id for b in fb] == ["sym:m.py::f", "sym:m.py::f#2"]
    assert [b.guards for b in fb] == [("if X",), ("else: if X",)]
    assert all(b.conditional for b in fb)


def test_comprehension_and_lambda_names_are_inner_not_bindings():
    m = ok(
        """
        def f(xs):
            ys = [x + k for x in xs for k in x if x]
            g = lambda a, b=xs: a + b + ys
            d = {key: val for key, val in pairs}
            return ys
        """
    )
    names = {b.name for b in m.bindings if b.scope_id.endswith("::f")}
    assert names == {"xs", "ys", "g", "d"}
    refs = {(r.dotted, r.inner_bound) for r in m.references}
    assert ("x", True) in refs and ("k", True) in refs and ("a", True) in refs
    assert ("key", True) in refs and ("val", True) in refs
    assert ("xs", False) in refs and ("ys", False) in refs and ("pairs", False) in refs
    # The lambda default is evaluated in the enclosing scope.
    assert [r.inner_bound for r in m.references if r.dotted == "xs"] == [False, False]


def test_references_record_dotted_chains_once():
    m = ok("import os\nos.path.join(a.b, c)\nx = f().attr\n")
    dotted = [r.dotted for r in m.references]
    assert dotted == ["os.path.join", "a.b", "c", "f"]
    assert m.references[0].name == "os"


def test_dunder_all_static_dynamic_and_absent():
    assert ok("__all__ = ['a', 'b']\n__all__ += ('c',)\n").dunder_all == ("a", "b", "c")
    assert ok("__all__ = ['a']\n").dunder_all_status == "static"
    for src in (
        "__all__ = names()\n",
        "if X:\n    __all__ = ['a']\n",
        "__all__ = ['a']\n__all__.append('b')\n",
        "__all__ = ['a']\n__all__ = ['b']\n",
    ):
        m = ok(src)
        assert (m.dunder_all, m.dunder_all_status) == (None, "dynamic"), src
    assert ok("x = 1\n").dunder_all_status == "absent"


def test_literal_first_arg():
    m = ok("import importlib\nimportlib.import_module('pkg.mod')\nimportlib.import_module(name)\n")
    assert [c.literal_first_arg for c in m.calls] == ["pkg.mod", None]
