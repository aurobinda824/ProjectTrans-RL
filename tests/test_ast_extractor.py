"""Stage 2: per-module AST extraction (pure, no I/O)."""

from __future__ import annotations

import json
import sys
import textwrap

import pytest

from projecttrans_rl.analyzer import (
    AttributeReceiver,
    ClassKind,
    ExtractionStatus,
    FunctionKind,
    MethodKind,
    ParameterKind,
    extract_module,
)
from projecttrans_rl.analyzer.ast_models import AssignmentKind, TargetKind
from projecttrans_rl.config import AstConfig

P = "pkg/mod.py"


def ex(src: str, **kw):
    m = extract_module(textwrap.dedent(src), P, **kw)
    return m


def ok(src: str, **kw):
    m = ex(src, **kw)
    assert m.status is ExtractionStatus.OK, m.diagnostics
    return m


def sid(qualname: str) -> str:
    return f"sym:{P}::{qualname}"


def codes(m) -> list[str]:
    return [c.code for c in m.constructs]


# --------------------------------------------------------------------------
# Functions, nesting, scopes
# --------------------------------------------------------------------------


def test_nested_functions_qualnames_and_parents():
    m = ok(
        """
        def outer(a):
            def middle():
                def inner():
                    return 1
                return inner
            return middle
        """
    )
    outer, middle, inner = (m.get_function(q) for q in ("outer", "outer.<locals>.middle", "outer.<locals>.middle.<locals>.inner"))
    assert outer.kind is FunctionKind.FUNCTION and outer.parent_id == f"module:{P}"
    assert middle.kind is FunctionKind.NESTED_FUNCTION and middle.parent_id == outer.symbol_id
    assert inner.kind is FunctionKind.NESTED_FUNCTION and inner.parent_id == middle.symbol_id
    assert outer.child_ids == (middle.symbol_id,)
    assert middle.child_ids == (inner.symbol_id,)
    assert inner.symbol_id == sid("outer.<locals>.middle.<locals>.inner")
    assert {r.scope_id for r in m.returns} == {outer.symbol_id, middle.symbol_id, inner.symbol_id}


def test_methods_vs_functions_vs_nested():
    m = ok(
        """
        def top(): pass
        class C:
            def m(self):
                def helper(): pass
        """
    )
    assert m.get_function("top").kind is FunctionKind.FUNCTION
    meth = m.get_function("C.m")
    assert meth.kind is FunctionKind.METHOD
    assert meth.class_id == sid("C") and meth.parent_id == sid("C")
    helper = m.get_function("C.m.<locals>.helper")
    assert helper.kind is FunctionKind.NESTED_FUNCTION and helper.class_id is None
    assert m.get_class("C").method_ids == (meth.symbol_id,)


def test_nested_and_local_classes():
    m = ok(
        """
        class Outer:
            class Inner:
                class Deep:
                    def d(self): pass
                def i(self): pass
        def factory():
            class Local(Outer.Inner):
                pass
            return Local
        """
    )
    outer, inner, deep = m.get_class("Outer"), m.get_class("Outer.Inner"), m.get_class("Outer.Inner.Deep")
    local = m.get_class("factory.<locals>.Local")
    assert outer.kind is ClassKind.CLASS
    assert inner.kind is ClassKind.NESTED_CLASS and inner.parent_id == outer.symbol_id
    assert deep.kind is ClassKind.NESTED_CLASS
    assert outer.nested_class_ids == (inner.symbol_id,)
    assert inner.nested_class_ids == (deep.symbol_id,)
    assert inner.method_ids == (sid("Outer.Inner.i"),)
    assert m.get_function("Outer.Inner.Deep.d").kind is FunctionKind.METHOD
    assert local.kind is ClassKind.LOCAL_CLASS and local.bases == ("Outer.Inner",)
    assert local.parent_id == sid("factory")


def test_async_functions_and_generators():
    m = ok(
        """
        async def fetch(url: str) -> bytes:
            return await get(url)
        async def agen():
            yield 1
        def gen():
            yield from range(3)
            def not_gen(): return 1
        class S:
            async def am(self): ...
        """
    )
    fetch = m.get_function("fetch")
    assert fetch.is_async and not fetch.is_generator
    assert fetch.return_annotation == "bytes"
    assert m.get_function("agen").is_async and m.get_function("agen").is_generator
    assert m.get_function("gen").is_generator and not m.get_function("gen").is_async
    assert not m.get_function("gen.<locals>.not_gen").is_generator
    am = m.get_function("S.am")
    assert am.is_async and am.kind is FunctionKind.METHOD


# --------------------------------------------------------------------------
# Parameters, defaults, annotations
# --------------------------------------------------------------------------


def test_parameter_kinds_defaults_and_annotations():
    m = ok(
        """
        def f(a, b: int, /, c=1, d: "str" = "x", *args: float, e, f: bool = True, **kw: dict) -> list[int]:
            pass
        def g(*, only): pass
        def h(x=lambda y: y): pass
        """
    )
    params = m.get_function("f").parameters
    assert [(p.name, p.kind, p.annotation, p.default) for p in params] == [
        ("a", ParameterKind.POSITIONAL_ONLY, None, None),
        ("b", ParameterKind.POSITIONAL_ONLY, "int", None),
        ("c", ParameterKind.POSITIONAL_OR_KEYWORD, None, "1"),
        ("d", ParameterKind.POSITIONAL_OR_KEYWORD, "'str'", "'x'"),
        ("args", ParameterKind.VAR_POSITIONAL, "float", None),
        ("e", ParameterKind.KEYWORD_ONLY, None, None),
        ("f", ParameterKind.KEYWORD_ONLY, "bool", "True"),
        ("kw", ParameterKind.VAR_KEYWORD, "dict", None),
    ]
    assert m.get_function("f").return_annotation == "list[int]"
    assert [(p.name, p.kind) for p in m.get_function("g").parameters] == [("only", ParameterKind.KEYWORD_ONLY)]
    assert m.get_function("h").parameters[0].default == "lambda y: y"


def test_defaults_shared_between_posonly_and_regular():
    m = ok("def f(a, b=2, /, c=3): pass\n")
    assert [(p.name, p.default) for p in m.get_function("f").parameters] == [("a", None), ("b", "2"), ("c", "3")]


def test_defaults_and_decorators_evaluated_in_enclosing_scope():
    m = ok(
        """
        @register(name=make_name())
        def f(x=compute()):
            inner_call()
        """
    )
    by_callee = {c.callee: c.scope_id for c in m.calls}
    assert by_callee["register"] == f"module:{P}"
    assert by_callee["make_name"] == f"module:{P}"
    assert by_callee["compute"] == f"module:{P}"
    assert by_callee["inner_call"] == sid("f")


# --------------------------------------------------------------------------
# Decorators, docstrings, method kinds
# --------------------------------------------------------------------------


def test_decorators_and_method_kinds():
    m = ok(
        """
        import functools
        @functools.lru_cache(maxsize=None)
        @trace
        def cached(): pass

        @dataclass(frozen=True)
        class C:
            @staticmethod
            def s(): pass
            @classmethod
            def k(cls): pass
            @property
            def p(self): return 1
            @p.setter
            def p(self, v): pass
            @functools.cached_property
            def cp(self): return 2
            def plain(self): pass
            @(lambda f: f)
            def weird(self): pass
        """
    )
    decs = m.get_function("cached").decorators
    assert [(d.expression, d.dotted_name) for d in decs] == [
        ("functools.lru_cache(maxsize=None)", "functools.lru_cache"),
        ("trace", "trace"),
    ]
    assert decs[0].span.line == 3
    assert m.get_class("C").decorators[0].dotted_name == "dataclass"
    kinds = {f.symbol_id.split("::")[1]: f.method_kind for f in m.functions if f.class_id}
    assert kinds == {
        "C.s": MethodKind.STATIC,
        "C.k": MethodKind.CLASS,
        "C.p": MethodKind.PROPERTY,
        "C.p#2": MethodKind.PROPERTY,
        "C.cp": MethodKind.PROPERTY,
        "C.plain": MethodKind.INSTANCE,
        "C.weird": MethodKind.INSTANCE,
    }
    assert m.get_function("C.weird").decorators[0].dotted_name is None


def test_docstrings_and_truncation():
    m = ok(
        '''
        """Module doc."""
        class C:
            """Class doc.

               Indented continuation."""
            def f(self):
                """Function doc."""
        def g():
            x = 1
            """Not a docstring."""
        '''
    )
    assert m.docstring == "Module doc."
    assert m.get_class("C").docstring == "Class doc.\n\nIndented continuation."
    assert m.get_function("C.f").docstring == "Function doc."
    assert m.get_function("g").docstring is None

    m2 = ok('def f():\n    """' + "x" * 50 + '"""\n', config=AstConfig(max_docstring_chars=10))
    assert m2.get_function("f").docstring == "x" * 10 + "...[truncated]"


# --------------------------------------------------------------------------
# Classes, inheritance, attributes
# --------------------------------------------------------------------------


def test_inheritance_bases_and_keywords():
    m = ok(
        """
        class A: pass
        class B(A, mixins.Loggable, Generic[T], metaclass=ABCMeta, **extra): pass
        """
    )
    b = m.get_class("B")
    assert b.bases == ("A", "mixins.Loggable", "Generic[T]")
    assert [(k.name, k.value) for k in b.keywords] == [("metaclass", "ABCMeta"), (None, "extra")]
    assert m.get_class("A").bases == ()
    assert "metaclass" in codes(m)


def test_instance_and_class_attributes():
    m = ok(
        """
        class Point:
            dims = 2
            label: str
            a, b = 1, 2
            def __init__(self, x: int, y):
                self.x = x
                self.y: int = y
                self.first, (self.second, *self.rest) = data
                self.counter += 1
                self.items[0] = 1         # subscript, not attribute definition
                other.z = 3               # different receiver
                if x:
                    self.maybe = None
                def nested():
                    self.hidden = 1       # nested scope: not recorded
            @classmethod
            def build(cls):
                cls.instances = []
            @staticmethod
            def util(self):
                self.not_attr = 1
            def renamed(this):
                this.via_this = 1
            def noargs():
                self.ghost = 1
            @property
            def p(self):
                self._cache = 1
        """
    )
    c = m.get_class("Point")
    by = {(a.name, a.receiver) for a in c.attributes}
    assert ("dims", AttributeReceiver.CLASS_BODY) in by
    assert ("label", AttributeReceiver.CLASS_BODY) in by
    assert {("a", AttributeReceiver.CLASS_BODY), ("b", AttributeReceiver.CLASS_BODY)} <= by
    assert ("instances", AttributeReceiver.CLASS) in by
    assert c.instance_attribute_names == (
        "_cache", "counter", "first", "maybe", "rest", "second", "via_this", "x", "y",
    )
    y = next(a for a in c.attributes if a.name == "y")
    assert y.annotation == "int" and y.defined_in == sid("Point.__init__")
    names = {a.name for a in c.attributes}
    assert not names & {"hidden", "not_attr", "ghost", "z", "items"}


def test_attributes_go_to_the_right_class():
    m = ok(
        """
        class Outer:
            def __init__(self):
                self.o = 1
            class Inner:
                def __init__(self):
                    self.i = 1
        """
    )
    assert m.get_class("Outer").instance_attribute_names == ("o",)
    assert m.get_class("Outer.Inner").instance_attribute_names == ("i",)


# --------------------------------------------------------------------------
# Assignments
# --------------------------------------------------------------------------


def test_assignment_kinds_and_targets():
    m = ok(
        """
        a = b = 1
        x, *rest = values
        d["k"] = 2
        obj.attr = 3
        n: int
        total: float = 0.0
        total += 1
        if (w := compute()):
            pass
        """
    )
    kinds = [(a.kind, tuple((t.kind, t.name) for t in a.targets)) for a in m.assignments]
    assert kinds == [
        (AssignmentKind.ASSIGN, ((TargetKind.NAME, "a"), (TargetKind.NAME, "b"))),
        (AssignmentKind.ASSIGN, ((TargetKind.NAME, "x"), (TargetKind.STARRED, "rest"))),
        (AssignmentKind.ASSIGN, ((TargetKind.SUBSCRIPT, None),)),
        (AssignmentKind.ASSIGN, ((TargetKind.ATTRIBUTE, None),)),
        (AssignmentKind.ANN_ASSIGN, ((TargetKind.NAME, "n"),)),
        (AssignmentKind.ANN_ASSIGN, ((TargetKind.NAME, "total"),)),
        (AssignmentKind.AUG_ASSIGN, ((TargetKind.NAME, "total"),)),
        (AssignmentKind.NAMED_EXPR, ((TargetKind.NAME, "w"),)),
    ]
    ann = m.assignments[4]
    assert ann.annotation == "int" and ann.value is None
    assert m.assignments[6].operator == "Add"
    assert m.assignments[7].conditional is False  # the walrus is in the if *test*
    assert all(a.scope_id == f"module:{P}" for a in m.assignments)


def test_long_expressions_are_truncated():
    m = ok("x = " + " + ".join(["value"] * 100) + "\n", config=AstConfig(max_expression_chars=20))
    assert m.assignments[0].value.endswith("...[truncated]")
    assert len(m.assignments[0].value) == 20 + len("...[truncated]")


# --------------------------------------------------------------------------
# Imports
# --------------------------------------------------------------------------


def test_import_forms_and_locations():
    m = ok(
        """
        import os
        import os.path as osp, sys
        from collections import OrderedDict as OD, deque
        from . import sibling
        from ..pkg.sub import thing
        from .mod import *
        def lazy():
            import json
        """
    )
    imps = [(i.kind.value, i.module, i.level, [(n.name, n.asname) for n in i.names], i.is_wildcard) for i in m.imports]
    assert imps == [
        ("import", None, 0, [("os", None)], False),
        ("import", None, 0, [("os.path", "osp"), ("sys", None)], False),
        ("from", "collections", 0, [("OrderedDict", "OD"), ("deque", None)], False),
        ("from", None, 1, [("sibling", None)], False),
        ("from", "pkg.sub", 2, [("thing", None)], False),
        ("from", "mod", 1, [("*", None)], True),
        ("import", None, 0, [("json", None)], False),
    ]
    assert m.imports[1].span.line == 3
    assert m.imports[-1].scope_id == sid("lazy")
    assert "wildcard_import" in codes(m)


def test_conditional_imports():
    m = ok(
        """
        from typing import TYPE_CHECKING
        if TYPE_CHECKING:
            from a import B
        try:
            import ujson as json
        except ImportError:
            import json
        """
    )
    guards = [(i.names[0].name, i.guards, i.conditional) for i in m.imports]
    assert guards == [
        ("TYPE_CHECKING", (), False),
        ("B", ("if TYPE_CHECKING",), True),
        ("ujson", ("try",), True),
        ("json", ("except ImportError",), True),
    ]


def test_extraction_does_not_import_modules():
    name = "projecttrans_nonexistent_module_xyz"
    ok(f"import {name}\nfrom {name} import thing\n")
    assert name not in sys.modules


# --------------------------------------------------------------------------
# Calls, returns, raises, dynamic constructs
# --------------------------------------------------------------------------


def test_calls():
    m = ok(
        """
        class K:
            registry = make_registry()
            def m(self):
                self.helper(1, 2, key=3)
                os.path.join(*parts, **opts)
                factory()()
                handlers[0](x)
                print(len(data))
        """
    )
    calls = {c.callee: c for c in m.calls}
    assert calls["make_registry"].scope_id == sid("K")
    h = calls["self.helper"]
    assert (h.dotted_name, h.positional_count, h.keyword_names, h.scope_id) == ("self.helper", 2, ("key",), sid("K.m"))
    j = calls["os.path.join"]
    assert j.has_star_args and j.has_star_kwargs and j.positional_count == 0
    assert calls["factory()"].dotted_name is None
    assert calls["handlers[0]"].dotted_name is None
    assert calls["len"].span.line == 9 and calls["print"].span.line == 9
    assert len(m.calls) == 8


def test_calls_can_be_disabled():
    m = ok("f()\n", config=AstConfig(record_calls=False))
    assert m.calls == ()


def test_dynamic_constructs_are_noted():
    m = ok(
        """
        import importlib
        mod = importlib.import_module(name)
        eval("1+1")
        exec(code)
        value = getattr(obj, attr)
        globals()["x"] = 1
        f = lambda: 0
        def __getattr__(name): ...
        """
    )
    found = codes(m)
    assert found.count("dynamic_code") == 3
    assert found.count("dynamic_namespace") == 2
    assert "lambda" in found and "dynamic_attribute_hook" in found
    assert all(c.category.value in ("dynamic", "not_extracted") for c in m.constructs)


def test_returns_and_raises():
    m = ok(
        """
        def f(x):
            if x:
                return x * 2
            return
        def g():
            try:
                pass
            except KeyError as e:
                raise ValueError("bad") from e
            except Exception:
                raise
        raise SystemExit(1)
        """
    )
    assert [(r.scope_id, r.value) for r in m.returns] == [(sid("f"), "x * 2"), (sid("f"), None)]
    raises = [(r.scope_id, r.exception, r.cause, r.is_reraise) for r in m.raises]
    assert raises == [
        (sid("g"), "ValueError('bad')", "e", False),
        (sid("g"), None, None, True),
        (f"module:{P}", "SystemExit(1)", None, False),
    ]


def test_global_and_nonlocal():
    m = ok(
        """
        counter = 0
        def bump():
            global counter
            counter += 1
        def outer():
            n = 0
            def inc():
                nonlocal n
                n += 1
        """
    )
    assert m.get_function("bump").global_names == ("counter",)
    assert m.get_function("outer.<locals>.inc").nonlocal_names == ("n",)


# --------------------------------------------------------------------------
# Conditional definitions
# --------------------------------------------------------------------------


def test_conditional_definitions_and_redefinition():
    m = ok(
        """
        import sys
        if sys.version_info >= (3, 11):
            def impl(): return 1
        else:
            def impl(): return 2
        try:
            from fast import Parser
        except ImportError:
            class Parser: pass
        for name in NAMES:
            def made(): pass
        while False:
            def never(): pass
        with lock:
            def locked(): pass
        def always(): pass
        """
    )
    impls = [f for f in m.functions if f.name == "impl"]
    assert [f.symbol_id for f in impls] == [sid("impl"), sid("impl") + "#2"]
    assert impls[0].guards == ("if sys.version_info >= (3, 11)",)
    assert impls[1].guards == ("else: if sys.version_info >= (3, 11)",)
    assert all(f.conditional for f in impls)
    assert "redefinition" in codes(m)
    assert m.get_class("Parser").guards == ("except ImportError",)
    assert m.get_function("made").guards == ("for name in NAMES",)
    assert m.get_function("never").conditional
    locked = m.get_function("locked")
    assert locked.guards == ("with lock",) and locked.conditional is False
    assert m.get_function("always").conditional is False


def test_guards_are_relative_to_defining_scope():
    m = ok(
        """
        if DEBUG:
            def f():
                def g(): pass
        """
    )
    assert m.get_function("f").conditional
    assert m.get_function("f.<locals>.g").guards == ()


def test_conditional_methods():
    m = ok(
        """
        class C:
            if HAS_X:
                def x(self): pass
        """
    )
    x = m.get_function("C.x")
    assert x.kind is FunctionKind.METHOD and x.guards == ("if HAS_X",)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="except* needs 3.11")
def test_try_star_guard():
    m = ok(
        """
        try:
            pass
        except* ValueError:
            def handler(): pass
        """
    )
    assert m.get_function("handler").guards == ("except ValueError",)


def test_match_statement_noted():
    m = ok(
        """
        match cmd:
            case ["go", direction]:
                def act(): pass
            case _:
                pass
        """
    )
    assert "match_statement" in codes(m)
    assert m.get_function("act").guards == ("case ['go', direction]",)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 syntax needs 3.12")
def test_pep695_type_params_and_alias():
    m = ok(
        """
        type Vec = list[float]
        def first[T](xs: list[T]) -> T: return xs[0]
        class Box[T]: pass
        """
    )
    assert "type_alias" in codes(m)
    assert m.get_function("first").type_params == ("T",)
    assert m.get_class("Box").type_params == ("T",)


@pytest.mark.skipif(sys.version_info >= (3, 12), reason="only older parsers reject PEP 695")
def test_pep695_is_syntax_error_on_older_parser():
    m = ex("type Vec = list[float]\n")
    assert m.status is ExtractionStatus.SYNTAX_ERROR
    assert "parsed with Python" in m.diagnostics[0].message


# --------------------------------------------------------------------------
# Errors and limits
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src, exc_name, line",
    [
        ("def f(:\n    pass\n", "SyntaxError", 1),
        ("x = 1\ndef f():\nreturn 1\n", "IndentationError", 3),
        ("class C\n", "SyntaxError", 1),
    ],
)
def test_syntax_errors_are_structured(src, exc_name, line):
    m = ex(src)
    assert m.status is ExtractionStatus.SYNTAX_ERROR
    assert m.syntax_error is not None and m.syntax_error.line == line
    assert m.functions == () and m.classes == ()
    d = m.diagnostics[0]
    assert d.code == "syntax_error" and d.severity.value == "error" and d.path == P
    assert d.message.startswith(exc_name)


def test_null_byte_is_syntax_error_not_crash():
    m = ex("x = 1\x00\n")
    assert m.status is ExtractionStatus.SYNTAX_ERROR
    assert m.syntax_error is not None


def test_node_limit():
    m = ex("x = [" + ", ".join(["1"] * 100) + "]\n", config=AstConfig(max_ast_nodes=50))
    assert m.status is ExtractionStatus.TOO_COMPLEX
    assert m.diagnostics[0].code == "ast_too_complex"
    assert m.node_count > 50


def test_deep_nesting_does_not_crash():
    src = "x = " + "(" * 150 + "1" + ")" * 150 + "\n" + "y = " + "-" * 20000 + "1\n"
    m = ex(src)
    assert m.status in (ExtractionStatus.SYNTAX_ERROR, ExtractionStatus.TOO_DEEP)
    assert m.diagnostics


def test_timeout(monkeypatch):
    import projecttrans_rl.analyzer.ast_extractor as mod

    times = iter([0.0] + [1e9] * 10_000)
    monkeypatch.setattr(mod.time, "monotonic", lambda: next(times))
    m = ex("\n".join(f"v{i} = f({i})" for i in range(400)) + "\n", config=AstConfig(max_file_seconds=1))
    assert m.status is ExtractionStatus.TIMEOUT
    assert m.functions == () and m.calls == ()


# --------------------------------------------------------------------------
# Spans, determinism, safety
# --------------------------------------------------------------------------


def test_source_spans():
    m = ok("\n\nclass A:\n    def f(self,\n          x):\n        pass\n")
    a, f = m.get_class("A"), m.get_function("A.f")
    assert (a.span.line, a.span.column, a.span.end_line) == (3, 0, 6)
    assert (f.span.line, f.span.column, f.span.end_line) == (4, 4, 6)
    assert f.parameters[1].span.line == 5


def test_deterministic_and_json_serializable():
    src = textwrap.dedent(
        """
        import os
        class A(B):
            def __init__(self): self.x = f(1)
        def g(*a, **k): return lambda: eval('1')
        """
    )
    a = extract_module(src, P).to_dict()
    b = extract_module(src, P).to_dict()
    assert a == b
    text = json.dumps(a, sort_keys=True)
    data = json.loads(text)
    assert data["status"] == "ok"
    assert data["classes"][0]["instance_attribute_names"] == ["x"]
    assert data["functions"][0]["parameters"][0]["kind"] == "positional_or_keyword"
    assert data["counts"]["functions"] == 2


def test_source_is_never_executed(tmp_path):
    marker = tmp_path / "pwned"
    payload = f"open({str(marker)!r}, 'w').write('x')"
    src = f"""
{payload}
@(lambda f: {payload})
def f(x={payload}):
    {payload}
class C(metaclass=type({payload!r}, (), {{}})):
    attr = {payload}
"""
    m = ex(src)
    assert m.status is ExtractionStatus.OK
    assert not marker.exists()
