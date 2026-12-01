"""Stage 3: symbol tables and name/attribute resolution."""

from __future__ import annotations

from resolution_helpers import analyze, call, ids, ref, status


# --------------------------------------------------------------------------
# Scopes
# --------------------------------------------------------------------------


def test_local_enclosing_global_and_builtin(make_repo):
    r = analyze(make_repo, {"m.py": """
        G = 1
        def outer(p):
            e = 2
            def inner():
                l = 3
                return l, e, p, G, len, undefined_name
            return inner
    """})
    assert ids(ref(r, "m.py", "l")) == ["sym:m.py::outer.<locals>.inner.<locals>.l"]
    assert "local" in ref(r, "m.py", "l").evidence
    assert ids(ref(r, "m.py", "e")) == ["sym:m.py::outer.<locals>.e"]
    assert "enclosing" in ref(r, "m.py", "e").evidence
    p = ref(r, "m.py", "p")
    assert ids(p) == ["sym:m.py::outer.<locals>.p"] and p.targets[0].kind.value == "parameter"
    assert ids(ref(r, "m.py", "G")) == ["sym:m.py::G"] and "global" in ref(r, "m.py", "G").evidence
    assert status(ref(r, "m.py", "len")) == "builtin"
    u = ref(r, "m.py", "undefined_name")
    assert status(u) == "unresolved" and "not bound" in u.reason


def test_function_local_shadows_global_everywhere_in_function(make_repo):
    r = analyze(make_repo, {"m.py": """
        import json
        x = 1
        def f():
            print(x)      # UnboundLocalError at runtime: x is local to f
            x = 2
        def g(json):      # parameter shadows the import
            return json.dumps
    """})
    assert ids(ref(r, "m.py", "x")) == ["sym:m.py::f.<locals>.x"]
    jd = ref(r, "m.py", "json.dumps")
    assert status(jd) == "partial" and ids(jd) == ["sym:m.py::g.<locals>.json"]
    assert jd.unresolved_suffix == "dumps"


def test_global_and_nonlocal_declarations(make_repo):
    r = analyze(make_repo, {"m.py": """
        counter = 0
        def bump():
            global counter
            counter += 1
            return counter
        def outer():
            n = 0
            def inc():
                nonlocal n
                n += 1
                return n
            return inc
        def bad():
            nonlocal zzz
    """})
    assert ids(ref(r, "m.py", "counter")) == ["sym:m.py::counter"]
    assert ids(ref(r, "m.py", "n")) == ["sym:m.py::outer.<locals>.n"]
    m = r.get("m.py")
    module_table = next(s for s in m.scopes if s.kind == "module")
    counter = next(s for s in module_table.symbols if s.name == "counter")
    assert {d.declared_in for d in counter.definitions} == {"module:m.py", "sym:m.py::bump"}
    inc_table = next(s for s in m.scopes if s.scope_id.endswith("inc"))
    assert inc_table.nonlocal_names == ("n",) and inc_table.symbols == ()
    # bad() has a SyntaxError for CPython's compiler but parses; we diagnose it.
    assert any(d.code == "nonlocal_without_binding" for d in r.diagnostics)


def test_class_scope_is_invisible_to_methods(make_repo):
    r = analyze(make_repo, {"m.py": """
        size = "module"
        class C:
            size = "class"
            alias = size
            def m(self):
                return size
    """})
    refs = [x.resolution for x in r.get("m.py").references if x.dotted == "size"]
    assert ids(refs[0]) == ["sym:m.py::C.size"]       # class body sees class binding
    assert ids(refs[1]) == ["sym:m.py::size"]         # method skips class scope


def test_comprehension_and_lambda_variables_are_inner(make_repo):
    r = analyze(make_repo, {"m.py": "x = 1\nys = [x for x in range(3)]\nf = lambda x: x\n"})
    inner = [x.resolution for x in r.get("m.py").references if x.dotted == "x"]
    assert [status(i) for i in inner] == ["local_inner", "local_inner"]


# --------------------------------------------------------------------------
# Shadowing, redefinition, conditional definitions
# --------------------------------------------------------------------------


def test_duplicate_definitions_are_ambiguous(make_repo):
    r = analyze(make_repo, {"m.py": """
        def f(): return 1
        def f(): return 2
        f()
    """})
    c = call(r, "m.py", "f")
    assert status(c.resolution) == "ambiguous"
    assert ids(c.resolution) == ["sym:m.py::f", "sym:m.py::f#2"]
    assert "multiple_definitions" in c.resolution.evidence


def test_conditional_definitions(make_repo):
    r = analyze(make_repo, {"m.py": """
        import sys
        if sys.platform == "win32":
            def path_sep(): return "\\\\"
        else:
            def path_sep(): return "/"
        if DEBUG:
            def trace(): pass
        try:
            from ujson import loads
        except ImportError:
            from json import loads
        path_sep(); trace(); loads("1")
    """})
    ps = call(r, "m.py", "path_sep").resolution
    assert status(ps) == "ambiguous" and len(ps.targets) == 2 and "conditional" in ps.evidence
    tr = call(r, "m.py", "trace").resolution
    assert status(tr) == "resolved" and "conditional" in tr.evidence
    ld = call(r, "m.py", "loads").resolution
    assert status(ld) == "ambiguous"
    assert ids(ld) == ["external:json.loads", "external:ujson.loads"]


def test_variable_reassignment_is_one_symbol(make_repo):
    r = analyze(make_repo, {"m.py": "x = 1\nx = x + 1\nprint(x)\n"})
    res = [x.resolution for x in r.get("m.py").references if x.dotted == "x"]
    assert all(status(v) == "resolved" and ids(v) == ["sym:m.py::x"] for v in res)


def test_function_shadowed_by_assignment_is_ambiguous(make_repo):
    r = analyze(make_repo, {"m.py": "def f(): pass\nf = wrap(f)\nf()\n"})
    res = call(r, "m.py", "f").resolution
    assert status(res) == "ambiguous"
    assert {t.kind.value for t in res.targets} == {"function", "variable"}


# --------------------------------------------------------------------------
# Classes, methods, attributes
# --------------------------------------------------------------------------


def test_self_methods_attributes_and_inheritance(make_repo):
    r = analyze(make_repo, {"shapes.py": """
        from ext_lib import ExternalBase
        class Base:
            kind = "base"
            def describe(self): return self.kind
        class Square(Base):
            def __init__(self, side):
                self.side = side
            def area(self):
                return self.side * self.side
            def show(self):
                self.describe()
                self.area()
                self.side.bit_length()
                self.missing()
            @classmethod
            def unit(cls):
                return cls(1)
            @staticmethod
            def util(self):
                return self.area()
        class Plugin(ExternalBase):
            def run(self):
                self.setup()
        Square.area
        Square.unit()
    """})
    assert ids(call(r, "shapes.py", "self.describe").resolution) == ["sym:shapes.py::Base.describe"]
    d = call(r, "shapes.py", "self.describe").resolution
    assert {"receiver_assumed", "inherited", "c3_mro"} <= set(d.evidence)
    assert "approximate_mro" not in d.evidence  # depth-first lookup replaced by C3 (audit)
    a = call(r, "shapes.py", "self.area").resolution
    assert ids(a) == ["sym:shapes.py::Square.area"] and a.targets[0].kind.value == "method"
    side = ref(r, "shapes.py", "self.side.bit_length")
    assert status(side) == "partial" and ids(side) == ["sym:shapes.py::Square.side"]
    assert "instance_attribute" in side.evidence and side.unresolved_suffix == "bit_length"
    missing = call(r, "shapes.py", "self.missing").resolution
    assert status(missing) == "unresolved" and "not defined on Square" in missing.reason
    kind = ref(r, "shapes.py", "self.kind")
    assert ids(kind) == ["sym:shapes.py::Base.kind"] and kind.targets[0].kind.value == "attribute"
    # staticmethod first parameter is not a receiver
    assert status(call(r, "shapes.py", "self.area", nth=1).resolution) == "partial"
    # unknown external base: not guessed
    setup = call(r, "shapes.py", "self.setup").resolution
    assert status(setup) == "unresolved" and "unknown_base" in setup.evidence
    assert ids(ref(r, "shapes.py", "Square.area")) == ["sym:shapes.py::Square.area"]
    assert ids(call(r, "shapes.py", "Square.unit").resolution) == ["sym:shapes.py::Square.unit"]
    assert ids(call(r, "shapes.py", "cls").resolution) == ["sym:shapes.py::Square.unit.<locals>.cls"]


def test_rebound_receiver_is_not_assumed(make_repo):
    r = analyze(make_repo, {"m.py": """
        class C:
            def m(self):
                self = other()
                self.go()
            def go(self): pass
    """})
    assert status(call(r, "m.py", "self.go").resolution) == "partial"


def test_nested_class_access_and_class_getattr(make_repo):
    r = analyze(make_repo, {"m.py": """
        class Outer:
            class Inner:
                def m(self): pass
        class Proxy:
            def __getattr__(self, name): ...
        Outer.Inner.m
        Proxy.anything
    """})
    assert ids(ref(r, "m.py", "Outer.Inner.m")) == ["sym:m.py::Outer.Inner.m"]
    assert status(ref(r, "m.py", "Proxy.anything")) == "dynamic"


# --------------------------------------------------------------------------
# Symbol tables
# --------------------------------------------------------------------------


def test_symbol_tables_structure(make_repo):
    r = analyze(make_repo, {"m.py": """
        import os
        class C:
            x = 1
            def m(self, a): b = a
    """})
    scopes = {s.scope_id: s for s in r.get("m.py").scopes}
    assert set(scopes) == {"module:m.py", "sym:m.py::C", "sym:m.py::C.m"}
    assert [s.symbol_id for s in scopes["module:m.py"].symbols] == ["sym:m.py::C", "sym:m.py::os"]
    assert [s.symbol_id for s in scopes["sym:m.py::C"].symbols] == ["sym:m.py::C.m", "sym:m.py::C.x"]
    method = scopes["sym:m.py::C.m"]
    assert method.parent_id == "sym:m.py::C" and method.kind == "function"
    assert [s.name for s in method.symbols] == ["a", "b", "self"]
    os_def = scopes["module:m.py"].symbols[1].definitions[0]
    assert os_def.kind == "import" and os_def.imported_name == "os" and os_def.span.line == 2
