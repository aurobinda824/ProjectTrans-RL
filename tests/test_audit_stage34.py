"""Stage 3-4 correctness audit: schema compatibility, C3 MRO, wildcard
uncertainty and dependency-graph semantics (regression tests)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from projecttrans_rl.analyzer import extract_repository, resolve_project
from projecttrans_rl.analyzer.serialization import (
    SchemaCompatibilityError,
    load_repository_ast,
)

from resolution_helpers import analyze, call, edges, ids, ref, status

FIXTURE = Path(__file__).parent / "fixtures" / "ast_stage2_commit_70c971e.json"


# ==========================================================================
# 1. Schema compatibility
# ==========================================================================


def _subset_equal(old, new, path="$"):
    """Every key/value present in ``old`` is present and equal in ``new``."""
    if isinstance(old, dict):
        assert isinstance(new, dict), path
        for k, v in old.items():
            assert k in new, f"{path}.{k} missing"
            _subset_equal(v, new[k], f"{path}.{k}")
    elif isinstance(old, list):
        assert isinstance(new, list) and len(old) == len(new), path
        for i, (a, b) in enumerate(zip(old, new)):
            _subset_equal(a, b, f"{path}[{i}]")
    else:
        assert old == new, f"{path}: {old!r} != {new!r}"


def test_revision1_artifact_from_stage2_commit_is_readable():
    text = FIXTURE.read_text()
    old = json.loads(text)
    assert "schema_revision" not in old and "bindings" not in old["modules"][0]
    repo = load_repository_ast(text)
    assert repo.schema_revision == 1
    assert [m.path for m in repo.modules] == ["pkg/__init__.py", "pkg/bad.py", "pkg/core.py"]
    core = repo.get("pkg/core.py")
    assert core.get_function("Engine.run").is_async
    assert core.get_class("Engine").instance_attribute_names == ("speed",)
    assert repo.get("pkg/bad.py").syntax_error.line == 1
    old_core = next(f for f in old["scan"]["files"] if f["path"] == "pkg/core.py")
    assert repo.scan.get("pkg/core.py").sha256 == old_core["sha256"]
    # Re-serialization keeps every old key and value; only new optional keys are added.
    _subset_equal(old, json.loads(repo.to_json()))


def test_revision1_artifact_is_refused_by_resolver():
    repo = load_repository_ast(FIXTURE.read_text())
    with pytest.raises(SchemaCompatibilityError, match="revision >= 2"):
        resolve_project(repo)


def test_current_artifact_round_trips_byte_for_byte(make_repo):
    repo = make_repo({"pkg/__init__.py": "from .m import *\n__all__ = ['f']\n",
                      "pkg/m.py": "class A:\n    def f(self, x: int = 1):\n        self.y = [i for i in x]\n"})
    original = extract_repository(repo)
    text = original.to_json()
    loaded = load_repository_ast(text)
    assert loaded.schema_revision == 2
    assert loaded.to_json() == text
    assert json.loads(text)["schema_revision"] == 2
    # Loaded artifacts are usable for resolution and give identical output.
    assert resolve_project(loaded).to_json() == resolve_project(original).to_json()


def test_reader_ignores_unknown_keys_and_rejects_other_majors():
    data = json.loads(FIXTURE.read_text())
    data["future_field"] = {"x": 1}
    data["modules"][0]["another_future_field"] = []
    assert load_repository_ast(data).schema_revision == 1
    with pytest.raises(SchemaCompatibilityError, match="schema_version"):
        load_repository_ast({**data, "schema_version": "2"})
    with pytest.raises(SchemaCompatibilityError, match="kind"):
        load_repository_ast({**data, "kind": "projecttrans_rl.repository_scan"})


def test_resolution_artifact_declares_revision(make_repo):
    r = analyze(make_repo, {"a.py": "x = 1\n"})
    data = json.loads(r.to_json())
    # Revision 2: audit; revision 3: Stage 6 `unbound_name` evidence tag.
    assert (data["schema_version"], data["schema_revision"]) == ("1", 3)
    assert data["module_graph"]["order_kind"] == "translation_dependency_order"


# ==========================================================================
# 2. C3 method resolution order
# ==========================================================================


def _cpython_owner(src: str, cls: str, attr: str) -> str:
    """Oracle: which class CPython finds ``attr`` on. Executes only this test's
    own fixture snippet, never analyzed repository code."""
    ns: dict = {}
    exec(compile(textwrap.dedent(src), "<oracle>", "exec"), ns)  # noqa: S102 - test oracle
    for klass in ns[cls].__mro__:
        if attr in vars(klass):
            return klass.__qualname__
    raise AssertionError("attribute not found by CPython")


HIERARCHY = """
class A:
    def m(self): pass
    def only_a(self): pass
class B(A):
    def b(self): pass
class C(A):
    def m(self): pass
    def b(self): pass
class D(B, C):
    pass
class E(C, B):
    pass
class F(D):
    def only_a(self): pass
"""


@pytest.mark.parametrize(
    "cls, attr",
    [("D", "m"), ("D", "b"), ("D", "only_a"), ("E", "m"), ("E", "b"), ("F", "m"), ("F", "only_a"), ("B", "m")],
)
def test_c3_matches_cpython(make_repo, cls, attr):
    src = HIERARCHY
    r = analyze(make_repo, {"m.py": src + f"\n{cls}.{attr}\n"})
    res = ref(r, "m.py", f"{cls}.{attr}")
    assert status(res) == "resolved"
    owner = _cpython_owner(src, cls, attr)
    assert ids(res) == [f"sym:m.py::{owner}.{attr}"]


def test_diamond_regression_depth_first_was_wrong(make_repo):
    # Depth-first traversal (pre-audit) returned A.m; CPython's C3 gives C.m.
    r = analyze(make_repo, {"m.py": """
        class A:
            def m(self): pass
        class B(A): pass
        class C(A):
            def m(self): pass
        class D(B, C): pass
        D.m
    """})
    res = ref(r, "m.py", "D.m")
    assert ids(res) == ["sym:m.py::C.m"] and "c3_mro" in res.evidence


def test_single_inheritance_and_subclass_override(make_repo):
    r = analyze(make_repo, {"m.py": """
        class Base:
            def run(self):
                return self.step()
            def step(self): pass
            def fixed(self): pass
            def go(self):
                return self.fixed()
        class Child(Base):
            def step(self): pass
        Child.run
        Child.step
        Base.step
    """})
    assert ids(ref(r, "m.py", "Child.run")) == ["sym:m.py::Base.run"]
    assert ids(ref(r, "m.py", "Child.step")) == ["sym:m.py::Child.step"]
    assert ids(ref(r, "m.py", "Base.step")) == ["sym:m.py::Base.step"]       # explicit class access is exact
    # self.step() inside Base: the receiver may be a Child -> not a single target.
    dispatch = call(r, "m.py", "self.step").resolution
    assert status(dispatch) == "ambiguous"
    assert ids(dispatch) == ["sym:m.py::Base.step", "sym:m.py::Child.step"]
    assert "overridden_in_subclass" in dispatch.evidence
    # No subclass overrides fixed() -> still resolved.
    assert ids(call(r, "m.py", "self.fixed").resolution) == ["sym:m.py::Base.fixed"]
    graph = {(e.source, e.target, e.status.value) for e in r.call_graph.edges}
    assert ("sym:m.py::Base.run", "sym:m.py::Child.step", "ambiguous") in graph


@pytest.mark.parametrize(
    "src, fragment",
    [
        ("class A: pass\nclass B: pass\nclass X(A, B): pass\nclass Y(B, A): pass\nclass Z(X, Y):\n    pass\nZ.anything\n",
         "no consistent C3 linearization"),
        ("class A: pass\nclass W(A, A): pass\nW.anything\n", "duplicate base class"),
        ("class P(Q): pass\nclass Q(P): pass\nP.anything\n", "inherits from itself"),
    ],
)
def test_mro_that_cpython_rejects_is_unresolved(make_repo, src, fragment):
    r = analyze(make_repo, {"m.py": src})
    dotted = src.strip().splitlines()[-1]
    res = ref(r, "m.py", dotted)
    assert status(res) == "unresolved" and "inconsistent_mro" in res.evidence
    assert fragment in res.reason


def test_inconsistent_mro_really_is_rejected_by_cpython():
    with pytest.raises(TypeError):
        exec("class A: pass\nclass B: pass\nclass X(A, B): pass\nclass Y(B, A): pass\nclass Z(X, Y): pass\n", {})  # noqa: S102


def test_unknown_base_before_known_definition_is_not_selected(make_repo):
    r = analyze(make_repo, {"m.py": """
        from external_lib import ExtBase
        class Local:
            def m(self): pass
        class First(ExtBase, Local): pass
        class Second(Local, ExtBase): pass
        class Generic_(typing.Generic[T], Local): pass
        First.m
        Second.m
        Second.unknown
    """})
    first = ref(r, "m.py", "First.m")
    assert status(first) == "ambiguous" and "unknown_base_precedes" in first.evidence
    assert ids(first) == ["sym:m.py::Local.m"]
    assert ids(ref(r, "m.py", "Second.m")) == ["sym:m.py::Local.m"]
    assert "unknown_base" in ref(r, "m.py", "Second.unknown").evidence


def test_inherited_instance_attribute_and_object_base(make_repo):
    r = analyze(make_repo, {"m.py": """
        class Base(object):
            def __init__(self):
                self.size = 1
        class Child(Base):
            def show(self):
                return self.size
    """})
    res = ref(r, "m.py", "self.size")
    assert ids(res) == ["sym:m.py::Base.size"] and {"inherited", "instance_attribute"} <= set(res.evidence)


# ==========================================================================
# 3. Wildcard uncertainty
# ==========================================================================


WILD = {
    "a.py": "__all__ = ['f', 'shared']\ndef f(): pass\ndef shared(): pass\ndef hidden(): pass\n",
    "b.py": "def g(): pass\ndef shared(): pass\n",
    "dyn.py": "__all__ = compute()\n",
}


def test_multiple_wildcards_and_collisions(make_repo):
    r = analyze(make_repo, {**WILD, "use.py": "from a import *\nfrom b import *\nf(); g(); shared(); hidden()\n"})
    assert ids(call(r, "use.py", "f").resolution) == ["sym:a.py::f"]
    assert ids(call(r, "use.py", "g").resolution) == ["sym:b.py::g"]
    col = call(r, "use.py", "shared").resolution
    assert status(col) == "ambiguous" and "wildcard_collision" in col.evidence
    assert ids(col) == ["sym:a.py::shared", "sym:b.py::shared"]
    hid = call(r, "use.py", "hidden").resolution
    assert status(hid) == "unresolved" and "wildcard_origin_unknown" not in hid.evidence


def test_unknown_origin_is_distinct_from_ambiguity(make_repo):
    r = analyze(make_repo, {**WILD,
                            "ext.py": "from os.path import *\njoin('a')\n",
                            "mixed.py": "from a import *\nfrom os.path import *\nf(); zzz()\n",
                            "dynuse.py": "from dyn import *\nanything()\n"})
    j = call(r, "ext.py", "join").resolution
    assert (status(j), ids(j), j.possible_origins) == ("unresolved", [], ("external:os.path",))
    assert "wildcard_origin_unknown" in j.evidence and "ambiguous" != status(j)
    # Known candidate + unknown origin: genuinely ambiguous, both reported.
    f = call(r, "mixed.py", "f").resolution
    assert status(f) == "ambiguous" and ids(f) == ["sym:a.py::f"] and f.possible_origins == ("external:os.path",)
    z = call(r, "mixed.py", "zzz").resolution
    assert status(z) == "unresolved" and z.possible_origins == ("external:os.path",)
    d = call(r, "dynuse.py", "anything").resolution
    assert status(d) == "unresolved" and d.possible_origins == ("file:dyn.py",)


def test_explicit_binding_versus_wildcard(make_repo):
    r = analyze(make_repo, {**WILD,
                            "over.py": "def f(): pass\nfrom a import *\nf()\n",
                            "maybe.py": "def join(): pass\nfrom os.path import *\njoin()\n",
                            "safe.py": "def g2(): pass\nfrom a import *\ng2()\n"})
    over = call(r, "over.py", "f").resolution
    assert status(over) == "ambiguous" and "wildcard_collision" in over.evidence
    assert ids(over) == ["sym:a.py::f", "sym:over.py::f"]
    maybe = call(r, "maybe.py", "join").resolution
    assert status(maybe) == "resolved" and ids(maybe) == ["sym:maybe.py::join"]
    assert "may_be_shadowed_by_wildcard" in maybe.evidence and maybe.possible_origins == ("external:os.path",)
    safe = call(r, "safe.py", "g2").resolution
    assert status(safe) == "resolved" and not safe.possible_origins


def test_static_all_and_public_names(make_repo):
    r = analyze(make_repo, {**WILD,
                            "noall.py": "def pub(): pass\ndef _priv(): pass\n",
                            "u.py": "from a import *\nfrom noall import *\nf(); pub(); _priv()\n"})
    assert ids(call(r, "u.py", "f").resolution) == ["sym:a.py::f"]
    assert ids(call(r, "u.py", "pub").resolution) == ["sym:noall.py::pub"]
    assert status(call(r, "u.py", "_priv").resolution) == "unresolved"


# ==========================================================================
# 4. Dependency graph semantics
# ==========================================================================


def test_edge_direction_and_order_direction(make_repo):
    r = analyze(make_repo, {"low.py": "", "high.py": "import low\n"})
    e = edges(r.module_graph.graph, "import", "file:high.py")
    assert [(x.source, x.target) for x in e] == [("file:high.py", "file:low.py")]   # importer -> imported
    assert r.module_graph.dependency_order == (("file:low.py",), ("file:high.py",))  # dependencies first
    assert r.module_graph.order_kind == "translation_dependency_order"


def test_self_import_and_multi_module_cycle(make_repo):
    r = analyze(make_repo, {
        "selfish.py": "import selfish\n",
        "a.py": "import b\n", "b.py": "import c\n", "c.py": "import a\n",
        "top.py": "import a\n",
    })
    sccs = r.module_graph.strongly_connected_components
    assert ("file:selfish.py",) in sccs
    assert ("file:a.py", "file:b.py", "file:c.py") in sccs
    order = r.module_graph.dependency_order
    assert order.index(("file:a.py", "file:b.py", "file:c.py")) < order.index(("file:top.py",))
    flat = [n for g in order for n in g]
    assert sorted(flat) == sorted(set(flat))  # every module exactly once


def test_package_init_regressions(make_repo):
    r = analyze(make_repo, {
        # pre-audit: spurious cycle __init__ <-> core via a package_init edge to the importer's own package
        "pkg/__init__.py": "from pkg.core import Engine\nfrom .a import A\nVERSION = 1\n",
        "pkg/core.py": "import pkg.util\nclass Engine: pass\n",
        "pkg/util.py": "",
        # pre-audit: spurious cycle __init__ <-> a via `from . import sibling`
        "pkg/a.py": "from . import helpers\nfrom pkg import util\nclass A: pass\n",
        "pkg/helpers.py": "",
        "pkg/b.py": "from . import VERSION\n",
        # pre-audit: relative import did not record pkg/sub2/__init__ initialization
        "pkg/sub1/__init__.py": "", "pkg/sub1/x.py": "from ..sub2.y import z\n",
        "pkg/sub2/__init__.py": "", "pkg/sub2/y.py": "z = 1\n",
        "main.py": "import pkg.sub2.y\nfrom pkg import util\n",
    })
    mg = r.module_graph
    assert mg.strongly_connected_components == ()
    g = {(e.source, e.target, e.kind) for e in mg.graph.edges}
    assert ("file:pkg/core.py", "file:pkg/__init__.py", "package_init") not in g
    assert not any(s == "file:pkg/a.py" and t == "file:pkg/__init__.py" for s, t, _ in g)
    assert ("file:pkg/b.py", "file:pkg/__init__.py", "from_import") in g          # real namespace read
    assert ("file:pkg/sub1/x.py", "file:pkg/sub2/__init__.py", "package_init") in g
    assert ("file:main.py", "file:pkg/__init__.py", "package_init") in g
    assert ("file:main.py", "file:pkg/sub2/__init__.py", "package_init") in g
    flat = [n for grp in mg.dependency_order for n in grp]
    assert flat.index("file:pkg/core.py") < flat.index("file:pkg/__init__.py")
    assert flat.index("file:pkg/__init__.py") < flat.index("file:main.py")


def test_namespace_packages_have_no_init_edges_and_no_order_slot(make_repo):
    r = analyze(make_repo, {"ns/sub/__init__.py": "", "ns/sub/m.py": "", "ns/top.py": "",
                            "main.py": "import ns.sub.m\nimport ns.top\n"})
    g = {(e.target, e.kind) for e in edges(r.module_graph.graph, source="file:main.py")}
    assert ("file:ns/sub/__init__.py", "package_init") in g
    assert not any(t.startswith("pkg:") and k == "package_init" for t, k in g)
    flat = [n for grp in r.module_graph.dependency_order for n in grp]
    assert all(n.startswith("file:") for n in flat)
    assert any(n.id == "pkg:ns" for n in r.module_graph.graph.nodes)  # still a graph node


def test_excluded_edges_create_no_order_constraints(make_repo):
    r = analyze(make_repo, {
        "a.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import b\nimport importlib\nimportlib.import_module('c')\n",
        "b.py": "import a\n",
        "c.py": "import a\n",
        "pkg/__init__.py": "", "src/pkg/__init__.py": "import d\n",   # ambiguous module name `pkg`
        "d.py": "import pkg\n",
    })
    mg = r.module_graph
    assert mg.strongly_connected_components == ()
    kinds = {(e.source, e.target): e.status.value for e in mg.graph.edges}
    assert kinds[("file:a.py", "file:c.py")] == "dynamic"
    assert kinds[("file:d.py", "file:pkg/__init__.py")] == "ambiguous"
    assert kinds[("file:d.py", "file:src/pkg/__init__.py")] == "ambiguous"


def test_order_is_deterministic_regardless_of_creation_order(make_repo):
    spec = {"z.py": "", "y.py": "import z\n", "x.py": "", "w.py": "import x, y\n", "v.py": ""}
    one = analyze(make_repo, spec, name="one/repo")
    two = analyze(make_repo, dict(reversed(list(spec.items()))), name="two/repo")
    assert one.module_graph.dependency_order == two.module_graph.dependency_order
    assert one.module_graph.dependency_order == (
        ("file:v.py",), ("file:x.py",), ("file:z.py",), ("file:y.py",), ("file:w.py",),
    )
    assert one.to_json() == two.to_json()


def test_order_edge_exclusion_is_configurable(make_repo):
    from projecttrans_rl.config import ConfigError, ResolutionConfig

    spec = {"a.py": "import b\n", "b.py": "def f():\n    import a\n"}
    repo = make_repo(spec)
    assert ResolutionConfig().order_exclude_evidence == ("type_checking_only", "lazy")  # default
    with_lazy = resolve_project(extract_repository(repo), ResolutionConfig(order_exclude_evidence=("type_checking_only",)))
    assert with_lazy.module_graph.strongly_connected_components == (("file:a.py", "file:b.py"),)
    no_lazy = resolve_project(extract_repository(repo))
    assert no_lazy.module_graph.strongly_connected_components == ()
    assert no_lazy.module_graph.dependency_order == (("file:b.py",), ("file:a.py",))
    assert any(e.kind == "import" and "lazy" in e.evidence for e in no_lazy.module_graph.graph.edges)  # kept in graph
    with pytest.raises(ConfigError, match="unknown tag"):
        ResolutionConfig(order_exclude_evidence=("bogus",))
