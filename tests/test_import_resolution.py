"""Stage 3: import resolution, packages, wildcard and dynamic imports."""

from __future__ import annotations

import sys

import pytest

from resolution_helpers import analyze, call, edges, ids, imp, ref, status


def test_absolute_imports_and_aliases(make_repo):
    r = analyze(make_repo, {
        "pkg/__init__.py": "",
        "pkg/util.py": "def helper(): pass\nCONST = 1\n",
        "pkg/sub/__init__.py": "",
        "pkg/sub/deep.py": "def go(): pass\n",
        "main.py": """
            import pkg.util
            import pkg.sub.deep as deep
            from pkg.util import helper as h, CONST
            import pkg.util as U
            pkg.util.helper()
            deep.go()
            h()
            U.CONST
        """,
    })
    pkg = imp(r, "main.py", "pkg")
    assert ids(pkg.resolution) == ["file:pkg/__init__.py"]          # `import pkg.util` binds `pkg`
    assert ids(pkg.module_resolution) == ["file:pkg/util.py"]
    assert ids(imp(r, "main.py", "deep").resolution) == ["file:pkg/sub/deep.py"]
    assert ids(imp(r, "main.py", "h").resolution) == ["sym:pkg/util.py::helper"]
    assert ids(imp(r, "main.py", "CONST").resolution) == ["sym:pkg/util.py::CONST"]
    pu = call(r, "main.py", "pkg.util.helper").resolution
    assert ids(pu) == ["sym:pkg/util.py::helper"] and "submodule_attribute" in pu.evidence
    assert ids(call(r, "main.py", "deep.go").resolution) == ["sym:pkg/sub/deep.py::go"]
    assert ids(call(r, "main.py", "h").resolution) == ["sym:pkg/util.py::helper"]
    assert ids(ref(r, "main.py", "U.CONST")) == ["sym:pkg/util.py::CONST"]
    # Importing pkg.sub.deep executes pkg/__init__ and pkg/sub/__init__.
    inits = {e.target for e in edges(r.module_graph.graph, "package_init", "file:main.py")}
    assert inits == {"file:pkg/__init__.py", "file:pkg/sub/__init__.py"}


def test_relative_imports(make_repo):
    r = analyze(make_repo, {
        "app/__init__.py": "from . import models\nfrom .models import User\n",
        "app/models.py": "class User: pass\n",
        "app/api/__init__.py": "",
        "app/api/views.py": """
            from ..models import User
            from .. import models
            from . import helpers
            from ...outside import thing
            from .missing import nothing
        """,
        "app/api/helpers.py": "",
    })
    v = "app/api/views.py"
    assert ids(imp(r, v, "User").resolution) == ["sym:app/models.py::User"]
    assert "relative" in imp(r, v, "User").resolution.evidence
    assert ids(imp(r, v, "models").resolution) == ["file:app/models.py"]
    assert ids(imp(r, v, "helpers").resolution) == ["file:app/api/helpers.py"]
    beyond = imp(r, v, "thing")
    assert status(beyond.resolution) == "unresolved" and "beyond the top-level package" in beyond.resolution.reason
    assert status(imp(r, v, "nothing").resolution) == "unresolved"
    assert ids(imp(r, "app/__init__.py", "models").resolution) == ["file:app/models.py"]
    codes = [(d.path, d.code) for d in r.diagnostics]
    assert (v, "unresolved_internal_import") in codes


def test_reexport_through_package_init(make_repo):
    r = analyze(make_repo, {
        "lib/__init__.py": "from .core import Engine as Engine\nfrom .core import *\n",
        "lib/core.py": "__all__ = ['Engine', 'start']\nclass Engine: pass\ndef start(): pass\ndef _private(): pass\n",
        "app.py": "from lib import Engine, start\nimport lib\nlib.Engine()\nlib._private\n",
    })
    e = imp(r, "app.py", "Engine").resolution
    assert ids(e) == ["sym:lib/core.py::Engine"] and "reexport" in e.evidence
    s = imp(r, "app.py", "start").resolution
    assert ids(s) == ["sym:lib/core.py::start"] and "wildcard_import" in s.evidence
    assert ids(call(r, "app.py", "lib.Engine").resolution) == ["sym:lib/core.py::Engine"]
    assert status(ref(r, "app.py", "lib._private")) == "unresolved"   # not in __all__


def test_binding_in_package_wins_over_submodule(make_repo):
    r = analyze(make_repo, {
        "pkg/__init__.py": "def config(): pass\n",
        "pkg/config.py": "",
        "pkg/other.py": "",
        "main.py": "from pkg import config, other\n",
    })
    c = imp(r, "main.py", "config").resolution
    assert ids(c) == ["sym:pkg/__init__.py::config"] and "shadows_submodule" in c.evidence
    assert ids(imp(r, "main.py", "other").resolution) == ["file:pkg/other.py"]
    sub_edges = edges(r.module_graph.graph, "from_import_submodule", "file:main.py")
    assert [e.target for e in sub_edges] == ["file:pkg/other.py"]


def test_namespace_packages(make_repo):
    r = analyze(make_repo, {
        "ns/plugins/__init__.py": "",
        "ns/plugins/a.py": "def run(): pass\n",
        "ns/util.py": "X = 1\n",
        "main.py": "import ns.util\nfrom ns.plugins import a\nfrom ns import util\nns.util.X\n",
    })
    assert ids(imp(r, "main.py", "ns").resolution) == ["pkg:ns"]
    assert imp(r, "main.py", "ns").resolution.targets[0].kind.value == "namespace_package"
    assert ids(imp(r, "main.py", "a").resolution) == ["file:ns/plugins/a.py"]
    assert ids(imp(r, "main.py", "util").resolution) == ["file:ns/util.py"]
    assert ids(ref(r, "main.py", "ns.util.X")) == ["sym:ns/util.py::X"]
    names = {e.module_name: e.node_ids for e in r.module_index}
    assert names["ns"] == ("pkg:ns",)


def test_ambiguous_module_name_across_source_roots(make_repo):
    r = analyze(make_repo, {
        "pkg/__init__.py": "",
        "src/pkg/__init__.py": "",
        "main.py": "import pkg\n",
    })
    res = imp(r, "main.py", "pkg").resolution
    assert status(res) == "ambiguous"
    assert ids(res) == ["file:pkg/__init__.py", "file:src/pkg/__init__.py"]
    assert any(d.code == "ambiguous_module_name" for d in r.diagnostics)


def test_stub_and_source_map_to_one_module(make_repo):
    r = analyze(make_repo, {"m.py": "def f(): pass\n", "m.pyi": "def f() -> None: ...\n", "main.py": "import m\n"})
    assert ids(imp(r, "main.py", "m").resolution) == ["file:m.py"]
    entry = next(e for e in r.module_entries if e.node_id == "file:m.py")
    assert entry.stub_path == "m.pyi"


def test_external_imports_are_labelled(make_repo):
    r = analyze(make_repo, {
        "pkg/__init__.py": "",
        "main.py": "import os.path\nimport numpy as np\nfrom requests import get\nimport pkg.not_there\nnp.array([])\n",
    })
    os_ = imp(r, "main.py", "os").resolution
    assert status(os_) == "external" and ids(os_) == ["external:os"]
    if sys.version_info >= (3, 10):
        assert "stdlib" in os_.evidence
        assert "third_party_or_missing" in imp(r, "main.py", "np").resolution.evidence
    assert ids(imp(r, "main.py", "get").resolution) == ["external:requests.get"]
    assert ids(call(r, "main.py", "np.array").resolution) == ["external:numpy.array"]
    missing = next(i for i in r.get("main.py").imports if i.module == "pkg.not_there")
    assert status(missing.module_resolution) == "unresolved" and "internal_package" in missing.module_resolution.evidence
    targets = {e.target for e in edges(r.module_graph.graph, "import", "file:main.py")}
    assert {"external:os", "external:numpy", "unresolved:pkg.not_there"} <= targets


def test_local_module_shadowing_stdlib_is_flagged(make_repo):
    r = analyze(make_repo, {"json.py": "def loads(s): pass\n", "main.py": "import json\njson.loads('1')\n"})
    res = imp(r, "main.py", "json").resolution
    assert ids(res) == ["file:json.py"]
    if sys.version_info >= (3, 10):
        assert "shadows_stdlib" in res.evidence


# --------------------------------------------------------------------------
# Wildcards
# --------------------------------------------------------------------------


def test_wildcard_imports_are_conservative(make_repo):
    r = analyze(make_repo, {
        "with_all.py": "__all__ = ['a']\ndef a(): pass\ndef b(): pass\n",
        "no_all.py": "def pub(): pass\ndef _priv(): pass\nimport os\n",
        "dyn_all.py": "__all__ = make()\ndef d(): pass\n",
        "m1.py": "from with_all import *\na(); b()\n",
        "m2.py": "from no_all import *\npub(); _priv(); os\n",
        "m3.py": "from dyn_all import *\nd()\n",
        "m4.py": "from os.path import *\njoin('a')\nnever_defined()\n",
        "m5.py": "from with_all import *\nnever_defined()\n",
    })
    assert ids(call(r, "m1.py", "a").resolution) == ["sym:with_all.py::a"]
    assert status(call(r, "m1.py", "b").resolution) == "unresolved"            # not in __all__
    assert ids(call(r, "m2.py", "pub").resolution) == ["sym:no_all.py::pub"]
    assert status(call(r, "m2.py", "_priv").resolution) == "unresolved"        # underscore not exported
    assert ids(ref(r, "m2.py", "os")) == ["external:os"]                       # imported names are public too
    d = call(r, "m3.py", "d").resolution
    # dynamic __all__: never invented; origin unknown is reported as such (audit: was ambiguous/no targets)
    assert status(d) == "unresolved" and ids(d) == [] and "wildcard_origin_unknown" in d.evidence
    assert d.possible_origins == ("file:dyn_all.py",)
    j = call(r, "m4.py", "join").resolution
    assert status(j) == "unresolved" and ids(j) == [] and "external wildcard from os.path" in j.reason
    assert j.possible_origins == ("external:os.path",) and "wildcard_origin_unknown" in j.evidence
    assert status(call(r, "m5.py", "never_defined").resolution) == "unresolved"
    w = next(i for i in r.get("m1.py").imports if i.name == "*")
    assert status(w.resolution) == "resolved" and w.resolution.reason == "binds: a"
    assert status(next(i for i in r.get("m3.py").imports if i.name == "*").resolution) == "partial"


# --------------------------------------------------------------------------
# Dynamic imports
# --------------------------------------------------------------------------


def test_dynamic_imports(make_repo):
    r = analyze(make_repo, {
        "plugins/__init__.py": "",
        "plugins/a.py": "",
        "lazy.py": "def __getattr__(name): ...\n",
        "main.py": """
            import importlib
            import lazy
            mod = importlib.import_module("plugins.a")
            other = importlib.import_module(name)
            legacy = __import__("plugins")
            lazy.anything
        """,
    })
    dyn = {(e.target, e.status.value) for e in edges(r.module_graph.graph, "dynamic_import", "file:main.py")}
    assert dyn == {
        ("file:plugins/a.py", "dynamic"),
        ("dynamic:<runtime value>", "dynamic"),
        ("file:plugins/__init__.py", "dynamic"),
    }
    assert status(ref(r, "main.py", "lazy.anything")) == "dynamic"
    # Dynamic edges are evidence only: they never create import cycles/order constraints.
    assert r.module_graph.strongly_connected_components == ()


# --------------------------------------------------------------------------
# Malformed / partial repositories
# --------------------------------------------------------------------------


def test_malformed_repository_is_partially_resolved(make_repo):
    r = analyze(make_repo, {
        "good.py": "def ok(): pass\n",
        "broken.py": "def oops(:\n",
        "latin_bad.py": b"x = '\xff'\n",
        "main.py": "from broken import oops\nfrom good import ok\nimport broken\nok(); oops(); broken.oops()\n",
    })
    o = imp(r, "main.py", "oops").resolution
    assert status(o) == "unresolved" and "target_not_analyzed" in o.evidence
    assert ids(imp(r, "main.py", "broken").resolution) == ["file:broken.py"]
    assert ids(call(r, "main.py", "ok").resolution) == ["sym:good.py::ok"]
    assert status(call(r, "main.py", "broken.oops").resolution) == "unresolved"
    notes = {d.path for d in r.diagnostics if d.code == "module_not_analyzed"}
    assert notes == {"broken.py", "latin_bad.py"}
    assert r.get("broken.py").ast_status == "syntax_error" and r.get("broken.py").scopes[0].symbols == ()


@pytest.mark.parametrize("cycle_len", [2, 3])
def test_cyclic_reexports_terminate(make_repo, cycle_len):
    spec = {f"m{i}.py": f"from m{(i + 1) % cycle_len} import thing\n" for i in range(cycle_len)}
    r = analyze(make_repo, spec)
    res = imp(r, "m0.py", "thing").resolution
    assert status(res) == "unresolved" and "reexport_cycle" in res.evidence
