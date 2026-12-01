"""Stage 3: module/symbol/call graphs, SCCs, ordering, determinism, CLI."""

from __future__ import annotations

import io
import json

from projecttrans_rl.analyzer.graph_algorithms import condensation_order, strongly_connected_components
from projecttrans_rl.cli.main import EXIT_OK, EXIT_USAGE, main

from resolution_helpers import analyze, edges

# --------------------------------------------------------------------------
# Algorithms
# --------------------------------------------------------------------------


def test_scc_and_order_basic():
    g = {"a": {"b"}, "b": {"c"}, "c": {"a"}, "d": {"a"}, "e": set()}
    comps = strongly_connected_components("abcde", g)
    assert comps == [("a", "b", "c"), ("d",), ("e",)]
    assert condensation_order(comps, g) == [("a", "b", "c"), ("d",), ("e",)]


def test_order_dependencies_first_and_deterministic():
    g = {"app": {"lib", "util"}, "lib": {"util"}, "util": set(), "z": set()}
    comps = strongly_connected_components(g.keys(), g)
    assert condensation_order(comps, g) == [("util",), ("lib",), ("app",), ("z",)]


def test_self_loop_and_unknown_targets():
    comps = strongly_connected_components(["a"], {"a": {"a", "zzz"}})
    assert comps == [("a",)]


def test_large_chain_has_no_recursion_problem():
    n = 20_000
    g = {f"n{i:05d}": {f"n{i + 1:05d}"} for i in range(n - 1)}
    g[f"n{n - 1:05d}"] = {"n00000"}  # one big cycle
    comps = strongly_connected_components(g.keys(), g)
    assert len(comps) == 1 and len(comps[0]) == n


# --------------------------------------------------------------------------
# Module graph
# --------------------------------------------------------------------------


def test_linear_diamond_isolated_and_cycles(make_repo):
    r = analyze(make_repo, {
        "base.py": "",
        "left.py": "import base\n",
        "right.py": "import base\n",
        "top.py": "import left, right\nimport left\n",
        "iso.py": "",
        "cyc_a.py": "import cyc_b\n",
        "cyc_b.py": "from cyc_a import *\nimport top\n",
    })
    mg = r.module_graph
    order = list(mg.dependency_order)
    flat = [n for g in order for n in g]
    assert flat.index("file:base.py") < flat.index("file:left.py") < flat.index("file:top.py")
    assert flat.index("file:right.py") < flat.index("file:top.py")
    assert ("file:iso.py",) in order
    assert mg.strongly_connected_components == (("file:cyc_a.py", "file:cyc_b.py"),)
    assert ("file:cyc_a.py", "file:cyc_b.py") in order
    assert flat.index("file:top.py") < flat.index("file:cyc_a.py")
    # Multiple import statements of the same module aggregate into one edge.
    top_left = [e for e in edges(mg.graph, "import", "file:top.py") if e.target == "file:left.py"]
    assert len(top_left) == 1 and [loc.line for loc in top_left[0].locations] == [1, 2]
    assert any(d.code == "import_cycle" for d in r.diagnostics)


def test_type_checking_edges_excluded_from_order(make_repo):
    r = analyze(make_repo, {
        "a.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from b import B\n",
        "b.py": "import a\n",
        "c.py": "def f():\n    import a\n",
    })
    e = next(x for x in edges(r.module_graph.graph, "from_import", "file:a.py") if x.target == "file:b.py")
    assert {"type_checking_only", "conditional"} <= set(e.evidence)
    assert r.module_graph.strongly_connected_components == ()
    lazy = next(x for x in edges(r.module_graph.graph, "import", "file:c.py"))
    assert "lazy" in lazy.evidence


# --------------------------------------------------------------------------
# Symbol and call graphs
# --------------------------------------------------------------------------


PROJECT = {
    "shop/__init__.py": "from .cart import Cart\n",
    "shop/cart.py": """
        from .pricing import total, TAX
        class Cart:
            def __init__(self):
                self.items = []
            def add(self, item):
                self.items.append(item)
                return self.price()
            def price(self):
                return total(self.items) * TAX
    """,
    "shop/pricing.py": """
        TAX = 1.2
        def total(items):
            return sum(i.cost for i in items)
    """,
    "main.py": """
        import json
        from shop import Cart
        def checkout(order):
            c = Cart()
            c.add(order)
            print(json.dumps(order))
            order.validate()
            return c
    """,
}


def test_cross_module_call_graph(make_repo):
    r = analyze(make_repo, PROJECT)
    cg = r.call_graph
    got = {(e.source, e.target, e.kind, e.status.value) for e in cg.edges}
    assert ("sym:main.py::checkout", "sym:shop/cart.py::Cart", "instantiation", "resolved") in got
    assert ("sym:main.py::checkout", "sym:shop/cart.py::Cart.__init__", "constructor_call", "resolved") in got
    assert ("sym:shop/cart.py::Cart.add", "sym:shop/cart.py::Cart.price", "method_call", "resolved") in got
    assert ("sym:shop/cart.py::Cart.price", "sym:shop/pricing.py::total", "call", "resolved") in got
    assert ("sym:main.py::checkout", "external:json.dumps", "external_call", "external") in got
    assert ("sym:main.py::checkout", "unresolved:c.add", "call", "partial") in got   # no type inference
    assert ("sym:main.py::checkout", "unresolved:order.validate", "call", "partial") in got
    assert not any(t.startswith("builtin:") for _, t, _, _ in got)            # builtins omitted
    price = next(e for e in cg.edges if e.target == "sym:shop/cart.py::Cart.price")
    assert "receiver_assumed" in price.evidence
    assert price.locations[0].path == "shop/cart.py" and price.locations[0].line == 8


def test_symbol_reference_graph(make_repo):
    r = analyze(make_repo, PROJECT)
    sg = r.symbol_graph
    got = {(e.source, e.target, e.status.value) for e in sg.edges}
    assert ("sym:shop/cart.py::Cart.price", "sym:shop/pricing.py::TAX", "resolved") in got
    assert ("sym:shop/cart.py::Cart.add", "sym:shop/cart.py::Cart.items", "partial") in got
    assert ("sym:main.py::checkout", "sym:shop/cart.py::Cart", "resolved") in got
    # Local variables/parameters are not graph nodes.
    assert not any(".<locals>." in t for _, t, _ in got)


# --------------------------------------------------------------------------
# Determinism, serialization, CLI
# --------------------------------------------------------------------------


def test_deterministic_and_location_independent(make_repo):
    a = analyze(make_repo, PROJECT, name="one/repo").to_json()
    b = analyze(make_repo, PROJECT, name="two/repo").to_json()
    assert a == b
    data = json.loads(a)
    assert data["kind"] == "projecttrans_rl.project_resolution"
    assert data["schema_version"] == "1"
    assert data["evidence"] == "static_analysis_not_runtime_truth"
    assert data["analyzer_version"] and data["parser_python_version"]
    assert "/tmp" not in a and "pytest" not in a
    edge = data["call_graph"]["edges"][0]
    assert set(edge) == {"source", "target", "kind", "status", "evidence", "locations"}


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    return main(list(argv), stdout=out, stderr=err), out.getvalue(), err.getvalue()


def test_cli_resolve_text_and_sections(make_repo, tmp_path):
    repo = make_repo({k: v.replace("\n        ", "\n").lstrip("\n") for k, v in PROJECT.items()})
    code, out, _ = run("resolve", str(repo))
    assert code == EXIT_OK
    assert "DEPENDENCY ORDER" in out and "file:shop/pricing.py" in out
    assert "static analysis, not runtime truth" in out
    target = tmp_path / "mg.json"
    code, out, _ = run("resolve", str(repo), "--format", "json", "--section", "module-graph", "-o", str(target))
    data = json.loads(target.read_text())
    assert code == EXIT_OK and data["kind"] == "projecttrans_rl.module_graph"
    assert "dependency_order" in data["module_graph"]
    code, _, err = run("resolve", str(tmp_path / "missing"))
    assert code == EXIT_USAGE
