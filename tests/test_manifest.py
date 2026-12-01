"""Stage 5: versioned sharded manifest and AnalysisStore."""

from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path

import pytest

from projecttrans_rl.analyzer import extract_repository, resolve_project
from projecttrans_rl.analyzer.ast_models import to_jsonable
from projecttrans_rl.analyzer.manifest import ManifestError, build_manifest, shard_name, write_manifest
from projecttrans_rl.analyzer.store import AnalysisStore

PROJECT = {
    "shop/__init__.py": "from .cart import Cart\n__all__ = ['Cart']\n",
    "shop/cart.py": """
        from .pricing import total, TAX
        class Cart:
            '''A shopping cart.'''
            def __init__(self, owner: str, /, *, currency: str = "EUR") -> None:
                self.items: list = []
                self.owner = owner
            async def add(self, item, qty=1, *rest, **opts):
                self.items.append(item)
                return self.price()
            def price(self):
                return total(self.items) * TAX if self.items else 0
            def _internal(self): pass
        def helper():
            def nested(): pass
            class Local: pass
            return len([])
    """,
    "shop/pricing.py": "TAX = 1.2\nPI: float = 3.14\ndef total(items):\n    return sum(i.cost for i in items)\n",
    "main.py": "from shop import Cart\nimport shop.pricing as p\ndef run():\n    c = Cart('me')\n    return p.total([]) + p.TAX\n",
    ".env": "SECRET_TOKEN=do-not-leak-abc123\n",
    ".venv/lib/site-packages/evil.py": "LEAK = 'venv-content'\n",
}


def make(make_repo, spec=PROJECT, name="repo"):
    return make_repo({k: textwrap.dedent(v) for k, v in spec.items()}, name=name)


def write(repo, out):
    ast = extract_repository(repo)
    return write_manifest(build_manifest(resolve_project(ast), ast), out)


@pytest.fixture
def store(make_repo, tmp_path):
    repo = make(make_repo)
    write(repo, tmp_path / "manifest")
    return AnalysisStore.open(tmp_path / "manifest")


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------


def test_layout_header_and_round_trip(make_repo, tmp_path):
    repo = make(make_repo)
    ast = extract_repository(repo)
    res = resolve_project(ast)
    data = build_manifest(res, ast)
    out = write_manifest(data, tmp_path / "m")
    assert sorted(os.listdir(out)) == ["graphs.json", "manifest.json", "modules"]
    header = json.loads((out / "manifest.json").read_text())
    assert (header["kind"], header["schema_version"], header["schema_revision"]) == ("projecttrans_rl.project_manifest", "1", 1)
    assert header["evidence"] == "static_analysis_not_runtime_truth"
    assert header["analyzer_version"] and header["parser_python_version"]
    assert set(header["checksums"]) == {"graphs.json"} | {f"modules/{shard_name(s.node_id)}" for s in data.shards}
    st = AnalysisStore.open(out)
    for shard in data.shards:  # every shard round-trips to identical records
        assert to_jsonable(st.module(shard.node_id)) == to_jsonable(shard)
    for sym in data.symbols:
        assert st.symbol(sym.symbol_id) == sym
    assert st.translation_order() == res.module_graph.dependency_order
    assert to_jsonable(st.call_graph) == to_jsonable(res.call_graph)


def test_stable_and_location_independent(make_repo, tmp_path):
    a = write(make(make_repo, name="one/repo"), tmp_path / "a")
    b = write(make(make_repo, name="two/repo"), tmp_path / "b")
    files_a = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    assert files_a == files_b
    for rel in files_a:
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel
    blob = b"".join((a / rel).read_bytes() for rel in files_a)
    assert str(tmp_path).encode() not in blob


def test_secrets_and_ignored_files_never_enter_manifest(make_repo, tmp_path):
    out = write(make(make_repo), tmp_path / "m")
    blob = b"".join(p.read_bytes() for p in out.rglob("*") if p.is_file())
    assert b"do-not-leak" not in blob and b"venv-content" not in blob
    st = AnalysisStore.open(out)
    assert not any(m.path.startswith(".venv") for m in st.modules)
    skipped = {s["path"]: s["reason"] for s in st.header["skipped"]}
    assert skipped[".env"] == "secret_candidate"  # listed by name only, never read


def test_integrity_checks(make_repo, tmp_path):
    out = write(make(make_repo), tmp_path / "m")
    st = AnalysisStore.open(out)
    node = st.summary("shop/cart.py").node_id
    shard = out / "modules" / shard_name(node)
    shard.write_bytes(shard.read_bytes().replace(b"Cart", b"Kart"))
    with pytest.raises(ManifestError, match="checksum"):
        AnalysisStore.open(out).module(node)
    (out / "graphs.json").write_text("{}")
    with pytest.raises(ManifestError, match="checksum"):
        AnalysisStore.open(out)
    with pytest.raises(ManifestError, match="Cannot read manifest"):
        AnalysisStore.open(tmp_path / "missing")
    bogus = tmp_path / "bogus"
    bogus.mkdir()
    (bogus / "manifest.json").write_text(json.dumps({"kind": "other"}))
    with pytest.raises(ManifestError, match="not a project manifest"):
        AnalysisStore.open(bogus)


def test_write_safety(make_repo, tmp_path):
    repo = make(make_repo)
    user_dir = tmp_path / "user"
    user_dir.mkdir()
    (user_dir / "notes.txt").write_text("keep me")
    with pytest.raises(ManifestError, match="non-empty directory"):
        write(repo, user_dir)
    assert (user_dir / "notes.txt").read_text() == "keep me"
    out = write(repo, tmp_path / "m")
    with pytest.raises(ManifestError, match="already exists"):
        write(repo, out)
    ast = extract_repository(repo)
    write_manifest(build_manifest(resolve_project(ast), ast), out, overwrite=True)
    assert AnalysisStore.open(out).root_name == "repo"
    link = tmp_path / "link"
    os.symlink(tmp_path / "elsewhere", link)
    with pytest.raises(ManifestError, match="symlink"):
        write(repo, link)


# --------------------------------------------------------------------------
# Interfaces
# --------------------------------------------------------------------------


def test_interface_signatures(store):
    syms = {s.qualname: s for s in store.module("shop/cart.py").interface.symbols}
    assert syms["Cart"].signature == "class Cart" and syms["Cart"].docstring == "A shopping cart."
    assert syms["Cart.__init__"].signature == "def __init__(self, owner: str, /, *, currency: str = 'EUR') -> None"
    assert syms["Cart.add"].signature == "async def add(self, item, qty=1, *rest, **opts)"
    assert syms["Cart.items"].signature == "self.items: list" and syms["Cart.items"].kind == "attribute"
    assert syms["Cart._internal"].visibility == "private" and syms["Cart.__init__"].visibility == "dunder"
    assert "helper.<locals>.nested" not in syms and "helper.<locals>.Local" not in syms
    pricing = {s.name: s for s in store.module("shop/pricing.py").interface.symbols}
    assert pricing["TAX"].signature == "TAX = 1.2" and pricing["PI"].signature == "PI: float = 3.14"
    init = {s.name: s for s in store.module("shop/__init__.py").interface.symbols}
    assert init["Cart"].kind == "import" and init["Cart"].targets == ("sym:shop/cart.py::Cart",)
    assert init["Cart"].exported is True
    assert syms["Cart.add"].span.line == 8 and syms["Cart.add"].path == "shop/cart.py"


def test_references_grouped_builtins_counted_not_stored(store):
    shard = store.module("shop/cart.py")
    assert all(g.resolution.status.value not in ("builtin", "local_inner") for g in shard.references)
    assert shard.reference_counts["builtin"] >= 2  # sum, len
    items = [g for g in shard.references if g.dotted == "self.items"]
    assert len(items) == 1 and len(items[0].positions) >= 2  # grouped occurrences


# --------------------------------------------------------------------------
# Selective queries
# --------------------------------------------------------------------------


def test_dependencies_dependents_and_bounds(store):
    deps = store.dependencies("main.py", depth=1)
    assert deps.nodes == ("file:main.py", "file:shop/__init__.py", "file:shop/pricing.py")
    deep = store.dependencies("main.py", depth=2)
    assert "file:shop/cart.py" in deep.nodes and deep.depth_of["file:shop/cart.py"] == 2
    capped = store.dependencies("main.py", depth=3, max_nodes=2)
    assert capped.truncated and len(capped.nodes) == 2
    assert store.dependents("shop/pricing.py").nodes == ("file:shop/pricing.py", "file:main.py", "file:shop/cart.py")
    with pytest.raises(KeyError):
        store.dependencies("nope.py")


def test_call_neighbourhood(store):
    out = store.call_neighbourhood("sym:shop/cart.py::Cart.add", depth=2)
    assert "sym:shop/cart.py::Cart.price" in out.nodes and "sym:shop/pricing.py::total" in out.nodes
    callers = store.call_neighbourhood("sym:shop/pricing.py::total", direction="in")
    assert set(callers.nodes) == {"sym:shop/pricing.py::total", "sym:shop/cart.py::Cart.price", "sym:main.py::run"}
    with pytest.raises(ValueError):
        store.call_neighbourhood("x", direction="sideways")


def test_references_to_reads_only_indexed_shards(store, monkeypatch):
    loaded = []
    original = store.module

    def spy(m):
        loaded.append(store.summary(m).node_id)
        return original(m)

    monkeypatch.setattr(store, "module", spy)
    hits = list(store.references_to("sym:shop/pricing.py::TAX"))
    assert {n for n, _ in hits} == {"file:shop/cart.py", "file:main.py"}
    assert set(loaded) == {"file:shop/cart.py", "file:main.py"}
