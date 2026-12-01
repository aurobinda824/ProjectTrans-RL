"""Stage 5: token-budget-aware, provenance-tracked context builder."""

from __future__ import annotations

import io
import json
import os
import shutil
import textwrap

import pytest

from projecttrans_rl.analyzer import extract_repository, resolve_project
from projecttrans_rl.analyzer.manifest import build_manifest, write_manifest
from projecttrans_rl.analyzer.store import AnalysisStore
from projecttrans_rl.cli.main import EXIT_OK, EXIT_USAGE, main
from projecttrans_rl.config import ContextConfig
from projecttrans_rl.context import (
    CallableTokenCounter,
    ContextBudgetError,
    ContextError,
    FactKind,
    build_context,
)

PROJECT = {
    "shop/__init__.py": "from .cart import Cart\n",
    "shop/cart.py": """
        from .pricing import total, TAX
        API_TOKEN = "ghp_abcdefghijklmnopqrstuvwxyz0123456789AB"
        class Cart:
            def __init__(self):
                self.items = []
            def price(self):
                return total(self.items) * TAX
            def _secret_helper(self): pass
        def unused_public(): pass
    """,
    "shop/pricing.py": """
        TAX = 1.2
        def total(items):
            '''Sum item costs. password = "hunter2hunter2"'''
            return sum(i.cost for i in items)
        def discount(x): return x
    """,
    "shop/money.py": "class Money:\n    pass\n",
    "shop/broken.py": "def oops(:\n",
    "main.py": "from shop import Cart\nfrom shop.broken import oops\ndef run():\n    return Cart().price()\n",
    "tests/test_cart.py": "from shop.cart import Cart\ndef test_it():\n    Cart()\n",
    ".env": "SECRET=do-not-leak-env\n",
    ".venv/lib/site-packages/x.py": "LEAK = 'venv-leak'\n",
}


def build(make_repo, tmp_path, spec=PROJECT, name="repo"):
    repo = make_repo({k: textwrap.dedent(v) for k, v in spec.items()}, name=name)
    ast = extract_repository(repo)
    out = write_manifest(build_manifest(resolve_project(ast), ast), tmp_path / f"manifest-{name.replace('/', '-')}")
    return repo, AnalysisStore.open(out)


WORDS = CallableTokenCounter("words", lambda s: len(s.split()))


def test_items_sections_and_provenance(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    b = build_context(store, repo, "shop/cart.py", ContextConfig(max_tokens=100_000, conventions="Use std::vector."))
    sections = [i.section for i in b.items]
    assert sections[0] == "target_source" and b.items[0].required
    assert {"target_overview", "conventions", "dependency_used_interfaces", "dependants", "project_overview"} <= set(sections)
    used = next(i for i in b.items if i.item_id == "dependency_used_interfaces:file:shop/pricing.py")
    assert "def total(items)" in used.text and "TAX = 1.2" in used.text
    assert "discount" not in used.text  # not used by the target
    rest = next(i for i in b.items if i.item_id == "dependency_interfaces:file:shop/pricing.py")
    assert "def discount(x)" in rest.text
    for item in b.items:
        assert item.provenance, item.item_id
        for p in item.provenance:
            assert p.fact_kind in (FactKind.STATIC, FactKind.CONFIGURED, FactKind.GENERATED)
    assert not any(p.fact_kind is FactKind.INFERRED for i in b.items for p in i.provenance)
    total_prov = {p.symbol_id: p for p in used.provenance}
    assert total_prov["sym:shop/pricing.py::total"].path == "shop/pricing.py"
    assert (total_prov["sym:shop/pricing.py::total"].start_line, total_prov["sym:shop/pricing.py::total"].end_line) == (3, 5)
    src = b.items[0].provenance[0]
    assert (src.source, src.path, src.start_line) == ("source_file", "shop/cart.py", 1) and src.sha256
    conv = next(i for i in b.items if i.section == "conventions")
    assert conv.provenance[0].fact_kind is FactKind.CONFIGURED


def test_every_interface_line_is_traceable(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    b = build_context(store, repo, "main.py", ContextConfig(max_tokens=100_000))
    for item in b.items:
        if "interface" not in item.section or not any(p.symbol_id for p in item.provenance):
            continue
        lines = [ln for ln in item.text.splitlines() if " # " in ln]
        assert len(lines) == len(item.provenance)
        for ln, p in zip(lines, item.provenance):
            assert f"# {p.path}:{p.start_line}-{p.end_line}" in ln


def test_token_budget_enforced_and_lowest_priority_dropped_first(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    full = build_context(store, repo, "shop/cart.py", ContextConfig(max_tokens=100_000), counter=WORDS)
    assert full.omitted == () or all(o.reason != "budget_exceeded" for o in full.omitted)
    source_tokens = full.items[0].tokens
    tight = build_context(store, repo, "shop/cart.py", ContextConfig(max_tokens=source_tokens + 60), counter=WORDS)
    assert tight.used_tokens == sum(i.tokens for i in tight.items) <= tight.max_tokens
    dropped = [o for o in tight.omitted if o.reason == "budget_exceeded"]
    kept = [i for i in tight.items if not i.required]
    assert dropped and kept
    # Greedy whole-item packing: anything dropped for budget could not fit even
    # into the space left at the end (so no droppable item was skipped wrongly).
    leftover = tight.max_tokens - tight.used_tokens
    assert all(o.tokens > leftover for o in dropped)
    # The highest-priority optional tier is kept before lower tiers are considered.
    assert min(i.priority for i in kept) == 1
    assert tight.token_counter == "words"


def test_required_source_is_never_truncated(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    with pytest.raises(ContextBudgetError, match="never truncated"):
        build_context(store, repo, "shop/cart.py", ContextConfig(max_tokens=5))


def test_large_repository_truncation(make_repo, tmp_path):
    spec = {f"lib/m{i:02d}.py": "".join(f"def f{j}(a, b=1):\n    return a\n" for j in range(15)) for i in range(40)}
    spec["lib/__init__.py"] = ""
    spec["app.py"] = "".join(f"from lib.m{i:02d} import f0\n" for i in range(40)) + "def run():\n    return f0(1)\n"
    repo, store = build(make_repo, tmp_path, spec)
    b = build_context(store, repo, "app.py", ContextConfig(max_tokens=1500))
    assert b.used_tokens <= 1500
    used_items = [i for i in b.items if i.section == "dependency_used_interfaces"]
    full_items = [i for i in b.items if i.section == "dependency_interfaces"]
    assert used_items and not full_items  # tier 2 kept before tier 3
    assert any(o.section == "dependency_interfaces" and o.reason == "budget_exceeded" for o in b.omitted)
    assert any(o.section == "project_overview" for o in b.omitted)


def test_deterministic_across_runs_and_locations(make_repo, tmp_path):
    repo1, s1 = build(make_repo, tmp_path, name="a/repo")
    repo2, s2 = build(make_repo, tmp_path, name="b/repo")
    cfg = ContextConfig(max_tokens=700)
    j1 = build_context(s1, repo1, "shop/cart.py", cfg).to_json()
    assert j1 == build_context(s1, repo1, "shop/cart.py", cfg).to_json()
    assert j1 == build_context(s2, repo2, "shop/cart.py", cfg).to_json()
    data = json.loads(j1)
    assert data["kind"] == "projecttrans_rl.context_bundle" and data["schema_version"] == "1"
    assert str(tmp_path) not in j1


def test_secrets_redacted_and_ignored_files_absent(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    b = build_context(store, repo, "shop/cart.py", ContextConfig(max_tokens=100_000))
    text = b.render() + b.to_json()
    assert "ghp_" not in text and "[REDACTED:" in text
    assert "do-not-leak-env" not in text and "venv-leak" not in text and ".venv" not in text
    dep = build_context(store, repo, "main.py", ContextConfig(max_tokens=100_000, dependency_depth=3))
    assert "hunter2hunter2" not in dep.render()
    assert b.redactions == {"github_token": 1}  # each secret redacted exactly once
    assert 'API_TOKEN = "[REDACTED:github_token]"' in b.render()


def test_custom_redaction_pattern(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    b = build_context(store, repo, "shop/cart.py", ContextConfig(max_tokens=100_000, redaction_patterns=(r"Cart",)))
    assert "class Cart" not in b.render() and b.redactions["custom_0"] >= 1


def test_stale_and_unsafe_sources_are_refused(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    (repo / "shop" / "cart.py").write_text("changed = True\n")
    with pytest.raises(ContextError, match="changed since the manifest"):
        build_context(store, repo, "shop/cart.py")
    repo2, store2 = build(make_repo, tmp_path, name="r2")
    outside = tmp_path / "outside"
    shutil.copytree(repo2 / "shop", outside)
    shutil.rmtree(repo2 / "shop")
    os.symlink(outside, repo2 / "shop")
    with pytest.raises(ContextError, match="refused"):
        build_context(store2, repo2, "shop/cart.py")


def test_test_modules_excluded_by_default(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    b = build_context(store, repo, "shop/cart.py", ContextConfig(max_tokens=100_000))
    assert not any("tests/test_cart.py" in i.title for i in b.items)
    assert any(o.reason == "test_module_excluded" for o in b.omitted)
    b2 = build_context(store, repo, "shop/cart.py", ContextConfig(max_tokens=100_000, include_test_modules=True))
    assert any("tests/test_cart.py" in i.title for i in b2.items)


def test_translated_dependencies_are_generated_facts(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    header = "namespace shop { double total(const std::vector<Item>&); }"
    b = build_context(store, repo, "shop/cart.py", ContextConfig(max_tokens=100_000),
                      translated_interfaces={"file:shop/pricing.py": header})
    item = next(i for i in b.items if i.section == "translated_dependencies")
    assert item.text == header and item.provenance[0].fact_kind is FactKind.GENERATED


def test_unanalyzed_dependency_and_target_notes(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    b = build_context(store, repo, "main.py", ContextConfig(max_tokens=100_000))
    broken = next(i for i in b.items if i.item_id == "dependency_used_interfaces:file:shop/broken.py")
    assert "not analyzed (syntax_error)" in broken.text
    with pytest.raises(ContextError, match="unknown module"):
        build_context(store, repo, "nope.py")


def test_dependants_and_limit(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    b = build_context(store, repo, "shop/pricing.py", ContextConfig(max_tokens=100_000))
    dep = next(i for i in b.items if i.item_id == "dependants:file:shop/cart.py")
    assert dep.text == "uses: TAX, total"
    b0 = build_context(store, repo, "shop/pricing.py", ContextConfig(max_tokens=100_000, max_dependants=0))
    assert any(o.reason == "max_dependants" for o in b0.omitted)


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    return main(list(argv), stdout=out, stderr=err), out.getvalue(), err.getvalue()


def test_cli_manifest_inspect_context(make_repo, tmp_path):
    repo = make_repo({k: textwrap.dedent(v) for k, v in PROJECT.items()})
    m = tmp_path / "man"
    code, out, _ = run("manifest", str(repo), "-o", str(m))
    assert code == EXIT_OK and "modules" in out
    code, _, err = run("manifest", str(repo), "-o", str(m))
    assert code == EXIT_USAGE and "--overwrite" in err
    assert run("manifest", str(repo), "-o", str(m), "--overwrite")[0] == EXIT_OK
    code, out, _ = run("inspect", str(m), "--module", "shop/cart.py")
    assert code == EXIT_OK and "class Cart" in out and "Dependencies" in out
    code, out, _ = run("inspect", str(m), "--symbol", "sym:shop/pricing.py::total")
    assert code == EXIT_OK and "Callers" in out and "sym:shop/cart.py::Cart.price" in out
    assert run("inspect", str(m), "--symbol", "sym:nope")[0] == EXIT_USAGE
    code, out, _ = run("context", str(m), "--repo", str(repo), "--module", "shop/cart.py", "--max-tokens", "2000")
    assert code == EXIT_OK and "# context:" in out and "/2000 tokens" in out
    code, out, _ = run("context", str(m), "--repo", str(repo), "--module", "shop/cart.py", "--format", "json")
    assert json.loads(out)["target_path"] == "shop/cart.py"
    code, _, err = run("context", str(m), "--repo", str(repo), "--module", "shop/cart.py", "--max-tokens", "3")
    assert code == EXIT_USAGE and "never truncated" in err


def test_manifest_itself_is_redacted(make_repo, tmp_path):
    repo, store = build(make_repo, tmp_path)
    blob = b"".join(p.read_bytes() for p in store.root.rglob("*.json"))
    assert b"ghp_" not in blob and b"hunter2hunter2" not in blob
    assert store.header["redactions"]["credential_assignment"] >= 1
    sym = store.symbol("sym:shop/cart.py::API_TOKEN")
    assert sym.signature == 'API_TOKEN = "[REDACTED:credential_assignment]"' or "[REDACTED" in sym.signature


def test_redaction_is_idempotent():
    from projecttrans_rl.context import Redactor

    r = Redactor()
    once = r.redact('token = "abcdef123456"')
    counts = dict(r.counts)
    assert r.redact(once) == once and r.counts == counts
