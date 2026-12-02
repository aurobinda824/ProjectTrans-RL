"""Stage 6: tokenizer-aware budgeting (core tests; no network, no model)."""

from __future__ import annotations

import builtins
import io
import json
import re
import subprocess
import sys
import textwrap

import pytest

from projecttrans_rl.analyzer import extract_repository, resolve_project
from projecttrans_rl.analyzer.manifest import build_manifest, write_manifest
from projecttrans_rl.analyzer.store import AnalysisStore
from projecttrans_rl.cli.main import EXIT_OK, EXIT_USAGE, main
from projecttrans_rl.config import ConfigError, ContextConfig, ModelConfig, load_config
from projecttrans_rl.context import (
    ApproxTokenCounter,
    CallableTokenCounter,
    ContextBudgetError,
    ContextBudgetExceeded,
    ContextBundle,
    build_context,
    build_context_result,
    counter_from_config,
)
from projecttrans_rl.context.models import render_block
from projecttrans_rl.translator.tokenizer import TokenizerUnavailableError, load_hf_token_counter

PROJECT = {
    "pkg/__init__.py": "",
    "pkg/base.py": "class Base:\n    def run(self):\n        return 1\n" + "".join(f"def helper{i}(x):\n    return x\n" for i in range(12)),
    "pkg/util.py": "def fmt(x: int) -> str:\n    return str(x)\nCONST = 3\n",
    "pkg/broken.py": "def oops(:\n",
    "pkg/core.py": """
        from .base import Base, helper0
        from .util import fmt, CONST
        from .missing import nothing
        from .broken import oops
        class Engine(Base):
            def go(self):
                return fmt(helper0(CONST))
    """,
    "app.py": "from pkg.core import Engine\nEngine().go()\n",
}


class FakeBPE:
    """Exact-claiming, deliberately non-additive counter: each block boundary
    ``\\n###`` in assembled text costs 5 extra tokens (as BPE merges may)."""

    name = "fake-bpe"
    exact = True

    def count(self, text: str) -> int:
        return len(re.findall(r"\w+|[^\w\s]", text)) + 5 * text.count("\n###")

    def metadata(self):
        return {"kind": "fake", "exact": True, "model_id": "fake/model", "resolved_revision": "0" * 40}


@pytest.fixture
def env(make_repo, tmp_path):
    repo = make_repo({k: textwrap.dedent(v) for k, v in PROJECT.items()})
    ast = extract_repository(repo)
    out = write_manifest(build_manifest(resolve_project(ast), ast), tmp_path / "m")
    return repo, AnalysisStore.open(out)


def full(env, counter=FakeBPE(), **cfg):
    repo, store = env
    return build_context(store, repo, "pkg/core.py", ContextConfig(max_tokens=10**6, **cfg), counter=counter)


# --------------------------------------------------------------------------
# Exact budget enforcement on the assembled context
# --------------------------------------------------------------------------


def test_assembled_context_never_exceeds_budget(env):
    repo, store = env
    counter = FakeBPE()
    whole = full(env)
    assert whole.assembled_tokens == counter.count(whole.render())
    assert whole.assembled_tokens > whole.used_tokens  # non-additive by construction
    for budget in range(whole.items[0].tokens, whole.assembled_tokens + 5, 7):
        b = build_context(store, repo, "pkg/core.py", ContextConfig(max_tokens=budget), counter=counter)
        assert b.assembled_tokens == counter.count(b.render()) <= budget
        assert b.remaining_tokens == budget - b.assembled_tokens
        assert b.included_count == len(b.items) and b.excluded_count == len(b.omitted)


def test_post_assembly_trimming_is_recorded(env):
    repo, store = env
    counter = FakeBPE()
    whole = full(env)
    # Room for all blocks individually, but not for the boundary overhead.
    b = build_context(store, repo, "pkg/core.py", ContextConfig(max_tokens=whole.used_tokens + 1), counter=counter)
    trimmed = [o for o in b.omitted if o.reason == "lower_priority_removed_to_fit"]
    assert trimmed and all("assembled context had" in o.detail for o in trimmed)
    kept = {i.priority for i in b.items if not i.required}
    assert min(o.priority for o in trimmed) >= max(kept)  # lowest priority removed first


def test_exact_budget_boundary(env):
    repo, store = env
    counter = FakeBPE()
    whole = full(env)
    exact = build_context(store, repo, "pkg/core.py", ContextConfig(max_tokens=whole.assembled_tokens), counter=counter)
    assert exact.assembled_tokens == whole.assembled_tokens and exact.remaining_tokens == 0
    assert len(exact.items) == len(whole.items)
    tighter = build_context(store, repo, "pkg/core.py", ContextConfig(max_tokens=whole.assembled_tokens - 1), counter=counter)
    assert len(tighter.items) < len(whole.items) and tighter.assembled_tokens <= whole.assembled_tokens - 1


def test_token_breakdown_and_metadata(env):
    b = full(env)
    bd = b.token_breakdown
    sections = {k: v for k, v in bd.items() if k not in ("annotations", "separators")}
    assert sum(sections.values()) == b.used_tokens
    assert bd["separators"] == b.assembled_tokens - b.used_tokens
    interface_total = sum(v for k, v in sections.items() if "interface" in k)
    assert 0 < bd["annotations"] < interface_total
    assert b.tokenizer["model_id"] == "fake/model" and b.token_counts_exact is True
    approx = full(env, counter=ApproxTokenCounter(3.0))
    assert approx.token_counts_exact is False and approx.tokenizer["kind"] == "approximate"
    data = json.loads(b.to_json())
    assert data["schema_revision"] == 2 and data["assembled_tokens"] == b.assembled_tokens


# --------------------------------------------------------------------------
# Source-alone overflow
# --------------------------------------------------------------------------


def test_source_alone_overflow_is_structured(env):
    repo, store = env
    counter = FakeBPE()
    source_block = full(env).items[0].tokens
    res = build_context_result(store, repo, "pkg/core.py", ContextConfig(max_tokens=source_block - 1,
                                                                        budget_ladder=(source_block - 1, source_block + 100)),
                               counter=counter)
    assert isinstance(res, ContextBudgetExceeded) and res.status == "context_budget_exceeded"
    assert (res.required_tokens, res.available_budget, res.target_path) == (source_block, source_block - 1, "pkg/core.py")
    assert res.smallest_sufficient_budget == source_block + 100 and "at least" in res.suggested_next_action
    assert json.loads(res.to_json())["kind"] == "projecttrans_rl.context_budget_exceeded"
    none_fit = build_context_result(store, repo, "pkg/core.py", ContextConfig(max_tokens=5, budget_ladder=(5, 6)),
                                    counter=counter)
    assert none_fit.smallest_sufficient_budget is None and "partition" in none_fit.suggested_next_action
    with pytest.raises(ContextBudgetError) as info:
        build_context(store, repo, "pkg/core.py", ContextConfig(max_tokens=5), counter=counter)
    assert isinstance(info.value.result, ContextBudgetExceeded)
    ok = build_context_result(store, repo, "pkg/core.py", ContextConfig(max_tokens=10**6), counter=counter)
    assert isinstance(ok, ContextBundle)


# --------------------------------------------------------------------------
# Exclusions, provenance, determinism
# --------------------------------------------------------------------------


def test_exclusion_reasons(env):
    b = full(env)
    reasons = {o.reason: o for o in b.omitted}
    assert reasons["unresolved_dependency"].item_id.startswith("dependency:.missing.nothing")
    assert "unresolved" in reasons["unresolved_dependency"].reason
    assert reasons["unavailable_source"].item_id == "dependency_interfaces:file:pkg/broken.py"
    assert b.exclusion_reasons["unresolved_dependency"] >= 1


def test_duplicate_blocks_are_excluded(env):
    from projecttrans_rl.context.builder import _Builder, _Candidate
    from projecttrans_rl.context.models import FactKind, Provenance

    repo, store = env
    builder = _Builder(store, repo, ContextConfig(max_tokens=10**6), FakeBPE(), None)
    prov = (Provenance(FactKind.STATIC, "interface", "pkg/util.py"),)
    src = builder.target_source("file:pkg/core.py")
    cands = [src, _Candidate("a", "dependency_interfaces", 3, "Same", "text", prov),
             _Candidate("b", "dependency_interfaces", 3, "Same", "text", prov)]
    b = builder.assemble("file:pkg/core.py", store.summary("pkg/core.py"), cands)
    assert [o.reason for o in b.omitted] == ["duplicate_information"] and b.omitted[0].item_id == "b"


def test_provenance_hash_priority_tokens(env):
    repo, store = env
    sha = {m.path: m.sha256 for m in store.modules}
    b = full(env)
    for item in b.items:
        assert item.tokens == FakeBPE().count(render_block(item.title, item.text))
        assert isinstance(item.priority, int)
        for p in item.provenance:
            assert p.fact_kind.value in ("static", "configured", "generated")
            if p.path is not None and p.fact_kind.value == "static":
                assert p.sha256 == sha[p.path], (item.item_id, p)


def test_deterministic(env):
    assert full(env).to_json() == full(env).to_json()


# --------------------------------------------------------------------------
# Tokenizer configuration and failures (no network)
# --------------------------------------------------------------------------


def test_config_validation_and_files():
    with pytest.raises(ConfigError, match="tokenizer"):
        ContextConfig(tokenizer="gpt")
    with pytest.raises(ConfigError, match="budget_ladder"):
        ContextConfig(budget_ladder=(16000, 8000))
    q = load_config("configs/qwen3_context_budget.toml")
    assert q.context.tokenizer == "qwen" and q.context.budget_ladder == (8000, 16000, 32000)
    assert q.model.revision == ModelConfig().revision and len(q.model.revision) == 40
    assert isinstance(counter_from_config(ContextConfig(), ModelConfig()), ApproxTokenCounter)


def test_missing_transformers_raises_without_fallback(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "transformers" or name.startswith("transformers."):
            raise ImportError("No module named 'transformers'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(TokenizerUnavailableError, match=r"\.\[tokenizer\]"):
        load_hf_token_counter("Qwen/Qwen3-8B", ModelConfig().revision)
    with pytest.raises(TokenizerUnavailableError):
        counter_from_config(ContextConfig(tokenizer="qwen"), ModelConfig())


def test_tokenizer_load_failure_is_clear(tmp_path):
    empty = tmp_path / "not-a-tokenizer"
    empty.mkdir()
    with pytest.raises(TokenizerUnavailableError) as info:
        load_hf_token_counter(str(empty), None)
    assert "No approximate fallback" in str(info.value) or "pip install" in str(info.value)
    with pytest.raises(TokenizerUnavailableError):
        load_hf_token_counter("projecttrans-nonexistent/model", "0" * 40, cache_dir=tmp_path / "cache",
                              local_files_only=True)


def test_cli_qwen_failure_exits_cleanly(env, monkeypatch):
    repo, store = env
    import projecttrans_rl.translator.tokenizer as tk

    def boom(*a, **k):
        raise tk.TokenizerUnavailableError("tokenizer unavailable (test)")

    monkeypatch.setattr(tk, "load_hf_token_counter", boom)
    out, err = io.StringIO(), io.StringIO()
    code = main(["context", str(store.root), "--repo", str(repo), "--module", "pkg/core.py", "--tokenizer", "qwen"],
                stdout=out, stderr=err)
    assert code == EXIT_USAGE and "tokenizer unavailable (test)" in err.getvalue() and out.getvalue() == ""


def test_cli_overflow_json(env):
    repo, store = env
    out, err = io.StringIO(), io.StringIO()
    code = main(["context", str(store.root), "--repo", str(repo), "--module", "pkg/core.py", "--max-tokens", "5",
                 "--format", "json"], stdout=out, stderr=err)
    assert code == EXIT_USAGE and json.loads(out.getvalue())["status"] == "context_budget_exceeded"
    out2 = io.StringIO()
    assert main(["context", str(store.root), "--repo", str(repo), "--module", "pkg/core.py"], stdout=out2,
                stderr=io.StringIO()) == EXIT_OK
    assert "APPROXIMATE" in out2.getvalue()


def test_tokenizer_layer_import_is_lazy():
    code = ("import sys\nimport projecttrans_rl.translator.tokenizer, projecttrans_rl.context, projecttrans_rl.cli.main\n"
            "print(','.join(m for m in ('transformers','torch','huggingface_hub','tokenizers') if m in sys.modules))\n")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""


def test_callable_counter_metadata():
    c = CallableTokenCounter("words", lambda s: len(s.split()), exact=True)
    assert c.metadata() == {"kind": "callable", "exact": True}
