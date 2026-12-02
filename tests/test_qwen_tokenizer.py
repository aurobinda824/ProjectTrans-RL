"""Stage 6: real Qwen3-8B tokenizer (opt-in: PROJECTTRANS_RUN_TOKENIZER_TESTS=1).

Requires ``pip install -e ".[tokenizer]"`` and either network access to the
Hugging Face Hub or a cached snapshot of the pinned revision. Only tokenizer
files are downloaded.
"""

from __future__ import annotations

import textwrap

import pytest

from projecttrans_rl.analyzer import extract_repository, resolve_project
from projecttrans_rl.analyzer.manifest import build_manifest, write_manifest
from projecttrans_rl.analyzer.store import AnalysisStore
from projecttrans_rl.config import ContextConfig, ModelConfig
from projecttrans_rl.context import build_context, counter_from_config

pytestmark = pytest.mark.qwen_tokenizer

PINNED = ModelConfig().revision


@pytest.fixture(scope="module")
def qwen():
    return counter_from_config(ContextConfig(tokenizer="qwen"), ModelConfig())


def test_identity_metadata(qwen):
    ident = qwen.identity
    assert ident.model_id == "Qwen/Qwen3-8B"
    assert ident.requested_revision == ident.resolved_revision == PINNED and ident.pinned
    assert ident.tokenizer_class == "Qwen2Tokenizer"
    assert ident.vocab_size == 151669 and ident.model_max_length == 131072
    assert ident.add_special_tokens is False and ident.special_tokens["eos_token"] == "<|im_end|>"
    assert len(ident.files_sha256) == 64 and ident.chat_template_sha256
    meta = qwen.metadata()
    assert meta["exact"] is True and meta["resolved_revision"] == PINNED


def test_token_counts(qwen):
    s = "def f(x):\n    return x * 2\n"
    assert qwen.count(s) == len(qwen.encode(s)) == 11
    assert qwen.count("") == 0
    a, b = "class A:\n    pass\n", "class B(A):\n    pass\n"
    assert qwen.count(a) > 0 and qwen.count(a + b) <= qwen.count(a) + qwen.count(b) + 1


def test_exact_context_with_qwen(qwen, make_repo, tmp_path):
    repo = make_repo({
        "pkg/__init__.py": "",
        "pkg/a.py": "def helper(x: int) -> int:\n    return x + 1\n",
        "pkg/b.py": textwrap.dedent("""
            from .a import helper
            def run():
                return helper(1)
        """),
    })
    ast = extract_repository(repo)
    store = AnalysisStore.open(write_manifest(build_manifest(resolve_project(ast), ast), tmp_path / "m"))
    b = build_context(store, repo, "pkg/b.py", ContextConfig(max_tokens=200, tokenizer="qwen"), counter=qwen)
    assert b.token_counts_exact and b.tokenizer["resolved_revision"] == PINNED
    assert b.assembled_tokens == qwen.count(b.render()) <= 200
    assert b.items[0].tokens == qwen.count(f"### {b.items[0].title}\n{b.items[0].text.rstrip()}\n")


def test_chat_template_prompt_counting(qwen):
    """Stage 7: exact prompt length under the Qwen3 chat template."""
    msgs = [{"role": "system", "content": "You translate Python to C++17."},
            {"role": "user", "content": "Translate `def f(): return 1`."}]
    plain = sum(qwen.count(m["content"]) for m in msgs)
    off = qwen.count_chat(msgs, enable_thinking=False)
    on = qwen.count_chat(msgs, enable_thinking=True)
    assert off > plain and on > plain
    text = qwen.render_chat(msgs, enable_thinking=False)
    assert text.rstrip().endswith("</think>")          # empty think block when thinking is disabled
    assert "<think>" not in qwen.render_chat(msgs, enable_thinking=True).split("<|im_start|>assistant")[-1]
    assert off > on                                      # the empty think block costs tokens


def test_long_context_probe_prompts_with_real_chat_template(qwen):
    """Exact Qwen3 chat-template prompts for the 8K/16K/32K feasibility probe."""
    from projecttrans_rl.experiments.context_feasibility import build_probe_messages, filler_corpus

    counter = qwen
    corpus, _ = filler_corpus()
    ids = counter.encode(corpus)
    for target in (8000, 16000, 32000):
        _, n = build_probe_messages(counter, target, corpus, corpus_ids=ids, enable_thinking=False)
        assert abs(n - target) <= 8, (target, n)
