"""Stage 7: baseline translation orchestration with a mock provider.

No model, GPU or network is used. Mock results test the pipeline only.
"""

from __future__ import annotations

import dataclasses
import json
import shutil

import pytest

from projecttrans_rl.config import ContextConfig, ProjectConfig, TranslationConfig
from projecttrans_rl.context import CallableTokenCounter
from projecttrans_rl.environment.runner import translate_project
from projecttrans_rl.environment.workspace import WorkspaceError
from projecttrans_rl.experiments.translation_baseline import run_baseline_comparison
from projecttrans_rl.translator.output import FormatError
from projecttrans_rl.translator.prompts import (
    CONDITION_SECTIONS,
    PROMPT_VERSION,
    Condition,
    build_messages,
    with_retry_note,
)
from projecttrans_rl.translator.provider import (
    GenerationResult,
    MockProvider,
    PromptCountingProvider,
    ProviderError,
)

from translation_helpers import EXAMPLE, echo_valid, metadata, response, store_for, target_of

ORDER = ["geometry/vector.py", "geometry/shapes.py", "geometry/stats.py", "geometry/__init__.py"]
WORDS = CallableTokenCounter("words", lambda t: len(t.split()))


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tg")
    repo = tmp / "tiny_geometry"
    shutil.copytree(EXAMPLE, repo)
    return repo, store_for(repo, tmp / "manifest")


def run(example, tmp_path, provider, cfg=None, **kw):
    repo, store = example
    kw.setdefault("counter", WORDS)
    return translate_project(store, repo, tmp_path / "out", provider, cfg or ProjectConfig(), **kw)


# -- end to end ------------------------------------------------------------


@pytest.mark.parametrize("condition", list(Condition))
def test_multi_file_project_is_translated_into_workspace(example, tmp_path, condition):
    provider = MockProvider([echo_valid])
    r = run(example, tmp_path, provider, condition=condition)
    assert [x.source_path for x in r.records] == ORDER
    assert [x.status for x in r.records] == ["written"] * 4
    ws = tmp_path / "out" / "workspace"
    for rel in ("include/geometry/vector.hpp", "src/geometry/vector.cpp", "include/geometry/__init__.hpp",
                "src/geometry/stats.cpp"):
        assert (ws / rel).is_file()
    files = sorted(p.relative_to(ws).as_posix() for p in ws.rglob("*") if p.is_file())
    assert all(f.startswith(("include/geometry/", "src/geometry/")) or f == "MIGRATION_MAP.json" for f in files)
    for name in ("results.jsonl", "summary.json", "metadata.json"):
        assert (tmp_path / "out" / name).is_file()
    meta = json.loads((tmp_path / "out" / "metadata.json").read_text())
    assert meta["condition"] == condition.value and meta["prompt_version"] == PROMPT_VERSION
    assert meta["provider"]["kind"] == "mock" and meta["generation"]["do_sample"] is False
    assert meta["config"]["context"]["max_tokens"] == 16000
    s = r.summary
    assert s["valid_output_rate"] == 1.0 and s["first_attempt_valid"] == 4
    assert s["compiled"] == s["tests"] == "not_evaluated"
    vec = r.records[0]
    assert vec.source_public_symbols == ["ORIGIN", "Vec2"] and vec.declared_public_symbol_coverage == 0.5
    init = r.records[3]
    assert set(init.source_public_symbols) == {"Polygon", "Rectangle", "Shape", "Vec2", "largest", "total_area"}
    mm = json.loads((ws / "MIGRATION_MAP.json").read_text())
    assert [m["status"] for m in mm["modules"]] == ["written"] * 4


def test_conditions_differ_only_in_context(example, tmp_path):
    prompts = {}
    for c in Condition:
        p = MockProvider([echo_valid])
        run(example, tmp_path / c.value, p, condition=c)
        prompts[c] = {target_of(m)[0]: m for m in p.calls}
    stats = "file:geometry/stats.py"
    systems = {prompts[c][stats][0]["content"] for c in Condition}
    assert len(systems) == 1, "system prompt must be identical across conditions"
    a, b, c = (prompts[x][stats][1]["content"] for x in Condition)
    assert "project dependencies available to include" not in a and "Target module in the project" not in a
    assert "geometry/shapes.hpp" in b and "Target module in the project" in b
    assert "Symbols used from geometry.shapes" not in b
    assert "Symbols used from geometry.shapes" in c
    # C sees headers generated earlier in the same run; A/B never do.
    assert "Already translated C++17 interface of geometry.shapes" in c
    assert "shapes_marker" in c and "shapes_marker" not in a + b
    assert "def offsets(points" in a and "def offsets(points" in b and "def offsets(points" in c


def test_comparison_writes_report_and_shared_settings(example, tmp_path):
    repo, store = example
    comp = run_baseline_comparison(store, repo, tmp_path / "cmp", MockProvider([echo_valid]), ProjectConfig(),
                                   counter=WORDS, run_label="pytest")
    assert set(comp["conditions"]) == {"source_only", "manifest", "project_context"}
    assert comp["shared"]["identical_across_conditions"] is True
    report = (tmp_path / "cmp" / "report.md").read_text()
    assert "Mock provider" in report and "Nothing was compiled or tested" in report
    assert json.loads((tmp_path / "cmp" / "comparison.json").read_text())["run_label"] == "pytest"
    assert len(comp["per_module"]) == 4


# -- retry policy ----------------------------------------------------------


def test_recoverable_format_error_is_retried_with_note(example, tmp_path):
    bad = lambda m, i: "I translated it but forgot the format."  # noqa: E731
    provider = MockProvider([bad, echo_valid])
    r = run(example, tmp_path, provider, modules=["geometry/vector.py"])
    rec = r.records[0]
    assert rec.status == "written" and len(rec.attempts) == 2
    assert rec.attempts[0].parse_error["code"] == "missing_marker"
    assert "rejected by the output validator: [missing_marker]" in provider.calls[1][-1]["content"]
    assert rec.attempts[0].prompt_sha256 != rec.attempts[1].prompt_sha256
    assert r.summary["valid_after_retry"] == 1 and r.summary["first_attempt_valid"] == 0
    assert (tmp_path / "out" / rec.attempts[0].response_file).read_text().startswith("I translated")


def test_retries_are_bounded(example, tmp_path):
    cfg = ProjectConfig(translation=TranslationConfig(max_attempts=3))
    provider = MockProvider(["garbage"])
    r = run(example, tmp_path, provider, cfg, modules=["geometry/vector.py"])
    rec = r.records[0]
    assert rec.status == "format_error" and len(rec.attempts) == 3 and len(provider.calls) == 3
    assert not (tmp_path / "out/workspace/include").exists()


def test_non_recoverable_error_is_not_retried(example, tmp_path):
    def huge(m, i):
        mid, inc, _ = target_of(m)
        return response(mid, header="#pragma once\n" + "x" * 5000, source=f'#include "{inc}"\n')
    cfg = ProjectConfig(translation=TranslationConfig(max_file_bytes=1000))
    provider = MockProvider([huge, echo_valid])
    rec = run(example, tmp_path, provider, cfg, modules=["geometry/vector.py"]).records[0]
    assert rec.status == "format_error" and rec.error["code"] == "file_too_large" and len(provider.calls) == 1


def test_truncated_output_is_not_retried_or_written(example, tmp_path):
    def cut(m, i):
        return GenerationResult(echo_valid(m)[:40], "length", 100, 4096, 1.0)
    provider = MockProvider([cut, echo_valid])
    r = run(example, tmp_path, provider, modules=["geometry/vector.py"])
    rec = r.records[0]
    assert rec.status == "truncated_output" and len(provider.calls) == 1
    assert rec.attempts[0].finish_reason == "length"
    assert not (tmp_path / "out/workspace/include").exists()


def test_provider_error_is_recorded(example, tmp_path):
    provider = MockProvider([ProviderError("cuda_oom during generation")])
    rec = run(example, tmp_path, provider, modules=["geometry/vector.py"]).records[0]
    assert rec.status == "provider_error" and "cuda_oom" in rec.error["message"]


def test_module_id_mismatch_cannot_write_another_module(example, tmp_path):
    def wrong(m, i):
        return response("file:geometry/shapes.py")
    rec = run(example, tmp_path, MockProvider([wrong]), modules=["geometry/vector.py"]).records[0]
    assert rec.status == "format_error" and rec.error["code"] == "module_id_mismatch"
    assert not (tmp_path / "out/workspace/include").exists()


# -- budgets ---------------------------------------------------------------


def test_context_budget_exceeded_is_structured(example, tmp_path):
    cfg = ProjectConfig(context=ContextConfig(max_tokens=20, budget_ladder=(20, 16000)))
    provider = MockProvider([echo_valid])
    r = run(example, tmp_path, provider, cfg, modules=["geometry/shapes.py"])
    rec = next(x for x in r.records if x.source_path == "geometry/shapes.py")
    assert rec.status == "context_budget_exceeded" and rec.error["smallest_sufficient_budget"] == 16000
    assert provider.calls == []


def test_prompt_plus_generation_must_fit_model_window(example, tmp_path):
    cfg = ProjectConfig()
    big_counter = lambda text: 37_000  # noqa: E731  (simulated chat-template count)
    provider = MockProvider([echo_valid], token_counter=big_counter)
    rec = run(example, tmp_path, provider, cfg, modules=["geometry/vector.py"]).records[0]
    assert rec.status == "prompt_too_long" and provider.calls == []
    assert rec.error["prompt_tokens"] + rec.error["max_new_tokens"] > rec.error["context_window"] == 40960


def test_dry_run_counts_prompts_without_generating(example, tmp_path):
    class ChatCounter:
        name = "fake-chat"

        def count_chat(self, messages, *, enable_thinking):
            assert enable_thinking is False
            return sum(len(m["content"].split()) for m in messages) + 10

    provider = PromptCountingProvider(ChatCounter())
    r = run(example, tmp_path, provider, dry_run=True)
    assert [x.status for x in r.records] == ["dry_run"] * 4
    assert all(x.prompt_tokens and x.prompt_tokens > 10 for x in r.records)
    assert list((tmp_path / "out/responses").iterdir()) == []
    with pytest.raises(ValueError, match="cannot generate"):
        translate_project(example[1], example[0], tmp_path / "out2", provider, ProjectConfig(), counter=WORDS)


# -- skips, safety, reproducibility ---------------------------------------


def test_skips_tests_empty_broken_and_unmappable_modules(make_repo, tmp_path):
    repo = make_repo({
        "pkg/__init__.py": "# just a comment\n",
        "pkg/core.py": "def f():\n    return 1\n",
        "pkg/broken.py": "def oops(:\n",
        "tests/test_core.py": "from pkg.core import f\nSECRET_HIDDEN_TEST = 1\ndef test_f():\n    assert f() == 1\n",
        "run-me.py": "print('hi')\n",
    })
    store = store_for(repo, tmp_path / "m")
    provider = MockProvider([echo_valid])
    r = translate_project(store, repo, tmp_path / "out", provider, ProjectConfig(), counter=WORDS)
    by = {x.source_path: x for x in r.records}
    assert by["pkg/core.py"].status == "written"
    assert (by["pkg/__init__.py"].status, by["pkg/__init__.py"].skip_reason) == ("skipped", "empty_module")
    assert by["pkg/broken.py"].skip_reason == "syntax_error"
    assert by["tests/test_core.py"].skip_reason == "test_module"
    assert by["run-me.py"].skip_reason == "unmappable"
    assert r.summary["modules_attempted"] == 1 and r.summary["valid_output_rate"] == 1.0
    # Test-module content never reaches a prompt.
    assert all("SECRET_HIDDEN_TEST" not in m["content"] for call in provider.calls for m in call)


def test_output_dir_must_be_empty(example, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "keep.txt").write_text("user data")
    with pytest.raises(WorkspaceError, match="not empty"):
        run(example, tmp_path, MockProvider([echo_valid]))
    assert (tmp_path / "out" / "keep.txt").read_text() == "user data"


def test_prompt_version_mismatch_is_refused(example, tmp_path):
    cfg = ProjectConfig(generation=dataclasses.replace(ProjectConfig().generation, prompt_version="translate-module-v0"))
    with pytest.raises(ValueError, match="prompt_version"):
        run(example, tmp_path, MockProvider([echo_valid]), cfg)


def test_runs_are_deterministic(example, tmp_path):
    def snapshot(d):
        out = {}
        for p in sorted((d / "workspace").rglob("*")):
            if p.is_file():
                out[p.relative_to(d).as_posix()] = p.read_text()
        out["results"] = (d / "results.jsonl").read_text()
        return out
    run(example, tmp_path / "a", MockProvider([echo_valid]))
    run(example, tmp_path / "b", MockProvider([echo_valid]))
    assert snapshot(tmp_path / "a" / "out") == snapshot(tmp_path / "b" / "out")


def test_build_messages_rejects_mismatched_bundle(example):
    repo, store = example
    from projecttrans_rl.context import build_context
    from projecttrans_rl.environment.workspace import plan_layout

    bundle = build_context(store, repo, "geometry/vector.py", counter=WORDS,
                           sections=CONDITION_SECTIONS[Condition.SOURCE_ONLY])
    lay = plan_layout(store)[0]["file:geometry/vector.py"]
    with pytest.raises(ValueError, match="do not match condition"):
        build_messages(bundle, lay, Condition.PROJECT_CONTEXT)
    msgs = build_messages(bundle, lay, Condition.SOURCE_ONLY)
    retry = with_retry_note(msgs, FormatError("missing_marker", "x", True), 2)
    assert msgs[-1]["content"] != retry[-1]["content"] and msgs[0] == retry[0]


def test_section_filter_validation(example):
    repo, store = example
    from projecttrans_rl.context import ContextError, build_context

    with pytest.raises(ContextError, match="target_source"):
        build_context(store, repo, "geometry/vector.py", counter=WORDS, sections=("project_overview",))
    with pytest.raises(ContextError, match="unknown context section"):
        build_context(store, repo, "geometry/vector.py", counter=WORDS, sections=("target_source", "bogus"))
    b = build_context(store, repo, "geometry/stats.py", counter=WORDS, sections=("target_source",))
    assert [i.section for i in b.items] == ["target_source"] and b.omitted == ()
    assert b.sections == ("target_source",)


def test_analyze_to_manifest_pipeline(tmp_path):
    from projecttrans_rl.analyzer.pipeline import analyze_to_manifest

    store = analyze_to_manifest(EXAMPLE, tmp_path / "m")
    assert sorted(m.path for m in store.modules) == sorted(ORDER)
    with pytest.raises(Exception):
        analyze_to_manifest(EXAMPLE, tmp_path / "m")  # refuses to overwrite by default


# -- Phase 1: the recorded tokenizer configuration matches the counter used --


class FakeQwenCounter:
    """Exact-looking counter with Hugging Face metadata (no transformers)."""

    exact = True
    name = "hf:Qwen/Qwen3-8B@b968826d9c46"

    def __init__(self, revision="b968826d9c46dd6066d109eabc6255188de91218", model_id="Qwen/Qwen3-8B"):
        self.revision, self.model_id = revision, model_id

    def count(self, text):
        return len(text.split())

    def count_chat(self, messages, *, enable_thinking):
        return sum(self.count(m["content"]) for m in messages) + 5

    def metadata(self):
        return {"kind": "huggingface", "exact": True, "model_id": self.model_id, "name": self.name,
                "requested_revision": self.revision, "resolved_revision": self.revision,
                "chat_template_sha256": "abc"}


def qwen_cfg():
    cfg = ProjectConfig()
    return dataclasses.replace(cfg, context=dataclasses.replace(cfg.context, tokenizer="qwen"))


def test_exact_counter_with_approximate_config_is_refused(example, tmp_path):
    with pytest.raises(ValueError, match="set context.tokenizer = 'qwen'"):
        run(example, tmp_path, MockProvider([echo_valid]), counter=FakeQwenCounter())


@pytest.mark.parametrize("counter, match", [
    (WORDS, "exact"),
    (FakeQwenCounter(model_id="Qwen/Qwen3-4B"), "model_id"),
    (FakeQwenCounter(revision="0" * 40), "revision"),
])
def test_qwen_config_requires_the_pinned_exact_tokenizer(example, tmp_path, counter, match):
    with pytest.raises(ValueError, match=match):
        run(example, tmp_path, MockProvider([echo_valid]), cfg=qwen_cfg(), counter=counter)


def test_effective_tokenizers_are_recorded(example, tmp_path):
    counter = FakeQwenCounter()
    r = run(example, tmp_path, MockProvider([echo_valid]), cfg=qwen_cfg(), counter=counter,
            modules=["geometry/vector.py"])
    tok = r.metadata["tokenizers"]
    assert tok["configured_context_tokenizer"] == "qwen" == r.metadata["config"]["context"]["tokenizer"]
    assert tok["context_budget"] == {"counter": counter.name, "kind": "huggingface", "exact": True}
    assert tok["prompt_count"]["kind"] == "mock" and tok["prompt_count"]["exact"] is False
    assert r.records[0].context["exact"] is True

    p = PromptCountingProvider(counter)
    tok = run(example, tmp_path / "dry", p, cfg=qwen_cfg(), counter=counter, dry_run=True,
              modules=["geometry/vector.py"]).metadata["tokenizers"]
    assert tok["prompt_count"]["exact"] is True and tok["prompt_count"]["chat_template_sha256"] == "abc"


def test_failed_attempt_error_codes_are_summarized(example, tmp_path):
    bad = lambda m, i: "no format at all"  # noqa: E731
    r = run(example, tmp_path, MockProvider([bad, echo_valid]), modules=["geometry/vector.py"])
    assert r.summary["error_codes"] == {} and r.summary["valid_after_retry"] == 1
    assert sum(r.summary["attempt_error_codes"].values()) == 1
