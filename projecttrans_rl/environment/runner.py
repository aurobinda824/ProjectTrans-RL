"""Baseline project translation orchestration (Stage 7).

:func:`translate_project` walks the analyzer's dependency order, builds a
token-budgeted context for one condition, asks a provider for a
``TRANSLATE_MODULE`` action, validates it, and writes the header/source to
paths the orchestrator chose. Every module ends in exactly one status:

* ``written`` - validated output written to the workspace (NOT compiled or
  tested; that is Stage 8).
* ``dry_run`` - prompt built and counted, no generation requested.
* ``context_budget_exceeded`` - the source alone does not fit
  ``context.max_tokens`` (source is never truncated).
* ``prompt_too_long`` - chat prompt + ``max_new_tokens`` exceeds
  ``model.context_window``.
* ``truncated_output`` - generation hit ``max_new_tokens`` (not retried).
* ``format_error`` - the last attempt failed validation.
* ``provider_error`` - generation failed (e.g. CUDA OOM).
* ``workspace_error`` - a write was refused.
* ``skipped`` - not translated, with ``skip_reason`` (``test_module``,
  ``syntax_error``, ``stub_file``, ``empty_module``, ``unmappable``,
  ``not_selected``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from .. import __version__
from ..analyzer.store import AnalysisStore
from ..config.schema import ProjectConfig
from ..context import ContextBudgetExceeded, ContextError, build_context_result, read_verified_source
from ..context.tokens import TokenCounter, counter_metadata
from ..translator.output import OUTPUT_SCHEMA_VERSION, parse_translation_output
from ..translator.prompts import (
    CONDITION_LABELS,
    CONDITION_SECTIONS,
    Condition,
    build_messages,
    messages_sha256,
    resolve_prompt_version,
    with_retry_note,
)
from ..translator.provider import GenerationSettings, ProviderError, TranslationProvider
from .workspace import TranslationWorkspace, WorkspaceError, plan_layout

__all__ = ["RUN_SCHEMA_VERSION", "ModuleRecord", "TranslationRun", "STATUSES", "check_counter_matches_config",
           "effective_tokenizers", "translate_project"]

RUN_SCHEMA_VERSION = "1"
STATUSES = ("written", "dry_run", "context_budget_exceeded", "prompt_too_long", "truncated_output", "format_error",
            "provider_error", "workspace_error", "skipped")
_COMMENT_ONLY = re.compile(r"\A(?:\s*(?:#[^\n]*)?\n?)*\Z")


@dataclass
class AttemptRecord:
    attempt: int
    prompt_sha256: str
    prompt_tokens: int | None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    latency_seconds: float | None = None
    response_file: str | None = None
    response_sha256: str | None = None
    parse_error: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    thinking_chars: int = 0
    provider_extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModuleRecord:
    module_id: str
    source_path: str
    condition: str
    status: str
    order_index: int
    skip_reason: str | None = None
    error: dict[str, Any] | None = None
    source_sha256: str | None = None
    target: dict[str, Any] | None = None
    context: dict[str, Any] | None = None
    prompt_tokens: int | None = None
    attempts: list[AttemptRecord] = field(default_factory=list)
    written_files: list[dict[str, Any]] = field(default_factory=list)
    declared: dict[str, Any] | None = None
    """Model-declared metadata (public symbols, unsupported features...). Not verified."""
    source_public_symbols: list[str] = field(default_factory=list)
    declared_public_symbol_coverage: float | None = None
    """Fraction of the module's public top-level Python names that the model
    *declared* a C++ mapping for. A self-report, not a verified interface check."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TranslationRun:
    out_dir: Path
    metadata: dict[str, Any]
    records: list[ModuleRecord]
    summary: dict[str, Any]


def _git_commit(start: Path) -> str | None:
    env = os.environ.get("PROJECTTRANS_GIT_COMMIT")
    if env:
        return env
    import subprocess

    try:
        out = subprocess.run(["git", "-C", str(start), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", str(start), "status", "--porcelain"], capture_output=True, text=True,
                               timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() + ("+dirty" if dirty.returncode == 0 and dirty.stdout.strip() else "")


def _slug(module_id: str) -> str:
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", module_id.split(":", 1)[-1]).strip("._") or "module"
    return f"{base}-{hashlib.sha256(module_id.encode()).hexdigest()[:8]}"


def _public_names(store: AnalysisStore, node: str) -> list[str]:
    shard = store.module(node)
    # Top-level public definitions, plus re-exports listed in a static
    # ``__all__`` (the public interface of a package ``__init__``).
    return sorted({s.name for s in shard.interface.symbols
                   if "." not in s.qualname and s.visibility == "public"
                   and (s.kind in ("function", "class", "variable") or (s.kind == "import" and s.exported is True))})


def _order(store: AnalysisStore) -> list[str]:
    seen: list[str] = []
    for group in store.translation_order():
        for n in sorted(group):
            if n.startswith("file:") and n not in seen:
                seen.append(n)
    for s in sorted(store.modules, key=lambda m: m.node_id):
        if s.node_id.startswith("file:") and s.node_id not in seen:
            seen.append(s.node_id)
    return seen


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def check_counter_matches_config(counter: TokenCounter, config: ProjectConfig) -> None:
    """Refuse a context counter that contradicts ``config.context.tokenizer``.

    The recorded configuration must describe the counter that was actually
    used: ``"qwen"`` requires the exact tokenizer of ``config.model.model_id``
    at the pinned tokenizer revision; ``"approximate"`` forbids an exact
    model tokenizer (set ``context.tokenizer = "qwen"`` instead). Raises
    ``ValueError``.
    """
    meta = counter_metadata(counter)
    wanted = config.context.tokenizer
    if wanted == "qwen":
        rev = config.model.tokenizer_revision or config.model.revision
        if not meta.get("exact") or meta.get("kind") != "huggingface":
            raise ValueError(f"context.tokenizer = 'qwen' but the context counter is {meta.get('kind')!r} "
                             f"(exact={meta.get('exact')}); pass the exact Qwen tokenizer")
        if meta.get("model_id") != config.model.model_id:
            raise ValueError(f"context counter tokenizer {meta.get('model_id')!r} != model.model_id "
                             f"{config.model.model_id!r}")
        if rev and meta.get("requested_revision") != rev:
            raise ValueError(f"context counter tokenizer revision {meta.get('requested_revision')!r} != {rev!r}")
        resolved = meta.get("resolved_revision")
        if rev and len(rev) == 40 and resolved is not None and resolved != rev:
            raise ValueError(f"context counter tokenizer resolved to {resolved!r}, not the pinned {rev!r}")
    elif meta.get("kind") == "huggingface" or (meta.get("exact") and wanted == "approximate"):
        raise ValueError("context.tokenizer = 'approximate' but an exact model tokenizer was passed as the context "
                         "counter; set context.tokenizer = 'qwen' so the recorded config matches the counter used")


def effective_tokenizers(counter: TokenCounter, provider: TranslationProvider, config: ProjectConfig) -> dict[str, Any]:
    """Which tokenizer produced each recorded token count."""
    pmeta = provider.metadata()
    ptok = pmeta.get("tokenizer") if isinstance(pmeta.get("tokenizer"), dict) else None
    cmeta = counter_metadata(counter)
    return {
        "configured_context_tokenizer": config.context.tokenizer,
        "context_budget": {"counter": cmeta.get("name") or getattr(counter, "name", None),
                           "kind": cmeta.get("kind"), "exact": bool(cmeta.get("exact"))},
        "prompt_count": ({"counter": ptok.get("name") or f"hf:{ptok.get('model_id')}", "kind": ptok.get("kind"),
                          "exact": bool(ptok.get("exact")), "chat_template_sha256": ptok.get("chat_template_sha256"),
                          "method": "tokenizer.apply_chat_template(add_generation_prompt=True)"}
                         if ptok else {"counter": pmeta.get("name"), "kind": pmeta.get("kind"), "exact": False,
                                       "method": "provider.count_prompt_tokens (no model tokenizer)"}),
    }


def translate_project(
    store: AnalysisStore,
    repo_root: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    provider: TranslationProvider,
    config: ProjectConfig,
    *,
    condition: Condition | str | None = None,
    counter: TokenCounter | None = None,
    modules: Iterable[str] | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
    run_label: str = "",
    progress: Callable[[str], None] | None = None,
) -> TranslationRun:
    """Translate every eligible module of a project for one condition.

    ``out_dir`` receives ``workspace/`` (translated files and
    ``MIGRATION_MAP.json``), ``responses/`` (raw model text, untrusted, never
    executed), ``prompts/`` (if ``translation.save_prompts``),
    ``results.jsonl``, ``summary.json`` and ``metadata.json``. ``out_dir``
    must be new or empty unless ``overwrite``.

    ``counter`` is the context token counter (default: from
    ``config.context``). ``modules`` restricts translation to these node IDs
    or paths (others are recorded as ``skipped``/``not_selected``).
    """
    from ..context.tokens import counter_from_config

    cond = Condition(condition or config.translation.condition)
    tcfg = config.translation
    prompt_version = resolve_prompt_version(config.generation.prompt_version)
    if not dry_run and not getattr(provider, "can_generate", True):
        raise ValueError(f"provider {provider.name!r} cannot generate; use dry_run=True")
    counter = counter or counter_from_config(config.context, config.model)
    check_counter_matches_config(counter, config)
    settings = GenerationSettings.from_config(config.generation, config.model)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise WorkspaceError(f"output directory {out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    ws = TranslationWorkspace(out / "workspace", overwrite=overwrite)
    (out / "responses").mkdir(exist_ok=True)
    if tcfg.save_prompts:
        (out / "prompts").mkdir(exist_ok=True)

    layouts, unmappable = plan_layout(store, tcfg)
    selected: set[str] | None = None
    if modules is not None:
        selected = {store.summary(m).node_id for m in modules}
    translated_headers: dict[str, str] = {}
    records: list[ModuleRecord] = []
    started = datetime.now(timezone.utc)
    t_run = time.perf_counter()
    log = progress or (lambda _msg: None)

    for idx, node in enumerate(_order(store)):
        s = store.summary(node)
        rec = ModuleRecord(node, s.path, cond.value, "skipped", idx, source_sha256=s.sha256)
        records.append(rec)
        if selected is not None and node not in selected:
            rec.skip_reason = "not_selected"
            continue
        if s.is_test and not config.context.include_test_modules:
            rec.skip_reason = "test_module"
            continue
        if s.path.endswith(".pyi"):
            rec.skip_reason = "stub_file"
            continue
        if s.ast_status != "ok":
            rec.skip_reason = "syntax_error" if "syntax" in s.ast_status else f"ast_{s.ast_status}"
            continue
        if node in unmappable:
            rec.skip_reason = "unmappable"
            rec.error = {"code": "unmappable", "message": unmappable[node]}
            continue
        try:
            text, _ = read_verified_source(store, repo_root, node)
        except ContextError as exc:
            rec.status, rec.error = "skipped", {"code": "unreadable_source", "message": str(exc)}
            rec.skip_reason = "unreadable_source"
            continue
        if not tcfg.translate_empty_modules and _COMMENT_ONLY.match(text):
            rec.skip_reason = "empty_module"
            continue
        target = layouts[node]
        rec.target = target.to_dict()
        rec.source_public_symbols = _public_names(store, node)
        log(f"[{CONDITION_LABELS[cond]}] {s.path}")

        deps = [n for n in store.dependencies(node, depth=1).nodes[1:] if n in layouts]
        result = build_context_result(
            store, repo_root, node, config.context, counter=counter,
            translated_interfaces={d: translated_headers[d] for d in deps if d in translated_headers}
            if cond is Condition.PROJECT_CONTEXT else None,
            sections=CONDITION_SECTIONS[cond])
        if isinstance(result, ContextBudgetExceeded):
            rec.status = "context_budget_exceeded"
            rec.error = {"code": "context_budget_exceeded", **result.to_dict()}
            continue
        bundle = result
        rec.context = {
            "max_tokens": bundle.max_tokens, "assembled_tokens": bundle.assembled_tokens,
            "exact": bundle.token_counts_exact, "token_counter": bundle.token_counter,
            "sections": list(bundle.sections or ()), "included": [i.item_id for i in bundle.items],
            "omitted_count": len(bundle.omitted), "exclusion_reasons": bundle.exclusion_reasons,
            "token_breakdown": bundle.token_breakdown,
            "generated_items": [i.item_id for i in bundle.items if i.section == "translated_dependencies"],
        }
        base = build_messages(bundle, target, cond, dependency_layouts=[layouts[d] for d in sorted(deps)],
                              conventions=config.context.conventions)
        messages = base
        slug = _slug(node)
        for attempt in range(1, tcfg.max_attempts + 1):
            ptoks = provider.count_prompt_tokens(messages, settings)
            if attempt == 1:
                rec.prompt_tokens = ptoks
            ar = AttemptRecord(attempt, messages_sha256(messages), ptoks)
            rec.attempts.append(ar)
            if tcfg.save_prompts:
                _write_json(out / "prompts" / f"{slug}.attempt{attempt}.json", messages)
            if ptoks is not None and ptoks + settings.max_new_tokens > config.model.context_window:
                rec.status = "prompt_too_long"
                rec.error = {"code": "prompt_too_long", "prompt_tokens": ptoks,
                             "max_new_tokens": settings.max_new_tokens, "context_window": config.model.context_window}
                break
            if dry_run:
                rec.status = "dry_run"
                break
            try:
                gen = provider.generate(messages, settings)
            except ProviderError as exc:
                rec.status, rec.error = "provider_error", {"code": "provider_error", "message": str(exc)}
                break
            resp = out / "responses" / f"{slug}.attempt{attempt}.txt"
            resp.write_text(gen.text, encoding="utf-8")
            ar.response_file = str(resp.relative_to(out))
            ar.response_sha256 = hashlib.sha256(gen.text.encode("utf-8")).hexdigest()
            ar.completion_tokens, ar.finish_reason = gen.completion_tokens, gen.finish_reason
            ar.latency_seconds, ar.provider_extra = gen.latency_seconds, dict(gen.extra)
            if gen.prompt_tokens is not None:
                ar.prompt_tokens = gen.prompt_tokens
            if gen.finish_reason == "length":
                rec.status = "truncated_output"
                rec.error = {"code": "truncated_output", "max_new_tokens": settings.max_new_tokens}
                break
            parsed = parse_translation_output(gen.text, expected_module_id=node, own_include_path=target.include_path,
                                              max_file_bytes=tcfg.max_file_bytes,
                                              max_response_chars=tcfg.max_response_chars)
            ar.thinking_chars = parsed.thinking_chars
            ar.warnings = list(parsed.warnings)
            if parsed.ok:
                action = parsed.action
                assert action is not None
                try:
                    files = [ws.write_text(target.header_path, action.header),
                             ws.write_text(target.source_file_path, action.source)]
                except WorkspaceError as exc:
                    rec.status, rec.error = "workspace_error", {"code": "workspace_error", "message": str(exc)}
                    break
                rec.status = "written"
                rec.error = None
                rec.written_files = [asdict(f) for f in files]
                rec.declared = action.metadata_dict()
                translated_headers[node] = action.header
                declared = {m.python.split(".")[-1] for m in action.public_symbols}
                if rec.source_public_symbols:
                    rec.declared_public_symbol_coverage = round(
                        len(declared & set(rec.source_public_symbols)) / len(rec.source_public_symbols), 4)
                break
            err = parsed.error
            assert err is not None
            ar.parse_error = asdict(err)
            rec.status, rec.error = "format_error", {"code": err.code, "message": err.message,
                                                     "recoverable": err.recoverable}
            if not err.recoverable:
                break
            messages = with_retry_note(base, err, attempt + 1)

    elapsed = time.perf_counter() - t_run
    migration_map = {
        "schema_version": RUN_SCHEMA_VERSION,
        "kind": "projecttrans_rl.migration_map",
        "note": "Generated files are untrusted, unverified model output (not compiled or tested at Stage 7).",
        "modules": [{"module_id": r.module_id, "source_path": r.source_path, "status": r.status,
                     "target": r.target, "files": r.written_files,
                     "public_symbols": (r.declared or {}).get("public_symbols", []),
                     "unsupported_features": (r.declared or {}).get("unsupported_features", [])}
                    for r in records],
    }
    _write_json(ws.root / "MIGRATION_MAP.json", migration_map)
    summary = summarize(records)
    metadata = {
        "schema_version": RUN_SCHEMA_VERSION,
        "kind": "projecttrans_rl.translation_run",
        "run_label": run_label,
        "started_utc": started.isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed, 2),
        "condition": cond.value,
        "condition_label": CONDITION_LABELS[cond],
        "context_sections": list(CONDITION_SECTIONS[cond]),
        "dry_run": dry_run,
        "prompt_version": prompt_version,
        "output_schema_version": OUTPUT_SCHEMA_VERSION,
        "generation": settings.to_dict(),
        "provider": provider.metadata(),
        "context_counter": counter_metadata(counter),
        "tokenizers": effective_tokenizers(counter, provider, config),
        "config": config.to_dict(),
        "config_fingerprint": config.fingerprint(),
        "manifest_sha256": store.manifest_sha256,
        "repository": store.root_name,
        "package_version": __version__,
        "git_commit": _git_commit(Path(__file__).resolve().parent),
        "evaluation_note": "Stage 7 measures output validity only. Nothing was compiled or tested; "
                           "'written' does not mean correct.",
    }
    with (out / "results.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.to_dict(), sort_keys=True, ensure_ascii=False) + "\n")
    _write_json(out / "summary.json", summary)
    _write_json(out / "metadata.json", metadata)
    return TranslationRun(out, metadata, records, summary)


def summarize(records: list[ModuleRecord]) -> dict[str, Any]:
    """Aggregate metrics for one run. Rates use ``attempted`` (modules that
    reached prompt construction) as the denominator; skipped modules are
    reported separately and never counted as successes."""
    counts = {s: 0 for s in STATUSES}
    skips: dict[str, int] = {}
    for r in records:
        counts[r.status] += 1
        if r.status == "skipped":
            skips[r.skip_reason or "unknown"] = skips.get(r.skip_reason or "unknown", 0) + 1
    attempted = [r for r in records if r.status != "skipped"]
    generated = [r for r in attempted if r.attempts and r.attempts[0].finish_reason is not None]
    first_ok = sum(1 for r in generated if r.status == "written" and len(r.attempts) == 1)
    after_retry = sum(1 for r in generated if r.status == "written" and len(r.attempts) > 1)

    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 3) if values else None

    errors: dict[str, int] = {}
    attempt_errors: dict[str, int] = {}
    warnings: dict[str, int] = {}
    for r in attempted:
        if r.error and r.status != "written":
            errors[r.error.get("code", "unknown")] = errors.get(r.error.get("code", "unknown"), 0) + 1
        for a in r.attempts:
            if a.parse_error:
                code = a.parse_error.get("code", "unknown")
                attempt_errors[code] = attempt_errors.get(code, 0) + 1
        for a in r.attempts:
            for w in a.warnings:
                key = w.split(":")[0]
                warnings[key] = warnings.get(key, 0) + 1
    written = [r for r in attempted if r.status == "written"]
    return {
        "modules_total": len(records),
        "modules_attempted": len(attempted),
        "modules_generated": len(generated),
        "status_counts": {k: v for k, v in counts.items() if v},
        "skip_reasons": dict(sorted(skips.items())),
        "error_codes": dict(sorted(errors.items())),
        "attempt_error_codes": dict(sorted(attempt_errors.items())),
        "warning_counts": dict(sorted(warnings.items())),
        "valid_output_rate": round(len(written) / len(generated), 4) if generated else None,
        "first_attempt_valid": first_ok,
        "valid_after_retry": after_retry,
        "total_attempts": sum(len(r.attempts) for r in generated),
        "mean_prompt_tokens": mean([r.prompt_tokens for r in attempted if r.prompt_tokens is not None]),
        "max_prompt_tokens": max((r.prompt_tokens for r in attempted if r.prompt_tokens is not None), default=None),
        "mean_context_tokens": mean([r.context["assembled_tokens"] for r in attempted if r.context]),
        "mean_completion_tokens": mean([a.completion_tokens for r in generated for a in r.attempts
                                        if a.completion_tokens is not None]),
        "total_generation_seconds": round(sum(a.latency_seconds or 0.0 for r in generated for a in r.attempts), 3),
        "declared_unsupported_features": sum(len((r.declared or {}).get("unsupported_features", [])) for r in written),
        "mean_declared_public_symbol_coverage": mean([r.declared_public_symbol_coverage for r in written
                                                      if r.declared_public_symbol_coverage is not None]),
        "compiled": "not_evaluated",
        "tests": "not_evaluated",
    }
