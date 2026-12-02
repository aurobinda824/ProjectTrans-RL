"""Evaluate one translated C++ project against its original Python project (Stage 8).

:func:`evaluate_translation` is independent of any model or provider: it
needs only the two directories (and, optionally, a differential case file).
Inputs are discovered without following symlinks, copied into a staging
area and never modified. Everything that compiles or executes code runs in a
verified sandbox; without one the result is ``sandbox_unavailable`` and
nothing is built or run.

Metrics are reported in four separate groups and are **not** combined into
a score (rewards are a later stage): structural validity, build
correctness, runtime correctness, translation completeness.
"""

from __future__ import annotations

import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import __version__
from ..analyzer.pipeline import analyze_to_manifest
from ..config.schema import ProjectConfig
from ..environment.runner import _git_commit
from .compiler import BuildResult, build_project, compile_limits, run_limits
from .completeness import check_completeness, expected_symbols, run_symbol_probes
from .differential import load_cases, run_cpp_cases, run_python_reference, summarize_cases
from .project import (HEADER_SUFFIXES, SOURCE_SUFFIXES, classify_cpp_project, discover_tree, read_untrusted_text,
                      stage_tree)
from .sandbox import Mount, SandboxUnavailable, select_sandbox
from .test_discovery import discover_python_tests
from .toolchain import detect_toolchain

__all__ = ["EVALUATION_SCHEMA_VERSION", "EVALUATOR_VERSION", "deterministic_view", "evaluate_translation",
           "render_report", "translation_provenance_from_run"]

EVALUATION_SCHEMA_VERSION = "2"
EVALUATOR_VERSION = "stage8.1-evaluator-2"
_VOLATILE = {"started_utc", "evaluated_utc", "seconds", "wall_seconds", "elapsed_seconds", "identity_seconds", "log", "nonce"}


def deterministic_view(report: Any) -> Any:
    """``report`` without timings and other run-specific fields."""
    if isinstance(report, dict):
        return {k: deterministic_view(v) for k, v in report.items() if k not in _VOLATILE}
    if isinstance(report, list):
        return [deterministic_view(v) for v in report]
    return report


def translation_provenance_from_run(run_dir: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Provenance of a Stage 7 run directory (``<run>/metadata.json`` next to
    its ``workspace/``): model, revisions, tokenizer, condition, prompt and
    generation settings. ``None`` if there is no readable metadata."""
    text = read_untrusted_text(Path(run_dir) / "metadata.json", 4 << 20)
    if text is None:
        return None
    try:
        m = json.loads(text)
    except ValueError:
        return None
    prov = m.get("provider") or {}
    tok = prov.get("tokenizer") or m.get("context_counter") or {}
    cfg = m.get("config") or {}
    return {
        "source": "stage7 metadata.json",
        "run_label": m.get("run_label"),
        "translation_git_commit": m.get("git_commit"),
        "condition": m.get("condition"),
        "condition_label": m.get("condition_label"),
        "dry_run": m.get("dry_run"),
        "provider": prov.get("name"),
        "model_id": prov.get("model_id"),
        "model_requested_revision": prov.get("requested_revision"),
        "model_resolved_revision": prov.get("resolved_revision"),
        "tokenizer": tok.get("name") or (m.get("context_counter") or {}).get("name"),
        "tokenizer_requested_revision": tok.get("requested_revision"),
        "tokenizer_resolved_revision": tok.get("resolved_revision"),
        "chat_template_sha256": tok.get("chat_template_sha256"),
        "prompt_version": m.get("prompt_version"),
        "output_schema_version": m.get("output_schema_version"),
        "generation": m.get("generation"),
        "context_max_tokens": (cfg.get("context") or {}).get("max_tokens"),
        "context_tokenizer_config": (cfg.get("context") or {}).get("tokenizer"),
        "config_fingerprint": m.get("config_fingerprint"),
        "manifest_sha256": m.get("manifest_sha256"),
        "started_utc": m.get("started_utc"),
    }


def _new_dir(path: Path) -> Path:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"output directory {path} is not empty; evaluation results are never overwritten")
    path.mkdir(parents=True, exist_ok=True)
    return path


def evaluate_translation(
    python_repo: str | os.PathLike[str],
    cpp_project: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    config: ProjectConfig | None = None,
    *,
    cases_path: str | os.PathLike[str] | None = None,
    sandbox: Any = None,
    label: str = "",
    reference_cache: dict[str, Any] | None = None,
    translation_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate and write ``report.json`` / ``report.md`` (plus staging,
    build logs and harnesses) to the new directory ``out_dir``. Returns the
    report. ``sandbox`` defaults to :func:`select_sandbox` with
    ``config.evaluator.sandbox``. ``reference_cache`` lets several
    evaluations of the same Python project and cases share one reference
    run. ``translation_provenance`` (see :func:`translation_provenance_from_run`)
    is recorded verbatim; when omitted it is read from ``metadata.json`` next
    to ``cpp_project`` if present."""
    cfg = config or ProjectConfig()
    ecfg = cfg.evaluator
    out = _new_dir(Path(out_dir))
    started = datetime.now(timezone.utc)
    limits = dict(max_files=ecfg.max_input_files, max_file_bytes=ecfg.max_input_file_bytes,
                  max_total_bytes=ecfg.max_input_total_bytes)

    cpp_tree = discover_tree(cpp_project, suffixes=(*HEADER_SUFFIXES, *SOURCE_SUFFIXES, "MIGRATION_MAP.json"),
                             **limits)
    cpp_staged = stage_tree(cpp_project, cpp_tree, out / "staged" / "cpp" / cpp_tree.root_name)
    project = classify_cpp_project(cpp_tree, cpp_staged)
    py_tree = discover_tree(python_repo, **limits)
    py_staged = stage_tree(python_repo, py_tree, out / "staged" / "python" / py_tree.root_name)
    tests = discover_python_tests(py_staged, py_tree)
    store = analyze_to_manifest(py_staged, out / "analysis", cfg)
    cases, cases_info = (load_cases(cases_path) if cases_path else ([], None))

    report: dict[str, Any] = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "kind": "projecttrans_rl.evaluation",
        "evaluator_version": EVALUATOR_VERSION,
        "package_version": __version__,
        "git_commit": _git_commit(Path(__file__).resolve().parent),
        "label": label,
        "started_utc": started.isoformat(timespec="seconds"),
        "status": "evaluated",
        "inputs": {"python": py_tree.to_dict(), "cpp": cpp_tree.to_dict(), "cases": cases_info,
                   "case_ids": [c.id for c in cases]},
        "translation": translation_provenance if translation_provenance is not None
        else translation_provenance_from_run(Path(cpp_project).parent),
        "config": {"evaluator": {k: (list(v) if isinstance(v, tuple) else v) for k, v in ecfg.__dict__.items()},
                   "fingerprint": cfg.fingerprint()},
        "environment": {"host_platform": platform.platform(), "host_python": platform.python_version()},
        "structure": project.to_dict(),
        "tests": tests.to_dict(),
    }
    build = BuildResult("not_run", None)
    case_results: list[Any] = []
    program: dict[str, Any] | None = None

    try:
        sb = sandbox if sandbox is not None else select_sandbox(ecfg.sandbox, image=ecfg.container_image)
        sb.verify()
        report["environment"]["sandbox"] = sb.describe()
    except SandboxUnavailable as exc:
        report["status"] = "sandbox_unavailable"
        report["environment"]["sandbox"] = {"available": False, "reason": str(exc)}
        sb = None

    if sb is not None:
        toolchain = detect_toolchain(sb, ecfg)
        report["environment"]["toolchain"] = toolchain.to_dict()
        if not toolchain.supported:
            report["status"] = "toolchain_unavailable"
        else:
            build = build_project(sb, cpp_staged, out / "build", project, toolchain, ecfg)
            if build.status == "ok" and build.mode == "executable":
                res = sb.run(["/work/bin/program"], mounts=[Mount(out / "build", "/work/bin"),
                                                            Mount(_new_dir(out / "program_scratch"), "/work/out",
                                                                  writable=True)],
                             workdir="/work/out", limits=run_limits(ecfg))
                program = {"status": res.status, "exit_code": res.exit_code, "signal": res.signal,
                           "seconds": res.wall_seconds, "stdout_head": res.stdout[:2000],
                           "stderr_head": res.stderr[:2000]}
            if cases:
                key = f"{py_tree.tree_sha256}:{(cases_info or {}).get('sha256')}"
                if reference_cache is not None and key in reference_cache:
                    reference, py_info = reference_cache[key]
                else:
                    reference, py_info = run_python_reference(sb, cases, Path(cases_path), py_staged,  # type: ignore[arg-type]
                                                              out / "python_reference", ecfg)
                    if reference_cache is not None:
                        reference_cache[key] = (reference, py_info)
                report["environment"]["python_reference"] = py_info
                namespaces: dict[str, str] = {}
                headers: dict[str, str] = {}
                for m in (project.migration_map or {}).get("modules", []):
                    t = m.get("target") or {}
                    if t.get("module_name") and m.get("status") == "written":
                        namespaces[t["module_name"]] = t.get("namespace", "")
                        headers[t["module_name"]] = t.get("include_path", "")
                archive_ok = build.archive is not None and build.archive.status == "ok"
                case_results = run_cpp_cases(sb, cases, reference, cpp_staged, out / "build",
                                             project.include_dirs, namespaces, headers, archive_ok,
                                             toolchain.compiler, toolchain.flags, ecfg)

    expected, not_expected, untranslated = expected_symbols(store, project.migration_map)
    probes = None
    if sb is not None and build.status != "not_run" and expected:
        archive_ok = build.archive is not None and build.archive.status == "ok"
        probes, probe_info = run_symbol_probes(sb, cpp_staged, out / "build", project.include_dirs, expected,
                                               toolchain.compiler, toolchain.flags, archive_ok, compile_limits(ecfg))
        report["environment"]["completeness_probes"] = probe_info
    completeness = check_completeness(store, cpp_staged, build.defined_symbols, project.migration_map,
                                      probes=probes, expected=expected, not_expected=not_expected,
                                      untranslated=untranslated,
                                      project_link_ok=(build.link is not None and build.link.status == "ok"))
    report["build"] = build.to_dict()
    report["runtime"] = {"program": program,
                         "differential": summarize_cases(case_results) if cases else None,
                         "cases": [r.to_dict() for r in case_results]}
    report["completeness"] = completeness.to_dict()
    report["metrics"] = _metrics(project, build, program, case_results if cases else None, completeness, tests)
    sbd = report["environment"].get("sandbox") or {}
    report["integrity"] = {
        "python_tree_sha256": py_tree.tree_sha256,
        "cpp_tree_sha256": cpp_tree.tree_sha256,
        "cases_sha256": (cases_info or {}).get("sha256"),
        "case_ids": [c.id for c in cases],
        "evaluator_git_commit": report["git_commit"],
        "evaluated_utc": report["started_utc"],
        "compiler": (report["environment"].get("toolchain") or {}).get("version_text"),
        "sandbox_backend": sbd.get("backend"),
        "seccomp_policy": (sbd.get("seccomp") or {}).get("policy_version") if isinstance(sbd.get("seccomp"), dict)
        else sbd.get("seccomp"),
        "seccomp_bpf_sha256": (sbd.get("seccomp") or {}).get("bpf_sha256") if isinstance(sbd.get("seccomp"), dict)
        else None,
        "model_id": (report.get("translation") or {}).get("model_id"),
        "condition": (report.get("translation") or {}).get("condition"),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
                                     encoding="utf-8")
    (out / "report.md").write_text(render_report(report), encoding="utf-8")
    return report


def _metrics(project: Any, build: BuildResult, program: dict[str, Any] | None, cases: list[Any] | None,
             completeness: Any, tests: Any) -> dict[str, Any]:
    c = build.counts()
    comp = completeness.counts()
    expected_files = len(project.expected_files)
    ran = build.status != "not_run"
    structural = {
        "expected_files": expected_files,
        "expected_files_present": expected_files - len(project.missing_files),
        "missing_files": len(project.missing_files),
        "headers": len(project.headers),
        "sources": len(project.sources),
    }
    compilation = {
        "status": "not_run" if not ran else ("ok" if c["compile_success"] else
                                            "no_sources" if build.status == "no_sources" else "failed"),
        "compile_success": c["compile_success"] if ran else None,
        "sources_compiled": c["sources_compiled"],
        "errors": sum(u.errors for u in build.units),
        "warnings": sum(u.warnings for u in build.units),
        "diagnostic_categories": {k: v for k, v in c["diagnostic_categories"].items()
                                  if k not in ("undefined_reference", "multiple_definition", "linker_error")},
        "headers_self_contained": c["headers_self_contained"],
    }
    link_diags = build.link.diagnostics if build.link else []
    linking = {
        "status": "not_run" if build.link is None or build.link.status == "not_run" else build.link.status,
        "mode": build.mode,
        "link_success": c["link_success"],
        "undefined_references": sum(1 for d in link_diags if d.category == "undefined_reference"),
        "multiple_definitions": sum(1 for d in link_diags if d.category == "multiple_definition"),
        "other_linker_errors": sum(1 for d in link_diags if d.category == "linker_error"),
    }
    runtime: dict[str, Any] = {"program": program["status"] if program else None,
                               "original_test_suite": {"status": tests.status, "tests": len(tests.tests),
                                                       "execution": tests.execution}}
    behaviour: dict[str, Any] = {"differential_cases": None}
    if cases is not None:
        s = summarize_cases(cases)
        sc = s["status_counts"]
        fails = [r for r in cases if r.status == "fail"]
        runtime.update(case_processes_run=s["executed_cases"], crashes=sc.get("cpp_crash", 0),
                       timeouts=sc.get("cpp_timeout", 0), output_limit=sc.get("cpp_output_limit", 0),
                       protocol_errors=sc.get("cpp_protocol_error", 0),
                       driver_build_errors=sc.get("cpp_build_error", 0))
        behaviour = dict(
            differential_cases=s["total"], comparable=s["comparable_cases"], passed=sc.get("pass", 0),
            pass_rate=s["pass_rate"], failure_rate=s["failure_rate"], failed=sc.get("fail", 0),
            exception_mismatches=sum(1 for r in fails if r.reason and "exception" in r.reason),
            value_mismatches=sum(1 for r in fails if r.reason and "exception" not in r.reason),
            unsupported=sc.get("unsupported", 0), reference_errors=sc.get("reference_error", 0),
            not_run=sc.get("not_run", 0))
    return {"structural": structural, "compilation": compilation, "linking": linking, "runtime": runtime,
            "behavioural_equivalence": behaviour, "completeness": comp,
            "note": "Six separate metric groups; no combined score. Compilation alone says nothing about behaviour."}


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, dict):
        return ", ".join(f"{k}: {x}" for k, x in v.items()) or "-"
    return str(v)


def render_report(report: dict[str, Any]) -> str:
    m = report.get("metrics", {})
    env = report.get("environment", {})
    tc = env.get("toolchain") or {}
    sb = env.get("sandbox") or {}
    lines = [f"# Evaluation: {report['inputs']['cpp']['root_name']} vs {report['inputs']['python']['root_name']}"
             + (f" ({report['label']})" if report.get("label") else ""), "",
             f"Status: **{report['status']}**. Evaluator `{report['evaluator_version']}`; sandbox "
             f"`{sb.get('backend', 'none')}`; compiler `{tc.get('version_text', '-')}`.", ""]
    if report["status"] == "sandbox_unavailable":
        lines += [f"Nothing was compiled or executed: {sb.get('reason')}", ""]
    for group in ("structural", "compilation", "linking", "runtime", "behavioural_equivalence", "completeness"):
        lines += [f"## {group.replace('_', ' ').capitalize()}", "", "| metric | value |", "|---|---|"]
        for k, v in (m.get(group) or {}).items():
            lines.append(f"| {k} | {_fmt(v)} |")
        lines.append("")
    b = report.get("build", {})
    if b.get("units"):
        lines += ["## Translation units", "", "| source | status | errors | warnings | first error |",
                  "|---|---|---:|---:|---|"]
        for u in b["units"]:
            first = next((d for d in u["diagnostics"] if d["severity"] == "error"), None)
            where = f"{first['file']}:{first['line']}: " if first and first.get("file") else ""
            msg = (where + first["message"])[:140].replace("|", "\\|") if first else ""
            lines.append(f"| `{u['name']}` | {u['status']} | {u['errors']} | {u['warnings']} | {msg} |")
        lines.append("")
    if b.get("header_checks"):
        lines += ["Header self-containment: " + ", ".join(f"`{h['name']}` {h['status']}" for h in b["header_checks"]),
                  ""]
    cases = report.get("runtime", {}).get("cases") or []
    if cases:
        lines += ["## Differential cases", "", "| case | status | reason |", "|---|---|---|"]
        for c in cases:
            lines.append(f"| `{c['id']}` | {c['status']} | {(c.get('reason') or '')[:160].replace('|', chr(92) + '|')} |")
        lines.append("")
    comp = report.get("completeness", {})
    not_impl = [x for x in comp.get("symbols", []) if not x.get("implemented")]
    if not_impl:
        lines += ["## Symbols not implemented", "", "| python | kind | state | reason |", "|---|---|---|---|"]
        lines += [f"| `{x['python']}` | {x['kind']} | {x['status']} | {(x.get('reason') or '').replace('|', '/')} |"
                  for x in not_impl]
        lines.append("")
    tr = report.get("translation")
    if tr:
        lines += ["## Translation provenance", "",
                  f"Condition `{tr.get('condition')}` ({tr.get('condition_label')}); model `{tr.get('model_id')}` "
                  f"requested revision `{tr.get('model_requested_revision')}`, resolved "
                  f"`{tr.get('model_resolved_revision')}`; tokenizer `{tr.get('tokenizer')}`; prompt "
                  f"`{tr.get('prompt_version')}`; generation `{json.dumps(tr.get('generation'), sort_keys=True)}`.", ""]
    lines += ["## Notes", "",
              "- Metric groups are separate; no combined score. Compiling says nothing about behaviour.",
              "- Differential expected values come from running the original Python code, never from hand-written "
              "expectations. Unsupported cases are excluded from rates, never counted as passed.",
              f"- Original test suite: {report['tests']['status']} ({report['tests']['execution']}: "
              f"{report['tests']['execution_reason']}).", ""]
    return "\n".join(lines)
