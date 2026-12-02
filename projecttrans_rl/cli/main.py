"""``projecttrans`` command-line interface.

Commands:
    projecttrans scan <repo> [--format text|json] [--output FILE] [--config FILE]
                             [--exclude PATTERN ...] [--list-skipped]          (Stage 1)
    projecttrans extract <repo> [--format text|json] [--output FILE] [--config FILE]
                                [--exclude PATTERN ...]                        (Stage 2)
    projecttrans resolve <repo> [--format text|json] [--section NAME] [--output FILE]
                                [--config FILE] [--exclude PATTERN ...]        (Stage 3)
    projecttrans manifest <repo> --output DIR [--overwrite] [--config FILE]   (Stage 5)
    projecttrans inspect <manifest-dir> [--module M] [--symbol ID] [--depth N]
    projecttrans context <manifest-dir> --repo <repo> --module M [--max-tokens N]
                         [--tokenizer approximate|qwen] [--format text|json] [--config FILE] [--output FILE]
    projecttrans partition <manifest-dir> --repo <repo> --module M [--max-tokens N]
                         [--tokenizer approximate|qwen] [--format text|json] [--config FILE]   (Stage 6)
    projecttrans translate <manifest-dir> --repo <repo> --out DIR [--condition C ...]
                         [--provider dry-run|qwen] [--module M ...] [--max-tokens N]
                         [--config FILE] [--label TEXT]                       (Stage 7)
    projecttrans evaluate <python-repo> <cpp-project> --out DIR [--cases FILE]
                         [--sandbox auto|docker|podman|bubblewrap|disabled] [--format text|json]
                         [--config FILE] [--label TEXT]                       (Stage 8)
    projecttrans evaluate-run <stage7-baseline-dir> <python-repo> --out DIR [--cases FILE]
                         [--sandbox ...] [--config FILE] [--label TEXT]       (Stage 8)
    projecttrans show-config [--config FILE]
    projecttrans version

Exit codes: 0 success, 1 completed but truncated (limits hit),
2 usage/configuration/root error, 3 evaluation refused (no verified
sandbox or no supported compiler; nothing was built or run). Syntax errors in analyzed files are
findings, not CLI failures.

The CLI is a thin layer: it parses arguments, calls package functions and
formats output. Only ``translate --provider qwen`` loads a model (CUDA GPU);
every other command, including the default ``translate`` dry run, does not.
``evaluate`` never loads a model; it builds and runs code only inside a
verified sandbox.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Sequence, TextIO

from .. import __version__
from ..analyzer import (
    ProjectResolution,
    RepositoryAST,
    ScanError,
    ScanResult,
    extract_repository,
    resolve_project,
    scan_repository,
)
from ..analyzer.ast_models import to_jsonable
from ..config import ConfigError, ProjectConfig, load_config

EXIT_OK = 0
EXIT_TRUNCATED = 1
EXIT_USAGE = 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="projecttrans",
        description="ProjectTrans-RL: project-aware Python-to-C++17 migration research tools.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    scan = sub.add_parser(
        "scan",
        help="List repository files, packages and diagnostics (static; never executes code).",
        description="Statically scan a Python repository and report files, packages, "
        "skipped entries and diagnostics.",
    )
    scan.add_argument("repo", type=Path, help="Repository root directory.")
    scan.add_argument("--config", type=Path, default=None, help="TOML config file (default: built-in defaults).")
    scan.add_argument("--format", choices=("text", "json"), default="text", help="Output format (default: text).")
    scan.add_argument("--output", "-o", type=Path, default=None, help="Write output to FILE instead of stdout.")
    scan.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Extra ignore pattern (repeatable), gitignore-like.",
    )
    scan.add_argument("--list-skipped", action="store_true", help="In text mode, list every skipped entry.")

    ext = sub.add_parser(
        "extract",
        help="Scan, then statically extract AST facts from every Python file (never executes code).",
        description="Extract functions, classes, parameters, decorators, imports, assignments, "
        "instance attributes, calls, returns and raises. Nothing is resolved.",
    )
    ext.add_argument("repo", type=Path, help="Repository root directory.")
    ext.add_argument("--config", type=Path, default=None, help="TOML config file.")
    ext.add_argument("--format", choices=("text", "json"), default="text", help="Output format (default: text).")
    ext.add_argument("--output", "-o", type=Path, default=None, help="Write output to FILE instead of stdout.")
    ext.add_argument("--exclude", action="append", default=[], metavar="PATTERN", help="Extra ignore pattern (repeatable).")

    res = sub.add_parser(
        "resolve",
        help="Static symbol tables, import/name resolution and module/symbol/call graphs.",
        description="Resolve imports, names and calls statically and build dependency graphs. "
        "Relationships are static evidence, not runtime truth; ambiguity is reported, not guessed.",
    )
    res.add_argument("repo", type=Path, help="Repository root directory.")
    res.add_argument("--config", type=Path, default=None, help="TOML config file.")
    res.add_argument("--format", choices=("text", "json"), default="text", help="Output format (default: text).")
    res.add_argument(
        "--section",
        choices=("all", "module-graph", "symbol-graph", "call-graph"),
        default="all",
        help="JSON only: emit just one graph (default: everything).",
    )
    res.add_argument("--output", "-o", type=Path, default=None, help="Write output to FILE instead of stdout.")
    res.add_argument("--exclude", action="append", default=[], metavar="PATTERN", help="Extra ignore pattern (repeatable).")

    man = sub.add_parser("manifest", help="Analyze a repository and write the versioned, sharded project manifest.")
    man.add_argument("repo", type=Path, help="Repository root directory.")
    man.add_argument("--output", "-o", type=Path, required=True, help="Manifest directory to create.")
    man.add_argument("--overwrite", action="store_true", help="Replace an existing manifest in --output.")
    man.add_argument("--config", type=Path, default=None, help="TOML config file.")
    man.add_argument("--exclude", action="append", default=[], metavar="PATTERN", help="Extra ignore pattern (repeatable).")

    ins = sub.add_parser("inspect", help="Query a written manifest without loading the whole repository.")
    ins.add_argument("manifest", type=Path, help="Manifest directory.")
    ins.add_argument("--module", help="Module path or node ID: show interface, dependencies and dependants.")
    ins.add_argument("--symbol", help="Symbol ID: show signature, callers, callees and referencing modules.")
    ins.add_argument("--depth", type=int, default=1, help="Neighbourhood depth (default 1).")

    ctx = sub.add_parser("context", help="Build a token-budgeted, provenance-tracked context for one module.")
    ctx.add_argument("manifest", type=Path, help="Manifest directory.")
    ctx.add_argument("--repo", type=Path, required=True, help="Repository root the manifest was built from.")
    ctx.add_argument("--module", required=True, help="Target module path or node ID.")
    ctx.add_argument("--max-tokens", type=int, default=None, help="Override context.max_tokens.")
    ctx.add_argument("--tokenizer", choices=("approximate", "qwen"), default=None,
                     help="Override context.tokenizer (qwen = exact Qwen3 tokenizer; needs .[tokenizer]).")
    ctx.add_argument("--format", choices=("text", "json"), default="text", help="Output format (default: text).")
    ctx.add_argument("--config", type=Path, default=None, help="TOML config file.")
    ctx.add_argument("--output", "-o", type=Path, default=None, help="Write output to FILE instead of stdout.")

    par = sub.add_parser("partition", help="Semantic partition analysis for a module that may exceed the budget.")
    par.add_argument("manifest", type=Path, help="Manifest directory.")
    par.add_argument("--repo", type=Path, required=True, help="Repository root the manifest was built from.")
    par.add_argument("--module", required=True, help="Target module path or node ID.")
    par.add_argument("--max-tokens", type=int, default=None, help="Override context.max_tokens.")
    par.add_argument("--tokenizer", choices=("approximate", "qwen"), default=None, help="Override context.tokenizer.")
    par.add_argument("--format", choices=("text", "json"), default="text", help="Output format (default: text).")
    par.add_argument("--config", type=Path, default=None, help="TOML config file.")

    tr = sub.add_parser("translate", help="Baseline translation of a project for one or more context conditions.")
    tr.add_argument("manifest", type=Path, help="Manifest directory (from `projecttrans manifest`).")
    tr.add_argument("--repo", type=Path, required=True, help="Repository root the manifest was built from.")
    tr.add_argument("--out", type=Path, required=True, help="New/empty output directory (one subdirectory per condition).")
    tr.add_argument("--condition", action="append", choices=("source_only", "manifest", "project_context", "A", "B", "C"),
                    default=None, help="Context condition (repeatable; default: all three, A B C).")
    tr.add_argument("--provider", choices=("dry-run", "qwen"), default="dry-run",
                    help="dry-run: build and count prompts with the exact Qwen3 chat template (tokenizer only); "
                         "qwen: generate with Qwen3-8B 4-bit on a CUDA GPU (Kaggle).")
    tr.add_argument("--module", action="append", default=None, help="Translate only this module (repeatable).")
    tr.add_argument("--max-tokens", type=int, default=None, help="Override context.max_tokens (<= experimental max).")
    tr.add_argument("--config", type=Path, default=None, help="TOML config file.")
    tr.add_argument("--label", default="", help="Free-text run label stored in metadata.")

    sandbox_choices = ("auto", "docker", "podman", "bubblewrap", "disabled")
    ev = sub.add_parser("evaluate", help="Sandboxed build, run and differential evaluation of a translated project.")
    ev.add_argument("python_repo", type=Path, help="Original Python repository (behavioural reference).")
    ev.add_argument("cpp_project", type=Path, help="Translated C++ project directory (e.g. a Stage 7 workspace).")
    ev.add_argument("--out", type=Path, required=True, help="New/empty output directory.")
    ev.add_argument("--cases", type=Path, default=None, help="Differential case file (JSON, kept outside prompts).")
    ev.add_argument("--sandbox", choices=sandbox_choices, default=None, help="Override evaluator.sandbox.")
    ev.add_argument("--format", choices=("text", "json"), default="text", help="Summary format on stdout.")
    ev.add_argument("--config", type=Path, default=None, help="TOML config file.")
    ev.add_argument("--label", default="", help="Free-text label stored in the report.")

    er = sub.add_parser("evaluate-run", help="Evaluate every condition of a saved Stage 7 baseline run.")
    er.add_argument("run_dir", type=Path, help="Stage 7 comparison directory (contains <condition>/workspace).")
    er.add_argument("python_repo", type=Path, help="Original Python repository.")
    er.add_argument("--out", type=Path, required=True, help="New/empty output directory.")
    er.add_argument("--cases", type=Path, default=None, help="Differential case file.")
    er.add_argument("--sandbox", choices=sandbox_choices, default=None, help="Override evaluator.sandbox.")
    er.add_argument("--config", type=Path, default=None, help="TOML config file.")
    er.add_argument("--label", default="", help="Free-text label stored in the reports.")

    show = sub.add_parser("show-config", help="Print the effective configuration as JSON.")
    show.add_argument("--config", type=Path, default=None, help="TOML config file.")

    sub.add_parser("version", help="Print the package version.")
    return parser


def _load(config_path: Path | None, extra_excludes: Sequence[str] = ()) -> ProjectConfig:
    cfg = load_config(config_path)
    if extra_excludes:
        scanner = dataclasses.replace(
            cfg.scanner,
            extra_ignore_patterns=cfg.scanner.extra_ignore_patterns + tuple(extra_excludes),
        )
        cfg = dataclasses.replace(cfg, scanner=scanner)
    return cfg


def format_scan_text(result: ScanResult, list_skipped: bool = False) -> str:
    """Human-readable scan summary."""
    st = result.stats()
    lines = [
        f"Repository: {result.root_name}",
        f"Scan schema: {result.schema_version}   config: {result.config_fingerprint[:12]}"
        + ("   TRUNCATED" if result.truncated else ""),
        f"Source roots: {', '.join(result.source_roots)}",
        f"Files: {st['files']} ({', '.join(f'{k}={v}' for k, v in st['files_by_kind'].items()) or 'none'})",
        f"Python files: {st['python_files']}  tests: {st['test_files']}  config: {st['config_files']}",
        "",
        "FILES",
    ]
    for f in result.files:
        flags = []
        if f.is_test:
            flags.append("test")
        if f.is_config:
            flags.append("config")
        if f.decodable is False:
            flags.append("UNDECODABLE")
        mods = ",".join(c.module_name for c in f.module_candidates)
        extra = f"  [{' '.join(flags)}]" if flags else ""
        mod_txt = f"  -> {mods}" if mods else ""
        lines.append(f"  {f.kind.value:<16} {f.path}{mod_txt}{extra}")
    if not result.files:
        lines.append("  (none)")

    lines += ["", "PACKAGES"]
    for p in result.packages:
        names = ",".join(c.module_name for c in p.name_candidates) or "-"
        lines.append(f"  {p.kind.value:<20} {p.path}  ({names})")
    if not result.packages:
        lines.append("  (none)")

    lines += ["", f"SKIPPED: {st['skipped']} ({', '.join(f'{k}={v}' for k, v in st['skipped_by_reason'].items()) or 'none'})"]
    if list_skipped:
        for s in result.skipped:
            detail = f"  ({s.detail})" if s.detail else ""
            lines.append(f"  {s.reason.value:<18} {s.path}{detail}")

    lines += ["", f"DIAGNOSTICS: {st['diagnostics']}"]
    for d in result.diagnostics:
        lines.append(f"  {d.severity.value.upper():<7} {d.code:<22} {d.path}: {d.message}")
    return "\n".join(lines) + "\n"


def format_extract_text(result: RepositoryAST) -> str:
    """Human-readable AST extraction summary."""
    st = result.stats()
    lines = [
        f"Repository: {result.scan.root_name}",
        f"AST schema: {result.schema_version}   parser: Python {result.parser_python_version}"
        + ("   TRUNCATED" if result.truncated else ""),
        f"Modules: {st['modules']} ({', '.join(f'{k}={v}' for k, v in st['modules_by_status'].items()) or 'none'})",
        "Totals: " + ", ".join(f"{k}={v}" for k, v in st["totals"].items()),
        "",
        "MODULES  (status  fn/cls/imp/call  path)",
    ]
    for m in result.modules:
        c = m.counts()
        lines.append(
            f"  {m.status.value:<14} {c['functions']:>3}/{c['classes']:>3}/{c['imports']:>3}/{c['calls']:>4}  {m.path}"
        )
        for cls in m.classes:
            attrs = ",".join(cls.instance_attribute_names)
            bases = f"({', '.join(cls.bases)})" if cls.bases else ""
            lines.append(f"      class {cls.qualname}{bases}" + (f"  attrs: {attrs}" if attrs else ""))
        for fn in m.functions:
            if fn.kind.value == "function":
                prefix = "async def" if fn.is_async else "def"
                params = ", ".join(p.name for p in fn.parameters)
                lines.append(f"      {prefix} {fn.qualname}({params})")
    if not result.modules:
        lines.append("  (none)")
    lines += ["", f"DIAGNOSTICS: {len(result.diagnostics)}"]
    for d in result.diagnostics:
        lines.append(f"  {d.severity.value.upper():<7} {d.code:<22} {d.path}: {d.message}")
    notes = sum(len(m.constructs) for m in result.modules)
    lines.append(f"CONSTRUCT NOTES: {notes} (see --format json)")
    return "\n".join(lines) + "\n"


def format_resolve_text(result: ProjectResolution) -> str:
    """Human-readable resolution summary."""
    st = result.stats()

    def fmt(d: dict) -> str:
        return ", ".join(f"{k}={v}" for k, v in d.items()) or "none"

    lines = [
        f"Repository: {result.root_name}",
        f"Resolution schema: {result.schema_version}   analyzer {result.analyzer_version}   parser: Python {result.parser_python_version}"
        + ("   TRUNCATED" if result.truncated else ""),
        "Evidence: static analysis, not runtime truth",
        f"Modules: {st['modules']}",
        f"Imports:    {fmt(st['imports'])}",
        f"References: {fmt(st['references'])}",
        f"Calls:      {fmt(st['calls'])}",
        f"Graph edges: module={st['module_graph_edges']} symbol={st['symbol_graph_edges']} call={st['call_graph_edges']}",
        "",
        "TRANSLATION DEPENDENCY ORDER (dependencies first; [..] = import cycle; not runtime import order)",
    ]
    for group in result.module_graph.dependency_order:
        lines.append("  " + (f"[{', '.join(group)}]" if len(group) > 1 else group[0]))
    lines += ["", f"IMPORT CYCLES: {len(result.module_graph.strongly_connected_components)}"]
    for comp in result.module_graph.strongly_connected_components:
        lines.append("  " + " <-> ".join(comp))
    lines += ["", "IMPORTS NOT RESOLVED INSIDE THE REPOSITORY (unresolved/ambiguous/dynamic)"]
    n = 0
    for m in result.modules:
        for i in m.imports:
            if i.resolution.status.value in ("unresolved", "ambiguous", "dynamic"):
                n += 1
                name = f" import {i.name}" if i.name else ""
                lines.append(f"  {m.path}:{i.span.line}  from {i.module}{name}: {i.resolution.status.value} - {i.resolution.reason}")
    if not n:
        lines.append("  (none)")
    lines += ["", f"DIAGNOSTICS: {len(result.diagnostics)}"]
    for d in result.diagnostics:
        lines.append(f"  {d.severity.value.upper():<7} {d.code:<26} {d.path}: {d.message}")
    return "\n".join(lines) + "\n"


def _inspect_text(store, module: str | None, symbol: str | None, depth: int) -> str:
    lines = [f"Manifest: {store.root_name} (schema {store.schema_version}.{store.schema_revision}); "
             f"{len(store.modules)} modules"]
    if module is None and symbol is None:
        lines.append("Translation order (dependencies first):")
        for i, g in enumerate(store.translation_order(), 1):
            lines.append(f"  {i}. " + ", ".join(g))
    if module is not None:
        s = store.summary(module)
        shard = store.module(module)
        lines += ["", f"Module {s.node_id}  names: {', '.join(s.module_names) or '-'}  ast: {s.ast_status}",
                  "Interface:"]
        for sym in shard.interface.symbols:
            indent = "    " if sym.parent_id else "  "
            lines.append(f"{indent}{sym.signature}   [{sym.kind}, {sym.visibility}, L{sym.span.line}]")
        for title, sub in (("Dependencies", store.dependencies(module, depth)), ("Dependants", store.dependents(module, depth))):
            lines.append(f"{title} (depth {depth}):")
            lines += [f"  {n}  (distance {sub.depth_of[n]})" for n in sub.nodes[1:]] or ["  (none)"]
    if symbol is not None:
        sym = store.symbol(symbol)
        if sym is None:
            raise KeyError(f"unknown symbol {symbol!r}")
        lines += ["", f"Symbol {sym.symbol_id}", f"  {sym.signature}   ({sym.path}:{sym.span.line}-{sym.span.end_line})"]
        for title, direction in (("Callees", "out"), ("Callers", "in")):
            sub = store.call_neighbourhood(symbol, depth, direction=direction)
            lines.append(f"{title} (depth {depth}):")
            lines += [f"  {e.source} -> {e.target}  [{e.kind}, {e.status.value}]" for e in sub.edges] or ["  (none)"]
        lines.append("Referenced from modules: " + (", ".join(store.referencing_modules(symbol)) or "(none)"))
    return "\n".join(lines) + "\n"


def _context_cfg(cfg: ProjectConfig, args: argparse.Namespace):
    ccfg = cfg.context
    if getattr(args, "max_tokens", None) is not None:
        ccfg = dataclasses.replace(ccfg, max_tokens=args.max_tokens)
    if getattr(args, "tokenizer", None) is not None:
        ccfg = dataclasses.replace(ccfg, tokenizer=args.tokenizer)
    return ccfg


_CONDITION_ALIASES = {"A": "source_only", "B": "manifest", "C": "project_context"}


def _translate(cfg: ProjectConfig, args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    from ..analyzer.manifest import ManifestError
    from ..analyzer.store import AnalysisStore
    from ..context import ContextError
    from ..environment.workspace import LayoutError, WorkspaceError
    from ..experiments.translation_baseline import DEFAULT_CONDITIONS, run_baseline_comparison
    from ..translator.provider import PromptCountingProvider, ProviderError
    from ..translator.tokenizer import TokenizerUnavailableError, load_hf_token_counter

    try:
        if args.max_tokens is not None:
            cfg = dataclasses.replace(cfg, context=dataclasses.replace(cfg.context, max_tokens=args.max_tokens))
        # translate always counts with the exact pinned Qwen3 tokenizer (both providers load it), so the
        # recorded configuration must say so.
        cfg = dataclasses.replace(cfg, context=dataclasses.replace(cfg.context, tokenizer="qwen"))
    except ConfigError as exc:
        err.write(f"projecttrans: config error: {exc}\n")
        return EXIT_USAGE
    conditions = [_CONDITION_ALIASES.get(c, c) for c in args.condition] if args.condition else list(DEFAULT_CONDITIONS)
    conditions = list(dict.fromkeys(conditions))
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        err.write(f"projecttrans: output directory {args.out} is not empty\n")
        return EXIT_USAGE
    try:
        store = AnalysisStore.open(args.manifest)
        if args.provider == "qwen":
            from ..translator.hf_qwen import QwenHFProvider

            provider = QwenHFProvider.from_config(cfg.model)
            counter = provider.counter
        else:
            counter = load_hf_token_counter(cfg.model.model_id, cfg.model.tokenizer_revision or cfg.model.revision)
            provider = PromptCountingProvider(counter)
        comparison = run_baseline_comparison(
            store, args.repo, args.out, provider, cfg, conditions=conditions, counter=counter,
            modules=args.module, dry_run=args.provider == "dry-run", run_label=args.label,
            progress=lambda msg: err.write(msg + "\n"))
    except (ManifestError, ContextError, TokenizerUnavailableError, ProviderError, WorkspaceError, LayoutError,
            KeyError, ValueError) as exc:
        err.write(f"projecttrans: {exc}\n")
        return EXIT_USAGE
    for cond, data in comparison["conditions"].items():
        s = data["summary"]
        out.write(f"{data['label']} {cond}: {s['status_counts']} valid_output_rate={s['valid_output_rate']} "
                  f"mean_prompt_tokens={s['mean_prompt_tokens']} max_prompt_tokens={s['max_prompt_tokens']}\n")
    out.write(f"Wrote {args.out / 'report.md'} and {args.out / 'comparison.json'}\n")
    return EXIT_OK


def _partition_text(plan) -> str:
    lines = [
        f"Module: {plan.target_path}   status: {plan.status}",
        f"Source tokens: {plan.source_tokens}   budget: {plan.budget}   module interface: "
        f"{plan.module_interface_tokens}   partition source budget: {plan.partition_source_budget}   ({plan.token_counter})",
        f"Units: {len(plan.units)}   definition-time cycles: {len(plan.groups)}   coverage_ok: {plan.coverage_ok}",
    ]
    for r in plan.reasons:
        lines.append(f"Reason: {r}")
    for p in plan.partitions:
        lines.append(
            f"  {p.partition_id}: {p.tokens} tokens, units {p.unit_ids[0]}..{p.unit_ids[-1]} ({len(p.unit_ids)}), "
            f"lines {', '.join(f'{a}-{b}' for a, b in p.line_ranges)}; depends on {', '.join(p.depends_on_partitions) or '-'}; "
            f"resolved={p.dependencies_resolved} independent={p.independently_translatable}"
            + (" OVERSIZED" if p.oversized else ""))
    return "\n".join(lines) + "\n"


def _emit(text: str, output: Path | None, stdout: TextIO) -> None:
    if output is None:
        stdout.write(text)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")


EXIT_REFUSED = 3


def _evaluate(cfg: ProjectConfig, args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    from ..analyzer.manifest import ManifestError
    from ..analyzer.scanner import ScanError as _ScanError
    from ..evaluator.evaluate import evaluate_translation
    from ..experiments.translation_evaluation import evaluate_translation_conditions

    if args.sandbox is not None:
        try:
            cfg = dataclasses.replace(cfg, evaluator=dataclasses.replace(cfg.evaluator, sandbox=args.sandbox))
        except ConfigError as exc:
            err.write(f"projecttrans: config error: {exc}\n")
            return EXIT_USAGE
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        err.write(f"projecttrans: output directory {args.out} is not empty\n")
        return EXIT_USAGE
    try:
        if args.command == "evaluate":
            report = evaluate_translation(args.python_repo, args.cpp_project, args.out, cfg, cases_path=args.cases,
                                          label=args.label)
            if args.format == "json":
                out.write(json.dumps({"status": report["status"], "metrics": report["metrics"],
                                      "report": str(args.out / "report.json")}, indent=2, sort_keys=True) + "\n")
            else:
                out.write((args.out / "report.md").read_text(encoding="utf-8"))
            statuses = [report["status"]]
        else:
            comp = evaluate_translation_conditions(args.run_dir, args.python_repo, args.out, cfg,
                                                   cases_path=args.cases, label=args.label,
                                                   progress=lambda m: err.write(m + "\n"))
            out.write((args.out / "report.md").read_text(encoding="utf-8"))
            statuses = [c["status"] for c in comp["conditions"].values()]
            if not statuses:
                err.write(f"projecttrans: no <condition>/workspace directories under {args.run_dir}\n")
                return EXIT_USAGE
    except (ValueError, FileExistsError, OSError, ManifestError, _ScanError) as exc:
        err.write(f"projecttrans: {exc}\n")
        return EXIT_USAGE
    if any(s in ("sandbox_unavailable", "toolchain_unavailable") for s in statuses):
        err.write("projecttrans: evaluation refused: " + ", ".join(statuses) + " (nothing was built or run; see "
                  "docs/SECURITY_AND_REPRODUCIBILITY.md)\n")
        return EXIT_REFUSED
    return EXIT_OK


def main(argv: Sequence[str] | None = None, stdout: TextIO | None = None, stderr: TextIO | None = None) -> int:
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help(out)
        return EXIT_OK
    if args.command == "version":
        out.write(f"{__version__}\n")
        return EXIT_OK

    try:
        cfg = _load(getattr(args, "config", None), getattr(args, "exclude", ()))
    except ConfigError as exc:
        err.write(f"projecttrans: config error: {exc}\n")
        return EXIT_USAGE

    if args.command == "show-config":
        out.write(json.dumps(cfg.to_dict(), indent=2, sort_keys=True) + "\n")
        return EXIT_OK

    if args.command == "scan":
        try:
            result = scan_repository(args.repo, cfg.scanner)
        except ScanError as exc:
            err.write(f"projecttrans: {exc}\n")
            return EXIT_USAGE
        text = result.to_json() if args.format == "json" else format_scan_text(result, args.list_skipped)
        _emit(text, args.output, out)
        if result.truncated:
            err.write("projecttrans: warning: scan truncated by configured limits (see diagnostics)\n")
            return EXIT_TRUNCATED
        return EXIT_OK

    if args.command == "extract":
        try:
            ast_result = extract_repository(args.repo, scanner_config=cfg.scanner, ast_config=cfg.ast)
        except ScanError as exc:
            err.write(f"projecttrans: {exc}\n")
            return EXIT_USAGE
        text = ast_result.to_json() if args.format == "json" else format_extract_text(ast_result)
        _emit(text, args.output, out)
        if ast_result.truncated:
            err.write("projecttrans: warning: extraction truncated by configured limits (see diagnostics)\n")
            return EXIT_TRUNCATED
        return EXIT_OK

    if args.command == "resolve":
        try:
            repo_ast = extract_repository(args.repo, scanner_config=cfg.scanner, ast_config=cfg.ast)
        except ScanError as exc:
            err.write(f"projecttrans: {exc}\n")
            return EXIT_USAGE
        resolution = resolve_project(repo_ast, cfg.resolution)
        if args.format == "json":
            if args.section == "all":
                text = resolution.to_json()
            else:
                graph = {
                    "module-graph": resolution.module_graph,
                    "symbol-graph": resolution.symbol_graph,
                    "call-graph": resolution.call_graph,
                }[args.section]
                payload = {
                    "schema_version": resolution.schema_version,
                    "kind": f"projecttrans_rl.{args.section.replace('-', '_')}",
                    "evidence": "static_analysis_not_runtime_truth",
                    "root_name": resolution.root_name,
                    "analyzer_version": resolution.analyzer_version,
                    "parser_python_version": resolution.parser_python_version,
                    args.section.replace("-", "_"): to_jsonable(graph),
                }
                text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        else:
            text = format_resolve_text(resolution)
        _emit(text, args.output, out)
        if resolution.truncated:
            err.write("projecttrans: warning: analysis truncated by configured limits (see diagnostics)\n")
            return EXIT_TRUNCATED
        return EXIT_OK

    if args.command == "manifest":
        from ..analyzer.manifest import ManifestError, build_manifest, write_manifest

        try:
            repo_ast = extract_repository(args.repo, scanner_config=cfg.scanner, ast_config=cfg.ast)
        except ScanError as exc:
            err.write(f"projecttrans: {exc}\n")
            return EXIT_USAGE
        resolution = resolve_project(repo_ast, cfg.resolution)
        try:
            data = build_manifest(resolution, repo_ast, cfg.context.redaction_patterns)
            out_dir = write_manifest(data, args.output, overwrite=args.overwrite)
        except ManifestError as exc:
            err.write(f"projecttrans: {exc}\n")
            return EXIT_USAGE
        st = resolution.stats()
        out.write(f"Wrote manifest for {resolution.root_name} to {out_dir}: {st['modules']} modules, "
                  f"{st['import_cycles']} import cycles, {len(resolution.module_graph.dependency_order)} order groups\n")
        if resolution.truncated:
            err.write("projecttrans: warning: analysis truncated by configured limits (see diagnostics)\n")
            return EXIT_TRUNCATED
        return EXIT_OK

    if args.command == "inspect":
        from ..analyzer.manifest import ManifestError
        from ..analyzer.store import AnalysisStore

        try:
            store = AnalysisStore.open(args.manifest)
        except ManifestError as exc:
            err.write(f"projecttrans: {exc}\n")
            return EXIT_USAGE
        try:
            out.write(_inspect_text(store, args.module, args.symbol, args.depth))
        except KeyError as exc:
            err.write(f"projecttrans: {exc.args[0]}\n")
            return EXIT_USAGE
        return EXIT_OK

    if args.command == "context":
        from ..analyzer.manifest import ManifestError
        from ..analyzer.store import AnalysisStore
        from ..context import ContextError, build_context

        from ..context import ContextBudgetError, counter_from_config
        from ..translator.tokenizer import TokenizerUnavailableError

        ccfg = _context_cfg(cfg, args)
        try:
            counter = counter_from_config(ccfg, cfg.model)
        except TokenizerUnavailableError as exc:
            err.write(f"projecttrans: {exc}\n")
            return EXIT_USAGE
        try:
            store = AnalysisStore.open(args.manifest)
            bundle = build_context(store, args.repo, args.module, ccfg, counter=counter)
        except ContextBudgetError as exc:
            if args.format == "json" and exc.result is not None:
                _emit(exc.result.to_json(), args.output, out)
            err.write(f"projecttrans: {exc}\n")
            return EXIT_USAGE
        except (ManifestError, ContextError) as exc:
            err.write(f"projecttrans: {exc}\n")
            return EXIT_USAGE
        if args.format == "json":
            text = bundle.to_json()
        else:
            text = bundle.render() + (
                f"\n# context: {bundle.assembled_tokens}/{bundle.max_tokens} tokens ({bundle.token_counter}"
                f"{'' if bundle.token_counts_exact else ', APPROXIMATE'}); "
                f"{len(bundle.items)} items, {len(bundle.omitted)} omitted; redactions: "
                f"{sum(bundle.redactions.values())}\n"
            )
        _emit(text, args.output, out)
        return EXIT_OK

    if args.command == "partition":
        from ..analyzer.manifest import ManifestError
        from ..analyzer.store import AnalysisStore
        from ..context import ContextError, counter_from_config
        from ..context.partition import plan_partitions
        from ..translator.tokenizer import TokenizerUnavailableError

        ccfg = _context_cfg(cfg, args)
        try:
            counter = counter_from_config(ccfg, cfg.model)
            store = AnalysisStore.open(args.manifest)
            plan = plan_partitions(store, str(args.repo), args.module, budget=ccfg.max_tokens, counter=counter)
        except (TokenizerUnavailableError, ManifestError, ContextError, KeyError) as exc:
            err.write(f"projecttrans: {exc}\n")
            return EXIT_USAGE
        if args.format == "json":
            out.write(plan.to_json())
        else:
            out.write(_partition_text(plan))
        return EXIT_OK

    if args.command == "translate":
        return _translate(cfg, args, out, err)

    if args.command in ("evaluate", "evaluate-run"):
        return _evaluate(cfg, args, out, err)

    parser.error(f"unknown command {args.command!r}")
    return EXIT_USAGE  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
