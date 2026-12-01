"""``projecttrans`` command-line interface.

Commands:
    projecttrans scan <repo> [--format text|json] [--output FILE] [--config FILE]
                             [--exclude PATTERN ...] [--list-skipped]          (Stage 1)
    projecttrans extract <repo> [--format text|json] [--output FILE] [--config FILE]
                                [--exclude PATTERN ...]                        (Stage 2)
    projecttrans show-config [--config FILE]
    projecttrans version

Exit codes: 0 success, 1 completed but truncated (limits hit),
2 usage/configuration/root error. Syntax errors in analyzed files are
findings, not CLI failures.

The CLI is a thin layer: it parses arguments, calls package functions and
formats output. It never loads a model.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Sequence, TextIO

from .. import __version__
from ..analyzer import RepositoryAST, ScanError, ScanResult, extract_repository, scan_repository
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


def _emit(text: str, output: Path | None, stdout: TextIO) -> None:
    if output is None:
        stdout.write(text)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")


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
        cfg = _load(args.config, getattr(args, "exclude", ()))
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

    parser.error(f"unknown command {args.command!r}")
    return EXIT_USAGE  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
