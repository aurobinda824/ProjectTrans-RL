"""Repository-level AST extraction: scan -> safe re-read -> verify -> parse.

Each Python file found by the Stage 1 scanner is re-read with
:func:`~projecttrans_rl.analyzer.safe_io.read_file_in_repository` (no
symlink is followed at any path component), its SHA-256 is checked against
the scan record, and only then is it parsed. A failure in one file is
reported in that file's :class:`ModuleAST` and never aborts the run.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import time

from ..config.schema import AstConfig, ScannerConfig, config_fingerprint
from ..diagnostics import Diagnostic, Severity
from .ast_extractor import PARSER_PYTHON_VERSION, extract_module
from .ast_models import ExtractionStatus, ModuleAST, RepositoryAST
from .models import FileRecord, ScanResult
from .safe_io import UnsafePathError, decode_python_source, read_file_in_repository
from .scanner import scan_repository

__all__ = ["extract_file", "extract_repository"]


def _failed(rec: FileRecord, status: ExtractionStatus, code: str, severity: Severity, message: str) -> ModuleAST:
    return ModuleAST(
        path=rec.path,
        file_id=rec.file_id,
        sha256=rec.sha256,
        status=status,
        scope_id=f"module:{rec.path}",
        diagnostics=(Diagnostic(rec.path, code, severity, message),),
    )


def extract_file(root_real: str, rec: FileRecord, config: AstConfig | None = None) -> ModuleAST:
    """Safely read and extract one scanned Python file.

    ``root_real`` must be the resolved repository root that produced ``rec``.
    """
    cfg = config or AstConfig()
    if rec.decodable is False:
        return _failed(rec, ExtractionStatus.DECODE_ERROR, "decode_error", Severity.WARNING,
                       "Source could not be decoded during scanning; not parsed.")
    try:
        data = read_file_in_repository(root_real, rec.path, rec.size_bytes)
    except UnsafePathError as exc:
        return _failed(rec, ExtractionStatus.UNSAFE_PATH, "unsafe_path", Severity.ERROR,
                       f"Refused to read: {exc.strerror or exc}")
    except OSError as exc:
        return _failed(rec, ExtractionStatus.UNREADABLE, "unreadable_file", Severity.WARNING,
                       f"Cannot read file: {exc.strerror or exc}")
    if len(data) != rec.size_bytes or hashlib.sha256(data).hexdigest() != rec.sha256:
        return _failed(rec, ExtractionStatus.STALE, "file_changed_since_scan", Severity.WARNING,
                       "File content differs from the scan record; not parsed. Re-run the scan.")
    _, text, error = decode_python_source(data)
    if text is None:
        return _failed(rec, ExtractionStatus.DECODE_ERROR, "decode_error", Severity.WARNING,
                       f"Python source cannot be decoded: {error}")
    return extract_module(text, rec.path, file_id=rec.file_id, sha256=rec.sha256, config=cfg)


def extract_repository(
    root: str | os.PathLike[str],
    *,
    scanner_config: ScannerConfig | None = None,
    ast_config: AstConfig | None = None,
    scan: ScanResult | None = None,
) -> RepositoryAST:
    """Scan ``root`` (unless ``scan`` is given) and extract every Python file.

    Raises:
        ScanError: only if the repository root is invalid.
    """
    cfg = ast_config or AstConfig()
    scan_result = scan if scan is not None else scan_repository(root, scanner_config)
    root_real = os.path.realpath(root)
    deadline = time.monotonic() + cfg.max_total_seconds

    modules: list[ModuleAST] = []
    diagnostics: list[Diagnostic] = []
    truncated = False
    for rec in sorted(scan_result.python_files, key=lambda r: r.path):
        if time.monotonic() > deadline:
            if not truncated:
                diagnostics.append(Diagnostic(".", "ast_total_timeout", Severity.ERROR,
                    f"Extraction exceeded ast.max_total_seconds={cfg.max_total_seconds}; remaining files skipped."))
            truncated = True
            modules.append(_failed(rec, ExtractionStatus.SKIPPED_LIMIT, "ast_skipped_limit", Severity.WARNING,
                                   "Not extracted: repository time budget exhausted."))
            continue
        modules.append(extract_file(root_real, rec, cfg))

    for m in modules:
        diagnostics.extend(m.diagnostics)

    return RepositoryAST(
        scan=scan_result,
        modules=tuple(modules),
        diagnostics=tuple(sorted(diagnostics)),
        ast_config_fingerprint=config_fingerprint(dataclasses.asdict(cfg)),
        parser_python_version=PARSER_PYTHON_VERSION,
        truncated=truncated or scan_result.truncated,
    )
