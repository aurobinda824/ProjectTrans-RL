"""One-call analysis pipeline: scan -> extract -> resolve -> manifest (Stage 7).

Used by notebooks and experiment drivers so they do not re-implement the
pipeline. Purely static; never executes the analyzed project.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..config.schema import ProjectConfig
from .extraction import extract_repository
from .manifest import build_manifest, write_manifest
from .resolver import resolve_project
from .store import AnalysisStore

__all__ = ["analyze_to_manifest"]


def analyze_to_manifest(
    repo: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    config: ProjectConfig | None = None,
    *,
    overwrite: bool = False,
) -> AnalysisStore:
    """Analyze ``repo`` and write its manifest to ``out_dir``; return the
    opened :class:`AnalysisStore`. Raises ``ScanError``/``ManifestError``."""
    cfg = config or ProjectConfig()
    ast = extract_repository(repo, scanner_config=cfg.scanner, ast_config=cfg.ast)
    data = build_manifest(resolve_project(ast, cfg.resolution), ast, cfg.context.redaction_patterns)
    return AnalysisStore.open(write_manifest(data, Path(out_dir), overwrite=overwrite))
