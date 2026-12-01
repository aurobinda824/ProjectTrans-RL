"""Data model for repository scan results (analyzer schema, Stage 1).

All paths are repository-relative POSIX strings. Collections are sorted so
that serialization is byte-for-byte deterministic for a fixed repository and
configuration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..diagnostics import Diagnostic

SCAN_SCHEMA_VERSION = "1"


class FileKind(str, Enum):
    PYTHON_SOURCE = "python_source"
    PYTHON_STUB = "python_stub"
    CONFIG = "config"
    NATIVE_EXTENSION = "native_extension"
    NOTEBOOK = "notebook"
    OTHER = "other"


class PackageKind(str, Enum):
    REGULAR = "regular"
    """Directory with an ``__init__.py`` (or ``__init__.pyi``)."""
    NAMESPACE_CANDIDATE = "namespace_candidate"
    """Directory with Python content but no ``__init__``; importable as a
    PEP 420 namespace package only if its parent is on ``sys.path``."""


class SkipReason(str, Enum):
    IGNORED_DIR = "ignored_dir"
    IGNORED_PATTERN = "ignored_pattern"
    VIRTUALENV = "virtualenv"
    SECRET_CANDIDATE = "secret_candidate"
    SYMLINK_ESCAPE = "symlink_escape"
    SYMLINK_INTERNAL = "symlink_internal"
    BROKEN_SYMLINK = "broken_symlink"
    TOO_LARGE = "too_large"
    UNREADABLE = "unreadable"
    SPECIAL_FILE = "special_file"
    DEPTH_LIMIT = "depth_limit"


@dataclass(frozen=True)
class ModuleCandidate:
    """A possible import name for a Python file, relative to one source root.

    A file may have several candidates (e.g. ``src.pkg.mod`` and ``pkg.mod``)
    or none (path components are not identifiers). Resolution between
    candidates is deferred to import analysis (Stage 3).
    """

    source_root: str
    module_name: str

    def to_dict(self) -> dict[str, Any]:
        return {"source_root": self.source_root, "module_name": self.module_name}


@dataclass(frozen=True)
class FileRecord:
    """A file included in the scan.

    ``file_id`` is ``"file:" + path``: stable for a given relative path and
    independent of content; ``sha256`` tracks content.
    """

    file_id: str
    path: str
    kind: FileKind
    size_bytes: int
    sha256: str
    is_test: bool = False
    is_config: bool = False
    # Python-only fields (None for other kinds).
    encoding: str | None = None
    decodable: bool | None = None
    line_count: int | None = None
    module_candidates: tuple[ModuleCandidate, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_id": self.file_id,
            "path": self.path,
            "kind": self.kind.value,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "is_test": self.is_test,
            "is_config": self.is_config,
            "encoding": self.encoding,
            "decodable": self.decodable,
            "line_count": self.line_count,
            "module_candidates": [c.to_dict() for c in self.module_candidates],
        }


@dataclass(frozen=True)
class PackageRecord:
    package_id: str
    path: str
    kind: PackageKind
    name_candidates: tuple[ModuleCandidate, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "package_id": self.package_id,
            "path": self.path,
            "kind": self.kind.value,
            "name_candidates": [c.to_dict() for c in self.name_candidates],
        }


@dataclass(frozen=True, order=True)
class SkippedEntry:
    path: str
    reason: SkipReason
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "reason": self.reason.value, "detail": self.detail}


@dataclass(frozen=True)
class ScanResult:
    """Complete, deterministic result of scanning one repository.

    The absolute root path is deliberately excluded from serialization so the
    output does not depend on where the repository is checked out.
    """

    root_name: str
    config_fingerprint: str
    files: tuple[FileRecord, ...]
    packages: tuple[PackageRecord, ...]
    source_roots: tuple[str, ...]
    skipped: tuple[SkippedEntry, ...]
    diagnostics: tuple[Diagnostic, ...]
    truncated: bool = False
    schema_version: str = SCAN_SCHEMA_VERSION
    _by_path: dict[str, FileRecord] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._by_path.update({f.path: f for f in self.files})

    def get(self, path: str) -> FileRecord | None:
        return self._by_path.get(path)

    @property
    def python_files(self) -> tuple[FileRecord, ...]:
        return tuple(
            f for f in self.files if f.kind in (FileKind.PYTHON_SOURCE, FileKind.PYTHON_STUB)
        )

    def stats(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for f in self.files:
            by_kind[f.kind.value] = by_kind.get(f.kind.value, 0) + 1
        skipped_by_reason: dict[str, int] = {}
        for s in self.skipped:
            skipped_by_reason[s.reason.value] = skipped_by_reason.get(s.reason.value, 0) + 1
        return {
            "files": len(self.files),
            "files_by_kind": dict(sorted(by_kind.items())),
            "python_files": len(self.python_files),
            "test_files": sum(1 for f in self.files if f.is_test),
            "config_files": sum(1 for f in self.files if f.is_config),
            "packages": len(self.packages),
            "skipped": len(self.skipped),
            "skipped_by_reason": dict(sorted(skipped_by_reason.items())),
            "diagnostics": len(self.diagnostics),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": "projecttrans_rl.repository_scan",
            "root_name": self.root_name,
            "config_fingerprint": self.config_fingerprint,
            "truncated": self.truncated,
            "source_roots": list(self.source_roots),
            "stats": self.stats(),
            "files": [f.to_dict() for f in self.files],
            "packages": [p.to_dict() for p in self.packages],
            "skipped": [s.to_dict() for s in self.skipped],
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False) + "\n"
