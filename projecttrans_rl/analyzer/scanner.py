"""Deterministic, static repository scanner (Stage 1).

The scanner discovers files under a repository root without executing or
importing anything from it. Guarantees:

* **No symlink is followed.** Symlinks are recorded as skipped and classified
  as ``symlink_escape`` (target outside the root), ``symlink_internal``
  (target inside; the target is scanned on its own) or ``broken_symlink``.
  Files are opened with ``O_NOFOLLOW`` where the OS supports it.
* Virtual environments, VCS metadata, caches, ``site-packages`` and build
  output are pruned by default (by name, by pattern, and by detecting
  ``pyvenv.cfg`` / ``conda-meta`` regardless of directory name).
* Secret-like files are never read.
* Paths are POSIX, relative to the repository root, and every output
  collection is sorted.
* Problems (unreadable files, bad encodings, limits) become structured
  :class:`~projecttrans_rl.diagnostics.Diagnostic` values; only an invalid
  root raises.
"""

from __future__ import annotations

import hashlib
import keyword
import os
import stat
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath

from ..config.schema import ScannerConfig, config_fingerprint
from ..diagnostics import Diagnostic, Severity
from .ignore import PatternSet
from .safe_io import decode_python_source, read_regular_file_no_follow
from .models import (
    FileKind,
    FileRecord,
    ModuleCandidate,
    PackageKind,
    PackageRecord,
    ScanResult,
    SkippedEntry,
    SkipReason,
)

__all__ = ["ScanError", "scan_repository"]

_CONFIG_FILE_NAMES = frozenset(
    {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "Pipfile",
        "Pipfile.lock",
        "poetry.lock",
        "uv.lock",
        "pdm.lock",
        "tox.ini",
        "noxfile.py",
        "pytest.ini",
        "mypy.ini",
        ".python-version",
        "MANIFEST.in",
        "environment.yml",
        "environment.yaml",
        "Makefile",
        "CMakeLists.txt",
    }
)
_CONFIG_NAME_PREFIXES = ("requirements", "constraints")  # requirements*.txt / .in
_NATIVE_EXTENSIONS = (".so", ".pyd", ".dylib", ".dll")
_VENV_MARKERS = ("pyvenv.cfg", "conda-meta")


class ScanError(Exception):
    """Raised only when the repository root itself is unusable."""


@dataclass
class _State:
    root: Path
    root_real: str
    config: ScannerConfig
    ignore: PatternSet
    secrets: PatternSet
    deadline: float
    raw_files: list[tuple[str, FileRecord]] = field(default_factory=list)
    skipped: list[SkippedEntry] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    truncated: bool = False
    stop: bool = False

    def diag(self, path: str, code: str, severity: Severity, message: str) -> None:
        self.diagnostics.append(Diagnostic(path, code, severity, message))

    def skip(self, path: str, reason: SkipReason, detail: str = "") -> None:
        self.skipped.append(SkippedEntry(path, reason, detail))


def scan_repository(root: str | os.PathLike[str], config: ScannerConfig | None = None) -> ScanResult:
    """Scan ``root`` and return a deterministic :class:`ScanResult`.

    Raises:
        ScanError: if ``root`` does not exist or is not a directory.
    """
    cfg = config or ScannerConfig()
    root_path = Path(root)
    if not root_path.exists():
        raise ScanError(f"Repository root does not exist: {root_path}")
    if not root_path.is_dir():
        raise ScanError(f"Repository root is not a directory: {root_path}")
    root_real = os.path.realpath(root_path)

    state = _State(
        root=Path(root_real),
        root_real=root_real,
        config=cfg,
        ignore=PatternSet(cfg.all_ignore_patterns),
        secrets=PatternSet(cfg.secret_patterns),
        deadline=time.monotonic() + cfg.max_scan_seconds,
    )
    _walk(state)

    file_paths = {p for p, _ in state.raw_files}
    source_roots = _detect_source_roots(state, file_paths)
    files = tuple(
        sorted(
            (_attach_module_candidates(rec, source_roots, cfg) for _, rec in state.raw_files),
            key=lambda r: r.path,
        )
    )
    packages = _detect_packages(files, source_roots)

    if "__init__.py" in file_paths or "__init__.pyi" in file_paths:
        state.diag(
            ".",
            "root_is_package",
            Severity.INFO,
            "Repository root contains __init__.py; its own package name depends on the "
            "parent directory and is not inferred.",
        )

    return ScanResult(
        root_name=state.root.name,
        config_fingerprint=config_fingerprint(_scanner_config_dict(cfg)),
        files=files,
        packages=packages,
        source_roots=source_roots,
        skipped=tuple(sorted(state.skipped)),
        diagnostics=tuple(sorted(state.diagnostics)),
        truncated=state.truncated,
    )


def _scanner_config_dict(cfg: ScannerConfig) -> dict[str, object]:
    return asdict(cfg)


# --------------------------------------------------------------------------
# Traversal
# --------------------------------------------------------------------------


def _join(rel_dir: str, name: str) -> str:
    return name if rel_dir == "" else f"{rel_dir}/{name}"


def _walk(state: _State) -> None:
    # Explicit stack (no recursion limit issues); children pushed in reverse
    # sorted order so they are visited in sorted order.
    stack: list[tuple[str, int]] = [("", 0)]
    while stack and not state.stop:
        rel_dir, depth = stack.pop()
        abs_dir = state.root / rel_dir if rel_dir else state.root
        try:
            with os.scandir(abs_dir) as it:
                entries = sorted(it, key=lambda e: e.name)
        except PermissionError as exc:
            state.skip(rel_dir or ".", SkipReason.UNREADABLE, "permission denied")
            state.diag(rel_dir or ".", "unreadable_directory", Severity.WARNING, f"Cannot list directory: {exc.strerror}")
            continue
        except OSError as exc:
            state.skip(rel_dir or ".", SkipReason.UNREADABLE, exc.strerror or "os error")
            state.diag(rel_dir or ".", "unreadable_directory", Severity.WARNING, f"Cannot list directory: {exc}")
            continue

        subdirs: list[str] = []
        for entry in entries:
            if time.monotonic() > state.deadline:
                state.truncated = True
                state.stop = True
                state.diag(".", "scan_timeout", Severity.ERROR, f"Scan exceeded max_scan_seconds={state.config.max_scan_seconds}; results are partial.")
                return
            rel = _join(rel_dir, entry.name)
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError as exc:
                state.skip(rel, SkipReason.UNREADABLE, exc.strerror or "stat failed")
                state.diag(rel, "unreadable_file", Severity.WARNING, f"Cannot stat entry: {exc}")
                continue

            if stat.S_ISLNK(st.st_mode):
                _handle_symlink(state, rel, entry.path)
            elif stat.S_ISDIR(st.st_mode):
                if _should_descend(state, rel, entry.name, entry.path):
                    if depth + 1 > state.config.max_depth:
                        state.skip(rel, SkipReason.DEPTH_LIMIT)
                        state.diag(rel, "depth_limit_reached", Severity.WARNING, f"Directory deeper than max_depth={state.config.max_depth} not scanned.")
                        state.truncated = True
                    else:
                        subdirs.append(rel)
            elif stat.S_ISREG(st.st_mode):
                _handle_file(state, rel, entry.name, entry.path, st.st_size)
                if state.stop:
                    return
            else:
                state.skip(rel, SkipReason.SPECIAL_FILE, "not a regular file or directory")

        for sub in reversed(subdirs):
            stack.append((sub, depth + 1))


def _handle_symlink(state: _State, rel: str, abs_path: str) -> None:
    target = os.path.realpath(abs_path)
    if not os.path.exists(target):
        state.skip(rel, SkipReason.BROKEN_SYMLINK)
        state.diag(rel, "broken_symlink", Severity.INFO, "Symlink target does not exist; not followed.")
        return
    try:
        inside = os.path.commonpath([state.root_real, target]) == state.root_real
    except ValueError:  # different drives on Windows
        inside = False
    if inside:
        target_rel = PurePosixPath(Path(os.path.relpath(target, state.root_real)).as_posix())
        state.skip(rel, SkipReason.SYMLINK_INTERNAL, f"-> {target_rel}")
    else:
        # Do not record the external absolute target (may leak host paths).
        state.skip(rel, SkipReason.SYMLINK_ESCAPE, "target outside repository")
        state.diag(rel, "symlink_escape", Severity.WARNING, "Symlink points outside the repository root; not followed.")


def _should_descend(state: _State, rel: str, name: str, abs_path: str) -> bool:
    cfg = state.config
    if name in cfg.ignore_dir_names:
        state.skip(rel, SkipReason.IGNORED_DIR, name)
        return False
    pattern = state.ignore.match(rel, is_dir=True)
    if pattern is not None:
        state.skip(rel, SkipReason.IGNORED_PATTERN, pattern)
        return False
    if cfg.detect_virtualenvs:
        for marker in _VENV_MARKERS:
            if os.path.lexists(os.path.join(abs_path, marker)):
                state.skip(rel, SkipReason.VIRTUALENV, f"contains {marker}")
                return False
    return True


def _handle_file(state: _State, rel: str, name: str, abs_path: str, size: int) -> None:
    cfg = state.config
    secret = state.secrets.match(rel, is_dir=False)
    if secret is not None:
        state.skip(rel, SkipReason.SECRET_CANDIDATE, secret)
        return
    pattern = state.ignore.match(rel, is_dir=False)
    if pattern is not None:
        state.skip(rel, SkipReason.IGNORED_PATTERN, pattern)
        return
    if size > cfg.max_file_size_bytes:
        state.skip(rel, SkipReason.TOO_LARGE, f"{size} bytes")
        state.diag(rel, "file_too_large", Severity.WARNING, f"File is {size} bytes (> max_file_size_bytes={cfg.max_file_size_bytes}); not analyzed.")
        return
    if len(state.raw_files) >= cfg.max_files:
        state.truncated = True
        state.stop = True
        state.diag(".", "file_limit_reached", Severity.ERROR, f"Repository has more than max_files={cfg.max_files} files; results are partial.")
        return

    try:
        data = read_regular_file_no_follow(abs_path, cfg.max_file_size_bytes)
    except OSError as exc:
        state.skip(rel, SkipReason.UNREADABLE, exc.strerror or "read failed")
        state.diag(rel, "unreadable_file", Severity.WARNING, f"Cannot read file: {exc.strerror or exc}")
        return
    if len(data) > cfg.max_file_size_bytes:  # grew after stat
        state.skip(rel, SkipReason.TOO_LARGE, "grew during scan")
        state.diag(rel, "file_too_large", Severity.WARNING, "File exceeded max_file_size_bytes while reading; not analyzed.")
        return

    kind = _classify(name, cfg)
    record_kwargs: dict[str, object] = {}
    if kind in (FileKind.PYTHON_SOURCE, FileKind.PYTHON_STUB):
        encoding, text, error = decode_python_source(data)
        record_kwargs["encoding"] = encoding
        record_kwargs["decodable"] = text is not None
        if text is not None:
            record_kwargs["line_count"] = _count_lines(text)
        else:
            state.diag(rel, "decode_error", Severity.WARNING, f"Python source cannot be decoded: {error}")

    rec = FileRecord(
        file_id=f"file:{rel}",
        path=rel,
        kind=kind,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        is_test=_is_test(rel, name, kind, cfg),
        is_config=_is_config(name),
        **record_kwargs,  # type: ignore[arg-type]
    )
    state.raw_files.append((rel, rec))


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------


def _classify(name: str, cfg: ScannerConfig) -> FileKind:
    lower = name.lower()
    if lower.endswith(".pyi") and ".pyi" in cfg.python_extensions:
        return FileKind.PYTHON_STUB
    for ext in cfg.python_extensions:
        if lower.endswith(ext) and ext != ".pyi":
            return FileKind.PYTHON_SOURCE
    if lower.endswith(".ipynb"):
        return FileKind.NOTEBOOK
    if lower.endswith(_NATIVE_EXTENSIONS):
        return FileKind.NATIVE_EXTENSION
    if _is_config(name):
        return FileKind.CONFIG
    return FileKind.OTHER


def _is_config(name: str) -> bool:
    if name in _CONFIG_FILE_NAMES:
        return True
    lower = name.lower()
    return lower.startswith(_CONFIG_NAME_PREFIXES) and lower.endswith((".txt", ".in"))


def _is_test(rel: str, name: str, kind: FileKind, cfg: ScannerConfig) -> bool:
    if kind not in (FileKind.PYTHON_SOURCE, FileKind.PYTHON_STUB):
        return False
    stem = name.rsplit(".", 1)[0]
    if stem.startswith("test_") or stem.endswith("_test") or stem == "conftest":
        return True
    parts = rel.split("/")[:-1]
    return any(p in cfg.test_dir_names for p in parts)


def _count_lines(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


# --------------------------------------------------------------------------
# Source roots, module names and packages
# --------------------------------------------------------------------------


def _detect_source_roots(state: _State, file_paths: set[str]) -> tuple[str, ...]:
    """Return candidate import roots: ``"."`` plus ``src`` (if it looks like a
    src-layout root) plus configured extra roots. Missing extra roots are
    reported, not invented."""
    roots = {"."}
    cfg = state.config
    if cfg.auto_detect_src_layout:
        has_src_python = any(
            p.startswith("src/") and p.endswith(tuple(cfg.python_extensions)) for p in file_paths
        )
        src_is_package = "src/__init__.py" in file_paths or "src/__init__.pyi" in file_paths
        if has_src_python and not src_is_package:
            roots.add("src")
    for extra in cfg.extra_source_roots:
        norm = PurePosixPath(extra.replace("\\", "/")).as_posix().strip("/") or "."
        candidate = state.root / norm
        if norm == "." or (candidate.is_dir() and not candidate.is_symlink()):
            roots.add(norm)
        else:
            state.diag(norm, "source_root_missing", Severity.WARNING, "Configured extra source root is not a directory in the repository; ignored.")
    return tuple(sorted(roots))


def _dotted_name(parts: list[str]) -> str | None:
    if not parts:
        return None
    for p in parts:
        if not p.isidentifier() or keyword.iskeyword(p):
            return None
    return ".".join(parts)


def _relative_parts(path: str, root: str) -> list[str] | None:
    if root == ".":
        return path.split("/")
    prefix = root + "/"
    if not path.startswith(prefix):
        return None
    return path[len(prefix):].split("/")


def _attach_module_candidates(rec: FileRecord, roots: tuple[str, ...], cfg: ScannerConfig) -> FileRecord:
    if rec.kind not in (FileKind.PYTHON_SOURCE, FileKind.PYTHON_STUB):
        return rec
    cands: list[ModuleCandidate] = []
    for root in roots:
        parts = _relative_parts(rec.path, root)
        if parts is None:
            continue
        last = parts[-1]
        for ext in sorted(cfg.python_extensions, key=len, reverse=True):
            if last.endswith(ext):
                last = last[: -len(ext)]
                break
        parts = parts[:-1] + ([] if last == "__init__" else [last])
        name = _dotted_name(parts)
        if name is not None:
            cands.append(ModuleCandidate(root, name))
    if not cands:
        return rec
    return replace(rec, module_candidates=tuple(sorted(cands, key=lambda c: (c.source_root, c.module_name))))


def _detect_packages(files: tuple[FileRecord, ...], roots: tuple[str, ...]) -> tuple[PackageRecord, ...]:
    py_paths = [f.path for f in files if f.kind in (FileKind.PYTHON_SOURCE, FileKind.PYTHON_STUB)]
    py_set = set(py_paths)
    dirs: set[str] = set()
    for p in py_paths:
        parts = p.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            dirs.add("/".join(parts[:i]))
    dirs -= set(roots)

    packages: list[PackageRecord] = []
    for d in sorted(dirs):
        is_regular = f"{d}/__init__.py" in py_set or f"{d}/__init__.pyi" in py_set
        cands = []
        for root in roots:
            parts = _relative_parts(d, root)
            if parts is None:
                continue
            name = _dotted_name(parts)
            if name is not None:
                cands.append(ModuleCandidate(root, name))
        if not is_regular and not cands:
            # Not importable under any root (e.g. "my-scripts"): not a package.
            continue
        packages.append(
            PackageRecord(
                package_id=f"pkg:{d}",
                path=d,
                kind=PackageKind.REGULAR if is_regular else PackageKind.NAMESPACE_CANDIDATE,
                name_candidates=tuple(sorted(cands, key=lambda c: (c.source_root, c.module_name))),
            )
        )
    return tuple(packages)
