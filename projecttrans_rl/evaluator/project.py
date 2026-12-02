"""Discovery, validation and staging of evaluator inputs (Stage 8).

Inputs (a translated C++ project, the original Python repository) are
untrusted directory trees. They are never modified and never mounted into a
sandbox directly. Instead:

1. :func:`discover_tree` walks the tree **without following symlinks**,
   validates every relative path, and rejects symlinks, special files,
   unsafe names and files over the size limits (each rejection is recorded).
2. :func:`stage_tree` copies only the accepted regular files into a fresh
   staging directory (read-only permissions). The sandbox mounts that copy
   read-only.

So a symlink pointing outside the project, ``..`` components or device
files can never reach the compiler or the program under test.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..environment.workspace import WorkspaceError, validate_relative_path

__all__ = [
    "CppProject",
    "HEADER_SUFFIXES",
    "InputFile",
    "InputTree",
    "Rejected",
    "SOURCE_SUFFIXES",
    "classify_cpp_project",
    "discover_tree",
    "read_untrusted_text",
    "stage_tree",
]

HEADER_SUFFIXES = (".hpp", ".h", ".hh", ".hxx")
SOURCE_SUFFIXES = (".cpp", ".cc", ".cxx")
_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache", "node_modules"}


@dataclass(frozen=True)
class InputFile:
    path: str
    """POSIX path relative to the tree root."""
    bytes: int
    sha256: str


@dataclass(frozen=True)
class Rejected:
    path: str
    reason: str
    """``symlink``, ``special_file``, ``unsafe_path``, ``too_large``,
    ``too_many_files``, ``total_size_exceeded`` or ``unreadable``."""


@dataclass
class InputTree:
    root_name: str
    files: list[InputFile] = field(default_factory=list)
    rejected: list[Rejected] = field(default_factory=list)

    @property
    def tree_sha256(self) -> str:
        h = hashlib.sha256()
        for f in sorted(self.files, key=lambda x: x.path):
            h.update(f"{f.path}\0{f.sha256}\n".encode())
        return h.hexdigest()

    def paths(self) -> list[str]:
        return [f.path for f in self.files]

    def to_dict(self) -> dict[str, Any]:
        return {"root_name": self.root_name, "file_count": len(self.files), "tree_sha256": self.tree_sha256,
                "rejected": [asdict(r) for r in self.rejected]}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_untrusted_text(path: str | os.PathLike[str], limit: int) -> str | None:
    """Read a file that a sandboxed process could have written or replaced.

    Opens with ``O_NOFOLLOW | O_NONBLOCK`` (a planted symlink or FIFO cannot
    redirect or block the host-side reader), accepts only a regular file and
    reads at most ``limit`` bytes. Returns ``None`` if the file is missing
    or not a regular file.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        data = os.read(fd, limit)
    finally:
        os.close(fd)
    return data.decode("utf-8", errors="replace")


def discover_tree(root: str | os.PathLike[str], *, max_files: int, max_file_bytes: int, max_total_bytes: int,
                  suffixes: Iterable[str] | None = None, skip_dirs: Iterable[str] = _SKIP_DIRS) -> InputTree:
    """Accepted regular files under ``root`` (sorted). Never follows symlinks.

    ``suffixes`` restricts accepted files (others are ignored, not rejected).
    Raises ``ValueError`` if ``root`` itself is a symlink or not a directory.
    """
    base = Path(root)
    if base.is_symlink() or not base.is_dir():
        raise ValueError(f"input root must be a real directory (not a symlink): {base}")
    base = base.resolve()
    allowed = tuple(suffixes) if suffixes is not None else None
    skip = set(skip_dirs)
    tree = InputTree(base.name)
    total = 0
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        d = Path(dirpath)
        keep = []
        for name in sorted(dirnames):
            rel = (d / name).relative_to(base).as_posix()
            if (d / name).is_symlink():
                tree.rejected.append(Rejected(rel, "symlink"))
            elif name in skip:
                continue
            else:
                keep.append(name)
        dirnames[:] = keep
        for name in sorted(filenames):
            full = d / name
            rel = full.relative_to(base).as_posix()
            if allowed is not None and not name.endswith(allowed):
                continue
            try:
                st = os.lstat(full)
            except OSError:
                tree.rejected.append(Rejected(rel, "unreadable"))
                continue
            if stat.S_ISLNK(st.st_mode):
                tree.rejected.append(Rejected(rel, "symlink"))
                continue
            if not stat.S_ISREG(st.st_mode):
                tree.rejected.append(Rejected(rel, "special_file"))
                continue
            try:
                validate_relative_path(rel)
            except WorkspaceError:
                tree.rejected.append(Rejected(rel, "unsafe_path"))
                continue
            if st.st_size > max_file_bytes:
                tree.rejected.append(Rejected(rel, "too_large"))
                continue
            if len(tree.files) >= max_files:
                tree.rejected.append(Rejected(rel, "too_many_files"))
                continue
            if total + st.st_size > max_total_bytes:
                tree.rejected.append(Rejected(rel, "total_size_exceeded"))
                continue
            try:
                digest = _sha256(full)
            except OSError:
                tree.rejected.append(Rejected(rel, "unreadable"))
                continue
            total += st.st_size
            tree.files.append(InputFile(rel, st.st_size, digest))
    tree.files.sort(key=lambda f: f.path)
    return tree


def stage_tree(src_root: str | os.PathLike[str], tree: InputTree, dest: str | os.PathLike[str]) -> Path:
    """Copy the accepted files of ``tree`` from ``src_root`` into the new
    directory ``dest`` with read-only permissions. Re-checks each file (no
    symlink, same size and hash) so a tree changed after discovery is not
    staged. Returns ``dest``."""
    src = Path(src_root).resolve()
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=False)
    for f in tree.files:
        source = src / f.path
        st = os.lstat(source)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{f.path} changed type after discovery")
        target = out / f.path
        target.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        if len(data) != f.bytes or hashlib.sha256(data).hexdigest() != f.sha256:
            raise ValueError(f"{f.path} changed after discovery")
        target.write_bytes(data)
        os.chmod(target, 0o444)
    for d in sorted((p for p in out.rglob("*") if p.is_dir()), reverse=True):
        os.chmod(d, 0o555)
    os.chmod(out, 0o555)
    return out


@dataclass
class CppProject:
    """Structure of a translated C++ project."""

    headers: list[str]
    sources: list[str]
    include_dirs: list[str]
    migration_map: dict[str, Any] | None
    expected_files: list[str]
    missing_files: list[str]
    unexpected_files: list[str]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("migration_map")
        d["has_migration_map"] = self.migration_map is not None
        return d


def classify_cpp_project(tree: InputTree, root: str | os.PathLike[str]) -> CppProject:
    """Headers, sources, include directories and the expected-vs-present file
    check (from ``MIGRATION_MAP.json`` when present)."""
    paths = tree.paths()
    headers = [p for p in paths if p.endswith(HEADER_SUFFIXES)]
    sources = [p for p in paths if p.endswith(SOURCE_SUFFIXES)]
    include_dirs = ["include"] if any(p.startswith("include/") for p in headers) else []
    if not include_dirs and headers:
        include_dirs = ["."]
    mm: dict[str, Any] | None = None
    notes: list[str] = []
    expected: list[str] = []
    if "MIGRATION_MAP.json" in paths:
        try:
            mm = json.loads((Path(root) / "MIGRATION_MAP.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            notes.append(f"MIGRATION_MAP.json unreadable: {exc}")
    if mm is not None:
        for mod in mm.get("modules", []):
            if mod.get("status") == "written":
                expected += [str(f["path"]) for f in mod.get("files", []) if isinstance(f, dict) and f.get("path")]
            elif mod.get("target"):
                notes.append(f"{mod.get('source_path')}: not translated (status {mod.get('status')})")
    else:
        notes.append("no MIGRATION_MAP.json: expected files unknown; structure check limited to discovery")
    present = set(paths)
    missing = sorted(p for p in expected if p not in present)
    unexpected = sorted(p for p in headers + sources if expected and p not in set(expected))
    return CppProject(headers, sources, include_dirs, mm, sorted(expected), missing, unexpected, notes)
