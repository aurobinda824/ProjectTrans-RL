"""Controlled translation workspace and target-file layout (Stage 7).

Model output never chooses file paths. :func:`plan_layout` derives every
target path deterministically from the analyzer's module names and the
``[translation]`` configuration; :class:`TranslationWorkspace` then refuses
any path that is absolute, contains ``..``/empty/unsafe components, or would
pass through a symlink, and writes files atomically.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..analyzer.store import AnalysisStore
from ..config.schema import TranslationConfig

__all__ = [
    "CPP_KEYWORDS",
    "LayoutError",
    "TargetLayout",
    "TranslationWorkspace",
    "WorkspaceError",
    "WrittenFile",
    "plan_layout",
]

_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

CPP_KEYWORDS = frozenset("""
alignas alignof and and_eq asm auto bitand bitor bool break case catch char char16_t char32_t class
compl const constexpr const_cast continue decltype default delete do double dynamic_cast else enum
explicit export extern false float for friend goto if inline int long mutable namespace new noexcept
not not_eq nullptr operator or or_eq private protected public register reinterpret_cast return short
signed sizeof static static_assert static_cast struct switch template this thread_local throw true try
typedef typeid typename union unsigned using virtual void volatile wchar_t while xor xor_eq std main
""".split())
"""C++17 keywords (plus ``std``/``main``) that cannot be namespace names;
such components get a trailing underscore."""


class WorkspaceError(Exception):
    """A path was rejected or a write failed."""


class LayoutError(Exception):
    """Target layout could not be planned (e.g. colliding target paths)."""


@dataclass(frozen=True)
class TargetLayout:
    """Where one source module's translation goes (workspace-relative POSIX
    paths) and how other modules refer to it."""

    module_id: str
    source_path: str
    module_name: str
    header_path: str
    source_file_path: str
    include_path: str
    """Path used in ``#include "..."`` (relative to the include directory)."""
    namespace: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _module_name(store: AnalysisStore, node_id: str) -> str | None:
    names = sorted(store.summary(node_id).module_names, key=lambda n: (n.count("."), len(n), n))
    return names[0] if names else None


def plan_layout(store: AnalysisStore, cfg: TranslationConfig | None = None) -> tuple[dict[str, TargetLayout], dict[str, str]]:
    """Plan target files for every source-file module.

    Returns ``(layouts, unmappable)`` where ``unmappable`` maps node IDs to the
    reason no safe layout exists (no importable module name, or a component
    that is not a Python identifier). Raises :class:`LayoutError` if two
    modules would map to the same target file.

    ``pkg/mod.py`` (module ``pkg.mod``) -> ``include/pkg/mod.hpp``,
    ``src/pkg/mod.cpp``, namespace ``pkg::mod``. A package ``pkg/__init__.py``
    -> ``include/pkg/__init__.hpp``, namespace ``pkg``.
    """
    cfg = cfg or TranslationConfig()
    layouts: dict[str, TargetLayout] = {}
    unmappable: dict[str, str] = {}
    owners: dict[str, str] = {}
    for s in store.modules:
        if not s.node_id.startswith("file:"):
            continue
        name = _module_name(store, s.node_id)
        if not name:
            unmappable[s.node_id] = "no importable module name"
            continue
        parts = name.split(".")
        if not all(_IDENTIFIER.fullmatch(p) for p in parts):
            unmappable[s.node_id] = f"module name {name!r} has non-identifier components"
            continue
        is_package = Path(s.path).stem == "__init__"
        file_parts = parts + (["__init__"] if is_package else [])
        rel = "/".join(file_parts)
        include = rel + cfg.header_extension
        layout = TargetLayout(
            module_id=s.node_id,
            source_path=s.path,
            module_name=name,
            header_path=f"{cfg.include_dir}/{include}",
            source_file_path=f"{cfg.source_dir}/{rel}{cfg.source_extension}",
            include_path=include,
            namespace="::".join(p + "_" if p in CPP_KEYWORDS else p for p in parts),
        )
        for target in (layout.header_path, layout.source_file_path):
            key = target.lower()  # also catch collisions on case-insensitive filesystems
            if key in owners:
                raise LayoutError(f"{s.node_id} and {owners[key]} both map to {target}")
            owners[key] = s.node_id
        layouts[s.node_id] = layout
    return layouts, unmappable


@dataclass(frozen=True)
class WrittenFile:
    path: str
    sha256: str
    bytes: int


def validate_relative_path(rel: str) -> tuple[str, ...]:
    """Return the components of a safe workspace-relative POSIX path or raise
    :class:`WorkspaceError`."""
    if not isinstance(rel, str) or not rel:
        raise WorkspaceError("empty path")
    if "\x00" in rel or "\\" in rel:
        raise WorkspaceError(f"path {rel!r} contains NUL or backslash")
    if rel.startswith("/") or re.match(r"^[A-Za-z]:", rel):
        raise WorkspaceError(f"absolute path {rel!r} rejected")
    parts = tuple(rel.split("/"))
    for p in parts:
        if p in ("", ".", ".."):
            raise WorkspaceError(f"path {rel!r} has an empty, '.' or '..' component")
        if not _SAFE_COMPONENT.fullmatch(p):
            raise WorkspaceError(f"path component {p!r} in {rel!r} is not allowed")
    return parts


class TranslationWorkspace:
    """A directory that only the orchestrator writes into.

    ``root`` must not exist, or be an empty directory, unless ``overwrite``.
    The root itself must not be a symlink. Every write re-checks that no
    existing component under the root is a symlink and that the final path
    stays inside the root.
    """

    def __init__(self, root: str | os.PathLike[str], *, overwrite: bool = False) -> None:
        root = Path(root)
        if root.is_symlink():
            raise WorkspaceError(f"workspace root {root} is a symlink")
        if root.exists():
            if not root.is_dir():
                raise WorkspaceError(f"workspace root {root} is not a directory")
            if any(root.iterdir()) and not overwrite:
                raise WorkspaceError(f"workspace root {root} is not empty (pass overwrite=True to reuse it)")
        root.mkdir(parents=True, exist_ok=True)
        self.root = Path(os.path.realpath(root))

    def resolve(self, rel: str) -> Path:
        parts = validate_relative_path(rel)
        cur = self.root
        for p in parts:
            cur = cur / p
            try:
                st = os.lstat(cur)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode):
                raise WorkspaceError(f"{rel!r}: component {cur.relative_to(self.root)} is a symlink")
        final = self.root.joinpath(*parts)
        real_parent = Path(os.path.realpath(final.parent)) if final.parent.exists() else None
        if real_parent is not None and not (real_parent == self.root or self.root in real_parent.parents):
            raise WorkspaceError(f"{rel!r} escapes the workspace")
        return final

    def write_text(self, rel: str, text: str) -> WrittenFile:
        target = self.resolve(rel)
        data = text.encode("utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        self.resolve(rel)  # re-check after creating parents
        if target.exists() and not target.is_file():
            raise WorkspaceError(f"{rel!r} exists and is not a regular file")
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-", suffix=".part")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
        return WrittenFile(rel, hashlib.sha256(data).hexdigest(), len(data))

    def read_text(self, rel: str) -> str:
        target = self.resolve(rel)
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as fh:
            return fh.read().decode("utf-8")
