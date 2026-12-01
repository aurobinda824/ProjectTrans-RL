"""Map Python module names and paths to scanned files (Stage 3).

Built only from Stage 1 scan facts. Precedence within one source root
follows CPython's path finder: regular package (``__init__``) > module file >
namespace package directory. ``.py`` wins over ``.pyi`` (the stub is
recorded as ``stub_path``). If the same dotted name is provided by different
files (e.g. under two source roots), the name is **ambiguous** and every
candidate is kept.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import FileKind, PackageKind, ScanResult
from .resolution_models import ModuleEntry, ModuleNameEntry, TargetKind

__all__ = ["ModuleIndex", "RelativeLookup"]


@dataclass(frozen=True)
class RelativeLookup:
    entry: ModuleEntry | None
    reason: str | None = None


def _strip_ext(name: str) -> str:
    return name.rsplit(".", 1)[0]


class ModuleIndex:
    def __init__(self, scan: ScanResult) -> None:
        files = {f.path: f for f in scan.python_files}
        self._files = files
        self._namespace_dirs = {p.path: p for p in scan.packages if p.kind is PackageKind.NAMESPACE_CANDIDATE}

        # (rank, entry) candidates per (module name, source root); lower rank wins.
        per_root: dict[tuple[str, str], list[tuple[int, str]]] = {}
        names_by_node: dict[str, set[str]] = {}
        roots_by_node: dict[str, set[str]] = {}
        self._entries: dict[str, ModuleEntry] = {}

        for path, rec in sorted(files.items()):
            entry = self._entry_for_file(path)
            if entry is None:
                continue
            self._entries.setdefault(entry.node_id, entry)
            is_init = _strip_ext(path.rsplit("/", 1)[-1]) == "__init__"
            rank = (0 if is_init else 2) + (1 if rec.kind is FileKind.PYTHON_STUB else 0)
            for c in rec.module_candidates:
                per_root.setdefault((c.module_name, c.source_root), []).append((rank, entry.node_id))
        for d, pkg in sorted(self._namespace_dirs.items()):
            node_id = f"pkg:{d}"
            self._entries[node_id] = ModuleEntry(node_id, TargetKind.NAMESPACE_PACKAGE, d, (), (), d)
            for c in pkg.name_candidates:
                per_root.setdefault((c.module_name, c.source_root), []).append((4, node_id))

        by_name: dict[str, set[str]] = {}
        for (name, root), cands in per_root.items():
            best = min(cands)[1]
            by_name.setdefault(name, set()).add(best)
            names_by_node.setdefault(best, set()).add(name)
            roots_by_node.setdefault(best, set()).add(root)

        # Attach names/roots to entries (deterministic, sorted).
        for node_id, entry in list(self._entries.items()):
            self._entries[node_id] = ModuleEntry(
                node_id=entry.node_id,
                kind=entry.kind,
                path=entry.path,
                module_names=tuple(sorted(names_by_node.get(node_id, ()))),
                source_roots=tuple(sorted(roots_by_node.get(node_id, ()))),
                package_dir=entry.package_dir,
                stub_path=entry.stub_path,
            )
        self._by_name = {n: tuple(sorted(ids)) for n, ids in by_name.items()}
        self._node_of_file = {
            p: (self._entry_for_file(p).node_id if self._entry_for_file(p) else None) for p in files  # type: ignore[union-attr]
        }

    # -- construction helpers ---------------------------------------------

    def _entry_for_file(self, path: str) -> ModuleEntry | None:
        rec = self._files.get(path)
        if rec is None:
            return None
        base = _strip_ext(path)
        is_stub = rec.kind is FileKind.PYTHON_STUB
        if is_stub and f"{base}.py" in self._files:
            # The runtime module is the .py file; its entry carries the stub.
            return self._entry_for_file(f"{base}.py")
        stub = f"{base}.pyi" if not is_stub and f"{base}.pyi" in self._files else None
        if base.rsplit("/", 1)[-1] == "__init__":
            pkg_dir = base.rsplit("/", 1)[0] if "/" in base else ""
            return ModuleEntry(f"file:{path}", TargetKind.PACKAGE, path, (), (), pkg_dir, stub)
        return ModuleEntry(f"file:{path}", TargetKind.MODULE, path, (), (), None, stub)

    # -- queries -------------------------------------------------------------

    @property
    def entries(self) -> tuple[ModuleEntry, ...]:
        return tuple(self._entries[k] for k in sorted(self._entries))

    def name_entries(self) -> tuple[ModuleNameEntry, ...]:
        return tuple(ModuleNameEntry(n, ids) for n, ids in sorted(self._by_name.items()))

    def entry(self, node_id: str) -> ModuleEntry | None:
        return self._entries.get(node_id)

    def node_of_file(self, path: str) -> str | None:
        return self._node_of_file.get(path)

    def lookup(self, module_name: str) -> tuple[ModuleEntry, ...]:
        """All entries providing ``module_name`` (empty: not in repository)."""
        return tuple(self._entries[i] for i in self._by_name.get(module_name, ()))

    def has_top_level(self, module_name: str) -> bool:
        return bool(self._by_name.get(module_name.split(".", 1)[0]))

    def entry_for_dir_parts(self, parts: list[str]) -> RelativeLookup:
        """Resolve a module by directory components (relative imports and
        submodules), using finder precedence."""
        d = "/".join(parts)
        if not parts:
            for init in ("__init__.py", "__init__.pyi"):
                if init in self._files:
                    return RelativeLookup(self._entry_for_file(init))
            return RelativeLookup(None, "repository root is not a regular package")
        for candidate in (f"{d}/__init__.py", f"{d}/__init__.pyi", f"{d}.py", f"{d}.pyi"):
            if candidate in self._files:
                return RelativeLookup(self._entry_for_file(candidate))
        if d in self._namespace_dirs:
            return RelativeLookup(self._entries[f"pkg:{d}"])
        return RelativeLookup(None, f"no module or package at '{d}'")

    def enclosing_packages(self, entry: ModuleEntry) -> list[str]:
        """Node IDs of regular packages (``__init__``) that strictly enclose
        ``entry``, innermost first. Importing ``entry`` initializes all of
        them first (namespace directories have no code and are skipped). The
        repository root's own ``__init__`` is excluded (its package name is
        unknown)."""
        if entry.kind is TargetKind.MODULE:
            d = entry.path.rsplit("/", 1)[0] if "/" in entry.path else ""
        else:  # package __init__ or namespace dir: start at the parent dir
            own = entry.package_dir or ""
            d = own.rsplit("/", 1)[0] if "/" in own else ""
        out = []
        while d:
            for init in (f"{d}/__init__.py", f"{d}/__init__.pyi"):
                if init in self._files:
                    out.append(f"file:{self._entry_for_file(init).path}")  # type: ignore[union-attr]
                    break
            d = d.rsplit("/", 1)[0] if "/" in d else ""
        return out

    def submodule(self, entry: ModuleEntry, name: str) -> ModuleEntry | None:
        if entry.package_dir is None:
            return None
        parts = [p for p in entry.package_dir.split("/") if p] + [name]
        return self.entry_for_dir_parts(parts).entry

    def resolve_relative(self, importer_path: str, level: int, module: str | None) -> RelativeLookup:
        """CPython semantics: the importer's package (``__package__``) must
        have at least ``level`` components. The importer may have several
        module-name interpretations (source roots); the import is accepted if
        any of them permits it."""
        pkg_parts = importer_path.split("/")[:-1]
        up = level - 1
        rec = self._files.get(importer_path)
        is_init = _strip_ext(importer_path.rsplit("/", 1)[-1]) == "__init__"
        depths = []
        for c in rec.module_candidates if rec else ():
            n = len(c.module_name.split("."))
            depths.append(n if is_init else n - 1)
        if not depths:
            return RelativeLookup(None, "importer is not inside an importable package")
        if level > max(depths) or up > len(pkg_parts):
            return RelativeLookup(None, "relative import goes beyond the top-level package")
        base = pkg_parts[: len(pkg_parts) - up]
        target = base + (module.split(".") if module else [])
        return self.entry_for_dir_parts(target)
