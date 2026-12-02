"""Data model for static symbol tables, name/import resolution and graphs
(analyzer schema, Stage 3).

Every relationship here is **static evidence**, not runtime truth. Each
resolution carries a :class:`ResolutionStatus` and ``evidence`` tags that say
how it was obtained (e.g. ``conditional``, ``reexport``, ``receiver_assumed``,
``approximate_mro``).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..diagnostics import Diagnostic
from .ast_models import SourceSpan, to_jsonable

RESOLUTION_SCHEMA_VERSION = "1"
RESOLUTION_SCHEMA_REVISION = 3
"""Revision 3 (Stage 6): evidence tag ``unbound_name`` on names not bound in
any enclosing scope."""
"""Revision 2 (audit): ``Resolution.possible_origins``, ``ModuleGraph.order_kind``,
evidence tags ``c3_mro``/``wildcard_origin_unknown``/``wildcard_collision``/
``may_be_shadowed_by_wildcard``/``overridden_in_subclass``; ``approximate_mro``
is no longer emitted."""


class ResolutionStatus(str, Enum):
    RESOLVED = "resolved"
    """Exactly one statically determined target (see ``evidence`` for caveats)."""
    AMBIGUOUS = "ambiguous"
    """Several possible targets; all are listed, none is chosen."""
    PARTIAL = "partial"
    """A prefix resolved; the remaining attribute chain (``unresolved_suffix``)
    could not be followed statically (e.g. attribute of a variable)."""
    EXTERNAL = "external"
    """Outside the repository (standard library or third party)."""
    BUILTIN = "builtin"
    DYNAMIC = "dynamic"
    """Depends on runtime behaviour (``__getattr__``, ``import_module``...)."""
    LOCAL_INNER = "local_inner"
    """Bound by an enclosing comprehension or lambda."""
    UNRESOLVED = "unresolved"


class TargetKind(str, Enum):
    MODULE = "module"
    PACKAGE = "package"
    NAMESPACE_PACKAGE = "namespace_package"
    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"
    ATTRIBUTE = "attribute"
    VARIABLE = "variable"
    PARAMETER = "parameter"
    EXTERNAL_MODULE = "external_module"
    EXTERNAL_NAME = "external_name"
    BUILTIN = "builtin"


MODULE_KINDS = (TargetKind.MODULE, TargetKind.PACKAGE, TargetKind.NAMESPACE_PACKAGE)


@dataclass(frozen=True, order=True)
class Target:
    id: str
    kind: TargetKind


@dataclass(frozen=True)
class Resolution:
    status: ResolutionStatus
    targets: tuple[Target, ...] = ()
    evidence: tuple[str, ...] = ()
    reason: str | None = None
    unresolved_suffix: str | None = None
    possible_origins: tuple[str, ...] = ()
    """Modules that *may* provide the name but whose exports are not
    statically known (wildcard imports from external/dynamic modules)."""

    def with_evidence(self, *tags: str) -> "Resolution":
        merged = tuple(sorted(set(self.evidence) | {t for t in tags if t}))
        return dataclasses.replace(self, evidence=merged)

    @property
    def single(self) -> Target | None:
        return self.targets[0] if self.status is ResolutionStatus.RESOLVED and len(self.targets) == 1 else None


# --------------------------------------------------------------------------
# Module index
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ModuleEntry:
    node_id: str
    """``file:<path>`` for modules/regular packages, ``pkg:<dir>`` for
    namespace packages."""
    kind: TargetKind
    path: str
    """File path, or directory path for namespace packages."""
    module_names: tuple[str, ...]
    source_roots: tuple[str, ...]
    package_dir: str | None
    """Directory searched for submodules (packages only)."""
    stub_path: str | None = None


@dataclass(frozen=True)
class ModuleNameEntry:
    module_name: str
    node_ids: tuple[str, ...]

    @property
    def ambiguous(self) -> bool:
        return len(self.node_ids) > 1


# --------------------------------------------------------------------------
# Symbol tables
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SymbolDefinition:
    kind: str
    span: SourceSpan
    guards: tuple[str, ...]
    conditional: bool
    definition_id: str | None
    import_id: str | None
    imported_name: str | None
    declared_in: str
    """Scope where the binding syntactically occurs (differs from the owning
    scope for ``global``/``nonlocal`` rebinding)."""


@dataclass(frozen=True)
class SymbolEntry:
    symbol_id: str
    name: str
    scope_id: str
    definitions: tuple[SymbolDefinition, ...]


@dataclass(frozen=True)
class ScopeTable:
    scope_id: str
    kind: str
    """``module``, ``class`` or ``function``."""
    parent_id: str | None
    symbols: tuple[SymbolEntry, ...]
    global_names: tuple[str, ...]
    nonlocal_names: tuple[str, ...]
    has_wildcard_import: bool


# --------------------------------------------------------------------------
# Per-site resolution records
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ImportResolution:
    import_id: str
    scope_id: str
    span: SourceSpan
    statement_kind: str
    """``import`` or ``from``."""
    module: str
    """Module as written, with leading dots for relative imports."""
    name: str | None
    """Imported member for ``from`` imports (``*`` for wildcards)."""
    bound_name: str | None
    module_resolution: Resolution
    resolution: Resolution
    """What ``bound_name`` refers to."""
    guards: tuple[str, ...]
    conditional: bool


@dataclass(frozen=True)
class ReferenceResolution:
    scope_id: str
    dotted: str
    span: SourceSpan
    resolution: Resolution


@dataclass(frozen=True)
class CallResolution:
    scope_id: str
    callee: str
    span: SourceSpan
    resolution: Resolution
    edge_kind: str


@dataclass(frozen=True)
class ModuleResolution:
    path: str
    node_id: str
    module_names: tuple[str, ...]
    ast_status: str
    scopes: tuple[ScopeTable, ...]
    imports: tuple[ImportResolution, ...]
    references: tuple[ReferenceResolution, ...]
    calls: tuple[CallResolution, ...]


# --------------------------------------------------------------------------
# Graphs
# --------------------------------------------------------------------------


@dataclass(frozen=True, order=True)
class EdgeLocation:
    path: str
    line: int
    column: int


@dataclass(frozen=True)
class GraphNode:
    id: str
    kind: str
    path: str | None = None


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str
    kind: str
    status: ResolutionStatus
    evidence: tuple[str, ...]
    locations: tuple[EdgeLocation, ...]


@dataclass(frozen=True)
class DependencyGraph:
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]


@dataclass(frozen=True)
class ModuleGraph:
    graph: DependencyGraph
    strongly_connected_components: tuple[tuple[str, ...], ...]
    """Only components with a cycle (size > 1 or a self-import)."""
    dependency_order: tuple[tuple[str, ...], ...]
    """Translation dependency order: internal source files grouped by import
    SCC, dependencies before dependants. This is NOT the CPython runtime
    import/initialization order, which depends on the entry point, statement
    order, executed branches and partially-initialized modules in cycles."""
    order_edge_policy: str
    order_kind: str = "translation_dependency_order"


# --------------------------------------------------------------------------
# Top level
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectResolution:
    root_name: str
    analyzer_version: str
    parser_python_version: str
    scan_config_fingerprint: str
    ast_config_fingerprint: str
    resolution_config_fingerprint: str
    module_index: tuple[ModuleNameEntry, ...]
    module_entries: tuple[ModuleEntry, ...]
    modules: tuple[ModuleResolution, ...]
    module_graph: ModuleGraph
    symbol_graph: DependencyGraph
    call_graph: DependencyGraph
    diagnostics: tuple[Diagnostic, ...]
    truncated: bool = False
    schema_version: str = RESOLUTION_SCHEMA_VERSION
    schema_revision: int = RESOLUTION_SCHEMA_REVISION

    def get(self, path: str) -> ModuleResolution | None:
        return next((m for m in self.modules if m.path == path), None)

    def stats(self) -> dict[str, Any]:
        def count(items) -> dict[str, int]:
            out: dict[str, int] = {}
            for r in items:
                out[r.status.value] = out.get(r.status.value, 0) + 1
            return dict(sorted(out.items()))

        return {
            "modules": len(self.modules),
            "imports": count(i.resolution for m in self.modules for i in m.imports),
            "references": count(r.resolution for m in self.modules for r in m.references),
            "calls": count(c.resolution for m in self.modules for c in m.calls),
            "module_graph_edges": len(self.module_graph.graph.edges),
            "symbol_graph_edges": len(self.symbol_graph.edges),
            "call_graph_edges": len(self.call_graph.edges),
            "import_cycles": len(self.module_graph.strongly_connected_components),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "schema_revision": self.schema_revision,
            "kind": "projecttrans_rl.project_resolution",
            "evidence": "static_analysis_not_runtime_truth",
            "root_name": self.root_name,
            "analyzer_version": self.analyzer_version,
            "parser_python_version": self.parser_python_version,
            "config_fingerprints": {
                "scan": self.scan_config_fingerprint,
                "ast": self.ast_config_fingerprint,
                "resolution": self.resolution_config_fingerprint,
            },
            "truncated": self.truncated,
            "stats": self.stats(),
            "module_index": [
                {"module_name": e.module_name, "node_ids": list(e.node_ids), "ambiguous": e.ambiguous}
                for e in self.module_index
            ],
            "module_entries": to_jsonable(self.module_entries),
            "modules": to_jsonable(self.modules),
            "module_graph": to_jsonable(self.module_graph),
            "symbol_graph": to_jsonable(self.symbol_graph),
            "call_graph": to_jsonable(self.call_graph),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False) + "\n"
