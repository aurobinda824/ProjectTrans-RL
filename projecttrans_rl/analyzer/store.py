"""Read-only, selective access to a written project manifest (Stage 5).

``AnalysisStore.open`` loads ``manifest.json`` (module index, module graph,
symbol directory, reverse reference index) and ``graphs.json`` (call and
symbol graphs) and builds forward/reverse adjacency. Module shards are
loaded lazily and verified against the manifest checksums.

Complexity: ``open`` is O(modules + symbols + edges); neighbourhood queries
are O(visited nodes + edges) bounded by ``depth``/``max_nodes``;
``module`` is O(shard size); ``references_to`` reads only shards listed in
the reverse index for the target.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from .ast_models import SourceSpan
from .manifest import (
    MANIFEST_KIND,
    MANIFEST_SCHEMA_VERSION,
    InterfaceSymbol,
    ManifestError,
    ModuleShard,
    ModuleSummary,
    ReferenceGroup,
    shard_name,
)
from .models import FileRecord
from .resolution_models import CallResolution, DependencyGraph, GraphEdge, ModuleGraph
from .serialization import from_jsonable

__all__ = ["AnalysisStore", "Subgraph"]


@dataclass(frozen=True)
class Subgraph:
    root: str
    nodes: tuple[str, ...]
    """Visited nodes in BFS order (root first)."""
    edges: tuple[GraphEdge, ...]
    depth_of: dict[str, int]
    truncated: bool
    """True when ``max_nodes`` stopped the traversal."""


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class AnalysisStore:
    def __init__(self, root: Path, header: dict, graphs: dict, shard_cache_size: int) -> None:
        self.root = root
        self.header = header
        self.schema_version = header["schema_version"]
        self.schema_revision = int(header.get("schema_revision", 1))
        self.root_name: str = header["root_name"]
        self.manifest_sha256: str = header["_sha256"]
        self.modules: tuple[ModuleSummary, ...] = tuple(from_jsonable(ModuleSummary, m) for m in header["modules"])
        self.files: tuple[FileRecord, ...] = tuple(from_jsonable(FileRecord, f) for f in header["files"])
        self.module_graph: ModuleGraph = from_jsonable(ModuleGraph, header["module_graph"])
        self._symbols = {s["symbol_id"]: s for s in header["symbols"]}
        self._symbol_cache: dict[str, InterfaceSymbol] = {}
        self._referenced_by: dict[str, list[str]] = header["referenced_by"]
        self.call_graph: DependencyGraph = from_jsonable(DependencyGraph, graphs["call_graph"])
        self.symbol_graph: DependencyGraph = from_jsonable(DependencyGraph, graphs["symbol_graph"])
        self._by_node = {m.node_id: m for m in self.modules}
        self._by_path = {m.path: m for m in self.modules}
        self._shards: OrderedDict[str, ModuleShard] = OrderedDict()
        self._shard_cache_size = shard_cache_size
        self._adj = {name: self._adjacency(g.edges) for name, g in (
            ("module", self.module_graph.graph), ("call", self.call_graph), ("symbol", self.symbol_graph))}

    @staticmethod
    def _adjacency(edges: Iterable[GraphEdge]) -> tuple[dict[str, list[GraphEdge]], dict[str, list[GraphEdge]]]:
        fwd: dict[str, list[GraphEdge]] = {}
        rev: dict[str, list[GraphEdge]] = {}
        for e in edges:
            fwd.setdefault(e.source, []).append(e)
            rev.setdefault(e.target, []).append(e)
        return fwd, rev

    # -- opening -------------------------------------------------------------

    @classmethod
    def open(cls, path: str | os.PathLike[str], *, shard_cache_size: int = 64) -> "AnalysisStore":
        root = Path(path)
        try:
            raw = (root / "manifest.json").read_bytes()
        except OSError as exc:
            raise ManifestError(f"Cannot read manifest at {root}: {exc.strerror or exc}") from exc
        header = json.loads(raw)
        header["_sha256"] = _sha(raw)
        if header.get("kind") != MANIFEST_KIND:
            raise ManifestError(f"{root} is not a project manifest (kind={header.get('kind')!r})")
        if str(header.get("schema_version")) != MANIFEST_SCHEMA_VERSION:
            raise ManifestError(f"Unsupported manifest schema_version {header.get('schema_version')!r}")
        graphs_raw = (root / "graphs.json").read_bytes()
        if _sha(graphs_raw) != header["checksums"].get("graphs.json"):
            raise ManifestError("graphs.json checksum mismatch (manifest corrupted or modified)")
        return cls(root, header, json.loads(graphs_raw), shard_cache_size)

    # -- modules and symbols ---------------------------------------------------

    def summary(self, module: str) -> ModuleSummary:
        s = self._by_node.get(module) or self._by_path.get(module)
        if s is None:
            raise KeyError(f"unknown module {module!r}")
        return s

    def module(self, module: str) -> ModuleShard:
        """Shard for a node ID (``file:...``) or repository-relative path."""
        s = self.summary(module)
        if s.node_id in self._shards:
            self._shards.move_to_end(s.node_id)
            return self._shards[s.node_id]
        rel = f"modules/{shard_name(s.node_id)}"
        raw = (self.root / rel).read_bytes()
        if _sha(raw) != self.header["checksums"].get(rel):
            raise ManifestError(f"{rel} checksum mismatch (manifest corrupted or modified)")
        shard = from_jsonable(ModuleShard, json.loads(raw))
        self._shards[s.node_id] = shard
        if len(self._shards) > self._shard_cache_size:
            self._shards.popitem(last=False)
        return shard

    def symbol(self, symbol_id: str) -> InterfaceSymbol | None:
        if symbol_id not in self._symbol_cache:
            raw = self._symbols.get(symbol_id)
            if raw is None:
                return None
            self._symbol_cache[symbol_id] = from_jsonable(InterfaceSymbol, raw)
        return self._symbol_cache[symbol_id]

    def symbols_in(self, module: str) -> list[InterfaceSymbol]:
        return list(self.module(module).interface.symbols)

    def translation_order(self) -> tuple[tuple[str, ...], ...]:
        return self.module_graph.dependency_order

    def file_record(self, path: str) -> FileRecord | None:
        return next((f for f in self.files if f.path == path), None)

    # -- graph neighbourhoods --------------------------------------------------

    def _bfs(self, graph: str, root: str, depth: int, reverse: bool, max_nodes: int,
             statuses: set[str] | None, kinds: set[str] | None) -> Subgraph:
        fwd, rev = self._adj[graph]
        adj = rev if reverse else fwd
        seen = {root: 0}
        order = [root]
        out_edges: list[GraphEdge] = []
        q = deque([root])
        truncated = False
        while q:
            n = q.popleft()
            if seen[n] >= depth:
                continue
            for e in sorted(adj.get(n, ()), key=lambda e: (e.target, e.source, e.kind, e.status.value)):
                if statuses is not None and e.status.value not in statuses:
                    continue
                if kinds is not None and e.kind not in kinds:
                    continue
                nxt = e.source if reverse else e.target
                if nxt not in seen:
                    if len(order) >= max_nodes:
                        truncated = True
                        continue
                    seen[nxt] = seen[n] + 1
                    order.append(nxt)
                    q.append(nxt)
                out_edges.append(e)
        return Subgraph(root, tuple(order), tuple(out_edges), seen, truncated)

    def dependencies(self, module: str, depth: int = 1, *, statuses: Iterable[str] | None = ("resolved",),
                     kinds: Iterable[str] | None = None, max_nodes: int = 500) -> Subgraph:
        """Modules ``module`` depends on (module graph, outgoing)."""
        node = self.summary(module).node_id
        return self._bfs("module", node, depth, False, max_nodes, set(statuses) if statuses else None,
                         set(kinds) if kinds else None)

    def dependents(self, module: str, depth: int = 1, *, statuses: Iterable[str] | None = ("resolved",),
                   kinds: Iterable[str] | None = None, max_nodes: int = 500) -> Subgraph:
        """Modules that depend on ``module`` (module graph, incoming)."""
        node = self.summary(module).node_id
        return self._bfs("module", node, depth, True, max_nodes, set(statuses) if statuses else None,
                         set(kinds) if kinds else None)

    def call_neighbourhood(self, symbol_id: str, depth: int = 1, *, direction: str = "out",
                           statuses: Iterable[str] | None = None, max_nodes: int = 200) -> Subgraph:
        """Callees (``out``) or callers (``in``) of a function/method/scope."""
        if direction not in ("out", "in"):
            raise ValueError("direction must be 'out' or 'in'")
        return self._bfs("call", symbol_id, depth, direction == "in", max_nodes,
                         set(statuses) if statuses else None, None)

    # -- references ------------------------------------------------------------

    def referencing_modules(self, target_id: str) -> tuple[str, ...]:
        return tuple(self._referenced_by.get(target_id, ()))

    def references_to(self, target_id: str) -> Iterator[tuple[str, ReferenceGroup | CallResolution]]:
        """Reference groups and calls whose resolution targets ``target_id``.
        Reads only the shards of modules listed in the reverse index."""
        for node in self.referencing_modules(target_id):
            shard = self.module(node)
            for g in shard.references:
                if any(t.id == target_id for t in g.resolution.targets):
                    yield node, g
            for c in shard.calls:
                if any(t.id == target_id for t in c.resolution.targets):
                    yield node, c

    def span_of(self, symbol_id: str) -> SourceSpan | None:
        s = self.symbol(symbol_id)
        return s.span if s else None
