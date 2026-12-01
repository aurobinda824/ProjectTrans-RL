"""Versioned, sharded project manifest (Stage 5).

Layout written by :func:`write_manifest` (all JSON compact, keys sorted,
deterministic for a fixed repository and configuration, no absolute paths)::

    <dir>/manifest.json      header, files, module index, module graph,
                             translation order, symbol directory,
                             reverse reference index, shard checksums
    <dir>/graphs.json        call graph and symbol-reference graph
    <dir>/modules/<id>.json  one shard per module: interface, scope tables,
                             imports, grouped references, calls, notes

``manifest.json`` is written last and lists the SHA-256 of every other file;
:class:`~projecttrans_rl.analyzer.store.AnalysisStore` verifies them.

Signatures, docstrings and decorators pass through the context redactor
before they are stored, because the manifest is the artifact exported to
Kaggle; Stage 2/3 JSON outputs (``extract``/``resolve``) are local debugging
artifacts and are not redacted.

All content is static evidence derived from Stages 1-4. Reference records
that resolve to builtins or comprehension/lambda locals are counted but not
stored; identical references in one scope are grouped with a position list.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import __version__
from .ast_models import (
    AssignmentKind,
    ClassInfo,
    ConstructNote,
    FunctionInfo,
    ModuleAST,
    Parameter,
    ParameterKind,
    RepositoryAST,
    SourceSpan,
    TargetKind as AstTargetKind,
    to_jsonable,
)
from .models import FileRecord, SkippedEntry
from .resolution_models import (
    CallResolution,
    DependencyGraph,
    ImportResolution,
    ModuleEntry,
    ModuleGraph,
    ModuleNameEntry,
    ProjectResolution,
    Resolution,
    ResolutionStatus,
    ScopeTable,
)

__all__ = [
    "MANIFEST_SCHEMA_REVISION",
    "MANIFEST_SCHEMA_VERSION",
    "InterfaceSymbol",
    "ManifestData",
    "ManifestError",
    "ModuleInterface",
    "ModuleShard",
    "ModuleSummary",
    "ReferenceGroup",
    "build_manifest",
    "shard_name",
    "write_manifest",
]

MANIFEST_SCHEMA_VERSION = "1"
MANIFEST_SCHEMA_REVISION = 1
MANIFEST_KIND = "projecttrans_rl.project_manifest"
_DROPPED_REFERENCE_STATUSES = (ResolutionStatus.BUILTIN, ResolutionStatus.LOCAL_INNER)


class ManifestError(Exception):
    """Invalid output location, corrupted manifest or integrity failure."""


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class InterfaceSymbol:
    """A module- or class-level symbol with a rendered static signature."""

    symbol_id: str
    name: str
    qualname: str
    kind: str
    """``function``, ``class``, ``method``, ``variable``, ``attribute`` or ``import``."""
    module: str
    path: str
    span: SourceSpan
    signature: str
    visibility: str
    """``public``, ``private`` (leading ``_``) or ``dunder``."""
    exported: bool | None
    """Membership in a static ``__all__``; ``None`` when there is none."""
    parent_id: str | None = None
    docstring: str | None = None
    decorators: tuple[str, ...] = ()
    conditional: bool = False
    targets: tuple[str, ...] = ()
    """For ``import`` symbols: resolved target IDs."""
    status: str | None = None
    """For ``import`` symbols: resolution status."""


@dataclass(frozen=True)
class ModuleInterface:
    node_id: str
    path: str
    module_names: tuple[str, ...]
    ast_status: str
    docstring: str | None
    dunder_all: tuple[str, ...] | None
    symbols: tuple[InterfaceSymbol, ...]
    constructs: tuple[ConstructNote, ...]


@dataclass(frozen=True)
class ReferenceGroup:
    scope_id: str
    dotted: str
    resolution: Resolution
    positions: tuple[tuple[int, int], ...]
    """``(line, column)`` of every occurrence."""


@dataclass(frozen=True)
class ModuleShard:
    node_id: str
    path: str
    interface: ModuleInterface
    scopes: tuple[ScopeTable, ...]
    imports: tuple[ImportResolution, ...]
    references: tuple[ReferenceGroup, ...]
    calls: tuple[CallResolution, ...]
    reference_counts: dict[str, int]
    """Per-status counts of *all* references, including dropped
    builtin/local_inner ones."""


@dataclass(frozen=True)
class ModuleSummary:
    node_id: str
    path: str
    module_names: tuple[str, ...]
    ast_status: str
    sha256: str | None
    shard: str
    is_test: bool


@dataclass(frozen=True)
class ManifestData:
    root_name: str
    analyzer_version: str
    parser_python_version: str
    config_fingerprints: dict[str, str]
    truncated: bool
    files: tuple[FileRecord, ...]
    skipped: tuple[SkippedEntry, ...]
    module_entries: tuple[ModuleEntry, ...]
    module_index: tuple[ModuleNameEntry, ...]
    modules: tuple[ModuleSummary, ...]
    module_graph: ModuleGraph
    symbols: tuple[InterfaceSymbol, ...]
    referenced_by: dict[str, tuple[str, ...]]
    shards: tuple[ModuleShard, ...]
    symbol_graph: DependencyGraph
    call_graph: DependencyGraph
    diagnostics: tuple[Any, ...]
    redactions: dict[str, int] = dataclasses.field(default_factory=dict)


# --------------------------------------------------------------------------
# Signature rendering (static text from AST facts)
# --------------------------------------------------------------------------


def _param(p: Parameter) -> str:
    prefix = {ParameterKind.VAR_POSITIONAL: "*", ParameterKind.VAR_KEYWORD: "**"}.get(p.kind, "")
    out = prefix + p.name
    if p.annotation:
        out += f": {p.annotation}"
    if p.default is not None:
        out += f" = {p.default}" if p.annotation else f"={p.default}"
    return out


def render_function_signature(f: FunctionInfo) -> str:
    parts: list[str] = []
    params = list(f.parameters)
    posonly = [p for p in params if p.kind is ParameterKind.POSITIONAL_ONLY]
    for p in params:
        if p.kind is ParameterKind.KEYWORD_ONLY and not any(q.kind is ParameterKind.VAR_POSITIONAL for q in params):
            if "*" not in parts:
                parts.append("*")
        parts.append(_param(p))
        if posonly and p is posonly[-1]:
            parts.append("/")
    sig = f"{'async ' if f.is_async else ''}def {f.name}({', '.join(parts)})"
    if f.return_annotation:
        sig += f" -> {f.return_annotation}"
    return sig


def render_class_signature(c: ClassInfo) -> str:
    args = list(c.bases) + [f"{k.name}={k.value}" if k.name else f"**{k.value}" for k in c.keywords]
    return f"class {c.name}({', '.join(args)})" if args else f"class {c.name}"


def _visibility(name: str) -> str:
    if name.startswith("__") and name.endswith("__") and len(name) > 4:
        return "dunder"
    return "private" if name.startswith("_") else "public"


def _doc(doc: str | None, limit: int = 300) -> str | None:
    if not doc:
        return None
    first = doc.strip().split("\n\n", 1)[0].strip()
    return first if len(first) <= limit else first[:limit] + "...[truncated]"


# --------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------


def shard_name(node_id: str) -> str:
    return hashlib.sha256(node_id.encode("utf-8")).hexdigest()[:24] + ".json"


def _interface(m: ModuleAST, node_id: str, module_names: tuple[str, ...], imports: tuple[ImportResolution, ...]) -> ModuleInterface:
    exported_set = set(m.dunder_all) if m.dunder_all_status == "static" and m.dunder_all is not None else None

    def exported(name: str, top_level: bool) -> bool | None:
        return (name in exported_set) if (exported_set is not None and top_level) else None

    symbols: list[InterfaceSymbol] = []
    classes = {c.symbol_id: c for c in m.classes}
    module_scope = m.scope_id
    for c in m.classes:
        if c.parent_id != module_scope and c.parent_id not in classes:
            continue  # local classes are not part of the interface
        symbols.append(InterfaceSymbol(
            c.symbol_id, c.name, c.qualname, "class", node_id, m.path, c.span, render_class_signature(c),
            _visibility(c.name), exported(c.name, c.parent_id == module_scope),
            None if c.parent_id == module_scope else c.parent_id, _doc(c.docstring),
            tuple(d.expression for d in c.decorators), c.conditional,
        ))
        seen_attrs: set[str] = set()
        for a in c.attributes:
            if a.receiver.value == "class_body" or a.name in seen_attrs:
                continue
            seen_attrs.add(a.name)
            receiver = "self" if a.receiver.value == "instance" else "cls"
            sig = f"{receiver}.{a.name}" + (f": {a.annotation}" if a.annotation else "")
            symbols.append(InterfaceSymbol(
                f"{c.symbol_id}.{a.name}", a.name, f"{c.qualname}.{a.name}", "attribute", node_id, m.path, a.span,
                sig, _visibility(a.name), None, c.symbol_id,
            ))
    for f in m.functions:
        if f.parent_id != module_scope and f.parent_id not in classes:
            continue  # nested functions are implementation details
        kind = "method" if f.class_id else "function"
        symbols.append(InterfaceSymbol(
            f.symbol_id, f.name, f.qualname, kind, node_id, m.path, f.span, render_function_signature(f),
            _visibility(f.name), exported(f.name, kind == "function"), f.class_id, _doc(f.docstring),
            tuple(d.expression for d in f.decorators), f.conditional,
        ))
    seen: set[tuple[str, str]] = set()
    for a in m.assignments:
        if a.scope_id != module_scope and a.scope_id not in classes:
            continue
        if a.kind not in (AssignmentKind.ASSIGN, AssignmentKind.ANN_ASSIGN):
            continue
        for t in a.targets:
            if t.kind is not AstTargetKind.NAME or not t.name or (a.scope_id, t.name) in seen:
                continue
            seen.add((a.scope_id, t.name))
            sig = t.name + (f": {a.annotation}" if a.annotation else "") + (f" = {a.value}" if a.value is not None else "")
            in_class = a.scope_id != module_scope
            qual = f"{classes[a.scope_id].qualname}.{t.name}" if in_class else t.name
            sid = f"{a.scope_id}.{t.name}" if in_class else f"sym:{m.path}::{t.name}"
            symbols.append(InterfaceSymbol(
                sid, t.name, qual, "attribute" if in_class else "variable", node_id, m.path, a.span, sig,
                _visibility(t.name), exported(t.name, not in_class), a.scope_id if in_class else None,
                conditional=a.conditional,
            ))
    for i in imports:
        if i.scope_id != module_scope or not i.bound_name:
            continue
        stmt = f"from {i.module} import {i.name}" if i.statement_kind == "from" else f"import {i.module}"
        if i.bound_name not in (i.name, i.module):
            stmt += f" as {i.bound_name}"
        symbols.append(InterfaceSymbol(
            f"sym:{m.path}::{i.bound_name}", i.bound_name, i.bound_name, "import", node_id, m.path, i.span, stmt,
            _visibility(i.bound_name), exported(i.bound_name, True), None, conditional=i.conditional,
            targets=tuple(t.id for t in i.resolution.targets), status=i.resolution.status.value,
        ))
    symbols.sort(key=lambda s: (s.span.line, s.span.column, s.kind, s.symbol_id))
    return ModuleInterface(node_id, m.path, module_names, m.status.value, _doc(m.docstring), m.dunder_all,
                           tuple(symbols), m.constructs)


def _group_references(refs) -> tuple[tuple[ReferenceGroup, ...], dict[str, int]]:
    counts: dict[str, int] = {}
    groups: dict[tuple[str, str, str], tuple[Resolution, list[tuple[int, int]]]] = {}
    for r in refs:
        counts[r.resolution.status.value] = counts.get(r.resolution.status.value, 0) + 1
        if r.resolution.status in _DROPPED_REFERENCE_STATUSES:
            continue
        key = (r.scope_id, r.dotted, json.dumps(to_jsonable(r.resolution), sort_keys=True))
        groups.setdefault(key, (r.resolution, []))[1].append((r.span.line, r.span.column))
    out = tuple(
        ReferenceGroup(scope, dotted, res, tuple(sorted(pos)))
        for (scope, dotted, _), (res, pos) in sorted(groups.items(), key=lambda kv: kv[0])
    )
    return out, dict(sorted(counts.items()))


def _redact_symbol(s: InterfaceSymbol, redactor: Any) -> InterfaceSymbol:
    return dataclasses.replace(
        s,
        signature=redactor.redact(s.signature),
        docstring=redactor.redact(s.docstring) if s.docstring else s.docstring,
        decorators=tuple(redactor.redact(d) for d in s.decorators),
    )


def build_manifest(resolution: ProjectResolution, repo: RepositoryAST,
                   redaction_patterns: tuple[str, ...] = ()) -> ManifestData:
    """Combine Stage 1-4 results into manifest data (no I/O). Interface text
    is redacted with the built-in secret patterns plus ``redaction_patterns``."""
    from ..context.redaction import Redactor

    redactor = Redactor(redaction_patterns)
    asts = {m.path: m for m in repo.modules}
    files = {f.path: f for f in repo.scan.files}
    shards: list[ModuleShard] = []
    summaries: list[ModuleSummary] = []
    symbols: list[InterfaceSymbol] = []
    referenced_by: dict[str, set[str]] = {}

    for mr in resolution.modules:
        m = asts[mr.path]
        iface = _interface(m, mr.node_id, mr.module_names, mr.imports)
        iface = dataclasses.replace(
            iface,
            symbols=tuple(_redact_symbol(s, redactor) for s in iface.symbols),
            docstring=redactor.redact(iface.docstring) if iface.docstring else iface.docstring,
        )
        groups, counts = _group_references(mr.references)
        shard = ModuleShard(mr.node_id, mr.path, iface, mr.scopes, mr.imports, groups, mr.calls, counts)
        shards.append(shard)
        rec = files.get(mr.path)
        summaries.append(ModuleSummary(mr.node_id, mr.path, mr.module_names, mr.ast_status,
                                       rec.sha256 if rec else None, shard_name(mr.node_id),
                                       bool(rec and rec.is_test)))
        symbols.extend(iface.symbols)
        for g in groups:
            for t in g.resolution.targets:
                if t.id.startswith(("sym:", "file:", "pkg:")):
                    referenced_by.setdefault(t.id, set()).add(mr.node_id)
        for c in mr.calls:
            for t in c.resolution.targets:
                if t.id.startswith(("sym:", "file:", "pkg:")):
                    referenced_by.setdefault(t.id, set()).add(mr.node_id)

    return ManifestData(
        root_name=resolution.root_name,
        analyzer_version=__version__,
        parser_python_version=resolution.parser_python_version,
        config_fingerprints={
            "scan": resolution.scan_config_fingerprint,
            "ast": resolution.ast_config_fingerprint,
            "resolution": resolution.resolution_config_fingerprint,
        },
        truncated=resolution.truncated,
        files=repo.scan.files,
        skipped=repo.scan.skipped,
        module_entries=resolution.module_entries,
        module_index=resolution.module_index,
        modules=tuple(sorted(summaries, key=lambda s: s.node_id)),
        module_graph=resolution.module_graph,
        symbols=tuple(sorted(symbols, key=lambda s: s.symbol_id)),
        referenced_by={k: tuple(sorted(v)) for k, v in sorted(referenced_by.items())},
        shards=tuple(sorted(shards, key=lambda s: s.node_id)),
        symbol_graph=resolution.symbol_graph,
        call_graph=resolution.call_graph,
        diagnostics=resolution.diagnostics,
        redactions=dict(sorted(redactor.counts.items())),
    )


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def _dumps(obj: Any) -> bytes:
    return (json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def _prepare_dir(out: Path, overwrite: bool) -> None:
    if out.is_symlink():
        raise ManifestError(f"Refusing to write into a symlink: {out}")
    if out.exists():
        if not out.is_dir():
            raise ManifestError(f"Output path exists and is not a directory: {out}")
        entries = set(os.listdir(out))
        if entries:
            is_manifest = "manifest.json" in entries and entries <= {"manifest.json", "graphs.json", "modules"}
            if not is_manifest:
                raise ManifestError(f"Refusing to write into non-empty directory that is not a manifest: {out}")
            if not overwrite:
                raise ManifestError(f"Manifest already exists at {out}; use --overwrite (overwrite=True) to replace it")
            # Remove only files this module writes.
            (out / "manifest.json").unlink()
            if (out / "graphs.json").exists():
                (out / "graphs.json").unlink()
            mod_dir = out / "modules"
            if mod_dir.is_dir() and not mod_dir.is_symlink():
                for f in os.listdir(mod_dir):
                    if f.endswith(".json"):
                        (mod_dir / f).unlink()
                mod_dir.rmdir()
    out.mkdir(parents=True, exist_ok=True)


def write_manifest(data: ManifestData, out_dir: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
    """Write ``data`` to ``out_dir``. Refuses non-manifest, non-empty
    directories; replaces an existing manifest only with ``overwrite``."""
    out = Path(out_dir)
    _prepare_dir(out, overwrite)
    (out / "modules").mkdir()
    checksums: dict[str, str] = {}
    for shard in data.shards:
        raw = _dumps(shard)
        name = shard_name(shard.node_id)
        (out / "modules" / name).write_bytes(raw)
        checksums[f"modules/{name}"] = hashlib.sha256(raw).hexdigest()
    graphs = _dumps({"symbol_graph": data.symbol_graph, "call_graph": data.call_graph})
    (out / "graphs.json").write_bytes(graphs)
    checksums["graphs.json"] = hashlib.sha256(graphs).hexdigest()

    header = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "schema_revision": MANIFEST_SCHEMA_REVISION,
        "kind": MANIFEST_KIND,
        "evidence": "static_analysis_not_runtime_truth",
        "root_name": data.root_name,
        "analyzer_version": data.analyzer_version,
        "parser_python_version": data.parser_python_version,
        "config_fingerprints": data.config_fingerprints,
        "truncated": data.truncated,
        "files": data.files,
        "skipped": data.skipped,
        "module_entries": data.module_entries,
        "module_index": data.module_index,
        "modules": data.modules,
        "module_graph": data.module_graph,
        "symbols": data.symbols,
        "referenced_by": data.referenced_by,
        "diagnostics": [d.to_dict() for d in data.diagnostics],
        "redactions": data.redactions,
        "checksums": dict(sorted(checksums.items())),
    }
    (out / "manifest.json").write_bytes(_dumps(header))
    return out
