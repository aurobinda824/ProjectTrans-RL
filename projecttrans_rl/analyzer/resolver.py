"""Static import, name, attribute and call resolution plus dependency graphs
(Stage 3).

Inputs are Stage 1/2 facts only (``RepositoryAST``). Nothing is imported or
executed. Rules, in brief:

* **Names** follow LEGB scoping: a name bound anywhere in a function is local
  to it; class scopes are invisible to nested scopes; ``global``/``nonlocal``
  redirect lookup; then module scope, then builtins.
* A symbol with several definition sites resolves to *all* of them
  (``ambiguous``) unless they agree on one target or are plain variable
  assignments of the same symbol.
* **Imports** resolve through :class:`ModuleIndex`; ``from M import n``
  prefers a binding in ``M`` over a submodule ``M.n`` (CPython semantics);
  re-export chains are followed up to ``max_reexport_depth``.
* **Wildcard imports** never invent names: expansion uses a static
  ``__all__`` or the target's public module-level bindings; anything else is
  ``ambiguous``/``partial``.
* **Attributes** are followed through modules, classes (approximate,
  depth-first MRO over internally resolved bases) and ``self``/``cls``
  receivers (tagged ``receiver_assumed``). Other receivers are not inferred.
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import sys
from dataclasses import dataclass

from .. import __version__
from ..config.schema import ResolutionConfig, config_fingerprint
from ..diagnostics import Diagnostic, Severity
from .ast_models import (
    BindingKind,
    ClassInfo,
    ExtractionStatus,
    FunctionInfo,
    ImportInfo,
    ImportKind,
    MethodKind,
    ModuleAST,
    NameBinding,
    RepositoryAST,
    SourceSpan,
)
from .graph_algorithms import condensation_order, strongly_connected_components
from .module_index import ModuleIndex
from .resolution_models import (
    MODULE_KINDS,
    CallResolution,
    DependencyGraph,
    EdgeLocation,
    GraphEdge,
    GraphNode,
    ImportResolution,
    ModuleEntry,
    ModuleGraph,
    ModuleResolution,
    ProjectResolution,
    ReferenceResolution,
    Resolution,
    ResolutionStatus,
    Target,
    TargetKind,
)
from .symbols import ModuleSymbols, build_module_symbols

__all__ = ["resolve_project"]

S = ResolutionStatus
_BUILTINS = frozenset(dir(builtins))
_IMPLICIT_NAMES = frozenset(
    {"__name__", "__file__", "__doc__", "__package__", "__spec__", "__loader__", "__path__",
     "__builtins__", "__annotations__", "__dict__", "__qualname__", "__module__", "__class__"}
)
_STDLIB = frozenset(getattr(sys, "stdlib_module_names", ()))
_DYNAMIC_IMPORT_CALLEES = frozenset({"importlib.import_module", "__import__", "importlib.__import__"})
_VALUE_KINDS_VARIABLE = frozenset(
    {BindingKind.ASSIGNMENT, BindingKind.ANNOTATION, BindingKind.AUG_ASSIGNMENT, BindingKind.NAMED_EXPR,
     BindingKind.FOR_TARGET, BindingKind.WITH_TARGET, BindingKind.EXCEPT_TARGET, BindingKind.MATCH_CAPTURE,
     BindingKind.TYPE_ALIAS}
)


def _res(status: ResolutionStatus, *targets: Target, evidence=(), reason=None, suffix=None) -> Resolution:
    return Resolution(status, tuple(sorted(set(targets))), tuple(sorted(set(evidence))), reason, suffix)


def _unresolved(reason: str, *evidence: str) -> Resolution:
    return _res(S.UNRESOLVED, evidence=evidence, reason=reason)


def _combine(results: list[Resolution], evidence: tuple[str, ...] = ()) -> Resolution:
    """Merge the resolutions of several definition sites."""
    if not results:
        return _unresolved("no value-bearing definition")
    if len(results) == 1:
        return results[0].with_evidence(*evidence)
    targets = {t for r in results for t in r.targets}
    statuses = {r.status for r in results}
    ev = set(evidence) | {e for r in results for e in r.evidence}
    if statuses == {S.RESOLVED} and len(targets) == 1:
        return _res(S.RESOLVED, *targets, evidence=ev)
    if statuses == {S.RESOLVED} and len({t.id for t in targets}) == 1 and all(
        t.kind in (TargetKind.VARIABLE, TargetKind.PARAMETER, TargetKind.ATTRIBUTE) for t in targets
    ):
        # Same symbol assigned several times (e.g. a parameter later rebound).
        kind = TargetKind.PARAMETER if all(t.kind is TargetKind.PARAMETER for t in targets) else (
            TargetKind.ATTRIBUTE if any(t.kind is TargetKind.ATTRIBUTE for t in targets) else TargetKind.VARIABLE)
        return _res(S.RESOLVED, Target(next(iter(targets)).id, kind), evidence=ev | {"rebound"})
    reasons = sorted({r.reason for r in results if r.reason})
    return _res(S.AMBIGUOUS, *targets, evidence=ev | {"multiple_definitions"},
                reason="; ".join(reasons) or "several possible definitions")


@dataclass(frozen=True)
class _Mro:
    entries: tuple[str, ...]
    status: str
    """``complete``, ``incomplete`` (contains opaque bases), ``inconsistent``
    (CPython would raise TypeError) or ``cyclic``."""
    reason: str | None


def _c3_merge(seqs: list[list[str]]) -> list[str] | None:
    """CPython's C3 merge; ``None`` when no consistent order exists."""
    seqs = [list(s) for s in seqs if s]
    out: list[str] = []
    while seqs:
        for seq in seqs:
            head = seq[0]
            if not any(head in other[1:] for other in seqs):
                break
        else:
            return None
        out.append(head)
        seqs = [[x for x in seq if x != head] for seq in seqs]
        seqs = [seq for seq in seqs if seq]
    return out


@dataclass
class _ModuleCtx:
    ast: ModuleAST
    symbols: ModuleSymbols
    node_id: str | None
    functions: dict[str, FunctionInfo]
    classes: dict[str, ClassInfo]
    imports: dict[str, ImportInfo]
    dynamic_hook: bool


class _Resolver:
    def __init__(self, repo: RepositoryAST, config: ResolutionConfig) -> None:
        self.repo = repo
        self.cfg = config
        self.index = ModuleIndex(repo.scan)
        self.diagnostics: list[Diagnostic] = []
        self.ctx: dict[str, _ModuleCtx] = {}
        self.class_owner: dict[str, str] = {}
        self.function_owner: dict[str, str] = {}
        for m in repo.modules:
            symbols = build_module_symbols(m)
            self.diagnostics.extend(symbols.diagnostics)
            ctx = _ModuleCtx(
                ast=m,
                symbols=symbols,
                node_id=self.index.node_of_file(m.path),
                functions={f.symbol_id: f for f in m.functions},
                classes={c.symbol_id: c for c in m.classes},
                imports={i.import_id: i for i in m.imports},
                dynamic_hook=any(c.code == "dynamic_attribute_hook" and c.scope_id == m.scope_id for c in m.constructs),
            )
            self.ctx[m.path] = ctx
            for cid in ctx.classes:
                self.class_owner[cid] = m.path
            for fid in ctx.functions:
                self.function_owner[fid] = m.path
            if m.status is not ExtractionStatus.OK:
                self.diagnostics.append(Diagnostic(m.path, "module_not_analyzed", Severity.INFO,
                    f"AST status is {m.status.value}; its symbols are unknown and references into it stay unresolved."))
        self._symbol_memo: dict[tuple[str, str, str], Resolution] = {}
        self._active: set[tuple] = set()
        self._mro_memo: dict[str, _Mro] = {}
        self._mro_active: set[str] = set()
        self._subclass_index: dict[str, list[str]] | None = None

    # ------------------------------------------------------------------
    # Modules and imports
    # ------------------------------------------------------------------

    @staticmethod
    def module_target(entry: ModuleEntry) -> Target:
        return Target(entry.node_id, entry.kind)

    def resolve_absolute_module(self, name: str) -> Resolution:
        entries = self.index.lookup(name)
        if len(entries) == 1:
            ev = ("shadows_stdlib",) if name.split(".")[0] in _STDLIB else ()
            return _res(S.RESOLVED, self.module_target(entries[0]), evidence=ev)
        if len(entries) > 1:
            return _res(S.AMBIGUOUS, *(self.module_target(e) for e in entries), evidence=("ambiguous_module_name",),
                        reason=f"module {name!r} is provided by several files/source roots")
        if self.index.has_top_level(name):
            return _unresolved(f"{name!r} not found inside repository package {name.split('.')[0]!r}", "internal_package")
        top = name.split(".")[0]
        return _res(S.EXTERNAL, Target(f"external:{name}", TargetKind.EXTERNAL_MODULE),
                    evidence=("stdlib" if top in _STDLIB else "third_party_or_missing",))

    def resolve_from_module(self, path: str, imp: ImportInfo) -> Resolution:
        if imp.level == 0:
            return self.resolve_absolute_module(imp.module or "")
        look = self.index.resolve_relative(path, imp.level, imp.module)
        if look.entry is None:
            return _unresolved(look.reason or "relative import target not found", "relative")
        return _res(S.RESOLVED, self.module_target(look.entry), evidence=("relative",))

    def resolve_import_binding(self, path: str, b: NameBinding) -> Resolution:
        imp = self.ctx[path].imports.get(b.import_id or "")
        if imp is None or b.imported_name is None:
            return _unresolved("import record missing")
        if imp.kind is ImportKind.IMPORT:
            alias = next((n.asname for n in imp.names if n.name == b.imported_name), None)
            module = b.imported_name if alias else b.imported_name.split(".")[0]
            return self.resolve_absolute_module(module)
        mod = self.resolve_from_module(path, imp)
        if mod.status is S.EXTERNAL:
            ext = mod.targets[0].id
            return _res(S.EXTERNAL, Target(f"{ext}.{b.imported_name}", TargetKind.EXTERNAL_NAME), evidence=mod.evidence)
        if mod.single is None:
            return Resolution(mod.status, (), mod.evidence, mod.reason or "imported-from module not resolved",
                              b.imported_name)
        entry = self.index.entry(mod.single.id)
        assert entry is not None
        if entry.path == path:
            # `from . import x` inside a package's own __init__: x is a submodule.
            sub = self.index.submodule(entry, b.imported_name)
            if sub is not None:
                return _res(S.RESOLVED, self.module_target(sub), evidence=tuple(mod.evidence) + ("self_package_submodule",))
        return self.module_member(entry, b.imported_name, from_import=True).with_evidence(*mod.evidence)

    # ------------------------------------------------------------------
    # Module members, wildcard expansion
    # ------------------------------------------------------------------

    def module_member(self, entry: ModuleEntry, name: str, *, from_import: bool = False) -> Resolution:
        key = ("member", entry.node_id, name)
        if key in self._active:
            return _unresolved(f"cyclic re-export of {name!r} with no concrete definition", "reexport_cycle")
        if len(self._active) > self.cfg.max_reexport_depth:
            return _unresolved("re-export chain too long", "depth_limit")
        self._active.add(key)
        try:
            return self._module_member(entry, name, from_import)
        finally:
            self._active.discard(key)

    def _module_member(self, entry: ModuleEntry, name: str, from_import: bool) -> Resolution:
        ctx = self.ctx.get(entry.path) if entry.kind is not TargetKind.NAMESPACE_PACKAGE else None
        sub = self.index.submodule(entry, name)
        if ctx is not None and ctx.ast.status is ExtractionStatus.OK:
            scope = ctx.ast.scope_id
            if ctx.symbols.has(scope, name):
                r = self.resolve_symbol(entry.path, scope, name)
                if r.status is S.UNRESOLVED and sub is not None:
                    # e.g. `from . import models` in pkg/__init__.py: the
                    # attribute lookup fails and CPython imports the submodule.
                    return _res(S.RESOLVED, self.module_target(sub), evidence=("submodule_fallback",))
                ev = ["shadows_submodule"] if sub is not None else []
                if any(b.kind is BindingKind.IMPORT for b, _ in ctx.symbols.definitions(scope, name)):
                    ev.append("reexport")
                return self.wildcard_overlap(entry.path, scope, name, r.with_evidence(*ev))
        if sub is not None:
            return _res(S.RESOLVED, self.module_target(sub), evidence=() if from_import else ("submodule_attribute",))
        if ctx is not None and ctx.ast.status is not ExtractionStatus.OK:
            return _unresolved(f"target module {entry.path} not analyzed ({ctx.ast.status.value})", "target_not_analyzed")
        if ctx is not None:
            w = self.from_wildcards(entry.path, ctx.ast.scope_id, name)
            if w is not None:
                return w
            if ctx.dynamic_hook:
                return _res(S.DYNAMIC, evidence=("module_getattr",), reason=f"{entry.path} defines __getattr__")
        return _unresolved(f"{name!r} is not defined in {entry.path}")

    def exported_names(self, path: str) -> tuple[set[str] | None, bool]:
        """Names a wildcard import of ``path`` binds, and whether that set is
        complete. ``None`` means unknown."""
        ctx = self.ctx.get(path)
        if ctx is None or ctx.ast.status is not ExtractionStatus.OK:
            return None, False
        if ctx.ast.dunder_all_status == "static":
            return set(ctx.ast.dunder_all or ()), True
        if ctx.ast.dunder_all_status == "dynamic":
            return None, False
        scope = ctx.ast.scope_id
        names = {n for n in ctx.symbols.names(scope) if not n.startswith("_")}
        complete = not ctx.symbols.wildcard_bindings(scope) and not any(
            c.code == "dynamic_namespace" for c in ctx.ast.constructs
        )
        return names, complete

    def wildcard_sources(self, path: str, scope: str, name: str) -> tuple[list[Resolution], list[str], list[str]]:
        """For each wildcard import in ``scope``: definitions of ``name`` it is
        known to provide, plus modules whose export lists are unknown or
        incomplete (``possible_origins``) and human-readable notes."""
        ctx = self.ctx[path]
        found: list[Resolution] = []
        origins: list[str] = []
        notes: list[str] = []
        for b in ctx.symbols.wildcard_bindings(scope):
            imp = ctx.imports.get(b.import_id or "")
            if imp is None:
                continue
            written = f"{'.' * imp.level}{imp.module or ''}"
            mod = self.resolve_from_module(path, imp)
            if mod.status is S.EXTERNAL:
                origins.append(mod.targets[0].id)
                notes.append(f"external wildcard from {written} (exports not inspected)")
                continue
            if mod.single is None or mod.single.kind not in MODULE_KINDS:
                origins.append(f"unresolved:{written}")
                notes.append(f"wildcard from {written} ({mod.status.value})")
                continue
            entry = self.index.entry(mod.single.id)
            assert entry is not None
            exported, complete = self.exported_names(entry.path)
            if exported is not None and name in exported:
                found.append(self.module_member(entry, name).with_evidence("wildcard_import"))
            elif exported is None or not complete:
                origins.append(entry.node_id)
                notes.append(f"wildcard from {entry.path} has an unknown or incomplete export list")
        return found, sorted(set(origins)), sorted(set(notes))

    def from_wildcards(self, path: str, scope: str, name: str) -> Resolution | None:
        """Resolve an otherwise unbound ``name`` through wildcard imports.

        ``None``: no wildcard imports in scope. Never invents a definition:

        * known in exactly one source, no unknown sources -> that resolution;
        * provided by several sources with different targets ->
          ``ambiguous`` + ``wildcard_collision`` (later import wins at runtime);
        * only unknown sources -> ``unresolved`` + ``wildcard_origin_unknown``
          with ``possible_origins`` (origin unknown is not ambiguity);
        * known candidates plus unknown sources -> ``ambiguous`` with both.
        """
        if not self.ctx[path].symbols.wildcard_bindings(scope):
            return None
        found, origins, notes = self.wildcard_sources(path, scope, name)
        if found and not origins:
            r = _combine(found)
            if r.status is S.AMBIGUOUS:
                r = r.with_evidence("wildcard_collision")
            return r
        if origins and not found:
            return Resolution(S.UNRESOLVED, (), ("wildcard_import", "wildcard_origin_unknown"),
                              f"{name!r} is not bound statically; it may come from: " + "; ".join(notes),
                              None, tuple(origins))
        if origins and found:
            targets = tuple(sorted({t for r in found for t in r.targets}))
            return Resolution(S.AMBIGUOUS, targets, ("wildcard_import", "wildcard_origin_unknown"),
                              f"{name!r} may also come from: " + "; ".join(notes), None, tuple(origins))
        return None

    def wildcard_overlap(self, path: str, scope: str, name: str, explicit: Resolution) -> Resolution:
        """An explicit module-level binding may be overwritten by a wildcard
        import that also provides the name (flow-insensitive)."""
        if not self.ctx[path].symbols.wildcard_bindings(scope):
            return explicit
        found, origins, _ = self.wildcard_sources(path, scope, name)
        extra = {t for r in found for t in r.targets} - set(explicit.targets)
        if extra:
            return _res(S.AMBIGUOUS, *explicit.targets, *extra,
                        evidence=set(explicit.evidence) | {"wildcard_collision"},
                        reason=f"{name!r} is bound explicitly and also provided by a wildcard import")
        if origins:
            return dataclasses.replace(explicit.with_evidence("may_be_shadowed_by_wildcard"),
                                       possible_origins=tuple(origins))
        return explicit

    # ------------------------------------------------------------------
    # Symbols and names
    # ------------------------------------------------------------------

    def binding_value(self, path: str, scope: str, b: NameBinding) -> Resolution | None:
        sym = self.ctx[path].symbols
        if b.kind is BindingKind.DELETE:
            return None
        if b.kind is BindingKind.FUNCTION:
            kind = TargetKind.METHOD if sym.kind(scope) == "class" else TargetKind.FUNCTION
            return _res(S.RESOLVED, Target(b.definition_id or sym.symbol_id(scope, b.name), kind))
        if b.kind is BindingKind.CLASS:
            return _res(S.RESOLVED, Target(b.definition_id or sym.symbol_id(scope, b.name), TargetKind.CLASS))
        if b.kind is BindingKind.IMPORT:
            return self.resolve_import_binding(path, b)
        if b.kind is BindingKind.PARAMETER:
            return _res(S.RESOLVED, Target(sym.symbol_id(scope, b.name), TargetKind.PARAMETER))
        kind = TargetKind.ATTRIBUTE if sym.kind(scope) == "class" else TargetKind.VARIABLE
        return _res(S.RESOLVED, Target(sym.symbol_id(scope, b.name), kind))

    def resolve_symbol(self, path: str, scope: str, name: str) -> Resolution:
        key = (path, scope, name)
        if key in self._symbol_memo:
            return self._symbol_memo[key]
        if key in self._active:
            return _unresolved(f"cyclic definition of {name!r} with no concrete definition", "reexport_cycle")
        self._active.add(key)
        try:
            defs = self.ctx[path].symbols.definitions(scope, name)
            results = []
            ev: set[str] = set()
            for b, declared in defs:
                r = self.binding_value(path, scope, b)
                if r is None:
                    continue
                if b.conditional:
                    r = r.with_evidence("conditional")
                if declared != scope:
                    ev.add("declared_global" if scope == self.ctx[path].symbols.module_scope_id else "declared_nonlocal")
                results.append(r)
            if any(b.kind is BindingKind.DELETE for b, _ in defs):
                ev.add("deleted_somewhere")
            out = _combine(results, tuple(ev))
        finally:
            self._active.discard(key)
        self._symbol_memo[key] = out
        return out

    def lookup_scopes(self, path: str, scope: str, name: str) -> list[tuple[str, str]]:
        sym = self.ctx[path].symbols
        if sym.is_global(scope, name):
            return [(sym.module_scope_id, "global")]
        ancestors = sym.ancestors(scope)
        if sym.is_nonlocal(scope, name):
            return [(s, "enclosing") for s in ancestors if sym.kind(s) == "function"]
        out = [(scope, "local")]
        for s in ancestors:
            if sym.kind(s) == "class":
                continue
            out.append((s, "global" if s == sym.module_scope_id else "enclosing"))
        return out

    def resolve_name(self, path: str, scope: str, name: str, inner_bound: bool = False) -> tuple[Resolution, str | None]:
        """Returns the resolution and the scope that owns the binding."""
        if inner_bound:
            return _res(S.LOCAL_INNER, reason="bound by an enclosing comprehension or lambda"), None
        ctx = self.ctx[path]
        for s, level in self.lookup_scopes(path, scope, name):
            if ctx.symbols.has(s, name):
                r = self.resolve_symbol(path, s, name).with_evidence(level)
                if s == ctx.ast.scope_id:
                    r = self.wildcard_overlap(path, s, name, r)
                return r, s
        if name in _BUILTINS:
            return _res(S.BUILTIN, Target(f"builtin:{name}", TargetKind.BUILTIN)), None
        if name in _IMPLICIT_NAMES:
            return _res(S.BUILTIN, Target(f"builtin:{name}", TargetKind.BUILTIN), evidence=("implicit_name",)), None
        w = self.from_wildcards(path, ctx.ast.scope_id, name)
        if w is not None:
            return w, ctx.ast.scope_id
        return _unresolved(f"name {name!r} is not bound in any enclosing scope", "unbound_name"), None

    # ------------------------------------------------------------------
    # Classes and attribute chains
    # ------------------------------------------------------------------

    def class_bases(self, class_id: str) -> list[Resolution]:
        path = self.class_owner[class_id]
        info = self.ctx[path].classes[class_id]
        out = []
        for text in info.bases:
            try:
                expr = ast.parse(text, mode="eval").body
            except SyntaxError:
                out.append(_unresolved(f"base {text!r} not parseable (truncated?)"))
                continue
            ev = []
            if isinstance(expr, ast.Subscript):
                expr, ev = expr.value, ["subscripted_base"]
            dotted = ast.unparse(expr) if isinstance(expr, (ast.Name, ast.Attribute)) else None
            if dotted is None or any(not p.isidentifier() for p in dotted.split(".")):
                out.append(_unresolved(f"base {text!r} is not a static name", "dynamic_base"))
                continue
            out.append(self.resolve_dotted(path, info.parent_id, dotted).with_evidence(*ev))
        return out

    # -- C3 method resolution order ------------------------------------------

    def mro(self, class_id: str) -> "_Mro":
        """C3 linearization of an internal class (CPython's algorithm).

        Bases that are not a single internal class (external, builtin other
        than ``object``, unresolved, ambiguous, dynamic) become *opaque*
        entries ``L(X) = [X]``: their own ancestors are unknown, so anything
        found after the first opaque entry is not certain.
        """
        if class_id in self._mro_memo:
            return self._mro_memo[class_id]
        if class_id in self._mro_active:
            return _Mro((), "cyclic", "class inherits from itself (directly or indirectly)")
        self._mro_active.add(class_id)
        try:
            out = self._compute_mro(class_id)
        finally:
            self._mro_active.discard(class_id)
        self._mro_memo[class_id] = out
        return out

    def _compute_mro(self, class_id: str) -> "_Mro":
        info = self.ctx[self.class_owner[class_id]].classes[class_id]
        base_ids: list[str] = []
        seqs: list[list[str]] = []
        incomplete = False
        for text, base in zip(info.bases, self.class_bases(class_id)):
            t = base.single
            if t is not None and t.kind is TargetKind.CLASS and t.id in self.class_owner:
                sub = self.mro(t.id)
                if sub.status in ("inconsistent", "cyclic"):
                    return _Mro((), sub.status, f"base {text!r}: {sub.reason}")
                incomplete = incomplete or sub.status == "incomplete"
                base_ids.append(t.id)
                seqs.append(list(sub.entries))
            elif base.status is S.BUILTIN and t is not None and t.id == "builtin:object":
                continue  # implicit at the end of every MRO
            else:
                opaque = f"opaque:{t.id}" if t is not None else f"opaque:{class_id}:{text}"
                incomplete = True
                base_ids.append(opaque)
                seqs.append([opaque])
        if len(set(base_ids)) != len(base_ids):
            return _Mro((), "inconsistent", "duplicate base class (TypeError in CPython)")
        merged = _c3_merge(seqs + [list(base_ids)])
        if merged is None:
            return _Mro((), "inconsistent", "no consistent C3 linearization exists (TypeError in CPython)")
        return _Mro(tuple([class_id] + merged), "incomplete" if incomplete else "complete", None)

    def own_member(self, class_id: str, attr: str) -> Resolution | None:
        path = self.class_owner[class_id]
        ctx = self.ctx[path]
        if ctx.symbols.has(class_id, attr):
            return self.resolve_symbol(path, class_id, attr)
        inst = [a for a in ctx.classes[class_id].attributes if a.name == attr and a.receiver.value != "class_body"]
        if inst:
            return _res(S.RESOLVED, Target(f"{class_id}.{attr}", TargetKind.ATTRIBUTE),
                        evidence=("instance_attribute",) if any(a.receiver.value == "instance" for a in inst) else ("class_attribute",))
        return None

    def class_member(self, class_id: str, attr: str) -> Resolution:
        """Look ``attr`` up on an internal class following its C3 MRO."""
        info = self.ctx[self.class_owner[class_id]].classes[class_id]
        mro = self.mro(class_id)
        if mro.status in ("inconsistent", "cyclic"):
            return _unresolved(f"{info.qualname}: {mro.reason}", "inconsistent_mro")
        opaque_seen: list[str] = []
        for entry in mro.entries:
            if entry.startswith("opaque:"):
                opaque_seen.append(entry[len("opaque:"):])
                continue
            found = self.own_member(entry, attr)
            if found is None:
                continue
            if entry != class_id:
                found = found.with_evidence("inherited", "c3_mro")
            if opaque_seen:
                return dataclasses.replace(
                    found.with_evidence("unknown_base_precedes"),
                    status=S.AMBIGUOUS,
                    reason=f"{attr!r} found on {entry}, but an earlier unresolved/external base "
                           f"({', '.join(opaque_seen)}) may define it first",
                )
            return found
        hooks = [e for e in mro.entries if not e.startswith("opaque:") and any(
            f.name in ("__getattr__", "__getattribute__") and f.class_id == e
            for f in self.ctx[self.class_owner[e]].functions.values())]
        if hooks:
            return _res(S.DYNAMIC, evidence=("class_getattr",), reason=f"{hooks[0]} defines __getattr__/__getattribute__")
        if opaque_seen:
            return _unresolved(f"{attr!r} not found on {info.qualname}; may be inherited from an unresolved/external base",
                               "unknown_base")
        return _unresolved(f"{attr!r} is not defined on {info.qualname}")

    def subclasses(self, class_id: str) -> list[str]:
        if self._subclass_index is None:
            index: dict[str, list[str]] = {}
            for cid in sorted(self.class_owner):
                for entry in self.mro(cid).entries[1:]:
                    index.setdefault(entry, []).append(cid)
            self._subclass_index = index
        return self._subclass_index.get(class_id, [])

    def receiver_member(self, class_id: str, attr: str) -> Resolution:
        """``self.attr`` / ``cls.attr``: the receiver may be any subclass, so
        methods overridden by internal subclasses make the call ambiguous."""
        base = self.class_member(class_id, attr)
        callable_kinds = (TargetKind.METHOD, TargetKind.FUNCTION, TargetKind.CLASS)
        if base.status is not S.RESOLVED or not all(t.kind in callable_kinds for t in base.targets):
            return base
        overrides: set[Target] = set()
        for sub in self.subclasses(class_id):
            r = self.class_member(sub, attr)
            if r.status in (S.RESOLVED, S.AMBIGUOUS):
                overrides.update(t for t in r.targets if t.kind in callable_kinds and t not in base.targets)
        if not overrides:
            return base
        return _res(S.AMBIGUOUS, *base.targets, *overrides, evidence=set(base.evidence) | {"overridden_in_subclass"},
                    reason=f"{attr!r} is overridden in internal subclasses; dispatch depends on the runtime receiver")

    def receiver_class(self, path: str, owner_scope: str | None, name: str) -> tuple[str, str] | None:
        """If ``name`` is the receiver parameter of a method, return
        (class_id, evidence)."""
        if owner_scope is None:
            return None
        ctx = self.ctx[path]
        fn = ctx.functions.get(owner_scope)
        if fn is None or fn.class_id is None or fn.method_kind is MethodKind.STATIC:
            return None
        positional = [p for p in fn.parameters if p.kind.value in ("positional_only", "positional_or_keyword")]
        if not positional or positional[0].name != name:
            return None
        defs = ctx.symbols.definitions(owner_scope, name)
        if any(b.kind is not BindingKind.PARAMETER for b, _ in defs):
            return None  # receiver rebound
        return fn.class_id, ("receiver_assumed_cls" if fn.method_kind is MethodKind.CLASS else "receiver_assumed")

    def resolve_dotted(self, path: str, scope: str, dotted: str, inner_bound: bool = False) -> Resolution:
        parts = dotted.split(".")
        cur, owner = self.resolve_name(path, scope, parts[0], inner_bound)
        evidence: set[str] = set()
        recv = self.receiver_class(path, owner, parts[0]) if len(parts) > 1 else None
        i = 1
        if recv is not None:
            evidence.add(recv[1])
            cur = self.receiver_member(recv[0], parts[1])
            evidence.update(cur.evidence)
            i = 2
        while i < len(parts):
            t = cur.single
            if t is None and cur.status is S.EXTERNAL and len(cur.targets) == 1:
                t = cur.targets[0]
            if t is None:
                break
            if t.kind in MODULE_KINDS:
                entry = self.index.entry(t.id)
                if entry is None:
                    break
                cur = self.module_member(entry, parts[i])
            elif t.kind is TargetKind.CLASS and t.id in self.class_owner:
                cur = self.class_member(t.id, parts[i])
            elif t.kind in (TargetKind.EXTERNAL_MODULE, TargetKind.EXTERNAL_NAME):
                ext = f"{t.id}.{'.'.join(parts[i:])}"
                return _res(S.EXTERNAL, Target(ext, TargetKind.EXTERNAL_NAME), evidence=set(cur.evidence) | evidence)
            else:
                break
            evidence.update(cur.evidence)
            i += 1
        cur = cur.with_evidence(*evidence)
        if i < len(parts):
            suffix = ".".join(parts[i:])
            if cur.status is S.RESOLVED:
                return Resolution(S.PARTIAL, cur.targets, cur.evidence,
                                  f"attribute chain cannot be followed from a {cur.targets[0].kind.value}", suffix)
            if cur.status is S.BUILTIN:
                return Resolution(S.BUILTIN, cur.targets, cur.evidence, None, suffix)
            return Resolution(cur.status, cur.targets, cur.evidence, cur.reason, suffix)
        return cur

    # ------------------------------------------------------------------
    # Per-module passes
    # ------------------------------------------------------------------

    def module_imports(self, path: str) -> list[ImportResolution]:
        ctx = self.ctx[path]
        out = []
        for imp in ctx.ast.imports:
            written = ("." * imp.level) + (imp.module or "")
            mod_res = (self.resolve_from_module(path, imp) if imp.kind is ImportKind.FROM else None)
            for n in imp.names:
                if imp.kind is ImportKind.IMPORT:
                    module_res = self.resolve_absolute_module(n.name)
                    bound = n.asname or n.name.split(".")[0]
                    b = NameBinding(bound, BindingKind.IMPORT, imp.scope_id, imp.span, imp.guards, imp.conditional,
                                    import_id=imp.import_id, imported_name=n.name)
                    res = self.resolve_import_binding(path, b)
                    out.append(ImportResolution(imp.import_id, imp.scope_id, imp.span, "import", n.name, None, bound,
                                                module_res, res, imp.guards, imp.conditional))
                    continue
                assert mod_res is not None
                if n.name == "*":
                    res = self._wildcard_summary(mod_res)
                    out.append(ImportResolution(imp.import_id, imp.scope_id, imp.span, "from", written, "*", None,
                                                mod_res, res, imp.guards, imp.conditional))
                    continue
                bound = n.asname or n.name
                b = NameBinding(bound, BindingKind.IMPORT, imp.scope_id, imp.span, imp.guards, imp.conditional,
                                import_id=imp.import_id, imported_name=n.name)
                res = self.resolve_import_binding(path, b)
                out.append(ImportResolution(imp.import_id, imp.scope_id, imp.span, "from", written, n.name, bound,
                                            mod_res, res, imp.guards, imp.conditional))
        return out

    def _wildcard_summary(self, mod_res: Resolution) -> Resolution:
        t = mod_res.single
        if t is None or t.kind not in MODULE_KINDS:
            return Resolution(mod_res.status, mod_res.targets, tuple(sorted(set(mod_res.evidence) | {"wildcard_import"})),
                              "wildcard import: bound names unknown", None)
        entry = self.index.entry(t.id)
        names, complete = self.exported_names(entry.path) if entry else (None, False)
        if names is None:
            return _res(S.PARTIAL, t, evidence=("wildcard_import", "unknown_exports"), reason="exported names unknown")
        ev = ("wildcard_import", "__all__" if self.ctx[entry.path].ast.dunder_all_status == "static" else "public_names")
        if not complete:
            return _res(S.PARTIAL, t, evidence=ev + ("incomplete_exports",), reason="export list may be incomplete")
        return _res(S.RESOLVED, t, evidence=ev, reason="binds: " + ", ".join(sorted(names)) if names else "binds no names")

    def module_references(self, path: str) -> list[ReferenceResolution]:
        ctx = self.ctx[path]
        return [
            ReferenceResolution(r.scope_id, r.dotted, r.span, self.resolve_dotted(path, r.scope_id, r.dotted, r.inner_bound))
            for r in ctx.ast.references
        ]

    def module_calls(self, path: str) -> list[CallResolution]:
        ctx = self.ctx[path]
        inner = {(r.scope_id, r.span.line, r.span.column, r.dotted): r.inner_bound for r in ctx.ast.references}
        out = []
        for c in ctx.ast.calls:
            if c.dotted_name is None:
                res = _unresolved("callee is not a static name", "complex_callee")
                out.append(CallResolution(c.scope_id, c.callee, c.span, res, "call"))
                continue
            ib = inner.get((c.scope_id, c.span.line, c.span.column, c.dotted_name), False)
            res = self.resolve_dotted(path, c.scope_id, c.dotted_name, ib)
            out.append(CallResolution(c.scope_id, c.callee, c.span, res, self._call_kind(res)))
        return out

    @staticmethod
    def _call_kind(res: Resolution) -> str:
        kinds = {t.kind for t in res.targets}
        if res.status is S.EXTERNAL:
            return "external_call"
        if kinds == {TargetKind.CLASS}:
            return "instantiation"
        if kinds == {TargetKind.METHOD}:
            return "method_call"
        return "call"

    # ------------------------------------------------------------------
    # Graphs
    # ------------------------------------------------------------------

    def build(self) -> ProjectResolution:
        modules: list[ModuleResolution] = []
        for m in sorted(self.repo.modules, key=lambda m: m.path):
            ctx = self.ctx[m.path]
            modules.append(
                ModuleResolution(
                    path=m.path,
                    node_id=ctx.node_id or f"file:{m.path}",
                    module_names=self.index.entry(ctx.node_id).module_names if ctx.node_id and self.index.entry(ctx.node_id) else (),
                    ast_status=m.status.value,
                    scopes=ctx.symbols.tables(),
                    imports=tuple(self.module_imports(m.path)),
                    references=tuple(self.module_references(m.path)),
                    calls=tuple(self.module_calls(m.path)),
                )
            )
        module_graph = self.module_graph(modules)
        symbol_graph = self.symbol_graph(modules)
        call_graph = self.call_graph(modules)
        for e in self.index.name_entries():
            if e.ambiguous:
                self.diagnostics.append(Diagnostic(".", "ambiguous_module_name", Severity.WARNING,
                    f"Module name {e.module_name!r} is provided by {', '.join(e.node_ids)}; imports of it stay ambiguous."))
        for comp in module_graph.strongly_connected_components:
            self.diagnostics.append(Diagnostic(".", "import_cycle", Severity.INFO,
                "Import cycle between: " + ", ".join(comp)))
        for m in modules:
            for i in m.imports:
                if i.resolution.status is S.UNRESOLVED and ("internal_package" in i.module_resolution.evidence
                                                            or "relative" in i.module_resolution.evidence
                                                            or i.module_resolution.status is S.RESOLVED):
                    self.diagnostics.append(Diagnostic(m.path, "unresolved_internal_import", Severity.WARNING,
                        f"line {i.span.line}: {i.module}{'.' + i.name if i.name else ''}: {i.resolution.reason}"))
        return ProjectResolution(
            root_name=self.repo.scan.root_name,
            analyzer_version=__version__,
            parser_python_version=self.repo.parser_python_version,
            scan_config_fingerprint=self.repo.scan.config_fingerprint,
            ast_config_fingerprint=self.repo.ast_config_fingerprint,
            resolution_config_fingerprint=config_fingerprint(dataclasses.asdict(self.cfg)),
            module_index=self.index.name_entries(),
            module_entries=self.index.entries,
            modules=tuple(modules),
            module_graph=module_graph,
            symbol_graph=symbol_graph,
            call_graph=call_graph,
            diagnostics=tuple(sorted(set(self.diagnostics))),
            truncated=self.repo.truncated,
        )

    @staticmethod
    def _site_evidence(guards: tuple[str, ...], conditional: bool, scope_id: str, module_scope: str) -> set[str]:
        ev = set()
        if conditional:
            ev.add("conditional")
        if any("TYPE_CHECKING" in g for g in guards):
            ev.add("type_checking_only")
        if any(g.startswith("except") for g in guards):
            ev.add("import_fallback")
        if scope_id != module_scope:
            ev.add("lazy")
        return ev

    def module_graph(self, modules: list[ModuleResolution]) -> ModuleGraph:
        edges: dict[tuple[str, str, str, ResolutionStatus], tuple[set[str], list[EdgeLocation]]] = {}
        nodes: dict[str, GraphNode] = {
            e.node_id: GraphNode(e.node_id, e.kind.value, e.path) for e in self.index.entries
        }

        def add(src: str, res: Resolution, kind: str, ev: set[str], loc: EdgeLocation, label: str) -> None:
            if res.status in (S.RESOLVED, S.AMBIGUOUS, S.PARTIAL) and res.targets:
                status = S.RESOLVED if res.status is not S.AMBIGUOUS else S.AMBIGUOUS
                targets = [t.id for t in res.targets if t.kind in MODULE_KINDS]
            elif res.status is S.EXTERNAL:
                status, targets = S.EXTERNAL, [f"external:{label.split('.')[0]}"]
                nodes.setdefault(targets[0], GraphNode(targets[0], "external_module"))
            else:
                status, targets = res.status, [f"unresolved:{label}"]
                nodes.setdefault(targets[0], GraphNode(targets[0], "unresolved_module"))
            for t in targets:
                k = (src, t, kind, status)
                slot = edges.setdefault(k, (set(), []))
                slot[0].update(ev | set(res.evidence) - {"local", "global", "enclosing"})
                slot[1].append(loc)

        def add_package_inits(src: str, res: Resolution, ev: set[str], loc: EdgeLocation) -> None:
            """Importing a module first initializes its enclosing regular
            packages, except those already enclosing the importer (they are
            initializing whenever the importer runs)."""
            if res.single is None or res.single.kind not in MODULE_KINDS:
                return
            target, importer = self.index.entry(res.single.id), self.index.entry(src)
            if target is None:
                return
            already = set(self.index.enclosing_packages(importer)) if importer else set()
            for pkg in self.index.enclosing_packages(target):
                if pkg not in already and pkg != src:
                    k = (src, pkg, "package_init", S.RESOLVED)
                    slot = edges.setdefault(k, (set(), []))
                    slot[0].update(ev)
                    slot[1].append(loc)

        for m in modules:
            ctx = self.ctx[m.path]
            src = m.node_id
            for i in m.imports:
                loc = EdgeLocation(m.path, i.span.line, i.span.column)
                ev = self._site_evidence(i.guards, i.conditional, i.scope_id, ctx.ast.scope_id)
                if i.statement_kind == "import":
                    add(src, i.module_resolution, "import", ev, loc, i.module)
                    add_package_inits(src, i.module_resolution, ev, loc)
                else:
                    if i.name in (None, "*") or i.module_resolution.status is not S.RESOLVED or (i.resolution.single is None) \
                            or i.resolution.single.kind not in MODULE_KINDS:
                        pass
                    else:
                        add(src, i.resolution, "from_import_submodule", ev, loc, f"{i.module}.{i.name}")
                        add_package_inits(src, i.resolution, ev, loc)
            # One from_import edge per statement (not per name). The statement
            # depends on module M itself only if some imported name is read
            # from M's namespace; names that are submodules of M only need the
            # submodule (and M is already initializing for siblings).
            def is_submodule(i: ImportResolution) -> bool:
                return (i.name not in (None, "*") and i.resolution.single is not None
                        and i.resolution.single.kind in MODULE_KINDS)

            reads_namespace = {
                i.import_id for i in m.imports if i.statement_kind == "from" and not is_submodule(i)
            }
            seen: set[str] = set()
            for i in m.imports:
                if i.statement_kind == "from" and i.import_id not in seen and i.import_id in reads_namespace:
                    seen.add(i.import_id)
                    loc = EdgeLocation(m.path, i.span.line, i.span.column)
                    ev = self._site_evidence(i.guards, i.conditional, i.scope_id, ctx.ast.scope_id)
                    add_package_inits(src, i.module_resolution, ev, loc)
                    add(src, i.module_resolution, "from_import", ev | ({"wildcard"} if i.name == "*" else set()), loc, i.module)
            # dynamic imports
            for c in m.calls:
                if not (c.resolution.status in (S.EXTERNAL, S.BUILTIN) and c.resolution.targets):
                    continue
                tid = c.resolution.targets[0].id
                name = tid.split(":", 1)[1]
                if name not in _DYNAMIC_IMPORT_CALLEES:
                    continue
                call = next(x for x in ctx.ast.calls if x.span == c.span)
                loc = EdgeLocation(m.path, c.span.line, c.span.column)
                lit = call.literal_first_arg
                ev = {"dynamic_import"} | ({"literal_argument"} if lit else {"non_literal_argument"})
                target_res = self.resolve_absolute_module(lit) if lit and not lit.startswith(".") else None
                if target_res is not None and target_res.status in (S.RESOLVED, S.AMBIGUOUS):
                    for t in target_res.targets:
                        k = (src, t.id, "dynamic_import", S.DYNAMIC)
                        slot = edges.setdefault(k, (set(), []))
                        slot[0].update(ev)
                        slot[1].append(loc)
                else:
                    tgt = f"dynamic:{lit}" if lit else "dynamic:<runtime value>"
                    nodes.setdefault(tgt, GraphNode(tgt, "dynamic_module"))
                    k = (src, tgt, "dynamic_import", S.DYNAMIC)
                    slot = edges.setdefault(k, (set(), []))
                    slot[0].update(ev)
                    slot[1].append(loc)

        graph = DependencyGraph(
            nodes=tuple(nodes[k] for k in sorted(nodes)),
            edges=tuple(
                GraphEdge(s, t, k, st, tuple(sorted(ev)), tuple(sorted(set(locs))))
                for (s, t, k, st), (ev, locs) in sorted(edges.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3].value))
            ),
        )
        internal = {e.node_id for e in self.index.entries}
        excluded = set(self.cfg.order_exclude_evidence)
        runtime: dict[str, set[str]] = {}
        for e in graph.edges:
            if e.status is S.RESOLVED and e.target in internal and e.source in internal and not (excluded & set(e.evidence)):
                runtime.setdefault(e.source, set()).add(e.target)
        comps = strongly_connected_components(internal, runtime)
        cyclic = tuple(c for c in comps if len(c) > 1 or c[0] in runtime.get(c[0], set()))
        order = [tuple(n for n in g if n.startswith("file:")) for g in condensation_order(comps, runtime)]
        return ModuleGraph(
            graph, cyclic, tuple(g for g in order if g),
            "resolved internal edges (import, from_import, from_import_submodule, package_init); excluded: edges "
            f"tagged {sorted(excluded)} and all ambiguous, dynamic, external and unresolved edges; namespace-package "
            "nodes (no code) omitted from the order",
        )

    def symbol_graph(self, modules: list[ModuleResolution]) -> DependencyGraph:
        nodes: dict[str, GraphNode] = {}
        for m in modules:
            ctx = self.ctx[m.path]
            nodes[ctx.ast.scope_id] = GraphNode(ctx.ast.scope_id, "module_scope", m.path)
            for f in ctx.ast.functions:
                nodes[f.symbol_id] = GraphNode(f.symbol_id, "method" if f.class_id else "function", m.path)
            for c in ctx.ast.classes:
                nodes[c.symbol_id] = GraphNode(c.symbol_id, "class", m.path)
        edges: dict[tuple[str, str, ResolutionStatus], tuple[set[str], list[EdgeLocation]]] = {}
        for m in modules:
            for r in m.references:
                res = r.resolution
                if res.status not in (S.RESOLVED, S.AMBIGUOUS, S.PARTIAL):
                    continue
                status = S.AMBIGUOUS if res.status is S.AMBIGUOUS else (S.PARTIAL if res.status is S.PARTIAL else S.RESOLVED)
                for t in res.targets:
                    # Project-level symbols only: local variables and
                    # parameters are in the per-reference records instead.
                    if t.kind in (TargetKind.EXTERNAL_MODULE, TargetKind.EXTERNAL_NAME, TargetKind.BUILTIN,
                                  TargetKind.PARAMETER):
                        continue
                    if t.kind is TargetKind.VARIABLE and ".<locals>." in t.id:
                        continue
                    nodes.setdefault(t.id, GraphNode(t.id, t.kind.value))
                    slot = edges.setdefault((r.scope_id, t.id, status), (set(), []))
                    slot[0].update(set(res.evidence) - {"local", "global", "enclosing"})
                    slot[1].append(EdgeLocation(m.path, r.span.line, r.span.column))
        return DependencyGraph(
            tuple(nodes[k] for k in sorted(nodes)),
            tuple(GraphEdge(s, t, "reference", st, tuple(sorted(ev)), tuple(sorted(set(locs))))
                  for (s, t, st), (ev, locs) in sorted(edges.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2].value))),
        )

    def call_graph(self, modules: list[ModuleResolution]) -> DependencyGraph:
        nodes: dict[str, GraphNode] = {}
        for m in modules:
            ctx = self.ctx[m.path]
            nodes[ctx.ast.scope_id] = GraphNode(ctx.ast.scope_id, "module_scope", m.path)
            for f in ctx.ast.functions:
                nodes[f.symbol_id] = GraphNode(f.symbol_id, "method" if f.class_id else "function", m.path)
            for c in ctx.ast.classes:
                nodes[c.symbol_id] = GraphNode(c.symbol_id, "class", m.path)
        edges: dict[tuple[str, str, str, ResolutionStatus], tuple[set[str], list[EdgeLocation]]] = {}

        def add(src: str, tgt: str, kind: str, status: ResolutionStatus, ev: set[str], loc: EdgeLocation, node_kind: str) -> None:
            nodes.setdefault(tgt, GraphNode(tgt, node_kind))
            slot = edges.setdefault((src, tgt, kind, status), (set(), []))
            slot[0].update(ev - {"local", "global", "enclosing"})
            slot[1].append(loc)

        for m in modules:
            for c in m.calls:
                res = c.resolution
                loc = EdgeLocation(m.path, c.span.line, c.span.column)
                ev = set(res.evidence)
                if res.status in (S.BUILTIN, S.LOCAL_INNER):
                    continue
                if res.status is S.EXTERNAL:
                    if self.cfg.include_external_in_graphs:
                        add(c.scope_id, res.targets[0].id, "external_call", S.EXTERNAL, ev, loc, "external")
                    continue
                if res.status in (S.RESOLVED, S.AMBIGUOUS):
                    callable_targets = [t for t in res.targets if t.kind in (TargetKind.FUNCTION, TargetKind.METHOD, TargetKind.CLASS)]
                    other = [t for t in res.targets if t not in callable_targets]
                    status = res.status
                    for t in callable_targets:
                        kind = {TargetKind.CLASS: "instantiation", TargetKind.METHOD: "method_call"}.get(t.kind, "call")
                        add(c.scope_id, t.id, kind, status, ev, loc, t.kind.value)
                        if t.kind is TargetKind.CLASS and t.id in self.class_owner:
                            init = self.class_member(t.id, "__init__")
                            for it in init.targets:
                                if it.kind in (TargetKind.METHOD, TargetKind.FUNCTION):
                                    add(c.scope_id, it.id, "constructor_call",
                                        status if init.status is S.RESOLVED else init.status, ev | set(init.evidence), loc, "method")
                    if other and not callable_targets:
                        tgt = f"unresolved:{c.callee}"
                        add(c.scope_id, tgt, "call", S.UNRESOLVED, ev | {"callee_is_" + other[0].kind.value}, loc, "unresolved")
                    continue
                tgt = f"unresolved:{c.callee}"
                st: ResolutionStatus = res.status if res.status in (S.DYNAMIC, S.PARTIAL) else S.UNRESOLVED
                add(c.scope_id, tgt, "call", st, ev, loc, "unresolved")
        return DependencyGraph(
            tuple(nodes[k] for k in sorted(nodes)),
            tuple(GraphEdge(s, t, k, st, tuple(sorted(ev)), tuple(sorted(set(locs))))
                  for (s, t, k, st), (ev, locs) in sorted(edges.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3].value))),
        )


def resolve_project(repo: RepositoryAST, config: ResolutionConfig | None = None) -> ProjectResolution:
    """Resolve symbols, imports, references and calls for an extracted
    repository and build module, symbol and call graphs.

    Raises:
        SchemaCompatibilityError: if ``repo`` was loaded from an AST artifact
            older than revision 2 (no bindings/references recorded).
    """
    from .serialization import require_revision

    require_revision(repo, 2, "Name/import resolution")
    return _Resolver(repo, config or ResolutionConfig()).build()
