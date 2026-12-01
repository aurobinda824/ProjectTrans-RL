"""Per-module scope and symbol tables built from Stage 2 bindings (Stage 3).

A *symbol* is a (scope, name) pair; it may have several definition sites
(redefinitions, conditional definitions, ``try/except ImportError``
fallbacks). Bindings in a function that declares the name ``global`` belong
to the module scope; ``nonlocal`` bindings belong to the nearest enclosing
function scope that binds the name.

Symbol IDs: ``sym:<path>::<name>`` (module), ``<class symbol>.<name>`` (class
body) and ``<function symbol>.<locals>.<name>`` (function), consistent with
the Stage 2 definition IDs (``sym:pkg/m.py::C.method``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..diagnostics import Diagnostic, Severity
from .ast_models import BindingKind, ModuleAST, NameBinding
from .resolution_models import ScopeTable, SymbolDefinition, SymbolEntry

__all__ = ["ModuleSymbols", "build_module_symbols"]


@dataclass
class _Scope:
    scope_id: str
    kind: str
    parent_id: str | None
    globals: set[str] = field(default_factory=set)
    nonlocals: set[str] = field(default_factory=set)
    bindings: dict[str, list[tuple[NameBinding, str]]] = field(default_factory=dict)


class ModuleSymbols:
    """Queryable symbol tables for one module."""

    def __init__(self, module: ModuleAST, scopes: dict[str, _Scope], diagnostics: list[Diagnostic]) -> None:
        self.module = module
        self.path = module.path
        self._scopes = scopes
        self.diagnostics = tuple(diagnostics)
        self.module_scope_id = module.scope_id

    # -- scope structure -----------------------------------------------------

    def kind(self, scope_id: str) -> str | None:
        s = self._scopes.get(scope_id)
        return s.kind if s else None

    def parent(self, scope_id: str) -> str | None:
        s = self._scopes.get(scope_id)
        return s.parent_id if s else None

    def ancestors(self, scope_id: str) -> list[str]:
        out = []
        p = self.parent(scope_id)
        while p is not None:
            out.append(p)
            p = self.parent(p)
        return out

    def is_global(self, scope_id: str, name: str) -> bool:
        s = self._scopes.get(scope_id)
        return bool(s and name in s.globals)

    def is_nonlocal(self, scope_id: str, name: str) -> bool:
        s = self._scopes.get(scope_id)
        return bool(s and name in s.nonlocals)

    # -- symbols ----------------------------------------------------------------

    def symbol_id(self, scope_id: str, name: str) -> str:
        if scope_id == self.module_scope_id:
            return f"sym:{self.path}::{name}"
        if self.kind(scope_id) == "class":
            return f"{scope_id}.{name}"
        return f"{scope_id}.<locals>.{name}"

    def has(self, scope_id: str, name: str) -> bool:
        s = self._scopes.get(scope_id)
        return bool(s and name in s.bindings)

    def definitions(self, scope_id: str, name: str) -> list[tuple[NameBinding, str]]:
        """``(binding, declared_in_scope)`` pairs, in source order."""
        s = self._scopes.get(scope_id)
        return list(s.bindings.get(name, ())) if s else []

    def names(self, scope_id: str) -> list[str]:
        s = self._scopes.get(scope_id)
        return sorted(n for n in (s.bindings if s else {}) if n != "*")

    def wildcard_bindings(self, scope_id: str) -> list[NameBinding]:
        return [b for b, _ in self.definitions(scope_id, "*")]

    def tables(self) -> tuple[ScopeTable, ...]:
        out = []
        for sid in sorted(self._scopes):
            s = self._scopes[sid]
            symbols = []
            for name in sorted(s.bindings):
                if name == "*":
                    continue
                defs = tuple(
                    SymbolDefinition(
                        kind=b.kind.value,
                        span=b.span,
                        guards=b.guards,
                        conditional=b.conditional,
                        definition_id=b.definition_id,
                        import_id=b.import_id,
                        imported_name=b.imported_name,
                        declared_in=declared_in,
                    )
                    for b, declared_in in s.bindings[name]
                )
                symbols.append(SymbolEntry(self.symbol_id(sid, name), name, sid, defs))
            out.append(
                ScopeTable(
                    scope_id=sid,
                    kind=s.kind,
                    parent_id=s.parent_id,
                    symbols=tuple(symbols),
                    global_names=tuple(sorted(s.globals)),
                    nonlocal_names=tuple(sorted(s.nonlocals)),
                    has_wildcard_import="*" in s.bindings,
                )
            )
        return tuple(out)


def build_module_symbols(module: ModuleAST) -> ModuleSymbols:
    scopes: dict[str, _Scope] = {module.scope_id: _Scope(module.scope_id, "module", None)}
    for c in module.classes:
        scopes[c.symbol_id] = _Scope(c.symbol_id, "class", c.parent_id)
    for f in module.functions:
        scopes[f.symbol_id] = _Scope(f.symbol_id, "function", f.parent_id, set(f.global_names), set(f.nonlocal_names))

    diagnostics: list[Diagnostic] = []
    raw: dict[str, dict[str, list[NameBinding]]] = {}
    for b in module.bindings:
        raw.setdefault(b.scope_id, {}).setdefault(b.name, []).append(b)

    def enclosing_function_binding(scope_id: str, name: str) -> str | None:
        p = scopes[scope_id].parent_id
        while p is not None:
            s = scopes[p]
            if s.kind == "function" and name in raw.get(p, {}) and name not in s.nonlocals:
                return p
            if s.kind == "function" and name in s.nonlocals:
                p = s.parent_id
                continue
            p = s.parent_id
        return None

    for b in module.bindings:
        declared = b.scope_id
        owner = declared
        scope = scopes.get(declared)
        if scope is None:  # defensive: unknown scope id
            continue
        if b.kind is not BindingKind.WILDCARD_IMPORT:
            if b.name in scope.globals:
                owner = module.scope_id
            elif b.name in scope.nonlocals:
                found = enclosing_function_binding(declared, b.name)
                if found is None:
                    diagnostics.append(
                        Diagnostic(module.path, "nonlocal_without_binding", Severity.WARNING,
                                   f"nonlocal {b.name!r} in {declared} has no enclosing function binding (line {b.span.line}).")
                    )
                    continue
                owner = found
        scopes[owner].bindings.setdefault(b.name, []).append((b, declared))

    # Function-level nonlocal/global declarations with no binding still matter
    # for lookups; nonlocal without any enclosing binding is a static error.
    for f in module.functions:
        for name in f.nonlocal_names:
            if enclosing_function_binding(f.symbol_id, name) is None and not any(
                d.code == "nonlocal_without_binding" and f"nonlocal {name!r} in {f.symbol_id}" in d.message
                for d in diagnostics
            ):
                diagnostics.append(
                    Diagnostic(module.path, "nonlocal_without_binding", Severity.WARNING,
                               f"nonlocal {name!r} in {f.symbol_id} has no enclosing function binding.")
                )
    return ModuleSymbols(module, scopes, sorted(diagnostics))
