"""Static AST extraction for one Python module (Stage 2).

:func:`extract_module` parses source text with :func:`ast.parse` and walks it
with an explicit scope stack. It performs no I/O and never executes,
compiles to bytecode, or imports the code being analyzed.

Design:

* **Scope stack** - module -> class -> function frames. Each frame owns a
  **guard stack** describing enclosing control flow (``if``, ``try``,
  ``for`` ...) *within that scope*; definitions with a non-``with`` guard are
  marked ``conditional``.
* **Enclosing-scope evaluation** - decorators, default values, annotations,
  base classes and class keywords are visited before the new scope is
  pushed, matching Python's evaluation semantics.
* **No resolution** - names, calls and imports are recorded exactly as
  written. Dynamic constructs become :class:`ConstructNote` records.
"""

from __future__ import annotations

import ast
import sys
import time
from dataclasses import dataclass, field

from ..config.schema import AstConfig
from ..diagnostics import Diagnostic, Severity
from .ast_models import (
    TRUNCATION_SUFFIX,
    AssignmentInfo,
    AssignmentKind,
    AssignTarget,
    AttributeInfo,
    AttributeReceiver,
    BindingKind,
    CallInfo,
    ClassInfo,
    ClassKind,
    ConstructCategory,
    ConstructNote,
    Decorator,
    ExtractionStatus,
    FunctionInfo,
    FunctionKind,
    ImportedName,
    ImportInfo,
    ImportKind,
    KeywordArg,
    MethodKind,
    ModuleAST,
    NameBinding,
    NameReference,
    Parameter,
    ParameterKind,
    RaiseInfo,
    ReturnInfo,
    SourceSpan,
    SyntaxErrorInfo,
    TargetKind,
)

__all__ = ["extract_module", "PARSER_PYTHON_VERSION"]

PARSER_PYTHON_VERSION = f"{sys.version_info.major}.{sys.version_info.minor}"

_DYNAMIC_CODE_CALLS = frozenset(
    {"eval", "exec", "compile", "__import__", "importlib.import_module", "importlib.__import__"}
)
_DYNAMIC_NAMESPACE_CALLS = frozenset({"getattr", "setattr", "delattr", "globals", "locals", "vars"})
_DYNAMIC_HOOKS = frozenset({"__getattr__", "__getattribute__", "__setattr__", "__delattr__"})
_STATIC_DECORATORS = frozenset({"staticmethod"})
_CLASS_DECORATORS = frozenset({"classmethod"})
_PROPERTY_DECORATORS = frozenset(
    {"property", "functools.cached_property", "cached_property", "abc.abstractproperty"}
)
_CHECK_EVERY = 512


class _Timeout(Exception):
    pass


def _span(node: ast.AST) -> SourceSpan:
    line = getattr(node, "lineno", 0) or 0
    col = getattr(node, "col_offset", 0) or 0
    end_line = getattr(node, "end_lineno", None) or line
    end_col = getattr(node, "end_col_offset", None)
    return SourceSpan(line, col, end_line, col if end_col is None else end_col)


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


@dataclass
class _Frame:
    scope_id: str
    kind: str  # "module" | "class" | "function"
    child_prefix: str
    node: ast.AST | None = None
    guards: list[str] = field(default_factory=list)
    children: list[str] = field(default_factory=list)
    # function frames
    receiver: str | None = None
    receiver_kind: AttributeReceiver | None = None
    owner_class: "_Frame | None" = None
    is_generator: bool = False
    global_names: list[str] = field(default_factory=list)
    nonlocal_names: list[str] = field(default_factory=list)
    # class frames
    attributes: list[AttributeInfo] = field(default_factory=list)
    method_ids: list[str] = field(default_factory=list)
    nested_class_ids: list[str] = field(default_factory=list)


class _Extractor(ast.NodeVisitor):
    def __init__(self, path: str, config: AstConfig, deadline: float) -> None:
        self.path = path
        self.cfg = config
        self.deadline = deadline
        self.visited = 0
        self.module_scope_id = f"module:{path}"
        self.stack: list[_Frame] = [_Frame(self.module_scope_id, "module", "")]
        self.qualname_counts: dict[str, int] = {}
        self.functions: list[FunctionInfo] = []
        self.classes: list[ClassInfo] = []
        self.imports: list[ImportInfo] = []
        self.assignments: list[AssignmentInfo] = []
        self.calls: list[CallInfo] = []
        self.returns: list[ReturnInfo] = []
        self.raises: list[RaiseInfo] = []
        self.constructs: list[ConstructNote] = []
        self.bindings: list[NameBinding] = []
        self.references: list[NameReference] = []
        # Names bound by enclosing comprehensions/lambdas (their own scopes).
        self.inner: list[frozenset[str]] = []
        self.dunder_all: list[str] | None = None
        self.dunder_all_status = "absent"

    # -- helpers ---------------------------------------------------------

    @property
    def frame(self) -> _Frame:
        return self.stack[-1]

    def visit(self, node: ast.AST) -> None:
        self.visited += 1
        if self.visited % _CHECK_EVERY == 0 and time.monotonic() > self.deadline:
            raise _Timeout
        super().visit(node)

    def visit_all(self, nodes: list[ast.AST] | list | None) -> None:
        for n in nodes or ():
            if n is not None:
                self.visit(n)

    def text(self, node: ast.AST | None, limit: int | None = None) -> str | None:
        if node is None:
            return None
        s = ast.unparse(node)
        lim = limit or self.cfg.max_expression_chars
        return s if len(s) <= lim else s[:lim] + TRUNCATION_SUFFIX

    def guards(self) -> tuple[str, ...]:
        return tuple(self.frame.guards)

    @staticmethod
    def is_conditional(guards: tuple[str, ...]) -> bool:
        return any(not g.startswith("with ") for g in guards)

    def note(self, code: str, category: ConstructCategory, message: str, node: ast.AST) -> None:
        self.constructs.append(ConstructNote(code, category, message, self.frame.scope_id, _span(node)))

    def with_guard(self, guard: str, body: list[ast.stmt]) -> None:
        self.frame.guards.append(guard)
        try:
            self.visit_all(body)
        finally:
            self.frame.guards.pop()

    def bind(
        self,
        name: str,
        kind: BindingKind,
        node: ast.AST,
        *,
        definition_id: str | None = None,
        import_id: str | None = None,
        imported_name: str | None = None,
        frame: _Frame | None = None,
        guards: tuple[str, ...] | None = None,
    ) -> None:
        f = frame or self.frame
        g = tuple(f.guards) if guards is None else guards
        self.bindings.append(
            NameBinding(name, kind, f.scope_id, _span(node), g, self.is_conditional(g), definition_id, import_id, imported_name)
        )

    def bind_target_names(self, target: ast.expr, kind: BindingKind, node: ast.AST | None = None) -> None:
        for expr, t in self._flatten(target):
            if t.name and t.kind in (TargetKind.NAME, TargetKind.STARRED):
                self.bind(t.name, kind, node or expr)

    def is_inner_bound(self, name: str) -> bool:
        return any(name in names for names in self.inner)

    def new_symbol_id(self, qualname: str, node: ast.AST) -> str:
        n = self.qualname_counts.get(qualname, 0) + 1
        self.qualname_counts[qualname] = n
        base = f"sym:{self.path}::{qualname}"
        if n == 1:
            return base
        self.note(
            "redefinition",
            ConstructCategory.REDEFINITION,
            f"{qualname!r} is defined {n} times in this module; later definitions get '#n' IDs.",
            node,
        )
        return f"{base}#{n}"

    def decorators(self, nodes: list[ast.expr]) -> tuple[Decorator, ...]:
        out = []
        for d in nodes:
            target = d.func if isinstance(d, ast.Call) else d
            out.append(Decorator(self.text(d) or "", _dotted(target), _span(d)))
        return tuple(out)

    # -- definitions -----------------------------------------------------

    def _parameters(self, args: ast.arguments) -> tuple[Parameter, ...]:
        params: list[Parameter] = []
        positional = list(args.posonlyargs) + list(args.args)
        defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
        for i, a in enumerate(positional):
            kind = ParameterKind.POSITIONAL_ONLY if i < len(args.posonlyargs) else ParameterKind.POSITIONAL_OR_KEYWORD
            params.append(Parameter(a.arg, kind, self.text(a.annotation), self.text(defaults[i]), _span(a)))
        if args.vararg:
            params.append(Parameter(args.vararg.arg, ParameterKind.VAR_POSITIONAL, self.text(args.vararg.annotation), None, _span(args.vararg)))
        for a, d in zip(args.kwonlyargs, args.kw_defaults):
            params.append(Parameter(a.arg, ParameterKind.KEYWORD_ONLY, self.text(a.annotation), self.text(d), _span(a)))
        if args.kwarg:
            params.append(Parameter(args.kwarg.arg, ParameterKind.VAR_KEYWORD, self.text(args.kwarg.annotation), None, _span(args.kwarg)))
        return tuple(params)

    @staticmethod
    def _arg_nodes(args: ast.arguments) -> list[ast.arg]:
        out = list(args.posonlyargs) + list(args.args)
        if args.vararg:
            out.append(args.vararg)
        out.extend(args.kwonlyargs)
        if args.kwarg:
            out.append(args.kwarg)
        return out

    def _visit_arguments_in_enclosing_scope(self, args: ast.arguments) -> None:
        self.visit_all(list(args.defaults) + [d for d in args.kw_defaults if d is not None])
        for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs) + [args.vararg, args.kwarg]:
            if a is not None and a.annotation is not None:
                self.visit(a.annotation)

    def _type_params(self, node: ast.AST) -> tuple[str, ...]:
        tps = getattr(node, "type_params", None) or []  # Python 3.12+
        return tuple(self.text(tp) or "" for tp in tps)

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, is_async: bool) -> None:
        parent = self.frame
        guards = self.guards()
        # Evaluated in the enclosing scope.
        self.visit_all(node.decorator_list)
        self._visit_arguments_in_enclosing_scope(node.args)
        if node.returns is not None:
            self.visit(node.returns)

        qualname = parent.child_prefix + node.name
        symbol_id = self.new_symbol_id(qualname, node)
        decorators = self.decorators(node.decorator_list)
        params = self._parameters(node.args)

        if parent.kind == "class":
            kind = FunctionKind.METHOD
        elif parent.kind == "function":
            kind = FunctionKind.NESTED_FUNCTION
        else:
            kind = FunctionKind.FUNCTION

        method_kind: MethodKind | None = None
        receiver: str | None = None
        receiver_kind: AttributeReceiver | None = None
        if kind is FunctionKind.METHOD:
            names = {d.dotted_name for d in decorators}
            if names & _STATIC_DECORATORS:
                method_kind = MethodKind.STATIC
            elif names & _CLASS_DECORATORS:
                method_kind = MethodKind.CLASS
            elif names & _PROPERTY_DECORATORS or any(
                n and n.endswith((".setter", ".getter", ".deleter")) for n in names
            ):
                method_kind = MethodKind.PROPERTY
            else:
                method_kind = MethodKind.INSTANCE
            first = (list(node.args.posonlyargs) + list(node.args.args))[:1]
            if first and method_kind is not MethodKind.STATIC:
                receiver = first[0].arg
                receiver_kind = AttributeReceiver.CLASS if method_kind is MethodKind.CLASS else AttributeReceiver.INSTANCE
            parent.method_ids.append(symbol_id)

        if node.name in _DYNAMIC_HOOKS and parent.kind in ("module", "class"):
            self.note("dynamic_attribute_hook", ConstructCategory.DYNAMIC, f"Defines {node.name}; attribute access may be dynamic.", node)

        parent.children.append(symbol_id)
        self.bind(node.name, BindingKind.FUNCTION, node, definition_id=symbol_id, frame=parent, guards=guards)
        frame = _Frame(
            scope_id=symbol_id,
            kind="function",
            child_prefix=f"{qualname}.<locals>.",
            node=node,
            receiver=receiver,
            receiver_kind=receiver_kind,
            owner_class=parent if parent.kind == "class" else None,
        )
        self.stack.append(frame)
        try:
            for prm, arg in zip(params, self._arg_nodes(node.args)):
                self.bind(prm.name, BindingKind.PARAMETER, arg)
            self.visit_all(node.body)
        finally:
            self.stack.pop()

        doc = ast.get_docstring(node)
        self.functions.append(
            FunctionInfo(
                symbol_id=symbol_id,
                name=node.name,
                qualname=qualname,
                kind=kind,
                is_async=is_async,
                method_kind=method_kind,
                parent_id=parent.scope_id,
                class_id=parent.scope_id if parent.kind == "class" else None,
                parameters=params,
                return_annotation=self.text(node.returns),
                decorators=decorators,
                docstring=self._doc(doc),
                span=_span(node),
                guards=guards,
                conditional=self.is_conditional(guards),
                is_generator=frame.is_generator,
                global_names=tuple(frame.global_names),
                nonlocal_names=tuple(frame.nonlocal_names),
                type_params=self._type_params(node),
                child_ids=tuple(frame.children),
            )
        )

    def _doc(self, doc: str | None) -> str | None:
        if doc is None:
            return None
        lim = self.cfg.max_docstring_chars
        return doc if len(doc) <= lim else doc[:lim] + TRUNCATION_SUFFIX

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._function(node, is_async=True)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        parent = self.frame
        guards = self.guards()
        self.visit_all(node.decorator_list)
        self.visit_all(node.bases)
        self.visit_all([k.value for k in node.keywords])

        qualname = parent.child_prefix + node.name
        symbol_id = self.new_symbol_id(qualname, node)
        kind = {"class": ClassKind.NESTED_CLASS, "function": ClassKind.LOCAL_CLASS}.get(parent.kind, ClassKind.CLASS)
        if parent.kind == "class":
            parent.nested_class_ids.append(symbol_id)
        parent.children.append(symbol_id)
        self.bind(node.name, BindingKind.CLASS, node, definition_id=symbol_id, guards=guards)
        for k in node.keywords:
            if k.arg == "metaclass":
                self.note("metaclass", ConstructCategory.DYNAMIC, f"Class {qualname} uses metaclass {self.text(k.value)}.", node)

        frame = _Frame(scope_id=symbol_id, kind="class", child_prefix=f"{qualname}.", node=node)
        self.stack.append(frame)
        try:
            self.visit_all(node.body)
        finally:
            self.stack.pop()

        self.classes.append(
            ClassInfo(
                symbol_id=symbol_id,
                name=node.name,
                qualname=qualname,
                kind=kind,
                parent_id=parent.scope_id,
                bases=tuple(self.text(b) or "" for b in node.bases),
                keywords=tuple(KeywordArg(k.arg, self.text(k.value) or "") for k in node.keywords),
                decorators=self.decorators(node.decorator_list),
                docstring=self._doc(ast.get_docstring(node)),
                span=_span(node),
                guards=guards,
                conditional=self.is_conditional(guards),
                method_ids=tuple(frame.method_ids),
                nested_class_ids=tuple(frame.nested_class_ids),
                attributes=tuple(sorted(frame.attributes, key=lambda a: (a.span, a.name))),
                type_params=self._type_params(node),
                child_ids=tuple(frame.children),
            )
        )

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.note(
            "lambda",
            ConstructCategory.NOT_EXTRACTED,
            "Lambda is not recorded as a function; calls inside it are attributed to the enclosing scope.",
            node,
        )
        self.visit_all(list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None])
        self.inner.append(frozenset(a.arg for a in self._arg_nodes(node.args)))
        try:
            self.visit(node.body)
        finally:
            self.inner.pop()

    def _visit_comprehension(self, node: ast.AST, elements: list[ast.expr]) -> None:
        gens: list[ast.comprehension] = node.generators  # type: ignore[attr-defined]
        # The first iterable is evaluated in the enclosing scope.
        self.visit(gens[0].iter)
        names: set[str] = set()
        for g in gens:
            names.update(t.name for _, t in self._flatten(g.target) if t.name)
        self.inner.append(frozenset(names))
        try:
            for i, g in enumerate(gens):
                self.visit(g.target)
                if i:
                    self.visit(g.iter)
                self.visit_all(g.ifs)
            self.visit_all(elements)
        finally:
            self.inner.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node, [node.elt])

    visit_SetComp = visit_ListComp  # type: ignore[assignment]
    visit_GeneratorExp = visit_ListComp  # type: ignore[assignment]

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node, [node.key, node.value])

    # -- references --------------------------------------------------------

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.references.append(
                NameReference(node.id, node.id, self.frame.scope_id, _span(node), self.is_inner_bound(node.id))
            )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        dotted = _dotted(node)
        if isinstance(node.ctx, ast.Load) and dotted is not None:
            root = dotted.split(".", 1)[0]
            self.references.append(
                NameReference(root, dotted, self.frame.scope_id, _span(node), self.is_inner_bound(root))
            )
            return
        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:
        for t in node.targets:
            self.bind_target_names(t, BindingKind.DELETE)
        self.generic_visit(node)

    # -- control flow (guards) --------------------------------------------

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        cond = self.text(node.test)
        self.with_guard(f"if {cond}", node.body)
        if node.orelse:
            self.with_guard(f"else: if {cond}", node.orelse)

    def _visit_try(self, node: ast.Try) -> None:
        self.with_guard("try", node.body)
        for h in node.handlers:
            if h.type is not None:
                self.visit(h.type)
            label = f"except {self.text(h.type)}" if h.type is not None else "except"
            if h.name:
                self.bind(h.name, BindingKind.EXCEPT_TARGET, h, guards=self.guards() + (label,))
            self.with_guard(label, h.body)
        if node.orelse:
            self.with_guard("try-else", node.orelse)
        if node.finalbody:
            self.with_guard("finally", node.finalbody)

    def visit_Try(self, node: ast.Try) -> None:
        self._visit_try(node)

    def visit_TryStar(self, node: ast.AST) -> None:  # Python 3.11+
        self._visit_try(node)  # type: ignore[arg-type]

    def _visit_for(self, node: ast.For | ast.AsyncFor) -> None:
        self.bind_target_names(node.target, BindingKind.FOR_TARGET)
        self.visit(node.target)
        self.visit(node.iter)
        self.with_guard(f"for {self.text(node.target)} in {self.text(node.iter)}", node.body)
        if node.orelse:
            self.with_guard("for-else", node.orelse)

    visit_For = _visit_for
    visit_AsyncFor = _visit_for

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        self.with_guard(f"while {self.text(node.test)}", node.body)
        if node.orelse:
            self.with_guard("while-else", node.orelse)

    def _visit_with(self, node: ast.With | ast.AsyncWith) -> None:
        self.visit_all(node.items)
        for item in node.items:
            if item.optional_vars is not None:
                self.bind_target_names(item.optional_vars, BindingKind.WITH_TARGET)
        items = ", ".join(self.text(i.context_expr) or "" for i in node.items)
        self.with_guard(f"with {items}", node.body)

    visit_With = _visit_with
    visit_AsyncWith = _visit_with

    def visit_Match(self, node: ast.Match) -> None:
        self.note(
            "match_statement",
            ConstructCategory.NOT_EXTRACTED,
            "match statement: names bound by case patterns are not extracted.",
            node,
        )
        self.visit(node.subject)
        for case in node.cases:
            label = f"case {self.text(case.pattern)}"
            for sub in ast.walk(case.pattern):
                captured = getattr(sub, "name", None) if isinstance(sub, (ast.MatchAs, ast.MatchStar)) else None
                if isinstance(sub, ast.MatchMapping):
                    captured = sub.rest
                if captured:
                    self.bind(captured, BindingKind.MATCH_CAPTURE, sub, guards=self.guards() + (label,))
            pattern_exprs: list[ast.expr] = []
            for sub in ast.walk(case.pattern):
                if isinstance(sub, ast.MatchValue):
                    pattern_exprs.append(sub.value)
                elif isinstance(sub, ast.MatchClass):
                    pattern_exprs.append(sub.cls)
                elif isinstance(sub, ast.MatchMapping):
                    pattern_exprs.extend(sub.keys)
            self.visit_all(pattern_exprs)
            if case.guard is not None:
                self.visit(case.guard)
            self.with_guard(label, case.body)

    def visit_TypeAlias(self, node: ast.AST) -> None:  # Python 3.12+
        self.note(
            "type_alias",
            ConstructCategory.NOT_EXTRACTED,
            f"PEP 695 type alias {self.text(getattr(node, 'name', None))} is not recorded as an assignment.",
            node,
        )
        name = getattr(node, "name", None)
        if isinstance(name, ast.Name):
            self.bind(name.id, BindingKind.TYPE_ALIAS, node)

    # -- imports -----------------------------------------------------------

    def _import(self, node: ast.Import | ast.ImportFrom, kind: ImportKind, module: str | None, level: int) -> None:
        guards = self.guards()
        names = tuple(ImportedName(a.name, a.asname) for a in node.names)
        wildcard = any(a.name == "*" for a in node.names)
        import_id = f"import:{self.path}:{node.lineno}:{node.col_offset}"
        for a in node.names:
            if a.name == "*":
                self.bind("*", BindingKind.WILDCARD_IMPORT, node, import_id=import_id, imported_name="*")
            elif kind is ImportKind.IMPORT:
                self.bind(a.asname or a.name.split(".")[0], BindingKind.IMPORT, node, import_id=import_id, imported_name=a.name)
            else:
                self.bind(a.asname or a.name, BindingKind.IMPORT, node, import_id=import_id, imported_name=a.name)
        if wildcard:
            self.note("wildcard_import", ConstructCategory.DYNAMIC, f"Wildcard import from {'.' * level}{module or ''}; bound names unknown until resolution.", node)
        self.imports.append(
            ImportInfo(kind, module, level, names, wildcard, self.frame.scope_id, _span(node), guards,
                       self.is_conditional(guards), import_id=import_id)
        )

    def visit_Import(self, node: ast.Import) -> None:
        self._import(node, ImportKind.IMPORT, None, 0)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._import(node, ImportKind.FROM, node.module, node.level or 0)

    # -- assignments and attributes ------------------------------------------

    def _flatten(self, target: ast.expr) -> list[tuple[ast.expr, AssignTarget]]:
        if isinstance(target, (ast.Tuple, ast.List)):
            out: list[tuple[ast.expr, AssignTarget]] = []
            for e in target.elts:
                out.extend(self._flatten(e))
            return out
        if isinstance(target, ast.Starred):
            inner = target.value
            name = inner.id if isinstance(inner, ast.Name) else None
            return [(target, AssignTarget(self.text(target) or "", TargetKind.STARRED, name))]
        if isinstance(target, ast.Name):
            return [(target, AssignTarget(target.id, TargetKind.NAME, target.id))]
        if isinstance(target, ast.Attribute):
            return [(target, AssignTarget(self.text(target) or "", TargetKind.ATTRIBUTE, None))]
        if isinstance(target, ast.Subscript):
            return [(target, AssignTarget(self.text(target) or "", TargetKind.SUBSCRIPT, None))]
        return [(target, AssignTarget(self.text(target) or "", TargetKind.OTHER, None))]

    def _record_attributes(self, flat: list[tuple[ast.expr, AssignTarget]], annotation: str | None, node: ast.AST) -> None:
        frame = self.frame
        if frame.kind == "class":
            for _, t in flat:
                if t.kind is TargetKind.NAME and t.name:
                    frame.attributes.append(AttributeInfo(t.name, AttributeReceiver.CLASS_BODY, frame.scope_id, annotation, _span(node)))
        elif frame.kind == "function" and frame.receiver and frame.owner_class is not None:
            for expr, _ in flat:
                if isinstance(expr, ast.Starred):
                    expr = expr.value
                if (
                    isinstance(expr, ast.Attribute)
                    and isinstance(expr.value, ast.Name)
                    and expr.value.id == frame.receiver
                ):
                    assert frame.receiver_kind is not None
                    frame.owner_class.attributes.append(
                        AttributeInfo(expr.attr, frame.receiver_kind, frame.scope_id, annotation, _span(expr))
                    )

    def _assignment(self, kind: AssignmentKind, targets: list[ast.expr], value: ast.expr | None, node: ast.AST,
                    annotation: ast.expr | None = None, operator: str | None = None) -> None:
        flat: list[tuple[ast.expr, AssignTarget]] = []
        for t in targets:
            flat.extend(self._flatten(t))
        ann = self.text(annotation)
        guards = self.guards()
        self.assignments.append(
            AssignmentInfo(
                kind=kind,
                targets=tuple(t for _, t in flat),
                annotation=ann,
                value=self.text(value),
                operator=operator,
                scope_id=self.frame.scope_id,
                span=_span(node),
                guards=guards,
                conditional=self.is_conditional(guards),
            )
        )
        self._record_attributes(flat, ann, node)
        bkind = {
            AssignmentKind.ASSIGN: BindingKind.ASSIGNMENT,
            AssignmentKind.ANN_ASSIGN: BindingKind.ASSIGNMENT if value is not None else BindingKind.ANNOTATION,
            AssignmentKind.AUG_ASSIGN: BindingKind.AUG_ASSIGNMENT,
            AssignmentKind.NAMED_EXPR: BindingKind.NAMED_EXPR,
        }[kind]
        for expr, t in flat:
            if t.name and t.kind in (TargetKind.NAME, TargetKind.STARRED):
                self.bind(t.name, bkind, expr)
        if self.frame.kind == "module" and any(t.name == "__all__" for _, t in flat):
            self._track_dunder_all(kind, flat, value, guards)

    def _track_dunder_all(self, kind: AssignmentKind, flat: list, value: ast.expr | None, guards: tuple[str, ...]) -> None:
        literal = None
        if isinstance(value, (ast.List, ast.Tuple)) and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) for e in value.elts
        ):
            literal = [e.value for e in value.elts]  # type: ignore[attr-defined]
        simple = len(flat) == 1 and literal is not None and not self.is_conditional(guards)
        if kind in (AssignmentKind.ASSIGN, AssignmentKind.ANN_ASSIGN) and simple and self.dunder_all_status == "absent":
            self.dunder_all, self.dunder_all_status = literal, "static"
        elif kind is AssignmentKind.AUG_ASSIGN and simple and self.dunder_all_status == "static":
            assert self.dunder_all is not None and literal is not None
            self.dunder_all.extend(literal)
        else:
            self.dunder_all, self.dunder_all_status = None, "dynamic"

    def visit_Assign(self, node: ast.Assign) -> None:
        self._assignment(AssignmentKind.ASSIGN, list(node.targets), node.value, node)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._assignment(AssignmentKind.ANN_ASSIGN, [node.target], node.value, node, annotation=node.annotation)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._assignment(AssignmentKind.AUG_ASSIGN, [node.target], node.value, node, operator=type(node.op).__name__)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._assignment(AssignmentKind.NAMED_EXPR, [node.target], node.value, node)
        self.generic_visit(node)

    # -- calls, returns, raises, misc ----------------------------------------

    def visit_Call(self, node: ast.Call) -> None:
        dotted = _dotted(node.func)
        if dotted in _DYNAMIC_CODE_CALLS:
            self.note("dynamic_code", ConstructCategory.DYNAMIC, f"Call to {dotted}() executes or imports code dynamically.", node)
        elif dotted in _DYNAMIC_NAMESPACE_CALLS:
            self.note("dynamic_namespace", ConstructCategory.DYNAMIC, f"Call to {dotted}() accesses attributes/namespaces dynamically.", node)
        if dotted and dotted.startswith("__all__.") and self.dunder_all_status != "absent":
            self.dunder_all, self.dunder_all_status = None, "dynamic"
        first = node.args[0] if node.args else None
        literal = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None
        if self.cfg.record_calls:
            self.calls.append(
                CallInfo(
                    callee=self.text(node.func) or "",
                    dotted_name=dotted,
                    scope_id=self.frame.scope_id,
                    span=_span(node),
                    positional_count=sum(1 for a in node.args if not isinstance(a, ast.Starred)),
                    keyword_names=tuple(k.arg for k in node.keywords if k.arg is not None),
                    has_star_args=any(isinstance(a, ast.Starred) for a in node.args),
                    has_star_kwargs=any(k.arg is None for k in node.keywords),
                    literal_first_arg=literal if literal is None or len(literal) <= self.cfg.max_expression_chars else None,
                )
            )
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        self.returns.append(ReturnInfo(self.frame.scope_id, _span(node), self.text(node.value)))
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        self.raises.append(
            RaiseInfo(self.frame.scope_id, _span(node), self.text(node.exc), self.text(node.cause), node.exc is None)
        )
        self.generic_visit(node)

    def _mark_generator(self, node: ast.AST) -> None:
        if self.frame.kind == "function":
            self.frame.is_generator = True
        self.generic_visit(node)

    visit_Yield = _mark_generator
    visit_YieldFrom = _mark_generator

    def visit_Global(self, node: ast.Global) -> None:
        self.frame.global_names.extend(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.frame.nonlocal_names.extend(node.names)


def _sorted(records: list, key=None) -> tuple:
    return tuple(sorted(records, key=key or (lambda r: r.span)))


def extract_module(
    source: str,
    path: str = "<string>",
    *,
    file_id: str | None = None,
    sha256: str | None = None,
    config: AstConfig | None = None,
) -> ModuleAST:
    """Extract static syntactic facts from Python ``source``.

    Never raises for bad input: syntax errors, excessive nesting/size and
    timeouts are reported through ``status``, ``syntax_error`` and
    ``diagnostics``. ``path`` is only used for IDs and messages.
    """
    cfg = config or AstConfig()
    fid = file_id or f"file:{path}"
    scope_id = f"module:{path}"

    def failed(status: ExtractionStatus, code: str, severity: Severity, message: str, **extra) -> ModuleAST:
        return ModuleAST(
            path=path, file_id=fid, sha256=sha256, status=status, scope_id=scope_id,
            diagnostics=(Diagnostic(path, code, severity, message),), **extra,
        )

    started = time.monotonic()
    try:
        tree = ast.parse(source, filename=path, type_comments=False)
    except SyntaxError as exc:  # includes IndentationError / TabError
        info = SyntaxErrorInfo(
            message=exc.msg or str(exc),
            line=exc.lineno,
            column=exc.offset,
            end_line=getattr(exc, "end_lineno", None),
            end_column=getattr(exc, "end_offset", None),
        )
        where = f" at line {exc.lineno}" + (f", column {exc.offset}" if exc.offset else "") if exc.lineno else ""
        return failed(
            ExtractionStatus.SYNTAX_ERROR, "syntax_error", Severity.ERROR,
            f"{type(exc).__name__}: {info.message}{where} (parsed with Python {PARSER_PYTHON_VERSION})",
            syntax_error=info,
        )
    except ValueError as exc:  # e.g. null bytes on Python 3.11
        info = SyntaxErrorInfo(str(exc), None, None, None, None)
        return failed(ExtractionStatus.SYNTAX_ERROR, "syntax_error", Severity.ERROR, f"ValueError: {exc}", syntax_error=info)
    except (RecursionError, MemoryError) as exc:
        return failed(ExtractionStatus.TOO_DEEP, "ast_too_deep", Severity.ERROR, f"Parser gave up: {type(exc).__name__}")

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > cfg.max_ast_nodes:
        return failed(
            ExtractionStatus.TOO_COMPLEX, "ast_too_complex", Severity.ERROR,
            f"{node_count} AST nodes exceed ast.max_ast_nodes={cfg.max_ast_nodes}; not extracted.",
            node_count=node_count,
        )

    ex = _Extractor(path, cfg, started + cfg.max_file_seconds)
    try:
        ex.visit_all(tree.body)
    except _Timeout:
        return failed(
            ExtractionStatus.TIMEOUT, "ast_timeout", Severity.ERROR,
            f"Extraction exceeded ast.max_file_seconds={cfg.max_file_seconds}; partial results discarded.",
            node_count=node_count,
        )
    except RecursionError:
        return failed(
            ExtractionStatus.TOO_DEEP, "ast_too_deep", Severity.ERROR,
            "Expression nesting exceeds the interpreter recursion limit; partial results discarded.",
            node_count=node_count,
        )

    return ModuleAST(
        path=path,
        file_id=fid,
        sha256=sha256,
        status=ExtractionStatus.OK,
        scope_id=scope_id,
        docstring=ex._doc(ast.get_docstring(tree)),
        functions=_sorted(ex.functions, key=lambda f: (f.span, f.symbol_id)),
        classes=_sorted(ex.classes, key=lambda c: (c.span, c.symbol_id)),
        imports=_sorted(ex.imports),
        assignments=_sorted(ex.assignments),
        calls=_sorted(ex.calls),
        returns=_sorted(ex.returns),
        raises=_sorted(ex.raises),
        constructs=_sorted(ex.constructs, key=lambda c: (c.span, c.code)),
        node_count=node_count,
        bindings=_sorted(ex.bindings, key=lambda b: (b.span, b.scope_id, b.name, b.kind.value)),
        references=_sorted(ex.references, key=lambda r: (r.span, r.dotted)),
        dunder_all=tuple(ex.dunder_all) if ex.dunder_all is not None else None,
        dunder_all_status=ex.dunder_all_status,
    )
