"""Data model for static AST extraction (analyzer schema, Stage 2).

Every record is a *syntactic* fact derived from Python's ``ast`` module. No
name, import or call is resolved here (that is Stage 3/4). Expression fields
hold normalized ``ast.unparse`` text, truncated to the configured length.

Source positions follow ``ast``: lines are 1-based, columns are 0-based
UTF-8 byte offsets.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..diagnostics import Diagnostic
from .models import ScanResult

AST_SCHEMA_VERSION = "1"
AST_SCHEMA_REVISION = 2
"""Additive revision within major version 1; see analyzer/serialization.py."""
TRUNCATION_SUFFIX = "...[truncated]"


def to_jsonable(value: Any) -> Any:
    """Recursively convert records/enums/tuples to JSON-compatible values."""
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        if hasattr(value, "to_dict"):
            return getattr(value, "to_dict")()
        return {
            f.name: to_jsonable(getattr(value, f.name))
            for f in dataclasses.fields(value)
            if not f.name.startswith("_")
        }
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    return value


class ExtractionStatus(str, Enum):
    OK = "ok"
    SYNTAX_ERROR = "syntax_error"
    DECODE_ERROR = "decode_error"
    UNREADABLE = "unreadable"
    UNSAFE_PATH = "unsafe_path"
    STALE = "stale"
    """File content changed between scanning and extraction."""
    TOO_COMPLEX = "too_complex"
    """More AST nodes than ``ast.max_ast_nodes``."""
    TOO_DEEP = "too_deep"
    """Nesting exceeded the interpreter's recursion limit."""
    TIMEOUT = "timeout"
    SKIPPED_LIMIT = "skipped_limit"
    """Not attempted because the repository time budget was exhausted."""


class FunctionKind(str, Enum):
    FUNCTION = "function"
    """Defined directly in module scope (possibly under if/try)."""
    METHOD = "method"
    """Defined directly in a class body."""
    NESTED_FUNCTION = "nested_function"
    """Defined inside another function."""


class MethodKind(str, Enum):
    """Determined only from decorator *names*; a shadowed ``staticmethod``
    would be misclassified. Resolution happens in later stages."""

    INSTANCE = "instance"
    CLASS = "class"
    STATIC = "static"
    PROPERTY = "property"


class ClassKind(str, Enum):
    CLASS = "class"
    NESTED_CLASS = "nested_class"
    """Defined inside another class body."""
    LOCAL_CLASS = "local_class"
    """Defined inside a function."""


class ParameterKind(str, Enum):
    POSITIONAL_ONLY = "positional_only"
    POSITIONAL_OR_KEYWORD = "positional_or_keyword"
    VAR_POSITIONAL = "var_positional"
    KEYWORD_ONLY = "keyword_only"
    VAR_KEYWORD = "var_keyword"


class AttributeReceiver(str, Enum):
    INSTANCE = "instance"
    """``self.x = ...`` inside an instance method/property."""
    CLASS = "class"
    """``cls.x = ...`` inside a classmethod."""
    CLASS_BODY = "class_body"
    """``x = ...`` directly in the class body."""


class AssignmentKind(str, Enum):
    ASSIGN = "assign"
    ANN_ASSIGN = "ann_assign"
    AUG_ASSIGN = "aug_assign"
    NAMED_EXPR = "named_expr"


class TargetKind(str, Enum):
    NAME = "name"
    ATTRIBUTE = "attribute"
    SUBSCRIPT = "subscript"
    STARRED = "starred"
    OTHER = "other"


class ImportKind(str, Enum):
    IMPORT = "import"
    FROM = "from"


class BindingKind(str, Enum):
    """How a name becomes bound in a scope (Python binding operations)."""

    FUNCTION = "function"
    CLASS = "class"
    IMPORT = "import"
    WILDCARD_IMPORT = "wildcard_import"
    PARAMETER = "parameter"
    ASSIGNMENT = "assignment"
    ANNOTATION = "annotation"
    """``x: T`` without a value: makes ``x`` local but assigns nothing."""
    AUG_ASSIGNMENT = "aug_assignment"
    NAMED_EXPR = "named_expr"
    FOR_TARGET = "for_target"
    WITH_TARGET = "with_target"
    EXCEPT_TARGET = "except_target"
    MATCH_CAPTURE = "match_capture"
    DELETE = "delete"
    TYPE_ALIAS = "type_alias"


class ConstructCategory(str, Enum):
    DYNAMIC = "dynamic"
    """Behaviour that static analysis cannot fully describe."""
    NOT_EXTRACTED = "not_extracted"
    """Syntax recognized but whose contents are not (fully) recorded."""
    REDEFINITION = "redefinition"


@dataclass(frozen=True, order=True)
class SourceSpan:
    line: int
    column: int
    end_line: int
    end_column: int


@dataclass(frozen=True)
class Parameter:
    name: str
    kind: ParameterKind
    annotation: str | None
    default: str | None
    span: SourceSpan


@dataclass(frozen=True)
class Decorator:
    expression: str
    dotted_name: str | None
    """``a.b.c`` when the decorator (or the callee of a decorator call) is a
    plain dotted name, else ``None``."""
    span: SourceSpan


@dataclass(frozen=True)
class FunctionInfo:
    symbol_id: str
    name: str
    qualname: str
    kind: FunctionKind
    is_async: bool
    method_kind: MethodKind | None
    parent_id: str
    class_id: str | None
    """Owning class for methods; ``None`` otherwise."""
    parameters: tuple[Parameter, ...]
    return_annotation: str | None
    decorators: tuple[Decorator, ...]
    docstring: str | None
    span: SourceSpan
    guards: tuple[str, ...]
    """Enclosing control-flow context *within the parent scope*."""
    conditional: bool
    is_generator: bool
    global_names: tuple[str, ...]
    nonlocal_names: tuple[str, ...]
    type_params: tuple[str, ...]
    child_ids: tuple[str, ...]


@dataclass(frozen=True)
class AttributeInfo:
    name: str
    receiver: AttributeReceiver
    defined_in: str
    """Symbol ID of the method (or the class, for class-body assignments)."""
    annotation: str | None
    span: SourceSpan


@dataclass(frozen=True)
class KeywordArg:
    name: str | None
    """``None`` for ``**kwargs`` expansion."""
    value: str


@dataclass(frozen=True)
class ClassInfo:
    symbol_id: str
    name: str
    qualname: str
    kind: ClassKind
    parent_id: str
    bases: tuple[str, ...]
    keywords: tuple[KeywordArg, ...]
    decorators: tuple[Decorator, ...]
    docstring: str | None
    span: SourceSpan
    guards: tuple[str, ...]
    conditional: bool
    method_ids: tuple[str, ...]
    nested_class_ids: tuple[str, ...]
    attributes: tuple[AttributeInfo, ...]
    type_params: tuple[str, ...]
    child_ids: tuple[str, ...]

    @property
    def instance_attribute_names(self) -> tuple[str, ...]:
        return tuple(sorted({a.name for a in self.attributes if a.receiver is AttributeReceiver.INSTANCE}))


@dataclass(frozen=True)
class ImportedName:
    name: str
    asname: str | None


@dataclass(frozen=True)
class ImportInfo:
    kind: ImportKind
    module: str | None
    """``from <module> import ...``; ``None`` for ``from . import x`` and for
    plain ``import`` statements (whose modules are in ``names``)."""
    level: int
    names: tuple[ImportedName, ...]
    is_wildcard: bool
    scope_id: str
    span: SourceSpan
    guards: tuple[str, ...]
    conditional: bool
    import_id: str = ""
    """``import:<path>:<line>:<col>``; referenced by :class:`NameBinding`."""


@dataclass(frozen=True)
class AssignTarget:
    text: str
    kind: TargetKind
    name: str | None
    """Bound identifier for ``name``/``starred`` targets."""


@dataclass(frozen=True)
class AssignmentInfo:
    kind: AssignmentKind
    targets: tuple[AssignTarget, ...]
    annotation: str | None
    value: str | None
    operator: str | None
    scope_id: str
    span: SourceSpan
    guards: tuple[str, ...]
    conditional: bool


@dataclass(frozen=True)
class CallInfo:
    callee: str
    dotted_name: str | None
    scope_id: str
    span: SourceSpan
    positional_count: int
    keyword_names: tuple[str, ...]
    has_star_args: bool
    has_star_kwargs: bool
    literal_first_arg: str | None = None
    """First positional argument when it is a string literal (used to link
    ``importlib.import_module("x")``); otherwise ``None``."""


@dataclass(frozen=True)
class ReturnInfo:
    scope_id: str
    span: SourceSpan
    value: str | None


@dataclass(frozen=True)
class RaiseInfo:
    scope_id: str
    span: SourceSpan
    exception: str | None
    cause: str | None
    is_reraise: bool


@dataclass(frozen=True)
class ConstructNote:
    code: str
    category: ConstructCategory
    message: str
    scope_id: str
    span: SourceSpan


@dataclass(frozen=True)
class NameBinding:
    """One syntactic binding of ``name`` in scope ``scope_id``.

    Comprehension targets and lambda parameters are not recorded: they bind
    in their own (unrecorded) scopes.
    """

    name: str
    kind: BindingKind
    scope_id: str
    span: SourceSpan
    guards: tuple[str, ...]
    conditional: bool
    definition_id: str | None = None
    """Symbol ID for ``function``/``class`` bindings."""
    import_id: str | None = None
    imported_name: str | None = None
    """For ``import`` bindings: the dotted module (``import a.b``) or the
    imported member name (``from m import n``)."""


@dataclass(frozen=True)
class NameReference:
    """A name read (``Load``) or a dotted chain such as ``os.path.join``.

    ``inner_bound`` is true when the root name is bound by an enclosing
    comprehension or lambda, i.e. it is local to that unrecorded scope.
    """

    name: str
    dotted: str
    scope_id: str
    span: SourceSpan
    inner_bound: bool = False


@dataclass(frozen=True)
class SyntaxErrorInfo:
    message: str
    line: int | None
    column: int | None
    end_line: int | None
    end_column: int | None


@dataclass(frozen=True)
class ModuleAST:
    path: str
    file_id: str
    sha256: str | None
    status: ExtractionStatus
    scope_id: str
    docstring: str | None = None
    functions: tuple[FunctionInfo, ...] = ()
    classes: tuple[ClassInfo, ...] = ()
    imports: tuple[ImportInfo, ...] = ()
    assignments: tuple[AssignmentInfo, ...] = ()
    calls: tuple[CallInfo, ...] = ()
    returns: tuple[ReturnInfo, ...] = ()
    raises: tuple[RaiseInfo, ...] = ()
    constructs: tuple[ConstructNote, ...] = ()
    syntax_error: SyntaxErrorInfo | None = None
    diagnostics: tuple[Diagnostic, ...] = ()
    node_count: int | None = None
    bindings: tuple[NameBinding, ...] = ()
    references: tuple[NameReference, ...] = ()
    dunder_all: tuple[str, ...] | None = None
    dunder_all_status: str = "absent"
    """``absent``, ``static`` (literal list/tuple of strings assigned once,
    unconditionally, possibly extended by literal ``+=``) or ``dynamic``."""

    def get_function(self, qualname: str) -> FunctionInfo | None:
        return next((f for f in self.functions if f.qualname == qualname), None)

    def get_class(self, qualname: str) -> ClassInfo | None:
        return next((c for c in self.classes if c.qualname == qualname), None)

    def counts(self) -> dict[str, int]:
        return {
            "functions": len(self.functions),
            "classes": len(self.classes),
            "imports": len(self.imports),
            "assignments": len(self.assignments),
            "calls": len(self.calls),
            "returns": len(self.returns),
            "raises": len(self.raises),
            "constructs": len(self.constructs),
            "bindings": len(self.bindings),
            "references": len(self.references),
        }

    def to_dict(self) -> dict[str, Any]:
        d = {
            f.name: to_jsonable(getattr(self, f.name))
            for f in dataclasses.fields(self)
            if f.name not in ("diagnostics",)
        }
        d["diagnostics"] = [x.to_dict() for x in self.diagnostics]
        d["counts"] = self.counts()
        for c, raw in zip(self.classes, d["classes"]):
            raw["instance_attribute_names"] = list(c.instance_attribute_names)
        return d


@dataclass(frozen=True)
class RepositoryAST:
    scan: ScanResult
    modules: tuple[ModuleAST, ...]
    diagnostics: tuple[Diagnostic, ...]
    ast_config_fingerprint: str
    parser_python_version: str
    """Grammar used by ``ast.parse``; newer syntax fails on older interpreters."""
    truncated: bool = False
    schema_version: str = AST_SCHEMA_VERSION
    schema_revision: int = AST_SCHEMA_REVISION

    def get(self, path: str) -> ModuleAST | None:
        return next((m for m in self.modules if m.path == path), None)

    def stats(self) -> dict[str, Any]:
        by_status: dict[str, int] = {}
        totals: dict[str, int] = {}
        for m in self.modules:
            by_status[m.status.value] = by_status.get(m.status.value, 0) + 1
            for k, v in m.counts().items():
                totals[k] = totals.get(k, 0) + v
        return {
            "modules": len(self.modules),
            "modules_by_status": dict(sorted(by_status.items())),
            "totals": dict(sorted(totals.items())),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "schema_revision": self.schema_revision,
            "kind": "projecttrans_rl.ast_extraction",
            "evidence": "static_syntax_only",
            "parser_python_version": self.parser_python_version,
            "ast_config_fingerprint": self.ast_config_fingerprint,
            "truncated": self.truncated,
            "stats": self.stats(),
            "scan": self.scan.to_dict(),
            "modules": [m.to_dict() for m in self.modules],
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False) + "\n"
