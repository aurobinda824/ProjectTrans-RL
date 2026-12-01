"""Reading analyzer JSON artifacts back into typed records.

Schema contract (applies to every analyzer artifact: scan, AST, resolution)
----------------------------------------------------------------------------

* ``schema_version`` is the **major** version (a string, currently ``"1"``).
  It changes only for incompatible changes: removing/renaming a field,
  changing a field's type or meaning, or changing ID formats.
* ``schema_revision`` (an integer) counts **additive** changes within a
  major version: new optional fields with defaults, new enum values, or new
  evidence tags. Artifacts written before the revision field existed are
  revision 1.
* Readers must ignore unknown keys and apply defaults for missing optional
  keys. Fields that did not exist in an artifact's revision mean "not
  recorded", not "empty"; consumers that need them check the revision
  (e.g. :func:`require_revision`).

AST revisions: 1 = Stage 2 (commit 70c971e); 2 = adds ``bindings``,
``references``, ``dunder_all``/``dunder_all_status``, ``ImportInfo.import_id``
and ``CallInfo.literal_first_arg``.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import types
import typing
from enum import Enum
from typing import Any, TypeVar, Union

from .ast_models import AST_SCHEMA_REVISION, AST_SCHEMA_VERSION, ModuleAST, RepositoryAST

__all__ = [
    "SchemaCompatibilityError",
    "from_jsonable",
    "load_module_ast",
    "load_repository_ast",
    "require_revision",
]

T = TypeVar("T")


class SchemaCompatibilityError(ValueError):
    """Artifact has an unsupported major version or lacks a required revision."""


def _convert(tp: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = typing.get_origin(tp)
    if origin in (Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _convert(args[0], value) if len(args) == 1 else value
    if origin is tuple:
        args = typing.get_args(tp)
        item = args[0] if args else Any
        return tuple(_convert(item, v) for v in value)
    if origin is dict:
        return dict(value)
    if isinstance(tp, type) and issubclass(tp, Enum):
        return tp(value)
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return from_jsonable(tp, value)
    return value


@functools.lru_cache(maxsize=None)
def _plan(cls: type) -> tuple[tuple[str, Any, bool], ...]:
    """(field name, resolved type hint, required) per init field; computed
    once per class because ``typing.get_type_hints`` is expensive."""
    hints = typing.get_type_hints(cls)
    out = []
    for f in dataclasses.fields(cls):
        if f.name.startswith("_") or not f.init:
            continue
        required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING  # type: ignore[misc]
        out.append((f.name, hints[f.name], required))
    return tuple(out)


def from_jsonable(cls: type[T], data: dict[str, Any]) -> T:
    """Build dataclass ``cls`` from JSON data. Unknown keys are ignored;
    missing fields take their defaults (a missing required field raises)."""
    kwargs = {}
    for name, hint, required in _plan(cls):
        if name in data:
            kwargs[name] = _convert(hint, data[name])
        elif required:
            raise SchemaCompatibilityError(f"{cls.__name__}: required field {name!r} missing")
    return cls(**kwargs)


def _check_major(data: dict[str, Any], kind: str, major: str) -> int:
    if data.get("kind") not in (None, kind):
        raise SchemaCompatibilityError(f"expected kind {kind!r}, got {data.get('kind')!r}")
    if str(data.get("schema_version")) != major:
        raise SchemaCompatibilityError(
            f"unsupported schema_version {data.get('schema_version')!r} for {kind} (supported: {major})"
        )
    return int(data.get("schema_revision", 1))


def load_repository_ast(source: str | dict[str, Any]) -> RepositoryAST:
    """Load an AST extraction artifact (any revision of major version 1)."""
    data = json.loads(source) if isinstance(source, str) else source
    revision = _check_major(data, "projecttrans_rl.ast_extraction", AST_SCHEMA_VERSION)
    repo = from_jsonable(RepositoryAST, {**data, "schema_revision": revision})
    return repo


def load_module_ast(data: dict[str, Any]) -> ModuleAST:
    return from_jsonable(ModuleAST, data)


def require_revision(repo: RepositoryAST, minimum: int, purpose: str) -> None:
    if repo.schema_revision < minimum:
        raise SchemaCompatibilityError(
            f"{purpose} needs AST schema revision >= {minimum}, but the artifact is revision "
            f"{repo.schema_revision}; re-run `projecttrans extract` (current revision {AST_SCHEMA_REVISION})."
        )
