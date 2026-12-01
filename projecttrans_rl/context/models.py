"""Context bundle records (Stage 5).

Every :class:`ContextItem` carries :class:`Provenance` entries naming the
file, symbol and line range each fact came from, and a :class:`FactKind`
separating static analysis facts from configured text and previously
generated artifacts. ``inferred`` exists in the vocabulary but nothing in
this package produces it: no LLM is used to describe code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..analyzer.ast_models import to_jsonable

__all__ = [
    "CONTEXT_SCHEMA_REVISION",
    "CONTEXT_SCHEMA_VERSION",
    "ContextBudgetError",
    "ContextBundle",
    "ContextError",
    "ContextItem",
    "FactKind",
    "OmittedItem",
    "Provenance",
    "SECTION_ORDER",
]

CONTEXT_SCHEMA_VERSION = "1"
CONTEXT_SCHEMA_REVISION = 1

SECTION_ORDER = (
    "target_source",
    "target_notes",
    "target_overview",
    "conventions",
    "dependency_used_interfaces",
    "translated_dependencies",
    "dependency_interfaces",
    "dependants",
    "neighbourhood_interfaces",
    "project_overview",
)


class ContextError(Exception):
    """Target cannot be contextualized (unknown, stale, unreadable...)."""


class ContextBudgetError(ContextError):
    """Required items alone exceed the token budget."""


class FactKind(str, Enum):
    STATIC = "static"
    """Derived deterministically from the source repository (Stages 1-4)."""
    CONFIGURED = "configured"
    """Supplied by configuration (e.g. target conventions)."""
    GENERATED = "generated"
    """Previously generated artifacts supplied by the caller (e.g. translated
    dependency headers); not verified by this package."""
    INFERRED = "inferred"
    """Reserved for model-written descriptions; never produced here."""


@dataclass(frozen=True)
class Provenance:
    fact_kind: FactKind
    source: str
    """``source_file``, ``interface``, ``module_graph``, ``call_graph``,
    ``reference_index``, ``config`` or ``translated_artifact``."""
    path: str | None = None
    symbol_id: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class ContextItem:
    item_id: str
    section: str
    priority: int
    required: bool
    title: str
    text: str
    tokens: int
    provenance: tuple[Provenance, ...]


@dataclass(frozen=True)
class OmittedItem:
    item_id: str
    section: str
    priority: int
    tokens: int | None
    reason: str


@dataclass(frozen=True)
class ContextBundle:
    target_node_id: str
    target_path: str
    target_module_names: tuple[str, ...]
    source_language: str
    target_language: str
    max_tokens: int
    used_tokens: int
    token_counter: str
    items: tuple[ContextItem, ...]
    """Included items in render order (section order, then priority/id)."""
    omitted: tuple[OmittedItem, ...]
    redactions: dict[str, int]
    manifest_sha256: str
    config_fingerprint: str
    schema_version: str = CONTEXT_SCHEMA_VERSION
    schema_revision: int = CONTEXT_SCHEMA_REVISION

    def render(self) -> str:
        """Deterministic plain-text rendering (prompt construction is Stage 6)."""
        parts = []
        for item in self.items:
            parts.append(f"### {item.title}\n{item.text.rstrip()}\n")
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        d = {k: to_jsonable(getattr(self, k)) for k in self.__dataclass_fields__}
        d["kind"] = "projecttrans_rl.context_bundle"
        return d

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False) + "\n"
