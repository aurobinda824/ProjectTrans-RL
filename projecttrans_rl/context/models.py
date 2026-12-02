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
    "ContextBudgetExceeded",
    "ContextBundle",
    "ContextError",
    "ContextItem",
    "FactKind",
    "OmittedItem",
    "Provenance",
    "SECTION_ORDER",
    "render_block",
]

CONTEXT_SCHEMA_VERSION = "1"
CONTEXT_SCHEMA_REVISION = 3
"""Revision 2 (Stage 6): tokenizer metadata, assembled/remaining tokens,
token breakdown, exclusion counts, ``OmittedItem.detail``, structured
``context_budget_exceeded`` results. Revision 3 (Stage 7): ``sections``
(the section filter of an experimental context condition). Additive only."""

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
    """Required items alone exceed the token budget. ``result`` holds the
    structured :class:`ContextBudgetExceeded` record."""

    def __init__(self, message: str, result: "ContextBudgetExceeded | None" = None) -> None:
        super().__init__(message)
        self.result = result


def render_block(title: str, text: str) -> str:
    """The exact text of one item in :meth:`ContextBundle.render` (blocks are
    joined with a single newline). Token counts are taken on this text."""
    return f"### {title}\n{text.rstrip()}\n"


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
    """``budget_exceeded``, ``lower_priority_removed_to_fit``,
    ``duplicate_information``, ``unavailable_source``,
    ``unresolved_dependency``, ``ambiguous_dependency``,
    ``test_module_excluded`` or ``max_dependants``."""
    detail: str = ""


@dataclass(frozen=True)
class ContextBudgetExceeded:
    """Structured result when the target source alone does not fit. No
    partial context is produced."""

    target_node_id: str
    target_path: str
    required_tokens: int
    """Tokens of the target-source block alone."""
    available_budget: int
    token_counter: str
    tokenizer: dict[str, Any]
    suggested_next_action: str
    smallest_sufficient_budget: int | None
    """Smallest budget in ``context.budget_ladder`` that fits the source
    block (other items may still be omitted); ``None`` if none does."""
    status: str = "context_budget_exceeded"
    schema_version: str = CONTEXT_SCHEMA_VERSION
    schema_revision: int = CONTEXT_SCHEMA_REVISION

    def to_dict(self) -> dict[str, Any]:
        d = {k: to_jsonable(getattr(self, k)) for k in self.__dataclass_fields__}
        d["kind"] = "projecttrans_rl.context_budget_exceeded"
        return d

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False) + "\n"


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
    assembled_tokens: int = 0
    """Token count of :meth:`render` as a whole (always <= ``max_tokens``)."""
    remaining_tokens: int = 0
    tokenizer: dict[str, Any] | None = None
    token_counts_exact: bool = False
    token_breakdown: dict[str, int] | None = None
    """Per-section block tokens, ``annotations`` (the ``# path:lines``
    provenance comments inside interface text) and ``separators``
    (``assembled_tokens`` minus the sum of block tokens)."""
    included_count: int = 0
    excluded_count: int = 0
    exclusion_reasons: dict[str, int] | None = None
    sections: tuple[str, ...] | None = None
    """Section filter used to build this bundle (``None`` = all sections)."""

    status: str = "ok"

    def render(self) -> str:
        """Deterministic plain-text rendering (prompt templates are Stage 7)."""
        return "\n".join(render_block(i.title, i.text) for i in self.items)

    def to_dict(self) -> dict[str, Any]:
        d = {k: to_jsonable(getattr(self, k)) for k in self.__dataclass_fields__}
        d["kind"] = "projecttrans_rl.context_bundle"
        return d

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False) + "\n"
