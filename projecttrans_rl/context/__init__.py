"""Project context construction and token-budget-aware retrieval (Stage 5).

Builds bounded, provenance-tracked context bundles for one translation unit
from a written project manifest. No model is loaded; token counts use a
pluggable counter (approximate by default).
"""

from .builder import build_context, build_context_result, read_verified_source
from .models import (
    CONTEXT_SCHEMA_REVISION,
    CONTEXT_SCHEMA_VERSION,
    ContextBudgetError,
    ContextBudgetExceeded,
    ContextBundle,
    ContextError,
    ContextItem,
    FactKind,
    OmittedItem,
    Provenance,
)
from .redaction import Redactor
from .tokens import ApproxTokenCounter, CallableTokenCounter, TokenCounter, counter_from_config, counter_metadata

__all__ = [
    "CONTEXT_SCHEMA_REVISION",
    "CONTEXT_SCHEMA_VERSION",
    "ApproxTokenCounter",
    "CallableTokenCounter",
    "ContextBudgetError",
    "ContextBundle",
    "ContextError",
    "ContextItem",
    "FactKind",
    "OmittedItem",
    "Provenance",
    "Redactor",
    "TokenCounter",
    "ContextBudgetExceeded",
    "build_context",
    "build_context_result",
    "counter_from_config",
    "counter_metadata",
    "read_verified_source",
]
