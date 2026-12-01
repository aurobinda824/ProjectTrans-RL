"""Project context construction and token-budget-aware retrieval (Stage 5).

Builds bounded, provenance-tracked context bundles for one translation unit
from a written project manifest. No model is loaded; token counts use a
pluggable counter (approximate by default).
"""

from .builder import build_context
from .models import (
    CONTEXT_SCHEMA_REVISION,
    CONTEXT_SCHEMA_VERSION,
    ContextBudgetError,
    ContextBundle,
    ContextError,
    ContextItem,
    FactKind,
    OmittedItem,
    Provenance,
)
from .redaction import Redactor
from .tokens import ApproxTokenCounter, CallableTokenCounter, TokenCounter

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
    "build_context",
]
