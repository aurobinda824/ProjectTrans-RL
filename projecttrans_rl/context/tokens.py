"""Token counting for context budgets.

The package must not import a model tokenizer locally, so the default is an
approximate, deliberately conservative character-based counter. A model
tokenizer (Stage 6) can be supplied through the :class:`TokenCounter`
protocol; the counter's ``name`` is recorded in every context bundle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Protocol

__all__ = ["ApproxTokenCounter", "CallableTokenCounter", "TokenCounter"]


class TokenCounter(Protocol):
    name: str

    def count(self, text: str) -> int: ...


@dataclass(frozen=True)
class ApproxTokenCounter:
    """``ceil(len(text) / chars_per_token)``. Not exact for any tokenizer."""

    chars_per_token: float = 3.0

    @property
    def name(self) -> str:
        return f"approx_chars_per_token={self.chars_per_token}"

    def count(self, text: str) -> int:
        return math.ceil(len(text) / self.chars_per_token) if text else 0


@dataclass(frozen=True)
class CallableTokenCounter:
    """Wrap any ``str -> int`` function, e.g. a Hugging Face tokenizer's
    ``lambda s: len(tok(s).input_ids)``."""

    name: str
    fn: Callable[[str], int]

    def count(self, text: str) -> int:
        return int(self.fn(text))
