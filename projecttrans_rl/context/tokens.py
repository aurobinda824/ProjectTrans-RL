"""Token counting for context budgets.

The package must not import a model tokenizer locally, so the default is an
approximate, deliberately conservative character-based counter. A model
tokenizer (Stage 6) can be supplied through the :class:`TokenCounter`
protocol; the counter's ``name`` is recorded in every context bundle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Protocol

if TYPE_CHECKING:
    from ..config.schema import ContextConfig, ModelConfig

__all__ = ["ApproxTokenCounter", "CallableTokenCounter", "TokenCounter", "counter_from_config", "counter_metadata"]


class TokenCounter(Protocol):
    """``name`` identifies the counter; ``exact`` (optional, default False)
    says whether counts come from the model tokenizer; ``metadata()``
    (optional) is recorded in every context bundle."""

    name: str

    def count(self, text: str) -> int: ...


def counter_metadata(counter: TokenCounter) -> dict[str, Any]:
    meta = getattr(counter, "metadata", None)
    data = dict(meta()) if callable(meta) else {"kind": "custom"}
    data.setdefault("name", counter.name)
    data.setdefault("exact", bool(getattr(counter, "exact", False)))
    return data


def counter_from_config(context: "ContextConfig", model: "ModelConfig", **kwargs: Any) -> TokenCounter:
    """Build the configured counter. ``context.tokenizer == "qwen"`` loads the
    exact tokenizer of ``model.model_id`` at ``model.tokenizer_revision`` (or
    ``model.revision``) and raises ``TokenizerUnavailableError`` on failure -
    there is no fallback."""
    if context.tokenizer == "approximate":
        return ApproxTokenCounter(context.chars_per_token)
    from ..translator.tokenizer import load_hf_token_counter

    return load_hf_token_counter(model.model_id, model.tokenizer_revision or model.revision, **kwargs)


@dataclass(frozen=True)
class ApproxTokenCounter:
    """``ceil(len(text) / chars_per_token)``. Not exact for any tokenizer."""

    chars_per_token: float = 3.0
    exact = False

    @property
    def name(self) -> str:
        return f"approx_chars_per_token={self.chars_per_token}"

    def metadata(self) -> dict[str, Any]:
        return {"kind": "approximate", "exact": False, "chars_per_token": self.chars_per_token}

    def count(self, text: str) -> int:
        return math.ceil(len(text) / self.chars_per_token) if text else 0


@dataclass(frozen=True)
class CallableTokenCounter:
    """Wrap any ``str -> int`` function, e.g. a Hugging Face tokenizer's
    ``lambda s: len(tok(s).input_ids)``."""

    name: str
    fn: Callable[[str], int]
    exact: bool = False

    def count(self, text: str) -> int:
        return int(self.fn(text))

    def metadata(self) -> dict[str, Any]:
        return {"kind": "callable", "exact": self.exact}
