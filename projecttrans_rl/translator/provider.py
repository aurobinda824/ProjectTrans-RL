"""Translation provider interface (Stage 7).

A provider turns chat messages into one completion. Implementations:

* :class:`MockProvider` - scripted responses for tests; no model.
* :class:`PromptCountingProvider` - counts prompt tokens (e.g. with the exact
  Qwen3 chat template) but refuses to generate; used for dry runs.
* :class:`projecttrans_rl.translator.hf_qwen.QwenHFProvider` - Qwen3-8B via
  Hugging Face Transformers on a CUDA GPU (Kaggle); imported lazily.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

from ..config.schema import GenerationConfig, ModelConfig

__all__ = [
    "GenerationResult",
    "GenerationSettings",
    "MockProvider",
    "PromptCountingProvider",
    "ProviderError",
    "TranslationProvider",
    "render_messages_plain",
]

Message = dict[str, str]


class ProviderError(RuntimeError):
    """Generation failed (model unavailable, CUDA OOM, ...). Never retried as
    a format error."""


@dataclass(frozen=True)
class GenerationSettings:
    max_new_tokens: int
    do_sample: bool
    temperature: float
    top_p: float
    top_k: int
    seed: int
    enable_thinking: bool
    min_new_tokens: int = 0
    """Not a config field: used only by measurement experiments (e.g. the
    long-context probe) to force a fixed generation length."""

    @classmethod
    def from_config(cls, gen: GenerationConfig, model: ModelConfig) -> "GenerationSettings":
        return cls(gen.max_new_tokens, gen.do_sample, gen.temperature, gen.top_p, gen.top_k, gen.seed,
                   model.enable_thinking)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationResult:
    text: str
    finish_reason: str
    """``stop`` (end-of-sequence token generated) or ``length``
    (``max_new_tokens`` reached: output is truncated)."""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
    """Provider measurements, e.g. peak GPU memory."""


@runtime_checkable
class TranslationProvider(Protocol):
    name: str
    can_generate: bool

    def metadata(self) -> dict[str, Any]: ...

    def count_prompt_tokens(self, messages: Sequence[Message], settings: GenerationSettings) -> int | None:
        """Exact prompt length (chat template included) or ``None`` if unknown."""
        ...

    def generate(self, messages: Sequence[Message], settings: GenerationSettings) -> GenerationResult: ...


def render_messages_plain(messages: Sequence[Message]) -> str:
    """Template-free rendering used only for approximate counting."""
    return "\n".join(f"<{m['role']}>\n{m['content']}" for m in messages)


class MockProvider:
    """Deterministic scripted provider for tests and pipeline smoke runs.

    ``responses`` items are used in call order; each is a string (finish
    reason ``stop``), a :class:`GenerationResult`, an exception instance to
    raise, or a callable ``(messages, call_index) -> str | GenerationResult``.
    The last item is reused when the script runs out.
    """

    can_generate = True

    def __init__(self, responses: Sequence[Any], *, name: str = "mock",
                 token_counter: Callable[[str], int] | None = None) -> None:
        if not responses:
            raise ValueError("MockProvider needs at least one scripted response")
        self.responses = list(responses)
        self.name = name
        self.calls: list[list[Message]] = []
        self._count = token_counter

    def metadata(self) -> dict[str, Any]:
        return {"kind": "mock", "name": self.name, "model_id": None,
                "note": "scripted responses; not a model - results say nothing about translation quality"}

    def count_prompt_tokens(self, messages: Sequence[Message], settings: GenerationSettings) -> int | None:
        return self._count(render_messages_plain(messages)) if self._count else None

    def generate(self, messages: Sequence[Message], settings: GenerationSettings) -> GenerationResult:
        idx = len(self.calls)
        self.calls.append([dict(m) for m in messages])
        item = self.responses[min(idx, len(self.responses) - 1)]
        if callable(item) and not isinstance(item, GenerationResult):
            item = item(messages, idx)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, GenerationResult):
            return item
        return GenerationResult(str(item), "stop", self.count_prompt_tokens(messages, settings), None, 0.0)


class PromptCountingProvider:
    """Counts prompt tokens with ``count_chat(messages, enable_thinking=...)``
    (e.g. :meth:`HFTokenCounter.count_chat`); never generates."""

    can_generate = False

    def __init__(self, counter: Any) -> None:
        if not hasattr(counter, "count_chat"):
            raise TypeError("counter must provide count_chat(messages, enable_thinking=...)")
        self.counter = counter
        self.name = f"prompt-count:{getattr(counter, 'name', 'counter')}"

    def metadata(self) -> dict[str, Any]:
        meta = getattr(self.counter, "metadata", None)
        return {"kind": "prompt_counting", "name": self.name,
                "tokenizer": meta() if callable(meta) else None}

    def count_prompt_tokens(self, messages: Sequence[Message], settings: GenerationSettings) -> int | None:
        start = time.perf_counter()
        n = self.counter.count_chat(list(messages), enable_thinking=settings.enable_thinking)
        self.last_count_seconds = time.perf_counter() - start
        return n

    def generate(self, messages: Sequence[Message], settings: GenerationSettings) -> GenerationResult:
        raise ProviderError("PromptCountingProvider never generates (dry run)")
