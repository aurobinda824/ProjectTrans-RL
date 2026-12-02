"""Optional Hugging Face tokenizer layer for exact token budgets (Stage 6).

This module is the only place that imports ``transformers`` /
``huggingface_hub``, and only inside :func:`load_hf_token_counter`; importing
it (or the rest of the package) never requires ML dependencies.

Only tokenizer files are downloaded (``snapshot_download`` with an explicit
allow-list); model weights are never fetched. ``trust_remote_code`` is
always ``False``. There is **no** silent fallback: if the tokenizer cannot
be loaded, :class:`TokenizerUnavailableError` is raised.

Install with ``pip install -e ".[tokenizer]"``.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "TOKENIZER_FILES",
    "HFTokenCounter",
    "TokenizerIdentity",
    "TokenizerUnavailableError",
    "load_hf_token_counter",
]

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "config.json",
    "generation_config.json",
    "LICENSE",
)
"""Allow-list for downloads. Weights (``*.safetensors``, ``*.bin``) are never
requested."""

_HASHED = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
           "special_tokens_map.json", "added_tokens.json")


class TokenizerUnavailableError(RuntimeError):
    """The exact tokenizer could not be loaded (missing dependency, network,
    unknown revision, corrupted files...)."""


@dataclass(frozen=True)
class TokenizerIdentity:
    model_id: str
    requested_revision: str | None
    resolved_revision: str | None
    """Commit hash of the snapshot actually loaded (``None`` for a plain local
    directory)."""
    pinned: bool
    """True when the requested revision was a full commit hash."""
    tokenizer_class: str
    vocab_size: int
    model_max_length: int | None
    files_sha256: str
    """SHA-256 over the sorted (file name, file SHA-256) pairs of the
    tokenizer files that define tokenization."""
    transformers_version: str
    add_special_tokens: bool
    special_tokens: dict[str, str | None]
    chat_template_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HFTokenCounter:
    """Exact token counter backed by a Hugging Face tokenizer. Counts use
    ``add_special_tokens=False``: the count of the text itself, without
    BOS/EOS or chat-template wrapping (prompt templates are Stage 7)."""

    exact = True

    def __init__(self, tokenizer: Any, identity: TokenizerIdentity) -> None:
        self._tok = tokenizer
        self.identity = identity
        rev = (identity.resolved_revision or "local")[:12]
        self.name = f"hf:{identity.model_id}@{rev}"

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tok(text, add_special_tokens=False)["input_ids"])

    def encode(self, text: str) -> list[int]:
        return list(self._tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=False)

    def render_chat(self, messages: list[dict[str, str]], *, enable_thinking: bool) -> str:
        """The exact prompt text the model sees (chat template applied, with
        the generation prompt). ``enable_thinking`` is passed to the Qwen3
        template (``False`` inserts an empty ``<think></think>`` block)."""
        try:
            return self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=enable_thinking)
        except ImportError as exc:  # transformers needs jinja2 for chat templates
            raise TokenizerUnavailableError(
                f"Chat template rendering failed: {exc}. Install the tokenizer extra: pip install -e \".[tokenizer]\""
            ) from exc

    def count_chat(self, messages: list[dict[str, str]], *, enable_thinking: bool) -> int:
        """Exact prompt tokens for ``messages`` under the model's chat template."""
        return self.count(self.render_chat(messages, enable_thinking=enable_thinking))

    def metadata(self) -> dict[str, Any]:
        return {"kind": "huggingface", "exact": True, **self.identity.to_dict()}


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _files_hash(directory: Path) -> str:
    pairs = [f"{n}:{_sha_file(directory / n)}" for n in sorted(_HASHED) if (directory / n).is_file()]
    if not pairs:
        raise TokenizerUnavailableError(f"no tokenizer files found in {directory}")
    return hashlib.sha256("\n".join(pairs).encode()).hexdigest()


def _is_commit_hash(rev: str | None) -> bool:
    return bool(rev) and len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)  # type: ignore[union-attr]


def load_hf_token_counter(
    model_id: str,
    revision: str | None,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
) -> HFTokenCounter:
    """Load the tokenizer of ``model_id`` at ``revision`` (commit hash
    recommended). ``model_id`` may also be a local directory containing
    tokenizer files.

    Raises:
        TokenizerUnavailableError: with an actionable message; never falls
            back to an approximate counter.
    """
    try:
        import transformers
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch in tests
        raise TokenizerUnavailableError(
            "Exact token counting needs the optional tokenizer dependencies: "
            'pip install -e ".[tokenizer]" (transformers; PyTorch is not required).'
        ) from exc

    local = Path(model_id)
    try:
        if local.is_dir():
            directory, resolved = local, None
        else:
            try:
                from huggingface_hub import snapshot_download
            except ImportError as exc:
                raise TokenizerUnavailableError('huggingface_hub is required: pip install -e ".[tokenizer]"') from exc
            from huggingface_hub.utils import (
                are_progress_bars_disabled,
                disable_progress_bars,
                enable_progress_bars,
            )

            was_disabled = are_progress_bars_disabled()
            disable_progress_bars()
            try:
                kwargs = dict(revision=revision, allow_patterns=list(TOKENIZER_FILES), cache_dir=cache_dir)
                try:  # reuse an already-downloaded snapshot without network access
                    directory = Path(snapshot_download(model_id, local_files_only=True, **kwargs))
                except Exception:
                    if local_files_only:
                        raise
                    directory = Path(snapshot_download(model_id, local_files_only=False, **kwargs))
            finally:
                if not was_disabled:
                    enable_progress_bars()
            resolved = directory.name if directory.parent.name == "snapshots" else None
        tok = AutoTokenizer.from_pretrained(str(directory), trust_remote_code=False)
    except TokenizerUnavailableError:
        raise
    except Exception as exc:  # network, missing revision, corrupt files, ...
        raise TokenizerUnavailableError(
            f"Could not load tokenizer for {model_id!r} at revision {revision!r}: "
            f"{type(exc).__name__}: {exc}. No approximate fallback is used; fix access or use "
            "context.tokenizer = \"approximate\" explicitly."
        ) from exc

    template = getattr(tok, "chat_template", None)
    identity = TokenizerIdentity(
        model_id=model_id,
        requested_revision=revision,
        resolved_revision=resolved,
        pinned=_is_commit_hash(revision) and resolved == revision,
        tokenizer_class=type(tok).__name__,
        vocab_size=len(tok),
        model_max_length=int(tok.model_max_length) if getattr(tok, "model_max_length", None) else None,
        files_sha256=_files_hash(directory),
        transformers_version=transformers.__version__,
        add_special_tokens=False,
        special_tokens={k: (str(v) if v is not None else None) for k, v in sorted({
            "bos_token": tok.bos_token, "eos_token": tok.eos_token,
            "pad_token": tok.pad_token, "unk_token": tok.unk_token}.items())},
        chat_template_sha256=hashlib.sha256(template.encode()).hexdigest() if isinstance(template, str) else None,
    )
    return HFTokenCounter(tok, identity)
