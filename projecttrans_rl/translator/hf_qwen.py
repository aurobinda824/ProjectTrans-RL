"""Qwen3-8B provider via Hugging Face Transformers (Stage 7, Kaggle GPU).

Importing this module is cheap: ``torch``/``transformers``/``bitsandbytes``
are imported only in :meth:`QwenHFProvider.load`. Local tests never load the
model; the pure helpers below are unit-tested instead.

Fixed choices (CLAUDE.md §2, §7, §8):

* ``Qwen/Qwen3-8B`` at the pinned revision, ``trust_remote_code=False``.
* BitsAndBytes 4-bit NF4, FP16 compute (T4 has no BF16).
* One GPU (``model.device``, default 0) via ``device_map={"": device}``;
  never ``device_map="auto"``, no sharding, no pooling of two T4s.
* Generation settings come only from :class:`GenerationSettings`. The model's
  own ``generation_config.json`` samples (T=0.6, top_k=20); recent
  Transformers versions fill "unset" fields from it, and ``do_sample=False``
  is indistinguishable from unset. The provider therefore *replaces*
  ``model.generation_config`` with an explicit config before generating and
  records the effective config.
"""

from __future__ import annotations

import platform
import time
from typing import Any, Sequence

from ..config.schema import ModelConfig
from .provider import GenerationResult, GenerationSettings, ProviderError

__all__ = ["QwenHFProvider", "build_generation_kwargs", "finish_reason", "runtime_report", "trim_stop_tokens"]

Message = dict[str, str]


def build_generation_kwargs(settings: GenerationSettings, eos_token_ids: Sequence[int], pad_token_id: int | None) -> dict[str, Any]:
    """Keyword arguments for ``transformers.GenerationConfig``. Greedy unless
    ``settings.do_sample``; sampling parameters are only set when sampling."""
    kw: dict[str, Any] = {
        "max_new_tokens": settings.max_new_tokens,
        "do_sample": settings.do_sample,
        "eos_token_id": list(eos_token_ids),
        "pad_token_id": pad_token_id if pad_token_id is not None else (list(eos_token_ids) or [None])[0],
        "num_beams": 1,
    }
    if settings.do_sample:
        kw.update(temperature=settings.temperature, top_p=settings.top_p, top_k=settings.top_k or None)
    else:
        # Neutral values so no "sampling flag set but do_sample=False" warnings
        # and nothing is inherited from the model's sampling defaults.
        kw.update(temperature=1.0, top_p=1.0, top_k=None)
    return kw


def finish_reason(new_token_ids: Sequence[int], eos_token_ids: Sequence[int], max_new_tokens: int) -> str:
    """``stop`` if an end-of-sequence token was generated, else ``length`` when
    the budget was exhausted. Anything else is reported as ``stop`` only if
    generation ended early (e.g. a stopping criterion)."""
    eos = set(eos_token_ids)
    if any(t in eos for t in new_token_ids):
        return "stop"
    return "length" if len(new_token_ids) >= max_new_tokens else "stop"


def trim_stop_tokens(new_token_ids: Sequence[int], eos_token_ids: Sequence[int]) -> list[int]:
    """Tokens before the first end-of-sequence token."""
    eos = set(eos_token_ids)
    out: list[int] = []
    for t in new_token_ids:
        if t in eos:
            break
        out.append(t)
    return out


def _version(module: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(module)
    except Exception:
        return None


def runtime_report() -> dict[str, Any]:
    """Versions and GPU facts for experiment metadata (works without torch)."""
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: _version(p) for p in ("torch", "transformers", "accelerate", "bitsandbytes", "peft", "trl",
                                              "datasets", "huggingface_hub")},
        "cuda_available": False,
        "gpus": [],
    }
    try:
        import torch
    except ImportError:
        info["torch_error"] = "torch not installed"
        return info
    info["torch_cuda"] = getattr(torch.version, "cuda", None)
    info["cuda_available"] = bool(torch.cuda.is_available())
    if info["cuda_available"]:
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            cap = torch.cuda.get_device_capability(i)
            info["gpus"].append({"index": i, "name": torch.cuda.get_device_name(i), "capability": f"{cap[0]}.{cap[1]}",
                                 "total_bytes": int(total), "free_bytes": int(free),
                                 "bf16_supported": bool(cap[0] >= 8)})
    return info


class QwenHFProvider:
    """Single-GPU 4-bit Qwen3 provider. Call :meth:`load` once (or use
    :meth:`from_config`), then :meth:`generate` per prompt."""

    can_generate = True

    def __init__(self, model_cfg: ModelConfig, *, cache_dir: str | None = None, local_files_only: bool = False) -> None:
        self.cfg = model_cfg
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.name = f"hf:{model_cfg.model_id}@{(model_cfg.revision or 'unpinned')[:12]}"
        self.model: Any = None
        self.counter: Any = None
        self._meta: dict[str, Any] = {}

    @classmethod
    def from_config(cls, model_cfg: ModelConfig, **kwargs: Any) -> "QwenHFProvider":
        p = cls(model_cfg, **kwargs)
        p.load()
        return p

    # -- loading -----------------------------------------------------------

    def load(self) -> None:
        cfg = self.cfg
        if cfg.trust_remote_code:
            raise ProviderError("trust_remote_code=True is not allowed without a documented, verified requirement")
        if cfg.compute_dtype != "float16":
            raise ProviderError("Stage 7 targets T4 GPUs: model.compute_dtype must be float16")
        try:
            import torch
            import transformers
            from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        except ImportError as exc:
            raise ProviderError("QwenHFProvider needs torch, transformers, accelerate and bitsandbytes "
                                "(preinstalled on Kaggle; see requirements-kaggle.txt)") from exc
        if not torch.cuda.is_available():
            raise ProviderError("CUDA is not available; Qwen3-8B 4-bit inference needs a GPU (use the Kaggle notebook)")
        if cfg.device >= torch.cuda.device_count():
            raise ProviderError(f"model.device={cfg.device} but only {torch.cuda.device_count()} CUDA device(s) exist")

        from .tokenizer import load_hf_token_counter

        self.counter = load_hf_token_counter(cfg.model_id, cfg.tokenizer_revision or cfg.revision,
                                             cache_dir=self.cache_dir, local_files_only=self.local_files_only)
        dev = torch.device("cuda", cfg.device)
        quant = BitsAndBytesConfig(load_in_4bit=cfg.load_in_4bit, bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
                                   bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=False)
        dtype_key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        torch.cuda.reset_peak_memory_stats(dev)
        free_before, total = torch.cuda.mem_get_info(dev)
        t0 = time.perf_counter()
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                cfg.model_id, revision=cfg.revision, quantization_config=quant, device_map={"": cfg.device},
                trust_remote_code=False, attn_implementation=cfg.attn_implementation, cache_dir=self.cache_dir,
                local_files_only=self.local_files_only, **{dtype_key: torch.float16})
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise ProviderError(f"cuda_oom while loading {cfg.model_id}: {exc}") from exc
        except Exception as exc:
            raise ProviderError(f"could not load {cfg.model_id}@{cfg.revision}: {type(exc).__name__}: {exc}") from exc
        self.model.eval()
        load_s = time.perf_counter() - t0
        free_after, _ = torch.cuda.mem_get_info(dev)
        cap = torch.cuda.get_device_capability(dev)
        self._meta = {
            "kind": "huggingface_qwen",
            "name": self.name,
            "model_id": cfg.model_id,
            "requested_revision": cfg.revision,
            "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "tokenizer": self.counter.metadata(),
            "quantization": {"load_in_4bit": cfg.load_in_4bit, "bnb_4bit_quant_type": cfg.bnb_4bit_quant_type,
                             "bnb_4bit_compute_dtype": "float16", "bnb_4bit_use_double_quant": False},
            "attn_implementation": cfg.attn_implementation,
            "device": {"index": cfg.device, "name": torch.cuda.get_device_name(dev), "capability": f"{cap[0]}.{cap[1]}",
                       "total_bytes": int(total)},
            "trust_remote_code": False,
            "context_window": cfg.context_window,
            "load_seconds": round(load_s, 2),
            "memory_after_load": {"allocated_bytes": int(torch.cuda.memory_allocated(dev)),
                                  "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(dev)),
                                  "device_used_bytes_delta": int(free_before - free_after)},
            "runtime": runtime_report(),
        }

    # -- provider protocol --------------------------------------------------

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta) if self._meta else {"kind": "huggingface_qwen", "name": self.name, "loaded": False}

    def _require_loaded(self) -> None:
        if self.model is None or self.counter is None:
            raise ProviderError("QwenHFProvider.load() has not been called")

    def count_prompt_tokens(self, messages: Sequence[Message], settings: GenerationSettings) -> int | None:
        self._require_loaded()
        return self.counter.count_chat(list(messages), enable_thinking=settings.enable_thinking)

    def generate(self, messages: Sequence[Message], settings: GenerationSettings) -> GenerationResult:
        self._require_loaded()
        import torch
        from transformers import GenerationConfig

        tok = self.counter._tok
        dev = torch.device("cuda", self.cfg.device)
        prompt = self.counter.render_chat(list(messages), enable_thinking=settings.enable_thinking)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(dev)
        attention = enc["attention_mask"].to(dev)
        n_in = int(input_ids.shape[1])
        if n_in + settings.max_new_tokens > self.cfg.context_window:
            raise ProviderError(f"prompt {n_in} + max_new_tokens {settings.max_new_tokens} exceeds context window "
                                f"{self.cfg.context_window}")
        eos = getattr(self.model.generation_config, "eos_token_id", None) or tok.eos_token_id
        eos_ids = [eos] if isinstance(eos, int) else list(eos)
        gen_cfg = GenerationConfig(**build_generation_kwargs(settings, eos_ids, tok.pad_token_id))
        self.model.generation_config = gen_cfg  # see module docstring: never inherit sampling defaults
        torch.manual_seed(settings.seed)
        torch.cuda.manual_seed_all(settings.seed)
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                out = self.model.generate(input_ids=input_ids, attention_mask=attention, generation_config=gen_cfg)
            torch.cuda.synchronize(dev)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise ProviderError(f"cuda_oom during generation (prompt {n_in} tokens): {exc}") from exc
        latency = time.perf_counter() - t0
        new = out[0, n_in:].tolist()
        reason = finish_reason(new, eos_ids, settings.max_new_tokens)
        text = tok.decode(trim_stop_tokens(new, eos_ids), skip_special_tokens=True)
        effective = gen_cfg.to_dict()
        return GenerationResult(
            text=text,
            finish_reason=reason,
            prompt_tokens=n_in,
            completion_tokens=len(new),
            latency_seconds=round(latency, 3),
            extra={
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(dev)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(dev)),
                "tokens_per_second": round(len(new) / latency, 3) if latency > 0 else None,
                "effective_generation_config": {k: effective.get(k) for k in
                                                ("do_sample", "temperature", "top_p", "top_k", "max_new_tokens",
                                                 "num_beams", "eos_token_id", "pad_token_id")},
            },
        )
