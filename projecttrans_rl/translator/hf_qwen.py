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

import hashlib
import os
import platform
import re
import time
from pathlib import Path
from typing import Any, Sequence

from ..config.schema import ModelConfig
from .provider import GenerationResult, GenerationSettings, ProviderError

__all__ = ["MODEL_FILE_PATTERNS", "QwenHFProvider", "build_generation_kwargs", "finish_reason", "model_snapshot_identity",
           "resolve_model_snapshot", "runtime_report", "trim_stop_tokens"]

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
    if settings.min_new_tokens:
        kw["min_new_tokens"] = settings.min_new_tokens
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


MODEL_FILE_PATTERNS = ("config.json", "generation_config.json", "model.safetensors.index.json", "*.safetensors",
                       "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                       "special_tokens_map.json", "added_tokens.json")
"""Files fetched for inference. Weights must be safetensors (no pickle)."""

_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def model_snapshot_identity(directory: str | os.PathLike[str], requested_revision: str | None, *,
                            verify_weights: bool = False) -> dict[str, Any]:
    """Identity of a Hugging Face cache snapshot directory.

    In the hub cache layout (``models--org--name/snapshots/<commit>/``) the
    directory name is the commit the Hub resolved the requested revision to,
    and each file is a symlink to ``blobs/<id>`` where ``<id>`` is the
    SHA-256 of the content for LFS files (weights) or the git blob SHA-1 for
    small files. ``resolved_revision`` is reported only when the snapshot is
    in that layout; with ``verify_weights`` every ``*.safetensors`` file is
    re-hashed and compared to its blob id (slow: reads all weights).
    """
    d = Path(directory)
    in_cache = d.parent.name == "snapshots" and bool(_HEX40.match(d.name))
    files: list[dict[str, Any]] = []
    weights_ok: list[bool] = []
    for f in sorted(p for p in d.iterdir() if p.is_file()):
        blob = os.path.basename(os.readlink(f)) if f.is_symlink() else None
        entry: dict[str, Any] = {"name": f.name, "bytes": f.stat().st_size, "blob_id": blob}
        if f.suffix == ".json" and f.stat().st_size <= 8 << 20:
            entry["sha256"] = _sha256_file(f)
        if verify_weights and f.suffix == ".safetensors":
            digest = _sha256_file(f)
            entry["sha256"] = digest
            entry["sha256_matches_blob_id"] = bool(blob and _HEX64.match(blob) and blob == digest)
            weights_ok.append(entry["sha256_matches_blob_id"])
        files.append(entry)
    shards = [f["name"] for f in files if f["name"].endswith(".safetensors")]
    index_ok: bool | None = None
    index = d / "model.safetensors.index.json"
    if index.is_file():
        import json

        listed = set(json.loads(index.read_text(encoding="utf-8")).get("weight_map", {}).values())
        index_ok = listed == set(shards)
    fingerprint = hashlib.sha256("\n".join(f"{f['name']}:{f['blob_id'] or f.get('sha256')}"
                                           for f in files).encode()).hexdigest()
    resolved = d.name if in_cache else None
    return {
        "snapshot_dir_name": d.name,
        "hub_cache_layout": in_cache,
        "requested_revision": requested_revision,
        "resolved_revision": resolved,
        "revision_matches_request": (resolved == requested_revision) if resolved and requested_revision else None,
        "revision_evidence": ("huggingface_hub cache snapshot directory name (commit the Hub returned for the "
                              "requested revision); weights were loaded from this directory")
        if in_cache else "not a hub cache snapshot: revision not verified",
        "weight_files": shards,
        "index_matches_weight_files": index_ok,
        "weights_sha256_verified": (all(weights_ok) if weights_ok else False) if verify_weights else None,
        "files": files,
        "snapshot_fingerprint_sha256": fingerprint,
    }


def resolve_model_snapshot(model_id: str, revision: str | None, *, cache_dir: str | None = None,
                           local_files_only: bool = False) -> Path:
    """Download (or reuse) the inference files of ``model_id@revision`` and
    return the snapshot directory. Reuses the local cache without network
    access when possible."""
    from huggingface_hub import snapshot_download

    kwargs = dict(revision=revision, cache_dir=cache_dir, allow_patterns=list(MODEL_FILE_PATTERNS))
    try:
        return Path(snapshot_download(model_id, local_files_only=True, **kwargs))
    except Exception:
        if local_files_only:
            raise
        return Path(snapshot_download(model_id, local_files_only=False, **kwargs))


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

    def __init__(self, model_cfg: ModelConfig, *, cache_dir: str | None = None, local_files_only: bool = False,
                 verify_weights: bool = False) -> None:
        self.cfg = model_cfg
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.verify_weights = verify_weights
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
        # Resolve the snapshot first and load from that directory, so the recorded
        # snapshot identity is exactly what was loaded (Transformers 5 no longer
        # exposes ``config._commit_hash``).
        try:
            snapshot = resolve_model_snapshot(cfg.model_id, cfg.revision, cache_dir=self.cache_dir,
                                              local_files_only=self.local_files_only)
        except Exception as exc:
            raise ProviderError(f"could not fetch {cfg.model_id}@{cfg.revision}: {type(exc).__name__}: {exc}") from exc
        t_hash = time.perf_counter()
        identity = model_snapshot_identity(snapshot, cfg.revision, verify_weights=self.verify_weights)
        identity["identity_seconds"] = round(time.perf_counter() - t_hash, 2)
        if identity["revision_matches_request"] is False and cfg.revision and _HEX40.match(cfg.revision):
            raise ProviderError(f"snapshot {identity['resolved_revision']} does not match pinned revision {cfg.revision}")
        if not identity["weight_files"]:
            raise ProviderError(f"no *.safetensors weights in {snapshot}")
        if self.verify_weights and not identity["weights_sha256_verified"]:
            raise ProviderError("weight SHA-256 verification failed (see snapshot identity files)")
        torch.cuda.reset_peak_memory_stats(dev)
        free_before, total = torch.cuda.mem_get_info(dev)
        t0 = time.perf_counter()
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(snapshot), quantization_config=quant, device_map={"": cfg.device}, trust_remote_code=False,
                attn_implementation=cfg.attn_implementation, local_files_only=True, use_safetensors=True,
                **{dtype_key: torch.float16})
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
            "resolved_revision": identity["resolved_revision"],
            "snapshot": identity,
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
        stamps: list[float] = []

        class _Timing:  # generate() calls put(prompt ids), then put(token) per step, then end()
            def put(self, _value: Any) -> None:
                if len(stamps) < 2:
                    torch.cuda.synchronize(dev)
                    stamps.append(time.perf_counter())

            def end(self) -> None:
                pass

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                out = self.model.generate(input_ids=input_ids, attention_mask=attention, generation_config=gen_cfg,
                                          streamer=_Timing())
            torch.cuda.synchronize(dev)
        except torch.cuda.OutOfMemoryError as exc:
            err = ProviderError(f"cuda_oom during generation (prompt {n_in} tokens): {exc}")
            err.extra = {"prompt_tokens": n_in, "seconds_until_oom": round(time.perf_counter() - t0, 3),  # type: ignore[attr-defined]
                         "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(dev)),
                         "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(dev))}
            torch.cuda.empty_cache()
            raise err from exc
        t_end = time.perf_counter()
        latency = t_end - t0
        new = out[0, n_in:].tolist()
        prefill = (stamps[1] - t0) if len(stamps) >= 2 else None  # time to first generated token
        decode = (t_end - stamps[1]) if len(stamps) >= 2 else None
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
                "prefill_seconds": round(prefill, 3) if prefill is not None else None,
                "decode_seconds": round(decode, 3) if decode is not None else None,
                "prefill_tokens_per_second": round(n_in / prefill, 1) if prefill else None,
                "decode_tokens_per_second": round((len(new) - 1) / decode, 3) if decode and len(new) > 1 else None,
                "effective_generation_config": {k: effective.get(k) for k in
                                                ("do_sample", "temperature", "top_p", "top_k", "max_new_tokens",
                                                 "min_new_tokens", "num_beams", "eos_token_id", "pad_token_id")},
            },
        )
