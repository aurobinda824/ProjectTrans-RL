"""Long-context GPU feasibility probe (Stage 7 finalization).

Measures whether Qwen3-8B (4-bit NF4, FP16 compute, one T4) can *process*
prompts of roughly 8K / 16K / 32K tokens, with a short fixed-length
generation. It does not measure translation quality.

* Prompts use the real tokenizer and chat template (``counter.count_chat``)
  and the Stage 7 system prompt, so the fixed overhead matches real runs.
  The user message is a deterministic slice of this package's own Python
  source (recorded by SHA-256) followed by a one-line question.
* Every point generates exactly ``max_new_tokens`` tokens
  (``min_new_tokens == max_new_tokens``, greedy) so timings are comparable.
* Points run in ascending order. A CUDA out-of-memory error is recorded and,
  by default, the larger points are not attempted (``not_run_after_oom``).
* Results go to a new, empty directory; nothing else is overwritten.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .. import __version__
from ..config.schema import ProjectConfig
from ..translator.prompts import system_prompt
from ..translator.provider import GenerationSettings, ProviderError

__all__ = ["DEFAULT_TARGETS", "FEASIBILITY_SCHEMA_VERSION", "build_probe_messages", "filler_corpus",
           "run_context_feasibility"]

FEASIBILITY_SCHEMA_VERSION = "1"
DEFAULT_TARGETS = (8000, 16000, 32000)
QUESTION = "\n\nIn one sentence, what does the Python code above do?"
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def filler_corpus(root: str | os.PathLike[str] | None = None) -> tuple[str, dict[str, Any]]:
    """Deterministic filler text: every ``*.py`` file under ``root`` (default:
    the ``projecttrans_rl`` package) in sorted order, each preceded by its
    relative path. Returns ``(text, provenance)``."""
    base = Path(root) if root is not None else _PACKAGE_ROOT
    files = sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts and not p.is_symlink())
    parts = [f"# file: {p.relative_to(base).as_posix()}\n{p.read_text(encoding='utf-8')}" for p in files]
    text = "\n".join(parts)
    return text, {"root": base.name, "files": len(files), "chars": len(text),
                  "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def build_probe_messages(counter: Any, target_tokens: int, corpus: str, *, enable_thinking: bool,
                         corpus_ids: Sequence[int] | None = None, tolerance: int = 8) -> tuple[list[dict[str, str]], int]:
    """Chat messages whose templated prompt is ``target_tokens`` long (within
    ``tolerance`` when token boundaries allow). Returns ``(messages, exact
    prompt token count)``. Raises ``ValueError`` if the corpus is too short."""
    sys_msg = {"role": "system", "content": system_prompt()}

    def make(n: int) -> list[dict[str, str]]:
        body = counter.decode(list(ids[:n])) if n > 0 else ""
        return [sys_msg, {"role": "user", "content": body + QUESTION}]

    ids = list(corpus_ids) if corpus_ids is not None else counter.encode(corpus)
    overhead = counter.count_chat(make(0), enable_thinking=enable_thinking)
    n = target_tokens - overhead
    if n <= 0:
        raise ValueError(f"target {target_tokens} is below the fixed prompt overhead ({overhead} tokens)")
    if n > len(ids):
        raise ValueError(f"filler corpus has only {len(ids)} tokens; need {n}")
    best: tuple[int, list[dict[str, str]], int] | None = None
    for _ in range(8):
        n = max(1, min(n, len(ids)))
        msgs = make(n)
        actual = counter.count_chat(msgs, enable_thinking=enable_thinking)
        if best is None or abs(actual - target_tokens) < best[0]:
            best = (abs(actual - target_tokens), msgs, actual)
        if abs(actual - target_tokens) <= tolerance:
            break
        n += target_tokens - actual
    assert best is not None
    return best[1], best[2]


def _gpu_free_bytes(device: int) -> int | None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            return int(torch.cuda.mem_get_info(device)[0])
    except Exception:
        return None
    return None


def run_context_feasibility(
    provider: Any,
    config: ProjectConfig,
    out_dir: str | os.PathLike[str],
    *,
    targets: Sequence[int] = DEFAULT_TARGETS,
    max_new_tokens: int = 64,
    stop_on_oom: bool = True,
    corpus_root: str | os.PathLike[str] | None = None,
    run_label: str = "",
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the probe and write ``feasibility.json`` and ``report.md`` to the
    new/empty ``out_dir``. ``provider`` must generate and expose an exact
    ``counter`` (``encode``/``decode``/``count_chat``), e.g. a loaded
    :class:`~projecttrans_rl.translator.hf_qwen.QwenHFProvider`."""
    from ..environment.runner import _git_commit

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory {out} is not empty; feasibility results are never overwritten")
    counter = getattr(provider, "counter", None)
    if not getattr(provider, "can_generate", False) or counter is None or not getattr(counter, "exact", False):
        raise ValueError("the feasibility probe needs a generating provider with an exact tokenizer counter")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    log = progress or (lambda _m: None)
    base = GenerationSettings.from_config(config.generation, config.model)
    settings = dataclasses.replace(base, max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens,
                                   do_sample=False)
    corpus, corpus_info = filler_corpus(corpus_root)
    corpus_ids = counter.encode(corpus)
    corpus_info["tokens"] = len(corpus_ids)
    window = config.model.context_window
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    points: list[dict[str, Any]] = []
    stopped = False
    for target in sorted(set(int(t) for t in targets)):
        point: dict[str, Any] = {"target_prompt_tokens": target, "max_new_tokens": max_new_tokens}
        points.append(point)
        if stopped:
            point["status"] = "not_run_after_oom"
            continue
        if target + max_new_tokens > window:
            point["status"] = "exceeds_context_window"
            continue
        try:
            messages, actual = build_probe_messages(counter, target, corpus, corpus_ids=corpus_ids,
                                                    enable_thinking=settings.enable_thinking)
        except ValueError as exc:
            point.update(status="prompt_build_error", error=str(exc))
            continue
        point["prompt_tokens_counted"] = actual
        point["gpu_free_bytes_before"] = _gpu_free_bytes(config.model.device)
        log(f"[feasibility] prompt {actual} tokens, generating {max_new_tokens}")
        try:
            gen = provider.generate(messages, settings)
        except ProviderError as exc:
            oom = "cuda_oom" in str(exc)
            point.update(status="cuda_oom" if oom else "provider_error", error=str(exc)[:2000],
                         **{k: v for k, v in (getattr(exc, "extra", None) or {}).items()
                            if k in ("prompt_tokens", "seconds_until_oom", "peak_allocated_bytes",
                                     "peak_reserved_bytes")})
            _gpu_free_bytes(config.model.device)  # release cached blocks after a failure
            if oom and stop_on_oom:
                stopped = True
            continue
        extra = gen.extra or {}
        point.update(
            status="ok",
            prompt_tokens=gen.prompt_tokens,
            generated_tokens=gen.completion_tokens,
            finish_reason=gen.finish_reason,
            total_seconds=gen.latency_seconds,
            prefill_seconds=extra.get("prefill_seconds"),
            decode_seconds=extra.get("decode_seconds"),
            prefill_tokens_per_second=extra.get("prefill_tokens_per_second"),
            decode_tokens_per_second=extra.get("decode_tokens_per_second"),
            overall_tokens_per_second=extra.get("tokens_per_second"),
            peak_allocated_bytes=extra.get("peak_allocated_bytes"),
            peak_reserved_bytes=extra.get("peak_reserved_bytes"),
            output_preview=gen.text[:400],
        )
        log(f"[feasibility]   ok: prefill {point['prefill_seconds']} s, peak reserved "
            f"{(point['peak_reserved_bytes'] or 0) / 2**30:.2f} GiB")
    result = {
        "schema_version": FEASIBILITY_SCHEMA_VERSION,
        "kind": "projecttrans_rl.context_feasibility",
        "run_label": run_label,
        "started_utc": started.isoformat(timespec="seconds"),
        "purpose": "Long-context GPU feasibility (prompt processing + short fixed generation). "
                   "Not a translation-quality measurement.",
        "settings": settings.to_dict(),
        "stop_on_oom": stop_on_oom,
        "model_context_window": window,
        "context_budget_default": config.context.max_tokens,
        "context_budget_experimental_max": config.context.experimental_max_tokens,
        "filler_corpus": corpus_info,
        "prompt_construction": "Stage 7 system prompt + user message (filler slice + fixed question), "
                               "exact chat template, thinking disabled per settings",
        "points": points,
        "provider": provider.metadata(),
        "config": config.to_dict(),
        "config_fingerprint": config.fingerprint(),
        "package_version": __version__,
        "git_commit": _git_commit(Path(__file__).resolve().parent),
    }
    (out / "feasibility.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_feasibility_report(result), encoding="utf-8")
    return result


def _gib(v: Any) -> str:
    return f"{v / 2**30:.2f}" if isinstance(v, (int, float)) else "-"


def render_feasibility_report(result: dict[str, Any]) -> str:
    prov = result.get("provider", {})
    dev = prov.get("device", {}) if isinstance(prov.get("device"), dict) else {}
    lines = [
        "# Long-context GPU feasibility (Qwen3-8B, 4-bit NF4, single GPU)",
        "",
        f"Provider `{prov.get('name')}` on `{dev.get('name')}` ({_gib(dev.get('total_bytes'))} GiB total); "
        f"git `{result.get('git_commit')}`; started {result.get('started_utc')}.",
        f"Generation: greedy, exactly {result['settings']['max_new_tokens']} new tokens per point; "
        f"thinking {'enabled' if result['settings']['enable_thinking'] else 'disabled'}.",
        "",
        "**Feasibility only.** Prompts are this package's own source code plus a fixed question; the output is "
        "not a translation and says nothing about translation quality.",
        "",
        "| target | prompt tok | status | prefill s | decode s | prefill tok/s | decode tok/s | peak alloc GiB "
        "| peak reserved GiB | free before GiB |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in result["points"]:
        lines.append(
            f"| {p['target_prompt_tokens']} | {p.get('prompt_tokens', p.get('prompt_tokens_counted', '-'))} | "
            f"{p['status']} | {p.get('prefill_seconds', '-')} | {p.get('decode_seconds', '-')} | "
            f"{p.get('prefill_tokens_per_second', '-')} | {p.get('decode_tokens_per_second', '-')} | "
            f"{_gib(p.get('peak_allocated_bytes'))} | {_gib(p.get('peak_reserved_bytes'))} | "
            f"{_gib(p.get('gpu_free_bytes_before'))} |")
    lines += [
        "",
        "## Limitations",
        "",
        "- One run per point: no variance estimate.",
        "- Prefill time is the time to the first generated token (includes the first decode step).",
        f"- Generation length is short ({result['settings']['max_new_tokens']} tokens). A full translation "
        "(up to `generation.max_new_tokens`) adds KV-cache memory and decode time not measured here.",
        "- Peak memory is PyTorch's allocator view on the model's GPU; other processes are not included.",
        "",
    ]
    return "\n".join(lines)
