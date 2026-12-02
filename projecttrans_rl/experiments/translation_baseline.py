"""Stage 7 controlled baseline comparison (conditions A/B/C).

Runs :func:`projecttrans_rl.environment.runner.translate_project` once per
condition with the *same* provider, generation settings, prompt version,
context budget and module set, each into its own output directory, then
writes a comparison (``comparison.json`` + ``report.md``).

Metrics are output-validity metrics only. Nothing is compiled or tested in
Stage 7, so no correctness claim can be made from these numbers.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..analyzer.store import AnalysisStore
from ..config.schema import ProjectConfig
from ..context.tokens import TokenCounter
from ..environment.runner import TranslationRun, translate_project
from ..translator.prompts import CONDITION_LABELS, Condition
from ..translator.provider import TranslationProvider

__all__ = ["DEFAULT_CONDITIONS", "run_baseline_comparison", "write_comparison"]

DEFAULT_CONDITIONS = (Condition.SOURCE_ONLY, Condition.MANIFEST, Condition.PROJECT_CONTEXT)

_COLUMNS = (
    ("modules_attempted", "attempted"),
    ("modules_generated", "generated"),
    ("valid_output_rate", "valid output rate"),
    ("first_attempt_valid", "valid 1st try"),
    ("valid_after_retry", "valid after retry"),
    ("mean_context_tokens", "mean context tok"),
    ("mean_prompt_tokens", "mean prompt tok"),
    ("max_prompt_tokens", "max prompt tok"),
    ("mean_completion_tokens", "mean completion tok"),
    ("total_generation_seconds", "gen seconds"),
    ("declared_unsupported_features", "declared unsupported"),
    ("mean_declared_public_symbol_coverage", "declared symbol coverage"),
)


def run_baseline_comparison(
    store: AnalysisStore,
    repo_root: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    provider: TranslationProvider,
    config: ProjectConfig,
    *,
    conditions: Sequence[Condition | str] = DEFAULT_CONDITIONS,
    counter: TokenCounter | None = None,
    modules: Iterable[str] | None = None,
    dry_run: bool = False,
    run_label: str = "",
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    mods = list(modules) if modules is not None else None
    runs: dict[str, TranslationRun] = {}
    for c in conditions:
        cond = Condition(c)
        runs[cond.value] = translate_project(store, repo_root, out / cond.value, provider, config, condition=cond,
                                             counter=counter, modules=mods, dry_run=dry_run,
                                             run_label=run_label, progress=progress)
    comparison = {
        "kind": "projecttrans_rl.translation_baseline_comparison",
        "run_label": run_label,
        "dry_run": dry_run,
        "repository": store.root_name,
        "manifest_sha256": store.manifest_sha256,
        "conditions": {k: {"label": CONDITION_LABELS[Condition(k)], "summary": r.summary,
                           "metadata_file": f"{k}/metadata.json"} for k, r in runs.items()},
        "shared": _shared_settings(runs),
        "per_module": _per_module(runs),
    }
    write_comparison(comparison, out)
    return comparison


def _shared_settings(runs: dict[str, TranslationRun]) -> dict[str, Any]:
    metas = [r.metadata for r in runs.values()]
    first = metas[0]
    keys = ("prompt_version", "output_schema_version", "generation", "config_fingerprint", "git_commit",
            "context_counter", "manifest_sha256")
    shared = {k: first.get(k) for k in keys}
    shared["identical_across_conditions"] = all(all(m.get(k) == first.get(k) for k in keys) for m in metas)
    shared["provider"] = {k: first["provider"].get(k) for k in ("kind", "name", "model_id", "requested_revision",
                                                               "resolved_revision") if k in first["provider"]}
    return shared


def _per_module(runs: dict[str, TranslationRun]) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for cond, run in runs.items():
        for r in run.records:
            row = rows.setdefault(r.module_id, {"module_id": r.module_id, "path": r.source_path})
            row[cond] = {"status": r.status, "skip_reason": r.skip_reason,
                         "error": (r.error or {}).get("code"), "attempts": len(r.attempts),
                         "context_tokens": (r.context or {}).get("assembled_tokens"),
                         "prompt_tokens": r.prompt_tokens}
    return [rows[k] for k in sorted(rows)]


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))
    return str(v)


def write_comparison(comparison: dict[str, Any], out_dir: str | os.PathLike[str]) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cj = out / "comparison.json"
    cj.write_text(json.dumps(comparison, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    sh = comparison["shared"]
    lines = [
        "# Stage 7 baseline translation comparison",
        "",
        f"Repository: `{comparison['repository']}` (manifest `{comparison['manifest_sha256'][:12]}`); "
        f"provider: `{sh['provider'].get('name')}`; prompt `{sh['prompt_version']}`; "
        f"git `{sh.get('git_commit')}`.",
        f"Generation: `{json.dumps(sh['generation'], sort_keys=True)}`.",
        f"Settings identical across conditions: **{sh['identical_across_conditions']}**.",
        "",
    ]
    if comparison["dry_run"]:
        lines += ["**Dry run:** prompts were built and counted; nothing was generated. Condition C prompts "
                  "therefore contain no previously generated dependency headers and understate real C prompt "
                  "sizes.", ""]
    if sh["provider"].get("kind") == "mock":
        lines += ["**Mock provider:** scripted responses. These numbers test the pipeline, "
                  "not translation quality.", ""]
    lines += ["**Validity only.** Nothing was compiled or tested at Stage 7 (evaluator is Stage 8). "
              "'valid output' means the response passed format/schema validation and was written.", ""]
    lines.append("| condition | " + " | ".join(h for _, h in _COLUMNS) + " | statuses | final errors | errors in failed attempts |")
    lines.append("|---|" + "---:|" * len(_COLUMNS) + "---|---|---|")
    for cond, data in comparison["conditions"].items():
        s = data["summary"]
        lines.append(f"| {data['label']} `{cond}` | " + " | ".join(_fmt(s.get(k)) for k, _ in _COLUMNS)
                     + f" | {_fmt(s['status_counts'])} | {_fmt(s['error_codes'] or None)}"
                     + f" | {_fmt(s.get('attempt_error_codes') or None)} |")
    lines += ["", "## Per module", "", "| module | " + " | ".join(comparison["conditions"]) + " |",
              "|---|" + "---|" * len(comparison["conditions"])]
    for row in comparison["per_module"]:
        cells = []
        for cond in comparison["conditions"]:
            c = row.get(cond, {})
            txt = c.get("status", "-")
            if c.get("skip_reason"):
                txt += f" ({c['skip_reason']})"
            elif c.get("error") and c.get("status") != "written":
                txt += f" ({c['error']})"
            if c.get("prompt_tokens") is not None:
                txt += f", {c['prompt_tokens']} prompt tok"
            cells.append(txt)
        lines.append(f"| `{row['path']}` | " + " | ".join(cells) + " |")
    lines += ["", "## Limitations", "",
              "- One tiny project; no statistical claim is possible.",
              "- Declared symbol coverage and unsupported features are the model's self-report, not verified.",
              "- Condition C includes headers generated earlier in the same run (unverified `generated` facts); "
              "its later modules therefore depend on earlier outputs.",
              ""]
    rp = out / "report.md"
    rp.write_text("\n".join(lines), encoding="utf-8")
    return cj, rp
