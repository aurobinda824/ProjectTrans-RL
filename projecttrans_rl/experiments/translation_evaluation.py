"""Stage 8: evaluate saved Stage 7 translation outputs per condition.

Reads a Stage 7 comparison directory (``<run>/baseline/`` with one
sub-directory per condition, each holding ``workspace/``) and evaluates
every condition's workspace with the same evaluator, sandbox, Python
reference run and case file. The Stage 7 outputs are read-only inputs;
results go to a new directory. No model is involved.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..config.schema import ProjectConfig
from ..evaluator.evaluate import EVALUATOR_VERSION, evaluate_translation
from ..evaluator.sandbox import SandboxUnavailable, select_sandbox
from ..translator.prompts import CONDITION_LABELS, Condition

__all__ = ["evaluate_translation_conditions"]


def evaluate_translation_conditions(
    stage7_dir: str | os.PathLike[str],
    python_repo: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    config: ProjectConfig | None = None,
    *,
    cases_path: str | os.PathLike[str] | None = None,
    sandbox: Any = None,
    label: str = "",
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Evaluate ``stage7_dir/<condition>/workspace`` for every condition
    present; write ``comparison.json`` and ``report.md`` to ``out_dir``."""
    cfg = config or ProjectConfig()
    src = Path(stage7_dir)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory {out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    log = progress or (lambda _m: None)
    if sandbox is None:
        try:
            sandbox = select_sandbox(cfg.evaluator.sandbox, image=cfg.evaluator.container_image)
        except SandboxUnavailable:
            sandbox = None  # each evaluation then reports sandbox_unavailable
    cache: dict[str, Any] = {}
    reports: dict[str, Any] = {}
    for cond in Condition:
        ws = src / cond.value / "workspace"
        if not ws.is_dir():
            continue
        log(f"[evaluate] {CONDITION_LABELS[cond]} {cond.value}")
        reports[cond.value] = evaluate_translation(
            python_repo, ws, out / cond.value, cfg, cases_path=cases_path, sandbox=sandbox,
            label=f"{label} {CONDITION_LABELS[cond]} {cond.value}".strip(), reference_cache=cache)
    comparison = {
        "kind": "projecttrans_rl.translation_evaluation_comparison",
        "evaluator_version": EVALUATOR_VERSION,
        "label": label,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage7_input": src.name,
        "conditions": {c: {"label": CONDITION_LABELS[Condition(c)], "status": r["status"], "metrics": r["metrics"],
                           "integrity": r["integrity"], "translation": r["translation"],
                           "report": f"{c}/report.md"} for c, r in reports.items()},
    }
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_comparison(comparison, reports), encoding="utf-8")
    return comparison


def render_comparison(comparison: dict[str, Any], reports: dict[str, Any]) -> str:
    conds = list(comparison["conditions"])
    head = "| metric | " + " | ".join(f"{comparison['conditions'][c]['label']} `{c}`" for c in conds) + " |"
    sep = "|---|" + "---|" * len(conds)

    def row(name: str, get: Callable[[dict[str, Any]], Any]) -> str:
        vals = []
        for c in conds:
            try:
                v = get(comparison["conditions"][c]["metrics"])
            except (KeyError, TypeError):
                v = None
            vals.append("-" if v is None else (", ".join(f"{k}: {x}" for k, x in v.items()) or "-")
                        if isinstance(v, dict) else str(v))
        return f"| {name} | " + " | ".join(vals) + " |"

    any_report = next(iter(reports.values()), {})
    env = any_report.get("environment", {})
    lines = [
        "# Stage 8 evaluation of the Stage 7 A/B/C translations", "",
        f"Input: `{comparison['stage7_input']}`; evaluator `{comparison['evaluator_version']}` (git "
        f"`{any_report.get('git_commit')}`); sandbox "
        f"`{(env.get('sandbox') or {}).get('backend', 'unavailable')}`; compiler "
        f"`{(env.get('toolchain') or {}).get('version_text', '-')}`; Python reference "
        f"`{(env.get('python_reference') or {}).get('version', '-')}`.", "",
        "Statuses: " + ", ".join(f"{c}: **{comparison['conditions'][c]['status']}**" for c in conds), "",
        "## Structural validity", "", head, sep,
        row("expected files present", lambda m: f"{m['structural']['expected_files_present']}/{m['structural']['expected_files']}"),
        row("headers / sources", lambda m: f"{m['structural']['headers']} / {m['structural']['sources']}"),
        "", "## Compilation", "", head, sep,
        row("status", lambda m: m["compilation"]["status"]),
        row("sources compiled", lambda m: f"{m['compilation']['sources_compiled']}/{m['structural']['sources']}"),
        row("errors", lambda m: m["compilation"]["errors"]),
        row("warnings", lambda m: m["compilation"]["warnings"]),
        row("diagnostic categories", lambda m: m["compilation"]["diagnostic_categories"]),
        row("self-contained headers", lambda m: f"{m['compilation']['headers_self_contained']}/{m['structural']['headers']}"),
        "", "## Linking", "", head, sep,
        row("status", lambda m: m["linking"]["status"]),
        row("undefined references", lambda m: m["linking"]["undefined_references"]),
        "", "## Runtime (sandboxed case processes)", "", head, sep,
        row("case processes run", lambda m: m["runtime"].get("case_processes_run")),
        row("crashes / timeouts", lambda m: f"{m['runtime'].get('crashes')} / {m['runtime'].get('timeouts')}"),
        row("protocol errors", lambda m: m["runtime"].get("protocol_errors")),
        row("driver build errors (interface)", lambda m: m["runtime"].get("driver_build_errors")),
        row("original test suite", lambda m: m["runtime"]["original_test_suite"]["status"]),
        "", "## Behavioural equivalence (differential, Python reference)", "", head, sep,
        row("cases (total)", lambda m: m["behavioural_equivalence"]["differential_cases"]),
        row("comparable", lambda m: m["behavioural_equivalence"].get("comparable")),
        row("passed", lambda m: m["behavioural_equivalence"].get("passed")),
        row("pass rate", lambda m: m["behavioural_equivalence"].get("pass_rate")),
        row("not run (no compiled objects)", lambda m: m["behavioural_equivalence"].get("not_run")),
        row("unsupported (excluded)", lambda m: m["behavioural_equivalence"].get("unsupported")),
        "", "## Translation completeness (compiler evidence)", "", head, sep,
        row("expected symbols", lambda m: m["completeness"]["expected_symbols"]),
        row("implemented (linked/compiled)", lambda m: m["completeness"]["implemented_symbols"]),
        row("linked / compiled", lambda m: f"{m['completeness']['linked']} / {m['completeness']['compiled']}"),
        row("declared / unresolved", lambda m: f"{m['completeness']['declared']} / {m['completeness']['unresolved']}"),
        row("uncertain / missing", lambda m: f"{m['completeness']['uncertain']} / {m['completeness']['missing']}"),
        row("declared unsupported constructs (model self-report)",
            lambda m: m["completeness"]["declared_unsupported_constructs"]),
        "", "## Notes", "",
        "- The six metric groups are reported separately; there is no combined score.",
        "- A file that does not compile contributes no objects: its symbols are at most `declared`/`uncertain` and "
        "its differential cases are `not_run` (never counted as passed).",
        "- One tiny self-authored project and one generation per condition: no statistical claim is possible.",
        "",
    ]
    return "\n".join(lines)
