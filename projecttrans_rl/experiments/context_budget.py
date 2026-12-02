"""Stage 6 context-budget experiment (no model inference).

For each repository: build (or reuse) a manifest, select representative
modules deterministically by measured properties, build contexts at each
budget with the configured token counter, and record what fits. Modules
whose source exceeds a budget also get a partition-plan summary.

This measures *context construction only*. It makes no claim about
translation quality.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .. import __version__
from ..analyzer.store import AnalysisStore
from ..config.schema import ContextConfig
from ..context import ContextBudgetExceeded, build_context_result, read_verified_source
from ..context.partition import plan_partitions
from ..context.tokens import TokenCounter, counter_metadata

__all__ = ["ModuleProfile", "profile_modules", "run_budget_experiment", "select_modules", "write_report"]

DEPENDENCY_SECTIONS = ("dependency_used_interfaces", "dependency_interfaces", "neighbourhood_interfaces",
                       "translated_dependencies")
_DYNAMIC_IMPORT_CALLEES = ("importlib.import_module", "__import__")


@dataclass
class ModuleProfile:
    repo: str
    path: str
    node_id: str
    source_tokens: int
    direct_dependencies: int
    in_import_cycle: bool
    classes_with_bases: int
    conditional_or_dynamic_imports: int
    categories: list[str] = field(default_factory=list)


def profile_modules(name: str, store: AnalysisStore, repo_root: str, counter: TokenCounter) -> list[ModuleProfile]:
    """Measure every analyzable, non-test source module of a repository."""
    cyclic = {n for comp in store.module_graph.strongly_connected_components for n in comp}
    out = []
    for s in store.modules:
        if not s.node_id.startswith("file:") or s.ast_status != "ok" or s.is_test or s.path.endswith(".pyi"):
            continue
        text, _ = read_verified_source(store, repo_root, s.node_id)
        shard = store.module(s.node_id)
        deps = [n for n in store.dependencies(s.node_id).nodes[1:] if n.startswith("file:")]
        classes = sum(1 for sym in shard.interface.symbols if sym.kind == "class" and "(" in sym.signature)
        cond = sum(1 for i in shard.imports if i.conditional or i.scope_id != f"module:{s.path}")
        dyn = sum(1 for c in shard.calls if any(t.id.split(":", 1)[-1] in _DYNAMIC_IMPORT_CALLEES
                                                for t in c.resolution.targets))
        out.append(ModuleProfile(name, s.path, s.node_id, counter.count(text), len(deps), s.node_id in cyclic,
                                 classes, cond + dyn))
    return out


def select_modules(profiles: list[ModuleProfile], required: Iterable[str] = ()) -> list[ModuleProfile]:
    """Deterministic representative sample: one module per category (ties by
    path), plus ``required`` paths. A module can carry several categories."""
    if not profiles:
        return []
    by_path = {p.path: p for p in profiles}
    picks: dict[str, ModuleProfile] = {}

    def pick(category: str, key) -> None:
        best = min(profiles, key=lambda p: (key(p), p.path))
        picks.setdefault(best.path, best).categories.append(category)

    with_deps = [p for p in profiles if p.direct_dependencies] or profiles
    small = min(with_deps, key=lambda p: (abs(p.source_tokens - 300), p.path))
    picks.setdefault(small.path, small).categories.append("small")
    pick("medium", lambda p: abs(p.source_tokens - 3000))
    pick("large", lambda p: -p.source_tokens)
    pick("many_dependencies", lambda p: -p.direct_dependencies)
    cyc = [p for p in profiles if p.in_import_cycle]
    if cyc:
        best = min(cyc, key=lambda p: (-p.direct_dependencies, p.path))
        picks.setdefault(best.path, best).categories.append("circular_dependencies")
    pick("class_hierarchy", lambda p: -p.classes_with_bases)
    pick("conditional_dynamic_imports", lambda p: -p.conditional_or_dynamic_imports)
    for path in required:
        if path in by_path:
            picks.setdefault(path, by_path[path]).categories.append("required")
    for p in picks.values():
        p.categories = sorted(set(p.categories))
    return sorted(picks.values(), key=lambda p: (p.repo, p.path))


def _row(profile: ModuleProfile, budget: int, store: AnalysisStore, repo_root: str, counter: TokenCounter,
         base: ContextConfig) -> dict[str, Any]:
    cfg = ContextConfig(**{**asdict(base), "max_tokens": budget})
    deps = [n for n in store.dependencies(profile.node_id).nodes[1:] if n.startswith("file:")]
    t0 = time.perf_counter()
    result = build_context_result(store, repo_root, profile.node_id, cfg, counter=counter)
    elapsed = (time.perf_counter() - t0) * 1000
    row: dict[str, Any] = {
        "repo": profile.repo, "module": profile.path, "categories": profile.categories, "budget": budget,
        "source_tokens": profile.source_tokens, "direct_dependencies": len(deps), "build_ms": round(elapsed, 1),
    }
    if isinstance(result, ContextBudgetExceeded):
        plan = plan_partitions(store, repo_root, profile.node_id, budget=budget, counter=counter)
        row.update({
            "status": result.status, "constructed": False, "source_exceeds_budget": True,
            "source_block_tokens": result.required_tokens, "context_tokens": None, "remaining_tokens": None,
            "dependency_interface_tokens": 0, "dependencies_included": 0, "dependencies_excluded": len(deps),
            "items_included": 0, "items_excluded": None, "exclusion_reasons": {},
            "suggested_next_action": result.suggested_next_action,
            "partition": {
                "status": plan.status, "partitions": len(plan.partitions),
                "partitions_dependencies_resolved": sum(p.dependencies_resolved for p in plan.partitions),
                "max_partition_tokens": max((p.tokens for p in plan.partitions), default=0),
                "module_interface_tokens": plan.module_interface_tokens,
                "coverage_ok": plan.coverage_ok, "reasons": list(plan.reasons),
            },
        })
        return row
    b = result
    dep_items = [i for i in b.items if i.section in DEPENDENCY_SECTIONS]
    included_deps = {i.item_id.split(":", 1)[1] for i in dep_items}
    row.update({
        "status": "ok", "constructed": True, "source_exceeds_budget": False,
        "source_block_tokens": b.items[0].tokens, "context_tokens": b.assembled_tokens,
        "remaining_tokens": b.remaining_tokens,
        "dependency_interface_tokens": sum(i.tokens for i in dep_items),
        "dependencies_included": sum(1 for d in deps if d in included_deps),
        "dependencies_excluded": sum(1 for d in deps if d not in included_deps),
        "items_included": b.included_count, "items_excluded": b.excluded_count,
        "exclusion_reasons": b.exclusion_reasons, "token_breakdown": b.token_breakdown,
    })
    return row


def run_budget_experiment(
    repos: list[tuple[str, AnalysisStore, str]],
    counter: TokenCounter,
    budgets: Iterable[int] = (8000, 16000, 32000),
    required: Iterable[str] = ("asyncio/tasks.py", "typing.py"),
    base_config: ContextConfig | None = None,
) -> dict[str, Any]:
    """Run the experiment. ``repos`` items are ``(name, store, repo_root)``."""
    base = base_config or ContextConfig()
    budgets = list(budgets)
    rows, selections = [], []
    t0 = time.perf_counter()
    for name, store, root in repos:
        profiles = profile_modules(name, store, root, counter)
        chosen = select_modules(profiles, required)
        selections.append({"repo": name, "profiled_modules": len(profiles),
                           "selected": [asdict(p) for p in chosen], "manifest_sha256": store.manifest_sha256})
        for p in chosen:
            for budget in budgets:
                rows.append(_row(p, budget, store, root, counter, base))
    meta = {
        "kind": "projecttrans_rl.context_budget_experiment",
        "schema_version": "1",
        "analyzer_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "budgets": budgets,
        "tokenizer": counter_metadata(counter),
        "context_config": {k: v for k, v in asdict(base).items() if k != "max_tokens"},
        "selections": selections,
        "total_seconds": round(time.perf_counter() - t0, 2),
        "note": "Context construction only; no model inference or translation was performed.",
    }
    return {"metadata": meta, "rows": rows}


def write_report(result: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "results.jsonl"
    jsonl.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in result["rows"]), encoding="utf-8")
    meta = out / "metadata.json"
    meta.write_text(json.dumps(result["metadata"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = out / "report.md"
    m = result["metadata"]
    lines = [
        "# Context budget experiment (Stage 6)",
        "",
        f"Tokenizer: `{m['tokenizer'].get('name')}` (exact: {m['tokenizer'].get('exact')}); "
        f"Python {m['python']}; analyzer {m['analyzer_version']}.",
        "Context construction only - **no translation was performed; no quality claims.**",
        "",
        "| repo | module | categories | budget | status | source tok | context tok | dep-interface tok | deps incl/excl | items incl/excl | partition |",
        "|---|---|---|---:|---|---:|---:|---:|---|---|---|",
    ]
    for r in result["rows"]:
        part = r.get("partition")
        ptxt = (f"{part['status']} ({part['partitions']} parts, max {part['max_partition_tokens']} tok, "
                f"{part['partitions_dependencies_resolved']} resolved)") if part else "-"
        lines.append(
            f"| {r['repo']} | `{r['module']}` | {', '.join(r['categories'])} | {r['budget']} | {r['status']} | "
            f"{r['source_tokens']} | {r['context_tokens'] if r['context_tokens'] is not None else '-'} | "
            f"{r['dependency_interface_tokens']} | {r['dependencies_included']}/{r['dependencies_excluded']} | "
            f"{r['items_included']}/{r['items_excluded'] if r['items_excluded'] is not None else '-'} | {ptxt} |")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return jsonl, meta, md


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin CLI, exercised via scripts/
    import argparse

    from ..analyzer import extract_repository, resolve_project
    from ..analyzer.manifest import build_manifest, write_manifest
    from ..config import load_config
    from ..context.tokens import counter_from_config

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--manifests", required=True, type=Path, help="Directory for (re)built manifests.")
    ap.add_argument("--budgets", type=int, nargs="+", default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--require", nargs="*", default=["asyncio/tasks.py", "typing.py"])
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    counter = counter_from_config(cfg.context, cfg.model)
    repos = []
    for spec in args.repo:
        name, _, path = spec.partition("=")
        ast = extract_repository(path, scanner_config=cfg.scanner, ast_config=cfg.ast)
        data = build_manifest(resolve_project(ast, cfg.resolution), ast, cfg.context.redaction_patterns)
        mdir = write_manifest(data, args.manifests / name, overwrite=(args.manifests / name / "manifest.json").exists())
        repos.append((name, AnalysisStore.open(mdir), path))
    result = run_budget_experiment(repos, counter, args.budgets or cfg.context.budget_ladder, args.require, cfg.context)
    for p in write_report(result, args.out):
        print(p)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
