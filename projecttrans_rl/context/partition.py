"""Semantic partition analysis for modules that exceed one context (Stage 6).

This is *analysis*, not translation. It never modifies, drops or truncates
source code:

* **Units** are the module's top-level statements. Each unit owns a
  contiguous line range (leading comments/blank lines belong to the next
  statement; the last unit extends to EOF), so concatenating all units in
  order reproduces the source byte-for-byte (``coverage_ok``).
* **Unit dependencies** come from Stage 3 evidence in the manifest
  (reference groups and calls with positions, resolved/ambiguous/partial
  targets inside this module, including base classes, decorators, default
  values and module globals). Ambiguous references depend on every
  candidate definition.
* **Definition-time vs call-time dependencies.** References evaluated when
  a top-level statement runs (module scope and class bodies, which includes
  decorators, default values and base classes) are *definition-time*
  dependencies: the referenced definition must exist first. References
  inside function bodies are *call-time* dependencies and can be satisfied by
  an interface/forward declaration from another partition.
* **Groups**: units that are mutually dependent at definition time (strongly
  connected components of definition-time edges) are never separated.
* **Partitions** pack groups in definition-time dependency order (ties by
  source position). Each partition's context must also hold the complete
  interface of the module (signatures of every other partition), which covers
  call-time dependencies - including calls on values of unknown type that
  static analysis cannot attribute. The source budget of a partition is
  ``budget - module_interface_tokens - reserve``.
* **Initialization order** is *not* changed: partitions are translation
  work units; the integrated module must execute top-level statements in
  the original order (``initialization_order``).

A partition is reported ``independently_translatable`` only if all of its
dependencies are resolved and it needs nothing from other partitions.
Modules with module-level dynamic namespace manipulation, syntax errors or
an indivisible group larger than the budget are ``unsupported`` (reasons
listed).
"""

from __future__ import annotations

import ast
import bisect
import json
import re
from dataclasses import dataclass
from typing import Any

from ..analyzer.ast_models import to_jsonable
from ..analyzer.graph_algorithms import condensation_order, strongly_connected_components
from ..analyzer.store import AnalysisStore
from .builder import _render_symbols, read_verified_source
from .models import ContextError
from .tokens import ApproxTokenCounter, TokenCounter, counter_metadata

__all__ = ["Partition", "PartitionPlan", "PartitionUnit", "plan_partitions"]

PARTITION_SCHEMA_VERSION = "1"
_DYNAMIC_MODULE_CODES = ("dynamic_namespace", "dynamic_code")
_NAMESPACE_CALLS = ("globals", "locals", "vars")
_CALLEE = re.compile(r"Call to ([\w.]+)\(\)")


@dataclass(frozen=True)
class PartitionUnit:
    unit_id: str
    kind: str
    """``function``, ``class`` or ``statement`` (imports, assignments,
    control flow, expressions, docstring)."""
    first_line: int
    last_line: int
    statement_line: int
    defines: tuple[str, ...]
    depends_on: tuple[str, ...]
    tokens: int
    definition_time_depends_on: tuple[str, ...]
    unresolved: tuple[str, ...]
    """Blocking issues: unbound names, dynamic references/constructs, names
    that may come from wildcard imports with unknown exports."""
    unverified_count: int
    """Attribute/method accesses on values of unknown type (not blocking;
    covered by giving each partition the full module interface)."""


@dataclass(frozen=True)
class Partition:
    partition_id: str
    unit_ids: tuple[str, ...]
    line_ranges: tuple[tuple[int, int], ...]
    tokens: int
    defines: tuple[str, ...]
    depends_on_partitions: tuple[str, ...]
    required_names: tuple[tuple[str, str], ...]
    """(name, defining partition) needed from other partitions."""
    dependencies_resolved: bool
    independently_translatable: bool
    oversized: bool


@dataclass(frozen=True)
class PartitionPlan:
    target_node_id: str
    target_path: str
    status: str
    """``fits``, ``partitioned``, ``partitioned_with_unresolved`` or ``unsupported``."""
    reasons: tuple[str, ...]
    source_tokens: int
    budget: int
    partition_source_budget: int
    units: tuple[PartitionUnit, ...]
    groups: tuple[tuple[str, ...], ...]
    """Strongly connected unit groups with more than one unit."""
    partitions: tuple[Partition, ...]
    module_interface_tokens: int
    """Tokens of the full module interface every partition context carries."""
    initialization_order: tuple[str, ...]
    exports: dict[str, tuple[str, ...]]
    """``__all__`` name -> partitions defining it (empty tuple: not defined
    in this module)."""
    coverage_ok: bool
    token_counter: str
    tokenizer: dict[str, Any]
    schema_version: str = PARTITION_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        d = {k: to_jsonable(getattr(self, k)) for k in self.__dataclass_fields__}
        d["kind"] = "projecttrans_rl.partition_plan"
        return d

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------
# Static helpers
# --------------------------------------------------------------------------


def _bound_names(stmt: ast.stmt) -> set[str]:
    """Names a top-level statement binds in module scope (does not enter
    function/class bodies; does enter if/try/for/while/with/match blocks)."""
    out: set[str] = set()

    def targets(t: ast.AST) -> None:
        for n in ast.walk(t):
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                out.add(n.id)

    def visit(s: ast.stmt) -> None:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(s.name)
            return
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            for a in s.names:
                if a.name != "*":
                    out.add(a.asname or a.name.split(".")[0])
            return
        if isinstance(s, (ast.Assign,)):
            for t in s.targets:
                targets(t)
        elif isinstance(s, (ast.AnnAssign, ast.AugAssign)):
            targets(s.target)
        elif isinstance(s, (ast.For, ast.AsyncFor)):
            targets(s.target)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            for item in s.items:
                if item.optional_vars is not None:
                    targets(item.optional_vars)
        elif isinstance(s, ast.Delete):
            for t in s.targets:
                targets(t)
        elif getattr(ast, "TypeAlias", None) and isinstance(s, ast.TypeAlias):  # Python 3.12+
            targets(s.name)
        for n in ast.walk(s):  # walrus anywhere in the statement binds module-level names
            if isinstance(n, ast.NamedExpr) and isinstance(n.target, ast.Name):
                out.add(n.target.id)
        for field in ("body", "orelse", "finalbody", "handlers", "cases"):
            for child in getattr(s, field, ()) or ():
                if isinstance(child, ast.ExceptHandler):
                    if child.name:
                        out.add(child.name)
                    for c in child.body:
                        visit(c)
                elif isinstance(child, ast.stmt):
                    visit(child)
                elif hasattr(child, "body"):  # match_case
                    for c in child.body:
                        visit(c)

    visit(stmt)
    return out


def _top_name(target_id: str, prefix: str) -> str | None:
    if not target_id.startswith(prefix):
        return None
    qual = target_id[len(prefix):]
    head = qual.split(".", 1)[0].split("#", 1)[0]
    return head or None


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------


def plan_partitions(
    store: AnalysisStore,
    repo_root: str,
    module: str,
    *,
    budget: int,
    counter: TokenCounter | None = None,
    reserve_fraction: float = 0.1,
) -> PartitionPlan:
    """Analyze how ``module`` could be split into translation work units whose
    context (own source + full module interface + ``reserve_fraction`` of the
    budget for notes/overview) fits ``budget``."""
    if not 0 <= reserve_fraction < 1:
        raise ValueError("reserve_fraction must be in [0, 1)")
    tc: TokenCounter = counter or ApproxTokenCounter()
    summary = store.summary(module)
    node, path = summary.node_id, summary.path
    text, _ = read_verified_source(store, repo_root, node)
    source_tokens = tc.count(text)
    meta = counter_metadata(tc)
    shard = store.module(node)
    iface_text = _render_symbols(list(shard.interface.symbols), False)
    iface_tokens = tc.count(iface_text)
    part_budget = budget - iface_tokens - int(budget * reserve_fraction)

    def unsupported(reason: str, units=(), groups=(), partitions=(), init=(), exports=None, coverage=True) -> PartitionPlan:
        return PartitionPlan(node, path, "unsupported", (reason,), source_tokens, budget, part_budget, tuple(units),
                             tuple(groups), tuple(partitions), iface_tokens, tuple(init), exports or {}, coverage,
                             tc.name, meta)

    try:
        tree = ast.parse(text, filename=path)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return unsupported(f"source cannot be parsed: {type(exc).__name__}")
    if source_tokens > budget and part_budget <= 0:
        return unsupported(f"the module interface alone ({iface_tokens} tokens) plus reserve leaves no room for "
                           f"source within budget {budget}")

    # ---- units with contiguous line coverage -------------------------------
    lines = text.splitlines(keepends=True)
    stmts = tree.body
    if not stmts:
        return PartitionPlan(node, path, "fits", (), source_tokens, budget, part_budget, (), (), (), iface_tokens,
                             (), {}, True, tc.name, meta)
    starts = []
    for s in stmts:
        decos = getattr(s, "decorator_list", None) or []
        starts.append(min([s.lineno] + [d.lineno for d in decos]))
    ends = [s.end_lineno or s.lineno for s in stmts]
    unit_ranges = []
    for i, s in enumerate(stmts):
        first = 1 if i == 0 else ends[i - 1] + 1
        last = len(lines) if i == len(stmts) - 1 else ends[i]
        unit_ranges.append((first, last))
    unit_ids = [f"u{i:04d}" for i in range(len(stmts))]
    unit_text = ["".join(lines[a - 1:b]) for a, b in unit_ranges]
    coverage_ok = "".join(unit_text) == text

    defines = [_bound_names(s) for s in stmts]
    definers: dict[str, list[int]] = {}
    for i, names in enumerate(defines):
        for n in names:
            definers.setdefault(n, []).append(i)

    stmt_starts = starts

    def unit_of(line: int) -> int | None:
        i = bisect.bisect_right(stmt_starts, line) - 1
        return i if i >= 0 and line <= ends[i] else None

    prefix = f"sym:{path}::"
    deps: list[set[int]] = [set() for _ in stmts]
    hard: list[set[int]] = [set() for _ in stmts]
    unresolved: list[list[str]] = [[] for _ in stmts]
    unverified = [0] * len(stmts)
    function_scopes = {t.scope_id for t in shard.scopes if t.kind == "function"}

    def record(line: int, scope_id: str, resolution, label: str) -> None:
        u = unit_of(line)
        if u is None:
            return
        definition_time = scope_id not in function_scopes
        for t in resolution.targets:
            name = _top_name(t.id, prefix)
            if name is None:
                continue
            for d in definers.get(name, ()):
                if d != u:
                    deps[u].add(d)
                    if definition_time:
                        hard[u].add(d)
        st = resolution.status.value
        blocking = (
            (st == "dynamic" and "module_getattr" in resolution.evidence)
            or (st == "unresolved" and "unbound_name" in resolution.evidence)
            or "wildcard_origin_unknown" in resolution.evidence
        )
        if blocking:
            unresolved[u].append(f"{label}@{line}: {st}" + (f" ({resolution.reason})" if resolution.reason else ""))
        elif st in ("unresolved", "partial", "dynamic"):
            unverified[u] += 1

    for g in shard.references:
        for line, _col in g.positions:
            record(line, g.scope_id, g.resolution, g.dotted)
    for c in shard.calls:
        record(c.span.line, c.scope_id, c.resolution, c.callee)

    reasons: list[str] = []
    module_scope = f"module:{path}"
    for note in shard.interface.constructs:
        if note.code not in _DYNAMIC_MODULE_CODES:
            continue
        m = _CALLEE.match(note.message)
        callee = m.group(1) if m else ""
        u = unit_of(note.span.line)
        if note.code == "dynamic_namespace" and callee not in _NAMESPACE_CALLS:
            # getattr/setattr/delattr on objects: attribute dispatch, like a
            # call on a value of unknown type (not blocking).
            if u is not None:
                unverified[u] += 1
            continue
        if note.scope_id == module_scope:
            reasons.append(f"module-level dynamic construct at line {note.span.line}: {note.code} ({note.message})")
        if u is not None:
            unresolved[u].append(f"line {note.span.line}: {note.code} {callee}()")

    tokens = [tc.count(t) for t in unit_text]
    units = tuple(
        PartitionUnit(
            unit_ids[i],
            "function" if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
            else "class" if isinstance(s, ast.ClassDef) else "statement",
            unit_ranges[i][0], unit_ranges[i][1], starts[i], tuple(sorted(defines[i])),
            tuple(unit_ids[d] for d in sorted(deps[i])), tokens[i], tuple(unit_ids[d] for d in sorted(hard[i])),
            tuple(sorted(set(unresolved[i]))), unverified[i],
        )
        for i, s in enumerate(stmts)
    )
    init_order = tuple(unit_ids)
    all_names = shard.interface.dunder_all

    def exports_for(part_of_unit: dict[int, str]) -> dict[str, tuple[str, ...]]:
        if all_names is None:
            return {}
        return {n: tuple(sorted({part_of_unit[d] for d in definers.get(n, ())})) for n in sorted(set(all_names))}

    if not coverage_ok:  # defensive: should be impossible
        return unsupported("internal error: unit ranges do not reproduce the source", units, init=init_order,
                           coverage=False)
    if reasons:
        return unsupported("; ".join(reasons), units, init=init_order)

    # ---- groups (SCCs of definition-time edges) and order -----------------
    hard_adj = {unit_ids[i]: {unit_ids[d] for d in hard[i]} for i in range(len(stmts))}
    comps = strongly_connected_components(unit_ids, hard_adj)
    cyclic = tuple(c for c in comps if len(c) > 1)
    index = {u: i for i, u in enumerate(unit_ids)}
    ordered = condensation_order(sorted(comps, key=lambda c: min(index[u] for u in c)), hard_adj)

    def group_text(units_: list[str]) -> str:
        return "".join(unit_text[index[u]] for u in sorted(units_, key=lambda u: index[u]))

    # The whole module fits one context when its source fits the budget (the
    # context builder then adds dependency context as space allows).
    whole_fits = source_tokens <= budget
    packs: list[list[str]] = []
    if whole_fits:
        packs = [list(unit_ids)]
    else:
        current: list[str] = []
        for g in ordered:
            if current and tc.count(group_text(current + list(g))) > part_budget:
                packs.append(current)
                current = []
            current += list(g)
        if current:
            packs.append(current)

    part_of: dict[int, str] = {}
    for p_i, pack in enumerate(packs):
        for u in pack:
            part_of[index[u]] = f"p{p_i:03d}"
    partitions = []
    oversized_reasons = []
    for p_i, pack in enumerate(packs):
        pid = f"p{p_i:03d}"
        members = sorted(pack, key=lambda u: index[u])
        ptext = "".join(unit_text[index[u]] for u in members)
        ptokens = tc.count(ptext)
        required: set[tuple[str, str]] = set()
        dep_parts: set[str] = set()
        for u in members:
            for d in deps[index[u]]:
                if part_of[d] != pid:
                    dep_parts.add(part_of[d])
                    for name in defines[d]:
                        required.add((name, part_of[d]))
        # keep only names actually referenced (a unit can define several names)
        resolved = not any(unresolved[index[u]] for u in members)
        oversized = not whole_fits and ptokens > part_budget
        if oversized:
            kind = ("a single top-level statement" if len(members) == 1
                    else "a group mutually dependent at definition time")
            oversized_reasons.append(
                f"{pid} ({members[0]}..{members[-1]}, lines {unit_ranges[index[members[0]]][0]}-"
                f"{unit_ranges[index[members[-1]]][1]}) is {kind} needing {ptokens} tokens > partition source "
                f"budget {part_budget}")
        ranges: list[tuple[int, int]] = []
        for u in members:
            a, b = unit_ranges[index[u]]
            if ranges and ranges[-1][1] + 1 == a:
                ranges[-1] = (ranges[-1][0], b)
            else:
                ranges.append((a, b))
        partitions.append(Partition(
            pid, tuple(members), tuple(ranges), ptokens,
            tuple(sorted({n for u in members for n in defines[index[u]]})),
            tuple(sorted(dep_parts)), tuple(sorted(required)), resolved,
            resolved and not dep_parts, oversized,
        ))

    if whole_fits:
        status = "fits"
    elif oversized_reasons:
        status = "unsupported"
        reasons = ["indivisible content exceeds the partition budget: " + "; ".join(oversized_reasons)]
    elif all(p.dependencies_resolved for p in partitions):
        status = "partitioned"
    else:
        status = "partitioned_with_unresolved"
        reasons = [f"{sum(not p.dependencies_resolved for p in partitions)} partition(s) contain unresolved or dynamic references"]
    return PartitionPlan(node, path, status, tuple(reasons), source_tokens, budget, part_budget, units, cyclic,
                         tuple(partitions), iface_tokens, init_order, exports_for(part_of), coverage_ok, tc.name, meta)
