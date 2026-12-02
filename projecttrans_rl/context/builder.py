"""Token-budget-aware project context for one translation unit (Stage 5).

Selection is deterministic: candidate items get a priority tier, items are
considered in ``(priority, section, item_id)`` order and included whole if
they fit; anything that does not fit is listed in ``omitted`` with a reason.
Required items (the target source) must fit or :class:`ContextBudgetError`
is raised - the source is never silently truncated.

Tiers (lower = more important):

0. target source (required; read safely, SHA-256 checked against the manifest)
1. target notes (unsupported/dynamic constructs, diagnostics), target
   overview (translation-order position, cycle, direct deps/dependants),
   configured conventions
2. interfaces of the dependency symbols the target actually uses (classes
   include their public members); caller-supplied translated dependency
   artifacts
3. remaining public interface of each direct dependency
4. dependants and the target symbols each one uses
5. public interfaces of dependencies at depth 2..``dependency_depth``
6. project overview (translation order of all modules)

All text passes through :class:`Redactor` before counting/inclusion.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import re
from typing import Collection, Mapping

from ..analyzer.manifest import InterfaceSymbol, ModuleShard
from ..analyzer.safe_io import UnsafePathError, decode_python_source, read_file_in_repository
from ..analyzer.store import AnalysisStore
from ..config.schema import ContextConfig, config_fingerprint
from .models import (
    SECTION_ORDER,
    ContextBudgetError,
    ContextBudgetExceeded,
    ContextBundle,
    ContextError,
    ContextItem,
    FactKind,
    OmittedItem,
    Provenance,
    render_block,
)
from .redaction import Redactor
from .tokens import ApproxTokenCounter, TokenCounter, counter_metadata

__all__ = ["build_context", "build_context_result", "read_verified_source"]

_ANNOTATION = re.compile(r"  # [^\n#]+:\d+-\d+(?:  \[conditional\])?$", re.MULTILINE)

_STATIC = FactKind.STATIC


@dataclasses.dataclass
class _Candidate:
    item_id: str
    section: str
    priority: int
    title: str
    text: str
    provenance: tuple[Provenance, ...]
    required: bool = False


def _sym_prov(s: InterfaceSymbol, sha: dict[str, str | None]) -> Provenance:
    return Provenance(_STATIC, "interface", s.path, s.symbol_id, s.span.line, s.span.end_line, sha.get(s.path))


def _render_symbols(symbols: list[InterfaceSymbol], include_doc: bool) -> str:
    lines = []
    for s in symbols:
        indent = "    " if s.parent_id else ""
        cond = "  [conditional]" if s.conditional else ""
        for d in s.decorators:
            lines.append(f"{indent}@{d}")
        lines.append(f"{indent}{s.signature}  # {s.path}:{s.span.line}-{s.span.end_line}{cond}")
        if include_doc and s.docstring:
            lines.append(f'{indent}    """{s.docstring}"""')
    return "\n".join(lines)


def read_verified_source(store: AnalysisStore, repo_root: str | os.PathLike[str], module: str) -> tuple[str, int]:
    """Read a module's source safely (no symlinks on the path) and verify its
    SHA-256 against the manifest. Returns ``(text, line_count)``."""
    s = store.summary(module)
    rec = store.file_record(s.path)
    if rec is None or s.sha256 is None:
        raise ContextError(f"{s.path}: no file record in manifest")
    try:
        data = read_file_in_repository(os.path.realpath(repo_root), s.path, rec.size_bytes)
    except UnsafePathError as exc:
        raise ContextError(f"{s.path}: refused to read ({exc.strerror or exc})") from exc
    except OSError as exc:
        raise ContextError(f"{s.path}: cannot read ({exc.strerror or exc})") from exc
    if hashlib.sha256(data).hexdigest() != s.sha256:
        raise ContextError(f"{s.path}: source changed since the manifest was built; rebuild the manifest")
    _, text, err = decode_python_source(data)
    if text is None:
        raise ContextError(f"{s.path}: cannot decode source ({err})")
    return text, rec.line_count or text.count("\n") + 1


class _Builder:
    def __init__(self, store: AnalysisStore, repo_root: str | os.PathLike[str], cfg: ContextConfig,
                 counter: TokenCounter, translated: Mapping[str, str] | None,
                 sections: Collection[str] | None = None) -> None:
        if sections is not None:
            bad = sorted(set(sections) - set(SECTION_ORDER))
            if bad:
                raise ContextError(f"unknown context section(s) {bad}; known: {list(SECTION_ORDER)}")
            if "target_source" not in sections:
                raise ContextError("the target_source section is required in every context")
        self.sections = None if sections is None else tuple(s for s in SECTION_ORDER if s in set(sections))
        self.store = store
        self.repo_root = os.path.realpath(repo_root)
        self.cfg = cfg
        self.counter = counter
        self.translated = dict(translated or {})
        self.redactor = Redactor(cfg.redaction_patterns)
        self.omitted: list[OmittedItem] = []
        self.sha: dict[str, str | None] = {m.path: m.sha256 for m in store.modules}

    # -- helpers -------------------------------------------------------------

    def visible(self, s: InterfaceSymbol) -> bool:
        if s.kind == "import":
            return False
        if s.visibility == "private" and not self.cfg.include_private_symbols:
            return False
        if s.exported is False and s.visibility != "dunder" and not self.cfg.include_private_symbols:
            return False
        return True

    def eligible(self, node_id: str, section: str) -> bool:
        summary = self.store.summary(node_id)
        if summary.is_test and not self.cfg.include_test_modules:
            self.omitted.append(OmittedItem(f"{section}:{node_id}", section, -1, None, "test_module_excluded"))
            return False
        return True

    def module_label(self, node_id: str) -> str:
        s = self.store.summary(node_id)
        name = s.module_names[0] if s.module_names else s.path
        return f"{name} ({s.path})"

    # -- target --------------------------------------------------------------

    def target_source(self, node_id: str) -> _Candidate:
        s = self.store.summary(node_id)
        text, lines = read_verified_source(self.store, self.repo_root, node_id)
        return _Candidate(
            f"target_source:{node_id}", "target_source", 0, f"Source module {self.module_label(node_id)}",
            text, (Provenance(_STATIC, "source_file", s.path, None, 1, lines, s.sha256),), required=True,
        )

    def target_notes(self, shard: ModuleShard) -> _Candidate | None:
        notes = shard.interface.constructs
        if not notes and shard.interface.ast_status == "ok":
            return None
        lines, prov = [], []
        if shard.interface.ast_status != "ok":
            lines.append(f"- module could not be analyzed: {shard.interface.ast_status}")
        for n in notes:
            lines.append(f"- line {n.span.line}: [{n.category.value}] {n.code}: {n.message}")
            prov.append(Provenance(_STATIC, "source_file", shard.path, n.scope_id, n.span.line, n.span.end_line,
                                   self.sha.get(shard.path)))
        return _Candidate(f"target_notes:{shard.node_id}", "target_notes", 1,
                          "Constructs requiring attention (report unsupported ones, do not drop them)",
                          "\n".join(lines), tuple(prov) or (Provenance(_STATIC, "interface", shard.path, sha256=self.sha.get(shard.path)),))

    def target_overview(self, node_id: str, deps: list[str], dependants: list[str]) -> _Candidate:
        order = self.store.translation_order()
        pos = next((i for i, g in enumerate(order) if node_id in g), None)
        cycle = next((c for c in self.store.module_graph.strongly_connected_components if node_id in c), None)
        lines = [
            f"module names: {', '.join(self.store.summary(node_id).module_names) or '(not importable)'}",
            f"translation order position: {pos + 1 if pos is not None else '?'} of {len(order)}",
            f"import cycle with: {', '.join(n for n in cycle if n != node_id)}" if cycle else "import cycle: none",
            "direct internal dependencies: " + (", ".join(deps) or "none"),
            "direct internal dependants: " + (", ".join(dependants) or "none"),
        ]
        return _Candidate(f"target_overview:{node_id}", "target_overview", 1, "Target module in the project",
                          "\n".join(lines), (Provenance(_STATIC, "module_graph", self.store.summary(node_id).path,
                                      sha256=self.store.summary(node_id).sha256),))

    # -- dependencies --------------------------------------------------------

    def used_targets(self, shard: ModuleShard) -> set[str]:
        used: set[str] = set()
        for g in shard.references:
            used.update(t.id for t in g.resolution.targets)
        for c in shard.calls:
            used.update(t.id for t in c.resolution.targets)
        for i in shard.imports:
            used.update(t.id for t in i.resolution.targets)
        return used

    def dependency_items(self, shard: ModuleShard, deps: list[str]) -> list[_Candidate]:
        used = self.used_targets(shard)
        out: list[_Candidate] = []
        for dep in deps:
            if not self.eligible(dep, "dependency_interfaces"):
                continue
            dshard = self.store.module(dep)
            syms = list(dshard.interface.symbols)
            used_ids = {s.symbol_id for s in syms if s.symbol_id in used}
            # A used class brings its visible members (needed to call methods).
            for s in syms:
                if s.parent_id in used_ids and self.visible(s):
                    used_ids.add(s.symbol_id)
            used_syms = [s for s in syms if s.symbol_id in used_ids and s.kind != "import"]
            rest = [s for s in syms if s.symbol_id not in used_ids and self.visible(s)]
            label = self.module_label(dep)
            if dshard.interface.ast_status != "ok":
                out.append(_Candidate(f"dependency_used_interfaces:{dep}", "dependency_used_interfaces", 2,
                                      f"Dependency {label}", f"interface unknown: module not analyzed "
                                      f"({dshard.interface.ast_status})", (Provenance(_STATIC, "interface", dshard.path,
                                                                                    sha256=self.sha.get(dshard.path)),)))
                self.omitted.append(OmittedItem(f"dependency_interfaces:{dep}", "dependency_interfaces", 3, None,
                                                "unavailable_source",
                                                f"module not analyzed ({dshard.interface.ast_status}); interface unknown"))
                continue
            if used_syms:
                out.append(_Candidate(f"dependency_used_interfaces:{dep}", "dependency_used_interfaces", 2,
                                      f"Symbols used from {label}",
                                      _render_symbols(used_syms, self.cfg.include_docstrings),
                                      tuple(_sym_prov(s, self.sha) for s in used_syms)))
            if rest:
                out.append(_Candidate(f"dependency_interfaces:{dep}", "dependency_interfaces", 3,
                                      f"Other public interface of {label}",
                                      _render_symbols(rest, self.cfg.include_docstrings),
                                      tuple(_sym_prov(s, self.sha) for s in rest)))
            if dep in self.translated:
                out.append(_Candidate(f"translated_dependencies:{dep}", "translated_dependencies", 2,
                                      f"Already translated {self.cfg.target_language} interface of {label}",
                                      self.translated[dep],
                                      (Provenance(FactKind.GENERATED, "translated_artifact", dshard.path),)))
        return out

    def neighbourhood_items(self, node_id: str, direct: list[str]) -> list[_Candidate]:
        if self.cfg.dependency_depth < 2:
            return []
        sub = self.store.dependencies(node_id, depth=self.cfg.dependency_depth)
        out = []
        for n in sub.nodes:
            if n == node_id or n in direct or not n.startswith("file:") or not self.eligible(n, "neighbourhood_interfaces"):
                continue
            syms = [s for s in self.store.module(n).interface.symbols if self.visible(s)]
            if not syms:
                continue
            out.append(_Candidate(f"neighbourhood_interfaces:{n}", "neighbourhood_interfaces", 5,
                                  f"Indirect dependency (distance {sub.depth_of[n]}) {self.module_label(n)}",
                                  _render_symbols(syms, False), tuple(_sym_prov(s, self.sha) for s in syms)))
        return out

    def dependant_items(self, shard: ModuleShard, dependants: list[str]) -> list[_Candidate]:
        if not self.cfg.include_dependants:
            return []
        own = {s.symbol_id: s for s in shard.interface.symbols}
        own_ids = set(own) | {shard.node_id}
        out = []
        for dep in dependants[: self.cfg.max_dependants]:
            if not self.eligible(dep, "dependants"):
                continue
            used = sorted(self.used_targets(self.store.module(dep)) & own_ids)
            names = [own[u].qualname if u in own else "(module object)" for u in used]
            dsum = self.store.summary(dep)
            prov = tuple(Provenance(_STATIC, "reference_index", dsum.path, u, sha256=dsum.sha256) for u in used)
            out.append(_Candidate(f"dependants:{dep}", "dependants", 4, f"Dependant {self.module_label(dep)}",
                                  "uses: " + (", ".join(names) or "(module import only)"),
                                  prov or (Provenance(_STATIC, "module_graph", dsum.path, sha256=dsum.sha256),)))
        for dep in dependants[self.cfg.max_dependants:]:
            self.omitted.append(OmittedItem(f"dependants:{dep}", "dependants", 4, None, "max_dependants"))
        return out

    def project_overview(self) -> _Candidate | None:
        if not self.cfg.include_project_overview:
            return None
        lines = []
        for i, group in enumerate(self.store.translation_order(), 1):
            paths = [self.store.summary(n).path for n in group]
            lines.append(f"{i}. " + (" <-> ".join(paths) + "  [import cycle]" if len(paths) > 1 else paths[0]))
        return _Candidate("project_overview", "project_overview", 6,
                          "Project translation order (dependencies first)", "\n".join(lines),
                          (Provenance(_STATIC, "module_graph"),))

    # -- assembly --------------------------------------------------------------

    def build(self, module: str) -> ContextBundle:
        try:
            summary = self.store.summary(module)
        except KeyError as exc:
            raise ContextError(f"unknown module {module!r}") from exc
        if not summary.node_id.startswith("file:"):
            raise ContextError(f"{module!r} is not a source file module")
        node = summary.node_id
        shard = self.store.module(node)
        deps = [n for n in self.store.dependencies(node, depth=1).nodes[1:] if n.startswith("file:")]
        dependants = [n for n in self.store.dependents(node, depth=1).nodes[1:] if n.startswith("file:")]

        candidates: list[_Candidate] = [self.target_source(node), self.target_overview(node, deps, dependants)]
        notes = self.target_notes(shard)
        if notes:
            candidates.append(notes)
        if self.cfg.conventions.strip():
            candidates.append(_Candidate("conventions", "conventions", 1,
                                         f"{self.cfg.target_language} project conventions", self.cfg.conventions,
                                         (Provenance(FactKind.CONFIGURED, "config"),)))
        candidates += self.dependency_items(shard, deps)
        candidates += self.dependant_items(shard, dependants)
        candidates += self.neighbourhood_items(node, deps)
        overview = self.project_overview()
        if overview:
            candidates.append(overview)

        for imp in shard.imports:
            internal = (imp.module_resolution.status.value in ("resolved", "ambiguous")
                        or {"internal_package", "relative"} & set(imp.module_resolution.evidence))
            if internal and imp.resolution.status.value in ("unresolved", "ambiguous"):
                what = f"{imp.module}{'.' + imp.name if imp.name and imp.name != '*' else ''}"
                self.omitted.append(OmittedItem(
                    f"dependency:{what}@{imp.span.line}", "dependency_used_interfaces", 2, None,
                    f"{imp.resolution.status.value}_dependency", imp.resolution.reason or ""))
        if self.sections is not None:
            # Sections outside the requested set are not candidates at all
            # (an experimental condition, not a budget decision): they are
            # neither included nor listed as omitted.
            candidates = [c for c in candidates if c.section in self.sections]
            self.omitted = [o for o in self.omitted if o.section in self.sections]
        return self.assemble(node, summary, candidates)

    def overflow(self, node: str, path: str, tokens: int) -> ContextBudgetError:
        budget = self.cfg.max_tokens
        fits = [b for b in self.cfg.budget_ladder if b >= tokens]
        if fits:
            action = (f"Increase context.max_tokens to at least {tokens} (smallest configured budget that fits the "
                      f"source: {fits[0]}); lower-priority context may still be omitted.")
        else:
            action = (f"The source alone needs {tokens} tokens, more than every configured budget "
                      f"{list(self.cfg.budget_ladder)}. Run semantic partition analysis "
                      "(`projecttrans partition`); never truncate the source.")
        result = ContextBudgetExceeded(node, path, tokens, budget, self.counter.name, counter_metadata(self.counter),
                                       action, fits[0] if fits else None)
        return ContextBudgetError(
            f"required item target_source:{node} needs {tokens} tokens; budget is {budget} "
            f"({self.counter.name}). The source module is never truncated. {action}", result)

    def assemble(self, node: str, summary, candidates: list[_Candidate]) -> ContextBundle:
        budget = self.cfg.max_tokens
        included: list[ContextItem] = []
        used = 0
        seen_text: dict[str, str] = {}
        for c in sorted(candidates, key=lambda c: (not c.required, c.priority, SECTION_ORDER.index(c.section), c.item_id)):
            text = self.redactor.redact(c.text)
            title = self.redactor.redact(c.title)
            tokens = self.counter.count(render_block(title, text))
            if c.required:
                if used + tokens > budget:
                    raise self.overflow(node, summary.path, tokens)
            else:
                # Same title and text = the same fact stated twice (e.g. two
                # candidates for one module); same text alone is not a duplicate.
                block_key = render_block(title, text)
                if block_key in seen_text:
                    self.omitted.append(OmittedItem(c.item_id, c.section, c.priority, tokens, "duplicate_information",
                                                    f"identical block already included as {seen_text[block_key]}"))
                    continue
                if used + tokens > budget:
                    self.omitted.append(OmittedItem(c.item_id, c.section, c.priority, tokens, "budget_exceeded"))
                    continue
            seen_text.setdefault(render_block(title, text), c.item_id)
            used += tokens
            included.append(ContextItem(c.item_id, c.section, c.priority, c.required, title, text, tokens, c.provenance))

        def order(items: list[ContextItem]) -> list[ContextItem]:
            return sorted(items, key=lambda i: (SECTION_ORDER.index(i.section), i.priority, i.item_id))

        # Token counts of concatenated text are not additive for BPE
        # tokenizers: verify the assembled render and trim from the lowest
        # priority until it fits.
        included = order(included)
        assembled = self.counter.count("\n".join(render_block(i.title, i.text) for i in included))
        while assembled > budget:
            optional = [i for i in included if not i.required]
            if not optional:
                raise self.overflow(node, summary.path, assembled)
            victim = max(optional, key=lambda i: (i.priority, SECTION_ORDER.index(i.section), i.item_id))
            included.remove(victim)
            used -= victim.tokens
            self.omitted.append(OmittedItem(victim.item_id, victim.section, victim.priority, victim.tokens,
                                            "lower_priority_removed_to_fit",
                                            f"assembled context had {assembled} tokens > budget {budget}"))
            assembled = self.counter.count("\n".join(render_block(i.title, i.text) for i in included))

        breakdown: dict[str, int] = {}
        annotations = 0
        for i in included:
            breakdown[i.section] = breakdown.get(i.section, 0) + i.tokens
            if "interface" in i.section and _ANNOTATION.search(i.text):
                annotations += i.tokens - self.counter.count(render_block(i.title, _ANNOTATION.sub("", i.text)))
        breakdown["annotations"] = annotations
        breakdown["separators"] = assembled - used
        omitted = tuple(sorted(set(self.omitted), key=lambda o: (o.priority, o.section, o.item_id, o.reason)))
        reasons: dict[str, int] = {}
        for o in omitted:
            reasons[o.reason] = reasons.get(o.reason, 0) + 1
        meta = counter_metadata(self.counter)
        return ContextBundle(
            target_node_id=node,
            target_path=summary.path,
            target_module_names=summary.module_names,
            source_language="Python 3",
            target_language=self.cfg.target_language,
            max_tokens=budget,
            used_tokens=used,
            token_counter=self.counter.name,
            items=tuple(included),
            omitted=omitted,
            redactions=dict(sorted(self.redactor.counts.items())),
            manifest_sha256=self.store.manifest_sha256,
            config_fingerprint=config_fingerprint(dataclasses.asdict(self.cfg)),
            assembled_tokens=assembled,
            remaining_tokens=budget - assembled,
            tokenizer=meta,
            token_counts_exact=bool(meta.get("exact")),
            token_breakdown=dict(sorted(breakdown.items())),
            included_count=len(included),
            excluded_count=len(omitted),
            exclusion_reasons=dict(sorted(reasons.items())),
            sections=self.sections,
        )


def build_context(
    store: AnalysisStore,
    repo_root: str | os.PathLike[str],
    module: str,
    config: ContextConfig | None = None,
    *,
    counter: TokenCounter | None = None,
    translated_interfaces: Mapping[str, str] | None = None,
    sections: Collection[str] | None = None,
) -> ContextBundle:
    """Build a bounded, provenance-tracked context for ``module`` (node ID
    or repository-relative path).

    ``translated_interfaces`` maps dependency node IDs to previously
    generated target-language interface text; it is included as
    ``generated`` (unverified) facts.

    ``sections`` restricts candidate items to these section names (must
    include ``target_source``); ``None`` means all sections. Used by the
    Stage 7 context conditions. Budgeting is identical either way.
    """
    cfg = config or ContextConfig()
    return _Builder(store, repo_root, cfg, counter or ApproxTokenCounter(cfg.chars_per_token),
                    translated_interfaces, sections).build(module)


def build_context_result(
    store: AnalysisStore,
    repo_root: str | os.PathLike[str],
    module: str,
    config: ContextConfig | None = None,
    *,
    counter: TokenCounter | None = None,
    translated_interfaces: Mapping[str, str] | None = None,
    sections: Collection[str] | None = None,
) -> ContextBundle | ContextBudgetExceeded:
    """Like :func:`build_context`, but returns the structured
    ``context_budget_exceeded`` record instead of raising when the target
    source alone does not fit. Other errors still raise ``ContextError``."""
    try:
        return build_context(store, repo_root, module, config, counter=counter,
                             translated_interfaces=translated_interfaces, sections=sections)
    except ContextBudgetError as exc:
        if exc.result is None:
            raise
        return exc.result
