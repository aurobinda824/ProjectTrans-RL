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
from typing import Mapping

from ..analyzer.manifest import InterfaceSymbol, ModuleShard
from ..analyzer.safe_io import UnsafePathError, decode_python_source, read_file_in_repository
from ..analyzer.store import AnalysisStore
from ..config.schema import ContextConfig, config_fingerprint
from .models import (
    SECTION_ORDER,
    ContextBudgetError,
    ContextBundle,
    ContextError,
    ContextItem,
    FactKind,
    OmittedItem,
    Provenance,
)
from .redaction import Redactor
from .tokens import ApproxTokenCounter, TokenCounter

__all__ = ["build_context"]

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


def _sym_prov(s: InterfaceSymbol) -> Provenance:
    return Provenance(_STATIC, "interface", s.path, s.symbol_id, s.span.line, s.span.end_line)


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


class _Builder:
    def __init__(self, store: AnalysisStore, repo_root: str | os.PathLike[str], cfg: ContextConfig,
                 counter: TokenCounter, translated: Mapping[str, str] | None) -> None:
        self.store = store
        self.repo_root = os.path.realpath(repo_root)
        self.cfg = cfg
        self.counter = counter
        self.translated = dict(translated or {})
        self.redactor = Redactor(cfg.redaction_patterns)
        self.omitted: list[OmittedItem] = []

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
        rec = self.store.file_record(s.path)
        if rec is None or s.sha256 is None:
            raise ContextError(f"{s.path}: no file record in manifest")
        try:
            data = read_file_in_repository(self.repo_root, s.path, rec.size_bytes)
        except UnsafePathError as exc:
            raise ContextError(f"{s.path}: refused to read ({exc.strerror or exc})") from exc
        except OSError as exc:
            raise ContextError(f"{s.path}: cannot read ({exc.strerror or exc})") from exc
        if hashlib.sha256(data).hexdigest() != s.sha256:
            raise ContextError(f"{s.path}: source changed since the manifest was built; rebuild the manifest")
        _, text, err = decode_python_source(data)
        if text is None:
            raise ContextError(f"{s.path}: cannot decode source ({err})")
        lines = rec.line_count or text.count("\n") + 1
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
            prov.append(Provenance(_STATIC, "source_file", shard.path, n.scope_id, n.span.line, n.span.end_line))
        return _Candidate(f"target_notes:{shard.node_id}", "target_notes", 1,
                          "Constructs requiring attention (report unsupported ones, do not drop them)",
                          "\n".join(lines), tuple(prov) or (Provenance(_STATIC, "interface", shard.path),))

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
                          "\n".join(lines), (Provenance(_STATIC, "module_graph", self.store.summary(node_id).path),))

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
                                      f"({dshard.interface.ast_status})", (Provenance(_STATIC, "interface", dshard.path),)))
                continue
            if used_syms:
                out.append(_Candidate(f"dependency_used_interfaces:{dep}", "dependency_used_interfaces", 2,
                                      f"Symbols used from {label}",
                                      _render_symbols(used_syms, self.cfg.include_docstrings),
                                      tuple(_sym_prov(s) for s in used_syms)))
            if rest:
                out.append(_Candidate(f"dependency_interfaces:{dep}", "dependency_interfaces", 3,
                                      f"Other public interface of {label}",
                                      _render_symbols(rest, self.cfg.include_docstrings),
                                      tuple(_sym_prov(s) for s in rest)))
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
                                  _render_symbols(syms, False), tuple(_sym_prov(s) for s in syms)))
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
            prov = tuple(Provenance(_STATIC, "reference_index", self.store.summary(dep).path, u) for u in used)
            out.append(_Candidate(f"dependants:{dep}", "dependants", 4, f"Dependant {self.module_label(dep)}",
                                  "uses: " + (", ".join(names) or "(module import only)"),
                                  prov or (Provenance(_STATIC, "module_graph", self.store.summary(dep).path),)))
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

        budget = self.cfg.max_tokens
        included: list[ContextItem] = []
        used = 0
        for c in sorted(candidates, key=lambda c: (not c.required, c.priority, SECTION_ORDER.index(c.section), c.item_id)):
            text = self.redactor.redact(c.text)
            title = self.redactor.redact(c.title)
            tokens = self.counter.count(f"### {title}\n{text}\n")
            if c.required:
                if used + tokens > budget:
                    raise ContextBudgetError(
                        f"required item {c.item_id} needs {tokens} tokens; budget is {budget} "
                        f"({self.counter.name}). The source module is never truncated.")
            elif used + tokens > budget:
                self.omitted.append(OmittedItem(c.item_id, c.section, c.priority, tokens, "budget_exceeded"))
                continue
            used += tokens
            included.append(ContextItem(c.item_id, c.section, c.priority, c.required, title, text, tokens, c.provenance))

        included.sort(key=lambda i: (SECTION_ORDER.index(i.section), i.priority, i.item_id))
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
            omitted=tuple(sorted(set(self.omitted), key=lambda o: (o.priority, o.section, o.item_id, o.reason))),
            redactions=dict(sorted(self.redactor.counts.items())),
            manifest_sha256=self.store.manifest_sha256,
            config_fingerprint=config_fingerprint(dataclasses.asdict(self.cfg)),
        )


def build_context(
    store: AnalysisStore,
    repo_root: str | os.PathLike[str],
    module: str,
    config: ContextConfig | None = None,
    *,
    counter: TokenCounter | None = None,
    translated_interfaces: Mapping[str, str] | None = None,
) -> ContextBundle:
    """Build a bounded, provenance-tracked context for ``module`` (node ID
    or repository-relative path).

    ``translated_interfaces`` maps dependency node IDs to previously
    generated target-language interface text; it is included as
    ``generated`` (unverified) facts.
    """
    cfg = config or ContextConfig()
    return _Builder(store, repo_root, cfg, counter or ApproxTokenCounter(cfg.chars_per_token),
                    translated_interfaces).build(module)
