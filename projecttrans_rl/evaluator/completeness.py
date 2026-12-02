"""Translation completeness: expected Python symbols vs the C++ project (Stage 8.1).

Expected symbols come from the static analyzer (public functions, classes,
methods, module variables and class attributes of every translatable
module), mapped with the Stage 7 layout (``pkg.mod.X`` -> ``pkg::mod::X``;
``__init__`` -> constructor, ``__del__`` -> destructor, arithmetic and
comparison dunders -> operators; other dunders are ``not_expected``).

Every symbol gets exactly one state, decided from compiler evidence
gathered **inside the sandbox** (header text alone never counts as
implemented):

``linked``
    A probe that takes the symbol's address (``auto volatile p = &::ns::f;``)
    compiles and links against the project's objects (``libproject.a``).
    This also covers inline and header-defined functions. For classes and
    constructors: defined member symbols exist and the project link check
    succeeded.
``compiled``
    A definition is present in a compiled object file (``nm -C``, external
    or weak linkage), but linking a use of it was not possible or failed
    for another reason (for example overloads, where the address probe is
    ambiguous).
``declared``
    A compiler probe confirms the declaration (name lookup through the
    module header; complete type for classes), but no definition was found.
    For data members (``attribute``) the declaration *is* the
    implementation.
``unresolved``
    Declared, but linking a use of it fails with an undefined reference (no
    definition, or a definition with internal linkage).
``uncertain``
    Evidence is insufficient: the name appears in the module's sources but
    the compiler could not confirm it (for example the header does not
    compile), or the probe is ambiguous (overload sets, templates). The
    reason is recorded.
``missing``
    No evidence at all.

``implemented`` = ``linked`` or ``compiled``, plus ``declared`` data
members. Linkage (external / weak / internal) and overload counts from
``nm`` are recorded per symbol.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..analyzer.store import AnalysisStore
from ..environment.workspace import plan_layout
from .project import read_untrusted_text

__all__ = ["Completeness", "ExpectedSymbol", "ProbeResult", "SymbolCheck", "check_completeness",
           "expected_symbols", "run_symbol_probes", "STATES"]

STATES = ("linked", "compiled", "declared", "unresolved", "uncertain", "missing")
DUNDER_OPERATORS = {"__add__": "operator+", "__sub__": "operator-", "__mul__": "operator*",
                    "__truediv__": "operator/", "__eq__": "operator==", "__ne__": "operator!=",
                    "__lt__": "operator<", "__le__": "operator<=", "__gt__": "operator>", "__ge__": "operator>=",
                    "__neg__": "operator-", "__getitem__": "operator[]", "__call__": "operator()",
                    "__iadd__": "operator+=", "__isub__": "operator-=", "__imul__": "operator*="}
_NM_DEFINED = set("TDBRVWGSCtdbrvwgsc")
_NM_WEAK = set("VWvw")


@dataclass
class ExpectedSymbol:
    python: str
    kind: str
    """``class``, ``function``, ``method``, ``constructor``, ``destructor``,
    ``variable`` or ``attribute``."""
    module: str
    namespace: str
    owner: str | None
    name: str
    include: str
    header_path: str
    source_path: str

    @property
    def cpp(self) -> str:
        if self.kind == "destructor":
            return f"{self.namespace}::{self.owner}::~{self.owner}"
        return f"{self.namespace}::{self.owner}::{self.name}" if self.owner else f"{self.namespace}::{self.name}"


@dataclass
class SymbolCheck:
    python: str
    kind: str
    cpp: str
    status: str
    module: str
    implemented: bool
    evidence: list[str] = field(default_factory=list)
    linkage: str | None = None
    overloads: int = 0
    reason: str | None = None


@dataclass
class Completeness:
    symbols: list[SymbolCheck] = field(default_factory=list)
    not_expected: list[dict[str, str]] = field(default_factory=list)
    untranslated_modules: list[str] = field(default_factory=list)
    declared_unsupported: list[dict[str, Any]] = field(default_factory=list)
    probes_run: bool = False
    notes: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, Any]:
        n = len(self.symbols)
        by = {k: sum(1 for s in self.symbols if s.status == k) for k in STATES}
        impl = sum(1 for s in self.symbols if s.implemented)
        return {"expected_symbols": n, **by, "implemented_symbols": impl,
                "implemented_rate": round(impl / n, 4) if n else None,
                "not_expected_special_methods": len(self.not_expected),
                "untranslated_modules": len(self.untranslated_modules),
                "declared_unsupported_constructs": len(self.declared_unsupported),
                "compiler_probes_run": self.probes_run}

    def to_dict(self) -> dict[str, Any]:
        return {"counts": self.counts(), "symbols": [asdict(s) for s in self.symbols],
                "missing": [s.python for s in self.symbols if s.status == "missing"],
                "not_implemented": [s.python for s in self.symbols if not s.implemented],
                "not_expected": self.not_expected, "untranslated_modules": self.untranslated_modules,
                "declared_unsupported": self.declared_unsupported, "notes": self.notes,
                "semantics": "states from compiler/linker evidence; header text alone is at most 'uncertain'"}


def expected_symbols(store: AnalysisStore, migration_map: dict[str, Any] | None
                     ) -> tuple[list[ExpectedSymbol], list[dict[str, str]], list[str]]:
    """``(expected, not_expected, untranslated_module_paths)``."""
    layouts, _ = plan_layout(store)
    written: dict[str, dict[str, Any]] = {m.get("module_id"): m for m in (migration_map or {}).get("modules", [])}
    out: list[ExpectedSymbol] = []
    skipped: list[dict[str, str]] = []
    untranslated: list[str] = []
    for node, lay in sorted(layouts.items()):
        s = store.summary(node)
        if s.is_test or s.ast_status != "ok":
            continue
        mm = written.get(node)
        if migration_map is not None and (mm is None or mm.get("status") != "written"):
            untranslated.append(s.path)
        target = (mm or {}).get("target") or {}
        ns = target.get("namespace") or lay.namespace
        include = target.get("include_path") or lay.include_path
        shard = store.module(node)
        classes = {sym.qualname for sym in shard.interface.symbols if sym.kind == "class"}
        for sym in shard.interface.symbols:
            if sym.kind == "import" or sym.visibility == "private":
                continue
            parts = sym.qualname.split(".")
            if len(parts) > 2:
                continue
            owner = parts[0] if len(parts) == 2 else None
            if owner and owner not in classes:
                continue
            kind, name = sym.kind, parts[-1]
            if sym.visibility == "dunder":
                if kind != "method" or owner is None:
                    continue
                if name == "__init__":
                    kind, name = "constructor", owner
                elif name == "__del__":
                    kind, name = "destructor", owner
                elif name in DUNDER_OPERATORS:
                    name = DUNDER_OPERATORS[name]
                else:
                    skipped.append({"python": sym.qualname, "module": s.path,
                                    "reason": f"{name} has no direct C++ counterpart"})
                    continue
            if kind == "variable" and owner is not None:
                kind = "attribute"
            out.append(ExpectedSymbol(sym.qualname, kind, s.path, ns, owner, name, include, lay.header_path,
                                      lay.source_file_path))
    return out, skipped, untranslated


# ---------------------------------------------------------------------------
# compiler probes (run inside the sandbox)
# ---------------------------------------------------------------------------


def _decl_probe(e: ExpectedSymbol) -> str | None:
    q = f"::{e.namespace}"
    inc = f'#include "{e.include}"\n'
    if e.kind == "class":
        return inc + f'static_assert(sizeof({q}::{e.name}) > 0, "complete type");\n'
    if e.kind in ("function", "variable"):
        return inc + f"void pt_probe() {{ using {q}::{e.name}; }}\n"
    if e.kind in ("method", "attribute"):
        return inc + f"struct pt_probe : {q}::{e.owner} {{ using {q}::{e.owner}::{e.name}; }};\n"
    return None  # constructors/destructors: decided from nm and the class


def _link_probe(e: ExpectedSymbol) -> str | None:
    q = f"::{e.namespace}"
    inc = f'#include "{e.include}"\n'
    if e.kind in ("function", "variable"):
        return inc + f"auto volatile pt_keep = &{q}::{e.name};\nint main() {{ return 0; }}\n"
    if e.kind == "method":
        return inc + f"auto volatile pt_keep = &{q}::{e.owner}::{e.name};\nint main() {{ return 0; }}\n"
    return None


@dataclass
class ProbeResult:
    decl_rc: int | None = None
    decl_log: str = ""
    link_rc: int | None = None
    link_log: str = ""


def run_symbol_probes(sandbox: Any, staged_root: Path, build_dir: Path, include_dirs: list[str],
                      expected: list[ExpectedSymbol], compiler: str, flags: list[str], archive_ok: bool,
                      limits: Any) -> tuple[dict[int, ProbeResult], dict[str, Any]]:
    """Compile the declaration and address/link probes for ``expected`` in
    one sandbox invocation (4 in parallel). Returns per-symbol results."""
    from .sandbox import Mount

    pdir = build_dir / "probes"
    pdir.mkdir(parents=True, exist_ok=True)
    inc = " ".join(f"-I/work/src/{d}" if d != "." else "-I/work/src" for d in include_dirs)
    flag_str = " ".join(flags)
    lib = "/work/out/libproject.a" if archive_ok else ""
    jobs: list[str] = []
    for i, e in enumerate(expected):
        d, link = _decl_probe(e), _link_probe(e)
        if d is not None:
            (pdir / f"d{i:04d}.cpp").write_text(d, encoding="utf-8")
            jobs.append(f"{compiler} {flag_str} {inc} -fsyntax-only d{i:04d}.cpp > d{i:04d}.log 2>&1; "
                        f"echo $? > d{i:04d}.rc")
        if link is not None:
            (pdir / f"l{i:04d}.cpp").write_text(link, encoding="utf-8")
            jobs.append(f"{compiler} {flag_str} {inc} l{i:04d}.cpp {lib} -o l{i:04d}.bin > l{i:04d}.log 2>&1; "
                        f"echo $? > l{i:04d}.rc; rm -f l{i:04d}.bin")
    (pdir / "jobs.txt").write_text("\n".join(jobs) + "\n", encoding="utf-8")
    script = "#!/bin/sh\ncd /work/out/probes || exit 99\ntr '\\n' '\\0' < jobs.txt | xargs -0 -P 4 -n 1 sh -c\n"
    (pdir / "run.sh").write_text(script, encoding="utf-8")
    res = sandbox.run(["/bin/sh", "/work/out/probes/run.sh"],
                      mounts=[Mount(staged_root, "/work/src"), Mount(build_dir, "/work/out", writable=True)],
                      workdir="/work/out", limits=limits)

    def rc(name: str) -> int | None:
        text = read_untrusted_text(pdir / name, 64)
        try:
            return int(text.strip()) if text is not None else None
        except ValueError:
            return None

    results: dict[int, ProbeResult] = {}
    for i, _ in enumerate(expected):
        pr = ProbeResult()
        if (pdir / f"d{i:04d}.cpp").exists():
            pr.decl_rc, pr.decl_log = rc(f"d{i:04d}.rc"), read_untrusted_text(pdir / f"d{i:04d}.log", 65536) or ""
        if (pdir / f"l{i:04d}.cpp").exists():
            pr.link_rc, pr.link_log = rc(f"l{i:04d}.rc"), read_untrusted_text(pdir / f"l{i:04d}.log", 65536) or ""
        results[i] = pr
    return results, {"status": res.status, "probes": len(jobs), "seconds": res.wall_seconds}


# ---------------------------------------------------------------------------
# state resolution
# ---------------------------------------------------------------------------


def _strip_abi(name: str) -> str:
    return re.sub(r"\[abi:[^\]]+\]", "", name)


def _nm_matches(e: ExpectedSymbol, defined: list[tuple[str, str]]) -> list[tuple[str, str]]:
    cpp = e.cpp
    if e.kind in ("function", "method", "constructor", "destructor"):
        # exclude entities local to the function (lambdas, statics: "f(...)::{lambda...}") and clones
        return [(n, t) for n, t in defined if n.startswith(cpp + "(") and ")::" not in n[len(cpp):]
                and "[clone " not in n]
    if e.kind == "class":
        return [(n, t) for n, t in defined
                if n.startswith(cpp + "::") or n in (f"vtable for {cpp}", f"typeinfo for {cpp}")]
    return [(n, t) for n, t in defined if n == cpp]


def _text_mention(e: ExpectedSymbol, texts: list[str]) -> bool:
    name = e.owner if e.kind in ("constructor", "destructor") else e.name
    pat = re.compile(rf"(?<![\w]){re.escape(name)}(?![\w])")
    return any(pat.search(t) for t in texts)


def _classify_link_failure(log: str) -> str:
    low = log.lower()
    if "undefined reference" in low:
        return "undefined_reference"
    if "unable to deduce" in low or "overloaded" in low or "no matches converting" in low:
        return "overloaded"
    if "template" in low:
        return "template"
    return "other"


def check_completeness(store: AnalysisStore, cpp_root: Path, defined_symbols: dict[str, list[tuple[str, str]]],
                       migration_map: dict[str, Any] | None, *, probes: dict[int, ProbeResult] | None = None,
                       expected: list[ExpectedSymbol] | None = None, project_link_ok: bool | None = None,
                       not_expected: list[dict[str, str]] | None = None,
                       untranslated: list[str] | None = None) -> Completeness:
    """Resolve each expected symbol to one of :data:`STATES`."""
    if expected is None:
        expected, not_expected, untranslated = expected_symbols(store, migration_map)
    comp = Completeness(not_expected=list(not_expected or []), untranslated_modules=list(untranslated or []),
                        probes_run=probes is not None)
    for m in (migration_map or {}).get("modules", []):
        comp.declared_unsupported += [{"module": m.get("source_path"), **u}
                                      for u in m.get("unsupported_features", []) if isinstance(u, dict)]
    defined = [(_strip_abi(n), t) for syms in defined_symbols.values() for n, t in syms if t in _NM_DEFINED]
    if probes is None:
        comp.notes.append("compiler probes not run (no verified sandbox/toolchain): symbols can be at most "
                          "'compiled' (from nm) or 'uncertain'")
    texts: dict[str, list[str]] = {}
    for e in expected:
        if e.module not in texts:
            texts[e.module] = [t for t in (read_untrusted_text(cpp_root / p, 4 << 20)
                                           for p in (e.header_path, e.source_path)) if t]
    for i, e in enumerate(expected):
        pr = (probes or {}).get(i, ProbeResult())
        hits = _nm_matches(e, defined)
        linkage = None
        if hits:
            linkage = ("weak" if all(t in _NM_WEAK for _, t in hits)
                       else "internal" if all(t.islower() for _, t in hits) else "external")
        overloads = len({n for n, _ in hits}) if e.kind in ("function", "method", "constructor") else 0
        ext_hit = any(t.isupper() or t in _NM_WEAK for _, t in hits)
        chk = SymbolCheck(e.python, e.kind, e.cpp, "missing", e.module, False, linkage=linkage, overloads=overloads)
        if hits:
            chk.evidence.append(f"nm: {len(hits)} defined symbol(s) ({linkage} linkage)")
        if pr.decl_rc is not None:
            chk.evidence.append("declaration probe " + ("compiles" if pr.decl_rc == 0 else "fails"))
        if pr.link_rc is not None:
            chk.evidence.append("address/link probe " + ("links" if pr.link_rc == 0 else "fails"))
        decl_ok = pr.decl_rc == 0
        mentioned = _text_mention(e, texts.get(e.module, []))
        if e.kind in ("function", "method", "variable"):
            why = _classify_link_failure(pr.link_log) if pr.link_rc not in (None, 0) else None
            if pr.link_rc == 0:
                chk.status = "linked"
            elif ext_hit:
                chk.status = "compiled"
                if why:
                    chk.reason = ("overloaded: address probe ambiguous" if why == "overloaded"
                                  else f"address/link probe failed ({why})")
            elif decl_ok and why == "undefined_reference":
                chk.status = "unresolved"
                chk.reason = "declared but no linkable definition" + \
                    (" (definition has internal linkage)" if linkage == "internal" else "")
            elif decl_ok and why in ("overloaded", "template"):
                chk.status, chk.reason = "uncertain", f"{why}: address probe ambiguous and no definition in nm"
            elif decl_ok:
                chk.status, chk.reason = "declared", "no definition found" + (f" ({why})" if why else "")
            elif mentioned:
                chk.status = "uncertain"
                chk.reason = "named in the module sources but the compiler could not confirm a declaration"
        elif e.kind == "attribute":
            if decl_ok:
                chk.status, chk.reason = "declared", "data member: the declaration is the implementation"
            elif mentioned:
                chk.status, chk.reason = "uncertain", "named in the module sources but not confirmed as a member"
        elif e.kind == "class":
            if decl_ok and ext_hit:
                chk.status = "linked" if project_link_ok else "compiled"
                if not project_link_ok:
                    chk.reason = "member definitions compiled; the project link check did not succeed"
            elif decl_ok:
                chk.status, chk.reason = "declared", "complete type; no out-of-line member definitions in objects"
            elif ext_hit:
                chk.status, chk.reason = "compiled", "member definitions compiled but the header probe failed"
            elif mentioned:
                chk.status, chk.reason = "uncertain", "named in the module sources but not a complete type"
        else:  # constructor / destructor
            if ext_hit:
                chk.status = "linked" if project_link_ok else "compiled"
            elif mentioned:
                chk.status, chk.reason = "uncertain", f"{e.kind} not found in objects (implicit or inline?)"
        chk.implemented = chk.status in ("linked", "compiled") or (e.kind == "attribute" and chk.status == "declared")
        comp.symbols.append(chk)
    return comp
