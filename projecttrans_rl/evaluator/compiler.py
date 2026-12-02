"""Sandboxed C++17 build of a translated project (Stage 8).

Steps, all inside the sandbox on the staged read-only copy:

1. **Translation units:** every source file is compiled separately
   (``g++ -std=c++17 -Wall -Wextra -pedantic ... -c``) so one broken file
   does not hide the diagnostics of the others.
2. **Header self-containment:** every header is compiled alone
   (``#include`` it in an otherwise empty file, ``-fsyntax-only``). This
   catches headers that rely on includes made elsewhere. Reported
   separately; it does not change the build status.
3. **Link check** (only if every unit compiled):
   ``executable`` mode links the objects into a program (the project
   defines ``main``); ``library`` mode links them together with a stub
   ``main`` so undefined references and duplicate definitions anywhere in
   the project are reported.
4. **Archive:** successfully compiled objects go into ``libproject.a`` for
   the differential-test harnesses (the linker pulls only needed members).

Generated sources are never modified. Diagnostics are parsed into
categories: ``compile_error``, ``missing_header``, ``missing_std_include`` (GCC
notes which standard header would fix the error), ``warning``,
``undefined_reference``, ``multiple_definition``, ``linker_error``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config.schema import EvaluatorConfig
from .project import CppProject
from .sandbox import Limits, Mount, SandboxResult
from .toolchain import Toolchain

__all__ = ["BuildResult", "Diagnostic", "build_project", "compile_limits", "parse_diagnostics", "run_limits",
           "parse_nm_output"]

SRC = "/work/src"
OUT = "/work/out"

_DIAG_RE = re.compile(r"^(?P<file>[^:\n]+?):(?P<line>\d+):(?:(?P<col>\d+):)?\s+"
                      r"(?P<sev>fatal error|error|warning|note):\s+(?P<msg>.*)$")
_OPTION_RE = re.compile(r"\[(-W[^\]]+)\]\s*$")
_MISSING_HEADER_RE = re.compile(r"^(?P<header>.+?): No such file or directory$")
_FIXABLE_INCLUDE_RE = re.compile(r"probably fixable by adding [‘'`\"]#include <(?P<header>[^>]+)>")
_UNDEF_RE = re.compile(r"undefined reference to [`'](?P<sym>.+?)'")
_MULTI_RE = re.compile(r"multiple definition of [`'](?P<sym>.+?)'")


@dataclass
class Diagnostic:
    severity: str
    """``error``, ``warning`` or ``note``."""
    category: str
    message: str
    file: str | None = None
    line: int | None = None
    column: int | None = None
    option: str | None = None
    symbol: str | None = None


def _rel(path: str) -> str:
    for prefix, repl in ((SRC + "/", ""), (OUT + "/", "<build>/")):
        if path.startswith(prefix):
            return repl + path[len(prefix):]
    return path


def parse_diagnostics(text: str) -> list[Diagnostic]:
    """Parse GCC and GNU ld output into :class:`Diagnostic` records."""
    out: list[Diagnostic] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        m = _DIAG_RE.match(line)
        if m and not _UNDEF_RE.search(line) and not _MULTI_RE.search(line):
            sev = "error" if m.group("sev") in ("error", "fatal error") else m.group("sev")
            msg = m.group("msg")
            opt = _OPTION_RE.search(msg)
            cat = {"error": "compile_error", "warning": "warning", "note": "note"}[sev]
            if m.group("sev") == "fatal error" and _MISSING_HEADER_RE.match(msg):
                cat = "missing_header"
            fix = _FIXABLE_INCLUDE_RE.search(msg) if sev == "note" else None
            if fix:
                # GCC names the standard header the preceding error needs.
                for prev in reversed(out):
                    if prev.severity == "error":
                        if prev.category == "compile_error":
                            prev.category = "missing_std_include"
                            prev.symbol = f"<{fix.group('header')}>"
                        break
            out.append(Diagnostic(sev, cat, msg, _rel(m.group("file")), int(m.group("line")),
                                  int(m.group("col")) if m.group("col") else None, opt.group(1) if opt else None))
            continue
        u = _UNDEF_RE.search(line)
        if u:
            out.append(Diagnostic("error", "undefined_reference", line.strip(), symbol=u.group("sym")))
            continue
        d = _MULTI_RE.search(line)
        if d:
            out.append(Diagnostic("error", "multiple_definition", line.strip(), symbol=d.group("sym")))
            continue
        if "ld returned" in line or line.startswith("collect2"):
            continue  # summary line of an already reported link failure
        if re.search(r"(^|\s)(ld|ld\.bfd|ld\.gold|ld\.lld|/usr/bin/ld):", line) and "error" in line.lower():
            out.append(Diagnostic("error", "linker_error", line.strip()))
    return out


def compile_limits(cfg: EvaluatorConfig) -> Limits:
    return Limits(wall_seconds=cfg.compile_timeout_seconds, memory_bytes=cfg.compile_memory_mb << 20,
                  max_processes=cfg.compile_max_processes, max_output_bytes=cfg.max_output_bytes,
                  max_file_bytes=cfg.max_written_file_mb << 20, tmpfs_bytes=cfg.tmpfs_mb << 20)


def run_limits(cfg: EvaluatorConfig) -> Limits:
    return Limits(wall_seconds=cfg.run_timeout_seconds, memory_bytes=cfg.run_memory_mb << 20,
                  max_processes=cfg.run_max_processes, max_output_bytes=cfg.max_output_bytes,
                  max_file_bytes=16 << 20, tmpfs_bytes=min(cfg.tmpfs_mb, 64) << 20)


_NM_RE = re.compile(r"^(?P<file>[^:]+): (?P<name>.+) (?P<type>[A-Za-z]) (?P<value>[0-9a-fA-F]+)(?: [0-9a-fA-F]+)?$")


def parse_nm_output(text: str) -> dict[str, list[tuple[str, str]]]:
    """``nm -C -A -P --defined-only`` output -> ``{object: [(symbol, type)]}``."""
    result: dict[str, list[tuple[str, str]]] = {}
    for line in text.splitlines():
        m = _NM_RE.match(line.strip())
        if m:
            result.setdefault(_rel(m.group("file")), []).append((m.group("name"), m.group("type")))
    return result


@dataclass
class StepResult:
    name: str
    status: str
    """``ok``, ``error``, ``timeout``, ``output_limit_exceeded``, ``signaled``, ``sandbox_error`` or ``not_run``."""
    command: list[str]
    seconds: float
    exit_code: int | None
    diagnostics: list[Diagnostic] = field(default_factory=list)
    log: str | None = None

    @property
    def errors(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == "error")

    @property
    def warnings(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(errors=self.errors, warnings=self.warnings)
        return d


@dataclass
class BuildResult:
    status: str
    """``ok``, ``compile_failed``, ``link_failed``, ``no_sources`` or ``not_run``."""
    mode: str | None
    units: list[StepResult] = field(default_factory=list)
    header_checks: list[StepResult] = field(default_factory=list)
    link: StepResult | None = None
    archive: StepResult | None = None
    defines_main: bool = False
    defined_symbols: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def compiled_objects(self) -> list[str]:
        return [u.name for u in self.units if u.status == "ok"]

    def counts(self) -> dict[str, Any]:
        steps = self.units + ([self.link] if self.link else [])
        cats: dict[str, int] = {}
        for s in steps:
            for d in s.diagnostics:
                if d.severity != "note":
                    cats[d.category] = cats.get(d.category, 0) + 1
        hdr_cats: dict[str, int] = {}
        for s in self.header_checks:
            for d in s.diagnostics:
                if d.severity != "note":
                    hdr_cats[d.category] = hdr_cats.get(d.category, 0) + 1
        return {
            "sources": len(self.units),
            "sources_compiled": sum(1 for u in self.units if u.status == "ok"),
            "compile_success": bool(self.units) and all(u.status == "ok" for u in self.units),
            "link_success": None if self.link is None or self.link.status == "not_run" else self.link.status == "ok",
            "errors": sum(s.errors for s in steps),
            "warnings": sum(s.warnings for s in steps),
            "diagnostic_categories": dict(sorted(cats.items())),
            "headers": len(self.header_checks),
            "headers_self_contained": sum(1 for h in self.header_checks if h.status == "ok"),
            "header_diagnostic_categories": dict(sorted(hdr_cats.items())),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "mode": self.mode,
            "defines_main": self.defines_main,
            "counts": self.counts(),
            "units": [u.to_dict() for u in self.units],
            "header_checks": [h.to_dict() for h in self.header_checks],
            "link": self.link.to_dict() if self.link else None,
            "archive": self.archive.to_dict() if self.archive else None,
            "notes": self.notes,
        }


def _step(name: str, res: SandboxResult, log_dir: Path, log_name: str, ok_status: str = "ok") -> StepResult:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_name
    log_path.write_text("$ " + " ".join(res.argv) + "\n" + f"# status={res.status} exit={res.exit_code} "
                        f"signal={res.signal} seconds={res.wall_seconds} stdout_truncated={res.stdout_truncated} "
                        f"stderr_truncated={res.stderr_truncated}\n--- stdout\n{res.stdout}\n--- stderr\n{res.stderr}\n",
                        encoding="utf-8")
    status = ok_status if res.status == "ok" else ("error" if res.status == "nonzero_exit" else res.status)
    return StepResult(name, status, list(res.argv), res.wall_seconds, res.exit_code,
                      parse_diagnostics(res.stderr + "\n" + res.stdout), log_path.name)


def _obj_name(source: str) -> str:
    return "obj/" + source.replace("/", "__") + ".o"


def build_project(sandbox: Any, staged_root: Path, build_dir: Path, project: CppProject, toolchain: Toolchain,
                  cfg: EvaluatorConfig) -> BuildResult:
    """Build ``project`` (staged at ``staged_root``) into the new, writable
    ``build_dir``. Logs go to ``build_dir/logs``."""
    if not project.sources:
        return BuildResult("no_sources", None, notes=["no C++ source files found"])
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "obj").mkdir(exist_ok=True)
    (build_dir / "hdr").mkdir(exist_ok=True)
    logs = build_dir / "logs"
    mounts = [Mount(staged_root, SRC), Mount(build_dir, OUT, writable=True)]
    lim = compile_limits(cfg)
    flags = toolchain.flags
    includes = [f"-I{SRC}/{d}" if d != "." else f"-I{SRC}" for d in project.include_dirs]
    result = BuildResult("ok", None)

    for src in project.sources:
        cmd = [toolchain.compiler, *flags, *includes, "-c", f"{SRC}/{src}", "-o", f"{OUT}/{_obj_name(src)}"]
        res = sandbox.run(cmd, mounts=mounts, workdir=OUT, limits=lim)
        result.units.append(_step(src, res, logs / "compile", src.replace("/", "__") + ".log"))

    for i, hdr in enumerate(project.headers):
        inc_root = project.include_dirs[0] if project.include_dirs else "."
        rel = hdr[len(inc_root) + 1:] if inc_root != "." and hdr.startswith(inc_root + "/") else hdr
        tu = build_dir / "hdr" / f"h{i:04d}.cpp"
        tu.write_text(f'#include "{rel}"\n', encoding="utf-8")
        cmd = [toolchain.compiler, *flags, *includes, "-fsyntax-only", f"{OUT}/hdr/{tu.name}"]
        res = sandbox.run(cmd, mounts=mounts, workdir=OUT, limits=lim)
        result.header_checks.append(_step(hdr, res, logs / "headers", hdr.replace("/", "__") + ".log"))

    objs = [f"{OUT}/{_obj_name(u.name)}" for u in result.units if u.status == "ok"]
    if objs:
        nm = sandbox.run(["nm", "-C", "-A", "-P", "--defined-only", *objs], mounts=mounts, workdir=OUT, limits=lim)
        if nm.ok:
            result.defined_symbols = {k.removeprefix("<build>/"): v for k, v in parse_nm_output(nm.stdout).items()}
            result.defines_main = any(name == "main" and typ == "T"
                                      for syms in result.defined_symbols.values() for name, typ in syms)
        else:
            result.notes.append(f"nm failed ({nm.status}); defined symbols unknown")
        ar = sandbox.run(["ar", "rcs", f"{OUT}/libproject.a", *objs], mounts=mounts, workdir=OUT, limits=lim)
        result.archive = _step("libproject.a", ar, logs, "archive.log")

    mode = cfg.build_mode if cfg.build_mode != "auto" else ("executable" if result.defines_main else "library")
    result.mode = mode
    if any(u.status != "ok" for u in result.units):
        result.status = "compile_failed"
        result.link = StepResult("link", "not_run", [], 0.0, None)
        result.notes.append("link check not run: at least one translation unit failed to compile")
        return result

    link_inputs = list(objs)
    if mode == "library":
        stub = build_dir / "link_check_main.cpp"
        stub.write_text("int main() { return 0; }\n", encoding="utf-8")
        res = sandbox.run([toolchain.compiler, *flags, "-c", f"{OUT}/link_check_main.cpp", "-o",
                           f"{OUT}/link_check_main.o"], mounts=mounts, workdir=OUT, limits=lim)
        if not res.ok:
            result.status = "link_failed"
            result.link = _step("link", res, logs, "link_stub.log")
            return result
        link_inputs.append(f"{OUT}/link_check_main.o")
        result.notes.append("library mode: link check uses a stub main(); it reports undefined references and "
                            "duplicate definitions anywhere in the project")
    out_name = "program" if mode == "executable" else "link_check"
    res = sandbox.run([toolchain.compiler, "-std=c++17", *link_inputs, "-o", f"{OUT}/{out_name}"], mounts=mounts,
                      workdir=OUT, limits=lim)
    result.link = _step("link", res, logs, "link.log")
    if result.link.status != "ok":
        result.status = "link_failed"
    return result
