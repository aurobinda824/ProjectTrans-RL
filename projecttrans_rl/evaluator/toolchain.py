"""C++17 toolchain detection (Stage 8).

The compiler is identified *inside the sandbox*, because that is the
compiler that builds the code (for container backends it comes from the
image, not the host). Only GCC is supported initially; the minimum major
version is ``evaluator.min_gcc_major`` (13).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from ..config.schema import EvaluatorConfig
from .sandbox import Limits

__all__ = ["Toolchain", "compile_flags", "detect_toolchain", "parse_gcc_version"]

_VERSION_RE = re.compile(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?")


@dataclass
class Toolchain:
    compiler: str
    family: str
    """``gcc``, ``clang`` or ``unknown``."""
    version: str | None
    major: int | None
    target: str | None
    version_text: str
    supported: bool
    problem: str | None
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_gcc_version(full_version: str, version_text: str) -> tuple[str | None, int | None, str]:
    """``(version, major, family)`` from ``-dumpfullversion`` and ``--version``."""
    family = "unknown"
    low = version_text.lower()
    if "clang" in low:
        family = "clang"
    elif "free software foundation" in low or re.search(r"\b(g\+\+|gcc)\b", low):
        family = "gcc"
    m = _VERSION_RE.match(full_version.strip())
    if not m:
        return None, None, family
    return full_version.strip(), int(m.group(1)), family


def compile_flags(cfg: EvaluatorConfig, major: int | None) -> list[str]:
    """Flags used for every translation unit. Warnings are never suppressed."""
    flags = [f"-std={cfg.cxx_standard}", *cfg.warning_flags, *cfg.extra_flags, "-fno-diagnostics-color",
             "-fmessage-length=0"]
    if major is not None and major >= 11:
        flags.append("-fdiagnostics-plain-output")
    return flags


def detect_toolchain(sandbox: Any, cfg: EvaluatorConfig) -> Toolchain:
    limits = Limits(wall_seconds=30, memory_bytes=512 << 20, max_processes=16, max_output_bytes=65536,
                    max_file_bytes=1 << 20, tmpfs_bytes=16 << 20)

    def run(*args: str) -> tuple[bool, str]:
        r = sandbox.run([cfg.compiler, *args], mounts=[], workdir="/tmp", limits=limits)
        return r.ok, (r.stdout + r.stderr).strip()

    ok_full, full = run("-dumpfullversion")
    ok_text, text = run("--version")
    ok_target, target = run("-dumpmachine")
    if not (ok_full and ok_text):
        return Toolchain(cfg.compiler, "unknown", None, None, None, text or full, False,
                         f"compiler {cfg.compiler!r} not runnable inside the sandbox: {(text or full)[:300]}")
    version, major, family = parse_gcc_version(full, text)
    problem = None
    if family != "gcc":
        problem = f"{cfg.compiler!r} is {family}, not GCC (only GCC is supported initially)"
    elif major is None:
        problem = f"could not parse GCC version from {full!r}"
    elif major < cfg.min_gcc_major:
        problem = f"GCC {version} is older than the required GCC {cfg.min_gcc_major}"
    return Toolchain(cfg.compiler, family, version, major, target if ok_target else None,
                     text.splitlines()[0] if text else "", problem is None, problem, compile_flags(cfg, major))
