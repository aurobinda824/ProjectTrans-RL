#!/usr/bin/env python3
"""Derive/check the seccomp allowlist from real evaluator workloads (development tool).

Runs the legitimate evaluator workloads inside bubblewrap with the
**log-only** development filter (``seccomp_mode="log"``): syscalls outside
``ALLOWED`` are permitted but written to the kernel audit log
(``type=1326``). The script then reads ``dmesg`` and prints every logged
syscall with the programs that used it. An empty result means the
enforcing policy covers the workloads.

Workloads: the sandbox verification probe, toolchain detection, a full
evaluation (compile, header checks, nm, ar, link, Python reference, case
drivers, completeness probes) of the hand-written reference translation, and
of one broken Stage 7 output. Deliberately hostile test programs are NOT
included: whatever they need must stay denied.

Requires a readable kernel log (``dmesg``). Never used for evaluations: the
log-mode sandbox refuses ``verify()``.

Usage: python scripts/seccomp_profile.py <scratch-dir>
"""

from __future__ import annotations

import collections
import re
import subprocess
import sys
from pathlib import Path

from projecttrans_rl.evaluator.evaluate import evaluate_translation
from projecttrans_rl.evaluator.sandbox import BubblewrapSandbox, run_verification_probe
from projecttrans_rl.evaluator.seccomp import resolve_numbers

ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r'type=1326 .*?comm="(?P<comm>[^"]*)".*?syscall=(?P<nr>\d+)')


class ProfilingSandbox(BubblewrapSandbox):
    """Log-only filter; verification skipped on purpose (development only)."""

    def verify(self):  # noqa: D401
        return {"profiling": True}


def dmesg() -> list[str]:
    return subprocess.run(["dmesg"], capture_output=True, text=True, check=True).stdout.splitlines()


def main(scratch: str) -> int:
    out = Path(scratch)
    out.mkdir(parents=True, exist_ok=False)
    sb = ProfilingSandbox(seccomp_mode="log")
    before = len(dmesg())
    try:
        run_verification_probe(sb)
    except Exception as exc:  # the probe's escape attempts are expected to be logged and must stay denied
        print("probe:", exc)
    evaluate_translation(ROOT / "examples/tiny_geometry", ROOT / "tests/fixtures/stage8/tiny_geometry_cpp_reference",
                         out / "ref", cases_path=ROOT / "evaluation/tiny_geometry/cases.json", sandbox=sb)
    evaluate_translation(ROOT / "examples/tiny_geometry",
                         ROOT / "docs/experiments/stage7_translation_baseline/kaggle_20261202-134140/run/baseline/"
                                "manifest/workspace", out / "stage7_b",
                         cases_path=ROOT / "evaluation/tiny_geometry/cases.json", sandbox=sb)
    seen: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for line in dmesg()[before:]:
        m = LINE.search(line)
        if m:
            seen[int(m.group("nr"))][m.group("comm")] += 1
    names = resolve_numbers(sorted(seen))
    if not seen:
        print("no syscalls outside the allowlist were used")
    for nr in sorted(seen):
        print(f"{names[nr]:<20} nr={nr:<4} by {dict(seen[nr])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
