"""Stage 0: the package imports locally without heavy ML dependencies."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

SUBPACKAGES = [
    "projecttrans_rl",
    "projecttrans_rl.config",
    "projecttrans_rl.analyzer",
    "projecttrans_rl.context",
    "projecttrans_rl.translator",
    "projecttrans_rl.environment",
    "projecttrans_rl.evaluator",
    "projecttrans_rl.rewards",
    "projecttrans_rl.data",
    "projecttrans_rl.training",
    "projecttrans_rl.experiments",
    "projecttrans_rl.cli",
]

HEAVY = ("torch", "transformers", "accelerate", "bitsandbytes", "peft", "trl", "datasets")


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    importlib.import_module(name)


def test_import_does_not_pull_heavy_ml_libraries():
    code = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in SUBPACKAGES)
        + f"heavy = [m for m in {HEAVY!r} if m in sys.modules]\n"
        + "print(','.join(heavy))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""
