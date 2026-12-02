"""Sandboxed C++17 build, execution and differential evaluation (Stage 8 / 8.1).

Independent of any model or translation provider. Entry point:
:func:`projecttrans_rl.evaluator.evaluate.evaluate_translation`
(CLI: ``projecttrans evaluate``).

Modules:

* :mod:`.sandbox` - verified isolation backends (docker / podman /
  bubblewrap); ``sandbox_unavailable`` when none verifies.
* :mod:`.seccomp` - syscall allowlist (libseccomp BPF) for bubblewrap.
* :mod:`.project` - symlink-safe discovery and read-only staging of inputs.
* :mod:`.toolchain` - GCC detection inside the sandbox.
* :mod:`.compiler` - per-file compilation, header self-containment, link
  check, diagnostics classification.
* :mod:`.test_discovery` - static discovery of the original Python tests.
* :mod:`.differential` - language-independent cases, Python reference and
  C++ harness execution, comparison.
* :mod:`.completeness` - expected Python symbols vs C++ symbols (compiler/linker evidence).
* :mod:`.evaluate` - orchestration and the versioned report.
"""

from .evaluate import EVALUATION_SCHEMA_VERSION, EVALUATOR_VERSION, deterministic_view, evaluate_translation
from .sandbox import SandboxUnavailable, select_sandbox

__all__ = ["EVALUATION_SCHEMA_VERSION", "EVALUATOR_VERSION", "SandboxUnavailable", "deterministic_view",
           "evaluate_translation", "select_sandbox"]
