"""ProjectTrans-RL: project-aware Python-to-C++17 migration research prototype.

Importing this package must never import PyTorch, Transformers or download a
model. Heavy, GPU-only code lives behind explicit imports in later stages.

Implemented so far:
    * Stage 0 - package scaffold, configuration schema, CLI.
    * Stage 1 - deterministic repository scanner (:mod:`projecttrans_rl.analyzer`).
"""

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]
