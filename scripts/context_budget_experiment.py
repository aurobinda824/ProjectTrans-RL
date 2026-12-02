"""Thin wrapper: Stage 6 context-budget experiment.

Example (exact Qwen3 tokenizer; needs `pip install -e ".[tokenizer]"`):

    python scripts/context_budget_experiment.py \
        --config configs/qwen3_context_budget.toml \
        --repo cpython_stdlib=$(python -c 'import sysconfig; print(sysconfig.get_paths()["stdlib"])') \
        --repo projecttrans=. \
        --manifests /tmp/ptrl-manifests --out docs/experiments/stage6_context_budget
"""

import sys

from projecttrans_rl.experiments.context_budget import main

if __name__ == "__main__":
    sys.exit(main())
