# ProjectTrans-RL

ProjectTrans-RL is a research prototype for **project-aware
Python-to-C++17 migration using a pretrained Qwen3-8B model and
execution-guided reinforcement learning**.

The development split is:

-   **Kaggle (2 × Tesla T4):** Qwen3-8B inference, QLoRA experiments,
    training, and GPU-heavy evaluation.
-   **Local machine:** repository analysis, implementation, C++
    compilation, tests, dataset inspection, and validation of exported
    adapters/results.
-   **Shared source of truth:** this repository. Kaggle notebooks should
    import project modules rather than contain duplicated
    implementations.

> Research goal: test whether repository-level structural context and
> execution-guided policy optimization improve behavioral correctness
> when translating complete Python repositories to C++17.

This is an experimental system, not a promise of automatic semantic
equivalence. Every result must be supported by reproducible tests.

## Current status

| Stage | Status |
|-------|--------|
| 0 — Package scaffold, config schema, CLI | Implemented |
| 1 — Repository scanner | Implemented |
| 2 — Static AST extraction | Implemented |
| 3 — Symbol tables, import/name resolution, dependency graphs (plan Stages 3 + 4) | Implemented |
| 5 — Project manifest and token-budgeted context builder | Implemented |
| 6 — Exact Qwen3 token budgeting, budget experiment, partition analysis | Implemented |
| 7 — Baseline translation: provider interface, prompts A/B/C, validated output, workspace | Implemented; first Qwen3-8B Kaggle run done (short context, format validity only); **8K/16K/32K feasibility probe pending** |
| 8 / 8.1 — Sandboxed C++17 build, execution and differential evaluator; seccomp hardening, process-isolated cases, compiler-evidence completeness | Implemented (bubblewrap + seccomp verified locally; Docker/Podman and GCC 13 not validated); Stage 7 A/B/C outputs: **0/4 files compile in every condition** |
| 9–13 — Dataset, rewards, QLoRA, GRPO, report | **Not implemented** |

Details and known limitations: [`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md).

## Quick start (local, CPU only)

Requires Python ≥ 3.11. No PyTorch, Transformers, GPU or model download.

``` bash
python -m venv .venv && . .venv/bin/activate     # or: uv venv .venv
pip install -e ".[dev]"
python -m pytest -q                              # run the test suite
projecttrans --help
projecttrans scan path/to/python/repo            # human-readable summary
projecttrans scan path/to/repo --format json -o scan.json --exclude "docs/"
projecttrans extract path/to/repo                # static AST facts (text summary)
projecttrans extract path/to/repo --format json -o ast.json
projecttrans resolve path/to/repo                # symbols, imports, module/symbol/call graphs
projecttrans resolve path/to/repo --format json --section module-graph -o graph.json
projecttrans manifest path/to/repo -o analysis/    # versioned, sharded project manifest
projecttrans inspect analysis/ --module pkg/core.py --depth 2
projecttrans context analysis/ --repo path/to/repo --module pkg/core.py --max-tokens 16000
projecttrans show-config --config configs/default.toml
```

### Exact Qwen3 token counting (optional)

The analyzer, manifest and default context commands need no ML packages.
For exact budgets with the `Qwen/Qwen3-8B` tokenizer (pinned revision in
`configs/default.toml`; only tokenizer files are downloaded, never weights;
PyTorch is not required):

``` bash
pip install -e ".[tokenizer]"
projecttrans context analysis/ --repo path/to/repo --module pkg/core.py --tokenizer qwen --max-tokens 16000
projecttrans partition analysis/ --repo path/to/repo --module pkg/big.py --tokenizer qwen --max-tokens 16000
PROJECTTRANS_RUN_TOKENIZER_TESTS=1 python -m pytest -q   # also run the real-tokenizer tests
python scripts/context_budget_experiment.py --config configs/qwen3_context_budget.toml \
    --repo name=path/to/repo --manifests /tmp/manifests --out results/
```

### Baseline translation (Stage 7)

Context budget: 16K by default, 32K at most (enforced). A dry run builds the exact Qwen3 chat
prompts for conditions A/B/C and checks them against the 40960-token window. It needs only the
tokenizer, no GPU:

``` bash
projecttrans manifest examples/tiny_geometry -o /tmp/tg_manifest
projecttrans translate /tmp/tg_manifest --repo examples/tiny_geometry --out /tmp/tg_dry          # dry run
projecttrans translate /tmp/tg_manifest --repo examples/tiny_geometry --out /tmp/tg_run --provider qwen  # CUDA GPU
```

Real generation (`--provider qwen`) loads Qwen3-8B in 4-bit on GPU 0. Use
`notebooks/03_translation_baseline.ipynb` on Kaggle or Colab (it loads `configs/kaggle_t4.toml`, which uses
the exact Qwen3 tokenizer, and can run the 8K/16K/32K long-context feasibility probe). Outputs are validated before writing, but they
are **not compiled or tested** until Stage 8.

### Evaluation (Stage 8)

Generated C++ is compiled and run only inside a verified sandbox (bubblewrap with a seccomp allowlist locally,
or Docker/rootless Podman). Without one, the evaluator refuses (`sandbox_unavailable`, exit code 3). See
[`docs/SECURITY_AND_REPRODUCIBILITY.md`](docs/SECURITY_AND_REPRODUCIBILITY.md) §8.

``` bash
projecttrans evaluate examples/tiny_geometry tests/fixtures/stage8/tiny_geometry_cpp_reference \
    --out /tmp/ev_ref --cases evaluation/tiny_geometry/cases.json      # known-good reference: 17/17 pass
projecttrans evaluate-run docs/experiments/stage7_translation_baseline/kaggle_20261202-134140/run/baseline \
    examples/tiny_geometry --out /tmp/ev_abc --cases evaluation/tiny_geometry/cases.json
```

`projecttrans scan` exit codes: `0` ok, `1` scan truncated by limits,
`2` invalid root/config.

## Start here

1.  Read [`CLAUDE.md`](CLAUDE.md). It is the implementation contract for
    Claude Code.
2.  Read [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md).
3.  Follow [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md)
    in order. Do not jump straight to RL.
4.  Use [`docs/KAGGLE_WORKFLOW.md`](docs/KAGGLE_WORKFLOW.md) for Kaggle
    setup.
5.  Use [`docs/LOCAL_EVALUATION.md`](docs/LOCAL_EVALUATION.md) to
    validate results locally.
6.  Follow [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md) for
    controlled experiments.

## Initial fixed choices

  -----------------------------------------------------------------------
  Item                                Initial choice
  ----------------------------------- -----------------------------------
  Source language                     Python 3

  Target language                     C++17

  Base model                          `Qwen/Qwen3-8B`

  Model use                           Instruction/chat generation; verify
                                      the exact model revision and
                                      tokenizer

  Training                            4-bit QLoRA experiments, then a
                                      carefully constrained RL experiment

  RL candidate                        GRPO, only after a working non-RL
                                      baseline and SFT/QLoRA pipeline

  Kaggle hardware                     2 × NVIDIA Tesla T4, each reported
                                      as 14.56 GiB usable

  Local role                          CPU-first analysis and evaluation;
                                      do not assume the 8B model fits
                                      local VRAM

  Main evaluator                      C++ build + differential tests +
                                      hidden tests + project-completeness
                                      checks
  -----------------------------------------------------------------------

## Important design rule

The project analyzer and evaluator must work without loading Qwen. Keep
deterministic tooling separate from model code. This allows local
development and reliable tests without consuming Kaggle GPU time.

## Expected deliverables

Claude Code should create:

-   A Python package for repository scanning, AST analysis,
    symbol/import resolution, dependency graphs, and project-context
    serialization.
-   A translation orchestration layer with a model-provider interface.
-   A secure, time-limited build/test evaluator.
-   A dataset format and validation tools.
-   Reward functions and experiment logging.
-   Kaggle-ready notebooks (thin orchestration notebooks importing
    package modules).
-   Local CLI commands and automated tests.
-   Reproducible configuration files and documentation.

See `docs/IMPLEMENTATION_PLAN.md` for exact stages and acceptance
criteria.
