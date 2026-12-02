# Local Development and Evaluation

## 1. Purpose

Use the local machine for deterministic development and evaluation. Do
not require local Qwen3-8B inference or training.

Local tasks: - Repository analysis. - Context construction tests. -
Dataset validation. - Translation artifact inspection. - C++ compilation
and test execution in a sandbox. - Differential testing. - Metrics
aggregation. - Adapter/artifact metadata inspection.

Kaggle tasks: - Qwen3-8B inference. - QLoRA/SFT. - GRPO feasibility and
training. - GPU-intensive comparisons.

## 2. Local environment

Support Linux first, with Windows support where practical.

Required: - Python version declared in `pyproject.toml`. - C++17
compiler: GCC or Clang. - CMake if selected as the target build
system. - Docker or another supported isolation runtime for generated
native code. - Git.

Create a local virtual environment and install the package in editable
mode. Provide platform-specific setup instructions.

Do not install the Kaggle CUDA/PyTorch stack locally unless needed for a
separate local inference experiment.

## 3. Local CLI commands

Implement a CLI with commands equivalent to:

-   `projecttrans analyze <repo>`
-   `projecttrans inspect <manifest>`
-   `projecttrans validate-dataset <dataset>`
-   `projecttrans validate-output <translated-repo>`
-   `projecttrans evaluate <source-repo> <translated-repo> --sandbox <runtime>`
-   `projecttrans compare <results-directory>`

The exact command syntax may be improved, but document it and keep it
stable.

## 4. Evaluation input/output

An evaluation run should receive: - Original Python repository. -
Translated C++ repository. - Project manifest. - Test specification and
hidden tests, mounted only inside the evaluator. - Compiler/build
configuration. - Sandbox configuration.

It should produce a versioned JSON report with: - Build result. - Test
count and pass count. - Differential test result. - Interface
consistency. - Project completeness. - Unsupported constructs. -
Timeout/resource-limit events. - Compiler and test diagnostics. -
Runtime benchmark only when valid. - Evaluation environment metadata.

Never treat missing tests as passing tests. Report `not_run` separately
from `passed`.

## 5. Local hardware constraints

Do not load the 8B model by default. The local GPU has limited VRAM
compared with Qwen3-8B requirements. CPU-based analyzer and evaluator
workflows must be fully functional.

If a small local model is used for optional smoke tests, label the
results as a different model/experiment and never compare them as if
they were Qwen3-8B results.

## 6. Reproducible comparisons

The local evaluator must be able to compare: - Base Qwen3-8B output
artifacts. - Project-context baseline artifacts. - SFT adapter output
artifacts. - RL adapter output artifacts.

For each run, record: - Model ID and revision. - Adapter ID/hash. -
Prompt version. - Analyzer schema version. - Dataset split and
repository IDs. - Generation settings. - Reward version. - Compiler
version and flags. - Sandbox image/version. - Seed where applicable.

The evaluator should not need the model weights to assess saved
translations.

## 7. Implemented evaluator (Stage 8)

``` bash
# one translated project vs its original Python project (differential cases optional)
projecttrans evaluate examples/tiny_geometry path/to/workspace --out /tmp/ev \
    --cases evaluation/tiny_geometry/cases.json [--sandbox auto|bubblewrap|docker|podman|disabled] [--format json]
# every condition of a saved Stage 7 run
projecttrans evaluate-run docs/experiments/stage7_translation_baseline/kaggle_20261202-134140/run/baseline \
    examples/tiny_geometry --out /tmp/ev_abc --cases evaluation/tiny_geometry/cases.json
```

Exit codes: 0 evaluated (whatever the results), 2 usage error, 3 refused (no verified sandbox or no supported
compiler; nothing was built or run). Output: `report.json` (versioned, schema `1`), `report.md`, build logs,
generated harnesses, and staged read-only copies of the inputs. The output directory must be new or empty.

Reports (schema 2) keep six metric groups separate (structural, compilation, linking, runtime, behavioural
equivalence, completeness) and never combine them. Each report has `integrity` (input hashes, case ids, evaluator
commit, compiler, sandbox and seccomp policy hash) and `translation` (model, revisions, condition, prompt and
generation settings, read from the Stage 7 `metadata.json` next to the workspace).

Local requirements: `bubblewrap`, `libseccomp`, unprivileged user namespaces, GCC ≥ 13, x86_64. Re-derive or
check the syscall allowlist after toolchain upgrades with `python scripts/seccomp_profile.py <new dir>` (needs a
readable `dmesg`).
`not_run`, `unsupported` and `reference_error` cases are reported separately from `pass`/`fail`. A project
without tests is `no_tests_found`, never "passed". See `docs/IMPLEMENTATION_NOTES.md` (Stage 8) and
`docs/SECURITY_AND_REPRODUCIBILITY.md` §8.
