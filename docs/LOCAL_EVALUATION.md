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
