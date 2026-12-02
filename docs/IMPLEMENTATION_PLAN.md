# Implementation Plan and Acceptance Criteria

Implement in order. Do not skip ahead to model training.

## Stage 0 --- Repository scaffold

Create a Python package and directories:

``` text
projecttrans_rl/
  __init__.py
  config/
  analyzer/
  context/
  translator/
  environment/
  evaluator/
  rewards/
  data/
  training/
  experiments/
  cli/
tests/
notebooks/
scripts/
configs/
docs/
```

Also create:

-   `pyproject.toml`
-   `.gitignore`
-   `README.md`
-   `requirements-local.txt`
-   `requirements-kaggle.txt` or a Kaggle setup script that preserves
    the preinstalled PyTorch/CUDA stack.
-   A configuration schema.

Acceptance: - Package imports locally. - CLI help works. - Unit test
command is documented. - No model download is needed for package tests.

## Stage 1 --- Repository scanner

Implement configurable file discovery, ignore rules, relative paths,
package detection, configuration-file discovery, and stable file IDs.

Tests: - Flat project. - Nested packages. - Namespace package. -
`__init__.py`. - Virtual environment and `.git` exclusions. - Symlink
handling. - Non-UTF-8 or unreadable files. - Empty repository.

Acceptance: - No dependency/site-packages directory is accidentally
scanned by default. - Paths are normalized and relative to repository
root. - Scanner never follows symlinks outside the repository.

## Stage 2 --- AST extraction

Extract module-level and nested definitions, functions, async functions,
classes, methods, decorators, annotations, defaults, docstrings,
assignments, exception raises, imports, and line ranges.

Preserve scope and parent relationships. Detect instance attributes such
as `self.name` where possible.

Tests: - Nested functions. - Decorators. - Async functions. -
Positional-only and keyword-only parameters. - Default arguments. - Type
annotations. - Class inheritance. - `self.x` assignments. - Syntax
errors. - Conditional definitions.

Acceptance: - AST facts have source locations. - Syntax errors are
structured diagnostics. - Parsing one bad file does not abort the
repository scan.

## Stage 3 --- Symbol tables and import resolution

Implement module scopes, class/function scopes, symbol definitions,
imported aliases, relative imports, package imports, `__init__.py`
exports, and unresolved imports.

Tests: - `import x`. - `import x as y`. - `from x import y`. -
`from .x import y`. - `from ..pkg import z`. - Re-export from
`__init__.py`. - Shadowing of imported names. - Wildcard imports. -
Ambiguous module names. - Namespace packages.

Acceptance: - Resolved and unresolved references are distinguished. - No
false resolution based solely on matching identifier strings. -
Ambiguity is reported, not guessed.

## Stage 4 --- Graphs

Create: - Module import graph. - Symbol/reference graph where confidence
is known. - Strongly connected components. - Cycle diagnostics. -
Dependency order for acyclic components.

Tests: - Linear dependencies. - Diamond dependencies. - Circular
imports. - Isolated modules. - Multiple import edges. - Unresolved
import edges.

Acceptance: - Graph nodes map to stable module IDs. - Edge types and
evidence are recorded. - Cycles do not crash ordering logic.

## Stage 5 --- Project manifest and context builder

Serialize a versioned manifest. Add context selection under a
configurable token budget. Include relevant module interfaces and
dependency relationships.

Tests: - JSON round-trip. - Stable serialization. - Large repository
context truncation. - Context provenance. - Token budget enforcement. -
No accidental inclusion of secrets or ignored files.

Acceptance: - Context is deterministic for a fixed repository and
configuration. - Every included fact can be traced to a
file/symbol/line. - Static facts are distinct from inferred
descriptions.

## Stage 6 --- Tokenizer-aware context budgeting and oversized modules (inserted after Stage 5 review)

Later stages were renumbered by one; their former numbers are kept in the
headings.

Replace approximate token estimates with the real `Qwen/Qwen3-8B` tokenizer
(pinned revision), measure context budgets, and design safe handling of
modules that do not fit one context. No translation, training or RL.

Implement: - Optional, lazily imported tokenizer layer (tokenizer files only,
pinned revision, identity metadata, no silent fallback). - Exact budget
enforcement on the assembled context; structured
`context_budget_exceeded` results (source never truncated). - Exclusion
reasons and per-item provenance (file hash, priority, tokens). -
Reproducible 8K/16K/32K budget experiment (JSONL + report). - Semantic
partition analysis (or a documented plan) that never discards source.

Acceptance: - Core analyzer/manifest/context code runs without ML
dependencies; tokenizer tests are opt-in and network-independent for the
core suite. - Assembled context tokens <= budget for exact counters. -
Experiment results recorded for small/medium/large/many-dependency/
cyclic/class-hierarchy/dynamic-import modules incl. `asyncio/tasks.py`
and `typing.py`. - Partitions are never reported as independently
translatable when their dependencies are unresolved.

## Stage 7 --- Baseline translation (formerly Stage 6)

Budget decision (Stage 6 review): 16K tokens is the initial default context
budget and 32K the experimental maximum (enforced in configuration); context +
`max_new_tokens` must fit the model window (40960 at the pinned revision).

Create a provider interface and a Hugging Face Qwen3 implementation. The
local test suite must use a mock provider so it does not need GPU/model
downloads.

Implement: - Prompt versioning. - Qwen chat-template use. - Generation
settings. - Structured output parsing. - Retry only for recoverable
format errors. - Model/revision/tokenizer metadata.

Run controlled comparisons: A. Source file only. B. Source file plus
project manifest. C. Source file plus selected dependency interfaces and
project manifest.

Acceptance: - At least one small multi-file project is translated into a
target workspace. - Generated outputs are validated before writing. -
Baseline metrics are saved.

## Stage 8 --- Evaluator (formerly Stage 7)

Implement safe evaluation behind an explicit sandbox interface.

Required: - Build configuration generation/validation. - C++17
compilation. - Test harness. - Differential tests for comparable
source/target inputs. - Hidden test support. - Build/test timeout and
output limits. - Structured diagnostics. - Project completeness and
interface checks.

Acceptance: - A known-good translated sample passes. - Deliberately
broken samples fail with useful diagnostics. - No generated native
binary runs on the host without configured isolation. - If sandbox is
unavailable, evaluator refuses execution and documents setup.

Status (Stage 8 implementation): implemented with a verified bubblewrap
sandbox (Docker/Podman backend implemented but not exercised locally).
Known-good fixture: 17/17 supported differential cases pass. Broken
variants fail with categorized diagnostics. Without a verified sandbox the
result is `sandbox_unavailable` (CLI exit 3). Initial GCC requirement:
`>= 13`; the local toolchain is GCC 16.2.1 (GCC 13 comes with the
`gcc:13` container image). See `docs/IMPLEMENTATION_NOTES.md`.

Stage 8.1 (hardening): seccomp allowlist (default EPERM, no namespace or
mount syscalls, native ABI only), one sandboxed process per differential
case with a validated file protocol, completeness states from compiler
and linker evidence, report schema 2 with integrity and provenance
metadata. GCC 13 and the Docker/Podman backend are still not validated
locally.

## Stage 9 --- Dataset and trajectory preparation (formerly Stage 8)

Create repository-level records, source/target pairs where available,
test metadata, licenses/provenance, and train/validation/test split by
repository.

Acceptance: - No repository or near-duplicate project crosses splits. -
Hidden tests are not present in model prompts. - Missing tests are
marked as missing, not passed. - Data validation catches malformed
records and missing files.

## Stage 10 --- Reward design (formerly Stage 9)

Implement independent reward components: - Build reward. -
Differential/test correctness. - Project completeness. - Interface
consistency. - Unsupported-feature penalty. - Optional performance
reward only after correctness.

Keep weights in config. Return component scores and evidence, not only a
scalar.

Acceptance: - Unit tests cover every reward component. - Incorrect code
cannot receive a high reward merely by compiling. - Missing test
coverage is not interpreted as correctness. - Reward calculations are
reproducible.

## Stage 11 --- Qwen3-8B QLoRA/SFT experiment (formerly Stage 10)

Create Kaggle notebook(s) and reusable training scripts.

Start with a tiny smoke test: - Load `Qwen/Qwen3-8B` in 4-bit NF4. - T4
compute dtype FP16. - Small sequence length. - Microbatch 1. - LoRA rank
8 as an initial value. - Gradient checkpointing. - Verify adapter
save/reload. - Record peak memory and runtime.

Do not assume the two T4 cards pool memory. Start with one GPU. Only
test two-GPU distributed training after single-GPU behavior is correct.

Acceptance: - Model loads. - One tiny training step completes. - Adapter
saves and reloads. - A held-out prompt can be evaluated. - Checkpoint
metadata is complete.

## Stage 12 --- GRPO experiment (formerly Stage 11)

Only proceed after Stages 7--11 work.

Start with a narrow decision: - Given project context and one source
module, generate a candidate target module or repair. - Generate a very
small group of candidates. - Evaluate candidates in the sandbox. -
Calculate transparent rewards. - Train a LoRA policy using GRPO if the
installed TRL API and T4 memory permit.

Keep project-level context in the prompt. Do not reduce the research
task to isolated function translation.

Acceptance: - A short smoke run completes and resumes. - Memory use is
recorded. - Reward components are logged. - Base model, SFT model, and
RL adapter are compared on the same repository-level held-out set. - If
GRPO does not fit or is unstable, document the failure and preserve a
valid non-RL baseline. Do not claim RL results.

## Stage 13 --- Local evaluation and final report (formerly Stage 12)

Export adapters and experiment manifests. Locally run: - Analyzer. -
Translation artifact validation. - C++ build/test in sandbox. -
Differential tests. - Metrics aggregation. - Comparison report.

Acceptance: - Evaluation works without Kaggle runtime. - It does not
require loading Qwen3. - Report contains environment, model revision,
prompt version, dataset split, metrics, failures, and limitations.
