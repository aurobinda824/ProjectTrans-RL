# Project Specification

## 1. Research objective

Build and evaluate a system that translates complete Python repositories
into C++17 repositories while using project-level structural context and
execution feedback.

The research question is:

> Does project-aware context combined with execution-guided policy
> optimization improve behavioral correctness and completeness in
> cross-language project migration compared with prompt-only and
> context-aware LLM baselines?

This is a research hypothesis, not an assumed result.

## 2. Scope of the first prototype

### Included

-   Python 3 source repositories.
-   C++17 target repositories.
-   Multi-file projects with local imports.
-   Functions, classes, basic inheritance, exceptions, collections,
    file/module boundaries, and common standard-library patterns.
-   Static repository analysis.
-   Project/module dependency graphs.
-   Context selection for model prompts.
-   Translation and repair actions.
-   C++ build and test evaluation.
-   Differential testing where the source can be run.
-   Qwen3-8B baseline and QLoRA experiments.
-   A constrained GRPO experiment if hardware and implementation permit.

### Initially excluded or reported as unsupported

-   Arbitrary native extensions.
-   Complex metaprogramming and dynamic code generation.
-   Arbitrary third-party Python packages without a defined C++
    replacement.
-   GUI applications and platform-specific frameworks.
-   Network services requiring live external systems.
-   Projects whose behavior cannot be tested or specified.
-   Full automatic conversion of every Python feature.

Unsupported constructs must be reported explicitly. They must not be
silently dropped.

## 3. Core system components

### A. Repository analyzer

Input: repository root.

Output: versioned project manifest containing:

-   Files and relative paths.
-   Package/module identities.
-   Imports and import aliases.
-   Functions, signatures, annotations, decorators, docstrings.
-   Classes, bases, methods, and detectable attributes.
-   Scope and symbol information.
-   Call/reference information with resolution confidence.
-   Module dependency graph.
-   Cycles and strongly connected components.
-   Entry-point candidates.
-   Configuration and dependency metadata.
-   Diagnostics and unsupported constructs.

The analyzer must not execute repository code.

### B. Project context builder

Creates bounded model context from analyzer output. It should select:

-   Current source file.
-   Its imports and imported public interfaces.
-   Direct dependants when interface changes may affect them.
-   Relevant classes/functions.
-   Previously translated files and their interfaces.
-   Project-wide conventions and target build configuration.

It must track token budget and record which context items were included
or omitted.

### C. Translation agent

The model should emit a validated action, initially one of:

-   `TRANSLATE_MODULE`
-   `REPAIR_MODULE`
-   `UPDATE_INTERFACE`
-   `REQUEST_CONTEXT`
-   `FINALIZE_PROJECT`

The orchestrator, not the model, controls filesystem paths and tool
execution. The model may propose a logical module ID; the orchestrator
resolves it to a safe path.

### D. Project environment

Maintains:

-   Original repository.
-   Target workspace.
-   Current translation status.
-   Dependency/interface status.
-   Build/test history.
-   Current diagnostics.
-   Remaining modules.
-   Action history.

### E. Evaluator

Measures separately:

-   Build success.
-   Test pass rate.
-   Differential behavior.
-   Interface consistency.
-   Project completeness.
-   Unsupported construct coverage.
-   Runtime performance, only when benchmark conditions are controlled.

### F. Training

-   Establish prompt-only baseline.
-   Build supervised examples/trajectories.
-   Optionally perform QLoRA SFT warm-up.
-   Run constrained GRPO experiments only after evaluator and reward are
    reliable.
-   Keep an unmodified base-model baseline for comparison.

## 4. Translation action contract

Use a versioned JSON schema. A translation action should include:

-   Schema version.
-   Action type.
-   Logical module ID.
-   Target relative path (resolved/validated by orchestrator).
-   Generated source text or structured patch.
-   Declared public symbols.
-   Dependencies used.
-   Explanation/assumptions.
-   Unsupported features.
-   Confidence or uncertainty notes.

Reject malformed JSON, unknown action types, invalid module IDs, path
traversal, missing required fields, and output that exceeds configured
size limits.

Prefer full-file replacement in the first prototype. Add structured
patching only after full-file actions are reliable.

## 5. Repository output contract

A translated project must include:

-   C++ source and header files.
-   CMake or another explicit build configuration.
-   Test harness/adapted tests where possible.
-   A migration report.
-   A mapping from source modules/symbols to target files/symbols.
-   Unsupported/approximated behavior report.
-   Evaluation report with exact commands and environment metadata.

## 6. Non-goals

-   Do not optimize C++ runtime speed before behavioral correctness is
    measured.
-   Do not claim formal semantic equivalence.
-   Do not train Qwen from scratch.
-   Do not build a general-purpose autonomous software engineer in the
    first version.
-   Do not make RL the first milestone.
