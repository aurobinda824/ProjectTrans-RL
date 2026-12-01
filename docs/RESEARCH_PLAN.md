# Research Plan and Experimental Design

## 1. Main question

Does project-aware structural context combined with execution-guided
reinforcement learning improve behavioral correctness and completeness
in Python-to-C++17 repository migration?

## 2. Hypotheses

-   H1: Project-level context improves translation outcomes over
    isolated-file context.
-   H2: Execution feedback improves outcomes over one-shot generation.
-   H3: RL policy optimization improves outcomes over prompt-only and
    supervised baselines.
-   H4: Dependency-aware translation order reduces cross-module
    interface errors.

These are hypotheses to test, not claims.

## 3. Required baselines

Evaluate on identical repository splits:

A. File-only prompt baseline. B. Project manifest/context baseline. C.
Project context + iterative compiler/test feedback. D. SFT/QLoRA model
with project-aware examples. E. RL-adapted model with the same project
context and evaluator.

Where compute permits, add an ablation: - RL without dependency graph. -
RL with dependency graph. - RL without test feedback. - RL with test
feedback.

## 4. Control variables

Keep constant where possible: - Base model revision. - Tokenizer
revision. - Dataset split. - Prompt template except the context variable
being tested. - Generation temperature/top-p/max tokens. -
Test/evaluator version. - Compiler and flags. - Reward version. - Number
of attempts/tool calls. - Token and compute budget.

Record unavoidable differences.

## 5. Model training sequence

### First: no training

Establish Qwen3-8B zero-shot/prompt baselines.

### Second: optional QLoRA/SFT

Use repository-aware examples and verified target outputs. Compare
against the unmodified base model.

### Third: GRPO

Use candidate generation and execution-based rewards. Start with a small
action scope and small group size. Compare against best-of-N sampling,
which is a non-RL search baseline.

Do not call best-of-N or repeated prompting RL.

## 6. GRPO feasibility and scientific validity

T4 × 2 is a constrained environment for online RL with an 8B model.
Quantized weights do not eliminate activation, generation, optimizer,
and rollout memory costs.

Before a full run: - Verify the exact TRL GRPO API installed. - Run a
minimal synthetic GRPO smoke test. - Measure per-GPU memory and time. -
Test checkpoint/resume. - Record generation group size and completion
lengths. - Verify reward function receives the correct prompt/completion
and cannot see hidden-test content. - Confirm gradients update the
intended LoRA parameters.

If the online GRPO experiment cannot fit or is not stable, report that
limitation. Do not substitute a different model without labeling a
separate experiment.

## 7. Statistical reporting

-   Report per-repository results and aggregate metrics.
-   Include sample sizes.
-   Use confidence intervals or bootstrap intervals where appropriate.
-   Report failure categories.
-   Avoid claiming significance from a tiny convenience sample.
-   Freeze final test set until final evaluation.
-   Include negative results.

## 8. Minimum useful result

A useful first paper-quality prototype does not require beating every
commercial model. It should: - Have a reliable repository-level
benchmark. - Have a transparent analyzer/context pipeline. - Compare
meaningful baselines. - Demonstrate reproducible evaluation. - Measure
whether context and execution feedback help. - Clearly state what GRPO
did or did not improve.
