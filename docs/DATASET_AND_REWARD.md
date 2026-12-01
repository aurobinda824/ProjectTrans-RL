# Dataset, Trajectories, and Reward Design

## 1. Dataset unit

The primary data unit is a **repository**, not a code snippet.

A repository record should contain: - Unique repository ID. - Source
language and version. - Target language and version. - Repository files
and relative paths. - License and provenance. - Build/test
instructions. - Test availability and reliability. - Dependency
metadata. - Analyzer manifest. - Optional human/reference translation. -
Train/validation/test split.

Split by repository. Never place files from the same repository in
different splits.

## 2. Data sources

Investigate multilingual code datasets and public repositories, but
verify: - License permits the intended use. - Repository is still
available. - Source code and tests are complete. - The target-language
reference, if any, is genuinely equivalent. - There is no near-duplicate
leakage across splits.

Function-level datasets can be used for auxiliary pretraining or smoke
tests, but they do not replace repository-level evaluation.

## 3. Suggested record structure

Use a versioned JSONL or equivalent schema. A record should include:

-   `schema_version`
-   `repository_id`
-   `source_revision`
-   `license`
-   `source_language`
-   `target_language`
-   `source_root`
-   `test_spec`
-   `manifest_path`
-   `split`
-   `provenance`
-   `notes`

Trajectory records should additionally contain: - `trajectory_id` -
`state_summary` - `available_actions` - `chosen_action` -
`model_prompt_version` - `model_revision` - `generated_action` -
`evaluator_result` - `reward_components` - `total_reward` -
`termination_reason`

Do not duplicate large source files into metadata JSON if file
references are sufficient.

## 4. Leakage prevention

-   Split at repository level.
-   Deduplicate by content hash and similarity checks.
-   Keep hidden tests outside model context and training data.
-   Do not expose hidden-test outputs to the model.
-   Do not use hidden tests to tune prompts or reward weights
    repeatedly.
-   Keep validation and final test sets separate.
-   Record any repositories used during prompt development.

## 5. Evaluation metrics

Report each metric separately:

### Build success

Fraction of evaluated target repositories that compile successfully.

### Test pass rate

Passed tests divided by tests actually run. Also report number of tests
and repositories. Do not conflate micro- and macro-averages.

### Differential behavior

For the same generated inputs, compare source Python and target C++
outputs, exceptions, and observable side effects where defined.

### Project completeness

Fraction of required source modules/public symbols represented in the
target project. Define the denominator before experiments.

### Interface consistency

Fraction of cross-module references that resolve to compatible target
declarations/definitions.

### Unsupported-feature handling

Count unsupported source constructs and whether the system reports them
accurately.

### Runtime performance

Optional secondary metric. Use identical input distributions, controlled
compiler flags, warm-up, repeated measurements, and report hardware. Do
not reward speed until correctness is acceptable.

## 6. Reward components

Return a structured object, not just one scalar:

-   `build_component`
-   `test_component`
-   `differential_component`
-   `completeness_component`
-   `interface_component`
-   `unsupported_penalty`
-   `performance_component` (disabled initially)
-   `total_reward`

Use weights in a versioned configuration. Explain normalization and
bounds.

Important principles: - Compilation alone is insufficient. - A project
that translates only visible test cases must not receive a high
reward. - Missing tests are not passes. - Incomplete projects must be
penalized. - Hidden tests should be used only by the evaluator and
reward service, never placed in prompts. - Do not reward arbitrary code
deletion or test modification. - Freeze reward weights before final
held-out evaluation.

## 7. RL decision granularity

Initial tractable decision: - Prompt includes project context and one
source module. - Model emits a structured translation/repair action for
that module. - Orchestrator applies the action in a temporary
workspace. - Evaluator checks local module and complete project where
possible. - Reward includes module and project-level outcomes.

Later extend to multi-step episodes: - Choose next module. -
Translate. - Inspect diagnostics. - Repair module/interface. - Finalize
project.

The initial RL experiment should not pretend that one model response
solves an entire arbitrary repository. Log action sequences and project
state transitions.
