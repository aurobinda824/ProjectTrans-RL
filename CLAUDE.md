# Instructions for Claude Code

You are implementing **ProjectTrans-RL**, a research codebase for
project-aware Python-to-C++17 migration using Qwen3-8B, with Kaggle T4 ×
2 as the training environment and a local machine for development and
evaluation.

Read this file and all relevant documents in `docs/` before making
architectural decisions.

## 1. Work style

1.  Implement incrementally, in the order in
    `docs/IMPLEMENTATION_PLAN.md`.
2.  Do not generate the entire system in one unreviewable pass.
3.  Before each stage, summarize the files you intend to create/change
    and the acceptance criteria.
4.  After each stage, run the relevant tests and report exact commands
    and results.
5.  Never claim a test passed unless you actually ran it.
6.  Do not silently change the research question, languages, base model,
    or RL algorithm.
7.  If a requirement is infeasible on T4 × 2, explain the bottleneck and
    implement a smaller measurable experiment instead of pretending it
    will fit.
8.  Prefer small, typed, documented Python modules over one large
    notebook.
9.  Keep Kaggle notebooks thin: they should install/import the package,
    configure paths, and call reusable functions. Do not duplicate core
    logic in notebooks.
10. Do not commit model weights, large datasets, Kaggle secrets, access
    tokens, or generated binaries.

## 2. Fixed project choices

-   Source language: Python 3.
-   Target language: C++17.
-   Base model: Hugging Face `Qwen/Qwen3-8B`.
-   Kaggle hardware: two Tesla T4 GPUs, approximately 14.56 GiB reported
    usable memory per GPU.
-   Quantized model experiments: BitsAndBytes 4-bit NF4, FP16 compute on
    T4.
-   Parameter-efficient adaptation: PEFT LoRA/QLoRA.
-   RL candidate: TRL GRPO, but only after baseline, evaluator, dataset,
    and QLoRA/SFT stages are working.
-   Local evaluation must not require loading Qwen3-8B. It should
    evaluate saved translated repositories and optional adapter metadata
    on CPU.

Do not assume two 14.56 GiB GPUs form one 29 GiB memory pool. Model
sharding or distributed training must be configured and tested
explicitly.

## 3. Required architecture

Keep these boundaries:

-   `analyzer/`: deterministic source repository inspection.
-   `context/`: project context construction and token-budget-aware
    retrieval.
-   `translator/`: provider interface and Qwen/HF implementation.
-   `environment/`: project state, action validation, orchestration.
-   `evaluator/`: sandboxed build, tests, differential tests,
    completeness metrics.
-   `rewards/`: transparent reward components and reward aggregation.
-   `data/`: schemas, dataset loading, split validation.
-   `training/`: SFT/QLoRA and GRPO entry points/configuration.
-   `experiments/`: configuration, metrics, reproducibility metadata.
-   `cli/`: local commands.
-   `notebooks/`: Kaggle notebook files that call package code.
-   `tests/`: unit, integration, security, and regression tests.

Use a clear package API. Avoid circular imports.

## 4. Analyzer requirements

The analyzer must be static and deterministic. It must not execute the
source project.

Implement, in stages:

1.  Repository scanner with configurable ignore rules.
2.  Python AST extraction for modules, imports, functions, async
    functions, classes, decorators, annotations, docstrings,
    assignments, and source locations.
3.  Scope-aware symbol tables.
4.  Import resolution for absolute, relative, aliased, package, and
    `__init__.py` imports.
5.  Module dependency graph, cycle detection, strongly connected
    components, and dependency ordering where possible.
6.  Conservative call/reference graph. Mark unresolved or dynamic
    references as unresolved; do not invent edges.
7.  Project manifest and stable IDs for files/modules/symbols.
8.  JSON serialization with schema version.
9.  Semantic descriptions must be clearly marked as inferred, not static
    facts. Do not require an LLM for analyzer operation.

The analyzer must tolerate syntax errors and report them as structured
diagnostics rather than crashing the entire repository scan.

Do not assume every directory is a Python package. Do not assume file
path and import module name always map one-to-one. Handle namespace
packages and ambiguous imports conservatively.

## 5. Translation requirements

The translation unit is a project module/file with relevant project
context, not an isolated snippet by default.

A translation request should include:

-   Source file and relative path.
-   Source language and target language.
-   Project manifest and dependency graph.
-   Relevant imported module interfaces.
-   Already translated dependency interfaces/files.
-   Target-language project conventions.
-   Explicit constraints and expected output schema.

Use structured model output where practical. Validate the output before
writing it. Never let model output choose arbitrary filesystem paths.
Resolve all output paths under a controlled translation workspace and
reject path traversal.

The agent must preserve public interfaces and behavior as far as
measurable. It must report unsupported constructs instead of silently
omitting them.

## 6. Evaluator and security requirements

Translated code is untrusted native code.

-   Never execute generated C++ binaries directly on the host without
    isolation.
-   Use a container or another explicit sandbox with no network,
    non-root user, read-only source mount where possible, restricted
    writable output, CPU/memory/process limits, and strict timeouts.
-   If a secure sandbox is unavailable, evaluator must default to a safe
    disabled state and explain how to enable it. Do not provide a
    misleading "safe" mode that merely calls `subprocess.run`.
-   Build and test output must be captured, size-limited, and
    normalized.
-   Prevent path traversal and symlink escapes.
-   Use timeouts for parsing large repositories, compilation, and tests.
-   Do not install arbitrary dependencies from translated project files
    automatically.
-   Keep hidden evaluation tests separate from prompts and training
    data.

## 7. Kaggle and model constraints

Kaggle currently reports PyTorch 2.11.0+cu130, Transformers 5.24.1,
Accelerate 1.16.0, BitsAndBytes 0.50.2, PEFT 0.21.2, TRL 1.19.0, and
Datasets 4.8.5 in the user's runtime. Treat these as observed versions,
not permanent guarantees.

-   Inspect installed versions at notebook runtime.
-   Do not reinstall or upgrade PyTorch/CUDA blindly.
-   Check `torch.cuda.device_count()`, device names, compute capability,
    and free memory.
-   T4 uses FP16; do not assume BF16 support.
-   Start with single-GPU 4-bit inference on GPU 0.
-   Use GPU 1 only after a measured and documented allocation strategy.
-   Do not assume DDP, device maps, or model sharding work
    automatically.
-   Save adapters, tokenizer/config metadata, optimizer/scheduler state
    when applicable, RNG state, training arguments, and experiment
    manifests to Kaggle output/dataset storage.
-   Make training resumable.
-   Do not save the full base model unless explicitly required.
-   Use short sequence lengths and tiny batches initially; measure
    memory.
-   GRPO on two T4s is a constrained experiment. First implement reward
    evaluation and offline trajectory generation. Then test the smallest
    viable GRPO configuration. If full online GRPO is unstable or does
    not fit, report that and retain the baseline/QLoRA results.

## 8. Model and prompt handling

Use `Qwen/Qwen3-8B` as the configured model ID. Verify the model card,
tokenizer chat template, generation behavior, and license before
training. Do not silently substitute another model.

Make thinking mode configurable. For code-only structured outputs, test
whether disabling thinking improves valid output rates; record the
setting in experiment metadata.

Use deterministic decoding for baseline comparisons where possible.
Record temperature, top-p, max tokens, seed, model revision, tokenizer
revision, and prompt version.

## 9. Dataset and research integrity

-   Split data by repository, never by individual file when files from
    the same repository could leak across splits.
-   Keep hidden tests inaccessible to the model and training reward
    prompt.
-   Record source repository license and provenance.
-   Do not assume every repository has a valid test suite.
-   Separate "not tested" from "passed".
-   Distinguish compile success, test pass rate, project completeness,
    interface compatibility, and runtime performance.
-   Never fabricate scores or benchmark results.
-   Report confidence limitations and missing coverage.

## 10. Definition of done

A stage is complete only when:

-   Its documented acceptance criteria are met.
-   Tests run successfully.
-   Failure cases are represented.
-   Public interfaces are documented.
-   Configuration is reproducible.
-   No secrets or large artifacts are committed.
-   The README/implementation notes are updated.

Start by inspecting the existing repository. Preserve user work. Do not
overwrite existing files without inspecting them first.
