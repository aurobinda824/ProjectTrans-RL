# Stage 7 experiments: baseline translation

Four kinds of evidence, kept separate:

| kind | where | status |
|---|---|---|
| Prompt/window measurement (dry run, tokenizer only, no generation) | `window_measurement.md`, `dry_run_tiny_geometry/` | done locally |
| Short-context translation smoke test (real Qwen3-8B, one module) | `kaggle_20261202-134140/run/smoke/` | done on Kaggle (T4) |
| Actual translation output, A/B/C on `tiny_geometry` (real Qwen3-8B) | `kaggle_20261202-134140/run/baseline/` | done on Kaggle (T4); format validity only |
| Long-context GPU feasibility, 8K/16K/32K prompts (real Qwen3-8B) | `long_context/` (to be added from the Kaggle run) | **pending**: run notebook 03 with `RUN_LONG_CONTEXT = True` |
| Compilation and behavioral evaluation of the A/B/C outputs | `../stage8_evaluation/stage7_kaggle_20261202-134140/` | done locally (Stage 8): 0/4 files compile in A, B and C; no differential case could run |

Nothing in Stage 7 compiles or executes generated C++. "Valid output" means the response passed format and
schema validation and was written to the workspace.
