# Stage 7 baseline translation comparison

Repository: `tiny_geometry` (manifest `ce8a1d7d22d0`); provider: `prompt-count:hf:Qwen/Qwen3-8B@b968826d9c46`; prompt `translate-module-v1`; git `a7790b80b0db4be7af7ef987ca1d0830fe65d5af+dirty`.
Generation: `{"do_sample": false, "enable_thinking": false, "max_new_tokens": 4096, "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}`.
Settings identical across conditions: **True**.

**Dry run:** prompts were built and counted; nothing was generated. Condition C prompts therefore contain no previously generated dependency headers and understate real C prompt sizes.

**Validity only.** Nothing was compiled or tested at Stage 7 (evaluator is Stage 8). 'valid output' means the response passed format/schema validation and was written.

| condition | attempted | generated | valid output rate | valid 1st try | valid after retry | mean context tok | mean prompt tok | max prompt tok | mean completion tok | gen seconds | declared unsupported | declared symbol coverage | statuses | errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| A `source_only` | 4 | 0 | - | 0 | 0 | 285.5 | 850.5 | 1101 | - | 0 | 0 | - | {'dry_run': 4} | - |
| B `manifest` | 4 | 0 | - | 0 | 0 | 389.75 | 994.75 | 1222 | - | 0 | 0 | - | {'dry_run': 4} | - |
| C `project_context` | 4 | 0 | - | 0 | 0 | 907 | 1512 | 1780 | - | 0 | 0 | - | {'dry_run': 4} | - |

## Per module

| module | source_only | manifest | project_context |
|---|---|---|---|
| `geometry/__init__.py` | dry_run, 646 prompt tok | dry_run, 815 prompt tok | dry_run, 1740 prompt tok |
| `geometry/shapes.py` | dry_run, 1101 prompt tok | dry_run, 1222 prompt tok | dry_run, 1536 prompt tok |
| `geometry/stats.py` | dry_run, 808 prompt tok | dry_run, 1000 prompt tok | dry_run, 1780 prompt tok |
| `geometry/vector.py` | dry_run, 847 prompt tok | dry_run, 942 prompt tok | dry_run, 992 prompt tok |

## Limitations

- One tiny project; no statistical claim is possible.
- Declared symbol coverage and unsupported features are the model's self-report, not verified.
- Condition C includes headers generated earlier in the same run (unverified `generated` facts); its later modules therefore depend on earlier outputs.
