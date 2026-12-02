# Stage 7 baseline translation comparison

Repository: `tiny_geometry` (manifest `0e3778babfe4`); provider: `hf:Qwen/Qwen3-8B@b968826d9c46`; prompt `translate-module-v1`; git `13b930211d6d7d6fc4d595474a19626fc0ce7229`.
Generation: `{"do_sample": false, "enable_thinking": false, "max_new_tokens": 4096, "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}`.
Settings identical across conditions: **True**.

**Validity only.** Nothing was compiled or tested at Stage 7 (evaluator is Stage 8). 'valid output' means the response passed format/schema validation and was written.

| condition | attempted | generated | valid output rate | valid 1st try | valid after retry | mean context tok | mean prompt tok | max prompt tok | mean completion tok | gen seconds | declared unsupported | declared symbol coverage | statuses | errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| A `source_only` | 4 | 4 | 1 | 3 | 1 | 285.5 | 850.5 | 1101 | 938.2 | 385.265 | 19 | 1 | {'written': 4} | - |
| B `manifest` | 4 | 4 | 1 | 3 | 1 | 389.75 | 994.75 | 1222 | 826.6 | 346.107 | 12 | 1 | {'written': 4} | - |
| C `project_context` | 4 | 4 | 1 | 2 | 2 | 1130.25 | 1735.25 | 2178 | 821.5 | 490.215 | 14 | 1 | {'written': 4} | - |

## Per module

| module | source_only | manifest | project_context |
|---|---|---|---|
| `geometry/__init__.py` | written, 646 prompt tok | written, 815 prompt tok | written, 2178 prompt tok |
| `geometry/shapes.py` | written, 1101 prompt tok | written, 1222 prompt tok | written, 1672 prompt tok |
| `geometry/stats.py` | written, 808 prompt tok | written, 1000 prompt tok | written, 2099 prompt tok |
| `geometry/vector.py` | written, 847 prompt tok | written, 942 prompt tok | written, 992 prompt tok |

## Limitations

- One tiny project; no statistical claim is possible.
- Declared symbol coverage and unsupported features are the model's self-report, not verified.
- Condition C includes headers generated earlier in the same run (unverified `generated` facts); its later modules therefore depend on earlier outputs.
