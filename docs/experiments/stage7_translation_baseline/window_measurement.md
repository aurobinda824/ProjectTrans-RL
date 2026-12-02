# Stage 7 prompt/window measurement (dry run, exact Qwen3 chat template)

Tokenizer: `hf:Qwen/Qwen3-8B@b968826d9c46` (exact); prompt `translate-module-v1`;
thinking disabled; condition C (`project_context`); measured on 2026-12-02 from
the Stage 7 working tree (base commit `a7790b8`, uncommitted changes).
**No generation was performed.** Model window: 40960 tokens
(`max_position_embeddings` in `config.json` at the pinned revision).

| budget | module | context tok | chat prompt tok | fixed overhead | prompt + 4096 | headroom in 40960 |
|---:|---|---:|---:|---:|---:|---:|
| 16000 | `projecttrans_rl/analyzer/resolver.py` | 15997 | 17009 | 1012 | 21105 | 19855 |
| 16000 | `projecttrans_rl/cli/main.py` | 15959 | 17194 | 1235 | 21290 | 19670 |
| 16000 | `projecttrans_rl/context/builder.py` | 15971 | 16923 | 952 | 21019 | 19941 |
| 32000 | `projecttrans_rl/analyzer/resolver.py` | 31584 | 32596 | 1012 | 36692 | 4268 |
| 32000 | `projecttrans_rl/cli/main.py` | 31798 | 33033 | 1235 | 37129 | 3831 |
| 32000 | `projecttrans_rl/context/builder.py` | 31948 | 32900 | 952 | 36996 | 3964 |

Sample project (`examples/tiny_geometry`, 16K budget, all conditions):
`dry_run_tiny_geometry/report.md`. Mean chat-prompt tokens there were 850.5 (A),
994.75 (B) and 1512 (C).

## Findings

- The fixed prompt overhead (system prompt, chat template and target layout)
  measured 952–1235 tokens.
- At the 32K experimental maximum, the largest prompt was 33033 tokens. With
  `max_new_tokens = 4096` the sequence is 37129 tokens, which leaves about
  3.8K of the 40960 window. So at 32K, `max_new_tokens` can rise to about 7.9K
  at most. At 16K it can rise to about 23.7K.
- For large modules, output length binds before input length. The Python
  sources above are 6–12K tokens, and their C++ translations probably won't
  fit in 4096 new tokens (they would end as `truncated_output`). This is a
  prediction for the Kaggle run to check, not a result.
- Dry-run prompts for condition C contain no generated dependency headers,
  because nothing was generated. Real C prompts are therefore larger. The runner
  checks the exact prompt length again before every generation.
- GPU memory at 16K/32K on a T4 has **not** been measured. It is the job of the
  Kaggle notebook (`notebooks/03_translation_baseline.ipynb`).

## Commands

```bash
projecttrans manifest . -o /tmp/self_manifest --exclude examples --exclude tests
projecttrans translate /tmp/self_manifest --repo . --out /tmp/dry_self_16000 --condition C --max-tokens 16000 \
    --module projecttrans_rl/analyzer/resolver.py --module projecttrans_rl/cli/main.py \
    --module projecttrans_rl/context/builder.py
# the same with --max-tokens 32000 --out /tmp/dry_self_32000
projecttrans manifest examples/tiny_geometry -o /tmp/tg_manifest
projecttrans translate /tmp/tg_manifest --repo examples/tiny_geometry --out /tmp/dry   # -> dry_run_tiny_geometry/
```
