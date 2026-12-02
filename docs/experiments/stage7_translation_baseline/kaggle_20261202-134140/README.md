# Kaggle run 2026-12-02 13:41 UTC: Stage 7 smoke test + A/B/C baseline (original, unmodified)

This directory is the original output of `notebooks/03_translation_baseline.ipynb`, run on Kaggle by the
project owner. `run/` is the unmodified content of the downloaded archive `stage7-20261202-134140.zip`
(SHA-256 `b3adb962ed3aa28fdf589cd0103846117886958657bcf420fb88acb1274b3eb2`); `SHA256SUMS` lists every file.
**Do not edit anything under `run/`.** Later evaluations read it and write elsewhere.

| item | value |
|---|---|
| code | git `13b930211d6d7d6fc4d595474a19626fc0ce7229` (branch `stage-7-baseline-translation`) |
| model | `Qwen/Qwen3-8B`, requested revision `b968826d9c46dd6066d109eabc6255188de91218` (see provenance) |
| quantization | BitsAndBytes 4-bit NF4, FP16 compute, no double quantization, SDPA attention |
| hardware | Tesla T4 (capability 7.5, 15.6 GB total), GPU 0 only; GPU 1 untouched |
| software | Python 3.13.16, torch 2.11.0+cu130 (CUDA 13.0), transformers 5.20.2, accelerate 1.15.0, bitsandbytes 0.50.2, huggingface_hub 1.33.0; TRL not installed |
| decoding | greedy (`do_sample=false`), `max_new_tokens=4096`, seed 0, thinking disabled, prompt `translate-module-v1` |
| context | 16K budget (default), project `examples/tiny_geometry` (4 modules) |

## What this run measured

1. **Short-context translation smoke test** (`run/smoke/`): `geometry/vector.py`, condition C. Valid on the
   first attempt; prompt 992 tokens, 622 generated tokens, 52.3 s, peak allocated 6.49 GiB.
2. **Actual translation output** (`run/baseline/`): A/B/C on all 4 modules. Every module passed output
   format validation in every condition (4/4); prompts were at most 2178 tokens.

| condition | valid | 1st try | after retry | mean prompt tok | gen s | peak alloc GiB |
|---|---:|---:|---:|---:|---:|---:|
| A `source_only` | 4/4 | 3 | 1 | 850.5 | 385.3 | 6.26–6.61 |
| B `manifest` | 4/4 | 3 | 1 | 994.75 | 346.1 | 6.36–6.71 |
| C `project_context` | 4/4 | 2 | 2 | 1735.25 | 490.2 | 6.49–7.79 |

All four retries had the same cause: the model stopped (end-of-sequence) without the final `=== END ===`
line (`missing_marker`). `summary.json` of this run predates `attempt_error_codes`, so these appear only in
`results.jsonl` (`attempts[].parse_error`).

Model load: 124 s, 6.42 GB allocated. Throughput roughly 11–12 generated tokens/s.

## What this run did NOT measure

- **Long-context feasibility:** prompts were at most about 2.2K tokens. 16K/32K inference on a T4 is measured
  separately (`../long_context/`, once run).
- **Compilation and behavior:** nothing was compiled or executed. "Valid" means format/schema validity only.
  Stage 8 evaluates these outputs without modifying them.

## Provenance notes (found during Stage 7 finalization)

- **Tokenizer:** all token counts in this run used the exact pinned Qwen3 tokenizer
  (`hf:Qwen/Qwen3-8B@b968826d9c46`, resolved revision = pinned revision, chat template SHA-256
  `a55ee1b1…`). That covers context budgeting (every `results.jsonl` record has `context.exact = true` and
  `token_counter = hf:Qwen/Qwen3-8B@b968826d9c46`), assembled-prompt counting and chat-template counting. The
  recorded `config.context.tokenizer = "approximate"` is **wrong metadata**: the notebook passed
  `counter=provider.counter`, overriding the config. The numbers are valid; the config field is not. Fixed
  afterwards (`configs/kaggle_t4.toml`; the runner now refuses a counter that contradicts the config and
  records `metadata.tokenizers`).
- **Model revision:** `resolved_revision = null`. The provider read `model.config._commit_hash`, which
  Transformers 5.20 does not set. The weights were requested by full commit hash, so the Hub served that
  commit, but the loaded snapshot was **not independently recorded or verified** for this run. Later runs load
  from a resolved cache snapshot and record its commit, file blob ids and (optionally) re-hashed weight
  SHA-256s.
