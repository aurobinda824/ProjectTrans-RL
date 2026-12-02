# Kaggle notebooks

Thin orchestration notebooks belong here (see `docs/KAGGLE_WORKFLOW.md`).
They must install/import `projecttrans_rl`, configure paths, and call package
functions. Core logic must not be duplicated in notebooks.

| notebook | stage | purpose |
|---|---|---|
| `03_translation_baseline.ipynb` | 7 | Runtime report, Qwen3-8B 4-bit load on GPU 0, one-module smoke test, then A/B/C baseline on `examples/tiny_geometry`; zips the outputs |

Runtime checks (versions, GPUs, free memory) and the inference smoke test are
part of `03_translation_baseline.ipynb` (`projecttrans_rl.translator.hf_qwen.runtime_report`)
rather than separate `00`/`01` notebooks. QLoRA notebooks start at Stage 11.
