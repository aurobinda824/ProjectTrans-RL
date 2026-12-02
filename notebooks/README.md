# Kaggle notebooks

Thin orchestration notebooks belong here (see `docs/KAGGLE_WORKFLOW.md`).
They must install/import `projecttrans_rl`, configure paths, and call package
functions. Core logic must not be duplicated in notebooks.

| notebook | stage | purpose |
|---|---|---|
| `03_translation_baseline.ipynb` | 7 | Runtime report, Qwen3-8B 4-bit load on GPU 0 from a verified snapshot, then (by switch) one-module smoke test, A/B/C baseline on `examples/tiny_geometry`, and the 8K/16K/32K long-context feasibility probe; zips the outputs |

`03_translation_baseline.ipynb` clones `aurobinda824/ProjectTrans-RL` at `PROJECTTRANS_REF`
(default `stage-7-baseline-translation`) and runs on Kaggle or Colab. For the private repository, store a
read-only fine-grained GitHub token as the secret `GITHUB_TOKEN`; it is passed to `git clone` through the
environment and is not written to `.git/config`.

Runtime checks (versions, GPUs, free memory) and the inference smoke test are
part of `03_translation_baseline.ipynb` (`projecttrans_rl.translator.hf_qwen.runtime_report`)
rather than separate `00`/`01` notebooks. QLoRA notebooks start at Stage 11.
