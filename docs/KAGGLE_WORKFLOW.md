# Kaggle Workflow: Qwen3-8B on 2 × Tesla T4

## 1. Observed user runtime

The user's reported Kaggle runtime:

-   GPU 0: Tesla T4, 14.56 GiB reported usable memory.
-   GPU 1: Tesla T4, 14.56 GiB reported usable memory.
-   PyTorch: `2.11.0+cu130`.
-   CUDA runtime: `13.0`.
-   Transformers: `5.24.1`.
-   Accelerate: `1.16.0`.
-   BitsAndBytes: `0.50.2`.
-   PEFT: `0.21.2`.
-   TRL: `1.19.0`.
-   Datasets: `4.8.5`.
-   GCC: `13.3.0`.

These are observations from one session, not guaranteed future versions.
The notebook must inspect the actual runtime.

## 2. Critical memory rules

-   Two T4 GPUs do not create one automatically pooled 29 GiB memory
    space.
-   Do not use `device_map="auto"` or DDP without understanding
    placement and memory behavior.
-   T4 supports FP16; use FP16 compute for BitsAndBytes quantization.
-   Do not assume BF16 is available.
-   Start with model inference on GPU 0.
-   Keep sequence length and generation tokens small for smoke tests.
-   Measure memory before and after loading, generation, and training.
-   Clear references and cache between experiments when appropriate.
-   Avoid keeping multiple full model copies in memory.

## 3. Notebook design

Create notebooks as thin orchestration layers:

1.  `00_runtime_check.ipynb`
2.  `01_qwen3_inference.ipynb`
3.  `02_project_analysis_demo.ipynb`
4.  `03_translation_baseline.ipynb`
5.  `04_evaluator_demo.ipynb`
6.  `05_dataset_preparation.ipynb`
7.  `06_qlora_sft.ipynb`
8.  `07_grpo_smoke_test.ipynb`
9.  `08_evaluation.ipynb`

Core logic belongs in the installable `projecttrans_rl` package and
training scripts.

## 4. Runtime setup behavior

At notebook start:

-   Print Python, PyTorch, CUDA, Transformers, Accelerate, BitsAndBytes,
    PEFT, TRL, and Datasets versions.
-   Print GPU names, compute capability, total/free memory.
-   Check compiler availability.
-   Check internet/model access.
-   Set deterministic seeds where possible.
-   Create working, cache, checkpoint, and output directories.
-   Do not blindly upgrade PyTorch or CUDA.
-   Install only missing or deliberately pinned project dependencies.

Use a configurable Kaggle working directory, normally
`/kaggle/working/ProjectTrans-RL`. Do not assume this directory survives
a new session.

## 5. Model configuration

Initial model ID: `Qwen/Qwen3-8B`.

Before loading: - Verify the model repository is accessible. - Record
model revision and tokenizer revision. - Inspect chat template and
tokenizer special tokens. - Use BitsAndBytes 4-bit NF4 with FP16 compute
for T4. - Use `trust_remote_code=False` unless a verified, documented
requirement says otherwise. - Make thinking mode configurable and record
it. - Test a short generation before any training.

Do not silently change to a different Qwen model. If model access or
memory fails, report the exact error and propose a measured alternative.

## 6. Training stages

### Stage A: Inference smoke test

Load quantized Qwen3-8B on GPU 0 and generate a short C++ response.
Record peak GPU memory and latency.

### Stage B: QLoRA smoke test

-   Load the quantized base model.
-   Prepare it for k-bit training using the compatible PEFT helper.
-   Attach LoRA adapters.
-   Use a tiny batch and short sequence length.
-   Run one training step.
-   Save and reload the adapter.
-   Confirm that the model output changes or training loss is finite.

Do not run a long job before this succeeds.

### Stage C: Supervised adaptation

Use repository-aware examples, not only isolated function pairs. Each
training example should include project context, the source module,
relevant interfaces, and the expected target module/action.

Avoid putting hidden evaluation tests in prompts or labels.

### Stage D: GRPO feasibility test

GRPO has additional generation and policy-training memory costs. Start
with: - Very small prompt length. - Very small completion length. -
Small generation group (subject to TRL's constraints). - Minimal number
of prompts. - LoRA policy. - Explicitly measured peak memory.

Inspect the installed TRL 1.19.0 GRPO API and examples at runtime. Do
not copy outdated constructor arguments from old tutorials.

If a full Qwen3-8B online GRPO run cannot fit or is too slow on T4 × 2,
document this honestly. Preserve SFT and evaluator experiments. Consider
a smaller rollout model only as a separately labeled feasibility
experiment, not as a silent replacement for the main model.

## 7. Two-GPU strategy

Initial strategy: one GPU for model inference/training, second GPU idle
or used only for independent evaluation if memory and process
coordination are safe.

Later strategies to benchmark: - DDP with one quantized model replica
per GPU. - Model sharding, if supported by the exact
quantization/training stack. - Separate rollout and training processes
only if memory permits.

Never assume a strategy works because two devices are visible. Add a
smoke test and report per-GPU memory.

## 8. Persistence and resume

Save to Kaggle output or a versioned Kaggle Dataset: - LoRA adapter
weights. - Adapter configuration. - Tokenizer/config metadata as
needed. - Training arguments. - Optimizer and scheduler state for
resumable training. - RNG state. - Global step and epoch. - Model and
dataset revisions. - Prompt/reward version. - Experiment config and
metrics. - Git commit hash.

Do not save the base model weights unless necessary. Avoid relying on
`/kaggle/working` surviving a session reset. Provide an explicit export
cell and verify the exported files.

## 9. Required notebook outputs

Every notebook should finish with: - A concise summary. - Runtime and
package versions. - GPU memory peak. - Model/dataset/config
identifiers. - Artifacts written and their paths. - Whether acceptance
criteria passed. - Any limitations or failures.
