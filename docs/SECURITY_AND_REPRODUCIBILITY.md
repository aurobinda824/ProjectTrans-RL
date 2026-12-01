# Security, Sandbox, and Reproducibility

## 1. Treat generated code as hostile

Generated C++ is native code. It can read/write files, spawn processes,
consume resources, access the network, or exploit the host environment.

Never execute generated binaries directly on the developer machine or
Kaggle host without isolation.

## 2. Sandbox interface

Design the evaluator around a `SandboxRunner` interface. The evaluator
should not care whether the backend is Docker, rootless Podman, or
another verified isolation system.

Required controls: - Non-root user. - Network disabled by default. -
Read-only source mount where possible. - Separate writable build/output
directory. - CPU quota. - Memory limit. - Process-count limit. -
Wall-clock timeout. - File-size/output limit. - No host credentials or
home directory mounted. - No Docker socket mounted inside the sandbox. -
No automatic dependency installation. - Cleanup after each run.

If sandbox prerequisites are missing, refuse to execute generated code
and return `sandbox_unavailable`.

A plain subprocess timeout is not a security sandbox.

## 3. Path safety

-   Resolve repository root and every candidate path.
-   Reject absolute output paths from model output.
-   Reject `..` traversal.
-   Prevent symlink escape.
-   Restrict writes to the designated translation workspace.
-   Avoid following symlinks outside source root during scanning.

## 4. Resource limits

Set configurable limits for: - Maximum repository file count. - Maximum
file size. - Maximum AST nesting/processing time. - Maximum context
tokens. - Maximum generated output bytes. - Compile timeout. - Test
timeout. - Maximum stdout/stderr bytes. - Maximum number of model/tool
actions per episode.

## 5. Secrets and privacy

-   Do not send private repositories to external APIs by default.
-   Do not log environment variables, tokens, or credentials.
-   Exclude `.env`, keys, certificates, and common secret files from
    model context.
-   Provide a user-configurable redaction mechanism.
-   Never store Hugging Face/Kaggle tokens in source code or notebooks.

## 6. Reproducibility manifest

Each experiment should record: - Experiment ID and timestamp. - Git
commit. - Python version. - OS/runtime details. - PyTorch/CUDA
versions. - GPU names and memory. -
Transformers/Accelerate/BitsAndBytes/PEFT/TRL/Datasets versions. - Model
and tokenizer revision. - Adapter hash and config. - Dataset
version/hash and split. - Prompt version. - Analyzer schema version. -
Evaluator and sandbox version. - Compiler version and flags. -
Generation settings. - Training arguments and seed. - Reward
config/version. - Checkpoint paths and global step.

## 7. Artifact integrity

Use checksums for exported adapters, manifests, datasets, and translated
outputs. Keep model weights outside Git. Verify exported Kaggle
artifacts before local evaluation.
