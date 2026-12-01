# Claude Code Task Prompt

Use this prompt after placing the ProjectTrans-RL documentation in the
repository.

------------------------------------------------------------------------

Read `CLAUDE.md` and every document in `docs/` first.

I want you to implement ProjectTrans-RL according to those documents.
The goal is project-aware migration of complete Python repositories to
C++17 using `Qwen/Qwen3-8B`, with Kaggle T4 × 2 for model experiments
and a local machine for analyzer development and evaluation.

Do not start by implementing RL. Follow `docs/IMPLEMENTATION_PLAN.md`
exactly.

### First session scope

Implement only Stage 0 and Stage 1:

1.  Inspect the current repository and preserve existing user work.
2.  Create the Python package scaffold.
3.  Create `pyproject.toml`, `.gitignore`, and a concise root README.
4.  Implement the repository scanner.
5.  Add tests for flat projects, nested packages, ignore rules,
    symlinks, unreadable files, and empty repositories.
6.  Add a CLI command to analyze/list repository files.
7.  Ensure package tests run without PyTorch, Transformers, model
    downloads, or a GPU.

Before coding, show the proposed file tree and explain the scanner
design. Then implement it.

After coding: - Run the tests. - Report exact test command and result. -
Show example CLI output. - List known limitations. - Do not claim later
stages are implemented.

### General requirements

-   Use type hints and clear dataclasses/Pydantic models where
    appropriate.
-   Keep I/O, analysis logic, and CLI separate.
-   Make behavior deterministic.
-   Use structured diagnostics.
-   Add tests for error cases.
-   Avoid unnecessary dependencies.
-   Do not execute repository source during analysis.
-   Never execute generated native code outside a configured sandbox.
-   Do not download Qwen3 or install GPU libraries during local analyzer
    development.

Stop after Stage 1 and wait for review before proceeding to Stage 2.
