# Stage 8 evaluation results

Records are never overwritten; each evaluator version writes a new directory.

## `stage7_kaggle_20261202-134140/`: first compilation/behaviour evaluation of the Stage 7 A/B/C outputs

- **Input:** the unmodified Kaggle outputs in
  `../stage7_translation_baseline/kaggle_20261202-134140/run/baseline/<condition>/workspace`. A test verifies
  they are byte-identical after evaluation.
- **Reference:** `examples/tiny_geometry` (original Python).
- **Cases:** `evaluation/tiny_geometry/cases.json`, 22 cases, 5 of them marked unsupported.
- **Environment:**
  - evaluator `stage8-evaluator-1` at git `49132d2+dirty` (the uncommitted Stage 8 working tree on branch
    `stage-8-evaluator`);
  - bubblewrap 0.13.1 sandbox, verified;
  - GCC 16.2.1 (host toolchain via the read-only `/usr`; GCC 13 not available locally);
  - Python 3.14.10 for the reference.
- **Saved here:** text reports and per-step compiler logs only. Staged input copies, object files, archives
  and harness binaries are not stored.

Command:

```bash
projecttrans evaluate-run docs/experiments/stage7_translation_baseline/kaggle_20261202-134140/run/baseline \
    examples/tiny_geometry --out <new dir> --cases evaluation/tiny_geometry/cases.json \
    --label "stage7 kaggle 20261202-134140"
```

### Result

| | A `source_only` | B `manifest` | C `project_context` |
|---|---|---|---|
| expected files present | 8/8 | 8/8 | 8/8 |
| sources compiled | 0/4 | 0/4 | 0/4 |
| compiler errors / warnings | 97 / 1 | 88 / 0 | 101 / 4 |
| of which missing standard includes | 11 | 14 | 25 |
| self-contained headers | 0/4 | 0/4 | 0/4 |
| link | not run | not run | not run |
| differential cases passed / comparable | 0 / 0 | 0 / 0 | 0 / 0 |
| cases not run (no compiled objects) | 17 | 17 | 17 |
| expected symbols declared (header text) / defined (objects) | 32 / 0 | 32 / 0 | 32 / 0 |

**No condition produced a single compiling file**, so behaviour could not be compared and the conditions cannot
be ranked on runtime correctness. Error counts are not a quality ranking either: one root cause (for example a
missing `#include <string>` in `vector.hpp`) repeats in every file that includes the header.

Recurring root causes, from the compiler logs:
- missing standard includes (`<string>`, `<vector>`, `<stdexcept>`) in every condition;
- `Vec2` used without the `geometry::vector::` qualifier from other modules' namespaces;
- the same `Vec&` typo for `Vec2&` in `vector.cpp` in all three conditions;
- definitions that don't match declarations (`describe()`, static `name`);
- `__init__` headers that redefine or incompletely declare re-exported classes.

These are first-pass, single-generation results on one tiny self-authored project. They are not a benchmark.

### Evaluator check

The hand-written reference translation (`tests/fixtures/stage8/tiny_geometry_cpp_reference/`) gives: build OK,
0 warnings, 4/4 self-contained headers, 17/17 supported differential cases passed, 0 missing symbols. So the
zero results above come from the generated code, not from the evaluator.

## `stage7_kaggle_20261202-134140_evaluator-8.1/`: same inputs, hardened evaluator (Stage 8.1)

- **Evaluator:** `stage8.1-evaluator-2` (report schema 2) at git `c61a156` (clean; run from a `git worktree`
  checkout of that commit on `stage-8-evaluator`).
- **Sandbox:** bubblewrap with the seccomp policy `pt-seccomp-1` (BPF SHA-256 recorded per report), GCC 16.2.1,
  Python 3.14.10 reference.
- Each report now records the translation provenance from the Stage 7 `metadata.json` (Qwen/Qwen3-8B,
  requested revision `b968826d…`, resolved revision `null` as recorded at the time, tokenizer
  `hf:Qwen/Qwen3-8B@b968826d9c46`, condition, prompt `translate-module-v1`, greedy generation) and integrity
  hashes.

| | A | B | C |
|---|---|---|---|
| sources compiled | 0/4 | 0/4 | 0/4 |
| link | not run | not run | not run |
| case processes run | 0 | 0 | 0 |
| differential passed / comparable | 0 / 0 | 0 / 0 | 0 / 0 |
| completeness: implemented / uncertain / missing (of 32) | 0 / 32 / 0 | 0 / 32 / 0 | 0 / 32 / 0 |

Compilation results match the 8.0 record exactly. The completeness change is a measurement correction: 8.0
counted header *text* as "declared" (32/32); 8.1 requires compiler evidence, and since no header compiles, no
symbol can be confirmed.
