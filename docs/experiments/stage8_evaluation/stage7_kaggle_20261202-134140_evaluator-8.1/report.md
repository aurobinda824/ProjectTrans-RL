# Stage 8 evaluation of the Stage 7 A/B/C translations

Input: `baseline`; evaluator `stage8.1-evaluator-2` (git `c61a156e67620fdfd92755337d77756f13644675`); sandbox `bubblewrap`; compiler `g++ (GCC) 16.2.1 20260810`; Python reference `Python 3.14.10`.

Statuses: source_only: **evaluated**, manifest: **evaluated**, project_context: **evaluated**

## Structural validity

| metric | A `source_only` | B `manifest` | C `project_context` |
|---|---|---|---|
| expected files present | 8/8 | 8/8 | 8/8 |
| headers / sources | 4 / 4 | 4 / 4 | 4 / 4 |

## Compilation

| metric | A `source_only` | B `manifest` | C `project_context` |
|---|---|---|---|
| status | failed | failed | failed |
| sources compiled | 0/4 | 0/4 | 0/4 |
| errors | 97 | 88 | 101 |
| warnings | 1 | 0 | 4 |
| diagnostic categories | compile_error: 86, missing_std_include: 11, warning: 1 | compile_error: 74, missing_std_include: 14 | compile_error: 76, missing_std_include: 25, warning: 4 |
| self-contained headers | 0/4 | 0/4 | 0/4 |

## Linking

| metric | A `source_only` | B `manifest` | C `project_context` |
|---|---|---|---|
| status | not_run | not_run | not_run |
| undefined references | 0 | 0 | 0 |

## Runtime (sandboxed case processes)

| metric | A `source_only` | B `manifest` | C `project_context` |
|---|---|---|---|
| case processes run | 0 | 0 | 0 |
| crashes / timeouts | 0 / 0 | 0 / 0 | 0 / 0 |
| protocol errors | 0 | 0 | 0 |
| driver build errors (interface) | 0 | 0 | 0 |
| original test suite | no_tests_found | no_tests_found | no_tests_found |

## Behavioural equivalence (differential, Python reference)

| metric | A `source_only` | B `manifest` | C `project_context` |
|---|---|---|---|
| cases (total) | 22 | 22 | 22 |
| comparable | 0 | 0 | 0 |
| passed | 0 | 0 | 0 |
| pass rate | - | - | - |
| not run (no compiled objects) | 17 | 17 | 17 |
| unsupported (excluded) | 5 | 5 | 5 |

## Translation completeness (compiler evidence)

| metric | A `source_only` | B `manifest` | C `project_context` |
|---|---|---|---|
| expected symbols | 32 | 32 | 32 |
| implemented (linked/compiled) | 0 | 0 | 0 |
| linked / compiled | 0 / 0 | 0 / 0 | 0 / 0 |
| declared / unresolved | 0 / 0 | 0 / 0 | 0 / 0 |
| uncertain / missing | 32 / 0 | 32 / 0 | 32 / 0 |
| declared unsupported constructs (model self-report) | 19 | 12 | 14 |

## Notes

- The six metric groups are reported separately; there is no combined score.
- A file that does not compile contributes no objects: its symbols are at most `declared`/`uncertain` and its differential cases are `not_run` (never counted as passed).
- One tiny self-authored project and one generation per condition: no statistical claim is possible.
