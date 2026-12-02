# Stage 8 evaluation of the Stage 7 A/B/C translations

Input: `baseline`; evaluator `stage8-evaluator-1` (git `49132d23fbb1cd46753ce83b5987dfbf8b180ccb+dirty`); sandbox `bubblewrap`; compiler `g++ (GCC) 16.2.1 20260810`; Python reference `Python 3.14.10`.

Statuses: source_only: **evaluated**, manifest: **evaluated**, project_context: **evaluated**

## Structural validity

| metric | A `source_only` | B `manifest` | C `project_context` |
|---|---|---|---|
| expected files present | 8/8 | 8/8 | 8/8 |
| headers / sources | 4 / 4 | 4 / 4 | 4 / 4 |

## Build correctness

| metric | A `source_only` | B `manifest` | C `project_context` |
|---|---|---|---|
| build status | compile_failed | compile_failed | compile_failed |
| sources compiled | 0/4 | 0/4 | 0/4 |
| link success | - | - | - |
| errors | 97 | 88 | 101 |
| warnings | 1 | 0 | 4 |
| diagnostic categories | compile_error: 86, missing_std_include: 11, warning: 1 | compile_error: 74, missing_std_include: 14 | compile_error: 76, missing_std_include: 25, warning: 4 |
| self-contained headers | 0/4 | 0/4 | 0/4 |

## Runtime correctness (differential, Python reference)

| metric | A `source_only` | B `manifest` | C `project_context` |
|---|---|---|---|
| cases (total) | 22 | 22 | 22 |
| comparable | 0 | 0 | 0 |
| passed | 0 | 0 | 0 |
| pass rate | - | - | - |
| failed (value/exception) | 0 | 0 | 0 |
| harness build errors (interface) | 0 | 0 | 0 |
| crashes / timeouts | 0 / 0 | 0 / 0 | 0 / 0 |
| not run (no compiled objects) | 17 | 17 | 17 |
| unsupported (excluded) | 5 | 5 | 5 |
| original test suite | no_tests_found | no_tests_found | no_tests_found |

## Translation completeness

| metric | A `source_only` | B `manifest` | C `project_context` |
|---|---|---|---|
| expected symbols | 32 | 32 | 32 |
| defined in objects (nm) | 0 | 0 | 0 |
| declared in headers only | 32 | 32 | 32 |
| missing | 0 | 0 | 0 |
| declared unsupported constructs (model self-report) | 19 | 12 | 14 |

## Notes

- The four groups are reported separately; there is no combined score.
- A file that does not compile contributes no objects, so its symbols can only be `declared` and its differential cases are `not_run` (never counted as passed).
- One tiny self-authored project and one generation per condition: no statistical claim is possible.
