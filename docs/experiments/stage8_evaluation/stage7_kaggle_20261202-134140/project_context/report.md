# Evaluation: workspace vs tiny_geometry (stage7 kaggle 20261202-134140 C project_context)

Status: **evaluated**. Evaluator `stage8-evaluator-1`; sandbox `bubblewrap`; compiler `g++ (GCC) 16.2.1 20260810`.

## Structural

| metric | value |
|---|---|
| expected_files | 8 |
| expected_files_present | 8 |
| missing_files | 0 |
| headers | 4 |
| sources | 4 |
| interfaces_present_rate | 1.0 |

## Build

| metric | value |
|---|---|
| status | compile_failed |
| compile_success | False |
| sources_compiled | 0 |
| link_success | - |
| errors | 101 |
| warnings | 4 |
| diagnostic_categories | compile_error: 76, missing_std_include: 25, warning: 4 |
| headers_self_contained | 0 |

## Runtime

| metric | value |
|---|---|
| original_test_suite | status: no_tests_found, tests: 0, execution: not_run |
| program | - |
| differential_cases | 22 |
| comparable | 0 |
| passed | 0 |
| pass_rate | - |
| failure_rate | - |
| failed | 0 |
| harness_build_errors | 0 |
| crashes | 0 |
| timeouts | 0 |
| output_limit | 0 |
| unsupported | 5 |
| reference_errors | 0 |
| not_run | 17 |
| exception_mismatches | 0 |
| output_mismatches | 0 |

## Completeness

| metric | value |
|---|---|
| expected_symbols | 32 |
| defined | 0 |
| declared | 32 |
| missing | 0 |
| implemented_symbols | 32 |
| implemented_rate | 1.0 |
| defined_rate | 0.0 |
| not_expected_special_methods | 1 |
| untranslated_modules | 0 |
| declared_unsupported_constructs | 14 |

## Translation units

| source | status | errors | warnings | first error |
|---|---|---:|---:|---|
| `src/geometry/__init__.cpp` | error | 23 | 1 | include/geometry/__init__.hpp:5: ‘shapes’ has not been declared |
| `src/geometry/shapes.cpp` | error | 37 | 1 | include/geometry/shapes.hpp:11: ‘string’ in namespace ‘std’ does not name a type |
| `src/geometry/stats.cpp` | error | 33 | 1 | include/geometry/stats.hpp:6: ‘vector’ in namespace ‘std’ does not name a template type |
| `src/geometry/vector.cpp` | error | 8 | 1 | include/geometry/vector.hpp:19: ‘string’ in namespace ‘std’ does not name a type |

Header self-containment: `include/geometry/__init__.hpp` error, `include/geometry/shapes.hpp` error, `include/geometry/stats.hpp` error, `include/geometry/vector.hpp` error

## Differential cases

| case | status | reason |
|---|---|---|
| `vector.add` | not_run | no compiled project objects (libproject.a missing) |
| `vector.sub` | not_run | no compiled project objects (libproject.a missing) |
| `vector.scale` | not_run | no compiled project objects (libproject.a missing) |
| `vector.dot` | not_run | no compiled project objects (libproject.a missing) |
| `vector.cross` | not_run | no compiled project objects (libproject.a missing) |
| `vector.norm` | not_run | no compiled project objects (libproject.a missing) |
| `vector.norm_irrational` | not_run | no compiled project objects (libproject.a missing) |
| `vector.origin` | not_run | no compiled project objects (libproject.a missing) |
| `vector.repr` | unsupported | __repr__ has no agreed C++ counterpart (name and format are a translation choice) |
| `shapes.rectangle_area` | not_run | no compiled project objects (libproject.a missing) |
| `shapes.rectangle_perimeter` | not_run | no compiled project objects (libproject.a missing) |
| `shapes.rectangle_describe` | not_run | no compiled project objects (libproject.a missing) |
| `shapes.rectangle_offset_centroid` | not_run | no compiled project objects (libproject.a missing) |
| `shapes.rectangle_invalid` | not_run | no compiled project objects (libproject.a missing) |
| `shapes.triangle_area` | not_run | no compiled project objects (libproject.a missing) |
| `shapes.triangle_perimeter` | not_run | no compiled project objects (libproject.a missing) |
| `shapes.triangle_centroid` | not_run | no compiled project objects (libproject.a missing) |
| `shapes.polygon_too_few_vertices` | not_run | no compiled project objects (libproject.a missing) |
| `shapes.polygon_vertex_count` | unsupported | Python @property 'vertices' is an attribute; C++ may expose a method or a field - no reliable mapping |
| `stats.total_area` | unsupported | needs a container of polymorphic Shape objects; the C++ ownership convention (raw pointers, shared_ptr, references) is a translation choice |
| `stats.largest_empty` | unsupported | empty polymorphic container: element type and ownership convention unknown |
| `stats.offsets` | unsupported | generator function: the C++ return type (container, range, callback) is a translation choice |

## Notes

- Metric groups are separate; no combined score. Compiling says nothing about behaviour.
- Differential expected values come from running the original Python code, never from hand-written expectations. Unsupported cases are excluded from rates, never counted as passed.
- Original test suite: no_tests_found (not_run: no tests found in the repository (missing tests are not counted as passing)).
