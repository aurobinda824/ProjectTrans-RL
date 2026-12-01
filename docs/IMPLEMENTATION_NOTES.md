# Implementation Notes

Running record of what is implemented, how, and what is known to be missing.
Stages refer to `docs/IMPLEMENTATION_PLAN.md`.

## Stage 0 — Scaffold (implemented)

- Installable package `projecttrans_rl` (`pyproject.toml`, setuptools,
  Python ≥ 3.11 because `tomllib` is used). **Zero third-party runtime
  dependencies**; `pytest` is the only dev dependency.
- Architecture packages from `CLAUDE.md` §3 exist. `context`, `translator`,
  `environment`, `evaluator`, `rewards`, `data`, `training`, `experiments`
  are placeholders whose docstrings name the stage that will fill them.
- `projecttrans_rl.diagnostics.Diagnostic` — shared structured diagnostic
  (`path`, `code`, `severity`, `message`).
- Configuration schema: `projecttrans_rl.config` — frozen dataclasses
  `ProjectConfig{scanner, model, generation}` with validation, a strict
  TOML loader (unknown keys rejected, type-checked) and a SHA-256
  `fingerprint()` for experiment manifests. `configs/default.toml` mirrors
  the defaults (a test enforces this). `ModelConfig` / `GenerationConfig`
  only *record* the fixed choices (Qwen/Qwen3-8B, NF4, FP16 compute,
  thinking off, deterministic decoding); nothing loads a model.
- `requirements-kaggle.txt` documents installing with `--no-deps` so the
  preinstalled Kaggle PyTorch/CUDA stack is never touched.
- CLI `projecttrans` (also `python -m projecttrans_rl`): `scan`,
  `show-config`, `version`.

## Stage 1 — Repository scanner (implemented)

Public API (`projecttrans_rl.analyzer`):

```python
scan_repository(root, config: ScannerConfig | None = None) -> ScanResult
```

`ScanResult` (schema version `"1"`, `kind = "projecttrans_rl.repository_scan"`):
`files` (`FileRecord`), `packages` (`PackageRecord`), `source_roots`,
`skipped` (`SkippedEntry` with a `SkipReason`), `diagnostics`, `truncated`,
`config_fingerprint`, `root_name`. `to_json()` is byte-for-byte
deterministic and independent of the checkout location (the absolute root
path is not serialized).

Behaviour:

| Concern | Behaviour |
|---|---|
| Traversal | Sorted, iterative; never imports or executes repository code. |
| IDs | `file:<posix relpath>`, `pkg:<posix relpath>`; content tracked separately by `sha256`. |
| Default exclusions | VCS dirs, `__pycache__`, `.venv`/`venv`, tool caches, `node_modules`, `site-packages`, `dist-packages`, `build`, `dist`, `*.egg-info/`, `*.pyc`. Any directory containing `pyvenv.cfg` or `conda-meta` is treated as an environment regardless of name. |
| Ignore patterns | gitignore-like subset: base-name match without `/`, full-path match with `/`, trailing `/` = directory only; case-sensitive `fnmatchcase`. |
| Secrets | `.env*`, `*.pem`, `*.key`, SSH keys, `kaggle.json`, … are listed as `secret_candidate` and never read or hashed. |
| Symlinks | Never followed. Classified `symlink_escape` (warning), `symlink_internal` (target is scanned on its own) or `broken_symlink`. Files are opened with `O_NOFOLLOW`. External targets are not written to output. Root symlink is resolved once. |
| Encodings | Python files: PEP 263 / BOM detection via `tokenize.detect_encoding`; failures → `decodable=false` + `decode_error` diagnostic; the file is still listed and hashed. |
| Unreadable | `unreadable_file` / `unreadable_directory` diagnostics; the scan continues. |
| Limits | `max_files`, `max_file_size_bytes`, `max_depth`, `max_scan_seconds` → diagnostics and `truncated=true` (CLI exit code 1). |
| Packages | `regular` (has `__init__.py[i]`) or `namespace_candidate` (Python content, no `__init__`, importable name). Directories with non-identifier names are not packages. |
| Module names | Each Python file gets a *list* of `(source_root, module_name)` candidates. Roots: `.`, `src` (auto-detected src layout), configured extras. Ambiguity is preserved for Stage 3, never guessed. |
| Classification | `python_source`, `python_stub`, `config`, `native_extension`, `notebook`, `other`; `is_test` (`test_*`, `*_test`, `conftest`, or under `tests/`/`test/`/`testing/`), `is_config` (`pyproject.toml`, `setup.py`, `requirements*.txt`, …). |

### Tests

```bash
python -m pytest -q
```

`tests/test_scanner.py` covers empty, flat, nested, namespace and src-layout
repos, `__init__.py`, root `__init__.py`, VCS/venv/conda/site-packages
exclusions, custom patterns, secrets, escaping/internal/broken/relative
symlinks, symlinked root, latin-1 cookie, BOM, invalid bytes, bad codec
cookie, unreadable file and directory, size/count/depth/time limits,
determinism across checkout locations, and a check that scanned code is not
executed. `tests/test_config.py`, `tests/test_cli.py` and `tests/test_imports.py`
cover the config schema, the CLI, and that importing the package loads no
heavy ML libraries.

### Known limitations

- `.gitignore` files are **not** read; only configured patterns apply.
  The pattern language is a subset of gitignore (no `**`, no negation `!`).
- Default exclusion of `build/` and `dist/` would also hide a genuine
  source package with that name; override `ignore_dir_names` if needed.
- `env/` is not excluded by name (it may be a real package); virtualenvs
  without `pyvenv.cfg`/`conda-meta` and not named `venv`/`.venv` are scanned.
- Source-root detection only knows `.`, `src/` and configured extras;
  `setup.cfg`/`pyproject.toml` package-dir settings are not parsed yet.
- Test-file detection is heuristic (naming/directory conventions only).
- Secret detection is name-based; secrets inside ordinary files are not
  detected (redaction belongs to the context builder, Stage 5).
- The time limit is checked per directory entry; a single very slow
  filesystem call is not interrupted.
- On case-insensitive filesystems, IDs use the on-disk spelling; collisions
  differing only by case are not diagnosed.
- Symlink and permission tests are skipped on Windows / when run as root.

## Stage 2 — Static AST extraction (implemented)

Modules (all in `projecttrans_rl/analyzer/`):

| Module | Responsibility |
|---|---|
| `safe_io.py` | Shared safe reading (moved from the scanner unchanged) + `read_file_in_repository(root, rel, limit)`: validates the relative path (no absolute, `..`, `.`, empty, `\`, NUL), opens every component with `O_NOFOLLOW` via `dir_fd` on POSIX (lstat fallback elsewhere). |
| `ast_models.py` | Frozen record types and JSON serialization (schema `"1"`, `kind = "projecttrans_rl.ast_extraction"`, `evidence = "static_syntax_only"`). |
| `ast_extractor.py` | `extract_module(source, path, *, file_id, sha256, config) -> ModuleAST`. Pure: no I/O, never compiles/executes/imports the source. |
| `extraction.py` | `extract_file(root_real, FileRecord)` and `extract_repository(root, *, scanner_config, ast_config, scan) -> RepositoryAST`. |

Pipeline per file: Stage 1 scan → safe re-read of exactly `size_bytes` →
SHA-256 must equal the scan record (else `stale`) → PEP 263 decode →
`ast.parse` → visitor. A failure only sets that file's `status`
(`ok`, `syntax_error`, `decode_error`, `unreadable`, `unsafe_path`, `stale`,
`too_complex`, `too_deep`, `timeout`, `skipped_limit`) plus a structured
diagnostic.

Visitor design: `ast.NodeVisitor` with an explicit scope stack
(module → class → function frames) and a per-scope guard stack. Decorators,
defaults, annotations, bases and class keywords are visited in the
enclosing scope before the new scope is pushed.

Extracted per module: docstring; functions (`function` / `method` /
`nested_function`, `is_async`, `is_generator`, syntactic `method_kind`,
parameters with kind/annotation/default, return annotation, decorators
with dotted names, docstring, `global`/`nonlocal` names, PEP 695 type
params, child IDs); classes (`class` / `nested_class` / `local_class`,
bases, keywords, decorators, method and nested-class IDs, attributes with
receiver `instance` / `class` / `class_body`); imports as written (kind,
module, level, aliases, wildcard); assignments (`assign`, `ann_assign`,
`aug_assign`, `named_expr`, flattened targets); calls (callee text, dotted
name, argument shape); returns; raises (exception, cause, bare re-raise);
construct notes. Every record has a `SourceSpan` (1-based lines, 0-based
UTF-8 byte columns), its enclosing `scope_id`, and — for definitions,
imports, assignments — `guards` and `conditional`.

IDs: `module:<path>` for module scopes, `sym:<path>::<qualname>` for
functions/classes using Python's `__qualname__` form (`f.<locals>.g`,
`C.Inner.m`). A repeated qualname in one module (e.g. `if`/`else`
definitions, property setters) gets `#2`, `#3`… plus a `redefinition` note.

Configuration (`[ast]`): `max_ast_nodes`, `max_file_seconds`,
`max_total_seconds`, `max_expression_chars`, `max_docstring_chars`,
`record_calls`.

CLI: `projecttrans extract <repo> [--format text|json] [-o FILE] [--config FILE] [--exclude PAT]`.

### Construct notes (reported, not silently dropped)

| Code | Category | Meaning |
|---|---|---|
| `dynamic_code` | dynamic | `eval`, `exec`, `compile`, `__import__`, `importlib.import_module` |
| `dynamic_namespace` | dynamic | `getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars` |
| `dynamic_attribute_hook` | dynamic | module/class defines `__getattr__`, `__getattribute__`, `__setattr__`, `__delattr__` |
| `metaclass` | dynamic | class uses `metaclass=` |
| `wildcard_import` | dynamic | `from x import *` |
| `lambda` | not_extracted | lambdas are not function records; their calls count toward the enclosing scope |
| `match_statement` | not_extracted | case-pattern bindings are not extracted |
| `type_alias` | not_extracted | PEP 695 `type X = ...` is not recorded as an assignment |
| `redefinition` | redefinition | same qualname defined more than once |

### Tests

`tests/test_ast_extractor.py` (39), `tests/test_ast_extraction.py` (25),
`tests/test_cli_extract.py` (6). Verified on CPython 3.11.18, 3.12.16 and
3.14.10. Also smoke-run on the full CPython 3.12 and 3.14 standard library
(683 / 661 modules, all `ok`, ~4 s each).

### Known limitations

- **Grammar = running interpreter.** `ast.parse` uses the host Python's
  grammar: PEP 695 syntax is a `syntax_error` on 3.11; Python 2 sources
  always fail. The parser version is recorded in the output.
  `ast.unparse` text may differ slightly across Python versions, so
  byte-identical JSON is guaranteed only for a fixed interpreter version.
- **Instance attributes** are recognized only as `<first-param>.x = ...`
  (also tuple/starred/annotated/augmented targets) directly in a method body
  (including its `if`/`for`/`try` blocks). Not detected: assignments in
  nested functions/lambdas inside methods, `setattr(self, ...)`, `for
  self.x in`, `with ... as self.x`, `__slots__`, dataclass/attrs fields
  (these appear as `class_body` attributes), and receivers rebound inside the
  method.
- **`method_kind` is name-based** (`staticmethod`, `classmethod`,
  `property`, `*.setter`, `functools.cached_property`…). Aliased or
  shadowed decorators are misclassified until Stage 3 resolution.
- **Comprehensions and lambdas** are not separate scopes; their calls,
  walrus assignments and returns count toward the enclosing scope.
- Not recorded: `for`/`with`/`except ... as` bindings, `del`, `match`
  bindings, `await` expressions, exception handlers' caught types (except as
  guard text), type comments, `__all__` semantics (it appears only as an
  ordinary assignment).
- Calls, names and imports are **not resolved** (Stages 3-4).
- The per-file timeout is checked between visited nodes; `ast.parse` itself
  cannot be interrupted (bounded indirectly by `max_file_size_bytes`).
- `TYPE_CHECKING` and version checks appear only as guard text; they are
  not evaluated.

## Stage 3 — Symbol tables, import/name resolution, dependency graphs (implemented)

Scope note: this stage implements `IMPLEMENTATION_PLAN.md` Stage 3
(symbol tables, import resolution) **and** Stage 4 (module graph, symbol
graph, SCCs, cycle diagnostics, dependency order), as requested in the
Stage 3 brief. Manifest/context building (plan Stage 5) is not started.

### Additive Stage 2 extension (AST schema stays `"1"`; new fields have defaults)

- `ModuleAST.bindings` — every name binding: `function`, `class`, `import`,
  `wildcard_import`, `parameter`, `assignment`, `annotation`,
  `aug_assignment`, `named_expr`, `for_target`, `with_target`,
  `except_target`, `match_capture`, `delete`, `type_alias`.
  Comprehension targets and lambda parameters are *not* bindings of the
  enclosing scope.
- `ModuleAST.references` — name loads and dotted chains (`os.path.join`),
  with `inner_bound` when bound by an enclosing comprehension/lambda.
- `ModuleAST.dunder_all` / `dunder_all_status` (`absent`/`static`/`dynamic`).
- `ImportInfo.import_id`, `CallInfo.literal_first_arg`.

### Modules

| Module | Responsibility |
|---|---|
| `module_index.py` | Module name/path → file map from scan facts. Per source root: package `__init__` > module `.py` > stub-only `.pyi` > namespace dir; `.pyi` beside `.py` is `stub_path`. Same name from different files/roots → **ambiguous**. Relative imports use CPython's package-depth rule. |
| `symbols.py` | Scope tables (module/class/function). Symbol = (scope, name) with all definition sites; `global`/`nonlocal` rebinding moves the binding to the owning scope (`declared_in` keeps the syntactic scope). |
| `resolver.py` | Import, name, attribute and call resolution; module/symbol/call graphs. |
| `graph_algorithms.py` | Iterative Tarjan SCC; deterministic condensation order (dependencies first). |
| `resolution_models.py` | Records; JSON `kind = projecttrans_rl.project_resolution`, `evidence = static_analysis_not_runtime_truth`, schema `"1"`, analyzer + parser versions, config fingerprints. |

Entry point: `resolve_project(extract_repository(root), ResolutionConfig())`.
CLI: `projecttrans resolve <repo> [--format text|json] [--section all|module-graph|symbol-graph|call-graph] [-o FILE]`.

### Resolution statuses

`resolved` (one target; caveats in `evidence`), `ambiguous` (all
candidates listed, none chosen), `partial` (prefix resolved,
`unresolved_suffix` not followed), `external` (stdlib /
`third_party_or_missing`, via `sys.stdlib_module_names` of the running
interpreter), `builtin`, `dynamic`, `local_inner`, `unresolved`
(with `reason`).

### Rules

- **Names (LEGB).** A name bound anywhere in a function is local to it
  (also before the assignment). Class scopes are skipped for nested
  scopes. `global`/`nonlocal` redirect lookup. Then module scope, builtins,
  implicit module names (`__name__`, `__file__`, …). If unbound and the
  module has wildcard imports, the result is `ambiguous`, never invented.
- **Multiple definitions.** Distinct function/class/import targets →
  `ambiguous` (e.g. `if/else` definitions, `try: import ujson / except:
  import json`, duplicate `def`). Re-assignment of one variable/parameter →
  `resolved` with `rebound`. Single conditional definition → `resolved` +
  `conditional`.
- **Imports.** `import a.b.c` binds `a` (resolves to `a`); `import a.b.c as x`
  binds the full module. `from M import n` prefers a binding in `M` over
  submodule `M.n` (`shadows_submodule`); if that binding cannot resolve,
  falls back to the submodule (`submodule_fallback`) as CPython does.
  `from . import x` inside a package `__init__` is the submodule.
  Re-export chains are followed (depth ≤ `max_reexport_depth`); cycles with
  no concrete definition → `unresolved` + `reexport_cycle`.
- **Wildcards.** Expanded only from a static `__all__` or from the target's
  public module-level bindings (`public_names`); exports marked incomplete
  when the target itself uses wildcard imports or dynamic namespaces.
  *(Revised in the audit, see below.)* An unbound name whose only possible
  sources are wildcards with unknown exports is `unresolved` +
  `wildcard_origin_unknown` with `possible_origins`; known candidates from
  several wildcards are `ambiguous` + `wildcard_collision`.
- **Attributes.** Followed through modules (members, then submodules),
  classes (class body and recorded instance attributes of each class in its
  **C3 MRO** — `inherited`, `c3_mro`; *audit revision*) and `self`/`cls`
  receivers of methods (`receiver_assumed`; methods overridden by internal
  subclasses → `ambiguous` + `overridden_in_subclass`). A receiver rebound inside the method is not assumed. Members not
  found on a class with unresolved/external bases → `unresolved` +
  `unknown_base`. `__getattr__` on a module/class → `dynamic`. Any other
  receiver (local variable, call result) → `partial`; no type inference.
- **Dynamic imports.** `importlib.import_module` / `__import__` produce
  `dynamic_import` edges (status `dynamic`), to the internal module when the
  argument is a string literal, else to `dynamic:<runtime value>`.

### Graphs

All edges are aggregated per (source, target, kind, status) with sorted
`locations` (path, line, column) and `evidence` tags.

- **Module graph.** Nodes: file modules/packages (`file:<path>`), namespace
  packages (`pkg:<dir>`), `external:<top-level>`, `unresolved:<name>`,
  `dynamic:<…>`. Edge kinds: `import`, `from_import`,
  `from_import_submodule`, `package_init` (enclosing regular packages of the
  target that do not already enclose the importer; *audit revision*),
  `dynamic_import`. Evidence: `conditional`,
  `type_checking_only`, `lazy` (function-level), `import_fallback`,
  `wildcard`, `relative`, `stdlib`, `third_party_or_missing`.
  SCCs, cycles and `dependency_order` (a **translation** dependency order,
  not the runtime import order) use resolved internal edges, excluding
  edges tagged with `resolution.order_exclude_evidence` (default
  `["type_checking_only", "lazy"]`); dynamic/ambiguous/external/unresolved edges never
  constrain the order.
- **Symbol reference graph.** Scope (function/class/module scope) →
  project-level symbols (functions, methods, classes, modules, module
  variables, class/instance attributes). Local variables, parameters,
  builtins and externals are kept only in per-reference records.
- **Call graph.** Kinds: `call`, `method_call`, `instantiation`,
  `constructor_call` (to the resolved `__init__`), `external_call`;
  unresolved/partial/dynamic callees go to `unresolved:<callee text>`.
  Builtin calls are omitted from the graph (kept in records).

### Tests

`tests/test_ast_bindings.py` (6), `tests/test_name_resolution.py` (13),
`tests/test_import_resolution.py` (14), `tests/test_graphs.py` (10), helper
`tests/resolution_helpers.py`. 179 passed / 1 version-specific skip on
CPython 3.11.18, 3.12.16 and 3.14.10. Smoke-run on the CPython 3.12 and
3.14 standard libraries (683 / 661 modules): no crashes, ~6 s resolution.

### Known limitations and ambiguous cases

- **Not flow-sensitive.** All bindings of a symbol are candidates regardless
  of statement order or reachability; `if TYPE_CHECKING` and version checks
  are not evaluated (only tagged).
- **No type inference.** `obj.method()` on locals/parameters/call results is
  `partial`; `self.x.method()` resolves only to attribute `x`.
- **`receiver_assumed`** considers the defining class and its *internal*
  subclasses; external subclasses, monkey-patching, metaclasses and class
  decorators are not modelled.
- **Decorators** are not applied: a decorated function resolves to its
  `def` even if the decorator replaces it.
- **sys.path is approximated** by source roots `.`/`src`/configured extras;
  `sys.path` manipulation, `.pth` files, `PYTHONPATH`, editable installs and
  `__path__` changes are ignored. Relative imports in scripts outside a
  package are reported unresolved even if run with `-m` from elsewhere.
- **External classification** uses the running interpreter's
  `sys.stdlib_module_names`; third-party packages are not inspected and are
  never installed.
- **Attribute access to a submodule** (`import pkg; pkg.sub.f()`) is
  resolved with `submodule_attribute`, though at runtime it only works if
  something imported `pkg.sub`.
- **Wildcard expansion without `__all__`** approximates CPython (public
  names in the target's module scope at analysis time).
- **Strings are not resolved:** string annotations, `getattr(x, "name")`,
  `__all__` entries that name submodules.
- **Output size.** Per-reference records make the full JSON large (≈300 MB
  for the whole CPython stdlib). Use `--section` for graphs only; a
  compact/streaming format is future work.
- The symbol graph and call graph include module-scope sources
  (`module:<path>`) for top-level code.

## Stage 3–4 correctness audit

Findings are classified by impact on the correctness of reported facts.

| ID | Severity | Finding | Status |
|---|---|---|---|
| A1 | **High** | Class attribute/method lookup walked bases depth-first and returned the first hit. In a diamond (`D(B, C)`, `B(A)`, `C(A)` with `A.m` and `C.m`) it returned `A.m` with status `resolved`; CPython's C3 MRO gives `C.m`. | Fixed: C3 linearization; tests use CPython as an oracle on the test's own fixture. |
| A2 | **High** | `package_init` edges were derived from dotted-name prefixes, so `import pkg.util` inside `pkg/core.py` added an edge to the importer's *own* package `__init__`, creating a spurious import cycle with `pkg/__init__.py` (a very common re-export pattern) and merging both into one translation-order group. | Fixed: edges go to enclosing regular packages of the target that do not already enclose the importer. Stdlib cycles 15 → 10 (3.12), 12 → 8 (3.14). |
| A3 | **High** | `from . import sibling` / `from pkg import submodule` inside a package added a `from_import` edge to the package `__init__` even when every imported name is a submodule → spurious cycle with `__init__`. | Fixed: a from-import depends on module M only if some imported name is read from M's namespace. |
| A4 | Medium | Revision-1 AST artifacts (Stage 2) re-read by Stage 3 code would default `bindings`/`references` to empty, indistinguishable from "no bindings"; resolution would silently report everything unresolved. No reader existed. | Fixed: explicit schema contract, `schema_revision`, typed reader, resolver refuses revision < 2. |
| A5 | Medium | `self.m()` resolved to the defining class's `m` even when internal subclasses override `m` (dynamic dispatch). | Fixed: `ambiguous` + `overridden_in_subclass` listing every internal override (methods only; attributes share one slot). Explicit `C.m` stays exact. |
| A6 | Medium | Bases that are external/unresolved were skipped; a member found on a *later* internal base was reported `resolved` although the unknown base precedes it in the MRO. | Fixed: opaque MRO entries; such hits are `ambiguous` + `unknown_base_precedes`. |
| A7 | Medium | Classes CPython rejects (inconsistent MRO, duplicate base, cyclic inheritance) were resolved anyway. | Fixed: `unresolved` + `inconsistent_mro` with the reason. |
| A8 | Medium | Unknown wildcard origin was reported as `ambiguous` with zero targets, conflating "origin unknown" with "several known candidates". Explicit bindings overwritten by a later wildcard were not flagged. | Fixed: `unresolved` + `wildcard_origin_unknown` + `possible_origins`; `wildcard_collision`; `may_be_shadowed_by_wildcard`. |
| A9 | Medium | Relative imports produced no `package_init` edges for the packages they initialize (`from ..sub2.y import z` runs `pkg/sub2/__init__.py`). | Fixed with A2. |
| A10 | Medium | Function-level (lazy) imports constrain the translation order; on the 3.12 stdlib the largest SCC is 213 modules with them and 9 without. | New `resolution.order_exclude_evidence`; after review the default excludes `lazy` (and `type_checking_only`). Lazy edges remain in the graph. |
| A11 | Low | `dependency_order` was not explicitly labelled as a *translation* order; namespace packages (no code) appeared in it. | Fixed: `order_kind = "translation_dependency_order"`, docstring/CLI text state it is not the runtime import order; namespace nodes omitted. |
| A12 | Low | Full resolution JSON for the stdlib is ~305 MB (half indentation). | Measured; design recommended below, not implemented (no Stage 5 work). |

### Schema contract (now explicit)

`schema_version` is the major version (string); `schema_revision` (int)
counts additive changes. Within a major version only optional fields with
defaults, new enum values and new evidence tags may be added; readers ignore
unknown keys and treat fields missing from an older revision as *not
recorded*. A major bump was **not** required: no field was removed,
renamed or re-typed and IDs are unchanged. Revisions: AST 1 = Stage 2
(commit `70c971e`), 2 = Stage 3 fields; resolution 1 = Stage 3 as first
reported, 2 = audit (`possible_origins`, `order_kind`, new evidence tags;
`approximate_mro` no longer emitted). `analyzer/serialization.py` provides
`load_repository_ast` and `require_revision`; a real revision-1 artifact
produced by the Stage 2 commit is kept in `tests/fixtures/`.

### Translation order vs runtime import order

`module_graph.dependency_order` answers "which files should be translated
before which", using static import edges. It is **not** CPython's runtime
initialization order, which depends on the entry point, the statement order
of imports, which branches execute, and partially-initialized modules inside
cycles. No runtime order is computed or claimed.

### Output scalability — recommendation (not implemented)

Measured on the CPython 3.12 stdlib (683 modules): full JSON 305 MB indented,
158 MB compact: per-module records 132 MB (references 66, scope tables 41,
calls 22), symbol graph 13.5 MB, call graph 12 MB, module graph 0.9 MB.
Graph sizes: 3.6k module, 44k symbol, 41k call edges; building forward and
reverse call-graph adjacency in memory takes ~16 ms. Reference records:
71 MB → 64 MB without builtin/`local_inner` records → 31.5 MB when
identical (scope, name, resolution) records are grouped with a position list
→ ≈10 MB with an interned string table. Per-module shard: median 70 KB,
p99 1.75 MB.

Recommended representation: a **sharded analysis directory** (stdlib only,
no database):

```
analysis/
  manifest.json        schema/revision, versions, fingerprints, module index,
                       module graph, translation order, string table
  symbols.jsonl        one line per project-level symbol: id, kind, module, span,
                       signature summary (enough for interface context)
  graphs/calls.jsonl   compact edges [src, dst, kind, status, evidence-bits, locs]
  graphs/refs.jsonl    symbol-reference edges (same encoding)
  modules/<id>.json    per-module shard: scopes, imports, grouped references, calls
```

Access API sketch (Stage 5 consumer):

```python
store = AnalysisStore.open(path)                 # loads manifest + symbol directory + graph adjacency
store.module(node_id) -> ModuleView              # lazily loads one shard (small LRU)
store.symbol(symbol_id) -> SymbolView
store.dependencies(node_id, depth=1, kinds=..., statuses=("resolved",)) -> Subgraph
store.dependents(node_id, depth=1, ...) -> Subgraph
store.call_neighbourhood(symbol_id, depth=1, direction="out"|"in"|"both", max_nodes=200) -> Subgraph
store.references(module=None, scope=None, target=None, statuses=None) -> Iterator[ReferenceResolution]
store.translation_order() -> list[tuple[str, ...]]
```

Complexity: `open` O(M + S + E) time/memory for M modules, S project
symbols, E graph edges (tens of MB for the stdlib, the worst case seen);
`dependencies`/`dependents`/`call_neighbourhood` O(V_k + E_k) for the
visited neighbourhood via forward/reverse adjacency, bounded by `depth` and
`max_nodes`; `module` O(shard size); `references(target=...)` needs an
inverted index target → modules (stored in the manifest, O(distinct
(target, module) pairs)) and then reads only those shards.

Trade-offs: sharded JSON stays diff-able, inspectable and dependency-free,
but has many files and needs the small inverted index; SQLite (`sqlite3`,
stdlib) would give indexed ad-hoc queries in one file at the cost of a
binary artifact and migrations — adopt it only if measured manifest load
time or memory becomes a bottleneck on real benchmark repositories.
Dropping builtin/`local_inner` reference records loses nothing used by the
graphs (counts can be kept). The context builder must query bounded
neighbourhoods and never place the full artifact in model context.

### Audit tests

`tests/test_audit_stage34.py` (32 tests) and fixture
`tests/fixtures/ast_stage2_commit_70c971e.json`. Two Stage 3 test
assertions were updated because they pinned behaviour the audit
deliberately changed (`approximate_mro` evidence → `c3_mro`; unknown
wildcard origin `ambiguous` → `unresolved` + `possible_origins`); both
replacements are stricter.

## Stage 5 — Project manifest and context builder (implemented)

### Manifest (`analyzer/manifest.py`, `analyzer/store.py`)

`build_manifest(resolution, repo_ast, redaction_patterns)` +
`write_manifest(data, dir, overwrite=False)` write the sharded layout
recommended by the audit (compact, sorted JSON; no absolute paths;
schema `"1"` revision 1, `kind = projecttrans_rl.project_manifest`):

| File | Content |
|---|---|
| `manifest.json` | header (versions, config fingerprints), scanned files, skipped entries (names only), module index/entries, module summaries, module graph + translation order, symbol directory (`InterfaceSymbol`), reverse reference index (target → referencing modules), diagnostics, redaction counts, SHA-256 of every other file |
| `graphs.json` | call graph and symbol-reference graph |
| `modules/<sha256(node_id)[:24]>.json` | per-module shard: `ModuleInterface` (rendered static signatures, spans, visibility, `__all__` membership, construct notes), scope tables, imports, references grouped per (scope, name, resolution) with positions (builtin/`local_inner` records counted, not stored), calls |

Interfaces cover module-level functions/classes/variables/imports and class
members (methods, class-body and `self`/`cls` attributes); nested functions
and local classes are excluded. Interface text (signatures, docstrings,
decorators) is **redacted** before writing because the manifest is the
artifact exported to Kaggle. Writing refuses symlinks, non-manifest
non-empty directories, and existing manifests unless `overwrite`.

`AnalysisStore.open(dir)` verifies kind/version and checksums, keeps the
header, graphs and forward/reverse adjacency in memory and loads shards
lazily (LRU, checksum-verified). Queries: `summary`, `module`, `symbol`,
`translation_order`, `dependencies`/`dependents(depth, statuses, kinds,
max_nodes)`, `call_neighbourhood(direction="out"|"in")`,
`referencing_modules`, `references_to(target)` (reads only indexed shards).

### Context builder (`context/`)

`build_context(store, repo_root, module, ContextConfig, counter=None,
translated_interfaces=None) -> ContextBundle` for one translation unit
(a module). Items, by priority tier: 0 target source (required; re-read
with `read_file_in_repository`, SHA-256 checked against the manifest);
1 construct notes, target overview (order position, cycle, direct
deps/dependants), configured conventions; 2 interfaces of dependency
symbols the target actually uses (a used class brings its visible members)
and caller-supplied translated dependency interfaces; 3 remaining public
interface of direct dependencies; 4 dependants and the target symbols each
uses; 5 interfaces at depth 2..`dependency_depth`; 6 project translation
order. Items are considered in `(priority, section, id)` order and
included whole if they fit; omitted items are listed with a reason
(`budget_exceeded`, `test_module_excluded`, `max_dependants`). If the
required source does not fit, `ContextBudgetError` — it is never truncated.

Every item has `Provenance` (`fact_kind`, source, path, symbol ID, line
range, file SHA-256 for sources); every rendered interface line carries
`# path:start-end`. Fact kinds: `static` (analysis), `configured`
(conventions), `generated` (caller-supplied translated artifacts,
unverified); `inferred` is reserved and never produced. All text passes
through `Redactor` (built-in patterns for private keys, AWS/GitHub/HF/Slack/
`sk-` tokens, JWTs and credential-named string assignments incl. annotated
assignments, kwargs and dict keys; plus `context.redaction_patterns`);
redaction is idempotent and counted per rule.

Token counting is pluggable (`TokenCounter`); the default
`ApproxTokenCounter` uses `ceil(chars / chars_per_token)` with 3.0 —
deliberately conservative and **not validated against the Qwen3
tokenizer** (Stage 6 must measure it or plug in the tokenizer via
`CallableTokenCounter`; the counter name is recorded in each bundle).

CLI: `projecttrans manifest <repo> -o DIR [--overwrite]`,
`projecttrans inspect DIR [--module M] [--symbol ID] [--depth N]`,
`projecttrans context DIR --repo REPO --module M [--max-tokens N] [--format text|json]`.

### Tests

`tests/test_manifest.py` (10), `tests/test_context.py` (16). Full suite:
237 passed, 1 version-specific skip on CPython 3.11, 3.12, 3.14.

### Measurements (CPython 3.12 stdlib, 683 modules)

Manifest write 8.7 s, 168 MB total (`manifest.json` 22 MB, `graphs.json`
27 MB, 683 shards). `AnalysisStore.open` 1.8 s (was 53 s before caching
per-class type hints in the JSON reader). Context build 0.1–0.6 s;
`dependents(depth=2)` 0.1 ms. Sources of `asyncio/tasks.py` (≈12.5k
estimated tokens) and `typing.py` (≈39.6k) exceed the default 8000-token
budget; `typing.py` exceeds even 32k.

### Known limitations

- **Whole-module translation units can exceed the budget**; such modules
  are refused, not truncated. Stage 6 needs a larger budget, the real
  tokenizer, or an explicit, documented sub-module unit strategy.
- **Token estimate unvalidated** against the Qwen3 tokenizer.
- **Manifest size**: string interning / slimmer scope tables (audit
  estimate ≈10 MB for references) are not implemented; shards still hold
  full scope tables and call records.
- **Redaction is pattern-based** best effort; secrets in non-matching forms
  can pass. Stage 2/3 JSON (`extract`, `resolve`) is not redacted and should
  not be exported.
- Interfaces are static signatures only (no inferred descriptions);
  dependants list only symbols resolved statically (`partial`/`ambiguous`
  uses may be missed).
- Prompt construction, chat templates and generation are Stage 6.

## Not implemented

Stages 6–12 (translation, evaluator/sandbox, dataset, rewards,
QLoRA, GRPO, final evaluation). No model code, notebooks or training exist.
