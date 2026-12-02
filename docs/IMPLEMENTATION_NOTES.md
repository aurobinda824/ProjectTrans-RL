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

## Stage 6 — Tokenizer-aware budgeting and oversized modules (implemented)

(Inserted after the Stage 5 review; the former Stages 6–12 are now 7–13 in
`IMPLEMENTATION_PLAN.md`.) No translation, training, RL or rewards.

### Tokenizer layer (`translator/tokenizer.py`, optional)

- `load_hf_token_counter(model_id, revision)` imports `transformers` /
  `huggingface_hub` lazily, downloads **only tokenizer files**
  (`snapshot_download` allow-list; never weights), reuses a cached snapshot
  without network access when present, loads with `trust_remote_code=False`.
- `TokenizerIdentity` records model ID, requested and resolved revision
  (commit), `pinned`, tokenizer class, vocab size, `model_max_length`,
  SHA-256 over the tokenizer files, `transformers` version,
  `add_special_tokens=False`, special tokens and chat-template hash.
- Failures (missing dependency, network, unknown revision, bad files) raise
  `TokenizerUnavailableError`; there is **no** silent approximate fallback.
- Pinned: `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`
  (Apache-2.0, not gated; verified 2026-12-01). Observed: `Qwen2Tokenizer`,
  vocab 151,669, `model_max_length` 131,072, no special tokens added to
  plain text, exact decode round-trip.
- Install: `pip install -e ".[tokenizer]"` (`transformers>=4.51`,
  `huggingface_hub`); PyTorch is not needed. Kaggle already provides
  `transformers`.

### Budgeting changes (`context/`)

- `context.tokenizer = "approximate" | "qwen"` (default stays
  `approximate` so the dependency-free CLI and `configs/default.toml` keep
  working; approximate bundles are labelled `token_counts_exact: false` and
  the CLI prints `APPROXIMATE`). Experiments use
  `configs/qwen3_context_budget.toml` (`tokenizer = "qwen"`).
- `context.budget_ladder` (default `[8000, 16000, 32000]`), configurable.
- Token counts are taken on the exact rendered block of each item; after
  greedy packing the **assembled** render is re-counted (BPE counts are not
  additive) and lowest-priority items are removed until
  `assembled_tokens <= max_tokens` (`lower_priority_removed_to_fit`).
- Bundle (context schema revision 2, additive): `assembled_tokens`,
  `remaining_tokens`, `tokenizer` metadata, `token_counts_exact`,
  `token_breakdown` (per section, `annotations` = the `# path:lines`
  provenance comments, `separators`), `included_count`, `excluded_count`,
  `exclusion_reasons`. `OmittedItem.detail` added.
- Exclusion reasons now include `unresolved_dependency` /
  `ambiguous_dependency` (internal imports of the target that do not
  resolve), `unavailable_source` (dependency not analyzable),
  `duplicate_information` (identical title+text block), besides
  `budget_exceeded`, `lower_priority_removed_to_fit`,
  `test_module_excluded`, `max_dependants`.
- Every provenance entry with a path carries that file's SHA-256.
- Source-alone overflow: `build_context_result` returns
  `ContextBudgetExceeded` (`status = context_budget_exceeded`,
  `required_tokens`, `available_budget`, target, tokenizer, smallest
  sufficient ladder budget, suggested next action); `build_context` raises
  `ContextBudgetError` carrying the same record; CLI `--format json` prints
  it. The source is never truncated.
- Resolution schema revision 3: evidence tag `unbound_name`.

### Budget experiment (`experiments/context_budget.py`, `scripts/context_budget_experiment.py`)

Two repositories (CPython 3.12 stdlib, 683 profiled modules; this project,
40), modules chosen deterministically by measured category plus the
required `asyncio/tasks.py` and `typing.py`; exact Qwen3 counts; budgets
8K/16K/32K. Results: `docs/experiments/stage6_context_budget/`
(`results.jsonl`, `metadata.json`, `report.md`; build times are not
deterministic, everything else is). Context construction only — **no
translation was performed; no quality claims.** The `projecttrans` rows
reflect this working tree at the time of the run (manifest SHA in
`metadata.json`).

| repo | module | categories | source tokens | 8K | 16K | 32K |
|---|---|---|---:|---|---|---|
| cpython_stdlib | `asyncio/tasks.py` | required | 8105 | exceeded → partitioned (2 parts) | ok: 15984 tok, deps 13/15 | ok: 31979 tok, deps 14/15 |
| cpython_stdlib | `idlelib/editor.py` | many_dependencies | 15282 | exceeded → unsupported (3 parts) | ok: 15996 tok, deps 4/48 | ok: 31999 tok, deps 43/48 |
| cpython_stdlib | `lzma.py` | medium | 3002 | ok: 7995 tok, deps 3/3 | ok: 14645 tok, deps 3/3 | ok: 23925 tok, deps 3/3 |
| cpython_stdlib | `multiprocessing/context.py` | conditional_dynamic_imports | 2454 | ok: 7995 tok, deps 15/17 | ok: 15982 tok, deps 15/17 | ok: 31992 tok, deps 17/17 |
| cpython_stdlib | `pdb.py` | circular_dependencies | 15446 | exceeded → unsupported (3 parts) | ok: 15991 tok, deps 0/21 | ok: 31967 tok, deps 20/21 |
| cpython_stdlib | `pydoc_data/topics.py` | large | 116308 | exceeded → unsupported (1 parts) | exceeded → unsupported (1 parts) | exceeded → unsupported (1 parts) |
| cpython_stdlib | `tkinter/commondialog.py` | small | 298 | ok: 7867 tok, deps 1/1 | ok: 15694 tok, deps 1/1 | ok: 31239 tok, deps 1/1 |
| cpython_stdlib | `tkinter/tix.py` | class_hierarchy | 19113 | exceeded → unsupported (0 parts) | exceeded → partitioned_with_unresolved (5 parts) | ok: 31794 tok, deps 3/3 |
| cpython_stdlib | `typing.py` | required | 27549 | exceeded → unsupported (0 parts) | exceeded → partitioned_with_unresolved (8 parts) | ok: 31977 tok, deps 9/11 |
| projecttrans | `projecttrans_rl/analyzer/ast_models.py` | class_hierarchy | 3514 | ok: 7541 tok, deps 2/2 | ok: 7541 tok, deps 2/2 | ok: 7541 tok, deps 2/2 |
| projecttrans | `projecttrans_rl/analyzer/resolver.py` | large, many_dependencies | 12128 | exceeded → unsupported (3 parts) | ok: 15992 tok, deps 9/10 | ok: 31164 tok, deps 10/10 |
| projecttrans | `projecttrans_rl/cli/main.py` | conditional_dynamic_imports | 6128 | ok: 7932 tok, deps 9/10 | ok: 15882 tok, deps 9/10 | ok: 31903 tok, deps 9/10 |
| projecttrans | `projecttrans_rl/context/__init__.py` | small | 269 | ok: 7491 tok, deps 4/4 | ok: 15435 tok, deps 4/4 | ok: 19361 tok, deps 4/4 |
| projecttrans | `projecttrans_rl/experiments/context_budget.py` | medium | 2953 | ok: 7935 tok, deps 8/9 | ok: 15751 tok, deps 9/9 | ok: 31537 tok, deps 9/9 |


Observations:

- The 3.0 chars/token estimate over-counts Qwen3 tokens for Python by
  ≈45% (`typing.py`: 39,625 estimated vs 27,549 exact; `asyncio/tasks.py`:
  12,472 vs 8,105). With the estimate, `typing.py` is wrongly refused at 32K.
- `asyncio/tasks.py`: source block 8,116 tokens — just over 8K; fits 16K
  (13/15 direct dependencies' interfaces included) and 32K.
- `typing.py`: fits only 32K whole (2,646 tokens of dependency
  interfaces). At 16K it partitions into 8 parts of ≤4,057 source tokens
  (module interface 10,303 tokens is included in every partition
  context); 4 parts contain genuine blockers (`compile`/`eval` of forward
  references, `globals()`, `vars()`, one unbound name). At 8K the module
  interface alone exceeds the budget → unsupported.
- 16K contexts for ~15K-token modules (`pdb.py`, `idlelib/editor.py`) are
  essentially source-only (0–4 dependency interfaces).
- `pydoc_data/topics.py` (116K tokens, one dict literal) and modules whose
  largest single statement is a class bigger than the partition budget
  (`resolver.py`, `pdb.py`, `idlelib/editor.py` at 8K) are unsupported.
- Included-item counts are not monotonic in the budget (higher-priority
  large items can displace several small lower-priority ones); token
  usage is.

### Performance (stdlib manifest, 683 modules)

`import transformers` 0.5 s; tokenizer init from cached snapshot 0.5 s (no
network). Five contexts: 2.6 s at 16K / 2.8 s at 32K with exact counting
(counting 12–16 % of time) vs 2.2–2.4 s approximate. Repeated
`asyncio/tasks.py` @32K: first 0.94 s (shard loads), then ~0.16 s (counting
≈40 % ≈ 65 ms) — no count cache added (not justified). Peak RSS 437 MB
(tokenizer +160 MB, store open +264 MB, contexts negligible); peak traced
allocation for one `typing.py` @32K context 12.6 MB. Full experiment
(2 repos, 14 modules × 3 budgets, profiling 723 modules) ≈36 s.

### Oversized modules: semantic partition analysis (`context/partition.py`)

Implemented as analysis (CLI `projecttrans partition`); nothing is
translated or rewritten.

- **Units** = top-level statements with contiguous line ranges (leading
  comments/blank lines go to the next statement, decorators start their
  unit, last unit runs to EOF): concatenation reproduces the source
  byte-for-byte (`coverage_ok`, tested). Conditional definitions inside a
  top-level `if`/`try` stay one unit.
- **Dependencies** from Stage 3 evidence (reference groups and calls with
  positions); ambiguous references depend on all candidates.
  *Definition-time* edges (module scope and class bodies: decorators,
  defaults, bases, class attributes, module statements) must be satisfied
  before a unit runs; *call-time* edges (inside function bodies) can be
  satisfied by an interface/forward declaration.
- **Groups** = SCCs of definition-time edges (never split). Partitions are
  packed greedily in definition-time dependency order (ties by source
  position) to `budget − module_interface_tokens − reserve` (reserve 10 %).
  Each partition context = its source + the **full module interface**
  (covers call-time dependencies, including calls on values of unknown
  type that static analysis cannot attribute) + notes.
- **Blocking issues** (partition `dependencies_resolved = false`, never
  `independently_translatable`): unbound names, `eval`/`exec`/`compile`/
  `__import__`/`import_module`, `globals()`/`locals()`/`vars()`, module
  `__getattr__`, wildcard imports with unknown exports. Attribute access on
  values of unknown type (incl. `getattr` on objects, class `__getattr__`)
  is counted as `unverified_count`, not blocking.
- **Unsupported** (with reasons): parse errors; module-level dynamic
  namespace manipulation; module interface + reserve ≥ budget; any single
  statement or definition-time group larger than the partition budget.
- `__all__` → defining partitions (`()` for names not defined in the
  module); `initialization_order` = original statement order.

**Integration design (Stage 7+; not implemented).** Partitions are
translation work units, not execution units:
1. Generate one shared C++ header from the module interface (all
   partitions' declarations; forward declarations for call-time cycles).
2. Translate each partition with its source + the shared interface; each
   produces definitions for exactly the names in `defines`.
3. Assemble: definitions in partition order; module-level statements
   (`statement` units) become an init routine that runs them in
   `initialization_order` (the original order), preserving Python's
   import-time semantics, including class bodies and decorators.
4. Verify: every name in every partition's `defines` is defined exactly
   once; every `required_names` entry is declared in the header; `__all__`
   maps to exported symbols; the original source hash is recorded.

### Tests

New: `tests/test_tokenizer_budget.py` (16, fake non-additive tokenizer, no
network), `tests/test_partition.py` (13), `tests/test_qwen_tokenizer.py`
(3, marker `qwen_tokenizer`, opt-in via
`PROJECTTRANS_RUN_TOKENIZER_TESTS=1`). Core suite: 266 passed, 4 skipped
(1 version-specific PEP 695 test + 3 opt-in tokenizer tests) on CPython
3.11.18, 3.12.16, 3.14.10 **without** `transformers` installed; with
`transformers` 5.24.1 and tokenizer tests enabled: 269 passed, 1 skipped
on all three.

### Reproducibility

Record the pinned model revision (default config), tokenizer identity
(bundle `tokenizer`), context config fingerprint, manifest SHA-256 and
`budget_ladder`. Tokenizer files are cached under the Hugging Face cache;
the `files_sha256` in the identity detects changed files.

### Known limitations

- Chat-template / system-prompt / generation tokens are **not** in the
  budget yet (Stage 7 prompt construction must reserve them; Qwen3
  `model_max_length` is 131,072).
- Default `context.tokenizer` remains `approximate` for dependency-free use;
  exact budgets require `tokenizer = "qwen"`.
- Partitioning never splits inside a top-level class: classes larger than
  the partition budget (common in large modules) make the module
  unsupported at that budget. Method-level partitioning is future work.
- Module interface size can exceed small budgets (`typing.py` at 8K).
- Calls on values of unknown type are covered only by including the whole
  module interface, not by precise dependencies.
- Partition integration is designed, not implemented or validated.
- Experiment sample: 14 modules from 2 repositories — indicative, not a
  benchmark.

## Stage 7 — Baseline translation (implemented; Kaggle short-context run done; long-context probe pending)

The pipeline was built and tested locally with a mock provider and exact-tokenizer dry runs. The first real
Qwen3-8B run (Kaggle, one T4) completed the smoke test and the A/B/C comparison on `tiny_geometry`. It is
stored unmodified in `docs/experiments/stage7_translation_baseline/kaggle_20261202-134140/`. All 12
module translations passed format validation; nothing has been compiled or run (Stage 8). Long-context
(8K/16K/32K) GPU feasibility is measured by a separate probe that still has to be run on Kaggle.

### Budget policy (decided at Stage 6 review)

- `context.max_tokens = 16000` is the default. `context.experimental_max_tokens = 32000` is the ceiling.
  `ProjectConfig` enforces it for `max_tokens` and every `budget_ladder` entry, so loaded configs and the
  CLI `--max-tokens 40000` are rejected. Standalone `ContextConfig` objects used for analysis are not capped.
- `model.context_window = 40960` is `max_position_embeddings` at the pinned revision (verified; no
  `rope_scaling`). Loading a config checks `context.max_tokens + generation.max_new_tokens <= context_window`.
  The runner also checks the exact chat-template prompt + `max_new_tokens` before every generation and
  records `prompt_too_long` when it doesn't fit.
- `generation.max_new_tokens` defaults to 4096 (was 2048).

### Components

| module | responsibility |
|---|---|
| `translator/prompts.py` | `PROMPT_VERSION = "translate-module-v1"`; conditions A/B/C; identical system prompt for all conditions; retry note |
| `translator/output.py` | delimited output format (JSON metadata + header + source); validation; recoverable vs non-recoverable error codes |
| `translator/provider.py` | `TranslationProvider` protocol, `GenerationSettings`/`GenerationResult`, `MockProvider`, `PromptCountingProvider` (dry run) |
| `translator/hf_qwen.py` | `QwenHFProvider`: lazy imports; NF4 + FP16 compute; `device_map={"": 0}`; pinned revision; `trust_remote_code=False`; SDPA; peak memory and latency per generation; `runtime_report()` |
| `translator/tokenizer.py` | `render_chat` / `count_chat`: exact prompt length under the Qwen3 chat template (`enable_thinking` passed through) |
| `environment/workspace.py` | `plan_layout` (module name → `include/<pkg>/<mod>.hpp`, `src/<pkg>/<mod>.cpp`, namespace `pkg::mod`); `TranslationWorkspace` (path validation, symlink refusal, atomic writes) |
| `environment/runner.py` | `translate_project`: dependency order, per-condition context, budget/window checks, retry policy, validated writes, `results.jsonl` / `summary.json` / `metadata.json` / `MIGRATION_MAP.json` |
| `experiments/translation_baseline.py` | `run_baseline_comparison`: A/B/C with identical settings → `comparison.json` + `report.md` |
| `analyzer/pipeline.py` | `analyze_to_manifest` (scan → extract → resolve → manifest) for notebooks |
| `context/builder.py` | new `sections=` filter (context schema revision 3, additive). Filtered-out sections are not candidates, so they are neither included nor listed as omitted |
| CLI | `projecttrans translate <manifest> --repo R --out D [--condition A/B/C] [--provider dry-run|qwen]` |

### Conditions (only the context variable changes)

| | sections | dependency include paths |
|---|---|---|
| A `source_only` | `target_source` | no (own paths only) |
| B `manifest` | + `target_notes`, `target_overview`, `project_overview` | yes |
| C `project_context` | all except `conventions` (+ dependency/dependant/neighbourhood interfaces, headers generated earlier in this run) | yes |

Configured conventions go into the shared system prompt, so all conditions get them.

### Output contract and safety

- The model never supplies a path. Paths come from `plan_layout` and are validated again by the workspace:
  no absolute paths, `..`, empty or unsafe components, or symlinked components. Layout collisions,
  including case-only ones, raise `LayoutError`. Modules with non-identifier names are `skipped/unmappable`.
- Rejected outputs: missing, duplicate, unknown or out-of-order markers; invalid metadata JSON or schema;
  wrong `module_id`, `action` or `schema_version`; empty files; control characters; `#include` with an
  absolute path or `..`; files over `max_file_bytes`; responses over `max_response_chars`; unterminated
  `<think>`. Nothing is written unless validation passes.
- Tolerated, but recorded as warnings: one code fence wrapping a section, text outside the markers,
  unknown metadata keys, a header without an include guard, a source that doesn't include its own header.
- Retries happen only for recoverable format errors, up to `translation.max_attempts` (default 2). Each
  retry appends a validator note to the user message, because greedy decoding of an unchanged prompt
  would repeat the same answer. Truncation (`finish_reason == "length"`), provider errors (e.g. CUDA OOM),
  budget/window errors and oversized files are never retried.
- Raw responses are stored as text in `responses/`. They are untrusted and are never compiled or run.
- Test modules are skipped and never enter prompts (covered by a test).

### Determinism and recorded metadata

- Greedy decoding by default. The model's `generation_config.json` samples (T=0.6, top_k=20), and recent
  Transformers versions fill "unset" fields from it; `do_sample=False` can't be told apart from unset.
  So `QwenHFProvider` replaces `model.generation_config` with an explicit config and records the effective
  config for each attempt.
- Every run's `metadata.json` holds: condition and sections; prompt and output-schema versions; generation
  settings (including `enable_thinking`); provider metadata (model ID, requested/resolved revision,
  quantization, device and capability, load time and memory, package versions); the context counter
  identity; the full config and its fingerprint; the manifest SHA-256; and the git commit (`+dirty` when
  the tree is modified; can be overridden with `PROJECTTRANS_GIT_COMMIT`).
- Mock runs are byte-for-byte deterministic (tested).

### Metrics (validity only)

`summary.json` reports:
- status counts and skip reasons
- `valid_output_rate` (written / generated), first-attempt vs after-retry validity, error and warning codes
- mean/max prompt and context tokens, completion tokens, generation seconds
- declared unsupported features and *declared* public-symbol coverage (the model's self-report against the
  analyzer's public names; not verified)

`compiled` and `tests` are always `"not_evaluated"` until Stage 8. A status of `written` does not mean the
output is correct.

### Measurements (local dry run, exact Qwen3 chat template, no generation)

See `docs/experiments/stage7_translation_baseline/`.
- Sample project, mean prompt tokens: A 850.5, B 994.75, C 1512. Real C prompts will be larger, because
  the dry run has no generated headers.
- Fixed prompt overhead: 952–1235 tokens.
- At 32K, the largest prompt was 33033 tokens, so prompt + 4096 = 37129 ≤ 40960.
- For large modules, output length binds before input length; to be confirmed on Kaggle.

### Finalization after the first Kaggle run

- **Effective tokenizer.** In the first Kaggle run, context budgeting, assembled-prompt counting and
  chat-template counting all used the exact pinned Qwen3 tokenizer, but the recorded config said
  `approximate` because the notebook passed `counter=` explicitly. Now:
  - `configs/kaggle_t4.toml` sets `context.tokenizer = "qwen"`, and notebook 03 loads it.
  - `translate_project` calls `check_counter_matches_config`. With `"qwen"`, the counter must be the exact
    Hugging Face tokenizer of `model.model_id` at the pinned revision. With `"approximate"`, an exact model
    tokenizer is refused.
  - The `translate` CLI always sets `"qwen"`, because both of its providers load the exact tokenizer.
  - `metadata.tokenizers` names the counter used for context budgeting and for prompt counting (with the
    chat-template SHA-256).
  - `default.toml` keeps `approximate`, labelled as the fallback for machines without Transformers.
- **Model provenance.** `QwenHFProvider.load` resolves the cache snapshot first
  (`resolve_model_snapshot`, safetensors only) and loads the weights from that directory with
  `local_files_only=True`. `metadata.snapshot` (`model_snapshot_identity`) records:
  - the snapshot commit (the directory name in the Hugging Face cache layout) and whether it equals the
    pinned revision; a mismatch is an error;
  - every file's size and cache blob id (the SHA-256 for LFS files), SHA-256s of the JSON files, whether
    the safetensors index matches the shards, and a snapshot fingerprint;
  - with `verify_weights=True` (on in the notebook), every shard is re-hashed and compared with its blob id.
  - `resolved_revision` is `null` unless the snapshot is in the cache layout.
- **Summary.** `attempt_error_codes` counts parse errors of failed attempts, including attempts that were
  later recovered by a retry. `error_codes` still counts only final errors.
- **Timing.** `generate` records `prefill_seconds` (time to the first token), `decode_seconds`, the token
  rates for both, and `peak_reserved_bytes`.
- **Long-context probe** (`experiments/context_feasibility.py`, notebook 03 section 8):
  - Prompts of about 8K/16K/32K tokens are built with the real tokenizer and chat template, the Stage 7
    system prompt, and a deterministic slice of this package's source (recorded by SHA-256). Prompts land
    within 8 tokens of the target; this is checked locally with the real tokenizer.
  - Each point generates exactly 64 greedy tokens (`min_new_tokens`).
  - Points run in ascending order and stop after the first CUDA out-of-memory error
    (`not_run_after_oom`). A point beyond the model window is `exceeds_context_window`.
  - Results go to a new directory (`feasibility.json`, `report.md`) and never overwrite anything.
  - It measures processing feasibility, not translation quality.

### Tests

`tests/test_translation_output.py`, `test_workspace.py`, `test_translation_runner.py` and
`test_translation_config.py` add 88 tests. They cover all three conditions end to end on
`examples/tiny_geometry`, the retry policy, truncation, provider errors, budget/window failures, skips,
path safety, determinism, the 16K/32K policy, and that importing the package doesn't import the ML stack.
One opt-in test exercises the real chat template (`PROJECTTRANS_RUN_TOKENIZER_TESTS=1`).

### Known limitations

- T4 memory and latency at 16K/32K are not measured yet: run the feasibility probe (below).
- The original Kaggle run's metadata has two known defects, documented in its README: the recorded
  `context.tokenizer` says `approximate` although the exact tokenizer was used, and the model's resolved
  revision is `null`. Both are fixed for later runs.
- `QwenHFProvider.load` / `generate` are not exercised by local tests (no GPU, no torch). Only their pure
  helpers are.
- Namespaces mirror module paths (`geometry::vector::Vec2`), which is verbose but deterministic.
  Re-exports in `__init__` are left to the model.
- There is no build configuration (CMake) yet. That belongs to the Stage 8 evaluator.
- Generated headers used as context in condition C are unverified `generated` facts. An early error
  propagates to the modules that depend on it.
- Oversized modules end as `context_budget_exceeded`. The Stage 6 partition plan isn't wired into the runner.
- `tiny_geometry` is one tiny, self-authored project. It supports pipeline validation, not statistical claims.

## Stage 8 — C++17 compilation and execution evaluator (implemented)

The evaluator assesses a saved translated C++ project against its original Python project. It never loads a
model and is independent of the translation provider. Entry points:
- `evaluator.evaluate.evaluate_translation(python_repo, cpp_project, out_dir, config, cases_path=..., sandbox=...)`
- `experiments.translation_evaluation.evaluate_translation_conditions(...)`, which evaluates every condition of a
  Stage 7 run
- CLI: `projecttrans evaluate` and `projecttrans evaluate-run`

### Components (`projecttrans_rl/evaluator/`)

| module | responsibility |
|---|---|
| `sandbox.py` | `Sandbox` protocol; `BubblewrapSandbox`, `ContainerSandbox` (docker/podman), `DisabledSandbox`; live verification probe; `select_sandbox`; output caps and timeouts |
| `project.py` | symlink-safe discovery with limits, read-only staging, structure check against `MIGRATION_MAP.json` |
| `toolchain.py` | GCC detection *inside* the sandbox (`-dumpfullversion`, `--version`, `-dumpmachine`), minimum major version, flags |
| `compiler.py` | per-file compilation, header self-containment, link check (stub `main` in library mode), `libproject.a`, `nm` symbols, diagnostics classification |
| `test_discovery.py` | static discovery of pytest/unittest tests, fixtures, data, declared commands and requirements (nothing imported or executed) |
| `differential.py` | JSON case language, C++ harness generation, comparison rules, case execution |
| `py_reference_runner.py` | stdlib-only interpreter for the case language; runs the original Python project inside the sandbox |
| `completeness.py` | expected Python symbols (analyzer) vs C++ symbols (`nm` definitions, header declarations) |
| `evaluate.py` | orchestration, versioned `report.json` (schema `1`, evaluator `stage8-evaluator-1`), `report.md`, `deterministic_view` |

### Toolchain and build

- **Compiler:** GCC only. `evaluator.min_gcc_major = 13`.
- **Flags:** `-std=c++17 -Wall -Wextra -pedantic -O0 -fno-diagnostics-color -fmessage-length=0
  -fdiagnostics-plain-output`. `-w`, `-Wno-*` and `-std=` overrides are rejected by the config, so warnings are
  never suppressed.
- **Translation units:** each source file is compiled separately, so one broken file doesn't hide the others'
  diagnostics. Each header is also compiled alone (`-fsyntax-only`). This self-containment check is reported
  but doesn't change the build status.
- **Link check:** runs only when every unit compiled.
  - `executable` mode (the project defines `main`, detected with `nm`) links a program and runs it in the
    sandbox.
  - `library` mode links all objects with a stub `main`, so undefined references and duplicate definitions
    anywhere in the project surface.
  - `evaluator.build_mode` can force either mode.
- **Diagnostic categories:** `compile_error`, `missing_header`, `missing_std_include` (GCC's note names the
  standard header), `warning`, `undefined_reference`, `multiple_definition`, `linker_error`. Each records file,
  line, column, the `-W` option and the symbol. Logs are kept per step.
- **Generated sources are never modified.** The build reads a read-only staged copy.

### Differential testing

- **Case file:** `evaluation/<project>/cases.json`, schema `1`. It is kept outside the translated source tree, so
  it never reaches prompts. A case has `setup` bindings, one `expr`, optional `observe` expressions (observable
  state afterwards), `compare_stdout`, and an optional `unsupported` reason.
- **Expression forms:** literals, list, var, ref, call, method, attr, binop (`+ - * / == != < <= > >=`), len,
  list_of, index.
- **Expected behaviour** is produced by running the original Python code in the sandbox (`python3 -I -B`, the
  stdlib-only runner). It is never written by hand.
- **C++ side:** one generated harness per case links against `libproject.a`. Names follow the Stage 7 layout
  (namespace and include path from `MIGRATION_MAP.json`). The harness serializes the value or the caught
  exception type as JSON on a single result line that carries a per-run nonce.
- **Rejected as `unsupported`** rather than guessed: `None` arguments, empty lists, `//` and `%` (negative-operand
  semantics differ), dunder methods and attributes. Spec-marked cases are also `unsupported` (polymorphic
  containers, generators, properties, `__repr__`).
- **Comparison:**
  - floats with `math.isclose` (`float_rel_tol = 1e-9`, `float_abs_tol = 1e-12`), NaN equals NaN, and a C++
    32-bit `float` is noted;
  - Python `int` vs C++ floating point compared numerically when `int_float_equivalent` (noted);
  - `bool` vs `int` is a type mismatch; lists are compared element-wise;
  - exceptions through `EXCEPTION_MAP` (e.g. `ValueError` → `std::invalid_argument`, `std::domain_error`, ...),
    or any exception with `exception_match = "any"`;
  - stdout only on request (C++ captures `std::cout` only); objects are `unsupported_result`.
- **Statuses:** `pass`, `fail` (value/float/type/length/exception/stdout mismatch, missing or unexpected
  exception), `cpp_build_error` (the harness does not compile or link against the translated interface),
  `cpp_crash`, `cpp_timeout`, `cpp_output_limit`, `cpp_error`, `unsupported`, `reference_error`, `not_run`.
- **Rates:** `pass_rate = pass / comparable`, where comparable cases are those that ran plus harness build errors.
  `unsupported`, `reference_error` and `not_run` are excluded and never counted as passed.
- **Original test suites:** discovered statically and reported as `not_run`. Running them would need the
  project's dependencies, which are never installed automatically.

#### Python/C++ semantic differences (documented, not hidden)

| difference | handling |
|---|---|
| integer division / modulo of negatives | `//` and `%` cases are `unsupported` |
| `/` on two ints (Python true division) | a case author must use floats; ints are emitted as C++ ints |
| dynamic typing | the C++ static type of the result is what is compared; `int` vs `float` allowed only numerically |
| `None` vs null | `None` arguments are unsupported; a `nullptr`/empty `optional` result compares equal to `None` |
| exceptions | type mapping table; messages are recorded but not compared |
| mutable containers / object identity | only values are compared; identity is not observable |
| dict ordering | dicts have no case-language form yet (unsupported) |
| floating point | tolerances; C++ `float` vs Python double is flagged |
| string encoding | compared as UTF-8 strings; the harness escapes control characters |

### Metrics (four separate groups; no combined score)

- **Structural:** expected files present (from `MIGRATION_MAP.json`), headers, sources, interface presence rate.
- **Build:** status, compile success, sources compiled, link success, errors, warnings, diagnostic categories,
  self-contained headers.
- **Runtime:** differential totals by status, pass and failure rates, crashes, timeouts, exception and output
  mismatches, program run (executable mode), original test-suite status.
- **Completeness:**
  - expected symbols from the analyzer: public functions, classes, methods, module variables and class
    attributes; `__init__` becomes a constructor and arithmetic/comparison dunders become operators;
  - each is `defined` (`nm`, ABI tags stripped), `declared` (header text only; weaker evidence) or `missing`;
  - untranslated modules, and unsupported constructs as declared by the model (self-report).

### Results: Stage 7 A/B/C outputs

See `docs/experiments/stage8_evaluation/stage7_kaggle_20261202-134140/`. **No condition produced a compiling
file:** 0 of 4 sources compiled in A, B and C (97, 88 and 101 errors). So no differential case could run (17
`not_run` per condition, 5 `unsupported`), and no runtime comparison between conditions is possible yet. The
recurring causes:
- missing standard includes (`<string>`, `<vector>`, `<stdexcept>`);
- `Vec2` used without its namespace in other modules' namespaces;
- a `Vec&` typo in `vector.cpp` in all three conditions;
- definitions that don't match their declarations;
- `__init__` headers that redefine or forward-declare classes inconsistently.

The hand-written reference translation (`tests/fixtures/stage8/tiny_geometry_cpp_reference/`) builds cleanly
and passes 17/17 supported cases, so the failures are in the generated code, not in the evaluator.

### Tests

- `tests/test_evaluator_sandbox.py`: real isolation and limit enforcement, verification against leaky sandboxes,
  missing runtimes, mount and environment validation.
- `tests/test_evaluator_unit.py`: config, toolchain, diagnostics, `nm` parsing, build orchestration with a
  scripted sandbox, discovery and path safety, test discovery, harness generation, comparison rules, summaries,
  case validation, refusal without a sandbox.
- `tests/test_evaluator_integration.py`: real GCC in the real sandbox. Covers:
  - the known-good fixture passes, and evaluation is deterministic;
  - deliberately broken variants are caught: behaviour bug, 32-bit floats, missing header, missing definition
    (link error), interface mismatch, crash and infinite loop;
  - executable projects are built and run;
  - Stage 7 outputs are left unmodified;
  - CLI JSON output and exit code 3.
- Sandbox-dependent tests are skipped with the reason when bubblewrap/GCC (or Docker) is unavailable.

### Known limitations

- **Docker/Podman backend not tested here.** The local daemon is not accessible; GCC 13 is therefore not
  exercised. Locally the bubblewrap backend uses the host GCC 16.2.1, and the report records the exact
  compiler.
- **Same-process harness (resolved in Stage 8.1):** each case now runs in its own sandboxed process with a
  validated file protocol. The driver's values remain untrusted because it shares its process with the
  translated code.
- **Case language is deliberately small:** no dicts, keyword arguments, polymorphic containers or generators.
  Such cases are `unsupported`, so `stats.py` of tiny_geometry is not behaviourally covered.
- **No coverage of the original suites:** they are discovered, not executed, and tiny_geometry has none.
- **Completeness `declared` is textual (resolved in Stage 8.1):** states now come from compiler probes and `nm`.
- **One tiny project, one generation per condition:** no statistical claims.

## Stage 8.1 — Evaluator security hardening and correctness validation

This hardens Stage 8 without changing its scope. There is no RL, reward or training code. Details are in
`docs/SECURITY_AND_REPRODUCIBILITY.md` §8.

- **Seccomp:**
  - `evaluator/seccomp.py` (policy `pt-seccomp-1`) builds a libseccomp-generated BPF allowlist with
    default `EPERM`.
  - `clone` is allowed only without `CLONE_NEW*` flags; `clone3` returns `ENOSYS`; only native x86_64 is
    allowed.
  - Bubblewrap installs the filter (`--seccomp`) and runs with `--disable-userns`.
  - The allowlist was derived from the real workloads with `scripts/seccomp_profile.py` (log-only filter plus
    the kernel audit log).
  - If the filter can't be built, or the probe doesn't see `Seccomp: 2` / `NoNewPrivs: 1`, the result is
    `sandbox_unavailable`.
- **Differential isolation:** one sandboxed process per case for both the C++ driver and the Python reference,
  using a file protocol (`pt-diff-1`):
  - request is read-only; response is one JSON line in the child's private scratch directory;
  - the trusted parent reads it with `O_NOFOLLOW`, regular files only, size-capped, validates schema, protocol,
    case id, nonce and driver case id, and compares;
  - new status `cpp_protocol_error`, separate from crashes, timeouts and output limits.
  - All files the evaluator reads back from sandbox-writable directories go through `read_untrusted_text`.
- **Completeness states:** `linked`, `compiled`, `declared`, `unresolved`, `uncertain` and `missing`, from
  compiler evidence gathered in the sandbox:
  - a declaration probe (`-fsyntax-only` name lookup / complete type);
  - an address/link probe (`auto volatile p = &::ns::f;` linked against `libproject.a`, which also covers
    inline functions);
  - `nm -C` definitions, with linkage (external/weak/internal), overload counts, lambdas excluded and ABI tags
    stripped;
  - the project link result.

  Header text alone yields at most `uncertain`. `implemented` means linked or compiled, plus declared data
  members. Regression tests cover overloads (`compiled`, overloaded), a header-defined inline function
  (`linked`), declared-only and `static` definitions (`unresolved`), a template (`uncertain`), a comment-only
  mention (`uncertain`) and a missing function (`missing`).
- **Report schema 2 (evaluator `stage8.1-evaluator-2`):**
  - six separate metric groups: `structural`, `compilation`, `linking`, `runtime` (case processes, crashes,
    timeouts, protocol errors, driver build errors, program run, original suite), `behavioural_equivalence`
    (differential) and `completeness`;
  - `integrity`: Python and C++ tree hashes, cases hash and case ids, evaluator commit, timestamp, compiler,
    sandbox backend, seccomp policy and BPF hash, model id, condition;
  - `translation`: model id, requested/resolved revision, tokenizer and revisions, chat-template hash,
    condition, prompt and generation settings, context budget, translation commit, read from the Stage 7
    `metadata.json` next to the workspace.
- **Kaggle probe:** a CUDA out-of-memory error now records the peak allocated/reserved memory and prompt
  tokens at failure. Targets are never reduced (`exceeds_context_window` and `not_run_after_oom` are explicit
  statuses).

### Stage 8.1 results

- **A/B/C re-evaluated** into `docs/experiments/stage8_evaluation/stage7_kaggle_20261202-134140_evaluator-8.1/`;
  the Stage 8.0 record is kept.
  - Build results are unchanged: 0 of 4 sources compile in every condition.
  - Completeness is now 0/32 implemented and 32 `uncertain` in every condition. Stage 8.0 reported 32/32
    "declared" from header text.
- **Reference translation:** 25 linked and 7 declared data members (all implemented); 17/17 supported cases
  pass.

### Stage 8.1 toolchain and platform validation

| item | validated? |
|---|---|
| GCC 16.2.1 (host), C++17 flags, header self-compilation, multiple TUs, library link check, executable link and run | yes, in the seccomp-filtered bubblewrap sandbox |
| GCC 13 / 14 / 15 | **not validated**: not installed here (the distribution has no `gcc13` package); the toolchain matrix test skips with the reason |
| Docker / Podman backend | **not validated**: Docker daemon not accessible to the user; Podman not installed; test skipped |
| Python 3.11.18 / 3.12.16 / 3.14.10 | full suite on each: 458 passed, 10 skipped |

Skips:
- Docker unavailable (1);
- `g++-13`/`-14`/`-15` not installed (3);
- the opt-in real-tokenizer tests (5; `PROJECTTRANS_RUN_TOKENIZER_TESTS=1`, network or cache needed);
- one interpreter-specific PEP 695 test (1; it only applies on 3.12+, or on older parsers).

## Not implemented

Stages 9–13: dataset, rewards, QLoRA, GRPO, final evaluation. No training code exists.
