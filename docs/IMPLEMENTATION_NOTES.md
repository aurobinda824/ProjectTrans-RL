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

## Not implemented

Stages 3–12 (symbol tables, import resolution, graphs,
manifest/context builder, translation, evaluator/sandbox, dataset, rewards,
QLoRA, GRPO, final evaluation). No model code, notebooks or training exist.
