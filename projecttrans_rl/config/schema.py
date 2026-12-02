"""Typed configuration schema.

All configuration is plain frozen dataclasses so it can be validated, hashed
and serialized into experiment manifests without third-party dependencies.

Only :class:`ScannerConfig` is consumed by code at Stage 1. :class:`ModelConfig`
and :class:`GenerationConfig` record the fixed project choices (CLAUDE.md §2,
§8) so they are versioned from the start; nothing loads a model yet.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

CONFIG_SCHEMA_VERSION = "1"

DEFAULT_IGNORE_DIR_NAMES: tuple[str, ...] = (
    ".git",
    ".hg",
    ".svn",
    ".bzr",
    "__pycache__",
    ".venv",
    "venv",
    ".tox",
    ".nox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".pytype",
    ".hypothesis",
    ".ipynb_checkpoints",
    ".eggs",
    ".idea",
    ".vscode",
    "node_modules",
    "site-packages",
    "dist-packages",
    "build",
    "dist",
)

DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    "*.egg-info/",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
)

# Files that commonly hold credentials. They are never read, hashed, or
# offered to model context; they are only listed as skipped.
DEFAULT_SECRET_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.keystore",
    "*.jks",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    ".netrc",
    ".pypirc",
    ".npmrc",
    "kaggle.json",
    "credentials.json",
    "secrets.*",
)


class ConfigError(ValueError):
    """Raised for invalid configuration values or unknown keys."""


@dataclass(frozen=True)
class ScannerConfig:
    """Repository scanner settings (Stage 1).

    Pattern semantics (gitignore-like, matched case-sensitively with
    :func:`fnmatch.fnmatchcase` on POSIX relative paths):

    * A pattern without ``/`` matches the entry's base name at any depth.
    * A pattern containing ``/`` matches the full repository-relative path.
      ``*`` may cross ``/`` boundaries.
    * A trailing ``/`` restricts the pattern to directories.
    """

    ignore_dir_names: tuple[str, ...] = DEFAULT_IGNORE_DIR_NAMES
    ignore_patterns: tuple[str, ...] = DEFAULT_IGNORE_PATTERNS
    extra_ignore_patterns: tuple[str, ...] = ()
    secret_patterns: tuple[str, ...] = DEFAULT_SECRET_PATTERNS
    detect_virtualenvs: bool = True
    python_extensions: tuple[str, ...] = (".py", ".pyi")
    test_dir_names: tuple[str, ...] = ("tests", "test", "testing")
    extra_source_roots: tuple[str, ...] = ()
    auto_detect_src_layout: bool = True
    max_files: int = 20_000
    max_file_size_bytes: int = 2_000_000
    max_depth: int = 64
    max_scan_seconds: float = 120.0

    def __post_init__(self) -> None:
        if self.max_files <= 0:
            raise ConfigError("scanner.max_files must be > 0")
        if self.max_file_size_bytes <= 0:
            raise ConfigError("scanner.max_file_size_bytes must be > 0")
        if self.max_depth <= 0:
            raise ConfigError("scanner.max_depth must be > 0")
        if self.max_scan_seconds <= 0:
            raise ConfigError("scanner.max_scan_seconds must be > 0")
        for ext in self.python_extensions:
            if not ext.startswith("."):
                raise ConfigError(f"scanner.python_extensions entry {ext!r} must start with '.'")
        for root in self.extra_source_roots:
            if root.startswith("/") or ".." in root.replace("\\", "/").split("/"):
                raise ConfigError(
                    f"scanner.extra_source_roots entry {root!r} must be a relative path inside the repository"
                )

    @property
    def all_ignore_patterns(self) -> tuple[str, ...]:
        return self.ignore_patterns + self.extra_ignore_patterns


@dataclass(frozen=True)
class AstConfig:
    """AST extraction settings (Stage 2).

    ``max_expression_chars`` bounds every stored expression text (annotations,
    defaults, call callees, values); longer text is cut and suffixed with
    ``...[truncated]``.
    """

    max_ast_nodes: int = 200_000
    max_file_seconds: float = 10.0
    max_total_seconds: float = 600.0
    max_expression_chars: int = 200
    max_docstring_chars: int = 4_000
    record_calls: bool = True

    def __post_init__(self) -> None:
        for name in ("max_ast_nodes", "max_expression_chars", "max_docstring_chars"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"ast.{name} must be > 0")
        for name in ("max_file_seconds", "max_total_seconds"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"ast.{name} must be > 0")


@dataclass(frozen=True)
class ResolutionConfig:
    """Symbol/import resolution and graph settings (Stage 3)."""

    max_reexport_depth: int = 32
    max_mro_depth: int = 32
    include_external_in_graphs: bool = True
    order_exclude_evidence: tuple[str, ...] = ("type_checking_only", "lazy")
    """Module-graph edges carrying any of these evidence tags do not constrain
    the translation dependency order (they stay in the graph). Allowed:
    ``type_checking_only``, ``lazy``, ``conditional``, ``import_fallback``.
    Default excludes function-level (``lazy``) imports: they are needed only
    by function bodies, not by module-level declarations."""

    def __post_init__(self) -> None:
        allowed = {"type_checking_only", "lazy", "conditional", "import_fallback"}
        bad = sorted(set(self.order_exclude_evidence) - allowed)
        if bad:
            raise ConfigError(f"resolution.order_exclude_evidence: unknown tag(s) {bad}; allowed {sorted(allowed)}")
        if self.max_reexport_depth <= 0:
            raise ConfigError("resolution.max_reexport_depth must be > 0")
        if self.max_mro_depth <= 0:
            raise ConfigError("resolution.max_mro_depth must be > 0")


@dataclass(frozen=True)
class ContextConfig:
    """Project-context selection for one translation unit (Stage 5).

    ``chars_per_token`` drives the default *approximate* token counter used
    when no model tokenizer is available locally; 3.0 is deliberately
    conservative for code (it over-estimates tokens). Stage 6 should plug in
    the real Qwen tokenizer and record which counter was used.
    """

    max_tokens: int = 16000
    """Initial default budget for translation prompts (Stage 7). Loaded
    project configurations may not exceed ``experimental_max_tokens``."""
    experimental_max_tokens: int = 32000
    """Experimental ceiling for ``max_tokens`` and every ``budget_ladder``
    entry, enforced by :class:`ProjectConfig` (standalone ``ContextConfig``
    objects used for analysis are not capped). 32K + generation must still
    fit ``model.context_window``."""
    tokenizer: str = "approximate"
    """``approximate`` (dependency-free character estimate, labelled inexact)
    or ``qwen`` (exact tokenizer of ``model.model_id`` at the pinned
    revision; needs ``pip install -e .[tokenizer]``; never falls back)."""
    budget_ladder: tuple[int, ...] = (8000, 16000, 32000)
    """Candidate budgets used for ``context_budget_exceeded`` suggestions and
    the Stage 6 budget experiment."""
    chars_per_token: float = 3.0
    dependency_depth: int = 2
    include_dependants: bool = True
    max_dependants: int = 20
    include_test_modules: bool = False
    include_private_symbols: bool = False
    include_docstrings: bool = True
    include_project_overview: bool = True
    target_language: str = "C++17"
    conventions: str = ""
    """Target-language project conventions (configured text, not analysis)."""
    redaction_patterns: tuple[str, ...] = ()
    """Extra regular expressions whose matches are replaced before any text
    enters the context (in addition to the built-in secret patterns)."""

    def __post_init__(self) -> None:
        import re

        if self.max_tokens <= 0:
            raise ConfigError("context.max_tokens must be > 0")
        if self.experimental_max_tokens <= 0:
            raise ConfigError("context.experimental_max_tokens must be > 0")
        if self.tokenizer not in ("approximate", "qwen"):
            raise ConfigError("context.tokenizer must be 'approximate' or 'qwen'")
        if not self.budget_ladder or any(b <= 0 for b in self.budget_ladder) or list(self.budget_ladder) != sorted(set(self.budget_ladder)):
            raise ConfigError("context.budget_ladder must be strictly increasing positive integers")
        if self.chars_per_token <= 0:
            raise ConfigError("context.chars_per_token must be > 0")
        if self.dependency_depth < 1:
            raise ConfigError("context.dependency_depth must be >= 1")
        if self.max_dependants < 0:
            raise ConfigError("context.max_dependants must be >= 0")
        for p in self.redaction_patterns:
            try:
                re.compile(p)
            except re.error as exc:
                raise ConfigError(f"context.redaction_patterns: invalid regex {p!r}: {exc}") from exc


_ALLOWED_COMPUTE_DTYPES = ("float16", "float32")


@dataclass(frozen=True)
class ModelConfig:
    """Fixed model choice (loaded by the Stage 7 Qwen provider on Kaggle)."""

    model_id: str = "Qwen/Qwen3-8B"
    revision: str | None = "b968826d9c46dd6066d109eabc6255188de91218"
    """Pinned Hugging Face commit (verified 2026-12-01: Apache-2.0, not gated)."""
    tokenizer_revision: str | None = None
    context_window: int = 40960
    """Maximum prompt + generated tokens per sequence. ``max_position_embeddings``
    in ``config.json`` at the pinned revision is 40960 (verified 2026-12-02;
    no ``rope_scaling``/YaRN configured)."""
    device: int = 0
    """CUDA device index for single-GPU 4-bit inference (CLAUDE.md §7: start on
    GPU 0; no device_map="auto", no sharding)."""
    attn_implementation: str = "sdpa"
    """``sdpa`` or ``eager``. FlashAttention-2 does not support the T4 (sm_75)."""
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    # T4 has no BF16 support; FP16 compute is the project default.
    compute_dtype: str = "float16"
    enable_thinking: bool = False
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ConfigError("model.model_id must not be empty")
        if self.compute_dtype not in _ALLOWED_COMPUTE_DTYPES:
            raise ConfigError(
                f"model.compute_dtype must be one of {_ALLOWED_COMPUTE_DTYPES} "
                "(Tesla T4 does not support bfloat16)"
            )
        if self.bnb_4bit_quant_type not in ("nf4", "fp4"):
            raise ConfigError("model.bnb_4bit_quant_type must be 'nf4' or 'fp4'")
        if self.context_window <= 0:
            raise ConfigError("model.context_window must be > 0")
        if self.device < 0:
            raise ConfigError("model.device must be >= 0")
        if self.attn_implementation not in ("sdpa", "eager"):
            raise ConfigError("model.attn_implementation must be 'sdpa' or 'eager' (no FlashAttention-2 on T4)")


@dataclass(frozen=True)
class GenerationConfig:
    """Decoding settings (Stage 7). Deterministic greedy decoding by default.

    The model's own ``generation_config.json`` (sampling, T=0.6, top_k=20) is
    deliberately *not* inherited; the provider builds generation settings from
    this section only and records them."""

    do_sample: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    """0 disables top-k (only used when ``do_sample``)."""
    max_new_tokens: int = 4096
    seed: int = 0
    prompt_version: str = "unset"
    """``unset`` = use the prompt version implemented in
    :mod:`projecttrans_rl.translator.prompts`; any other value must equal it
    (guards against silently running a different prompt than configured)."""

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ConfigError("generation.temperature must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ConfigError("generation.top_p must be in (0, 1]")
        if self.max_new_tokens <= 0:
            raise ConfigError("generation.max_new_tokens must be > 0")
        if self.top_k < 0:
            raise ConfigError("generation.top_k must be >= 0")
        if self.do_sample and self.temperature <= 0:
            raise ConfigError("generation.temperature must be > 0 when do_sample is true")


_CONDITIONS = ("source_only", "manifest", "project_context")


@dataclass(frozen=True)
class TranslationConfig:
    """Baseline translation settings (Stage 7)."""

    condition: str = "project_context"
    """Context condition: ``source_only`` (A), ``manifest`` (B) or
    ``project_context`` (C). See :mod:`projecttrans_rl.translator.prompts`."""
    max_attempts: int = 2
    """Total attempts per module. Retries happen only for recoverable output
    format errors, never for truncation, budget or provider errors."""
    max_file_bytes: int = 262_144
    """Upper bound per generated file (UTF-8 bytes); larger output is rejected."""
    max_response_chars: int = 600_000
    include_dir: str = "include"
    source_dir: str = "src"
    header_extension: str = ".hpp"
    source_extension: str = ".cpp"
    translate_empty_modules: bool = False
    """Whitespace/comment-only modules are skipped (recorded) by default."""
    save_prompts: bool = True
    """Store the exact messages sent to the provider next to the results."""

    def __post_init__(self) -> None:
        import re

        if self.condition not in _CONDITIONS:
            raise ConfigError(f"translation.condition must be one of {_CONDITIONS}")
        if not 1 <= self.max_attempts <= 5:
            raise ConfigError("translation.max_attempts must be in [1, 5]")
        if self.max_file_bytes <= 0 or self.max_response_chars <= 0:
            raise ConfigError("translation size limits must be > 0")
        for name in ("include_dir", "source_dir"):
            v = getattr(self, name)
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", v) or v in (".", ".."):
                raise ConfigError(f"translation.{name} must be a single safe directory name")
        if self.include_dir == self.source_dir:
            raise ConfigError("translation.include_dir and translation.source_dir must differ")
        for name in ("header_extension", "source_extension"):
            if not re.fullmatch(r"\.[A-Za-z0-9]+", getattr(self, name)):
                raise ConfigError(f"translation.{name} must look like '.hpp' / '.cpp'")


@dataclass(frozen=True)
class EvaluatorConfig:
    """Stage 8 evaluator: sandbox, C++17 toolchain, limits and comparison.

    Generated C++ (and the original Python project) only ever run inside a
    verified sandbox. ``sandbox = "disabled"`` refuses every build and run.
    """

    sandbox: str = "auto"
    """``auto`` (first verified of docker, podman, bubblewrap), ``docker``,
    ``podman``, ``bubblewrap`` or ``disabled``."""
    container_image: str = "gcc:13"
    """Image for docker/podman (GCC 13; must also provide ``python3`` for
    differential tests). Recorded with its image ID at run time."""
    compiler: str = "g++"
    min_gcc_major: int = 13
    cxx_standard: str = "c++17"
    warning_flags: tuple[str, ...] = ("-Wall", "-Wextra", "-pedantic")
    extra_flags: tuple[str, ...] = ("-O0",)
    """Never used to silence warnings (``-w``/``-Wno-*`` are rejected)."""
    build_mode: str = "auto"
    """``auto`` (executable if the project defines ``main``, else library),
    ``library`` or ``executable``."""
    python_executable: str = "python3"
    compile_timeout_seconds: float = 120.0
    run_timeout_seconds: float = 10.0
    compile_memory_mb: int = 2048
    run_memory_mb: int = 512
    compile_max_processes: int = 32
    run_max_processes: int = 16
    max_output_bytes: int = 262_144
    """Per stream (stdout, stderr) per sandboxed command; exceeding it kills the command."""
    max_written_file_mb: int = 256
    tmpfs_mb: int = 256
    max_input_files: int = 5000
    max_input_file_bytes: int = 4 * 1024 * 1024
    max_input_total_bytes: int = 128 * 1024 * 1024
    float_rel_tol: float = 1e-9
    float_abs_tol: float = 1e-12
    int_float_equivalent: bool = True
    """Python ``int`` vs C++ floating result: compare numerically (noted)."""
    exception_match: str = "mapped"
    """``mapped`` (Python exception class must map to the C++ exception type)
    or ``any`` (any exception on both sides matches)."""

    def __post_init__(self) -> None:
        if self.sandbox not in ("auto", "docker", "podman", "bubblewrap", "disabled"):
            raise ConfigError("evaluator.sandbox must be auto, docker, podman, bubblewrap or disabled")
        if self.min_gcc_major < 1:
            raise ConfigError("evaluator.min_gcc_major must be >= 1")
        if self.cxx_standard != "c++17":
            raise ConfigError("evaluator.cxx_standard is fixed to c++17 (target language)")
        for flag in (*self.warning_flags, *self.extra_flags):
            if not flag.startswith("-") or flag == "-w" or flag.startswith("-Wno-") or flag.startswith("-std="):
                raise ConfigError(f"evaluator flag {flag!r} not allowed (no warning suppression; std is fixed)")
        if self.build_mode not in ("auto", "library", "executable"):
            raise ConfigError("evaluator.build_mode must be auto, library or executable")
        if self.exception_match not in ("mapped", "any"):
            raise ConfigError("evaluator.exception_match must be mapped or any")
        for name in ("compile_timeout_seconds", "run_timeout_seconds", "float_rel_tol", "float_abs_tol"):
            if getattr(self, name) < 0 or (name.endswith("seconds") and getattr(self, name) == 0):
                raise ConfigError(f"evaluator.{name} must be > 0")
        for name in ("compile_memory_mb", "run_memory_mb", "compile_max_processes", "run_max_processes",
                     "max_output_bytes", "max_written_file_mb", "tmpfs_mb", "max_input_files",
                     "max_input_file_bytes", "max_input_total_bytes"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"evaluator.{name} must be > 0")


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration."""

    schema_version: str = CONFIG_SCHEMA_VERSION
    scanner: ScannerConfig = field(default_factory=ScannerConfig)
    ast: AstConfig = field(default_factory=AstConfig)
    resolution: ResolutionConfig = field(default_factory=ResolutionConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    evaluator: EvaluatorConfig = field(default_factory=EvaluatorConfig)

    def __post_init__(self) -> None:
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ConfigError(
                f"Unsupported config schema_version {self.schema_version!r}; "
                f"expected {CONFIG_SCHEMA_VERSION!r}"
            )
        ctx = self.context
        if ctx.max_tokens > ctx.experimental_max_tokens:
            raise ConfigError(
                f"context.max_tokens={ctx.max_tokens} exceeds context.experimental_max_tokens="
                f"{ctx.experimental_max_tokens} (16K is the default; 32K is the experimental maximum)"
            )
        if max(ctx.budget_ladder) > ctx.experimental_max_tokens:
            raise ConfigError("every context.budget_ladder entry must be <= context.experimental_max_tokens")
        need = ctx.max_tokens + self.generation.max_new_tokens
        if need > self.model.context_window:
            raise ConfigError(
                f"context.max_tokens ({ctx.max_tokens}) + generation.max_new_tokens "
                f"({self.generation.max_new_tokens}) = {need} exceeds model.context_window "
                f"({self.model.context_window}); instructions need room too"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        """Stable SHA-256 of the canonical JSON form (for experiment manifests)."""
        return config_fingerprint(self.to_dict())


def config_fingerprint(data: dict[str, Any]) -> str:
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), default=list)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
