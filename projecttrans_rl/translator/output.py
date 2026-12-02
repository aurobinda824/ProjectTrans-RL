"""Structured translation output: format, parsing and validation (Stage 7).

The model answers in a delimited format instead of pure JSON so that C++
code never has to be JSON-escaped (a frequent source of invalid output)::

    === METADATA ===
    {"schema_version": "1", "action": "TRANSLATE_MODULE", ...}
    === HEADER ===
    <C++17 header>
    === SOURCE ===
    <C++17 source>
    === END ===

The response never carries file paths; the orchestrator assigns them.

:func:`parse_translation_output` returns either a validated
:class:`TranslationAction` or a :class:`FormatError` whose ``recoverable``
flag says whether one retry with an error note is allowed. These checks are
*format and schema* validation only: nothing here compiles or runs code.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = [
    "ACTION_TRANSLATE_MODULE",
    "CONFIDENCE_LEVELS",
    "MARKERS",
    "OUTPUT_SCHEMA_VERSION",
    "FormatError",
    "ParseOutcome",
    "SymbolMapping",
    "TranslationAction",
    "UnsupportedFeature",
    "parse_translation_output",
]

OUTPUT_SCHEMA_VERSION = "1"
ACTION_TRANSLATE_MODULE = "TRANSLATE_MODULE"
CONFIDENCE_LEVELS = ("low", "medium", "high")
MARKERS = ("METADATA", "HEADER", "SOURCE", "END")
_MARKER = re.compile(r"^[ \t]*===[ \t]*([A-Z_]+)[ \t]*===[ \t]*$", re.MULTILINE)
_THINK = re.compile(r"\A\s*<think>(.*?)</think>", re.DOTALL)
_FENCE = re.compile(r"\A\s*```[A-Za-z0-9_+-]*[ \t]*\n(.*?)\n?[ \t]*```\s*\Z", re.DOTALL)
_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*([<"])([^>"]*)[>"]', re.MULTILINE)
_BAD_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REQUIRED_KEYS = {
    "schema_version": str,
    "action": str,
    "module_id": str,
    "public_symbols": list,
    "dependencies_used": list,
    "unsupported_features": list,
    "assumptions": list,
    "confidence": str,
}


@dataclass(frozen=True)
class SymbolMapping:
    python: str
    cpp: str


@dataclass(frozen=True)
class UnsupportedFeature:
    construct: str
    reason: str
    python_lines: str = ""


@dataclass(frozen=True)
class TranslationAction:
    """A validated ``TRANSLATE_MODULE`` action (full-file replacement)."""

    schema_version: str
    action: str
    module_id: str
    header: str
    source: str
    public_symbols: tuple[SymbolMapping, ...]
    dependencies_used: tuple[str, ...]
    unsupported_features: tuple[UnsupportedFeature, ...]
    assumptions: tuple[str, ...]
    confidence: str
    warnings: tuple[str, ...] = ()
    """Tolerated deviations (stripped code fences, text outside markers,
    unknown metadata keys, missing ``#pragma once``...)."""

    def metadata_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("header")
        d.pop("source")
        return d


@dataclass(frozen=True)
class FormatError:
    code: str
    message: str
    recoverable: bool


@dataclass(frozen=True)
class ParseOutcome:
    action: TranslationAction | None
    error: FormatError | None
    thinking_chars: int = 0
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return self.action is not None


def _fail(code: str, message: str, recoverable: bool = True, thinking: int = 0) -> ParseOutcome:
    return ParseOutcome(None, FormatError(code, message, recoverable), thinking)


def _strip_fence(code: str, label: str, warnings: list[str]) -> str:
    m = _FENCE.match(code)
    if m:
        warnings.append(f"stripped_code_fence:{label}")
        return m.group(1)
    return code


def _str_list(value: list, key: str) -> tuple[str, ...]:
    if not all(isinstance(v, str) for v in value):
        raise ValueError(f"metadata.{key} must be a list of strings")
    return tuple(value)


def _check_includes(code: str, label: str) -> str | None:
    for m in _INCLUDE.finditer(code):
        target = m.group(2).strip()
        if target.startswith("/") or "\\" in target or ".." in target.split("/") or re.match(r"^[A-Za-z]:", target):
            return f"{label} includes {target!r}: absolute paths and '..' are not allowed"
    return None


def parse_translation_output(
    text: str,
    *,
    expected_module_id: str,
    own_include_path: str | None = None,
    max_file_bytes: int = 262_144,
    max_response_chars: int = 600_000,
) -> ParseOutcome:
    """Parse and validate one model response.

    Error codes (``recoverable`` in parentheses): ``empty_response`` (yes),
    ``response_too_large`` (no), ``unterminated_thinking`` (no),
    ``missing_marker`` / ``duplicate_marker`` / ``marker_order`` /
    ``unknown_marker`` (yes), ``invalid_metadata_json`` (yes),
    ``invalid_metadata`` (yes), ``schema_version_mismatch`` (yes),
    ``unknown_action`` (yes), ``module_id_mismatch`` (yes), ``empty_file``
    (yes), ``file_too_large`` (no), ``invalid_characters`` (yes),
    ``unsafe_include`` (yes).
    """
    if len(text) > max_response_chars:
        return _fail("response_too_large", f"response has {len(text)} chars > {max_response_chars}", False)
    thinking = 0
    body = text
    m = _THINK.match(body)
    if m:
        thinking = len(m.group(1))
        body = body[m.end():]
    elif body.lstrip().startswith("<think>"):
        return _fail("unterminated_thinking", "response starts a <think> block that never closes", False)
    if not body.strip():
        return _fail("empty_response", "no output after removing the thinking block", True, thinking)

    found = [(mm.group(1), mm.start(), mm.end()) for mm in _MARKER.finditer(body)]
    names = [f[0] for f in found]
    unknown = sorted({n for n in names if n not in MARKERS})
    if unknown:
        return _fail("unknown_marker", f"unknown section marker(s) {unknown}; use only {list(MARKERS)}", True, thinking)
    for name in MARKERS:
        if names.count(name) == 0:
            return _fail("missing_marker", f"missing '=== {name} ===' line", True, thinking)
        if names.count(name) > 1:
            return _fail("duplicate_marker", f"'=== {name} ===' appears {names.count(name)} times", True, thinking)
    if names != list(MARKERS):
        return _fail("marker_order", f"markers must appear in order {list(MARKERS)}, got {names}", True, thinking)

    warnings: list[str] = []
    if body[: found[0][1]].strip():
        warnings.append("text_before_metadata")
    if body[found[3][2]:].strip():
        warnings.append("text_after_end")
    meta_text = body[found[0][2]: found[1][1]].strip()
    header = body[found[1][2]: found[2][1]].strip("\n")
    source = body[found[2][2]: found[3][1]].strip("\n")

    meta_text = _strip_fence(meta_text, "metadata", warnings).strip()
    try:
        meta = json.loads(meta_text)
    except json.JSONDecodeError as exc:
        return _fail("invalid_metadata_json", f"metadata is not valid JSON: {exc}", True, thinking)
    if not isinstance(meta, dict):
        return _fail("invalid_metadata", "metadata must be a JSON object", True, thinking)
    missing = sorted(k for k in _REQUIRED_KEYS if k not in meta)
    if missing:
        return _fail("invalid_metadata", f"metadata is missing key(s) {missing}", True, thinking)
    for key, typ in _REQUIRED_KEYS.items():
        if not isinstance(meta[key], typ):
            return _fail("invalid_metadata", f"metadata.{key} must be a {typ.__name__}", True, thinking)
    extra = sorted(set(meta) - set(_REQUIRED_KEYS))
    if extra:
        warnings.append("unknown_metadata_keys:" + ",".join(extra))
    if meta["schema_version"] != OUTPUT_SCHEMA_VERSION:
        return _fail("schema_version_mismatch",
                     f"schema_version must be {OUTPUT_SCHEMA_VERSION!r}, got {meta['schema_version']!r}", True, thinking)
    if meta["action"] != ACTION_TRANSLATE_MODULE:
        return _fail("unknown_action", f"action must be {ACTION_TRANSLATE_MODULE!r}, got {meta['action']!r}", True, thinking)
    if meta["module_id"] != expected_module_id:
        return _fail("module_id_mismatch",
                     f"module_id must be {expected_module_id!r}, got {meta['module_id']!r}", True, thinking)
    if meta["confidence"] not in CONFIDENCE_LEVELS:
        return _fail("invalid_metadata", f"metadata.confidence must be one of {list(CONFIDENCE_LEVELS)}", True, thinking)
    try:
        symbols = []
        for s in meta["public_symbols"]:
            if not (isinstance(s, dict) and isinstance(s.get("python"), str) and isinstance(s.get("cpp"), str)):
                raise ValueError('metadata.public_symbols entries must be {"python": str, "cpp": str}')
            symbols.append(SymbolMapping(s["python"], s["cpp"]))
        unsupported = []
        for u in meta["unsupported_features"]:
            if not (isinstance(u, dict) and isinstance(u.get("construct"), str) and isinstance(u.get("reason"), str)):
                raise ValueError('metadata.unsupported_features entries must be {"construct": str, "reason": str}')
            lines = u.get("python_lines", "")
            unsupported.append(UnsupportedFeature(u["construct"], u["reason"], lines if isinstance(lines, str) else str(lines)))
        deps = _str_list(meta["dependencies_used"], "dependencies_used")
        assumptions = _str_list(meta["assumptions"], "assumptions")
    except ValueError as exc:
        return _fail("invalid_metadata", str(exc), True, thinking)

    header = _strip_fence(header, "header", warnings)
    source = _strip_fence(source, "source", warnings)
    for label, code in (("header", header), ("source", source)):
        if not code.strip():
            return _fail("empty_file", f"the {label} section is empty", True, thinking)
        size = len(code.encode("utf-8"))
        if size > max_file_bytes:
            return _fail("file_too_large", f"{label} has {size} bytes > {max_file_bytes}", False, thinking)
        if _BAD_CHARS.search(code):
            return _fail("invalid_characters", f"{label} contains NUL or control characters", True, thinking)
        problem = _check_includes(code, label)
        if problem:
            return _fail("unsafe_include", problem, True, thinking)
    if not re.search(r"^[ \t]*#[ \t]*pragma[ \t]+once\b", header, re.MULTILINE) and \
            not re.search(r"^[ \t]*#[ \t]*ifndef\b", header, re.MULTILINE):
        warnings.append("header_without_include_guard")
    if own_include_path and own_include_path not in {m.group(2).strip() for m in _INCLUDE.finditer(source)}:
        warnings.append("source_does_not_include_own_header")

    action = TranslationAction(
        schema_version=meta["schema_version"],
        action=meta["action"],
        module_id=meta["module_id"],
        header=header.rstrip() + "\n",
        source=source.rstrip() + "\n",
        public_symbols=tuple(symbols),
        dependencies_used=deps,
        unsupported_features=tuple(unsupported),
        assumptions=assumptions,
        confidence=meta["confidence"],
        warnings=tuple(warnings),
    )
    return ParseOutcome(action, None, thinking, tuple(warnings))
