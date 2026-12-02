"""Differential testing: original Python vs translated C++ (Stage 8).

Test cases use a small, language-independent JSON representation
(:data:`CASES_SCHEMA_VERSION`). A case is a sequence of ``setup`` bindings,
one ``expr`` whose value (or exception) is compared, optional ``observe``
expressions evaluated afterwards (observable state), and options. The
expected behaviour is **never written by hand**: it is whatever the
original Python code does when the case runs in the sandbox.

Expression forms (JSON objects with one key, plus operands)::

    1, 2.5, "text", true           literals (JSON 2.0 stays a float)
    {"list": [e, ...]}             Python list   / std::vector{...} (CTAD, non-empty)
    {"var": "name"}                a setup binding
    {"ref":  {"module": "pkg.mod", "name": "X"}}             module attribute
    {"call": {"module": "pkg.mod", "name": "f"}, "args": []}  function call / construction
    {"method": "m", "on": e, "args": []}                     e.m(...)
    {"attr": "a", "on": e}                                   e.a (C++: public member)
    {"binop": "+", "left": e, "right": e}                    operators (+ - * / // % == != < <= > >=)
    {"len": e}                     len(e) / e.size()
    {"list_of": e}                 list(e) / e (C++ must return a container)
    {"index": e, "at": i}          e[i]

C++ names follow the Stage 7 layout: module ``pkg.mod`` lives in namespace
``pkg::mod`` (from ``MIGRATION_MAP.json`` when present) and its header is
``pkg/mod.hpp``. A case that cannot be mapped reliably is marked
``unsupported`` (with a reason) instead of guessing; ``None`` arguments,
empty lists and ``//``/``%`` (different semantics for negatives) are
rejected automatically.

Comparison (configurable tolerances): floats with ``math.isclose``; Python
``int`` vs C++ floating values numerically when ``int_float_equivalent``
(noted); lists element-wise; exceptions by type through
:data:`EXCEPTION_MAP` (or any exception with ``exception_match = "any"``);
``stdout`` only when the case sets ``compare_stdout`` (C++ side captures
``std::cout`` only). Objects without a value representation are
``unsupported_result``.

Process isolation (protocol :data:`PROTOCOL`): the trusted evaluator writes a
read-only ``request.json`` per case and runs one sandboxed process per case
(the C++ *driver*, i.e. generated ``main`` + translated code, or the Python
reference runner). The child writes exactly one JSON line to
``response.jsonl`` in its private scratch directory. The evaluator opens it
without following symlinks, checks size, schema, protocol, case id and nonce,
and does the comparison itself. The child never receives the reference
outcome, cannot write anywhere else, and cannot modify evaluator records.
The driver itself is untrusted because it shares its process with the
translated code: a translation could still make the driver report wrong
values, but only by computing them, never by reading expected results.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config.schema import EvaluatorConfig
from ..environment.workspace import CPP_KEYWORDS
from .compiler import OUT, compile_limits, parse_diagnostics, run_limits
from .sandbox import Mount

__all__ = [
    "CASES_SCHEMA_VERSION",
    "CaseResult",
    "DifferentialCase",
    "EXCEPTION_MAP",
    "Unsupported",
    "compare_outcomes",
    "generate_harness",
    "load_cases",
    "run_cpp_cases",
    "run_python_reference",
    "summarize_cases",
]

CASES_SCHEMA_VERSION = "1"
PROTOCOL = "pt-diff-1"
"""Request/response protocol between the trusted evaluator and sandboxed case processes."""
_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_CPP_BINOPS = {"+", "-", "*", "/", "==", "!=", "<", "<=", ">", ">="}

EXCEPTION_MAP: dict[str, tuple[str, ...]] = {
    "ValueError": ("std::invalid_argument", "std::domain_error", "std::out_of_range", "std::range_error"),
    "TypeError": ("std::invalid_argument",),
    "IndexError": ("std::out_of_range",),
    "KeyError": ("std::out_of_range",),
    "ZeroDivisionError": ("std::domain_error", "std::overflow_error", "std::runtime_error",
                          "std::invalid_argument"),
    "OverflowError": ("std::overflow_error", "std::range_error"),
    "ArithmeticError": ("std::domain_error", "std::overflow_error", "std::underflow_error", "std::range_error"),
    "RuntimeError": ("std::runtime_error",),
    "NotImplementedError": ("std::logic_error", "std::runtime_error"),
    "MemoryError": ("std::bad_alloc",),
}
"""Python exception -> acceptable C++ exception types (most-derived type
caught by the harness)."""

CASE_STATUSES = ("pass", "fail", "cpp_build_error", "cpp_crash", "cpp_timeout", "cpp_output_limit",
                 "cpp_protocol_error",
                 "unsupported", "reference_error", "not_run")


class Unsupported(Exception):
    """The case cannot be mapped to C++ reliably."""


@dataclass(frozen=True)
class DifferentialCase:
    id: str
    spec: dict[str, Any]

    @property
    def unsupported_reason(self) -> str | None:
        return self.spec.get("unsupported")


def load_cases(path: str | Path) -> tuple[list[DifferentialCase], dict[str, Any]]:
    """Load and validate a case file. Returns ``(cases, info)``; raises
    ``ValueError`` for malformed files."""
    raw = Path(path).read_bytes()
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"cases file is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != CASES_SCHEMA_VERSION:
        raise ValueError(f"cases file must have schema_version {CASES_SCHEMA_VERSION!r}")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases file needs a non-empty 'cases' list")
    seen: set[str] = set()
    out = []
    for c in cases:
        cid = c.get("id") if isinstance(c, dict) else None
        if not isinstance(cid, str) or not _ID_RE.match(cid) or cid in seen:
            raise ValueError(f"invalid or duplicate case id: {cid!r}")
        seen.add(cid)
        if "expr" not in c:
            raise ValueError(f"case {cid}: missing 'expr'")
        for step in c.get("setup", []):
            if not isinstance(step, dict) or not _IDENT_RE.match(str(step.get("let", ""))) or "value" not in step:
                raise ValueError(f"case {cid}: setup steps need 'let' (identifier) and 'value'")
        out.append(DifferentialCase(cid, c))
    info = {"schema_version": CASES_SCHEMA_VERSION, "project": data.get("project"), "cases": len(out),
            "sha256": hashlib.sha256(raw).hexdigest(), "description": data.get("description")}
    return out, info


# ---------------------------------------------------------------------------
# C++ harness generation
# ---------------------------------------------------------------------------

_EMIT_HPP = r"""// Generated by projecttrans_rl.evaluator.differential (trusted harness support code).
#pragma once
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <vector>

namespace pt_harness {
template <class T> struct is_vector : std::false_type {};
template <class T, class A> struct is_vector<std::vector<T, A>> : std::true_type {};
template <class T> struct is_optional : std::false_type {};
template <class T> struct is_optional<std::optional<T>> : std::true_type {};

inline std::string esc(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += static_cast<char>(c);
        }
    }
    return o + "\"";
}

inline std::string fnum(double v, const char* ctype) {
    std::string val;
    if (std::isnan(v)) val = "\"nan\"";
    else if (std::isinf(v)) val = v > 0 ? "\"inf\"" : "\"-inf\"";
    else { char b[64]; std::snprintf(b, sizeof b, "%.17g", v); val = b; }
    return std::string("{\"t\":\"float\",\"v\":") + val + ",\"ctype\":\"" + ctype + "\"}";
}

template <class T> std::string value(const T& v) {
    using U = std::decay_t<T>;
    if constexpr (std::is_same_v<U, bool>) return std::string("{\"t\":\"bool\",\"v\":") + (v ? "true" : "false") + "}";
    else if constexpr (std::is_same_v<U, char>) return "{\"t\":\"str\",\"v\":" + esc(std::string(1, v)) + "}";
    else if constexpr (std::is_integral_v<U>) return "{\"t\":\"int\",\"v\":" + std::to_string(v) + "}";
    else if constexpr (std::is_enum_v<U>) return "{\"t\":\"int\",\"v\":" + std::to_string(static_cast<long long>(v)) + "}";
    else if constexpr (std::is_same_v<U, float>) return fnum(static_cast<double>(v), "float");
    else if constexpr (std::is_same_v<U, double>) return fnum(v, "double");
    else if constexpr (std::is_same_v<U, long double>) return fnum(static_cast<double>(v), "long double");
    else if constexpr (std::is_same_v<U, std::string>) return "{\"t\":\"str\",\"v\":" + esc(v) + "}";
    else if constexpr (std::is_same_v<U, const char*> || std::is_same_v<U, char*>)
        return v ? "{\"t\":\"str\",\"v\":" + esc(v) + "}" : std::string("{\"t\":\"none\"}");
    else if constexpr (std::is_same_v<U, std::nullptr_t>) return "{\"t\":\"none\"}";
    else if constexpr (is_vector<U>::value) {
        std::string o = "{\"t\":\"list\",\"v\":[";
        bool first = true;
        for (const auto& e : v) { if (!first) o += ","; first = false; o += value(e); }
        return o + "]}";
    } else if constexpr (is_optional<U>::value) return v ? value(*v) : std::string("{\"t\":\"none\"}");
    else if constexpr (std::is_pointer_v<U>)
        return v ? std::string("{\"t\":\"object\",\"type\":\"pointer\"}") : std::string("{\"t\":\"none\"}");
    else return std::string("{\"t\":\"object\",\"type\":") + esc(typeid(U).name()) + "}";
}

inline std::string exc(const char* type, const char* what) {
    return std::string("{\"kind\":\"exception\",\"type\":\"") + type + "\",\"message\":" + esc(what ? what : "") + "}";
}
}  // namespace pt_harness
"""

_CATCHES = ("std::invalid_argument", "std::domain_error", "std::out_of_range", "std::length_error",
            "std::range_error", "std::overflow_error", "std::underflow_error", "std::logic_error",
            "std::runtime_error", "std::bad_alloc", "std::exception")


def cpp_namespace(module: str, namespaces: dict[str, str]) -> str:
    if module in namespaces:
        return namespaces[module]
    return "::".join(p + "_" if p in CPP_KEYWORDS else p for p in module.split("."))


def _literal(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return f"{v}LL" if abs(v) > 2**31 - 1 else str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            raise Unsupported("non-finite literal")
        r = repr(v)
        return r if any(ch in r for ch in ".eE") else r + ".0"
    if isinstance(v, str):
        return "std::string(" + json.dumps(v) + ")"
    if v is None:
        raise Unsupported("None argument: no reliable C++ mapping (nullptr / std::nullopt / default?)")
    raise Unsupported(f"literal of type {type(v).__name__}")


def cpp_expr(expr: Any, namespaces: dict[str, str], modules: set[str]) -> str:
    """C++ for one case expression; raises :class:`Unsupported`."""
    if expr is None or isinstance(expr, (bool, int, float, str)):
        return _literal(expr)
    if not isinstance(expr, dict) or not expr:
        raise Unsupported(f"bad expression {expr!r}")
    args = lambda key="args": ", ".join(cpp_expr(a, namespaces, modules) for a in expr.get(key, []))  # noqa: E731

    def qual(ref: dict[str, Any]) -> str:
        mod, name = ref.get("module", ""), ref.get("name", "")
        if not _MODULE_RE.match(mod) or not _IDENT_RE.match(name):
            raise Unsupported("bad module/name reference")
        modules.add(mod)
        return f"::{cpp_namespace(mod, namespaces)}::{name}"

    if "list" in expr:
        if not expr["list"]:
            raise Unsupported("empty list: element type unknown")
        return "std::vector{" + ", ".join(cpp_expr(e, namespaces, modules) for e in expr["list"]) + "}"
    if "var" in expr:
        if not _IDENT_RE.match(str(expr["var"])):
            raise Unsupported("bad variable name")
        return f"pt_{expr['var']}"
    if "ref" in expr:
        return qual(expr["ref"])
    if "call" in expr:
        return f"{qual(expr['call'])}({args()})"
    if "method" in expr:
        if not _IDENT_RE.match(str(expr["method"])) or expr["method"].startswith("__"):
            raise Unsupported(f"method {expr['method']!r} has no reliable C++ name")
        return f"({cpp_expr(expr['on'], namespaces, modules)}).{expr['method']}({args()})"
    if "attr" in expr:
        if not _IDENT_RE.match(str(expr["attr"])) or expr["attr"].startswith("__"):
            raise Unsupported(f"attribute {expr['attr']!r} has no reliable C++ name")
        return f"({cpp_expr(expr['on'], namespaces, modules)}).{expr['attr']}"
    if "binop" in expr:
        op = expr["binop"]
        if op not in _CPP_BINOPS:
            raise Unsupported(f"operator {op!r}: Python and C++ semantics differ (floor division / modulo sign)")
        return (f"({cpp_expr(expr['left'], namespaces, modules)}) {op} "
                f"({cpp_expr(expr['right'], namespaces, modules)})")
    if "len" in expr:
        return f"static_cast<long long>(({cpp_expr(expr['len'], namespaces, modules)}).size())"
    if "list_of" in expr:
        return cpp_expr(expr["list_of"], namespaces, modules)
    if "index" in expr:
        return f"({cpp_expr(expr['index'], namespaces, modules)})[{cpp_expr(expr['at'], namespaces, modules)}]"
    raise Unsupported(f"unknown expression form {sorted(expr)}")


def generate_harness(case: DifferentialCase, namespaces: dict[str, str], headers: dict[str, str]) -> str:
    """Complete C++17 harness source for ``case``. ``headers`` maps Python
    module names to include paths. Raises :class:`Unsupported`."""
    if case.unsupported_reason:
        raise Unsupported(case.unsupported_reason)
    if case.spec.get("compare_stdout") and case.spec.get("stdout_via") not in (None, "cout"):
        raise Unsupported("only std::cout output can be captured")
    modules: set[str] = set()
    setup = [f"        auto pt_{s['let']} = {cpp_expr(s['value'], namespaces, modules)};" for s in case.spec.get("setup", [])]
    main_expr = cpp_expr(case.spec["expr"], namespaces, modules)
    observe = [cpp_expr(e, namespaces, modules) for e in case.spec.get("observe", [])]
    includes = []
    for mod in sorted(modules):
        if mod not in headers:
            raise Unsupported(f"no translated header for module {mod}")
        includes.append(f'#include "{headers[mod]}"')
    obs_code = "\n".join(f"        pt_obs.push_back(pt_harness::value({o}));" for o in observe)
    catches = "\n".join(f"    }} catch (const {t}& e) {{\n        pt_result = pt_harness::exc(\"{t}\", e.what());"
                        for t in _CATCHES)
    return f"""// Differential-test harness for case {case.id} (generated; trusted).
{chr(10).join(includes)}
#include "pt_emit.hpp"
#include <cstdio>
#include <cstdlib>
#include <iostream>

static const char* const PT_CASE_ID = {json.dumps(case.id)};

static std::string pt_field(const std::string& text, const std::string& key) {{
    // The request is written by the trusted evaluator as compact JSON with plain string values.
    const std::string k = "\\"" + key + "\\":\\"";
    std::size_t a = text.find(k);
    if (a == std::string::npos) return "";
    a += k.size();
    std::size_t b = text.find('"', a);
    return b == std::string::npos ? "" : text.substr(a, b - a);
}}

int main() {{
    std::string pt_req;
    if (std::FILE* f = std::fopen("/work/req/request.json", "rb")) {{
        char buf[4096];
        std::size_t n = std::fread(buf, 1, sizeof buf, f);
        pt_req.assign(buf, n);
        std::fclose(f);
    }}
    const std::string pt_req_case = pt_field(pt_req, "case_id");
    const std::string pt_req_nonce = pt_field(pt_req, "nonce");
    std::ostringstream pt_capture;
    std::streambuf* pt_old = std::cout.rdbuf(pt_capture.rdbuf());
    std::string pt_result = "null";
    std::vector<std::string> pt_obs;
    const char* pt_stage = "setup";
    try {{
{chr(10).join(setup)}
        pt_stage = "expr";
        pt_result = std::string("{{\\"kind\\":\\"value\\",\\"value\\":") + pt_harness::value({main_expr}) + "}}";
{obs_code}
{catches}
    }} catch (...) {{
        pt_result = pt_harness::exc("unknown", "");
    }}
    std::cout.rdbuf(pt_old);
    std::string pt_line = std::string("{{\\"protocol\\":\\"{PROTOCOL}\\",\\"case_id\\":") + pt_harness::esc(pt_req_case)
        + ",\\"nonce\\":" + pt_harness::esc(pt_req_nonce) + ",\\"driver_case_id\\":" + pt_harness::esc(PT_CASE_ID)
        + ",\\"stage\\":\\"" + pt_stage + "\\",\\"result\\":" + pt_result + ",\\"observe\\":[";
    for (std::size_t i = 0; i < pt_obs.size(); ++i) pt_line += (i ? "," : "") + pt_obs[i];
    pt_line += "],\\"stdout\\":" + pt_harness::esc(pt_capture.str().substr(0, 65536)) + "}}\\n";
    std::FILE* pt_out = std::fopen("/work/out/response.jsonl", "wb");
    if (!pt_out) return 70;
    std::fwrite(pt_line.data(), 1, pt_line.size(), pt_out);
    std::fclose(pt_out);
    return 0;
}}
"""


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------


def _num(tagged: dict[str, Any]) -> float:
    return float(tagged["v"])  # numbers, or "nan" / "inf" / "-inf"


def compare_values(py: dict[str, Any], cpp: dict[str, Any], cfg: EvaluatorConfig, notes: list[str],
                   path: str = "value") -> str | None:
    """``None`` if equal, else a mismatch reason."""
    pt, ct = py.get("t"), cpp.get("t")
    if pt == "object" or ct == "object":
        return "unsupported_result"
    if pt == "float" or ct == "float":
        if {pt, ct} <= {"float", "int"} and (pt == ct or cfg.int_float_equivalent):
            if pt != ct:
                notes.append(f"{path}: Python {pt} vs C++ {ct} compared numerically")
            a, b = _num(py), _num(cpp)
            if math.isnan(a) and math.isnan(b):
                return None
            if math.isclose(a, b, rel_tol=cfg.float_rel_tol, abs_tol=cfg.float_abs_tol):
                return None
            if cpp.get("ctype") == "float":
                notes.append(f"{path}: C++ uses 32-bit float")
            return f"float_mismatch at {path}: python {a!r} vs c++ {b!r}"
        return f"type_mismatch at {path}: python {pt} vs c++ {ct}"
    if pt != ct:
        return f"type_mismatch at {path}: python {pt} vs c++ {ct}"
    if pt == "list":
        if len(py["v"]) != len(cpp["v"]):
            return f"length_mismatch at {path}: {len(py['v'])} vs {len(cpp['v'])}"
        for i, (a, b) in enumerate(zip(py["v"], cpp["v"])):
            r = compare_values(a, b, cfg, notes, f"{path}[{i}]")
            if r:
                return r
        return None
    if pt == "none":
        return None
    return None if py.get("v") == cpp.get("v") else f"value_mismatch at {path}: python {py.get('v')!r} vs c++ {cpp.get('v')!r}"


def compare_outcomes(py: dict[str, Any], cpp: dict[str, Any], case: DifferentialCase,
                     cfg: EvaluatorConfig) -> tuple[str, str | None, list[str]]:
    """``(status, reason, notes)`` comparing a Python and a C++ outcome."""
    notes: list[str] = []
    pr, cr = py.get("result") or {}, cpp.get("result") or {}
    if pr.get("kind") == "exception" or cr.get("kind") == "exception":
        if pr.get("kind") != cr.get("kind"):
            if pr.get("kind") == "exception":
                return "fail", f"missing_exception: python raised {pr.get('type')}, c++ returned a value", notes
            return "fail", f"unexpected_exception: c++ threw {cr.get('type')}, python returned a value", notes
        if cfg.exception_match == "any" or cr.get("type") in EXCEPTION_MAP.get(pr.get("type", ""), ()):
            notes.append(f"exception python {pr.get('type')} ~ c++ {cr.get('type')}")
            return "pass", None, notes
        return "fail", f"exception_mismatch: python {pr.get('type')} vs c++ {cr.get('type')}", notes
    reason = compare_values(pr.get("value", {}), cr.get("value", {}), cfg, notes)
    if reason == "unsupported_result":
        return "unsupported", "result has no comparable value representation (object)", notes
    if reason:
        return "fail", reason, notes
    pobs, cobs = py.get("observe", []), cpp.get("observe", [])
    if len(pobs) != len(cobs):
        return "fail", "observe_count_mismatch", notes
    for i, (a, b) in enumerate(zip(pobs, cobs)):
        r = compare_values(a, b, cfg, notes, f"observe[{i}]")
        if r == "unsupported_result":
            return "unsupported", f"observe[{i}] has no comparable value representation", notes
        if r:
            return "fail", r, notes
    if case.spec.get("compare_stdout") and py.get("stdout", "") != cpp.get("stdout", ""):
        return "fail", "stdout_mismatch", notes
    return "pass", None, notes


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------


@dataclass
class CaseResult:
    id: str
    status: str
    reason: str | None = None
    notes: list[str] = field(default_factory=list)
    python: dict[str, Any] | None = None
    cpp: dict[str, Any] | None = None
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_TAGS = {"none", "bool", "int", "float", "str", "list", "object"}
_RESPONSE_KEYS = {"protocol", "case_id", "nonce", "driver_case_id", "stage", "result", "observe", "stdout",
                  "python_version", "spec_error"}
MAX_RESPONSE_BYTES = 262_144


def _valid_tag(v: Any, depth: int = 0) -> bool:
    if depth > 32 or not isinstance(v, dict) or v.get("t") not in _TAGS:
        return False
    t = v["t"]
    if t == "list":
        return isinstance(v.get("v"), list) and len(v["v"]) <= 100_000 and all(_valid_tag(x, depth + 1) for x in v["v"])
    if t == "float":
        return isinstance(v.get("v"), (int, float)) or v.get("v") in ("nan", "inf", "-inf")
    if t == "int":
        return isinstance(v.get("v"), int) and not isinstance(v.get("v"), bool)
    if t == "bool":
        return isinstance(v.get("v"), bool)
    if t == "str":
        return isinstance(v.get("v"), str)
    return True


def write_request(directory: Path, case_id: str) -> dict[str, str]:
    """Trusted side: write ``request.json`` (read-only for the child)."""
    directory.mkdir(parents=True, exist_ok=False)
    req = {"protocol": PROTOCOL, "case_id": case_id, "nonce": secrets.token_hex(16)}
    (directory / "request.json").write_text(json.dumps(req, separators=(",", ":")), encoding="utf-8")
    return req


def read_response(scratch: Path, request: dict[str, str], *, driver: bool) -> tuple[dict[str, Any] | None, str | None]:
    """Trusted side: read and validate the child's ``response.jsonl``.

    The file lives in the child's writable scratch directory, so it is
    untrusted: it is opened with ``O_NOFOLLOW`` (a symlink planted by the
    child is refused), must be a regular file of at most
    :data:`MAX_RESPONSE_BYTES`, must contain exactly one JSON object line
    echoing the request's protocol, case id and nonce, and every value must
    match the tagged-value schema. Returns ``(data, None)`` or
    ``(None, reason)``.
    """
    path = scratch / "response.jsonl"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None, "no response written"
    except OSError as exc:
        return None, f"response is not a regular file ({exc.strerror})"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, "response is not a regular file"
        if st.st_size > MAX_RESPONSE_BYTES:
            return None, f"response larger than {MAX_RESPONSE_BYTES} bytes"
        raw = os.read(fd, MAX_RESPONSE_BYTES + 1)
    finally:
        os.close(fd)
    lines = [ln for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    if len(lines) != 1:
        return None, f"expected exactly one response line, got {len(lines)}"
    try:
        data = json.loads(lines[0])
    except ValueError:
        return None, "response is not valid JSON"
    if not isinstance(data, dict) or set(data) - _RESPONSE_KEYS:
        return None, "response has unexpected structure or keys"
    if (data.get("protocol"), data.get("case_id"), data.get("nonce")) != (PROTOCOL, request["case_id"],
                                                                         request["nonce"]):
        return None, "response does not echo the request (protocol, case id or nonce mismatch)"
    if driver and data.get("driver_case_id") != request["case_id"]:
        return None, "driver was built for a different case"
    if "spec_error" in data:
        return data, None
    if data.get("stage") not in ("setup", "expr"):
        return None, "invalid stage"
    res = data.get("result")
    if not isinstance(res, dict) or res.get("kind") not in ("value", "exception"):
        return None, "invalid result"
    if res["kind"] == "value" and not _valid_tag(res.get("value")):
        return None, "result value does not match the value schema"
    if res["kind"] == "exception" and not isinstance(res.get("type"), str):
        return None, "exception without type"
    if not isinstance(data.get("observe", []), list) or not all(_valid_tag(v) for v in data.get("observe", [])):
        return None, "observe values do not match the value schema"
    if not isinstance(data.get("stdout", ""), str):
        return None, "stdout must be a string"
    return data, None


def run_python_reference(sandbox: Any, cases: list[DifferentialCase], cases_path: Path, py_staged: Path,
                         work: Path, cfg: EvaluatorConfig) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run every supported case against the original Python project inside
    the sandbox (one process per case, same request/response protocol as the
    C++ drivers). Returns ``({case_id: outcome}, info)``; an outcome with a
    ``reference_error`` key could not produce a reference."""
    runner_dir = work / "runner"
    runner_dir.mkdir(parents=True)
    shutil.copyfile(Path(__file__).with_name("py_reference_runner.py"), runner_dir / "runner.py")
    shutil.copyfile(cases_path, runner_dir / "cases.json")
    lim = run_limits(cfg)
    ver = sandbox.run([cfg.python_executable, "--version"], mounts=[], workdir="/tmp", limits=lim)
    info = {"python_executable": cfg.python_executable, "available": ver.ok,
            "version": (ver.stdout + ver.stderr).strip() if ver.ok else None, "protocol": PROTOCOL,
            "isolation": "one sandboxed process per case; request read-only, response in a private scratch dir"}
    outcomes: dict[str, dict[str, Any]] = {}
    for i, case in enumerate(cases):
        if case.unsupported_reason:
            continue
        if not ver.ok:
            outcomes[case.id] = {"reference_error": f"python not available in the sandbox: {ver.stderr.strip()[:200]}"}
            continue
        req_dir, scratch = work / "requests" / f"c{i:04d}", work / "scratch" / f"c{i:04d}"
        req = write_request(req_dir, case.id)
        scratch.mkdir(parents=True)
        mounts = [Mount(py_staged, "/work/py"), Mount(runner_dir, "/work/runner"), Mount(req_dir, "/work/req"),
                  Mount(scratch, OUT, writable=True)]
        res = sandbox.run([cfg.python_executable, "-I", "-B", "/work/runner/runner.py", "/work/runner/cases.json",
                           "/work/req/request.json", "/work/py", f"{OUT}/response.jsonl"],
                          mounts=mounts, workdir=OUT, limits=lim)
        data, err = read_response(scratch, req, driver=False)
        if data is None:
            outcomes[case.id] = {"reference_error": f"python reference run {res.status}: {err}; "
                                                    f"{res.stderr.strip()[-300:]}"}
        elif "spec_error" in data:
            outcomes[case.id] = {"reference_error": f"case specification error: {data['spec_error']}"}
        elif data.get("stage") == "setup" and (data.get("result") or {}).get("kind") == "exception":
            outcomes[case.id] = {"reference_error": "python raised during setup: "
                                                    f"{data['result'].get('type')}: {data['result'].get('message')}"}
        else:
            outcomes[case.id] = data
    return outcomes, info


def run_cpp_cases(sandbox: Any, cases: list[DifferentialCase], reference: dict[str, dict[str, Any]],
                  staged_cpp: Path, build_dir: Path, project_include_dirs: list[str], namespaces: dict[str, str],
                  headers: dict[str, str], archive_ok: bool, compiler: str, flags: list[str],
                  cfg: EvaluatorConfig) -> list[CaseResult]:
    """Build one driver per case against ``libproject.a`` and run it in its
    own sandboxed process. The driver is untrusted (it shares its process
    with the translated code); it never sees the Python reference outcome and
    can only write its private scratch directory. The trusted evaluator
    validates its response and performs the comparison."""
    hdir = build_dir / "harness"
    hdir.mkdir(parents=True, exist_ok=True)
    (hdir / "pt_emit.hpp").write_text(_EMIT_HPP, encoding="utf-8")
    includes = [f"-I/work/src/{d}" if d != "." else "-I/work/src" for d in project_include_dirs]
    build_mounts = [Mount(staged_cpp, "/work/src"), Mount(build_dir, OUT, writable=True)]
    runs = build_dir.parent / "case_runs"
    results: list[CaseResult] = []
    for i, case in enumerate(cases):
        r = CaseResult(case.id, "not_run")
        results.append(r)
        if case.unsupported_reason:
            r.status, r.reason = "unsupported", case.unsupported_reason
            continue
        ref = reference.get(case.id)
        if ref is None or "reference_error" in ref:
            r.status, r.reason = "reference_error", (ref or {}).get("reference_error", "no reference outcome")
            continue
        r.python = {k: ref.get(k) for k in ("result", "observe", "stdout", "stage")}
        try:
            src = generate_harness(case, namespaces, headers)
        except Unsupported as exc:
            r.status, r.reason = "unsupported", str(exc)
            continue
        if not archive_ok:
            r.status, r.reason = "not_run", "no compiled project objects (libproject.a missing)"
            continue
        name = f"c{i:04d}"
        (hdir / f"{name}.cpp").write_text(src, encoding="utf-8")
        cmd = [compiler, *flags, *includes, f"-I{OUT}/harness", f"{OUT}/harness/{name}.cpp", f"{OUT}/libproject.a",
               "-o", f"{OUT}/harness/{name}"]
        b = sandbox.run(cmd, mounts=build_mounts, workdir=OUT, limits=compile_limits(cfg))
        (hdir / f"{name}.build.log").write_text("$ " + " ".join(b.argv) + f"\n# {b.status}\n{b.stdout}\n{b.stderr}\n",
                                                encoding="utf-8")
        if not b.ok:
            r.status = "cpp_build_error"
            r.reason = "driver did not compile/link against the translated interface"
            r.diagnostics = [asdict(d) for d in parse_diagnostics(b.stderr) if d.severity == "error"][:20]
            continue
        req_dir, scratch = runs / name / "req", runs / name / "out"
        req = write_request(req_dir, case.id)
        scratch.mkdir(parents=True)
        run = sandbox.run([f"/work/bin/harness/{name}"],
                          mounts=[Mount(build_dir, "/work/bin"), Mount(req_dir, "/work/req"),
                                  Mount(scratch, OUT, writable=True)],
                          workdir=OUT, limits=run_limits(cfg))
        r.seconds = run.wall_seconds
        if run.status == "timeout":
            r.status, r.reason = "cpp_timeout", f"exceeded {cfg.run_timeout_seconds} s"
            continue
        if run.status == "output_limit_exceeded":
            r.status, r.reason = "cpp_output_limit", f"output exceeded {cfg.max_output_bytes} bytes"
            continue
        if run.status == "signaled":
            r.status, r.reason = "cpp_crash", f"terminated by signal {run.signal}"
            continue
        data, err = read_response(scratch, req, driver=True)
        if data is None:
            r.status, r.reason = "cpp_protocol_error", f"{err} (process status {run.status}, exit {run.exit_code})"
            continue
        if run.status != "ok":
            r.notes.append(f"driver exited with status {run.status} (exit {run.exit_code}) after a valid response")
        r.cpp = {k: data.get(k) for k in ("result", "observe", "stdout", "stage")}
        if data.get("stage") == "setup" and (data.get("result") or {}).get("kind") == "exception":
            r.status = "fail"
            r.reason = f"c++ threw {data['result'].get('type')} during setup (python did not)"
            continue
        r.status, r.reason, notes = compare_outcomes(ref, data, case, cfg)
        r.notes += notes
    return results


def summarize_cases(results: list[CaseResult]) -> dict[str, Any]:
    counts = {s: 0 for s in CASE_STATUSES}
    for r in results:
        counts[r.status] += 1
    executed = counts["pass"] + counts["fail"] + counts["cpp_crash"] + counts["cpp_timeout"] + \
        counts["cpp_output_limit"] + counts["cpp_protocol_error"]
    comparable = executed + counts["cpp_build_error"]
    return {
        "total": len(results),
        "status_counts": {k: v for k, v in counts.items() if v},
        "comparable_cases": comparable,
        "executed_cases": executed,
        "pass_rate": round(counts["pass"] / comparable, 4) if comparable else None,
        "failure_rate": round((comparable - counts["pass"]) / comparable, 4) if comparable else None,
        "note": "pass_rate = pass / comparable cases (comparable = harness built or failed to build against the "
                "translated interface); unsupported, reference_error and not_run cases are excluded and never "
                "counted as passed",
    }
