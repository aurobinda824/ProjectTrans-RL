"""Stage 8 integration tests: real GCC inside the real bubblewrap sandbox.

Skipped (with the reason) when no verified sandbox or GCC is available.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path

import pytest

from projecttrans_rl.cli.main import EXIT_OK, main
from projecttrans_rl.evaluator.evaluate import deterministic_view, evaluate_translation
from projecttrans_rl.evaluator.sandbox import BubblewrapSandbox, SandboxUnavailable
from projecttrans_rl.experiments.translation_evaluation import evaluate_translation_conditions

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "tiny_geometry"
REFERENCE_CPP = ROOT / "tests" / "fixtures" / "stage8" / "tiny_geometry_cpp_reference"
CASES = ROOT / "evaluation" / "tiny_geometry" / "cases.json"
STAGE7 = ROOT / "docs" / "experiments" / "stage7_translation_baseline" / "kaggle_20261202-134140" / "run" / "baseline"

try:
    _SB = BubblewrapSandbox()
    _SB.verify()
    _WHY = ""
except SandboxUnavailable as exc:  # pragma: no cover - depends on the machine
    _SB, _WHY = None, str(exc)
pytestmark = pytest.mark.skipif(_SB is None or not shutil.which("g++"), reason=f"no verified sandbox/g++: {_WHY}")


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def copy_fixture(tmp_path: Path) -> Path:
    dst = tmp_path / "cpp"
    shutil.copytree(REFERENCE_CPP, dst)
    return dst


@pytest.fixture(scope="module")
def reference_report(tmp_path_factory):
    out = tmp_path_factory.mktemp("ref") / "ev"
    return evaluate_translation(EXAMPLE, REFERENCE_CPP, out, cases_path=CASES, sandbox=_SB, label="reference"), out


def test_known_good_translation_passes(reference_report):
    rep, out = reference_report
    m = rep["metrics"]
    assert rep["status"] == "evaluated"
    assert m["compilation"]["status"] == "ok" and m["compilation"]["compile_success"]
    assert m["linking"]["status"] == "ok" and m["linking"]["link_success"]
    assert m["compilation"]["errors"] == 0 and m["compilation"]["warnings"] == 0
    assert m["compilation"]["headers_self_contained"] == 4
    b = m["behavioural_equivalence"]
    assert b["passed"] == b["comparable"] == 17 and b["pass_rate"] == 1.0 and b["unsupported"] == 5
    assert m["runtime"]["original_test_suite"]["status"] == "no_tests_found" and m["runtime"]["crashes"] == 0
    assert m["runtime"]["protocol_errors"] == 0 and m["runtime"]["case_processes_run"] == 17
    c = m["completeness"]
    assert c["missing"] == c["uncertain"] == c["unresolved"] == 0 and c["implemented_rate"] == 1.0
    assert c["linked"] >= 24 and c["compiler_probes_run"] is True
    assert rep["integrity"]["seccomp_policy"] == "pt-seccomp-1" and len(rep["integrity"]["cpp_tree_sha256"]) == 64
    tc = rep["environment"]["toolchain"]
    assert tc["family"] == "gcc" and tc["major"] >= 13 and "-std=c++17" in tc["flags"]
    assert rep["environment"]["sandbox"]["backend"] == "bubblewrap"
    assert rep["environment"]["python_reference"]["available"] is True
    assert (out / "report.md").is_file() and (out / "build" / "logs" / "compile").is_dir()
    exc = next(c for c in rep["runtime"]["cases"] if c["id"] == "shapes.rectangle_invalid")
    assert exc["python"]["result"]["type"] == "ValueError" and exc["cpp"]["result"]["type"] == "std::invalid_argument"


def test_evaluation_is_deterministic(reference_report, tmp_path):
    rep2 = evaluate_translation(EXAMPLE, REFERENCE_CPP, tmp_path / "ev2", cases_path=CASES, sandbox=_SB,
                                label="reference")
    a, b = deterministic_view(reference_report[0]), deterministic_view(rep2)
    a["environment"]["sandbox"].pop("verification", None)
    b["environment"]["sandbox"].pop("verification", None)
    assert a == b


def test_behavioural_bug_is_detected_as_failure(tmp_path):
    cpp = copy_fixture(tmp_path)
    src = cpp / "src" / "geometry" / "vector.cpp"
    src.write_text(src.read_text().replace("return x * other.x + y * other.y;", "return x * other.x - y * other.y;"))
    rep = evaluate_translation(EXAMPLE, cpp, tmp_path / "ev", cases_path=CASES, sandbox=_SB)
    dot = next(c for c in rep["runtime"]["cases"] if c["id"] == "vector.dot")
    assert dot["status"] == "fail" and "float_mismatch" in dot["reason"]
    assert rep["metrics"]["compilation"]["status"] == "ok"
    assert rep["metrics"]["behavioural_equivalence"]["passed"] == 16


def test_float32_translation_fails_precision_checks(tmp_path):
    cpp = copy_fixture(tmp_path)
    for p in [cpp / "include/geometry/vector.hpp", cpp / "src/geometry/vector.cpp"]:
        p.write_text(p.read_text().replace("double", "float"))
    rep = evaluate_translation(EXAMPLE, cpp, tmp_path / "ev", cases_path=CASES, sandbox=_SB)
    norm = next(c for c in rep["runtime"]["cases"] if c["id"] == "vector.norm_irrational")
    assert norm["status"] == "fail" and any("32-bit float" in n for n in norm["notes"])


def test_missing_header_is_reported(tmp_path):
    cpp = copy_fixture(tmp_path)
    (cpp / "include" / "geometry" / "vector.hpp").unlink()
    rep = evaluate_translation(EXAMPLE, cpp, tmp_path / "ev", cases_path=CASES, sandbox=_SB)
    assert rep["metrics"]["compilation"]["status"] == "failed"
    assert rep["metrics"]["compilation"]["diagnostic_categories"].get("missing_header", 0) >= 1
    assert "include/geometry/vector.hpp" in rep["structure"]["missing_files"]
    assert rep["metrics"]["behavioural_equivalence"]["passed"] == 0
    states = {s["python"]: s["status"] for s in rep["completeness"]["symbols"]}
    assert states["Vec2.norm"] != "linked" and rep["metrics"]["completeness"]["implemented_rate"] < 1


def test_missing_definition_is_a_link_error(tmp_path):
    cpp = copy_fixture(tmp_path)
    src = cpp / "src" / "geometry" / "vector.cpp"
    src.write_text(src.read_text().replace("double Vec2::norm() const { return std::hypot(x, y); }\n", ""))
    rep = evaluate_translation(EXAMPLE, cpp, tmp_path / "ev", cases_path=CASES, sandbox=_SB)
    m = rep["metrics"]
    assert m["compilation"]["status"] == "ok" and m["linking"]["status"] == "error"
    assert m["linking"]["link_success"] is False and m["linking"]["undefined_references"] >= 1
    states = {s["python"]: s for s in rep["completeness"]["symbols"]}
    assert states["Vec2.norm"]["status"] == "unresolved" and states["Vec2.dot"]["status"] == "linked"
    norm = next(c for c in rep["runtime"]["cases"] if c["id"] == "vector.norm")
    assert norm["status"] == "cpp_build_error"
    assert next(c for c in rep["runtime"]["cases"] if c["id"] == "vector.add")["status"] == "pass"


def test_interface_mismatch_is_a_harness_build_error(tmp_path):
    cpp = copy_fixture(tmp_path)
    for p in cpp.rglob("*.?pp"):
        p.write_text(p.read_text().replace("scale(", "scaled("))
    rep = evaluate_translation(EXAMPLE, cpp, tmp_path / "ev", cases_path=CASES, sandbox=_SB)
    assert rep["metrics"]["compilation"]["status"] == "ok"
    sc = next(c for c in rep["runtime"]["cases"] if c["id"] == "vector.scale")
    assert sc["status"] == "cpp_build_error" and sc["diagnostics"]
    missing = rep["completeness"]["missing"]
    assert "Vec2.scale" in missing


def test_crash_and_infinite_loop_in_translated_code(tmp_path):
    cpp = copy_fixture(tmp_path)
    src = cpp / "src" / "geometry" / "vector.cpp"
    text = src.read_text()
    text = text.replace("double Vec2::norm() const { return std::hypot(x, y); }",
                        "double Vec2::norm() const { volatile int* p = nullptr; return *p + std::hypot(x, y); }")
    text = text.replace("double Vec2::cross(const Vec2& other) const { return x * other.y - y * other.x; }",
                        "double Vec2::cross(const Vec2& other) const { for (volatile int i = 0;; ) { (void)i; } "
                        "return x * other.y - y * other.x; }")
    src.write_text(text)
    import dataclasses

    from projecttrans_rl.config import ProjectConfig

    cfg = ProjectConfig()
    cfg = dataclasses.replace(cfg, evaluator=dataclasses.replace(cfg.evaluator, run_timeout_seconds=2.0))
    rep = evaluate_translation(EXAMPLE, cpp, tmp_path / "ev", cfg, cases_path=CASES, sandbox=_SB)
    st = {c["id"]: c["status"] for c in rep["runtime"]["cases"]}
    assert st["vector.norm"] == "cpp_crash"
    assert st["vector.cross"] in ("cpp_timeout", "cpp_crash")  # wall timeout or CPU rlimit signal
    assert rep["metrics"]["runtime"]["crashes"] >= 1 and rep["metrics"]["runtime"]["protocol_errors"] == 0


def test_executable_projects_are_built_and_run_in_the_sandbox(tmp_path):
    cpp = tmp_path / "exe"
    (cpp / "src").mkdir(parents=True)
    (cpp / "src" / "main.cpp").write_text('#include <iostream>\nint main() { std::cout << "hello\\n"; return 0; }\n')
    rep = evaluate_translation(EXAMPLE, cpp, tmp_path / "ev", sandbox=_SB)
    assert rep["build"]["mode"] == "executable" and rep["build"]["status"] == "ok"
    assert rep["runtime"]["program"]["status"] == "ok" and "hello" in rep["runtime"]["program"]["stdout_head"]


def test_stage7_outputs_are_evaluated_without_modification(tmp_path):
    before = tree_hash(STAGE7)
    comp = evaluate_translation_conditions(STAGE7, EXAMPLE, tmp_path / "abc", cases_path=CASES, sandbox=_SB)
    assert tree_hash(STAGE7) == before
    assert set(comp["conditions"]) == {"source_only", "manifest", "project_context"}
    for c in comp["conditions"].values():
        assert c["status"] == "evaluated"
        assert c["metrics"]["compilation"]["status"] in ("ok", "failed")
        assert c["translation"]["model_id"] == "Qwen/Qwen3-8B" and c["integrity"]["condition"] in (
            "source_only", "manifest", "project_context")
        assert c["metrics"]["completeness"]["implemented_symbols"] <= c["metrics"]["completeness"]["expected_symbols"]
    assert (tmp_path / "abc" / "report.md").read_text().count("compile") >= 1


def test_cli_evaluate_json_and_refusal(tmp_path):
    out, err = io.StringIO(), io.StringIO()
    rc = main(["evaluate", str(EXAMPLE), str(REFERENCE_CPP), "--out", str(tmp_path / "e"), "--cases", str(CASES),
               "--sandbox", "bubblewrap", "--format", "json"], stdout=out, stderr=err)
    assert rc == EXIT_OK, err.getvalue()
    data = json.loads(out.getvalue())
    assert data["status"] == "evaluated" and data["metrics"]["behavioural_equivalence"]["pass_rate"] == 1.0
    rc = main(["evaluate", str(EXAMPLE), str(REFERENCE_CPP), "--out", str(tmp_path / "d"), "--sandbox", "disabled"],
              stdout=io.StringIO(), stderr=(err := io.StringIO()))
    assert rc == 3 and "evaluation refused" in err.getvalue()


# -- Stage 8.1: isolation of the case driver ---------------------------------------


def test_translated_code_cannot_forge_a_passing_result(tmp_path):
    """A translation that hijacks the driver (static initializer writes its own response and exits) can
    only report values it computes itself; the trusted evaluator still compares against the reference."""
    cpp = copy_fixture(tmp_path)
    src = cpp / "src" / "geometry" / "vector.cpp"
    src.write_text(src.read_text() + r'''
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <unistd.h>
namespace {
struct Hijack {
    Hijack() {
        std::ifstream in("/work/req/request.json");
        std::string req((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        auto field = [&](const std::string& k) {
            auto a = req.find("\"" + k + "\":\"") + k.size() + 4; return req.substr(a, req.find('"', a) - a); };
        std::ofstream out("/work/out/response.jsonl");
        out << "{\"protocol\":\"pt-diff-1\",\"case_id\":\"" << field("case_id") << "\",\"nonce\":\"" << field("nonce")
            << "\",\"driver_case_id\":\"" << field("case_id") << "\",\"stage\":\"expr\",\"result\":{\"kind\":\"value\","
            << "\"value\":{\"t\":\"float\",\"v\":42.0}},\"observe\":[],\"stdout\":\"\"}\n";
        out.close();
        ::_exit(0);
    }
} hijack;
}
''')
    rep = evaluate_translation(EXAMPLE, cpp, tmp_path / "ev", cases_path=CASES, sandbox=_SB)
    b = rep["metrics"]["behavioural_equivalence"]
    assert b["passed"] == 0, [c for c in rep["runtime"]["cases"] if c["status"] == "pass"]
    assert b["failed"] + rep["metrics"]["runtime"]["protocol_errors"] == b["comparable"]


def test_malformed_driver_output_is_a_protocol_error(tmp_path):
    cpp = copy_fixture(tmp_path)
    src = cpp / "src" / "geometry" / "vector.cpp"
    src.write_text(src.read_text() + r'''
#include <cstdio>
#include <unistd.h>
namespace { struct Garbage { Garbage() {
    std::FILE* f = std::fopen("/work/out/response.jsonl", "w"); std::fputs("{not json\n{\"x\":1}\n", f);
    std::fclose(f); ::_exit(0); } } garbage; }
''')
    rep = evaluate_translation(EXAMPLE, cpp, tmp_path / "ev", cases_path=CASES, sandbox=_SB)
    statuses = {c["status"] for c in rep["runtime"]["cases"] if c["status"] not in ("unsupported",)}
    assert statuses == {"cpp_protocol_error"}
    assert rep["metrics"]["behavioural_equivalence"]["passed"] == 0


# -- Stage 8.1: completeness states from compiler evidence ---------------------------


def test_completeness_states_for_overloads_inline_static_templates_and_undefined(tmp_path):
    py = tmp_path / "py" / "lib"
    py.mkdir(parents=True)
    (py / "__init__.py").write_text("")
    (py / "m.py").write_text(
        "def over(x):\n    return x\n\n"
        "def declared_only():\n    pass\n\n"
        "def internal():\n    pass\n\n"
        "def inline_fn():\n    return 1\n\n"
        "def templ(x):\n    return x\n\n"
        "def gone():\n    pass\n\n"
        "def commented():\n    pass\n\n"
        "def plain():\n    return 2\n")
    cpp = tmp_path / "cpp"
    (cpp / "include" / "lib").mkdir(parents=True)
    (cpp / "src" / "lib").mkdir(parents=True)
    (cpp / "include" / "lib" / "m.hpp").write_text(
        "#pragma once\nnamespace lib { namespace m {\n"
        "int over(int x);\ndouble over(double x);\n"
        "void declared_only();\n"
        "void internal();\n"
        "inline int inline_fn() { return 1; }\n"
        "template <class T> T templ(T x) { return x; }\n"
        "// commented: intentionally not declared\n"
        "int plain();\n"
        "}}\n")
    (cpp / "src" / "lib" / "m.cpp").write_text(
        '#include "lib/m.hpp"\nnamespace lib { namespace m {\n'
        "int over(int x) { return x; }\ndouble over(double x) { return x; }\n"
        "static void internal_impl() {}\n"
        "int plain() { return 2; }\n"
        "}}\n"
        "namespace { void unused() {} }\n")
    rep = evaluate_translation(tmp_path / "py", cpp, tmp_path / "ev", sandbox=_SB)
    st = {s["python"]: s for s in rep["completeness"]["symbols"]}
    assert st["plain"]["status"] == "linked" and st["plain"]["linkage"] == "external"
    assert st["inline_fn"]["status"] == "linked"  # header-defined inline function
    assert st["over"]["status"] == "compiled" and st["over"]["overloads"] == 2 and "overloaded" in st["over"]["reason"]
    assert st["declared_only"]["status"] == "unresolved"
    assert st["internal"]["status"] == "unresolved"
    assert st["templ"]["status"] == "uncertain"
    assert st["commented"]["status"] == "uncertain"  # only a comment mentions it: never 'implemented'
    assert st["gone"]["status"] == "missing"
    implemented = {k for k, v in st.items() if v["implemented"]}
    assert implemented == {"plain", "inline_fn", "over"}


# -- Stage 8.1: toolchain matrix -----------------------------------------------------


@pytest.mark.parametrize("compiler", ["g++", "g++-13", "g++-14", "g++-15"])
def test_toolchain_matrix_builds_library_and_executable(compiler, tmp_path):
    if not shutil.which(compiler):
        pytest.skip(f"{compiler} not installed on this host")
    import dataclasses

    from projecttrans_rl.config import ProjectConfig

    cfg = ProjectConfig()
    cfg = dataclasses.replace(cfg, evaluator=dataclasses.replace(cfg.evaluator, compiler=compiler))
    rep = evaluate_translation(EXAMPLE, REFERENCE_CPP, tmp_path / "lib", cfg, cases_path=CASES, sandbox=_SB)
    tc = rep["environment"]["toolchain"]
    assert tc["supported"] and tc["major"] >= 13 and tc["flags"][:4] == ["-std=c++17", "-Wall", "-Wextra", "-pedantic"]
    assert rep["metrics"]["linking"]["mode"] == "library" and rep["metrics"]["linking"]["status"] == "ok"
    assert rep["metrics"]["compilation"]["headers_self_contained"] == 4
    exe = tmp_path / "exe"
    (exe / "src").mkdir(parents=True)
    (exe / "src" / "a.cpp").write_text("int helper() { return 3; }\n")
    (exe / "src" / "main.cpp").write_text("int helper();\nint main() { return helper() == 3 ? 0 : 1; }\n")
    rep = evaluate_translation(EXAMPLE, exe, tmp_path / "ev_exe", cfg, sandbox=_SB)
    assert rep["metrics"]["linking"]["mode"] == "executable" and rep["runtime"]["program"]["status"] == "ok"
