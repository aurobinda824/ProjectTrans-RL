"""Stage 8 evaluator unit tests: no compiler, no sandbox (scripted fakes)."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import pytest

from projecttrans_rl.config import ConfigError, EvaluatorConfig, ProjectConfig, config_from_dict
from projecttrans_rl.evaluator.compiler import build_project, parse_diagnostics, parse_nm_output
from projecttrans_rl.evaluator.differential import (
    DifferentialCase,
    Unsupported,
    compare_outcomes,
    generate_harness,
    load_cases,
    summarize_cases,
    CaseResult,
)
from projecttrans_rl.evaluator.evaluate import deterministic_view, evaluate_translation
from projecttrans_rl.evaluator.project import classify_cpp_project, discover_tree, stage_tree
from projecttrans_rl.evaluator.sandbox import DisabledSandbox, SandboxResult
from projecttrans_rl.evaluator.test_discovery import discover_python_tests
from projecttrans_rl.evaluator.toolchain import Toolchain, compile_flags, parse_gcc_version

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "tiny_geometry"
REFERENCE_CPP = ROOT / "tests" / "fixtures" / "stage8" / "tiny_geometry_cpp_reference"
CASES = ROOT / "evaluation" / "tiny_geometry" / "cases.json"
CFG = EvaluatorConfig()
LIMITS = dict(max_files=100, max_file_bytes=1 << 20, max_total_bytes=1 << 24)


# -- config ------------------------------------------------------------------


@pytest.mark.parametrize("values, match", [
    ({"sandbox": "subprocess"}, "sandbox"),
    ({"extra_flags": ["-w"]}, "not allowed"),
    ({"warning_flags": ["-Wall", "-Wno-unused"]}, "not allowed"),
    ({"extra_flags": ["-std=c++20"]}, "not allowed"),
    ({"cxx_standard": "c++20"}, "c\\+\\+17"),
    ({"build_mode": "shared"}, "build_mode"),
    ({"run_timeout_seconds": 0}, "run_timeout_seconds"),
    ({"max_output_bytes": 0}, "max_output_bytes"),
])
def test_evaluator_config_rejects_unsafe_or_invalid_settings(values, match):
    with pytest.raises(ConfigError, match=match):
        config_from_dict({"evaluator": values})


def test_evaluator_defaults():
    e = ProjectConfig().evaluator
    assert (e.sandbox, e.min_gcc_major, e.cxx_standard) == ("auto", 13, "c++17")
    assert e.warning_flags == ("-Wall", "-Wextra", "-pedantic")


# -- toolchain ---------------------------------------------------------------


def test_gcc_version_parsing_and_flags():
    assert parse_gcc_version("13.2.0", "g++ (Debian 13.2.0-25) 13.2.0\nCopyright (C) 2023 Free Software Foundation") \
        == ("13.2.0", 13, "gcc")
    assert parse_gcc_version("16.2.1", "g++ (GCC) 16.2.1 20260810")[1:] == (16, "gcc")
    assert parse_gcc_version("17.0.0", "Apple clang version 17.0.0")[2] == "clang"
    assert parse_gcc_version("garbage", "g++ (GCC)")[:2] == (None, None)
    flags = compile_flags(CFG, 13)
    assert flags[:4] == ["-std=c++17", "-Wall", "-Wextra", "-pedantic"] and "-fdiagnostics-plain-output" in flags
    assert "-w" not in flags


class ScriptedSandbox:
    """Fake sandbox: answers commands from a script; records every call."""

    name = "scripted"

    def __init__(self, rules):
        self.rules = rules  # list of (predicate(argv) -> bool, SandboxResult factory)
        self.calls: list[list[str]] = []

    def run(self, argv, *, mounts, workdir, limits, env=None):
        self.calls.append(list(argv))
        for pred, make in self.rules:
            if pred(argv):
                return make(argv)
        return SandboxResult("ok", 0, None, "", "", False, False, 0.01, list(argv))


def res(status="ok", rc=0, stdout="", stderr=""):
    return lambda argv: SandboxResult(status, rc, None, stdout, stderr, False, False, 0.01, list(argv))


def test_toolchain_detection_runs_inside_the_sandbox_and_enforces_minimum():
    from projecttrans_rl.evaluator.toolchain import detect_toolchain

    sb = ScriptedSandbox([(lambda a: a[1:] == ["-dumpfullversion"], res(stdout="12.3.0\n")),
                          (lambda a: a[1:] == ["--version"], res(stdout="g++ (GCC) 12.3.0\nFree Software Foundation")),
                          (lambda a: a[1:] == ["-dumpmachine"], res(stdout="x86_64-linux-gnu\n"))])
    tc = detect_toolchain(sb, CFG)
    assert all(c[0] == "g++" for c in sb.calls)
    assert tc.supported is False and "older than the required GCC 13" in tc.problem
    sb = ScriptedSandbox([(lambda a: True, res("nonzero_exit", 127, stderr="g++: not found"))])
    assert detect_toolchain(sb, CFG).supported is False


# -- diagnostics ---------------------------------------------------------------


def test_diagnostic_classification():
    text = "\n".join([
        "/work/src/include/geometry/vector.hpp:19:10: error: 'string' in namespace 'std' does not name a type",
        "/work/src/include/geometry/vector.hpp:3:1: note: 'std::string' is defined in header '<string>'; "
        "this is probably fixable by adding '#include <string>'",
        "/work/src/src/geometry/a.cpp:1:10: fatal error: geometry/missing.hpp: No such file or directory",
        "/work/src/src/geometry/a.cpp:5:3: warning: unused variable 'x' [-Wunused-variable]",
        "/usr/bin/ld: /work/out/obj/a.o: in function `f()':",
        "a.cpp:(.text+0x5): undefined reference to `geometry::g()'",
        "/usr/bin/ld: b.o: multiple definition of `geometry::h()'; a.o: first defined here",
        "collect2: error: ld returned 1 exit status",
    ])
    d = parse_diagnostics(text)
    cats = [x.category for x in d if x.severity != "note"]
    assert cats == ["missing_std_include", "missing_header", "warning", "undefined_reference", "multiple_definition"]
    assert d[0].file == "include/geometry/vector.hpp" and d[0].line == 19 and d[0].symbol == "<string>"
    assert d[3].option == "-Wunused-variable"
    assert next(x for x in d if x.category == "undefined_reference").symbol == "geometry::g()"


def test_nm_parsing_handles_demangled_names_with_spaces():
    out = ("/work/out/obj/a.o: geometry::vector::Vec2::Vec2(double, double) T 0000000000000000 0000000000000024\n"
           "/work/out/obj/a.o: geometry::vector::ORIGIN R 0000000000000000 0000000000000010\n"
           "/work/out/obj/b.o: main T 0000000000000000 000000000000000b\n")
    syms = parse_nm_output(out)
    assert ("geometry::vector::Vec2::Vec2(double, double)", "T") in syms["<build>/obj/a.o"]
    assert syms["<build>/obj/b.o"] == [("main", "T")]


# -- build orchestration (fake compiler) -------------------------------------


def staged_project(tmp_path, files):
    root = tmp_path / "proj"
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    tree = discover_tree(root, **LIMITS)
    staged = stage_tree(root, tree, tmp_path / "staged")
    return staged, classify_cpp_project(tree, staged)


TC = Toolchain("g++", "gcc", "13.2.0", 13, "x86_64", "g++ 13.2.0", True, None, compile_flags(CFG, 13))


def test_multiple_translation_units_compile_separately_and_link_in_library_mode(tmp_path):
    staged, proj = staged_project(tmp_path, {"include/m/a.hpp": "int a();", "src/m/a.cpp": "int a(){return 1;}",
                                             "src/m/b.cpp": "int b(){return 2;}"})
    sb = ScriptedSandbox([])
    b = build_project(sb, staged, tmp_path / "build", proj, TC, CFG)
    compiles = [c for c in sb.calls if "-c" in c and "/work/out/link_check_main.cpp" not in c]
    assert len(compiles) == 2 and all("-std=c++17" in c and "-Wall" in c for c in compiles)
    assert any("-fsyntax-only" in c for c in sb.calls)  # header self-containment
    assert b.status == "ok" and b.mode == "library" and b.link.status == "ok"
    assert any(c[0] == "ar" for c in sb.calls)
    assert "stub main" in " ".join(b.notes)


def test_compile_failure_skips_link_and_records_diagnostics(tmp_path):
    staged, proj = staged_project(tmp_path, {"src/a.cpp": "x", "src/b.cpp": "int b(){return 2;}"})
    err = "/work/src/src/a.cpp:1:1: error: 'x' does not name a type"
    sb = ScriptedSandbox([(lambda a: "/work/src/src/a.cpp" in a, res("nonzero_exit", 1, stderr=err))])
    b = build_project(sb, staged, tmp_path / "build", proj, TC, CFG)
    assert b.status == "compile_failed" and b.link.status == "not_run"
    assert b.counts()["sources_compiled"] == 1 and b.counts()["errors"] == 1
    unit = next(u for u in b.units if u.name == "src/a.cpp")
    assert unit.diagnostics[0].file == "src/a.cpp" and (tmp_path / "build" / "logs" / "compile").is_dir()


def test_linker_failure_and_executable_mode(tmp_path):
    staged, proj = staged_project(tmp_path, {"src/main.cpp": "int main(){}"})
    nm = "/work/out/obj/src__main.cpp.o: main T 0000000000000000 000000000000000b\n"
    link_err = "main.cpp:(.text+0x5): undefined reference to `missing()'\ncollect2: error: ld returned 1 exit status"
    sb = ScriptedSandbox([(lambda a: a[0] == "nm", res(stdout=nm)),
                          (lambda a: "-o" in a and a[-1] == "/work/out/program", res("nonzero_exit", 1, stderr=link_err))])
    b = build_project(sb, staged, tmp_path / "build", proj, TC, CFG)
    assert b.defines_main and b.mode == "executable"
    assert b.status == "link_failed" and b.counts()["diagnostic_categories"] == {"undefined_reference": 1}


def test_no_sources(tmp_path):
    staged, proj = staged_project(tmp_path, {"include/a.hpp": "int a();"})
    assert build_project(ScriptedSandbox([]), staged, tmp_path / "b", proj, TC, CFG).status == "no_sources"


# -- discovery, staging and path safety ----------------------------------------


def test_discovery_rejects_symlinks_special_and_oversized_files(tmp_path):
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    (root / "src" / "ok.cpp").write_text("int ok;")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    os.symlink(outside, root / "src" / "evil.cpp")
    os.symlink(tmp_path, root / "linkdir")
    (root / "src" / "big.cpp").write_text("x" * 5000)
    os.mkfifo(root / "src" / "fifo.cpp")
    tree = discover_tree(root, max_files=10, max_file_bytes=4096, max_total_bytes=1 << 20)
    assert tree.paths() == ["src/ok.cpp"]
    reasons = {r.path: r.reason for r in tree.rejected}
    assert reasons == {"src/evil.cpp": "symlink", "linkdir": "symlink", "src/big.cpp": "too_large",
                       "src/fifo.cpp": "special_file"}
    staged = stage_tree(root, tree, tmp_path / "staged")
    assert [p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()] == ["src/ok.cpp"]
    assert not os.access(staged / "src" / "ok.cpp", os.W_OK) or os.geteuid() == 0
    with pytest.raises(ValueError, match="symlink"):
        discover_tree(root / "linkdir", **LIMITS)


def test_staging_detects_changes_after_discovery(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "a.cpp").write_text("int a;")
    tree = discover_tree(root, **LIMITS)
    (root / "a.cpp").write_text("int changed;")
    with pytest.raises(ValueError, match="changed"):
        stage_tree(root, tree, tmp_path / "s")


def test_file_count_and_total_size_limits(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    for i in range(5):
        (root / f"f{i}.cpp").write_text("x" * 100)
    t = discover_tree(root, max_files=3, max_file_bytes=1000, max_total_bytes=250)
    assert len(t.files) == 2 and {r.reason for r in t.rejected} == {"total_size_exceeded"}
    t = discover_tree(root, max_files=3, max_file_bytes=1000, max_total_bytes=10_000)
    assert len(t.files) == 3 and {r.reason for r in t.rejected} == {"too_many_files"}


def test_structure_uses_migration_map(tmp_path):
    root = tmp_path / "p"
    (root / "include").mkdir(parents=True)
    (root / "include" / "a.hpp").write_text("")
    (root / "MIGRATION_MAP.json").write_text(json.dumps({"modules": [
        {"status": "written", "files": [{"path": "include/a.hpp"}, {"path": "src/a.cpp"}]},
        {"status": "format_error", "source_path": "b.py", "target": {"x": 1}, "files": []}]}))
    tree = discover_tree(root, **LIMITS)
    proj = classify_cpp_project(tree, root)
    assert proj.missing_files == ["src/a.cpp"] and "b.py: not translated" in proj.notes[0]


# -- test discovery -----------------------------------------------------------------


def test_python_test_discovery_is_static(tmp_path):
    root = tmp_path / "repo"
    (root / "tests" / "data").mkdir(parents=True)
    (root / "tests" / "test_a.py").write_text(
        "import pytest\nraise SystemExit('must not be executed')\n"
        "@pytest.fixture\ndef thing():\n    return 1\n\n"
        "@pytest.mark.parametrize('x', [1, 2])\ndef test_one(x):\n    pass\n\n"
        "class TestGroup:\n    def test_two(self):\n        pass\n    def helper(self):\n        pass\n")
    (root / "tests" / "data" / "input.txt").write_text("1 2 3")
    (root / "pyproject.toml").write_text("[tool.pytest.ini_options]\naddopts='-q'\n"
                                         "[project]\nname='x'\n[project.optional-dependencies]\ntest=['hypothesis']\n")
    (root / "requirements-dev.txt").write_text("pytest\n")
    tree = discover_tree(root, **LIMITS)
    d = discover_python_tests(root, tree)
    assert d.status == "tests_found" and d.framework == "pytest" and d.execution == "not_run"
    assert [t["id"] for t in d.tests] == ["tests/test_a.py::test_one", "tests/test_a.py::TestGroup::test_two"]
    assert d.tests[0]["parametrized"] is True and d.fixtures[0]["name"] == "thing"
    assert d.data_files == ["tests/data/input.txt"] and d.requirement_files == ["requirements-dev.txt"]
    assert d.declared_test_dependencies == ["hypothesis"] and d.declared_commands[0]["command"] == "pytest"


def test_example_has_no_tests_and_that_is_not_a_pass():
    d = discover_python_tests(EXAMPLE, discover_tree(EXAMPLE, **LIMITS))
    assert d.status == "no_tests_found" and d.execution == "not_run" and "not counted as passing" in d.execution_reason


# -- differential -----------------------------------------------------------------


def case(spec):
    return DifferentialCase(spec["id"], spec)


V = {"module": "geometry.vector", "name": "Vec2"}


def test_harness_generation_maps_names_and_rejects_unreliable_forms():
    c = case({"id": "c", "setup": [{"let": "a", "value": {"call": V, "args": [1.5, 2]}}],
              "expr": {"method": "dot", "on": {"var": "a"}, "args": [{"call": V, "args": [1.0, 0.0]}]},
              "observe": [{"attr": "x", "on": {"var": "a"}}]})
    src = generate_harness(c, {"geometry.vector": "geometry::vector"}, {"geometry.vector": "geometry/vector.hpp"})
    assert '#include "geometry/vector.hpp"' in src
    assert "auto pt_a = ::geometry::vector::Vec2(1.5, 2);" in src
    assert "(pt_a).dot(::geometry::vector::Vec2(1.0, 0.0))" in src and "/work/req/request.json" in src
    assert "/work/out/response.jsonl" in src and 'PT_CASE_ID = "c"' in src
    for bad in ({"binop": "//", "left": 1, "right": 2}, {"call": V, "args": [None]}, {"list": []},
                {"method": "__repr__", "on": {"call": V, "args": [1.0, 2.0]}}):
        with pytest.raises(Unsupported):
            generate_harness(case({"id": "b", "expr": bad}), {}, {"geometry.vector": "geometry/vector.hpp"})
    with pytest.raises(Unsupported, match="no translated header"):
        generate_harness(c, {}, {})
    with pytest.raises(Unsupported, match="reason"):
        generate_harness(case({"id": "u", "expr": 1, "unsupported": "reason"}), {}, {})
    # keyword namespace components follow the Stage 7 layout
    assert "::pkg::new_::f()" in generate_harness(case({"id": "k", "expr": {"call": {"module": "pkg.new", "name": "f"}}}),
                                                  {}, {"pkg.new": "pkg/new.hpp"})


def outcome(kind="value", value=None, etype=None, observe=None, stdout=""):
    r = {"kind": kind}
    if kind == "value":
        r["value"] = value
    else:
        r["type"] = etype
    return {"result": r, "observe": observe or [], "stdout": stdout}


F = lambda v, ct="double": {"t": "float", "v": v, "ctype": ct}  # noqa: E731
C = case({"id": "c", "expr": 1})


@pytest.mark.parametrize("py, cpp, status, reason", [
    (outcome(value=F(1.0)), outcome(value=F(1.0 + 1e-12)), "pass", None),
    (outcome(value=F(4 / 3)), outcome(value=F(1.3333333730697632, "float")), "fail", "float_mismatch"),
    (outcome(value={"t": "int", "v": 5}), outcome(value=F(5.0)), "pass", None),
    (outcome(value={"t": "bool", "v": True}), outcome(value={"t": "int", "v": 1}), "fail", "type_mismatch"),
    (outcome(value={"t": "str", "v": "a"}), outcome(value={"t": "str", "v": "b"}), "fail", "value_mismatch"),
    (outcome(value={"t": "list", "v": [F(1.0)]}), outcome(value={"t": "list", "v": []}), "fail", "length_mismatch"),
    (outcome("exception", etype="ValueError"), outcome("exception", etype="std::invalid_argument"), "pass", None),
    (outcome("exception", etype="ValueError"), outcome("exception", etype="std::bad_alloc"), "fail",
     "exception_mismatch"),
    (outcome("exception", etype="ValueError"), outcome(value=F(1.0)), "fail", "missing_exception"),
    (outcome(value=F(1.0)), outcome("exception", etype="std::runtime_error"), "fail", "unexpected_exception"),
    (outcome(value={"t": "object", "type": "Vec2"}), outcome(value={"t": "object", "type": "x"}), "unsupported", None),
    (outcome(value=F("nan")), outcome(value=F("nan")), "pass", None),
    (outcome(value=F(1.0), observe=[F(2.0)]), outcome(value=F(1.0), observe=[F(3.0)]), "fail", "float_mismatch"),
])
def test_comparison_rules(py, cpp, status, reason):
    got_status, got_reason, _ = compare_outcomes(py, cpp, C, CFG)
    assert got_status == status
    if reason:
        assert reason in got_reason


def test_comparison_options():
    strict = dataclasses.replace(CFG, int_float_equivalent=False)
    assert compare_outcomes(outcome(value={"t": "int", "v": 5}), outcome(value=F(5.0)), C, strict)[0] == "fail"
    anyexc = dataclasses.replace(CFG, exception_match="any")
    assert compare_outcomes(outcome("exception", etype="ValueError"), outcome("exception", etype="std::bad_alloc"),
                            C, anyexc)[0] == "pass"
    so = case({"id": "s", "expr": 1, "compare_stdout": True})
    assert compare_outcomes(outcome(value=F(1.0), stdout="a"), outcome(value=F(1.0), stdout="b"), so, CFG)[1] \
        == "stdout_mismatch"


def test_case_summary_never_counts_unsupported_as_passed():
    rs = [CaseResult("a", "pass"), CaseResult("b", "fail"), CaseResult("c", "unsupported"),
          CaseResult("d", "not_run"), CaseResult("e", "cpp_build_error"), CaseResult("f", "reference_error")]
    s = summarize_cases(rs)
    assert s["comparable_cases"] == 3 and s["pass_rate"] == round(1 / 3, 4)
    assert summarize_cases([CaseResult("x", "unsupported")])["pass_rate"] is None


def test_case_file_validation(tmp_path):
    cases, info = load_cases(CASES)
    assert info["cases"] == len(cases) == 22 and len(info["sha256"]) == 64
    for bad in ({"schema_version": "2", "cases": [{"id": "a", "expr": 1}]},
                {"schema_version": "1", "cases": [{"id": "a"}]},
                {"schema_version": "1", "cases": [{"id": "a", "expr": 1}, {"id": "a", "expr": 2}]},
                {"schema_version": "1", "cases": [{"id": "../x", "expr": 1}]},
                {"schema_version": "1", "cases": [{"id": "a", "expr": 1, "setup": [{"let": "1x", "value": 1}]}]}):
        p = tmp_path / "c.json"
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_cases(p)


def test_hidden_cases_live_outside_the_translated_tree():
    assert EXAMPLE not in CASES.parents
    assert not any(p.suffix == ".json" for p in EXAMPLE.rglob("*"))


# -- evaluation without a sandbox ---------------------------------------------------


def test_evaluation_refuses_without_sandbox_and_builds_nothing(tmp_path):
    rep = evaluate_translation(EXAMPLE, REFERENCE_CPP, tmp_path / "ev", cases_path=CASES, sandbox=DisabledSandbox())
    assert rep["status"] == "sandbox_unavailable" and rep["build"]["status"] == "not_run"
    assert rep["runtime"]["cases"] == [] and rep["metrics"]["behavioural_equivalence"]["differential_cases"] == 0
    assert rep["metrics"]["compilation"]["status"] == "not_run" and rep["metrics"]["linking"]["status"] == "not_run"
    assert not (tmp_path / "ev" / "build").exists()
    assert "disabled" in rep["environment"]["sandbox"]["reason"]
    assert "Nothing was compiled or executed" in (tmp_path / "ev" / "report.md").read_text()
    # static parts still work and serialize
    assert rep["structure"]["missing_files"] == [] and rep["tests"]["status"] == "no_tests_found"
    json.dumps(rep)
    with pytest.raises(FileExistsError):
        evaluate_translation(EXAMPLE, REFERENCE_CPP, tmp_path / "ev", sandbox=DisabledSandbox())


def test_deterministic_view_drops_timings():
    r = {"started_utc": "x", "a": [{"seconds": 1, "b": 2, "log": "f"}], "wall_seconds": 3}
    assert deterministic_view(r) == {"a": [{"b": 2}]}


# -- Stage 8.1: trusted response handling -------------------------------------------


def test_response_validation_rejects_protocol_violations(tmp_path):
    from projecttrans_rl.evaluator.differential import PROTOCOL, read_response, write_request

    req = write_request(tmp_path / "req", "case.a")
    good = {"protocol": PROTOCOL, "case_id": "case.a", "nonce": req["nonce"], "driver_case_id": "case.a",
            "stage": "expr", "result": {"kind": "value", "value": {"t": "float", "v": 1.5}}, "observe": [],
            "stdout": ""}

    def scratch(content=None, name="s"):
        d = tmp_path / name
        d.mkdir()
        if content is not None:
            (d / "response.jsonl").write_text(content)
        return d

    data, err = read_response(scratch(json.dumps(good) + "\n", "ok"), req, driver=True)
    assert err is None and data["result"]["value"]["v"] == 1.5
    bad_cases = {
        "missing": None,
        "two": json.dumps(good) + "\n" + json.dumps(good) + "\n",
        "notjson": "{oops\n",
        "nonce": json.dumps({**good, "nonce": "forged"}),
        "case": json.dumps({**good, "case_id": "other"}),
        "driver": json.dumps({**good, "driver_case_id": "other"}),
        "extra": json.dumps({**good, "expected": 1}),
        "schema": json.dumps({**good, "result": {"kind": "value", "value": {"t": "float", "v": "x"}}}),
        "kind": json.dumps({**good, "result": {"kind": "pass"}}),
        "big": json.dumps({**good, "stdout": "x" * 300_000}),
    }
    for name, content in bad_cases.items():
        data, err = read_response(scratch(content, name), req, driver=True)
        assert data is None and err, name
    # a symlink planted by the child must not be followed (host file must not be read)
    secret = tmp_path / "host_secret.txt"
    secret.write_text(json.dumps(good))
    d = scratch(None, "link")
    os.symlink(secret, d / "response.jsonl")
    assert read_response(d, req, driver=True) == (None, "response is not a regular file (Too many levels of "
                                                         "symbolic links)") or read_response(d, req, driver=True)[0] is None
    d = scratch(None, "fifo")
    os.mkfifo(d / "response.jsonl")
    assert read_response(d, req, driver=True)[0] is None


def test_untrusted_reader_refuses_symlinks_and_caps_size(tmp_path):
    from projecttrans_rl.evaluator.project import read_untrusted_text

    (tmp_path / "f").write_text("x" * 100)
    assert read_untrusted_text(tmp_path / "f", 10) == "x" * 10
    os.symlink(tmp_path / "f", tmp_path / "l")
    assert read_untrusted_text(tmp_path / "l", 10) is None
    assert read_untrusted_text(tmp_path / "nope", 10) is None
