"""Static discovery of the original project's Python tests (Stage 8).

Discovery only: nothing is imported or executed, no dependency is
installed. Executing a project's own test suite needs its dependencies,
which the evaluator never installs automatically, so the suite is reported
as discovered with ``execution = "not_run"`` and the reason. Behavioural
comparison happens through differential cases instead.
"""

from __future__ import annotations

import ast
import configparser
import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .project import InputTree

__all__ = ["TestDiscovery", "discover_python_tests"]

_TEST_FILE_RE = re.compile(r"(^|/)(test_[^/]*\.py|[^/]*_test\.py|conftest\.py)$")
_DATA_DIR_RE = re.compile(r"(^|/)(tests?|testing)/(data|fixtures|resources|testdata)/")
_REQ_RE = re.compile(r"(^|/)(requirements[^/]*\.txt|test-requirements\.txt|constraints[^/]*\.txt)$")


@dataclass
class TestDiscovery:
    framework: str | None
    test_files: list[str] = field(default_factory=list)
    tests: list[dict[str, Any]] = field(default_factory=list)
    fixtures: list[dict[str, Any]] = field(default_factory=list)
    data_files: list[str] = field(default_factory=list)
    declared_commands: list[dict[str, str]] = field(default_factory=list)
    requirement_files: list[str] = field(default_factory=list)
    declared_test_dependencies: list[str] = field(default_factory=list)
    parse_errors: list[str] = field(default_factory=list)
    execution: str = "not_run"
    execution_reason: str = ""

    @property
    def status(self) -> str:
        return "tests_found" if self.tests else "no_tests_found"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status
        d["test_count"] = len(self.tests)
        return d


def _decorator_names(node: ast.AST) -> list[str]:
    names = []
    for d in getattr(node, "decorator_list", []):
        target = d.func if isinstance(d, ast.Call) else d
        names.append(ast.unparse(target))
    return names


def discover_python_tests(root: str | Path, tree: InputTree) -> TestDiscovery:
    """Discover pytest/unittest tests among the accepted files of ``tree``
    (rooted at ``root``) by parsing them, never by importing them."""
    base = Path(root)
    disc = TestDiscovery(framework=None)
    uses_pytest = uses_unittest = False
    for f in tree.files:
        p = f.path
        if _DATA_DIR_RE.search(p) and not p.endswith(".py"):
            disc.data_files.append(p)
        if _REQ_RE.search(p):
            disc.requirement_files.append(p)
        if not _TEST_FILE_RE.search(p):
            continue
        disc.test_files.append(p)
        try:
            mod = ast.parse((base / p).read_text(encoding="utf-8", errors="replace"), filename=p)
        except SyntaxError as exc:
            disc.parse_errors.append(f"{p}: {exc.msg} (line {exc.lineno})")
            continue
        for node in ast.walk(mod):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                uses_pytest |= any(n and n.split(".")[0] == "pytest" for n in names)
                uses_unittest |= any(n and n.split(".")[0] == "unittest" for n in names)
        for node in mod.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decos = _decorator_names(node)
                if any(d.endswith("fixture") for d in decos):
                    disc.fixtures.append({"file": p, "name": node.name, "line": node.lineno})
                elif node.name.startswith("test"):
                    disc.tests.append({"id": f"{p}::{node.name}", "file": p, "line": node.lineno,
                                       "parametrized": any("parametrize" in d for d in decos)})
            elif isinstance(node, ast.ClassDef) and (node.name.startswith("Test")
                                                     or any("TestCase" in ast.unparse(b) for b in node.bases)):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test"):
                        disc.tests.append({"id": f"{p}::{node.name}::{item.name}", "file": p, "line": item.lineno,
                                           "parametrized": any("parametrize" in d for d in _decorator_names(item))})
    paths = set(tree.paths())
    if "pyproject.toml" in paths:
        try:
            data = tomllib.loads((base / "pyproject.toml").read_text(encoding="utf-8"))
            if "pytest" in data.get("tool", {}):
                disc.declared_commands.append({"source": "pyproject.toml [tool.pytest]", "command": "pytest"})
                uses_pytest = True
            opt = data.get("project", {}).get("optional-dependencies", {})
            for key in ("test", "tests", "testing", "dev"):
                disc.declared_test_dependencies += [str(x) for x in opt.get(key, [])]
        except (tomllib.TOMLDecodeError, OSError) as exc:
            disc.parse_errors.append(f"pyproject.toml: {exc}")
    for name, section in (("pytest.ini", "pytest"), ("setup.cfg", "tool:pytest"), ("tox.ini", "pytest")):
        if name in paths:
            cp = configparser.ConfigParser(interpolation=None)
            try:
                cp.read_string((base / name).read_text(encoding="utf-8", errors="replace"))
            except configparser.Error as exc:
                disc.parse_errors.append(f"{name}: {exc}")
                continue
            if cp.has_section(section):
                disc.declared_commands.append({"source": f"{name} [{section}]", "command": "pytest"})
                uses_pytest = True
            if name == "tox.ini":
                for sec in cp.sections():
                    if sec.startswith("testenv") and cp.has_option(sec, "commands"):
                        disc.declared_commands.append({"source": f"tox.ini [{sec}]",
                                                       "command": cp.get(sec, "commands").strip()})
    if "Makefile" in paths:
        text = (base / "Makefile").read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^test[^:\n]*:[^\n]*\n((?:\t[^\n]*\n?)+)", text, re.M)
        if m:
            disc.declared_commands.append({"source": "Makefile test target", "command": m.group(1).strip()})
    disc.framework = "pytest" if uses_pytest else ("unittest" if uses_unittest else (None if not disc.tests else "pytest"))
    if disc.tests:
        disc.execution_reason = ("discovered only: running the project's own suite needs its dependencies, which are "
                                 "never installed automatically; behaviour is compared through differential cases")
    else:
        disc.execution_reason = "no tests found in the repository (missing tests are not counted as passing)"
    return disc
