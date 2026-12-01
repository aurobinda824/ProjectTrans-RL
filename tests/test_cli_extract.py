"""Stage 2: `projecttrans extract` CLI command."""

from __future__ import annotations

import io
import json

from projecttrans_rl.cli.main import EXIT_OK, EXIT_TRUNCATED, EXIT_USAGE, main


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_help_lists_extract():
    code, out, _ = run()
    assert code == EXIT_OK and "extract" in out


def test_extract_text(make_repo):
    repo = make_repo(
        {
            "pkg/__init__.py": "",
            "pkg/shapes.py": "class Circle(Shape):\n    def __init__(self, r):\n        self.r = r\n\nasync def load(path): ...\n",
            "pkg/bad.py": "def (:\n",
        }
    )
    code, out, _ = run("extract", str(repo))
    assert code == EXIT_OK  # syntax errors are findings, not CLI failures
    assert "class Circle(Shape)  attrs: r" in out
    assert "async def load(path)" in out
    assert "syntax_error" in out
    assert "Modules: 3 (ok=2, syntax_error=1)" in out


def test_extract_json_file_with_exclude(make_repo, tmp_path):
    repo = make_repo({"a.py": "def f(): pass\n", "gen/b.py": "x = 1\n"})
    target = tmp_path / "o" / "ast.json"
    code, out, _ = run("extract", str(repo), "--format", "json", "-o", str(target), "--exclude", "gen/")
    assert code == EXIT_OK and out == ""
    data = json.loads(target.read_text())
    assert [m["path"] for m in data["modules"]] == ["a.py"]
    assert data["modules"][0]["functions"][0]["symbol_id"] == "sym:a.py::f"


def test_extract_missing_repo(tmp_path):
    code, _, err = run("extract", str(tmp_path / "nope"))
    assert code == EXIT_USAGE and "does not exist" in err


def test_extract_truncated_exit_code(make_repo, tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("[scanner]\nmax_files = 1\n")
    code, _, err = run("extract", str(make_repo({"a.py": "", "b.py": ""})), "--config", str(cfg))
    assert code == EXIT_TRUNCATED and "truncated" in err


def test_extract_bad_ast_config(make_repo, tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("[ast]\nmax_ast_nodes = 0\n")
    code, _, err = run("extract", str(make_repo({})), "--config", str(cfg))
    assert code == EXIT_USAGE and "max_ast_nodes" in err
