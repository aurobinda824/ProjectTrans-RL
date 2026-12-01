"""Stage 2: repository-level extraction, scanner integration and safe I/O."""

from __future__ import annotations

import json
import os
import shutil
import sys

import pytest

from projecttrans_rl.analyzer import (
    ExtractionStatus,
    extract_repository,
    scan_repository,
)
from projecttrans_rl.analyzer.safe_io import (
    UnsafePathError,
    read_file_in_repository,
    validate_relative_path,
)
from projecttrans_rl.config import AstConfig

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink/permission semantics")


def statuses(result) -> dict[str, ExtractionStatus]:
    return {m.path: m.status for m in result.modules}


def test_empty_repository(make_repo):
    r = extract_repository(make_repo({}))
    assert r.modules == () and r.diagnostics == () and not r.truncated
    assert r.stats()["modules"] == 0


def test_one_bad_file_does_not_abort(make_repo):
    repo = make_repo(
        {
            "pkg/__init__.py": "",
            "pkg/good.py": "def ok(): return 1\n",
            "pkg/broken.py": "def oops(:\n",
            "pkg/latin.py": "# -*- coding: latin-1 -*-\ns = 'caf\xe9'\n".encode("latin-1"),
            "pkg/undecodable.py": b"x = '\xff'\n",
            "pkg/stub.pyi": "def ok() -> int: ...\n",
            "README.md": "not python",
        }
    )
    r = extract_repository(repo)
    assert statuses(r) == {
        "pkg/__init__.py": ExtractionStatus.OK,
        "pkg/broken.py": ExtractionStatus.SYNTAX_ERROR,
        "pkg/good.py": ExtractionStatus.OK,
        "pkg/latin.py": ExtractionStatus.OK,
        "pkg/stub.pyi": ExtractionStatus.OK,
        "pkg/undecodable.py": ExtractionStatus.DECODE_ERROR,
    }
    good = r.get("pkg/good.py")
    assert good.get_function("ok").symbol_id == "sym:pkg/good.py::ok"
    assert good.file_id == "file:pkg/good.py"
    assert good.sha256 == r.scan.get("pkg/good.py").sha256
    assert r.get("pkg/latin.py").assignments[0].value == "'café'"
    assert r.get("pkg/broken.py").syntax_error.line == 1
    codes = {(d.path, d.code) for d in r.diagnostics}
    assert ("pkg/broken.py", "syntax_error") in codes
    assert ("pkg/undecodable.py", "decode_error") in codes
    assert r.stats()["modules_by_status"] == {"decode_error": 1, "ok": 4, "syntax_error": 1}


def test_ignored_secret_and_venv_files_are_never_extracted(make_repo):
    repo = make_repo(
        {
            "app.py": "x = 1\n",
            ".venv/lib/site-packages/evil.py": "x = 1\n",
            "myenv/pyvenv.cfg": "",
            "myenv/lib/thing.py": "",
            ".git/hooks/h.py": "",
            "secrets.py": "TOKEN = 'abc'\n",  # matches secrets.* pattern
        }
    )
    r = extract_repository(repo)
    assert [m.path for m in r.modules] == ["app.py"]
    assert "TOKEN" not in r.to_json()


def test_reuses_provided_scan(make_repo):
    repo = make_repo({"a.py": "def f(): pass\n"})
    scan = scan_repository(repo)
    r = extract_repository(repo, scan=scan)
    assert r.scan is scan
    assert r.get("a.py").get_function("f") is not None


def test_file_changed_after_scan_is_stale(make_repo):
    repo = make_repo({"a.py": "x = 1\n", "b.py": "y = 2\n"})
    scan = scan_repository(repo)
    (repo / "a.py").write_text("x = 2\n")  # same size, different content
    r = extract_repository(repo, scan=scan)
    assert statuses(r) == {"a.py": ExtractionStatus.STALE, "b.py": ExtractionStatus.OK}
    assert r.get("a.py").diagnostics[0].code == "file_changed_since_scan"


def test_file_deleted_after_scan_is_unreadable(make_repo):
    repo = make_repo({"a.py": "x = 1\n"})
    scan = scan_repository(repo)
    (repo / "a.py").unlink()
    r = extract_repository(repo, scan=scan)
    assert r.get("a.py").status is ExtractionStatus.UNREADABLE


@posix_only
def test_directory_swapped_for_symlink_after_scan_is_refused(make_repo, tmp_path):
    repo = make_repo({"pkg/mod.py": "SECRET = 1\n"})
    scan = scan_repository(repo)
    outside = tmp_path / "outside"
    shutil.copytree(repo / "pkg", outside)  # identical content/hash outside the repo
    shutil.rmtree(repo / "pkg")
    os.symlink(outside, repo / "pkg")
    r = extract_repository(repo, scan=scan)
    m = r.get("pkg/mod.py")
    assert m.status is ExtractionStatus.UNSAFE_PATH
    assert m.diagnostics[0].code == "unsafe_path"
    assert m.assignments == ()


@posix_only
def test_file_swapped_for_symlink_after_scan_is_refused(make_repo, tmp_path):
    repo = make_repo({"mod.py": "A = 1\n"})
    scan = scan_repository(repo)
    outside = tmp_path / "out.py"
    outside.write_text("A = 1\n")
    (repo / "mod.py").unlink()
    os.symlink(outside, repo / "mod.py")
    assert extract_repository(repo, scan=scan).get("mod.py").status is ExtractionStatus.UNSAFE_PATH


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX permissions not enforced",
)
def test_unreadable_after_scan(make_repo):
    repo = make_repo({"a.py": "x = 1\n"})
    scan = scan_repository(repo)
    (repo / "a.py").chmod(0)
    try:
        r = extract_repository(repo, scan=scan)
    finally:
        (repo / "a.py").chmod(0o644)
    assert r.get("a.py").status is ExtractionStatus.UNREADABLE


def test_total_time_budget(make_repo, monkeypatch):
    repo = make_repo({f"m{i}.py": "x = 1\n" for i in range(3)})
    scan = scan_repository(repo)
    import projecttrans_rl.analyzer.extraction as mod

    times = iter([0.0, 0.0] + [1e9] * 100)
    monkeypatch.setattr(mod.time, "monotonic", lambda: next(times))
    r = extract_repository(repo, scan=scan, ast_config=AstConfig(max_total_seconds=1))
    assert statuses(r) == {
        "m0.py": ExtractionStatus.OK,
        "m1.py": ExtractionStatus.SKIPPED_LIMIT,
        "m2.py": ExtractionStatus.SKIPPED_LIMIT,
    }
    assert r.truncated
    assert any(d.code == "ast_total_timeout" for d in r.diagnostics)


def test_deterministic_and_location_independent(make_repo):
    spec = {
        "pkg/__init__.py": "from .core import Engine\n",
        "pkg/core.py": "class Engine:\n    def __init__(self):\n        self.speed = 0\n",
        "bad.py": "def (\n",
    }
    a = extract_repository(make_repo(spec, name="r1/repo")).to_json()
    b = extract_repository(make_repo(spec, name="r2/repo")).to_json()
    assert a == b
    data = json.loads(a)
    assert data["kind"] == "projecttrans_rl.ast_extraction"
    assert data["schema_version"] == "1"
    assert data["evidence"] == "static_syntax_only"
    assert data["scan"]["kind"] == "projecttrans_rl.repository_scan"
    core = next(m for m in data["modules"] if m["path"] == "pkg/core.py")
    assert core["classes"][0]["instance_attribute_names"] == ["speed"]


def test_repository_source_is_never_executed(make_repo, tmp_path):
    marker = tmp_path / "executed"
    payload = f"open({str(marker)!r}, 'w').write('x')\n"
    repo = make_repo({"setup.py": payload, "conftest.py": payload, "pkg/__init__.py": payload, "pkg/__main__.py": payload})
    r = extract_repository(repo)
    assert all(m.status is ExtractionStatus.OK for m in r.modules)
    assert not marker.exists()


# --------------------------------------------------------------------------
# safe_io
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel",
    ["", "/etc/passwd", "../x.py", "a/../../x.py", "a//b.py", "./a.py", "a/./b.py", "C:/x.py", "a\\b.py", "a\x00.py"],
)
def test_validate_relative_path_rejects(rel):
    with pytest.raises(UnsafePathError):
        validate_relative_path(rel)


def test_validate_relative_path_accepts():
    assert validate_relative_path("pkg/sub/mod.py") == ["pkg", "sub", "mod.py"]
    assert validate_relative_path("..hidden.py") == ["..hidden.py"]


def test_read_file_in_repository_reads_and_bounds(make_repo):
    repo = make_repo({"pkg/a.py": "0123456789"})
    root = os.path.realpath(repo)
    assert read_file_in_repository(root, "pkg/a.py", 100) == b"0123456789"
    assert read_file_in_repository(root, "pkg/a.py", 4) == b"01234"  # limit + 1 to detect growth
    with pytest.raises(UnsafePathError):
        read_file_in_repository(root, "../outside.py", 100)
    with pytest.raises(OSError):
        read_file_in_repository(root, "pkg", 100)  # directory, not a regular file


@posix_only
def test_read_file_in_repository_refuses_symlinks(make_repo, tmp_path):
    repo = make_repo({"real/a.py": "x"})
    os.symlink(repo / "real", repo / "linkdir")
    os.symlink(repo / "real" / "a.py", repo / "link.py")
    root = os.path.realpath(repo)
    with pytest.raises(UnsafePathError):
        read_file_in_repository(root, "linkdir/a.py", 100)
    with pytest.raises(UnsafePathError):
        read_file_in_repository(root, "link.py", 100)
