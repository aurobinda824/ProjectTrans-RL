"""Stage 1 repository scanner tests."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from projecttrans_rl.analyzer import (
    FileKind,
    PackageKind,
    ScanError,
    SkipReason,
    scan_repository,
)
from projecttrans_rl.config import ScannerConfig

needs_symlinks = pytest.mark.skipif(
    sys.platform == "win32", reason="symlink creation needs privileges on Windows"
)


def _skipped(result, reason: SkipReason) -> set[str]:
    return {s.path for s in result.skipped if s.reason == reason}


def _codes(result) -> set[str]:
    return {d.code for d in result.diagnostics}


def _mods(result, path: str) -> set[str]:
    rec = result.get(path)
    assert rec is not None, path
    return {c.module_name for c in rec.module_candidates}


# --------------------------------------------------------------------------
# Basic layouts
# --------------------------------------------------------------------------


def test_empty_repository(make_repo):
    result = scan_repository(make_repo({}))
    assert result.files == ()
    assert result.packages == ()
    assert result.skipped == ()
    assert result.diagnostics == ()
    assert result.truncated is False
    assert result.source_roots == (".",)
    assert result.stats()["files"] == 0


def test_flat_project(make_repo):
    repo = make_repo(
        {
            "main.py": "import util\nprint(util.x)\n",
            "util.py": "x = 1",
            "README.md": "# hi\n",
            "requirements.txt": "",
            "test_util.py": "def test(): pass\n",
        }
    )
    result = scan_repository(repo)
    assert [f.path for f in result.files] == [
        "README.md",
        "main.py",
        "requirements.txt",
        "test_util.py",
        "util.py",
    ]
    main = result.get("main.py")
    assert main.file_id == "file:main.py"
    assert main.kind is FileKind.PYTHON_SOURCE
    assert main.line_count == 2
    assert main.encoding == "utf-8"
    assert main.decodable is True
    assert result.get("util.py").line_count == 1  # no trailing newline
    assert _mods(result, "main.py") == {"main"}
    assert result.get("requirements.txt").is_config
    assert result.get("requirements.txt").kind is FileKind.CONFIG
    assert result.get("test_util.py").is_test
    assert not main.is_test
    assert result.get("README.md").kind is FileKind.OTHER
    assert result.get("README.md").module_candidates == ()
    assert result.packages == ()


def test_nested_packages_and_init(make_repo):
    repo = make_repo(
        {
            "pkg/__init__.py": "",
            "pkg/core.py": "",
            "pkg/sub/__init__.py": "from .leaf import f\n",
            "pkg/sub/leaf.py": "def f(): ...\n",
            "pkg/sub/leaf.pyi": "def f() -> None: ...\n",
        }
    )
    result = scan_repository(repo)
    pkgs = {p.path: p for p in result.packages}
    assert set(pkgs) == {"pkg", "pkg/sub"}
    assert all(p.kind is PackageKind.REGULAR for p in pkgs.values())
    assert pkgs["pkg/sub"].package_id == "pkg:pkg/sub"
    assert {c.module_name for c in pkgs["pkg/sub"].name_candidates} == {"pkg.sub"}
    # __init__.py maps to the package itself.
    assert _mods(result, "pkg/__init__.py") == {"pkg"}
    assert _mods(result, "pkg/sub/__init__.py") == {"pkg.sub"}
    assert _mods(result, "pkg/sub/leaf.py") == {"pkg.sub.leaf"}
    assert result.get("pkg/sub/leaf.pyi").kind is FileKind.PYTHON_STUB
    assert _mods(result, "pkg/sub/leaf.pyi") == {"pkg.sub.leaf"}


def test_namespace_package(make_repo):
    repo = make_repo(
        {
            "ns/plugin_a/__init__.py": "",
            "ns/plugin_a/a.py": "",
            "ns/helpers.py": "",
            "data/notes.txt": "x",
        }
    )
    result = scan_repository(repo)
    pkgs = {p.path: p.kind for p in result.packages}
    assert pkgs == {
        "ns": PackageKind.NAMESPACE_CANDIDATE,
        "ns/plugin_a": PackageKind.REGULAR,
    }
    assert _mods(result, "ns/helpers.py") == {"ns.helpers"}
    # Directory with no Python content is not a package.
    assert "data" not in pkgs


def test_non_identifier_directories_get_no_module_name(make_repo):
    repo = make_repo({"my-scripts/run.py": "", "class/x.py": ""})
    result = scan_repository(repo)
    assert result.get("my-scripts/run.py").module_candidates == ()
    assert result.get("class/x.py").module_candidates == ()  # keyword
    assert result.packages == ()


def test_src_layout_gives_multiple_candidates(make_repo):
    repo = make_repo({"src/mypkg/__init__.py": "", "src/mypkg/mod.py": "", "tests/test_mod.py": ""})
    result = scan_repository(repo)
    assert result.source_roots == (".", "src")
    # Ambiguity is preserved, not guessed.
    assert _mods(result, "src/mypkg/mod.py") == {"mypkg.mod", "src.mypkg.mod"}
    assert result.get("tests/test_mod.py").is_test


def test_src_layout_detection_can_be_disabled(make_repo):
    repo = make_repo({"src/mypkg/__init__.py": ""})
    result = scan_repository(repo, ScannerConfig(auto_detect_src_layout=False))
    assert result.source_roots == (".",)


def test_extra_source_root_missing_is_reported(make_repo):
    repo = make_repo({"lib/a.py": ""})
    result = scan_repository(repo, ScannerConfig(extra_source_roots=("lib", "nope")))
    assert result.source_roots == (".", "lib")
    assert _mods(result, "lib/a.py") == {"a", "lib.a"}
    assert "source_root_missing" in _codes(result)


def test_root_init_is_reported(make_repo):
    repo = make_repo({"__init__.py": "", "a.py": ""})
    result = scan_repository(repo)
    assert "root_is_package" in _codes(result)
    assert result.get("__init__.py").module_candidates == ()


def test_config_and_test_detection(make_repo):
    repo = make_repo(
        {
            "pyproject.toml": "",
            "setup.py": "",
            "setup.cfg": "",
            "requirements-dev.txt": "",
            "tox.ini": "",
            "tests/conftest.py": "",
            "tests/helpers.py": "",
            "pkg/thing_test.py": "",
            "pkg/thing.py": "",
            "notebook.ipynb": "{}",
            "pkg/_speedups.so": b"\x7fELF",
        }
    )
    result = scan_repository(repo)
    assert {f.path for f in result.files if f.is_config} == {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "requirements-dev.txt",
        "tox.ini",
    }
    assert result.get("setup.py").kind is FileKind.PYTHON_SOURCE
    assert {f.path for f in result.files if f.is_test} == {
        "tests/conftest.py",
        "tests/helpers.py",
        "pkg/thing_test.py",
    }
    assert result.get("notebook.ipynb").kind is FileKind.NOTEBOOK
    assert result.get("pkg/_speedups.so").kind is FileKind.NATIVE_EXTENSION


# --------------------------------------------------------------------------
# Exclusions
# --------------------------------------------------------------------------


def test_vcs_venv_and_site_packages_excluded(make_repo):
    repo = make_repo(
        {
            "app.py": "",
            ".git/config": "",
            ".git/hooks/pre-commit.py": "",
            ".venv/lib/python3.12/site-packages/evil.py": "",
            "venv/bin/activate": "",
            # A virtualenv under an arbitrary name is detected via pyvenv.cfg.
            "myenv/pyvenv.cfg": "home = /usr/bin\n",
            "myenv/lib/python3.12/site-packages/requests/__init__.py": "",
            "condaenv/conda-meta/history": "",
            "condaenv/lib/x.py": "",
            "vendor/site-packages/lib.py": "",
            "pkg/__pycache__/mod.cpython-312.pyc": b"\x00",
            "pkg/__init__.py": "",
            "pkg/mod.pyc": b"\x00",
            "node_modules/a/index.py": "",
            "build/lib/pkg/__init__.py": "",
            "mypkg.egg-info/PKG-INFO": "",
        }
    )
    result = scan_repository(repo)
    paths = {f.path for f in result.files}
    assert paths == {"app.py", "pkg/__init__.py"}
    assert not any("site-packages" in p for p in paths)
    assert _skipped(result, SkipReason.IGNORED_DIR) >= {
        ".git",
        ".venv",
        "venv",
        "vendor/site-packages",
        "pkg/__pycache__",
        "node_modules",
        "build",
    }
    assert _skipped(result, SkipReason.VIRTUALENV) == {"myenv", "condaenv"}
    assert _skipped(result, SkipReason.IGNORED_PATTERN) == {"mypkg.egg-info", "pkg/mod.pyc"}
    # Ignored directories are pruned, not descended into.
    assert not any(s.path.startswith(".git/") for s in result.skipped)


def test_venv_detection_can_be_disabled(make_repo):
    repo = make_repo({"myenv/pyvenv.cfg": "", "myenv/x.py": ""})
    result = scan_repository(repo, ScannerConfig(detect_virtualenvs=False))
    assert result.get("myenv/x.py") is not None


def test_custom_ignore_patterns(make_repo):
    repo = make_repo(
        {
            "a.py": "",
            "docs/conf.py": "",
            "pkg/generated_pb2.py": "",
            "pkg/keep.py": "",
            "examples/": "",
            "examples/demo.py": "",
            "data/": "",
        }
    )
    cfg = ScannerConfig(extra_ignore_patterns=("docs/", "*_pb2.py", "examples/*", "# comment", ""))
    result = scan_repository(repo, cfg)
    assert {f.path for f in result.files} == {"a.py", "pkg/keep.py"}
    ignored = {s.path: s.detail for s in result.skipped if s.reason is SkipReason.IGNORED_PATTERN}
    assert ignored == {"docs": "docs/", "pkg/generated_pb2.py": "*_pb2.py", "examples/demo.py": "examples/*"}


def test_dir_only_pattern_does_not_match_files(make_repo):
    repo = make_repo({"docs": "a file named docs"})
    result = scan_repository(repo, ScannerConfig(extra_ignore_patterns=("docs/",)))
    assert result.get("docs") is not None


def test_secret_files_are_skipped_and_never_hashed(make_repo):
    repo = make_repo(
        {
            "app.py": "",
            ".env": "HF_TOKEN=hf_secret",
            "deploy/server.pem": "-----BEGIN",
            "keys/id_rsa": "x",
            "kaggle.json": '{"key": "k"}',
        }
    )
    result = scan_repository(repo)
    assert {f.path for f in result.files} == {"app.py"}
    assert _skipped(result, SkipReason.SECRET_CANDIDATE) == {
        ".env",
        "deploy/server.pem",
        "keys/id_rsa",
        "kaggle.json",
    }
    assert "hf_secret" not in result.to_json()


# --------------------------------------------------------------------------
# Symlinks
# --------------------------------------------------------------------------


@needs_symlinks
def test_symlinks_are_never_followed(make_repo, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("STOLEN = 1\n")
    repo = make_repo({"pkg/__init__.py": "", "pkg/real.py": "x = 1\n"})
    os.symlink(outside, repo / "escape_dir")
    os.symlink(outside / "secret.py", repo / "escape_file.py")
    os.symlink(repo / "pkg" / "real.py", repo / "pkg" / "alias.py")
    os.symlink(repo / "pkg", repo / "pkg_alias")
    os.symlink(repo / "missing.py", repo / "broken.py")
    # Relative symlink escaping via "..".
    os.symlink("../outside/secret.py", repo / "rel_escape.py")

    result = scan_repository(repo)
    paths = {f.path for f in result.files}
    assert paths == {"pkg/__init__.py", "pkg/real.py"}
    assert _skipped(result, SkipReason.SYMLINK_ESCAPE) == {"escape_dir", "escape_file.py", "rel_escape.py"}
    internal = {s.path: s.detail for s in result.skipped if s.reason is SkipReason.SYMLINK_INTERNAL}
    assert internal == {"pkg/alias.py": "-> pkg/real.py", "pkg_alias": "-> pkg"}
    assert _skipped(result, SkipReason.BROKEN_SYMLINK) == {"broken.py"}
    assert "symlink_escape" in _codes(result)
    out = result.to_json()
    assert "STOLEN" not in out
    assert str(outside) not in out  # host paths are not leaked


@needs_symlinks
def test_symlinked_root_is_resolved(make_repo, tmp_path):
    repo = make_repo({"a.py": ""})
    link = tmp_path / "link_to_repo"
    os.symlink(repo, link)
    result = scan_repository(link)
    assert [f.path for f in result.files] == ["a.py"]
    assert result.root_name == "repo"


# --------------------------------------------------------------------------
# Encodings and unreadable files
# --------------------------------------------------------------------------


def test_non_utf8_with_coding_declaration(make_repo):
    repo = make_repo({"latin.py": "# -*- coding: latin-1 -*-\nname = 'caf\xe9'\n".encode("latin-1")})
    result = scan_repository(repo)
    rec = result.get("latin.py")
    assert rec.encoding == "iso-8859-1"
    assert rec.decodable is True
    assert rec.line_count == 2
    assert result.diagnostics == ()


def test_utf8_bom(make_repo):
    repo = make_repo({"bom.py": b"\xef\xbb\xbfx = 1\n"})
    rec = scan_repository(repo).get("bom.py")
    assert rec.encoding == "utf-8-sig"
    assert rec.decodable is True


def test_invalid_bytes_produce_structured_diagnostic(make_repo):
    repo = make_repo(
        {
            "bad.py": b"x = '\xff\xfe'\n",
            "bad_cookie.py": b"# -*- coding: no-such-codec -*-\nx = 1\n",
            "good.py": "y = 2\n",
            "blob.bin": b"\xff\x00\xfe",  # non-Python binaries are fine
        }
    )
    result = scan_repository(repo)
    assert result.get("bad.py").decodable is False
    assert result.get("bad.py").line_count is None
    assert result.get("bad.py").sha256  # still hashed and listed
    assert result.get("bad_cookie.py").decodable is False
    assert result.get("good.py").decodable is True
    assert result.get("blob.bin").decodable is None
    decode = {d.path for d in result.diagnostics if d.code == "decode_error"}
    assert decode == {"bad.py", "bad_cookie.py"}
    assert all(d.severity.value == "warning" for d in result.diagnostics)


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX permissions not enforced (Windows or root)",
)
def test_unreadable_file_and_directory(make_repo):
    repo = make_repo({"ok.py": "", "locked.py": "x = 1\n", "private/inner.py": ""})
    (repo / "locked.py").chmod(0)
    (repo / "private").chmod(0)
    try:
        result = scan_repository(repo)
    finally:
        (repo / "locked.py").chmod(0o644)
        (repo / "private").chmod(0o755)
    assert {f.path for f in result.files} == {"ok.py"}
    assert _skipped(result, SkipReason.UNREADABLE) == {"locked.py", "private"}
    assert {"unreadable_file", "unreadable_directory"} <= _codes(result)
    assert result.truncated is False


# --------------------------------------------------------------------------
# Limits
# --------------------------------------------------------------------------


def test_file_size_limit(make_repo):
    repo = make_repo({"small.py": "x = 1\n", "huge.py": "#" * 200})
    result = scan_repository(repo, ScannerConfig(max_file_size_bytes=100))
    assert result.get("huge.py") is None
    assert _skipped(result, SkipReason.TOO_LARGE) == {"huge.py"}
    assert "file_too_large" in _codes(result)
    assert result.truncated is False


def test_file_count_limit_truncates(make_repo):
    repo = make_repo({f"m{i}.py": "" for i in range(10)})
    result = scan_repository(repo, ScannerConfig(max_files=3))
    assert len(result.files) == 3
    assert [f.path for f in result.files] == ["m0.py", "m1.py", "m2.py"]  # deterministic
    assert result.truncated is True
    assert "file_limit_reached" in _codes(result)


def test_depth_limit(make_repo):
    repo = make_repo({"a/b/c/d.py": "", "top.py": ""})
    result = scan_repository(repo, ScannerConfig(max_depth=2))
    assert result.get("top.py") is not None
    assert result.get("a/b/c/d.py") is None
    assert _skipped(result, SkipReason.DEPTH_LIMIT) == {"a/b/c"}
    assert result.truncated is True


def test_scan_timeout(make_repo, monkeypatch):
    repo = make_repo({"a.py": "", "b.py": ""})
    import projecttrans_rl.analyzer.scanner as scanner_mod

    clock = iter([0.0] + [1e9] * 100)
    monkeypatch.setattr(scanner_mod.time, "monotonic", lambda: next(clock))
    result = scan_repository(repo, ScannerConfig(max_scan_seconds=1))
    assert result.truncated is True
    assert "scan_timeout" in _codes(result)


# --------------------------------------------------------------------------
# Root errors, determinism, serialization
# --------------------------------------------------------------------------


def test_missing_root_raises(tmp_path):
    with pytest.raises(ScanError, match="does not exist"):
        scan_repository(tmp_path / "nope")


def test_file_root_raises(tmp_path):
    f = tmp_path / "file.py"
    f.write_text("")
    with pytest.raises(ScanError, match="not a directory"):
        scan_repository(f)


def test_deterministic_and_location_independent(make_repo):
    spec = {
        "z.py": "",
        "a/__init__.py": "",
        "a/b.py": "import z\n",
        "c/d/e.py": "",
        ".git/HEAD": "",
        "README.md": "x",
    }
    r1 = scan_repository(make_repo(spec, name="repo"))
    r2 = scan_repository(make_repo(spec, name="other_parent/repo"))
    assert r1.to_json() == r2.to_json()
    data = json.loads(r1.to_json())
    assert data["schema_version"] == "1"
    assert data["kind"] == "projecttrans_rl.repository_scan"
    assert [f["path"] for f in data["files"]] == sorted(f["path"] for f in data["files"])
    assert all(not f["path"].startswith("/") and "\\" not in f["path"] for f in data["files"])
    assert all(f["file_id"] == "file:" + f["path"] for f in data["files"])


def test_config_fingerprint_changes_with_config(make_repo):
    repo = make_repo({"a.py": ""})
    a = scan_repository(repo)
    b = scan_repository(repo, ScannerConfig(max_files=5))
    assert a.config_fingerprint != b.config_fingerprint
    assert a.config_fingerprint == scan_repository(repo).config_fingerprint


def test_scanner_does_not_execute_code(make_repo, tmp_path):
    marker = tmp_path / "executed"
    payload = f"open({str(marker)!r}, 'w').write('x')\n"
    repo = make_repo({"__init__.py": payload, "setup.py": payload, "conftest.py": payload, "pkg/__init__.py": payload})
    scan_repository(repo)
    assert not marker.exists()
