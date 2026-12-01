from __future__ import annotations

import io
import json
import subprocess
import sys

from projecttrans_rl import __version__
from projecttrans_rl.cli.main import EXIT_OK, EXIT_TRUNCATED, EXIT_USAGE, main


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_no_args_prints_help():
    code, out, _ = run()
    assert code == EXIT_OK
    assert "scan" in out and "show-config" in out


def test_version():
    code, out, _ = run("version")
    assert code == EXIT_OK and out.strip() == __version__


def test_scan_text(make_repo):
    repo = make_repo({"pkg/__init__.py": "", "pkg/m.py": "", ".git/HEAD": "", "bad.py": b"\xff\n"})
    code, out, _ = run("scan", str(repo), "--list-skipped")
    assert code == EXIT_OK
    assert "pkg/m.py  -> pkg.m" in out
    assert "regular" in out
    assert "ignored_dir        .git" in out
    assert "decode_error" in out
    assert "UNDECODABLE" in out


def test_scan_json_to_file_and_exclude(make_repo, tmp_path):
    repo = make_repo({"a.py": "", "gen/b.py": ""})
    out_file = tmp_path / "out" / "scan.json"
    code, out, _ = run("scan", str(repo), "--format", "json", "-o", str(out_file), "--exclude", "gen/")
    assert code == EXIT_OK and out == ""
    data = json.loads(out_file.read_text())
    assert [f["path"] for f in data["files"]] == ["a.py"]


def test_scan_missing_repo_is_usage_error(tmp_path):
    code, _, err = run("scan", str(tmp_path / "missing"))
    assert code == EXIT_USAGE
    assert "does not exist" in err


def test_scan_bad_config_is_usage_error(make_repo, tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("[scanner]\nbogus = 1\n")
    code, _, err = run("scan", str(make_repo({})), "--config", str(cfg))
    assert code == EXIT_USAGE and "config error" in err


def test_scan_truncated_exit_code(make_repo, tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("[scanner]\nmax_files = 1\n")
    code, _, err = run("scan", str(make_repo({"a.py": "", "b.py": ""})), "--config", str(cfg))
    assert code == EXIT_TRUNCATED and "truncated" in err


def test_show_config():
    code, out, _ = run("show-config")
    assert code == EXIT_OK
    assert json.loads(out)["model"]["model_id"] == "Qwen/Qwen3-8B"


def test_module_entry_point_help():
    proc = subprocess.run(
        [sys.executable, "-m", "projecttrans_rl", "--help"], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0
    assert "projecttrans" in proc.stdout
