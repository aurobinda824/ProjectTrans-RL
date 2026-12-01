from __future__ import annotations

from pathlib import Path

import pytest

from projecttrans_rl.config import (
    ConfigError,
    ModelConfig,
    ProjectConfig,
    ScannerConfig,
    config_from_dict,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_defaults_record_fixed_project_choices():
    cfg = ProjectConfig()
    assert cfg.model.model_id == "Qwen/Qwen3-8B"
    assert cfg.model.bnb_4bit_quant_type == "nf4"
    assert cfg.model.compute_dtype == "float16"
    assert cfg.model.trust_remote_code is False
    assert cfg.generation.do_sample is False


def test_shipped_default_config_loads_and_matches_defaults():
    cfg = load_config(REPO_ROOT / "configs" / "default.toml")
    assert cfg == ProjectConfig()
    assert cfg.fingerprint() == ProjectConfig().fingerprint()


def test_unknown_keys_rejected():
    with pytest.raises(ConfigError, match="Unknown key"):
        config_from_dict({"scanner": {"max_filez": 3}})
    with pytest.raises(ConfigError, match="Unknown top-level"):
        config_from_dict({"rl": {}})


@pytest.mark.parametrize(
    "data, match",
    [
        ({"scanner": {"max_files": 0}}, "max_files"),
        ({"scanner": {"max_files": "10"}}, "integer"),
        ({"scanner": {"max_files": True}}, "integer"),
        ({"scanner": {"extra_ignore_patterns": "x"}}, "list of strings"),
        ({"scanner": {"extra_source_roots": ["../outside"]}}, "inside the repository"),
        ({"scanner": {"python_extensions": ["py"]}}, "start with"),
        ({"model": {"compute_dtype": "bfloat16"}}, "bfloat16"),
        ({"model": {"revision": 5}}, "string"),
        ({"generation": {"top_p": 0}}, "top_p"),
        ({"schema_version": "99"}, "schema_version"),
    ],
)
def test_invalid_values_rejected(data, match):
    with pytest.raises(ConfigError, match=match):
        config_from_dict(data)


def test_partial_config_merges_with_defaults(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[scanner]\nextra_ignore_patterns = ["docs/"]\nmax_scan_seconds = 5\n')
    cfg = load_config(p)
    assert cfg.scanner.extra_ignore_patterns == ("docs/",)
    assert cfg.scanner.max_scan_seconds == 5.0
    assert cfg.scanner.ignore_dir_names == ScannerConfig().ignore_dir_names
    assert cfg.model == ModelConfig()


def test_missing_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("[scanner\n")
    with pytest.raises(ConfigError, match="Invalid TOML"):
        load_config(bad)
