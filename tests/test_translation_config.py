"""Stage 7: budget defaults/ceiling, translation config, provider helpers, CLI."""

from __future__ import annotations

import dataclasses
import io
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from projecttrans_rl.cli.main import EXIT_USAGE, main
from projecttrans_rl.config import (
    ConfigError,
    ContextConfig,
    GenerationConfig,
    ProjectConfig,
    TranslationConfig,
    config_from_dict,
    load_config,
)
from projecttrans_rl.translator.hf_qwen import (
    QwenHFProvider,
    build_generation_kwargs,
    finish_reason,
    runtime_report,
    trim_stop_tokens,
)
from projecttrans_rl.translator.prompts import PROMPT_VERSION, resolve_prompt_version
from projecttrans_rl.translator.provider import GenerationSettings, ProviderError


# -- budget policy ----------------------------------------------------------


def test_default_budget_is_16k_with_32k_experimental_maximum():
    cfg = ProjectConfig()
    assert cfg.context.max_tokens == 16000
    assert cfg.context.experimental_max_tokens == 32000
    assert max(cfg.context.budget_ladder) == 32000
    assert cfg.model.context_window == 40960
    assert load_config(Path(__file__).resolve().parents[1] / "configs" / "default.toml") == cfg


def test_32k_is_allowed_and_above_is_rejected():
    ok = config_from_dict({"context": {"max_tokens": 32000}})
    assert ok.context.max_tokens == 32000
    with pytest.raises(ConfigError, match="experimental_max_tokens"):
        config_from_dict({"context": {"max_tokens": 32001}})
    with pytest.raises(ConfigError, match="budget_ladder"):
        config_from_dict({"context": {"budget_ladder": [16000, 64000]}})
    # The ceiling is a ProjectConfig policy; standalone analysis contexts are not capped.
    assert ContextConfig(max_tokens=100_000).max_tokens == 100_000


def test_context_plus_generation_must_fit_model_window():
    config_from_dict({"context": {"max_tokens": 32000}, "generation": {"max_new_tokens": 8192}})
    with pytest.raises(ConfigError, match="context_window"):
        config_from_dict({"context": {"max_tokens": 32000}, "generation": {"max_new_tokens": 9000}})


@pytest.mark.parametrize("section, values, match", [
    ("translation", {"condition": "everything"}, "condition"),
    ("translation", {"max_attempts": 0}, "max_attempts"),
    ("translation", {"include_dir": "../inc"}, "include_dir"),
    ("translation", {"source_dir": "include"}, "must differ"),
    ("translation", {"header_extension": "hpp"}, "header_extension"),
    ("model", {"attn_implementation": "flash_attention_2"}, "attn_implementation"),
    ("model", {"device": -1}, "device"),
    ("generation", {"do_sample": True, "temperature": 0.0}, "temperature"),
    ("generation", {"top_k": -1}, "top_k"),
])
def test_invalid_stage7_settings_rejected(section, values, match):
    with pytest.raises(ConfigError, match=match):
        config_from_dict({section: values})


def test_prompt_version_resolution():
    assert resolve_prompt_version("unset") == PROMPT_VERSION
    assert resolve_prompt_version(PROMPT_VERSION) == PROMPT_VERSION
    with pytest.raises(ValueError):
        resolve_prompt_version("translate-module-v0")


# -- provider helpers (no torch needed) -----------------------------------


def settings(**kw) -> GenerationSettings:
    gen = dataclasses.replace(GenerationConfig(), **kw)
    return GenerationSettings.from_config(gen, ProjectConfig().model)


def test_greedy_kwargs_never_carry_sampling_defaults():
    kw = build_generation_kwargs(settings(), [151645, 151643], 151643)
    assert kw["do_sample"] is False and kw["num_beams"] == 1
    assert kw["temperature"] == 1.0 and kw["top_p"] == 1.0 and kw["top_k"] is None
    assert kw["max_new_tokens"] == 4096 and kw["eos_token_id"] == [151645, 151643]


def test_sampling_kwargs_when_requested():
    kw = build_generation_kwargs(settings(do_sample=True, temperature=0.7, top_p=0.8, top_k=20), [1], None)
    assert (kw["do_sample"], kw["temperature"], kw["top_p"], kw["top_k"], kw["pad_token_id"]) == (True, 0.7, 0.8, 20, 1)


def test_finish_reason_and_trimming():
    assert finish_reason([5, 6, 2], [2], 10) == "stop"
    assert finish_reason([5, 6, 7], [2], 3) == "length"
    assert trim_stop_tokens([5, 6, 2, 9], [2, 3]) == [5, 6]


def test_qwen_provider_without_gpu_stack_fails_clearly():
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False
    p = QwenHFProvider(ProjectConfig().model)
    assert p.metadata()["loaded"] is False
    with pytest.raises(ProviderError):
        p.count_prompt_tokens([], settings())
    if not has_torch:
        with pytest.raises(ProviderError, match="torch"):
            p.load()
    report = runtime_report()
    assert "packages" in report and isinstance(report["gpus"], list)


def test_qwen_provider_refuses_remote_code():
    model = dataclasses.replace(ProjectConfig().model, trust_remote_code=True)
    with pytest.raises(ProviderError, match="trust_remote_code"):
        QwenHFProvider(model).load()


def test_importing_package_does_not_import_ml_stack():
    code = textwrap.dedent("""
        import sys
        import projecttrans_rl.cli.main, projecttrans_rl.environment.runner
        import projecttrans_rl.translator.hf_qwen, projecttrans_rl.experiments.translation_baseline
        import projecttrans_rl.evaluator.evaluate, projecttrans_rl.experiments.translation_evaluation
        import projecttrans_rl.experiments.context_feasibility
        bad = [m for m in ("torch", "transformers", "bitsandbytes", "accelerate") if m in sys.modules]
        print(bad)
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# -- CLI ---------------------------------------------------------------------


def test_cli_translate_rejects_budget_above_ceiling(tmp_path):
    err = io.StringIO()
    rc = main(["translate", str(tmp_path / "nomanifest"), "--repo", str(tmp_path), "--out", str(tmp_path / "o"),
               "--max-tokens", "40000"], stdout=io.StringIO(), stderr=err)
    assert rc == EXIT_USAGE and "experimental_max_tokens" in err.getvalue()


def test_cli_translate_refuses_nonempty_output(tmp_path):
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "x").write_text("keep")
    err = io.StringIO()
    rc = main(["translate", str(tmp_path / "m"), "--repo", str(tmp_path), "--out", str(tmp_path / "o")],
              stdout=io.StringIO(), stderr=err)
    assert rc == EXIT_USAGE and "not empty" in err.getvalue()
    assert (tmp_path / "o" / "x").read_text() == "keep"


def test_translation_config_defaults():
    t = TranslationConfig()
    assert (t.condition, t.max_attempts, t.include_dir, t.source_dir) == ("project_context", 2, "include", "src")


# -- Phase 1 (Stage 7 finalization): effective tokenizer is unambiguous -----


def test_kaggle_config_uses_exact_qwen_tokenizer():
    root = Path(__file__).resolve().parents[1]
    kaggle = load_config(root / "configs" / "kaggle_t4.toml")
    assert kaggle.context.tokenizer == "qwen"
    assert kaggle == dataclasses.replace(ProjectConfig(), context=dataclasses.replace(ProjectConfig().context,
                                                                                    tokenizer="qwen"))
    assert load_config(root / "configs" / "default.toml").context.tokenizer == "approximate"
