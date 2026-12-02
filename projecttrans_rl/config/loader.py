"""Load :class:`ProjectConfig` from TOML with strict key validation."""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path
from typing import Any, TypeVar

from .schema import (
    AstConfig,
    ContextConfig,
    ConfigError,
    GenerationConfig,
    ModelConfig,
    ProjectConfig,
    ResolutionConfig,
    ScannerConfig,
    TranslationConfig,
    EvaluatorConfig,
)

T = TypeVar("T")

_SECTIONS: dict[str, type] = {
    "scanner": ScannerConfig,
    "ast": AstConfig,
    "resolution": ResolutionConfig,
    "context": ContextConfig,
    "model": ModelConfig,
    "generation": GenerationConfig,
    "translation": TranslationConfig,
    "evaluator": EvaluatorConfig,
}


def _build_section(cls: type[T], section: str, raw: Any) -> T:
    if not isinstance(raw, dict):
        raise ConfigError(f"[{section}] must be a table")
    known = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ConfigError(f"Unknown key(s) in [{section}]: {', '.join(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        default = getattr(cls(), key)  # type: ignore[call-arg]
        if isinstance(default, tuple):
            item_type = type(default[0]) if default else str
            if item_type is int:
                if not isinstance(value, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
                    raise ConfigError(f"[{section}].{key} must be a list of integers")
            elif not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ConfigError(f"[{section}].{key} must be a list of strings")
            value = tuple(value)
        elif isinstance(default, bool):
            if not isinstance(value, bool):
                raise ConfigError(f"[{section}].{key} must be a boolean")
        elif isinstance(default, int) and not isinstance(default, bool):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ConfigError(f"[{section}].{key} must be an integer")
        elif isinstance(default, float):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ConfigError(f"[{section}].{key} must be a number")
            value = float(value)
        elif isinstance(default, str) or default is None:
            if not isinstance(value, str):
                raise ConfigError(f"[{section}].{key} must be a string")
        kwargs[key] = value
    return cls(**kwargs)


def config_from_dict(data: dict[str, Any]) -> ProjectConfig:
    """Build a validated :class:`ProjectConfig` from a parsed mapping.

    Missing sections/keys take defaults; unknown sections/keys are rejected.
    """
    unknown = sorted(set(data) - set(_SECTIONS) - {"schema_version"})
    if unknown:
        raise ConfigError(f"Unknown top-level config key(s): {', '.join(unknown)}")
    kwargs: dict[str, Any] = {}
    if "schema_version" in data:
        kwargs["schema_version"] = str(data["schema_version"])
    for name, cls in _SECTIONS.items():
        if name in data:
            kwargs[name] = _build_section(cls, name, data[name])
    return ProjectConfig(**kwargs)


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """Load a TOML config file, or return defaults when ``path`` is ``None``."""
    if path is None:
        return ProjectConfig()
    p = Path(path)
    try:
        with p.open("rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {p}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {p}: {exc}") from exc
    return config_from_dict(data)
