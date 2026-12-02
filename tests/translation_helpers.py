"""Helpers for Stage 7 translation tests (scripted model responses)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from projecttrans_rl.analyzer import extract_repository, resolve_project
from projecttrans_rl.analyzer.manifest import build_manifest, write_manifest
from projecttrans_rl.analyzer.store import AnalysisStore

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "tiny_geometry"


def store_for(repo: Path, out: Path) -> AnalysisStore:
    ast = extract_repository(repo)
    return AnalysisStore.open(write_manifest(build_manifest(resolve_project(ast), ast), out))


def metadata(module_id: str, **over) -> dict:
    meta = {
        "schema_version": "1",
        "action": "TRANSLATE_MODULE",
        "module_id": module_id,
        "public_symbols": [],
        "dependencies_used": [],
        "unsupported_features": [],
        "assumptions": [],
        "confidence": "medium",
    }
    meta.update(over)
    return meta


def response(module_id: str, header: str = "#pragma once\nnamespace m {}\n",
             source: str = '#include "m.hpp"\n', meta: dict | None = None) -> str:
    return (f"=== METADATA ===\n{json.dumps(meta or metadata(module_id))}\n=== HEADER ===\n{header}\n"
            f"=== SOURCE ===\n{source}\n=== END ===\n")


def target_of(messages) -> tuple[str, str, str]:
    """(module_id, own include path, namespace) from a Stage 7 user prompt."""
    user = messages[-1]["content"]
    mid = re.search(r"^module_id: (.+)$", user, re.M).group(1)
    inc = re.search(r'own include path: #include "(.+)"', user).group(1)
    ns = re.search(r"^C\+\+ namespace: (.+)$", user, re.M).group(1)
    return mid, inc, ns


def echo_valid(messages, _idx: int = 0) -> str:
    """A valid response for whatever module the prompt asks for."""
    mid, inc, ns = target_of(messages)
    name = mid.rsplit("/", 1)[-1].removesuffix(".py")
    meta = metadata(mid, public_symbols=[{"python": "Vec2", "cpp": f"{ns}::Vec2"}])
    return response(mid, header=f"#pragma once\nnamespace {ns} {{\nint {name}_marker();\n}}\n",
                    source=f'#include "{inc}"\nnamespace {ns} {{\nint {name}_marker() {{ return 1; }}\n}}\n',
                    meta=meta)
