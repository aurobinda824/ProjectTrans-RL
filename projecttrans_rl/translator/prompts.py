"""Versioned translation prompts and context conditions (Stage 7).

Controlled comparison (RESEARCH_PLAN §3): the system prompt, output format,
rules and generation settings are identical for every condition; only the
*context variable* changes:

* **A ``source_only``** - the target module source and its own target paths.
* **B ``manifest``** - A + static project facts about the target (overview:
  translation-order position, direct dependencies/dependants; analyzer notes;
  project translation order) + target paths of direct project dependencies.
* **C ``project_context``** - B + interfaces of dependency symbols the target
  uses, other dependency/dependant/neighbourhood interfaces, and the headers
  already generated for its dependencies in this run (``generated`` facts).

Every condition goes through the same token-budgeted context builder.
Changing any text in this module requires bumping :data:`PROMPT_VERSION`.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Sequence

from ..context.models import SECTION_ORDER, ContextBundle
from ..environment.workspace import TargetLayout
from .output import ACTION_TRANSLATE_MODULE, OUTPUT_SCHEMA_VERSION, FormatError

__all__ = [
    "CONDITION_LABELS",
    "CONDITION_SECTIONS",
    "PROMPT_VERSION",
    "Condition",
    "build_messages",
    "messages_sha256",
    "resolve_prompt_version",
    "system_prompt",
    "with_retry_note",
]

PROMPT_VERSION = "translate-module-v1"

Message = dict[str, str]


class Condition(str, Enum):
    SOURCE_ONLY = "source_only"
    MANIFEST = "manifest"
    PROJECT_CONTEXT = "project_context"


CONDITION_LABELS = {Condition.SOURCE_ONLY: "A", Condition.MANIFEST: "B", Condition.PROJECT_CONTEXT: "C"}

CONDITION_SECTIONS: dict[Condition, tuple[str, ...]] = {
    Condition.SOURCE_ONLY: ("target_source",),
    Condition.MANIFEST: ("target_source", "target_notes", "target_overview", "project_overview"),
    # "conventions" is excluded everywhere: configured conventions are part of
    # the fixed system prompt for all conditions instead.
    Condition.PROJECT_CONTEXT: tuple(s for s in SECTION_ORDER if s != "conventions"),
}


def resolve_prompt_version(configured: str) -> str:
    """``unset`` -> :data:`PROMPT_VERSION`; any other value must match it."""
    if configured in ("", "unset"):
        return PROMPT_VERSION
    if configured != PROMPT_VERSION:
        raise ValueError(f"generation.prompt_version={configured!r} but this code implements {PROMPT_VERSION!r}")
    return configured


_SYSTEM = """You are a careful software engineer migrating a Python 3 project to C++17, one module at a time.
You translate exactly one Python module into one C++17 header and one C++17 source file.

Rules:
1. Preserve the module's public names and observable behaviour as far as C++17 allows.
2. Put every declaration in the C++ namespace given for the module.
3. The header starts with `#pragma once`. The source file includes the module's own header using the include path given.
4. Include other project modules only through the include paths given to you. Otherwise use only the C++17 standard library; no third-party libraries.
5. Never use absolute include paths or `..` in include paths. Do not write file paths anywhere else: the orchestrator chooses where files are written.
6. Do not write a `main` function. Code under `if __name__ == "__main__":` is reported as unsupported.
7. If a construct cannot be translated faithfully (dynamic typing, generators, decorators with runtime effects, reflection, dynamic imports, unbounded integers, ...), still translate what you can and list each such construct in `unsupported_features`. Never omit code silently.
8. Do not invent project modules, functions or files that are not in the input.

Answer with exactly the following layout and nothing else. Each marker line stands alone on its own line:
=== METADATA ===
<one JSON object, see below>
=== HEADER ===
<complete C++17 header file>
=== SOURCE ===
<complete C++17 source file>
=== END ===

The METADATA JSON object has exactly these keys:
{"schema_version": "%(schema)s", "action": "%(action)s", "module_id": "<module id exactly as given>",
 "public_symbols": [{"python": "<public Python name>", "cpp": "<qualified C++ name>"}],
 "dependencies_used": ["<module id of each project module you include>"],
 "unsupported_features": [{"construct": "<what>", "reason": "<why>", "python_lines": "<start-end or empty>"}],
 "assumptions": ["<assumption>"],
 "confidence": "low" | "medium" | "high"}
"""


def system_prompt(conventions: str = "") -> str:
    text = _SYSTEM % {"schema": OUTPUT_SCHEMA_VERSION, "action": ACTION_TRANSLATE_MODULE}
    if conventions.strip():
        text += "\nProject C++ conventions (configured):\n" + conventions.strip() + "\n"
    return text


def _layout_block(target: TargetLayout, deps: Sequence[TargetLayout]) -> str:
    lines = [
        f"module_id: {target.module_id}",
        f"python module: {target.module_name} ({target.source_path})",
        f"C++ namespace: {target.namespace}",
        f'own include path: #include "{target.include_path}"',
    ]
    if deps:
        lines.append("project dependencies available to include:")
        for d in deps:
            lines.append(f'  - {d.module_id} ({d.module_name}): #include "{d.include_path}", namespace {d.namespace}')
    return "\n".join(lines)


def build_messages(
    bundle: ContextBundle,
    target: TargetLayout,
    condition: Condition,
    *,
    dependency_layouts: Sequence[TargetLayout] = (),
    conventions: str = "",
) -> list[Message]:
    """Chat messages for one module. ``dependency_layouts`` is ignored for
    condition A (it is project information)."""
    condition = Condition(condition)
    if bundle.sections is not None and tuple(bundle.sections) != CONDITION_SECTIONS[condition]:
        raise ValueError(f"context bundle sections {bundle.sections} do not match condition {condition.value}")
    deps = () if condition is Condition.SOURCE_ONLY else tuple(dependency_layouts)
    user = (
        f"Translate the Python module `{target.source_path}` to C++17.\n\n"
        f"## Target\n{_layout_block(target, deps)}\n\n"
        f"## Input\n{bundle.render()}\n"
        f"Answer now using the METADATA / HEADER / SOURCE / END layout. module_id is `{target.module_id}`."
    )
    return [{"role": "system", "content": system_prompt(conventions)}, {"role": "user", "content": user}]


def with_retry_note(messages: Sequence[Message], error: FormatError, attempt: int) -> list[Message]:
    """Messages for a retry after a recoverable format error. The previous
    (rejected) answer is not echoed back, which keeps the prompt size close to
    the first attempt; with greedy decoding the changed prompt is what makes a
    different answer possible."""
    out = [dict(m) for m in messages]
    out[-1]["content"] += (
        f"\n\nNote (attempt {attempt}): a previous answer was rejected by the output validator: "
        f"[{error.code}] {error.message}. Follow the required layout exactly."
    )
    return out


def messages_sha256(messages: Sequence[Message]) -> str:
    return hashlib.sha256(json.dumps(list(messages), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
