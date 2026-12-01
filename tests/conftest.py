from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

TreeSpec = dict[str, "str | bytes"]


def _write_tree(root: Path, spec: TreeSpec) -> Path:
    """Create files from ``{"rel/path.py": content}``. Paths ending in "/"
    create empty directories."""
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in spec.items():
        p = root / rel
        if rel.endswith("/"):
            p.mkdir(parents=True, exist_ok=True)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    return root


@pytest.fixture
def make_repo(tmp_path: Path) -> Callable[[TreeSpec], Path]:
    def factory(spec: TreeSpec, name: str = "repo") -> Path:
        return _write_tree(tmp_path / name, spec)

    return factory
