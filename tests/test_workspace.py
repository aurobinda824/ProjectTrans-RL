"""Stage 7: target layout planning and the controlled translation workspace."""

from __future__ import annotations

import os

import pytest

from projecttrans_rl.config import TranslationConfig
from projecttrans_rl.environment.workspace import (
    LayoutError,
    TranslationWorkspace,
    WorkspaceError,
    plan_layout,
    validate_relative_path,
)

from translation_helpers import store_for


def test_layout_maps_modules_packages_and_keywords(make_repo, tmp_path):
    repo = make_repo({
        "pkg/__init__.py": "from .mod import f\n",
        "pkg/mod.py": "def f(): pass\n",
        "pkg/new.py": "X = 1\n",          # C++ keyword as a namespace component
        "my-script.py": "print(1)\n",     # not an importable module name
    })
    store = store_for(repo, tmp_path / "m")
    layouts, unmappable = plan_layout(store)
    mod = layouts["file:pkg/mod.py"]
    assert (mod.header_path, mod.source_file_path, mod.include_path, mod.namespace) == (
        "include/pkg/mod.hpp", "src/pkg/mod.cpp", "pkg/mod.hpp", "pkg::mod")
    init = layouts["file:pkg/__init__.py"]
    assert (init.header_path, init.namespace) == ("include/pkg/__init__.hpp", "pkg")
    assert layouts["file:pkg/new.py"].namespace == "pkg::new_"
    assert layouts["file:pkg/new.py"].header_path == "include/pkg/new.hpp"
    assert "file:my-script.py" in unmappable and "file:my-script.py" not in layouts


def test_layout_respects_configuration(make_repo, tmp_path):
    store = store_for(make_repo({"a/b.py": "x = 1\n"}), tmp_path / "m")
    cfg = TranslationConfig(include_dir="inc", source_dir="lib", header_extension=".h", source_extension=".cc")
    lay = plan_layout(store, cfg)[0]["file:a/b.py"]
    assert (lay.header_path, lay.source_file_path) == ("inc/a/b.h", "lib/a/b.cc")


def test_layout_collisions_are_errors(make_repo, tmp_path):
    # Two files whose module names differ only by case collide on
    # case-insensitive filesystems.
    store = store_for(make_repo({"pkg/Mod.py": "x = 1\n", "pkg/mod.py": "y = 2\n"}), tmp_path / "m")
    with pytest.raises(LayoutError, match="both map to"):
        plan_layout(store)


@pytest.mark.parametrize("bad", ["", "/abs/x.hpp", "C:/x.hpp", "a/../b.hpp", "./a.hpp", "a//b.hpp", "a\\b.hpp",
                                 "a/b\x00.hpp", "a/ b.hpp", "-flag.hpp/x"])
def test_unsafe_relative_paths_rejected(bad):
    with pytest.raises(WorkspaceError):
        validate_relative_path(bad)


def test_workspace_writes_atomically_and_hashes(tmp_path):
    ws = TranslationWorkspace(tmp_path / "ws")
    f = ws.write_text("include/pkg/mod.hpp", "#pragma once\n")
    assert f.bytes == 13 and len(f.sha256) == 64
    assert (tmp_path / "ws/include/pkg/mod.hpp").read_text() == "#pragma once\n"
    assert ws.read_text("include/pkg/mod.hpp") == "#pragma once\n"
    assert not [p for p in (tmp_path / "ws").rglob(".tmp-*")]
    ws.write_text("include/pkg/mod.hpp", "// v2\n")
    assert ws.read_text("include/pkg/mod.hpp") == "// v2\n"


def test_workspace_refuses_nonempty_or_symlinked_root(tmp_path):
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    with pytest.raises(WorkspaceError, match="not empty"):
        TranslationWorkspace(tmp_path / "full")
    TranslationWorkspace(tmp_path / "full", overwrite=True)
    (tmp_path / "real").mkdir()
    os.symlink(tmp_path / "real", tmp_path / "link")
    with pytest.raises(WorkspaceError, match="symlink"):
        TranslationWorkspace(tmp_path / "link")


def test_workspace_refuses_symlink_components(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    ws = TranslationWorkspace(tmp_path / "ws")
    os.symlink(outside, ws.root / "include")
    with pytest.raises(WorkspaceError, match="symlink"):
        ws.write_text("include/pkg/mod.hpp", "x")
    assert not list(outside.iterdir())
    os.symlink(outside / "target.cpp", ws.root / "evil.cpp")
    with pytest.raises(WorkspaceError, match="symlink"):
        ws.write_text("evil.cpp", "x")
    assert not (outside / "target.cpp").exists()
