"""Stage 7: structured output parsing and validation (no model)."""

from __future__ import annotations

import json

import pytest

from projecttrans_rl.translator.output import parse_translation_output

from translation_helpers import metadata, response

MID = "file:pkg/mod.py"


def parse(text: str, **kw):
    kw.setdefault("expected_module_id", MID)
    return parse_translation_output(text, **kw)


def test_valid_response_parses_with_all_fields():
    meta = metadata(MID, public_symbols=[{"python": "f", "cpp": "pkg::mod::f"}],
                    dependencies_used=["file:pkg/dep.py"],
                    unsupported_features=[{"construct": "generator", "reason": "no coroutines", "python_lines": "3-5"}],
                    assumptions=["ints fit in int64"], confidence="high")
    out = parse(response(MID, source='#include "pkg/mod.hpp"\n', meta=meta), own_include_path="pkg/mod.hpp")
    assert out.ok and out.error is None
    a = out.action
    assert a.module_id == MID and a.confidence == "high"
    assert a.public_symbols[0].cpp == "pkg::mod::f"
    assert a.unsupported_features[0].python_lines == "3-5"
    assert a.header.startswith("#pragma once") and a.header.endswith("\n")
    assert a.warnings == ()
    assert "header" not in a.metadata_dict()


def test_thinking_block_and_fences_are_tolerated_and_recorded():
    body = response(MID, header="```cpp\n#pragma once\nint f();\n```", source="```\nint f() { return 1; }\n```")
    out = parse("<think>\nplan the translation\n</think>\n\n" + body)
    assert out.ok
    assert out.thinking_chars > 0
    assert "stripped_code_fence:header" in out.warnings and "stripped_code_fence:source" in out.warnings
    assert "```" not in out.action.header + out.action.source


def test_text_outside_markers_and_unknown_keys_are_warnings():
    meta = metadata(MID, explanation="extra")
    out = parse("Sure! Here it is.\n" + response(MID, meta=meta) + "Hope this helps.\n")
    assert out.ok
    assert {"text_before_metadata", "text_after_end", "unknown_metadata_keys:explanation"} <= set(out.warnings)


def test_missing_include_guard_and_own_header_are_warnings():
    out = parse(response(MID, header="int f();", source="int f() { return 1; }"), own_include_path="pkg/mod.hpp")
    assert out.ok
    assert {"header_without_include_guard", "source_does_not_include_own_header"} <= set(out.warnings)


@pytest.mark.parametrize("text, code", [
    ("", "empty_response"),
    ("<think>only thoughts</think>\n   ", "empty_response"),
    (response(MID).replace("=== SOURCE ===\n", ""), "missing_marker"),
    (response(MID) + "=== HEADER ===\nx\n", "duplicate_marker"),
    (response(MID).replace("=== END ===", "=== FOOTER ==="), "unknown_marker"),
    ("=== HEADER ===\n#pragma once\n=== METADATA ===\n{}\n=== SOURCE ===\nx\n=== END ===\n", "marker_order"),
    (response(MID).replace('"schema_version"', 'schema_version'), "invalid_metadata_json"),
    ("=== METADATA ===\n[1]\n=== HEADER ===\nx\n=== SOURCE ===\ny\n=== END ===\n", "invalid_metadata"),
    (response(MID, meta={k: v for k, v in metadata(MID).items() if k != "confidence"}), "invalid_metadata"),
    (response(MID, meta=metadata(MID, public_symbols=["f"])), "invalid_metadata"),
    (response(MID, meta=metadata(MID, confidence="certain")), "invalid_metadata"),
    (response(MID, meta=metadata(MID, assumptions=[1])), "invalid_metadata"),
    (response(MID, meta=metadata(MID, schema_version="2")), "schema_version_mismatch"),
    (response(MID, meta=metadata(MID, action="DELETE_FILES")), "unknown_action"),
    (response(MID, meta=metadata("file:other.py")), "module_id_mismatch"),
    (response(MID, header="   "), "empty_file"),
    (response(MID, source="int x = 1;\x00"), "invalid_characters"),
    (response(MID, source='#include "/etc/passwd"\n'), "unsafe_include"),
    (response(MID, header='#pragma once\n#include "../../outside.hpp"\n'), "unsafe_include"),
    (response(MID, source="#include <..\\evil.h>\n"), "unsafe_include"),
])
def test_recoverable_format_errors(text, code):
    out = parse(text)
    assert not out.ok and out.action is None
    assert out.error.code == code
    assert out.error.recoverable is True


@pytest.mark.parametrize("text, kw, code", [
    ("x" * 101, {"max_response_chars": 100}, "response_too_large"),
    ("<think>never closes...", {}, "unterminated_thinking"),
    (response(MID, header="#pragma once\n" + "a" * 2000), {"max_file_bytes": 1000}, "file_too_large"),
])
def test_non_recoverable_errors(text, kw, code):
    out = parse(text, **kw)
    assert not out.ok and out.error.code == code and out.error.recoverable is False


def test_response_never_carries_paths_into_the_action():
    # Even if the model adds path-like metadata, the action has no path field.
    meta = metadata(MID, path="../../etc/passwd", header_path="/tmp/x.hpp")
    out = parse(response(MID, meta=meta))
    assert out.ok
    assert not any("path" in k for k in out.action.metadata_dict() if k != "warnings")
    assert any(w.startswith("unknown_metadata_keys:") for w in out.warnings)


def test_marker_lines_must_stand_alone():
    # A marker inside a line of code is not a marker.
    text = response(MID, source='const char* s = "=== END ===";\nint f();')
    out = parse(text)
    assert out.ok and '"=== END ==="' in out.action.source
    assert json.loads(json.dumps(out.action.metadata_dict()))["module_id"] == MID
