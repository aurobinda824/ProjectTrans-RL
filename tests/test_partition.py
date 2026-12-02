"""Stage 6: semantic partition analysis for oversized modules."""

from __future__ import annotations

import hashlib
import json
import textwrap

import pytest

from projecttrans_rl.analyzer import extract_repository, resolve_project
from projecttrans_rl.analyzer.manifest import build_manifest, write_manifest
from projecttrans_rl.analyzer.store import AnalysisStore
from projecttrans_rl.context import CallableTokenCounter
from projecttrans_rl.context.partition import plan_partitions

WORDS = CallableTokenCounter("words", lambda s: len(s.split()), exact=True)

MODULE = '''\
"""Module docstring."""
import os
# comment before CONST belongs to the next unit

CONST = 10


def deco(fn):
    return fn


@deco
def decorated(x=CONST):
    return helper(x)


class Base:
    def ping(self):
        return pong()


class Child(Base):
    size = CONST * 2


def helper(x):
    return x + 1


def pong():
    return Base().ping() if False else helper(1)


if os.name == "nt":
    def platform_fn():
        return 1
else:
    def platform_fn():
        return 2

__all__ = ["Child", "helper", "missing_export"]
'''


def setup(make_repo, tmp_path, source=MODULE, extra=None, name="repo"):
    spec = {"pkg/__init__.py": "", "pkg/mod.py": source}
    spec.update(extra or {})
    repo = make_repo(spec, name=name)
    ast = extract_repository(repo)
    out = write_manifest(build_manifest(resolve_project(ast), ast), tmp_path / f"m-{name}")
    return repo, AnalysisStore.open(out)


def plan(make_repo, tmp_path, budget, source=MODULE, **kw):
    repo, store = setup(make_repo, tmp_path, source)
    return plan_partitions(store, str(repo), "pkg/mod.py", budget=budget, counter=WORDS, **kw), repo, store


def unit(p, defines: str):
    return next(u for u in p.units if defines in u.defines)


def test_units_cover_source_exactly(make_repo, tmp_path):
    p, repo, _ = plan(make_repo, tmp_path, 10_000)
    assert p.coverage_ok and p.status == "fits"
    text = (repo / "pkg" / "mod.py").read_text()
    lines = text.splitlines(keepends=True)
    rebuilt = "".join("".join(lines[u.first_line - 1:u.last_line]) for u in p.units)
    assert rebuilt == text
    assert [u.unit_id for u in p.units] == list(p.initialization_order)
    const = unit(p, "CONST")
    assert const.first_line == 3 and const.statement_line == 5  # leading comment kept with CONST
    dec = unit(p, "decorated")
    assert dec.statement_line == 12 and dec.kind == "function"  # the decorator line starts the unit
    both = unit(p, "platform_fn")
    assert both.kind == "statement"  # conditional definitions stay in one unit


def test_definition_time_vs_call_time(make_repo, tmp_path):
    p, *_ = plan(make_repo, tmp_path, 10_000)
    ids = {u.unit_id: u for u in p.units}
    dec, child, base, pong = unit(p, "decorated"), unit(p, "Child"), unit(p, "Base"), unit(p, "pong")
    names = lambda us: {n for x in us for n in ids[x].defines}
    assert {"deco", "CONST"} <= names(dec.definition_time_depends_on)        # decorator + default value
    assert "helper" in names(dec.depends_on) - names(dec.definition_time_depends_on)  # body: call time
    assert {"Base", "CONST"} <= names(child.definition_time_depends_on)        # base class + class body
    assert "pong" in names(base.depends_on) and not base.definition_time_depends_on
    assert {"Base", "helper"} <= names(pong.depends_on)


PAD = "    _pad = " + " + ".join(["1"] * 20) + "\n"   # ~40 words of body, tiny interface


def padded(src: str) -> str:
    """Insert a padding statement after every ``def`` line."""
    out = []
    for line in src.splitlines(keepends=True):
        out.append(line)
        if line.lstrip().startswith("def "):
            out.append(" " * (len(line) - len(line.lstrip())) + PAD)
    return "".join(out)


def test_call_time_cycles_can_be_split_with_interfaces(make_repo, tmp_path):
    p, *_ = plan(make_repo, tmp_path, 150, source=padded(MODULE), reserve_fraction=0.0)
    assert p.source_tokens > 150 > p.module_interface_tokens
    assert len(p.partitions) > 1 and p.groups == ()
    part_of = {u: part.partition_id for part in p.partitions for u in part.unit_ids}
    defined_in = {n: part.partition_id for part in p.partitions for n in part.defines}
    crossing = [part for part in p.partitions if part.required_names]
    assert crossing  # some call-time dependency crosses a partition boundary
    for part in crossing:
        for name, other in part.required_names:
            assert other != part.partition_id and defined_in[name] == other
            assert other in part.depends_on_partitions
    all_units = sorted(u for part in p.partitions for u in part.unit_ids)
    assert all_units == sorted(u.unit_id for u in p.units)  # every unit in exactly one partition
    for part in p.partitions:
        assert part.independently_translatable == (part.dependencies_resolved and not part.depends_on_partitions)
    # definition-time dependencies never point to a later partition
    order = [x.partition_id for x in p.partitions]
    for part in p.partitions:
        for u in part.unit_ids:
            for d in next(x for x in p.units if x.unit_id == u).definition_time_depends_on:
                assert order.index(part_of[d]) <= order.index(part.partition_id)


def test_definition_time_cycle_is_one_group(make_repo, tmp_path):
    src = "A = 1\nB = A\nA = B\n" + padded("".join(f"def f{i}():\n    return {i}\n" for i in range(6)))
    p, *_ = plan(make_repo, tmp_path, 120, source=src, reserve_fraction=0.0)
    assert p.status == "partitioned" and len(p.partitions) > 1
    assert any(len(g) == 2 for g in p.groups)
    grp = next(g for g in p.groups if len(g) == 2)
    holder = [x for x in p.partitions if set(grp) <= set(x.unit_ids)]
    assert len(holder) == 1  # never separated


def test_exports_mapping(make_repo, tmp_path):
    p, *_ = plan(make_repo, tmp_path, 10_000)
    assert p.exports["Child"] and p.exports["helper"]
    assert p.exports["missing_export"] == ()


def test_oversized_single_statement_is_unsupported(make_repo, tmp_path):
    big = "TABLE = {\n" + "".join(f"    'k{i}': {i},\n" for i in range(400)) + "}\n" + "def f():\n    return TABLE\n"
    p, *_ = plan(make_repo, tmp_path, 300, source=big, reserve_fraction=0.0)
    assert p.status == "unsupported"
    assert "single top-level statement" in p.reasons[0]
    assert any(x.oversized for x in p.partitions)


def test_interface_larger_than_budget_is_unsupported(make_repo, tmp_path):
    src = "".join(f"def function_number_{i}(alpha, beta, gamma):\n    return {i}\n" for i in range(60))
    p, *_ = plan(make_repo, tmp_path, 100, source=src)
    assert p.status == "unsupported" and "interface alone" in p.reasons[0]


def test_dynamic_and_unresolved_are_never_independent(make_repo, tmp_path):
    src = padded(
        "def a():\n    return eval('1')\n"
        + "".join(f"def pad{i}():\n    return {i}\n" for i in range(6))
        + "def b():\n    return undefined_name\n"
        + "def c():\n    return getattr(object(), 'x')\n"
    )
    p, *_ = plan(make_repo, tmp_path, 150, source=src, reserve_fraction=0.0)
    assert p.status == "partitioned_with_unresolved"
    ua, ub, uc = unit(p, "a"), unit(p, "b"), unit(p, "c")
    assert any("eval()" in x for x in ua.unresolved)
    assert any("undefined_name" in x for x in ub.unresolved)
    assert not uc.unresolved and uc.unverified_count >= 1  # getattr on an object is not blocking
    for part in p.partitions:
        if ua.unit_id in part.unit_ids or ub.unit_id in part.unit_ids:
            assert not part.dependencies_resolved and not part.independently_translatable


def test_module_level_dynamic_namespace_is_unsupported(make_repo, tmp_path):
    src = "globals()['x'] = 1\n" + padded("".join(f"def f{i}():\n    return x\n" for i in range(6)))
    p, *_ = plan(make_repo, tmp_path, 150, source=src)
    assert p.source_tokens > 150 > p.module_interface_tokens
    assert p.status == "unsupported" and "module-level dynamic construct" in p.reasons[0]


def test_unparseable_and_unchanged_source(make_repo, tmp_path):
    repo, store = setup(make_repo, tmp_path, extra={"pkg/bad.py": "def (:\n"})
    bad = plan_partitions(store, str(repo), "pkg/bad.py", budget=10, counter=WORDS)
    assert bad.status == "unsupported" and "cannot be parsed" in bad.reasons[0]
    before = hashlib.sha256((repo / "pkg" / "mod.py").read_bytes()).hexdigest()
    plan_partitions(store, str(repo), "pkg/mod.py", budget=50, counter=WORDS)
    assert hashlib.sha256((repo / "pkg" / "mod.py").read_bytes()).hexdigest() == before


def test_deterministic_plan(make_repo, tmp_path):
    repo, store = setup(make_repo, tmp_path)
    a = plan_partitions(store, str(repo), "pkg/mod.py", budget=120, counter=WORDS, reserve_fraction=0.0).to_json()
    b = plan_partitions(store, str(repo), "pkg/mod.py", budget=120, counter=WORDS, reserve_fraction=0.0).to_json()
    assert a == b and json.loads(a)["kind"] == "projecttrans_rl.partition_plan"


def test_cli_partition(make_repo, tmp_path):
    import io

    from projecttrans_rl.cli.main import main

    repo, store = setup(make_repo, tmp_path)
    out = io.StringIO()
    assert main(["partition", str(store.root), "--repo", str(repo), "--module", "pkg/mod.py", "--max-tokens", "40"],
                stdout=out, stderr=io.StringIO()) == 0
    assert "status:" in out.getvalue() and "coverage_ok: True" in out.getvalue()
    with pytest.raises(ValueError):
        plan_partitions(store, str(repo), "pkg/mod.py", budget=10, counter=WORDS, reserve_fraction=1.5)


def test_module_that_is_one_huge_statement_is_unsupported(make_repo, tmp_path):
    # Regression (pydoc_data/topics.py shape): previously reported "partitioned" with 1 part.
    big = "TOPICS = {\n" + "".join(f"    'k{i}': 'value {i}',\n" for i in range(300)) + "}\n"
    p, *_ = plan(make_repo, tmp_path, 200, source=big, reserve_fraction=0.0)
    assert p.status == "unsupported" and len(p.partitions) == 1 and p.partitions[0].oversized
    assert "single top-level statement" in p.reasons[0]
