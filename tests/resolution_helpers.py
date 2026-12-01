"""Shared helpers for Stage 3 tests."""

from __future__ import annotations

import textwrap

from projecttrans_rl.analyzer import extract_repository, resolve_project


def analyze(make_repo, spec: dict, name: str = "repo"):
    spec = {k: (textwrap.dedent(v) if isinstance(v, str) else v) for k, v in spec.items()}
    return resolve_project(extract_repository(make_repo(spec, name=name)))


def ref(res, path: str, dotted: str, nth: int = 0):
    found = [r for r in res.get(path).references if r.dotted == dotted]
    assert len(found) > nth, f"no reference {dotted!r} #{nth} in {path}: {[r.dotted for r in res.get(path).references]}"
    return found[nth].resolution


def call(res, path: str, callee: str, nth: int = 0):
    found = [c for c in res.get(path).calls if c.callee == callee]
    assert len(found) > nth, f"no call {callee!r} in {path}"
    return found[nth]


def imp(res, path: str, bound_name: str):
    found = [i for i in res.get(path).imports if i.bound_name == bound_name]
    assert found, f"no import binding {bound_name!r} in {path}"
    return found[0]


def ids(resolution) -> list[str]:
    return [t.id for t in resolution.targets]


def status(resolution) -> str:
    return resolution.status.value


def edges(graph, kind: str | None = None, source: str | None = None):
    return [e for e in graph.edges if (kind is None or e.kind == kind) and (source is None or e.source == source)]
