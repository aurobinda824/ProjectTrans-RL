"""Deterministic graph algorithms (iterative; no recursion limits)."""

from __future__ import annotations

import heapq
from typing import Iterable, Mapping

__all__ = ["strongly_connected_components", "condensation_order"]


def strongly_connected_components(nodes: Iterable[str], edges: Mapping[str, Iterable[str]]) -> list[tuple[str, ...]]:
    """Tarjan's algorithm. Returns every SCC as a sorted tuple; the list is
    sorted by first member. Edges to unknown nodes are ignored."""
    node_list = sorted(set(nodes))
    node_set = set(node_list)
    succ = {n: sorted(t for t in set(edges.get(n, ())) if t in node_set) for n in node_list}
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    out: list[tuple[str, ...]] = []
    counter = 0
    for start in node_list:
        if start in index:
            continue
        work: list[tuple[str, int]] = [(start, 0)]
        while work:
            v, i = work.pop()
            if i == 0:
                index[v] = low[v] = counter
                counter += 1
                stack.append(v)
                on_stack.add(v)
            recurse = False
            children = succ[v]
            while i < len(children):
                w = children[i]
                i += 1
                if w not in index:
                    work.append((v, i))
                    work.append((w, 0))
                    recurse = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index[w])
            if recurse:
                continue
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                out.append(tuple(sorted(comp)))
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
    return sorted(out)


def condensation_order(
    components: list[tuple[str, ...]], edges: Mapping[str, Iterable[str]]
) -> list[tuple[str, ...]]:
    """Topologically order SCCs so that *dependencies come first*.

    ``edges[a]`` contains ``b`` when ``a`` depends on (imports) ``b``. Ties are
    broken by the component's first member, so the order is deterministic.
    """
    comp_of = {n: i for i, c in enumerate(components) for n in c}
    deps: dict[int, set[int]] = {i: set() for i in range(len(components))}
    dependants: dict[int, set[int]] = {i: set() for i in range(len(components))}
    for a, targets in edges.items():
        if a not in comp_of:
            continue
        for b in targets:
            if b in comp_of and comp_of[a] != comp_of[b]:
                deps[comp_of[a]].add(comp_of[b])
                dependants[comp_of[b]].add(comp_of[a])
    remaining = {i: len(d) for i, d in deps.items()}
    heap = [(components[i][0], i) for i, n in remaining.items() if n == 0]
    heapq.heapify(heap)
    order: list[tuple[str, ...]] = []
    while heap:
        _, i = heapq.heappop(heap)
        order.append(components[i])
        for j in sorted(dependants[i]):
            remaining[j] -= 1
            if remaining[j] == 0:
                heapq.heappush(heap, (components[j][0], j))
    return order
