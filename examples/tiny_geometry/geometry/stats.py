"""Aggregate statistics over collections of shapes."""

from __future__ import annotations

from typing import Iterable, Iterator, Optional

from .shapes import Shape
from .vector import Vec2


def total_area(shapes: Iterable[Shape]) -> float:
    return sum(s.area() for s in shapes)


def largest(shapes: Iterable[Shape]) -> Optional[Shape]:
    """The shape with the largest area, or ``None`` for no shapes.

    Ties keep the first shape in iteration order.
    """
    best: Optional[Shape] = None
    for s in shapes:
        if best is None or s.area() > best.area():
            best = s
    return best


def by_area(shapes: Iterable[Shape]) -> list[Shape]:
    """Shapes sorted by ascending area (stable)."""
    return sorted(shapes, key=lambda s: s.area())


def offsets(points: list[Vec2], step: Vec2) -> Iterator[Vec2]:
    """Yield each point shifted by ``step`` multiplied by its index."""
    for i, p in enumerate(points):
        yield p + step.scale(float(i))
