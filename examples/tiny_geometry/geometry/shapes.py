"""Shapes built from :class:`Vec2` points."""

from __future__ import annotations

from abc import ABC, abstractmethod

from .vector import ORIGIN, Vec2


class Shape(ABC):
    """Abstract base class of all shapes."""

    name: str = "shape"

    @abstractmethod
    def area(self) -> float:
        """Enclosed area (always >= 0)."""

    @abstractmethod
    def perimeter(self) -> float:
        """Length of the boundary."""

    def describe(self) -> str:
        return f"{self.name}: area={self.area():.3f} perimeter={self.perimeter():.3f}"


class Polygon(Shape):
    """A simple polygon given by its vertices in order."""

    name = "polygon"

    def __init__(self, vertices: list[Vec2]) -> None:
        if len(vertices) < 3:
            raise ValueError("a polygon needs at least 3 vertices")
        self._vertices = list(vertices)

    @property
    def vertices(self) -> list[Vec2]:
        return list(self._vertices)

    def area(self) -> float:
        n = len(self._vertices)
        twice = sum(self._vertices[i].cross(self._vertices[(i + 1) % n]) for i in range(n))
        return abs(twice) / 2.0

    def perimeter(self) -> float:
        n = len(self._vertices)
        return sum((self._vertices[(i + 1) % n] - self._vertices[i]).norm() for i in range(n))

    def centroid(self) -> Vec2:
        total = ORIGIN
        for v in self._vertices:
            total = total + v
        return total.scale(1.0 / len(self._vertices))


class Rectangle(Polygon):
    """Axis-aligned rectangle with its lower-left corner at ``origin``."""

    name = "rectangle"

    def __init__(self, width: float, height: float, origin: Vec2 = ORIGIN) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        self.width = width
        self.height = height
        super().__init__([
            origin,
            origin + Vec2(width, 0.0),
            origin + Vec2(width, height),
            origin + Vec2(0.0, height),
        ])

    def area(self) -> float:
        return self.width * self.height
