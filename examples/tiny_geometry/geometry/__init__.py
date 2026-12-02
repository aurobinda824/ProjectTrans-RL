"""Tiny 2-D geometry package (Stage 7 sample project)."""

from .shapes import Polygon, Rectangle, Shape
from .stats import largest, total_area
from .vector import Vec2

__all__ = ["Polygon", "Rectangle", "Shape", "Vec2", "largest", "total_area"]
