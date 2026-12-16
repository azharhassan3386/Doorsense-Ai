"""Small geometry helpers (pure Python, no OpenCV needed)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

Point = tuple[float, float]


@dataclass(frozen=True)
class Line:
    a: Point
    b: Point

    @property
    def length(self) -> float:
        return math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])

    def signed_distance(self, p: Point) -> float:
        """Signed perpendicular distance (pixels). Sign tells which side of the line p is on."""
        L = self.length or 1e-9
        cross = (self.b[0] - self.a[0]) * (p[1] - self.a[1]) - (self.b[1] - self.a[1]) * (p[0] - self.a[0])
        return cross / L

    def along(self, p: Point) -> float:
        """Distance of p's projection from point a, measured along the line (0..length inside the segment)."""
        L = self.length or 1e-9
        return ((p[0] - self.a[0]) * (self.b[0] - self.a[0]) + (p[1] - self.a[1]) * (self.b[1] - self.a[1])) / L

    def within_span(self, p: Point, margin: float = 0.0) -> bool:
        s = self.along(p)
        return -margin <= s <= self.length + margin

    @property
    def mid(self) -> Point:
        return ((self.a[0] + self.b[0]) / 2, (self.a[1] + self.b[1]) / 2)


def point_in_polygon(p: Point, poly: Sequence[Point]) -> bool:
    """Ray casting point-in-polygon."""
    x, y = p
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def denorm(points, w: int, h: int) -> list[Point]:
    return [(float(x) * w, float(y) * h) for x, y in points]
