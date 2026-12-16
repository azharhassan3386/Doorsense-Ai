"""Two-line virtual gate.

A person is counted only after crossing BOTH lines, in order:
    A then B  -> direction `a_to_b`  (default IN)
    B then A  -> the opposite direction
Crossing one line and turning back is ignored, which removes most false counts caused by
people loitering at the threshold. A per-line dead-band stops jitter around a line from
creating phantom crossings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .geometry import Line, Point


@dataclass
class CrossingEvent:
    visitor_id: int
    direction: str            # "IN" | "OUT"
    t: float                  # stream time (s)
    point: Point
    first_line: str           # "A" or "B"


@dataclass
class _State:
    sign: dict = field(default_factory=lambda: {"A": 0, "B": 0})
    last_d: dict = field(default_factory=lambda: {"A": 0.0, "B": 0.0})
    first: Optional[str] = None
    first_t: float = 0.0
    last_seen: float = 0.0


class TwoLineGate:
    def __init__(self, line_a: Line, line_b: Line, a_to_b: str = "IN",
                 max_gap_s: float = 6.0, margin_px: float = 25.0, deadband_px: float = 3.0):
        a_to_b = a_to_b.upper()
        if a_to_b not in ("IN", "OUT"):
            raise ValueError("a_to_b must be 'IN' or 'OUT'")
        self.lines = {"A": line_a, "B": line_b}
        self.a_to_b = a_to_b
        self.b_to_a = "OUT" if a_to_b == "IN" else "IN"
        self.max_gap_s = max_gap_s
        self.margin_px = margin_px
        self.deadband_px = deadband_px
        self._states: dict[int, _State] = {}

    def update(self, visitor_id: int, point: Point, t: float) -> Optional[CrossingEvent]:
        st = self._states.setdefault(visitor_id, _State())
        st.last_seen = t

        crossings = []  # (alpha along the step, line name)
        for name, line in self.lines.items():
            d = line.signed_distance(point)
            prev_d = st.last_d[name]
            st.last_d[name] = d
            if abs(d) < self.deadband_px:
                continue
            s = 1 if d > 0 else -1
            prev_s = st.sign[name]
            st.sign[name] = s
            if prev_s == 0 or prev_s == s:
                continue
            if not line.within_span(point, self.margin_px):
                continue
            denom = prev_d - d
            alpha = (prev_d / denom) if denom else 1.0
            crossings.append((alpha, name))

        event = None
        # If both lines were crossed within one step, order them by where along the step they happened.
        for _, name in sorted(crossings):
            ev = self._on_cross(st, name, visitor_id, point, t)
            if ev:
                event = ev
        return event

    def _on_cross(self, st: _State, name: str, vid: int, point: Point, t: float) -> Optional[CrossingEvent]:
        if st.first is None or (t - st.first_t) > self.max_gap_s:
            st.first, st.first_t = name, t
            return None
        if st.first == name:           # crossed the same line back -> person turned around
            st.first = None
            return None
        first = st.first
        st.first = None
        direction = self.a_to_b if first == "A" else self.b_to_a
        return CrossingEvent(vid, direction, t, point, first)

    def prune(self, now: float, older_than_s: float = 120.0) -> None:
        for vid in [v for v, s in self._states.items() if now - s.last_seen > older_than_s]:
            del self._states[vid]
