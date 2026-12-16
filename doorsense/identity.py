"""Persistent visitor IDs on top of tracker IDs.

Trackers occasionally hand a person a new track id after an occlusion. IdStitcher maps tracker
ids to stable visitor ids and lets a brand-new track adopt the visitor id of someone who
vanished a moment ago very close to where the new track appears.
"""
from __future__ import annotations

import math


class IdStitcher:
    def __init__(self, enabled: bool = True, max_gap_s: float = 2.0, max_dist_px: float = 80.0,
                 frame_size: tuple[int, int] | None = None, edge_frac: float = 0.05):
        self.enabled = enabled
        self.max_gap_s = max_gap_s
        self.max_dist_px = max_dist_px
        self.frame_size = frame_size
        self.edge_frac = edge_frac
        self._map: dict[int, int] = {}
        self._last: dict[int, tuple[tuple[float, float], float]] = {}   # visitor -> (point, t)
        self._next = 1
        self.stitched = 0

    def resolve_frame(self, items: list[tuple[int, tuple[float, float]]], t: float) -> dict[int, int]:
        """items = [(track_id, point)]. Returns {track_id: visitor_id}."""
        result: dict[int, int] = {}
        present: set[int] = set()

        for tid, p in items:                       # pass 1: tracks we already know
            vid = self._map.get(tid)
            if vid is not None and vid not in present:
                result[tid] = vid
                present.add(vid)
                self._last[vid] = (p, t)

        for tid, p in items:                       # pass 2: new tracks
            if tid in result:
                continue
            vid = self._adopt(p, t, present) if self.enabled else None
            if vid is None:
                vid = self._next
                self._next += 1
            else:
                self.stitched += 1
            self._map[tid] = vid
            result[tid] = vid
            present.add(vid)
            self._last[vid] = (p, t)

        for vid in [v for v, (_, tt) in self._last.items() if t - tt > self.max_gap_s * 4]:
            del self._last[vid]
        return result

    def _near_edge(self, p) -> bool:
        if not self.frame_size:
            return False
        w, h = self.frame_size
        mx, my = w * self.edge_frac, h * self.edge_frac
        return p[0] < mx or p[0] > w - mx or p[1] < my or p[1] > h - my

    def _adopt(self, p, t, present):
        # A person who walks out of frame and a different person who walks in a moment later must NOT
        # be merged, so stitching only applies to tracks that appear AND vanished away from the border.
        if self._near_edge(p):
            return None
        best, best_d = None, self.max_dist_px
        for vid, (lp, lt) in self._last.items():
            if vid in present or t - lt > self.max_gap_s or self._near_edge(lp):
                continue
            d = math.hypot(p[0] - lp[0], p[1] - lp[1])
            if d <= best_d:
                best, best_d = vid, d
        return best

    @property
    def total_visitors(self) -> int:
        return self._next - 1
