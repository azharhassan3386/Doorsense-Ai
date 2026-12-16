"""Door-zone dwell time per visitor."""
from __future__ import annotations

import statistics
from dataclasses import dataclass


@dataclass
class DwellSession:
    visitor_id: int
    start_t: float
    end_t: float

    @property
    def duration(self) -> float:
        return self.end_t - self.start_t


@dataclass
class _Active:
    start_t: float
    last_in_t: float
    loiter_alerted: bool = False


class DwellTracker:
    def __init__(self, exit_grace_s: float = 1.0, min_session_s: float = 0.5, loiter_alert_s: float = 0.0):
        self.exit_grace_s = exit_grace_s
        self.min_session_s = min_session_s
        self.loiter_alert_s = loiter_alert_s
        self.active: dict[int, _Active] = {}
        self.durations: list[float] = []

    def update(self, inside: set[int], t: float):
        """Call once per frame with the visitor ids currently inside the zone.

        Returns (closed_sessions, loiter_events) where loiter_events is a list of (visitor_id, seconds).
        """
        closed: list[DwellSession] = []
        loiter: list[tuple[int, float]] = []

        for vid in inside:
            a = self.active.get(vid)
            if a is None:
                self.active[vid] = _Active(start_t=t, last_in_t=t)
            else:
                a.last_in_t = t

        for vid in list(self.active):
            a = self.active[vid]
            if vid not in inside and (t - a.last_in_t) > self.exit_grace_s:
                s = self._close(vid, a)
                if s:
                    closed.append(s)
            elif self.loiter_alert_s and not a.loiter_alerted and (a.last_in_t - a.start_t) >= self.loiter_alert_s:
                a.loiter_alerted = True
                loiter.append((vid, a.last_in_t - a.start_t))
        return closed, loiter

    def _close(self, vid: int, a: _Active):
        del self.active[vid]
        s = DwellSession(vid, a.start_t, a.last_in_t)
        if s.duration < self.min_session_s:
            return None
        self.durations.append(s.duration)
        return s

    def flush(self) -> list[DwellSession]:
        out = []
        for vid in list(self.active):
            s = self._close(vid, self.active[vid])
            if s:
                out.append(s)
        return out

    def current(self, t: float) -> dict[int, float]:
        return {vid: a.last_in_t - a.start_t for vid, a in self.active.items()}

    def stats(self) -> dict:
        d = self.durations
        if not d:
            return {"sessions": 0, "avg_s": 0.0, "max_s": 0.0, "median_s": 0.0}
        return {"sessions": len(d), "avg_s": sum(d) / len(d), "max_s": max(d), "median_s": statistics.median(d)}
